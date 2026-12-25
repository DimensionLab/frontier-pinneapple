# SPDX-License-Identifier: Apache-2.0
"""Runs one script with its PyTorch training observed.

``python -m frontier_pinneapple.instrument <script> [args...]`` runs the script as
``python <script> [args...]`` would, after two hooks that change nothing about the
training: every optimiser step is counted, and the scalar a script calls ``backward()`` on
is remembered as its loss. Both are written as JSON lines to the file named by
``FRONTIER_PINNEAPPLE_EVENTS`` at most a few times a second, so a script that prints
nothing still shows a live loss curve. A script that never imports PyTorch pays nothing.
Packages PINNeAPPle renamed are found under the name a script still uses (:data:`MOVED`).
"""

from __future__ import annotations

import atexit
import importlib.abc
import importlib.machinery
import importlib.util
import json
import math
import os
import runpy
import sys
import time
from typing import Any

EVENTS = "FRONTIER_PINNEAPPLE_EVENTS"
INTERVAL = "FRONTIER_PINNEAPPLE_INTERVAL"


class Recorder:
    """Counts steps and keeps the last loss; writes them out at a bounded rate."""

    def __init__(self, path: str, interval: float = 0.5) -> None:
        self._fh = open(path, "a", buffering=1, encoding="utf-8")  # noqa: SIM115
        self.interval = interval
        self.steps = 0
        self.backwards = 0
        self._loss: Any = None
        self._lr: float | None = None
        self._last = 0.0
        self._last_steps = 0

    def backward(self, tensor: Any) -> None:
        if getattr(tensor, "numel", lambda: 0)() != 1:
            return
        self.backwards += 1
        self._loss = tensor.detach()
        self._maybe_write()

    def step(self, optimizer: Any) -> None:
        self.steps += 1
        groups = getattr(optimizer, "param_groups", None)
        if groups:
            lr = groups[0].get("lr")
            self._lr = float(lr) if isinstance(lr, (int, float)) else None
        self._maybe_write()

    def _maybe_write(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last < self.interval:
            return
        step = self.steps or self.backwards
        if step == 0 or step == self._last_steps:
            return
        values: dict[str, float] = {}
        if self._loss is not None:
            try:
                loss = float(self._loss)
            except (RuntimeError, ValueError):
                loss = math.nan
            if math.isfinite(loss):
                values["train/loss"] = loss
            else:
                values["train/loss_not_finite"] = 1.0
        if self._lr is not None:
            values["train/lr"] = self._lr
        if self._last and now > self._last and step > self._last_steps:
            values["train/steps_per_s"] = (step - self._last_steps) / (now - self._last)
        self._last, self._last_steps = now, step
        self._fh.write(json.dumps({"event": "metrics", "step": step, "values": values}) + "\n")

    def close(self) -> None:
        self._maybe_write(force=True)
        summary: dict[str, Any] = {
            "event": "summary",
            "steps": self.steps,
            "backwards": self.backwards,
        }
        torch = sys.modules.get("torch")
        if torch is not None:
            try:
                cuda = bool(torch.cuda.is_available())
                summary["cuda_available"] = cuda
                summary["gpus_visible"] = int(torch.cuda.device_count()) if cuda else 0
                if cuda:
                    peaks = [
                        torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())
                    ]
                    summary["gpu_peak_bytes"] = [int(p) for p in peaks]
                    summary["gpus_used"] = sum(1 for p in peaks if p > 0)
            except Exception as exc:  # noqa: BLE001 - a summary must never fail the script
                summary["error"] = str(exc)
        self._fh.write(json.dumps(summary) + "\n")
        self._fh.close()


def observe_torch(recorder: Recorder) -> None:
    """Install the two hooks on an imported PyTorch."""
    import torch
    from torch.optim.optimizer import register_optimizer_step_post_hook

    register_optimizer_step_post_hook(lambda optimizer, args, kwargs: recorder.step(optimizer))
    original = torch.Tensor.backward

    def backward(self: Any, *args: Any, **kwargs: Any) -> Any:
        recorder.backward(self)
        return original(self, *args, **kwargs)

    torch.Tensor.backward = backward  # type: ignore[method-assign]


class _WhenTorchLoads(importlib.abc.MetaPathFinder):
    """Import hook: installs the observers as soon as the script has imported PyTorch."""

    def __init__(self, recorder: Recorder) -> None:
        self.recorder = recorder

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
        if name != "torch":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec("torch")
        if spec is None or spec.loader is None:
            return spec
        loader, recorder = spec.loader, self.recorder
        original = loader.exec_module

        def exec_module(module: Any) -> None:
            original(module)
            observe_torch(recorder)

        loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


#: Packages earlier PINNeAPPle versions had and some example scripts still import, with the
#: package that holds the same names now.
MOVED = {
    "pinneapple_timeseries": "pinneapple_systems.time_series",
    "pinneapple_researcher": "pinneapple_tools.hpo_experiments",
    "pinneapple_digital_twin": "pinneapple_systems.digital_twin",
    "pinneapple_design_opt": "pinneapple_design.design_optimizer",
    "pinneapple_dynamics": "pinneapple_simulation.particle_dynamics",
    "pinneapple_backend": "pinneapple_tools.compute_backends",
}


#: Packages that are still there but handed most of their modules and names to another one.
HOMES = {
    "pinneapple_arena": "pinneapple_tools.benchmark_suite",
    "pinneapple_models": "pinneapple_neural.architectures",
    "pinneapple_solvers": "pinneapple_simulation.numerical_solvers",
    "pinneapple_train": "pinneapple_neural.trainer",
}


class _Alias(importlib.abc.Loader):
    """Gives an old module name the module object of the new one."""

    def __init__(self, real: str) -> None:
        self.real = real

    def create_module(self, spec: Any) -> Any:
        module = importlib.import_module(self.real)
        self._own = module.__spec__
        return module

    def exec_module(self, module: Any) -> None:
        # the import system wrote the old spec into the shared module: put its own back
        module.__spec__ = self._own


def _alias(name: str, real: str) -> Any:
    try:
        found = importlib.util.find_spec(real)
    except ModuleNotFoundError:
        return None
    if found is None:
        return None
    package = found.submodule_search_locations is not None
    return importlib.machinery.ModuleSpec(name, _Alias(real), is_package=package)


class _Moved(importlib.abc.MetaPathFinder):
    """Import hook, asked first: a package of :data:`MOVED` that is not installed under its
    old name is the package that took it over."""

    def __init__(self) -> None:
        self.names = {k: v for k, v in MOVED.items() if importlib.util.find_spec(k) is None}

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
        top, _, rest = name.partition(".")
        if top not in self.names:
            return None
        return _alias(name, self.names[top] + ("." + rest if rest else ""))


class _Homes(importlib.abc.MetaPathFinder):
    """Import hook, asked last: what a package of :data:`HOMES` no longer has is looked up
    where it went, for modules and for the names of ``from package import name``."""

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
        top, _, rest = name.partition(".")
        if top not in HOMES or not rest:
            return None
        spec = _alias(name, f"{HOMES[top]}.{rest}")
        if spec is None and "." not in rest and top in sys.modules:
            # `from package import name` asks for a module of that name before it gives up;
            # putting the name on the package answers it
            home = importlib.import_module(HOMES[top])
            if hasattr(home, rest):
                setattr(sys.modules[top], rest, getattr(home, rest))
        return spec


def install(path: str, interval: float = 0.5) -> Recorder:
    recorder = Recorder(path, interval)
    atexit.register(recorder.close)
    if "torch" in sys.modules:
        observe_torch(recorder)
    else:
        sys.meta_path.insert(0, _WhenTorchLoads(recorder))
    return recorder


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        raise SystemExit("usage: python -m frontier_pinneapple.instrument <script> [args...]")
    script = os.path.abspath(args[0])
    sys.path[0] = os.path.dirname(script)
    events = os.environ.get(EVENTS)
    if events and os.environ.get("RANK", "0") == "0":
        install(events, float(os.environ.get(INTERVAL, "0.5")))
    sys.meta_path.insert(0, _Moved())
    sys.meta_path.append(_Homes())
    sys.argv = [script, *args[1:]]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
