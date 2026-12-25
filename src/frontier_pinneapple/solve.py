# SPDX-License-Identifier: Apache-2.0
"""A PINNeAPPle problem solved as a Frontier run.

The problem is one of PINNeAPPle's presets (``pinneapple.list_presets()``), the network one
of its registry models, and the training is PINNeAPPle's own ``pinneapple.solve(...,
method="pinn")``. This module adds what a Frontier run needs around it: the loss terms as
live metrics, checkpoints and resume, a stop request, several GPUs, the reference solution
(closed form, PINNeAPPle's classical solver or its finite elements) on an evaluation grid,
the errors against it, export, and the fields for the 2D and 3D views.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from frontier.frameworks import Unsupported

from . import cases, scaling

TIME_COORDS = ("t", "tau", "time")
REFERENCE_METHODS = ("analytic", "reference", "fem")
#: Equations PINNeAPPle's classical solver implements among the presets. For one it does not
#: know (Black-Scholes, Stommel's ocean) PINNeAPPle 1.2.0 solves Laplace's equation and
#: returns that as the reference, without a word.
SOLVED_CLASSICALLY = frozenset({"burgers", "laplace", "poisson"})
#: Evaluation points per axis by number of coordinates.
DEFAULT_GRID = {1: 513, 2: 129, 3: 49, 4: 25}


class Stop(Exception):
    """Raised inside the training loop when the run was asked to stop."""


class Converged(Exception):
    """Raised inside the training loop when the loss has stopped falling."""


@dataclass
class Settings:
    """The settings of a solve run (``params`` of the run)."""

    problem: str
    case: str = ""  # a preset with the source it needs and its exact solution (cases.py)
    preset: dict[str, Any] = field(default_factory=dict)
    method: str = "pinn"
    architecture: str = "modified_mlp"
    hidden_dim: int | None = None
    n_layers: int | None = None
    training: str = "scaled"  # scaled: dimensionless, until converged | published: as PINNeAPPle
    epochs: int = 40000  # most steps; "published" trains exactly this many
    window: int = 1000  # scaled: steps the loss is averaged over to see whether it still falls
    lr: float = 1e-3
    n_collocation: int = 2048
    seed: int = 0
    cache_derivatives: bool = False
    weights: dict[str, float] | None = None
    reference: str = "auto"  # auto | analytic | reference | fem | none
    grid: int | list[int] | None = None
    checkpoint_every: int = 0  # steps; 0 = ten checkpoints over the run
    log_seconds: float = 1.0  # at most one metrics row per this many seconds
    film: bool = True  # write films of the field under media/
    film_frames: int = 48  # snapshots of the field taken while training
    poster: bool = False  # also draw the network without text: a still and a loop (poster.py)
    options: dict[str, Any] = field(default_factory=dict)  # further options of the method

    @classmethod
    def read(cls, params: Mapping[str, Any]) -> Settings:
        known = set(cls.__dataclass_fields__)
        values = {k: v for k, v in params.items() if k in known}
        if values.get("case") and "problem" not in values:
            if values["case"] not in cases.CASES:
                raise ValueError(f"unknown case {values['case']!r}")
            values["problem"] = cases.CASES[values["case"]].problem
        if "problem" not in values:
            raise ValueError("params.problem names the PINNeAPPle preset to solve")
        unknown = sorted(set(params) - known - {"mode"})
        if unknown:
            raise ValueError(f"unknown params {unknown}; a solve run takes {sorted(known)}")
        if values.get("training", "scaled") not in ("scaled", "published"):
            raise ValueError("params.training: use scaled or published")
        return cls(**values)


def describe(problem: Any) -> dict[str, Any]:
    """A problem as plain data for the run's record."""
    out: dict[str, Any] = {
        "name": problem.name,
        "coords": list(problem.coords),
        "fields": list(problem.fields),
        "domain": {k: [float(a), float(b)] for k, (a, b) in dict(problem.domain_bounds).items()},
        "equation": getattr(problem.pde, "kind", None),
        "fingerprint": problem.fingerprint(),
        "reference_solver": dict(problem.reference_solver or {}).get("name"),
    }
    try:
        out["parameters"] = {k: float(v) for k, v in problem.parameter_values().items()}
    except Exception:  # noqa: BLE001 - parameters that are not numbers are left out
        out["parameters"] = {}
    return out


def axes(problem: Any, grid: int | list[int] | None) -> dict[str, np.ndarray]:
    """The evaluation grid: one axis per coordinate of the problem."""
    coords = list(problem.coords)
    if grid is None:
        counts = [DEFAULT_GRID.get(len(coords), 17)] * len(coords)
    elif isinstance(grid, int):
        counts = [grid] * len(coords)
    else:
        counts = [int(n) for n in grid]
        if len(counts) != len(coords):
            raise ValueError(f"params.grid needs one count per coordinate {coords}")
    out = {}
    for name, count in zip(coords, counts, strict=True):
        low, high = problem.domain_bounds[name]
        out[name] = np.linspace(float(low), float(high), int(count))
    return out


def points(grid: Mapping[str, np.ndarray]) -> np.ndarray:
    mesh = np.meshgrid(*grid.values(), indexing="ij")
    return np.stack([m.ravel() for m in mesh], axis=1)


def layout(coords: list[str]) -> tuple[list[str], str | None, bool]:
    """How a problem's coordinates map onto a viewer grid.

    Returns the coordinates used as space axes, the one used as the time axis (or ``None``)
    and whether time is drawn as a space axis (a problem in ``x`` and ``t`` is one image).
    """
    time_coord = next((c for c in coords if c.lower() in TIME_COORDS), None)
    space = [c for c in coords if c != time_coord]
    if time_coord is not None and len(space) <= 1:
        return [*space, time_coord], None, True
    return space[:3], time_coord, False


def reference_solution(problem: Any, choice: str) -> tuple[Any, str]:
    """The reference ``Solution`` of ``problem`` and the method that gave it.

    ``auto`` takes the closed form when PINNeAPPle or this package knows one, else
    PINNeAPPle's classical solver where it implements the equation, else finite elements;
    ``(None, reason)`` when none of them applies.
    """
    import pinneapple as pp  # pyright: ignore[reportMissingImports]

    if choice == "none":
        return None, "no reference was asked for"
    known = cases.known_solution(problem) if choice in ("auto", "analytic") else None
    if known is not None:
        return SimpleNamespace(predict=known, info={"solution": problem.pde.kind}), "analytic"
    order = REFERENCE_METHODS if choice == "auto" else (choice,)
    reasons = []
    for method in order:
        if method == "reference" and problem.pde.kind not in SOLVED_CLASSICALLY:
            reasons.append(f"reference: PINNeAPPle has no classical solver for {problem.pde.kind}")
            continue
        try:
            return pp.solve(problem, method=method), method
        except Exception as exc:  # noqa: BLE001 - each method says why it does not apply
            reasons.append(f"{method}: {exc}")
    return None, "; ".join(reasons)


@contextlib.contextmanager
def observed_losses(on_loss: Any) -> Iterator[None]:
    """While active, PINNeAPPle's compiled physics loss reports every evaluation.

    ``pinneapple.solve`` trains with ``pinneapple_physics.solve_pde``, whose loop has no
    callback; it obtains its loss from ``pinneapple_physics.compile_problem``. That one
    function is wrapped for the duration of the solve: ``on_loss(model, batch, compiled)``
    is called in place of the compiled loss and returns what the loop gets back.
    """
    import pinneapple_physics as physics  # pyright: ignore[reportMissingImports]

    original = physics.compile_problem

    def compile_problem(spec: Any, *args: Any, **kwargs: Any) -> Any:
        compiled = Compiled(original, spec, original(spec, *args, **kwargs), kwargs.get("weights"))

        def loss(model: Any, y_hat: Any, batch: Any) -> Any:
            return on_loss(model, y_hat, batch, compiled)

        return loss

    physics.compile_problem = compile_problem  # type: ignore[assignment]
    try:
        yield
    finally:
        physics.compile_problem = original  # type: ignore[assignment]


@dataclass
class Compiled:
    """PINNeAPPle's compiled loss, with the specification it came from."""

    compile_problem: Any
    spec: Any
    loss: Any
    weights: Any = None

    def __call__(self, model: Any, y_hat: Any, batch: Any) -> Any:
        return self.loss(model, y_hat, batch)


@contextlib.contextmanager
def seen_optimizer(found: dict[str, Any]) -> Iterator[None]:
    """While active, the optimiser PINNeAPPle creates inside its solve is put in ``found``."""
    from torch.optim.optimizer import register_optimizer_step_pre_hook

    def remember(optimizer: Any, args: Any, kwargs: Any) -> None:
        found["optimizer"] = optimizer

    handle = register_optimizer_step_pre_hook(remember)
    try:
        yield
    finally:
        handle.remove()


def scalars(out: Any) -> dict[str, float]:
    """The loss terms of one step as metrics."""
    import torch

    if not isinstance(out, dict):
        return {"train/loss": float(out.detach())}
    values: dict[str, float] = {}
    for name, value in out.items():
        if torch.is_tensor(value) and value.numel() == 1:
            number = float(value.detach())
            if math.isfinite(number):
                values["train/loss" if name == "total" else f"train/loss_{name}"] = number
    return values


class Solve:
    """One solve run: holds the problem, the model and the reference between stages."""

    def __init__(self) -> None:
        self.settings: Settings | None = None
        self.problem: Any = None
        self.model: Any = None
        self.solution: Any = None
        self.grid: dict[str, np.ndarray] = {}
        self.truth: np.ndarray | None = None
        self.reference_method = ""
        self.last_losses: dict[str, float] = {}
        self.first_loss: float | None = None
        self.steps_done = 0
        self.scaling: scaling.Scaling | None = None
        self.converged = False
        self.source: dict[str, Any] = {}  # what a case passes to PINNeAPPle's solver
        self.exact: Any = None
        self.snapshots: list[tuple[int, np.ndarray]] = []

    # -- shared ---------------------------------------------------------------------------

    def setup(self, ctx: Any) -> Settings:
        if self.settings is None:
            import pinneapple as pp  # noqa: F401  (registers presets, methods and models)  # pyright: ignore[reportMissingImports]
            from pinneapple_physics.solving import as_problem  # pyright: ignore[reportMissingImports]

            self.settings = Settings.read(ctx.params)
            own = cases.CASES[self.settings.case].preset if self.settings.case else {}
            self.problem = as_problem(self.settings.problem, **{**own, **self.settings.preset})
            self.grid = axes(self.problem, self.settings.grid)
            if self.settings.case:
                self.source, self.exact = cases.build(self.settings.case, self.problem)
        return self.settings

    def _data_dir(self, ctx: Any) -> Path:
        folder = Path(ctx.out_dir) / "data"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _predict(self, x: np.ndarray, keep_mode: bool = False) -> np.ndarray:
        import torch

        if self.solution is not None and self.model is None:
            return np.asarray(self.solution.predict(x), dtype=np.float64)
        model = self.model
        if not keep_mode:
            model.eval()
        out = []
        with torch.no_grad():
            p = next(model.parameters())
            for start in range(0, len(x), 65536):
                y = model(torch.as_tensor(x[start : start + 65536], dtype=p.dtype, device=p.device))
                out.append(getattr(y, "y", y).detach().cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float64)

    def plane(self) -> tuple[np.ndarray, list[str], dict[str, float]]:
        """The part of the evaluation grid a film shows: the points, the one or two
        coordinates across it, and the values the other coordinates are held at (the last
        instant for time, for a third space axis the cut that shows most)."""
        coords = list(self.problem.coords)
        space, time_coord, _ = layout(coords)
        across = space[:2] if len(coords) > 1 else coords
        held: dict[str, float] = {}
        grid = []
        for name in coords:
            axis = self.grid[name]
            if name in across:
                grid.append(axis)
            else:
                value = axis[-1] if name == time_coord else axis[self._cut(name)]
                held[name] = float(value)
                grid.append(np.array([value]))
        mesh = np.meshgrid(*grid, indexing="ij")
        return np.stack([m.ravel() for m in mesh], axis=1), across, held

    def _cut(self, name: str) -> int:
        """Where a film cuts the axis ``name``: where the reference shows every field best, as
        a field can vanish on the middle plane. Without a reference it is the middle."""
        axis = self.grid[name]
        middle = len(axis) // 2
        coords = list(self.problem.coords)
        if self.truth is None or len(self.truth) != np.prod([len(self.grid[c]) for c in coords]):
            return middle
        array = self.truth.reshape(*[len(self.grid[c]) for c in coords], -1)
        slices = np.moveaxis(array, coords.index(name), 0).reshape(len(axis), -1, array.shape[-1])
        spread = slices.std(axis=1)
        seen = (spread / np.maximum(spread.max(axis=0), 1e-30)).min(axis=1)
        # the middle stays when it is nearly as good
        return middle if seen[middle] >= 0.8 * seen.max() else int(np.argmax(seen))

    def _on_plane(
        self, values: np.ndarray, across: list[str], held: dict[str, float]
    ) -> np.ndarray:
        """Values on the whole grid ``(N, fields)`` cut down to the film's plane."""
        coords = list(self.problem.coords)
        array = values.reshape(*[len(self.grid[c]) for c in coords], -1)
        for index in reversed(range(len(coords))):
            name = coords[index]
            if name not in across:
                at = int(np.argmin(np.abs(self.grid[name] - held[name])))
                array = np.take(array, at, axis=index)
        kept = [c for c in coords if c in across]
        return np.moveaxis(array, [kept.index(c) for c in across], list(range(len(across))))

    def films(self, ctx: Any) -> list[Path]:
        """Write the films of this run below ``media/`` and return them."""
        from . import film

        settings = self.settings
        assert settings is not None
        coords, names = list(self.problem.coords), list(self.problem.fields)
        _, across, held = self.plane()
        shape = [len(self.grid[c]) for c in across]
        truth = None if self.truth is None else self._on_plane(self.truth, across, held)
        folder = Path(ctx.out_dir) / "media"
        stem = _safe(settings.case or settings.problem)

        def caption_of(kept: dict[str, float]) -> str:
            fixed = [f"{k} = {v:.3g}" for k, v in kept.items()]
            return " · ".join([settings.case or settings.problem, settings.architecture, *fixed])

        caption = caption_of(held)
        written: list[Path] = []
        if len(self.snapshots) > 1:
            steps = [f"training step {step}" for step, _ in self.snapshots]
            frames = np.stack([values.reshape(*shape, -1) for _, values in self.snapshots])
            if len(across) == 1:
                written.append(
                    film.make(
                        folder / f"{stem}-training",
                        "curve",
                        frames,
                        truth,
                        x=self.grid[across[0]],
                        labels=steps,
                        names=names,
                        axis=across[0],
                        caption=caption,
                    )
                )
            else:
                for index, name in enumerate(names[:3]):
                    written.append(
                        film.make(
                            folder / f"{stem}-{_safe(name)}-training",
                            "field",
                            frames[..., index],
                            None if truth is None else truth[..., index],
                            x=self.grid[across[0]],
                            y=self.grid[across[1]],
                            labels=steps,
                            name=name,
                            axes=(across[0], across[1]),
                            caption=caption,
                        )
                    )
        space, time_coord, time_as_axis = layout(coords)
        moving = time_coord
        if moving is None and len(space) >= 2 and (time_as_axis or len(space) == 3):
            moving = space[-1]  # time drawn as an axis, or the third space axis of a volume
        if moving is not None and (self.model is not None or self.solution is not None):
            still = {k: v for k, v in held.items() if k != moving}
            written += self._time_film(ctx, moving, caption_of(still))
        return written

    def _time_film(self, ctx: Any, moving: str, caption: str) -> list[Path]:
        """The trained field over time (or over the last axis of an ``x, t`` problem)."""
        from . import film

        settings = self.settings
        assert settings is not None
        coords, names = list(self.problem.coords), list(self.problem.fields)
        shape = [len(self.grid[c]) for c in coords]
        predicted = self._predict(points(self.grid)).reshape(*shape, -1)
        truth = None if self.truth is None else self.truth.reshape(*shape, -1)
        rest = [c for c in coords if c != moving]
        shown = rest[:2]
        folder = Path(ctx.out_dir) / "media"
        stem = _safe(settings.case or settings.problem)

        def frames(values: np.ndarray) -> np.ndarray:
            array = values
            for index in reversed(range(len(coords))):
                name = coords[index]
                if name != moving and name not in shown:
                    array = np.take(array, self._cut(name), axis=index)
            kept = [c for c in coords if c == moving or c in shown]
            order = [kept.index(moving)] + [kept.index(c) for c in shown]
            return np.moveaxis(array, order, list(range(len(order))))

        p, t = frames(predicted), None if truth is None else frames(truth)
        labels = [f"{moving} = {value:.3f}" for value in self.grid[moving]]
        if len(shown) == 1:
            return [
                film.make(
                    folder / f"{stem}-over-{_safe(moving)}",
                    "curve",
                    p,
                    t,
                    x=self.grid[shown[0]],
                    labels=labels,
                    names=names,
                    axis=shown[0],
                    caption=caption,
                    fps=24,
                )
            ]
        return [
            film.make(
                folder / f"{stem}-{_safe(name)}-over-{_safe(moving)}",
                "field",
                p[..., index],
                None if t is None else t[..., index],
                x=self.grid[shown[0]],
                y=self.grid[shown[1]],
                labels=labels,
                name=name,
                axes=(shown[0], shown[1]),
                caption=caption,
                fps=24,
            )
            for index, name in enumerate(names[:3])
        ]

    # -- stages ---------------------------------------------------------------------------

    def prepare(self, ctx: Any) -> None:
        """Write the problem and the reference solution on the evaluation grid."""
        settings = self.setup(ctx)
        folder = self._data_dir(ctx)
        record = describe(self.problem)
        record["grid"] = {k: int(len(v)) for k, v in self.grid.items()}
        started = time.perf_counter()
        truth, detail = None, {}
        if self.exact is not None:
            method = "analytic"
            truth, detail = self.exact(points(self.grid)), {"solution": f"case {settings.case}"}
        else:
            solution, method = reference_solution(self.problem, settings.reference)
            if solution is not None:
                truth, detail = solution.predict(points(self.grid)), dict(solution.info or {})
        if truth is None:
            record["reference"] = {"method": None, "reason": method}
        else:
            arrays: dict[str, Any] = {f"axis_{k}": v for k, v in self.grid.items()}
            arrays["values"] = truth.astype(np.float64)
            with (folder / "reference.npz").open("wb") as handle:
                np.savez_compressed(handle, **arrays)
            self.truth, self.reference_method = truth, method
            record["reference"] = {
                "method": method,
                "detail": detail,
                "seconds": round(time.perf_counter() - started, 3),
                "points": int(len(truth)),
            }
        (folder / "problem.json").write_text(json.dumps(record, indent=1, default=str))
        for path in (folder / "problem.json", folder / "reference.npz"):
            if path.is_file():
                ctx.artifact(path, name=f"data/{path.name}")
        ctx.log({"prepare/reference_points": float(0 if self.truth is None else len(self.truth))})

    def _load_reference(self, ctx: Any) -> None:
        if self.truth is not None:
            return
        path = Path(ctx.out_dir) / "data" / "reference.npz"
        record = Path(ctx.out_dir) / "data" / "problem.json"
        if path.is_file():
            with np.load(path) as store:
                self.truth = store["values"]
                self.grid = {k[5:]: store[k] for k in store.files if k.startswith("axis_")}
                self.grid = {c: self.grid[c] for c in self.problem.coords}
            if record.is_file():
                self.reference_method = (json.loads(record.read_text()).get("reference") or {}).get(
                    "method"
                ) or ""

    def train(self, ctx: Any) -> None:
        """Train with ``pinneapple.solve``; a classical method is solved here instead."""
        import pinneapple as pp  # pyright: ignore[reportMissingImports]

        settings = self.setup(ctx)
        if settings.method != "pinn":
            started = time.perf_counter()
            self.solution = pp.solve(self.problem, method=settings.method, **settings.options)
            ctx.log({"train/solve_seconds": time.perf_counter() - started})
            return
        self._train_pinn(ctx, settings)

    def _train_pinn(self, ctx: Any, settings: Settings) -> None:
        import pinneapple as pp  # pyright: ignore[reportMissingImports]
        import torch

        resources = ctx.resources
        distributed = resources.distribution == "processes" and resources.world_size > 1
        rank = int(resources.rank)
        device = resources.device
        if device == "cuda" and distributed:
            device = f"cuda:{rank % max(torch.cuda.device_count(), 1)}"
        if distributed and not torch.distributed.is_initialized():
            torch.distributed.init_process_group(
                backend="nccl" if device.startswith("cuda") else "gloo",
                rank=rank,
                world_size=int(resources.world_size),
            )
        resume = _read_checkpoint(ctx.resume_from)
        done = int(resume["metadata"].get("step", 0)) if resume else 0
        remaining = max(int(settings.epochs) - done, 0)
        every = settings.checkpoint_every or max(int(settings.epochs) // 10, 1)
        interval = float(settings.log_seconds)
        # most of what a film of the training shows happens early
        frames = max(int(settings.film_frames), 2)
        film_steps = set((np.geomspace(1, max(remaining, 1), frames).astype(int) - 1).tolist())
        film_points = self.plane()[0]
        state: dict[str, Any] = {
            "step": done,
            "wrapped": None,
            "started": time.perf_counter(),
            "logged": 0.0,
        }

        dimensionless = settings.training == "scaled"
        plateau = scaling.Plateau(window=settings.window)
        seen: dict[str, Any] = {}

        def average(value: Any) -> float:
            if distributed:  # every process has to come to the same decision
                value = value.detach().clone()
                torch.distributed.all_reduce(value)
                value = value / int(resources.world_size)
            return float(value)

        def begin(model: Any, batch: Any, compiled: Any) -> None:
            if resume:
                model.load_state_dict(resume["state_dict"])
            net = self._spread(model, resources, distributed, device)
            self.model, state["wrapped"], state["loss"] = model, net, None
            if dimensionless:
                kept = (resume or {}).get("metadata", {}).get("scaling")
                if kept:  # a continued training keeps the scales its weights belong to
                    self.scaling = scaling.Scaling.from_dict(kept)
                if self.scaling is None:
                    self.scaling = self._measure(ctx, compiled, batch, rank)
                self.model = scaling.wrap(model, self.scaling)
                state["wrapped"] = scaling.wrap(net, self.scaling)
                state["loss"] = scaling.scaled_loss(
                    compiled.compile_problem, compiled.spec, self.scaling, compiled.weights
                )

        def on_loss(model: Any, y_hat: Any, batch: Any, compiled: Any) -> Any:
            if state["wrapped"] is None:
                begin(model, batch, compiled)
            if rank == 0 and settings.film and (state["step"] - done) in film_steps:
                self.snapshots.append((state["step"], self._predict(film_points, keep_mode=True)))
            if state["loss"] is None:
                out = compiled(state["wrapped"], y_hat, batch)
            else:
                out = state["loss"](state["wrapped"], batch)
            state["step"] += 1
            step = state["step"]
            self.steps_done = step
            optimizer = seen.get("optimizer")
            if rank == 0:
                now = time.perf_counter()
                if now - state["logged"] >= interval or step == settings.epochs:
                    state["logged"] = now
                    self.last_losses = scalars(out)
                    if self.first_loss is None:
                        self.first_loss = self.last_losses.get("train/loss")
                    elapsed = now - state["started"]
                    values = dict(self.last_losses)
                    values["train/steps_per_s"] = (step - done) / max(elapsed, 1e-9)
                    if optimizer is not None:
                        values["train/lr"] = float(optimizer.param_groups[0]["lr"])
                    ctx.log(values, step=step)
                    ctx.progress(step / max(settings.epochs, 1), f"step {step}/{settings.epochs}")
                if step % every == 0 and step < settings.epochs:
                    self._checkpoint(ctx, step)
            if ctx.should_stop():
                raise Stop
            if dimensionless:
                verdict = plateau.step(out["total"].detach(), average)
                if verdict == "lower" and optimizer is not None:
                    for group in optimizer.param_groups:
                        group["lr"] *= 0.3
                elif verdict == "converged":
                    raise Converged
            return out

        options = dict(settings.options)
        if self.source:
            options["ctx"] = {**dict(options.get("ctx") or {}), **self.source}
        options.update(
            architecture=settings.architecture,
            epochs=remaining,
            lr=settings.lr,
            n_collocation=collocation(self.problem, settings.n_collocation),
            seed=settings.seed + rank,
            device=device,
            cache_derivatives=settings.cache_derivatives,
        )
        if settings.hidden_dim is not None:
            options["hidden_dim"] = settings.hidden_dim
        if settings.n_layers is not None:
            options["n_layers"] = settings.n_layers
        if settings.weights:
            from pinneapple_physics.pinn_solver.compiler.loss import (  # pyright: ignore[reportMissingImports]
                LossWeights,
            )

            options["weights"] = LossWeights(**settings.weights)
        stopped = False
        try:
            with (
                observed_losses(on_loss),
                seen_optimizer(seen),
                default_dtype(resources.precision),
            ):
                solution = pp.solve(self.problem, method="pinn", **options)
            if self.model is None:
                # this PINNeAPPle trains without the loss this module observes: the curve is
                # reported after the fact, from the history the solve returned
                self.model = solution.model
                for step, loss in enumerate(solution.history.get("loss", []), start=done + 1):
                    ctx.log({"train/loss": float(loss)}, step=step)
                self.steps_done = done + remaining
        except Stop:
            stopped = True
        except Converged:
            self.converged = True
        finally:
            if distributed and torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
        if rank == 0 and self.model is not None:
            if settings.film:
                self.snapshots.append((self.steps_done, self._predict(film_points)))
            self._checkpoint(ctx, self.steps_done, final=not stopped)

    def _measure(self, ctx: Any, compiled: Any, batch: Any, rank: int) -> scaling.Scaling:
        """Measure the problem's own sizes on the first batch and record them."""
        plain = compiled.compile_problem(compiled.spec)
        found = scaling.measure(
            plain, compiled.spec, batch, dict(getattr(compiled.spec, "field_ranges", None) or {})
        )
        if rank == 0:
            path = self._data_dir(ctx) / "scaling.json"
            record = {"scaling": found.to_dict(), "pinneapple": scaling.report(found)}
            path.write_text(json.dumps(record, indent=1))
            ctx.artifact(path, name="data/scaling.json")
            sizes = ", ".join(f"{k} {c:.3g} ± {w:.3g}" for k, (c, w) in found.fields.items())
            print(f"dimensionless training: {sizes}", flush=True)
            if found.undriven:
                print(f"nothing in the problem drives {', '.join(found.undriven)}", flush=True)
        return found

    def _spread(self, model: Any, resources: Any, distributed: bool, device: str) -> Any:
        """The module the loss is evaluated on: the model itself, or the model over GPUs."""
        import torch

        if distributed:
            for parameter in model.parameters():
                torch.distributed.broadcast(parameter.data, src=0)
            ids = [torch.device(device).index] if device.startswith("cuda") else None
            return torch.nn.parallel.DistributedDataParallel(model, device_ids=ids)
        if resources.distribution == "devices" and len(resources.devices) > 1:
            from pinneapple_neural.trainer.parallel import wrap_data_parallel  # pyright: ignore[reportMissingImports]

            return wrap_data_parallel(model, device_ids=list(resources.devices))
        return model

    def _checkpoint(self, ctx: Any, step: int, final: bool = False) -> None:
        folder = Path(ctx.checkpoint_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / ("final.pt" if final else f"step-{step:07d}.pt")
        settings = self.settings
        assert settings is not None
        metadata = {
            "step": int(step),
            "problem": settings.problem,
            "preset": settings.preset,
            "architecture": settings.architecture,
            "coords": list(self.problem.coords),
            "fields": list(self.problem.fields),
            "training": settings.training,
        }
        self._save(path, metadata)
        ctx.checkpoint(path, step=step, metrics=dict(self.last_losses), best=final)

    def _save(self, path: Path, metadata: dict[str, Any]) -> None:
        """Write PINNeAPPle's checkpoint of the network; the scales go into its metadata."""
        net = self.model
        if self.scaling is not None:
            net = self.model.net
            metadata = {**metadata, "scaling": self.scaling.to_dict()}
        if hasattr(net, "save_checkpoint"):
            net.save_checkpoint(str(path), metadata=metadata)
        else:
            import torch

            torch.save({"state_dict": net.state_dict(), "metadata": metadata}, path)

    def load(self, ctx: Any) -> None:
        """Rebuild the model from a checkpoint of an earlier run."""
        import pinneapple as pp  # pyright: ignore[reportMissingImports]

        self.setup(ctx)
        if ctx.checkpoint_path is None:
            raise FileNotFoundError("this run has no checkpoint to load")
        net = pp.load_checkpoint(str(ctx.checkpoint_path))
        metadata = dict(getattr(net, "checkpoint_metadata", None) or {})
        if ctx.resources.device != "cpu":
            net.to(ctx.resources.device)
        self.model = net
        if metadata.get("scaling"):
            self.scaling = scaling.Scaling.from_dict(metadata["scaling"])
            self.model = scaling.wrap(net, self.scaling)
        self.steps_done = int(metadata.get("step", 0))

    def evaluate(self, ctx: Any) -> dict[str, float]:
        """Errors against the reference on the evaluation grid, and the final losses."""
        self.setup(ctx)
        if int(ctx.resources.rank) != 0:
            return {}  # with one process per GPU, the first one evaluates
        self._load_reference(ctx)
        metrics: dict[str, float] = {}
        for name, value in self.last_losses.items():
            metrics["eval/final_" + name.removeprefix("train/")] = value
        final = self.last_losses.get("train/loss")
        if final is not None and self.first_loss is not None:
            metrics["eval/loss_fell"] = self.first_loss / max(final, 1e-30)
        if self.scaling is not None and self.last_losses:
            # every term is relative to its own size: the root is a fraction of that size
            terms = [v for k, v in self.last_losses.items() if k.startswith("train/loss_")]
            metrics["eval/residual_level"] = math.sqrt(max(terms, default=0.0))
        metrics["eval/steps"] = float(self.steps_done)
        metrics["eval/converged"] = float(self.converged)
        started = time.perf_counter()
        grid_points = points(self.grid)
        predicted = self._predict(grid_points)
        metrics["eval/infer_us_per_point"] = (
            (time.perf_counter() - started) / len(grid_points) * 1e6
        )
        report: dict[str, Any] = {"reference": self.reference_method or None, "fields": {}}
        if self.truth is not None and self.truth.shape == predicted.shape:
            from pinneapple_physics import metrics as measures  # pyright: ignore[reportMissingImports]

            def norm(a: np.ndarray) -> float:
                return float(np.linalg.norm(a))

            error = predicted - self.truth
            metrics["eval/rel_l2"] = norm(error) / max(norm(self.truth), 1e-30)
            metrics["eval/rmse"] = float(np.sqrt(np.mean(error**2)))
            metrics["eval/max_abs"] = float(np.max(np.abs(error)))
            for index, name in enumerate(self.problem.fields):
                p, t = predicted[:, index], self.truth[:, index]
                row = {
                    "rel_l2": float(np.ravel(measures.relative_l2(p, t))[0]),
                    "rmse": float(np.ravel(measures.rmse(p, t))[0]),
                    "max_abs": float(np.ravel(measures.max_abs(p, t))[0]),
                    "r2": float(np.ravel(measures.r2(p, t))[0]),
                }
                report["fields"][name] = row
                if len(self.problem.fields) > 1:
                    for key, value in row.items():
                        if math.isfinite(value):
                            metrics[f"eval/{name}/{key}"] = value
                elif math.isfinite(row["r2"]):
                    metrics["eval/r2"] = row["r2"]
        report["training"] = self.settings.training if self.settings else ""
        report["verdict"] = verdict(metrics, self.scaling)
        report["metrics"] = metrics
        print(f"verdict: {report['verdict']}", flush=True)
        (Path(ctx.out_dir) / "evaluation.json").write_text(json.dumps(report, indent=1))
        ctx.artifact(Path(ctx.out_dir) / "evaluation.json", name="evaluation.json")
        return metrics

    def infer(self, ctx: Any, inputs: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """Fields at given points: ``x`` of shape ``(N, n_coords)``, or one array per
        coordinate name. Returns one array per field."""
        self.setup(ctx)
        coords = list(self.problem.coords)
        if "x" in inputs and np.ndim(inputs["x"]) == 2 and np.shape(inputs["x"])[1] == len(coords):
            x = np.asarray(inputs["x"], dtype=np.float64)
        elif all(c in inputs for c in coords):
            x = np.stack(
                [np.ravel(np.asarray(inputs[c], dtype=np.float64)) for c in coords], axis=1
            )
        else:
            raise ValueError(
                f"inputs: give x of shape (N, {len(coords)}) or one array per coordinate {coords}"
            )
        y = self._predict(x)
        return {name: y[:, i] for i, name in enumerate(self.problem.fields)}

    def export(self, ctx: Any, format: str) -> list[Path]:
        """``native``: the PINNeAPPle checkpoint. ``onnx`` and ``torchscript``: the network
        from points to fields. ``fields``: the evaluation grid as CSV and NPZ."""
        import torch
        from pinneapple_tools import model_export  # pyright: ignore[reportMissingImports]

        self.setup(ctx)
        folder = Path(ctx.export_dir) / format
        folder.mkdir(parents=True, exist_ok=True)
        coords, fields = list(self.problem.coords), list(self.problem.fields)
        inputs = [
            {"name": "x", "dtype": "float32", "shape": ["batch", len(coords)], "axes": coords}
        ]
        outputs = [
            {"name": "y", "dtype": "float32", "shape": ["batch", len(fields)], "axes": fields}
        ]
        if format == "fields":
            grid_points = points(self.grid)
            values = self._predict(grid_points)
            csv = model_export.export_csv(
                grid_points,
                values,
                str(folder / "fields.csv"),
                coord_names=coords,
                field_names=fields,
            )
            npz = model_export.export_npz(
                grid_points,
                values,
                str(folder / "fields.npz"),
                coord_names=coords,
                field_names=fields,
            )
            return [Path(csv), Path(npz)]
        settings = self.settings
        assert settings is not None
        if self.model is None:
            raise Unsupported(f"method {settings.method!r} has no network to export")
        model = _plain(copy.deepcopy(self.model).cpu().float()).eval()
        example = torch.zeros(4, len(coords), dtype=torch.float32)
        if format == "native":
            path = folder / "model.pt"
            self._save(path, {"problem": settings.problem})
            about: dict[str, Any] = {
                "problem": describe(self.problem),
                "load": "pinneapple.load_checkpoint",
            }
            if self.scaling is not None:
                about["scaling"] = self.scaling.to_dict()
                about["use"] = "fields = offset + size * network((coordinates - centre) / width)"
            (folder / "model.json").write_text(json.dumps(about, indent=1))
            return [path, folder / "model.json"]
        if format == "onnx":
            path = Path(
                model_export.export_onnx(
                    model,
                    str(folder / "model.onnx"),
                    example,
                    input_names=["x"],
                    output_names=["y"],
                )
            )
        elif format == "torchscript":
            if not hasattr(torch.jit, "trace"):
                raise Unsupported(
                    f"PyTorch {torch.__version__} has no TorchScript; export onnx instead"
                )
            path = Path(model_export.export_torchscript(model, str(folder / "model.ts"), example))
        else:
            raise Unsupported(f"export format {format!r}")
        ctx.exported(path, format, inputs=inputs, outputs=outputs)
        return []

    def visualise(self, ctx: Any) -> None:
        """The predicted fields on the evaluation grid, with the reference where there is one."""
        self.setup(ctx)
        self._load_reference(ctx)
        coords = list(self.problem.coords)
        shape = tuple(len(self.grid[c]) for c in coords)
        predicted = self._predict(points(self.grid)).reshape(*shape, -1)
        truth = None if self.truth is None else self.truth.reshape(*shape, -1)
        space, time_coord, _ = layout(coords)
        order = ([coords.index(time_coord)] if time_coord else []) + [
            coords.index(c) for c in space
        ]
        # a problem with more than three space coordinates is shown at the middle of the rest
        rest = [i for i in range(len(coords)) if i not in order]

        def arrange(values: np.ndarray, index: int) -> np.ndarray:
            array = values[..., index]
            for axis in sorted(rest, reverse=True):
                array = np.take(array, array.shape[axis] // 2, axis=axis)
            kept = [i for i in range(len(coords)) if i not in rest]
            return np.transpose(array, [kept.index(i) for i in order])

        names = list(self.problem.fields)
        fields = {_safe(n): arrange(predicted, i) for i, n in enumerate(names)}
        reference = (
            None if truth is None else {_safe(n): arrange(truth, i) for i, n in enumerate(names)}
        )
        ctx.fields(
            _safe((self.settings.case or self.settings.problem) if self.settings else "fields"),
            kind="grid",
            fields=fields,
            reference=reference,
            coords={axis: self.grid[c] for axis, c in zip("xyz", space, strict=False)},
            times=None if time_coord is None else self.grid[time_coord],
            meta=sample_meta(
                space,
                time_coord,
                {
                    coords[i]: float(self.grid[coords[i]][len(self.grid[coords[i]]) // 2])
                    for i in rest
                },
                self.reference_method,
            ),
        )
        if self.settings is not None and self.settings.film:
            for path in self.films(ctx):
                ctx.artifact(path, name=f"media/{path.name}")
        if self.settings is not None and self.settings.poster and self.model is not None:
            for path in self.posters(ctx):
                ctx.artifact(path, name=f"media/{path.name}")

    def posters(self, ctx: Any) -> list[Path]:
        """The learned field as a still and a loop without text, below ``media/``."""
        from . import poster

        settings = self.settings
        assert settings is not None
        space, time_coord, _ = layout(list(self.problem.coords))
        if len(self.problem.coords) - (time_coord is not None) > 3 or len(space) < 2:
            return []
        if time_coord is not None and len(space) == 3:
            return []
        fields = tuple(self.problem.fields)
        paired = (
            len(fields) == 2
            and fields[0][:-1] == fields[1][:-1]
            and (fields[0][-1] + fields[1][-1] == "ri")
        )
        wave = "complex" if paired else "real" if self.problem.pde.kind == "helmholtz" else ""
        show = poster.scene(
            self._predict,
            {c: (float(v[0]), float(v[-1])) for c, v in self.grid.items()},
            space,
            time_coord,
            wave,
            next(self.model.parameters()).device,
            poster.Look(),
            {"surface": 513, "volume": 161, "times": 91},
        )
        return poster.write(
            Path(ctx.out_dir) / "media",
            _safe(settings.case or settings.problem),
            show,
            poster.Look(),
        )


def verdict(metrics: Mapping[str, float], scales: scaling.Scaling | None = None) -> str:
    """What the numbers of a solve say, in words. A run that ends without an error has not
    solved its problem: in published units a loss of 1e25 that does not fall is a network that
    learned nothing, and a preset without a load has nothing to learn."""
    if scales is not None and scales.constant:
        return "nothing to solve: a constant field already meets the published conditions"
    names = [k for k in metrics if k == "eval/r2" or k.endswith("/r2")]
    error, fell = metrics.get("eval/rel_l2"), metrics.get("eval/loss_fell")
    if error is not None:
        # a field that is nearly constant has a small relative error whatever was learned
        flat = any(metrics[k] < 0.5 for k in names)
        if error <= 0.1 and not flat:
            return "matches the reference"
        return "differs from the reference"
    level = metrics.get("eval/residual_level")
    if level is not None:
        if level <= 0.05:
            return (
                f"meets its equations and conditions to {level:.1%}, no reference to check against"
            )
        return f"does not meet its equations: {level:.0%} of their size is left"
    if fell is None:
        return "not trained"
    if fell >= 100:
        return "loss fell, no reference to check against"
    return "did not learn: the loss hardly fell"


#: Equations whose collocation points are the nodes of a quadrature over the domain.
INTEGRAL_KINDS = frozenset({"fredholm2", "volterra2"})
INTEGRAL_NODES = 256


def collocation(problem: Any, wanted: int) -> int:
    """Points per training step. In an integral equation every point is a quadrature node: the
    residual costs the square of their number, and thousands of random ones in single precision
    coincide, which PINNeAPPle refuses."""
    kind = str(getattr(getattr(problem, "pde", None), "kind", ""))
    return min(int(wanted), INTEGRAL_NODES) if kind in INTEGRAL_KINDS else int(wanted)


def sample_meta(
    space: Sequence[str], time_coord: str | None, fixed: Mapping[str, float], reference: str | None
) -> dict[str, Any]:
    """What a field sample says about its axes. ``time`` is a name the sample format keeps
    for the time axis itself, so the coordinate's name has its own key."""
    return {
        "axes": dict(zip("xyz", space, strict=False)),
        "time_coordinate": time_coord,
        "fixed": dict(fixed),
        "reference": reference or None,
        "framework": "pinneapple",
    }


def _plain(model: Any) -> Any:
    """A module that returns the tensor of a PINNeAPPle model's output (which may be a
    record with the tensor in ``.y``), as exporters need."""
    import torch

    class Plain(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: Any) -> Any:
            y = self.inner(x)
            return getattr(y, "y", y)

    return Plain(model)


@contextlib.contextmanager
def default_dtype(precision: str) -> Iterator[None]:
    """PINNeAPPle builds the network in PyTorch's default precision and samples its points
    in the network's; ``float64`` is therefore set as the default while it solves."""
    import torch

    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64 if precision == "float64" else torch.float32)
    try:
        yield
    finally:
        torch.set_default_dtype(before)


def _safe(name: str) -> str:
    """A field or sample name the viewers accept."""
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)
    return cleaned if cleaned[:1].isalnum() else "f" + cleaned


def _read_checkpoint(path: Any) -> dict[str, Any] | None:
    if path is None or not os.path.isfile(str(path)):
        return None
    import torch

    document = torch.load(str(path), map_location="cpu", weights_only=False)
    document.setdefault("metadata", {})
    return document
