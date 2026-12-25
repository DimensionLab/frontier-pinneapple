# SPDX-License-Identifier: Apache-2.0
"""Running the examples of the PINNeAPPle repository as Frontier runs.

A script runs the way its guide says and the way PINNeAPPle's own example catalogue runs it
(``python examples/... `` from the root of the repository, headless plotting, one thread per
numerical library), with three additions: its console output and its loss are streamed while
it runs, every file it writes is kept with the run, and the numbers it prints are compared
with the ones the PINNeAPPle repository recorded for the same script.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from queue import Empty, Queue
from typing import Any

from . import instrument, invocations, requirements

SKIP_DIRS = frozenset(
    {".git", "lab", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
)
FIGURES = frozenset({".png", ".gif", ".jpg", ".jpeg", ".svg"})
VIDEOS = frozenset({".mp4", ".webm", ".mov"})
MAX_STDOUT_METRICS = 40
MAX_JSON_METRICS = 60

# The rule PINNeAPPle's example catalogue uses for "name: value" lines (last value wins).
_METRIC_LINE = re.compile(
    r"^[\s\-*>→|]*([A-Za-z][\w .,/()²³%-]{1,48}?)\s*[:=]\s*"
    r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([A-Za-z%°/²³]{0,8})\s*$"
)
# A progress line: "epoch 200 | loss 1.2e-3 | pde=..." in the spellings the examples use.
_STEP = re.compile(r"\b(?:epoch|ep|step|iter|iteration|it)\b\s*[=:#]?\s*\[?\s*(\d+)", re.IGNORECASE)
_PAIR = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_./]{0,31})\s*[=:]?\s+?([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)\b"
)
_PAIR_STRICT = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_./]{0,31})\s*[=:]\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
)
_STEP_WORDS = frozenset({"epoch", "ep", "step", "iter", "iteration", "it", "epochs", "steps"})


def stdout_metrics(text: str, limit: int = MAX_STDOUT_METRICS) -> dict[str, float]:
    """Numbers a script printed as ``name: value`` or ``name = value`` lines.

    PINNeAPPle's own function is used when the installed version has it, so the names agree
    with the ones recorded in its repository; the rule below is the same one.
    """
    try:
        from pinneapple_lab.experiments.examples import _stdout_metrics  # pyright: ignore[reportMissingImports]

        return dict(_stdout_metrics(text, limit))
    except Exception:  # noqa: BLE001 - optional reuse; the fallback is the same rule
        pass
    out: dict[str, float] = {}
    for line in text.splitlines():
        match = _METRIC_LINE.match(line)
        if not match:
            continue
        name = "stdout." + re.sub(r"[^\w]+", "_", match.group(1).strip().lower()).strip("_")
        if name not in out and len(out) >= limit:
            continue
        try:
            out[name] = float(match.group(2))
        except ValueError:
            continue
    return out


def flatten_numbers(obj: Any, prefix: str = "", limit: int = MAX_JSON_METRICS) -> dict[str, float]:
    """Finite numbers of a JSON document as ``a.b.c`` names, three levels deep."""
    out: dict[str, float] = {}

    def walk(value: Any, name: str, depth: int) -> None:
        if depth > 3 or len(out) >= limit:
            return
        if isinstance(value, dict):
            for key, item in value.items():
                number = isinstance(item, (int, float)) and not isinstance(item, bool)
                walk(item, f"{name}{key}" if number else f"{name}{key}.", depth + 1)
        elif isinstance(value, bool):
            return
        elif isinstance(value, (int, float)) and math.isfinite(value):
            out[name.rstrip(".")] = float(value)

    walk(obj, prefix, 0)
    return out


def progress_metrics(line: str) -> tuple[int, dict[str, float]] | None:
    """Step and named numbers of one console progress line, or ``None``."""
    step = _STEP.search(line)
    if not step:
        return None
    values: dict[str, float] = {}
    for name, number in _PAIR_STRICT.findall(line):
        key = name.strip("./").lower()
        if key in _STEP_WORDS or not key:
            continue
        try:
            value = float(number)
        except ValueError:
            continue
        if math.isfinite(value):
            values[f"script/{key}"] = value
    if not values:
        for name, number in _PAIR.findall(line[step.end() :]):
            key = name.strip("./").lower()
            if key in _STEP_WORDS:
                continue
            try:
                value = float(number)
            except ValueError:
                continue
            if math.isfinite(value):
                values[f"script/{key}"] = value
    return (int(step.group(1)), values) if values else None


def walk(tree: Path) -> dict[str, tuple[int, int]]:
    """Every file below ``tree`` with its modification time and size."""
    files: dict[str, tuple[int, int]] = {}
    for folder, names, filenames in os.walk(tree):
        names[:] = [n for n in names if n not in SKIP_DIRS]
        for filename in filenames:
            path = os.path.join(folder, filename)
            try:
                stat = os.stat(path)
            except OSError:
                continue
            files[path] = (stat.st_mtime_ns, stat.st_size)
    return files


@dataclass
class ScriptResult:
    """What one script did."""

    script: str
    status: str = "ok"  # ok | failed | timeout | stopped | needs
    args: list[str] = field(default_factory=list)
    before: list[str] = field(default_factory=list)  # preparation steps that ran
    note: str = ""  # what a reader of its numbers has to know
    exit_code: int | None = None
    seconds: float = 0.0
    steps: int = 0
    loss_first: float | None = None
    loss_last: float | None = None
    gpus_visible: int = 0
    gpus_used: int = 0
    gpu_peak_gb: float = 0.0
    files: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    error: str = ""
    installed: list[str] = field(default_factory=list)
    needs: str = ""  # a module the script imports that is not installed

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def environment(tree: Path, events: Path, params: Mapping[str, Any]) -> dict[str, str]:
    """The environment a script runs in."""
    env = dict(os.environ)
    threads = str(int(params.get("threads", 1)))
    env.update(
        MPLBACKEND="Agg",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS=threads,
        MKL_NUM_THREADS=threads,
        PYTHONPATH=os.pathsep.join(p for p in (str(tree), env.get("PYTHONPATH", "")) if p),
    )
    env[instrument.EVENTS] = str(events)
    programs = requirements.ffmpeg_folder(events.parent / "bin")
    if programs:
        env["PATH"] = os.pathsep.join([programs, env.get("PATH", "")])
    for key, value in dict(params.get("env") or {}).items():
        env[str(key)] = str(value)
    return env


def _kill(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _pump(stream: Any, lines: Queue[str | None]) -> None:
    for raw in iter(stream.readline, b""):
        lines.put(raw.decode("utf-8", "replace").rstrip("\n"))
    lines.put(None)


def run_script(
    tree: Path,
    script: str,
    *,
    args: Iterable[str] = (),
    params: Mapping[str, Any] | None = None,
    work_dir: Path,
    log: Callable[[Mapping[str, float], int | None], None] = lambda values, step: None,
    should_stop: Callable[[], bool] = lambda: False,
    echo: Callable[[str], None] | None = lambda line: print(line, flush=True),
    timeout_s: float = 3600.0,
    collect: bool | Path = True,
    processes: int = 0,
) -> tuple[ScriptResult, str]:
    """Run ``script`` (a path relative to ``tree``) and return its result and its console text.

    ``log(values, step)`` receives the loss the instrumentation saw and the numbers of the
    progress lines the script printed. With ``collect`` the files the script wrote or changed
    are listed in ``result.files`` (paths relative to ``tree``); a folder given as ``collect``
    limits the search to that folder, which is how scripts running side by side keep their
    files apart. ``processes`` starts the script with PyTorch's launcher, one process each.
    """
    params = params or {}
    path = tree / script
    if not path.is_file():
        raise FileNotFoundError(f"{script} is not in the PINNeAPPle source tree {tree}")
    work_dir.mkdir(parents=True, exist_ok=True)
    events = work_dir / (re.sub(r"[^\w]+", "_", script) + ".events.jsonl")
    events.unlink(missing_ok=True)
    scope = tree if collect is True else collect
    before = walk(scope) if scope else {}
    launcher = ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={processes}"]
    command = [sys.executable, *(launcher if processes else []), "-m"]
    command += ["frontier_pinneapple.instrument", str(path), *map(str, args)]
    result = ScriptResult(script=script)
    started = time.monotonic()
    proc = subprocess.Popen(  # noqa: S603 - the script is the example the user chose to run
        command,
        cwd=tree,
        env=environment(tree, events, params),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    lines: Queue[str | None] = Queue()
    threading.Thread(target=_pump, args=(proc.stdout, lines), daemon=True).start()
    console: list[str] = []
    offset = 0
    printed_keys: set[str] = set()

    def read_events() -> None:
        nonlocal offset
        if not events.is_file():
            return
        with events.open("r", encoding="utf-8") as handle:
            handle.seek(offset)
            chunk = handle.read()
            offset = handle.tell()
        for row in chunk.splitlines():
            try:
                event = json.loads(row)
            except ValueError:
                continue
            if event.get("event") == "metrics":
                values = event.get("values") or {}
                loss = values.get("train/loss")
                if loss is not None:
                    if result.loss_first is None:
                        result.loss_first = float(loss)
                    result.loss_last = float(loss)
                result.steps = max(result.steps, int(event.get("step") or 0))
                if values:
                    log(values, int(event.get("step") or 0))
            elif event.get("event") == "summary":
                result.steps = max(result.steps, int(event.get("steps") or 0))
                result.gpus_visible = int(event.get("gpus_visible") or 0)
                result.gpus_used = int(event.get("gpus_used") or 0)
                peaks = event.get("gpu_peak_bytes") or [0]
                result.gpu_peak_gb = max(peaks) / 2**30

    open_stream = True
    checked = started
    min_free = float(params.get("min_free_gb", 5.0)) * 2**30
    while open_stream or proc.poll() is None:
        try:
            line = lines.get(timeout=0.25)
        except Empty:
            line = ""
        if line is None:
            open_stream = False
        elif line:
            console.append(line)
            if echo is not None:
                echo(line)
            parsed = progress_metrics(line)
            if parsed is not None:
                step, values = parsed
                fresh = {
                    k: v for k, v in values.items() if k in printed_keys or len(printed_keys) < 24
                }
                printed_keys.update(fresh)
                if fresh:
                    log(fresh, step)
        read_events()
        if proc.poll() is None:
            now = time.monotonic()
            if now - started > timeout_s:
                result.status = "timeout"
                _kill(proc)
            elif should_stop():
                result.status = "stopped"
                _kill(proc)
            elif now - checked > 5.0:
                checked = now
                if shutil.disk_usage(tree).free < min_free:
                    result.status = "failed"
                    result.error = f"stopped: less than {min_free / 2**30:.0f} GB of disk left"
                    _kill(proc)
    proc.wait()
    read_events()
    result.seconds = round(time.monotonic() - started, 2)
    result.exit_code = proc.returncode
    if result.status == "ok" and proc.returncode != 0:
        result.status = "failed"
    text = "\n".join(console)
    if result.status != "ok":
        result.error = result.error or " | ".join(ln for ln in console[-6:] if ln.strip())[-600:]
        if result.status == "timeout":
            result.error = f"did not finish in {timeout_s:.0f} s"
    result.metrics = {"script_seconds": result.seconds, "exit_code": float(proc.returncode or 0)}
    if result.status == "timeout":
        result.metrics["exit_code"] = -1.0
    result.metrics.update(stdout_metrics(text))
    if scope:
        after = walk(scope)
        changed = sorted(p for p, stat in after.items() if before.get(p) != stat)
        result.files = [os.path.relpath(p, tree) for p in changed]
        result.metrics["files_produced"] = float(len(changed))
        json_metrics: dict[str, float] = {}
        for name in result.files:
            if not name.endswith(".json") or len(json_metrics) >= MAX_JSON_METRICS:
                continue
            try:
                document = json.loads((tree / name).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            stem = Path(name).stem
            for key, value in flatten_numbers(document).items():
                if len(json_metrics) < MAX_JSON_METRICS:
                    json_metrics[f"{stem}.{key}"] = value
        result.metrics.update(json_metrics)
    return result, text


def run_with_packages(
    tree: Path, script: str, *, install: bool = True, **options: Any
) -> tuple[ScriptResult, str]:
    """:func:`run_script`, run again after installing an optional package the script turned
    out to need (see :mod:`frontier_pinneapple.requirements`), three packages at most."""
    installed: list[str] = []
    result, console = run_script(tree, script, **options)
    while result.status == "failed":
        module = requirements.missing_module(console)
        program = None if module else requirements.missing_program(console)
        if program:
            result.needs = program
            if not install or program in installed or not requirements.install_program(program):
                break
            installed.append(program)
            result, console = run_script(tree, script, **options)
            continue
        if module is None:
            break
        result.needs = module
        if not install or module in installed or len(installed) >= 3:
            break
        if not requirements.install(module):
            break
        installed.append(module)
        result, console = run_script(tree, script, **options)
    result.installed = installed
    if result.needs and result.status == "failed":
        hint = requirements.requirement(result.needs)
        if result.needs in requirements.PROGRAMS:
            hint = None
        result.error = (
            f"needs the Python package {hint}" if hint else f"needs the module {result.needs}"
        ) + f" | {result.error}"
    elif result.status == "ok":
        result.needs = ""
    return result, console


def start(
    tree: Path, script: str, *, params: Mapping[str, Any], timeout_s: float, **options: Any
) -> tuple[ScriptResult, str]:
    """Run an example script the way :mod:`frontier_pinneapple.invocations` says: prepare
    its input, then run it with its arguments. ``timeout_s`` holds for each of them."""
    how = invocations.invocation(tree, script, params)
    if how.needs:
        return ScriptResult(script=script, status="needs", error=f"needs {how.needs}"), ""
    if how.env:
        params = {**params, "env": {**how.env, **dict(params.get("env") or {})}}
    options = {**options, "params": params, "timeout_s": timeout_s}
    done: list[str] = []
    seconds = 0.0
    try:
        for step in how.before:
            if (tree / step.makes).exists():
                continue
            if step.fetch:
                print(f"fetching {step.fetch}", flush=True)
                invocations.fetch(tree, step)
                done.append(step.fetch)
                continue
            name, *args = invocations.resolve(tree, step.run)
            print(f"first: {name} {' '.join(args)}", flush=True)
            result, console = run_with_packages(tree, name, args=args, **options)
            seconds += result.seconds
            done.append(" ".join([name, *args]))
            if result.status != "ok":
                result.script, result.before = script, done
                result.error = f"its preparation {name} {result.status}: {result.error}"
                return result, console
        arguments = invocations.resolve(tree, how.args)
    except OSError as exc:
        error = f"its input could not be prepared: {exc}"
        return ScriptResult(script=script, status="failed", before=done, error=error), ""
    result, console = run_with_packages(
        tree, script, args=arguments, processes=how.processes, **options
    )
    result.args, result.before, result.note = arguments, done, how.note
    if how.note:
        print(f"note: {how.note}", flush=True)
    result.metrics["preparation_seconds"] = round(seconds, 2)
    return result, console


def keep_files(tree: Path, files: Iterable[str], target: Path, max_mb: float = 256.0) -> list[str]:
    """Copy the files a script produced below ``target``; returns the ones kept.

    Figures and videos go first, then the rest by size, until ``max_mb`` is reached; a file
    that does not fit is left out and named in ``target/left-out.json``.
    """
    budget = int(max_mb * 2**20)
    entries = []
    for name in files:
        path = tree / name
        if path.is_file():
            suffix = path.suffix.lower()
            rank = 0 if suffix in FIGURES else 1 if suffix in VIDEOS else 2
            entries.append((rank, path.stat().st_size, name))
    kept: list[str] = []
    left: list[dict[str, Any]] = []
    for _rank, size, name in sorted(entries):
        if size > budget:
            left.append({"file": name, "bytes": size})
            continue
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tree / name, destination)
        budget -= size
        kept.append(name)
    if left:
        target.mkdir(parents=True, exist_ok=True)
        (target / "left-out.json").write_text(json.dumps(left, indent=1))
    return kept


def manifest_of(tree: Path, script: str) -> Path | None:
    """The ``experiment.json`` of the example folder ``script`` belongs to."""
    folder = (tree / script).parent
    while True:
        candidate = folder / "experiment.json"
        if candidate.is_file():
            return candidate
        if folder == tree or folder == folder.parent:
            return None
        folder = folder.parent


def recorded_metrics(tree: Path, script: str) -> list[dict[str, Any]]:
    """The numbers the PINNeAPPle repository recorded for the example ``script`` belongs to.

    Each example folder has an ``experiment.json`` with ``metrics`` (name, value, unit and
    how it was obtained). A metric that names another script as its origin is left out.
    """
    manifest = manifest_of(tree, script)
    if manifest is None:
        return []
    try:
        document = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    listed = document.get("metrics") if isinstance(document, dict) else None
    out: list[dict[str, Any]] = []
    for metric in listed if isinstance(listed, list) else []:
        if not isinstance(metric, dict):
            continue
        value = metric.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        how = str(metric.get("how") or "")
        origin = re.search(r"of (\S+\.py)$", how)
        if not math.isfinite(value) or (origin and origin.group(1) != script):
            continue
        out.append(
            {
                "name": str(metric.get("name")),
                "value": float(value),
                "unit": str(metric.get("unit") or ""),
                "how": how,
            }
        )
    return out


_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?(?![\w.])")
_TIMING = re.compile(
    r"(^|[^a-z])(time|times|seconds?|secs?|elapsed|wall|duration|latency|ms|fps|speedup|"
    r"throughput|files_produced)([^a-z]|$)"
)
MAX_PRODUCED = 200_000


def normal(name: str) -> str:
    """A metric name reduced to lower-case words joined by ``_``."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def significant(value: float) -> int:
    """How many significant digits a recorded number was written with."""
    digits = repr(abs(float(value))).split("e")[0].replace(".", "").strip("0")
    return len(digits)


def produced(
    tree: Path, files: Iterable[str], console: str, metrics: Mapping[str, float]
) -> tuple[dict[str, float], list[float]]:
    """Every number a run produced: by name (the names it printed and the keys of the JSON
    files it wrote) and as a plain sorted list (those, plus every number on its console)."""
    named: dict[str, float] = {}
    values: list[float] = []

    def leaf(path: str, value: float) -> None:
        values.append(value)
        key = normal(path)
        named.setdefault(key, value)
        named.setdefault(normal(path.rsplit(".", 1)[-1]), value)

    def descend(obj: Any, path: str, depth: int) -> None:
        if len(values) >= MAX_PRODUCED or depth > 8:
            return
        if isinstance(obj, dict):
            for key, item in obj.items():
                descend(item, f"{path}.{key}" if path else str(key), depth + 1)
        elif isinstance(obj, list):
            for index, item in enumerate(obj[:2000]):
                descend(item, f"{path}.{index}", depth + 1)
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool) and math.isfinite(obj):
            leaf(path, float(obj))

    for name, value in metrics.items():
        named[normal(name)] = value
        named.setdefault(normal(name.removeprefix("stdout.")), value)
        values.append(value)
    for name in files:
        if name.endswith(".json"):
            try:
                descend(json.loads((tree / name).read_text(encoding="utf-8")), "", 0)
            except (OSError, ValueError):
                continue
    for match in _NUMBER.finditer(console[-2_000_000:]):
        try:
            values.append(float(match.group(0)))
        except ValueError:
            continue
    return named, sorted(v for v in values if math.isfinite(v))


def _nearest(values: list[float], target: float) -> float | None:
    if not values:
        return None
    import bisect

    index = bisect.bisect_left(values, target)
    around = values[max(index - 1, 0) : index + 1]
    return min(around, key=lambda v: abs(v - target))


def compare_recorded(
    named: Mapping[str, float],
    values: list[float],
    recorded: Iterable[Mapping[str, Any]],
    tolerance: float = 0.25,
) -> list[dict[str, Any]]:
    """One row per recorded number, with what this run produced for it.

    ``agrees`` / ``differs``
        The run produced a number under the same name; it is within ``tolerance`` relative
        of the recorded one, or not.
    ``reproduced``
        No number of that name, but the run produced the recorded value itself (to one part
        in a thousand). Only judged for values written with four or more digits, since a
        round number would be found by chance.
    ``not produced``
        The run produced nothing that matches: another script of the example computes it, or
        the result changed.
    ``timing``
        A time, a speed, a count of files or the exit code: listed, not judged.
    """
    rows: list[dict[str, Any]] = []
    for metric in recorded:
        name, reference = str(metric["name"]), float(metric["value"])
        row: dict[str, Any] = {"name": name, "recorded": reference}
        key = normal(name)
        timing = bool(_TIMING.search(key.replace("_", " "))) or metric.get("unit") in ("s", "ms")
        timing = timing or key == "exit_code"  # that a script ended is not a result it computed
        if key in named:
            value = named[key]
            row["measured"] = value
            row["relative_difference"] = abs(value - reference) / max(abs(reference), 1e-12)
            if timing:
                row["status"] = "timing"
            elif abs(value - reference) <= max(tolerance * abs(reference), 1e-9):
                row["status"] = "agrees"
            else:
                row["status"] = "differs"
        elif timing:
            row["status"] = "timing"
        else:
            near = _nearest(values, reference)
            close = near is not None and abs(near - reference) <= 1e-3 * abs(reference)
            if close and significant(reference) >= 4:
                row["measured"] = near
                row["status"] = "reproduced"
            else:
                row["status"] = "not produced"
        rows.append(row)
    return rows


def tally(rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """How many recorded numbers a run agrees with, differs from, or did not produce."""
    out = {"agrees": 0, "reproduced": 0, "differs": 0, "not produced": 0, "timing": 0}
    for row in rows:
        out[str(row["status"])] = out.get(str(row["status"]), 0) + 1
    return out
