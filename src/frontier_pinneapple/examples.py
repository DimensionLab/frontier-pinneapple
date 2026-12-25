# SPDX-License-Identifier: Apache-2.0
"""The stages of a run that executes PINNeAPPle's example scripts: one script, or many."""

from __future__ import annotations

import fnmatch
import json
import os
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from frontier.frameworks import FrameworkError

from . import scripts as runner
from . import upstream
from .cases import CASES
from .invocations import short_flag

MODES = ("solve", "script", "suite", "gallery", "datasets")


def attach(ctx: Any, *paths: Path) -> None:
    """Register files of the run's folder as artifacts under their path in that folder.
    (A run that reports to a server uploads what is registered, not the whole folder.)"""
    root = Path(ctx.out_dir)
    for path in paths:
        if path.is_file():
            ctx.artifact(path, name=path.relative_to(root).as_posix())


def attach_outputs(ctx: Any, folder: Path, names: list[str], limit: int) -> int:
    """Register kept output files, figures and videos first, ``limit`` at most."""
    visual = runner.FIGURES | runner.VIDEOS
    ordered = sorted(names, key=lambda n: (Path(n).suffix.lower() not in visual, n))
    attach(ctx, *[folder / name for name in ordered[:limit]])
    return min(len(ordered), limit)


def cpus(cgroup: Path = Path("/sys/fs/cgroup")) -> int:
    """Processors this process may use. A container sees every processor of its host in
    ``os.cpu_count()``; its share is the quota of its control group (version 2 or 1)."""
    count = os.cpu_count() or 1
    affinity = getattr(os, "sched_getaffinity", None)  # Linux only
    if affinity is not None:
        count = min(count, len(affinity(0)))
    try:
        if (cgroup / "cpu.max").is_file():
            quota, period = (cgroup / "cpu.max").read_text().split()[:2]
        else:
            quota = (cgroup / "cpu/cpu.cfs_quota_us").read_text().strip()
            period = (cgroup / "cpu/cpu.cfs_period_us").read_text().strip()
        if quota != "max" and int(quota) > 0:
            count = min(count, max(int(quota) // int(period), 1))
    except (OSError, ValueError):
        pass
    return count


def shard_of(params: Mapping[str, Any]) -> tuple[int, int]:
    """``params.shard``, ``"2/4"``: part 2 of 4, for runs that share the work between
    machines. ``(1, 1)`` without it."""
    text = str(params.get("shard") or "1/1")
    try:
        index, total = (int(part) for part in text.split("/"))
    except ValueError:
        index, total = 0, 0
    if not 1 <= index <= total:
        raise FrameworkError(f"params.shard {text!r}: write part/parts, for example 2/4")
    return index, total


def split_groups(sizes: Mapping[Any, int], total: int) -> dict[Any, int]:
    """Assign every group to one of ``total`` parts (0-based), the largest groups first,
    each to the part that has the least so far."""
    load = [0] * total
    out: dict[Any, int] = {}
    for key, size in sorted(sizes.items(), key=lambda item: (-item[1], str(item[0]))):
        part = load.index(min(load))
        out[key] = part
        load[part] += size
    return out


def listed_scripts(tree: Path) -> list[str]:
    """Every script an ``experiment.json`` of the tree lists, in the tree's order."""
    out: list[str] = []
    for root in ("examples", "templates", "docs"):
        for manifest in sorted((tree / root).rglob("experiment.json")):
            try:
                document = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for name in document.get("scripts") or []:
                path = manifest.parent / str(name)
                if path.is_file():
                    out.append(path.relative_to(tree).as_posix())
    return list(dict.fromkeys(out))


def grid_arrays(path: Path, limit: int = 4) -> dict[str, np.ndarray]:
    """Arrays of a ``.npy``/``.npz`` file that look like a field on a grid (two or three
    axes of at least eight points, finite numbers)."""
    out: dict[str, np.ndarray] = {}
    try:
        if path.suffix == ".npy":
            loaded = {path.stem: np.load(path, allow_pickle=False)}
        else:
            with np.load(path, allow_pickle=False) as store:
                loaded = {k: store[k] for k in store.files}
    except Exception:  # noqa: BLE001 - a file that cannot be read has no fields to show
        return out
    for name, array in loaded.items():
        if len(out) >= limit:
            break
        if array.dtype.kind not in "fiu" or array.ndim not in (2, 3) or min(array.shape) < 8:
            continue
        if array.size > 64_000_000 or not np.isfinite(array).all():
            continue
        out[name] = np.asarray(array, dtype=np.float32)
    return out


def require_some(rows: list[dict[str, Any]], what: str) -> None:
    """A run over many in which nothing worked has failed, whatever it wrote."""
    if rows and not any(r.get("status") == "ok" for r in rows):
        reasons = [str(r.get("error", "")).strip() for r in rows if r.get("error")]
        common = max(set(reasons), key=reasons.count) if reasons else "no reason was recorded"
        raise FrameworkError(f"none of the {len(rows)} {what} worked: {common[:400]}")


class Script:
    """One example script as a run."""

    def __init__(self) -> None:
        self.tree: Path | None = None
        self.result: runner.ScriptResult | None = None
        self.console = ""
        self.kept: list[str] = []

    def prepare(self, ctx: Any) -> None:
        """Get the PINNeAPPle repository the script belongs to."""
        self.tree = upstream.source_tree(ctx)
        script = str(ctx.params.get("script") or "")
        if not script or not (self.tree / script).is_file():
            raise FrameworkError(
                f"params.script {script!r} is not a file of the PINNeAPPle repository",
                fix="name a script by its path in the repository, "
                "e.g. examples/quickstart/01_first_look.py",
            )
        record = upstream.source_record(self.tree)
        record["script"] = script
        record["recorded_metrics"] = len(runner.recorded_metrics(self.tree, script))
        (Path(ctx.out_dir) / "source.json").write_text(json.dumps(record, indent=1))
        attach(ctx, Path(ctx.out_dir) / "source.json")

    def train(self, ctx: Any) -> None:
        """Run the script; its loss and progress lines are the live metrics."""
        if self.tree is None:
            self.prepare(ctx)
        assert self.tree is not None
        params = ctx.params
        script = str(params["script"])
        out_dir = Path(ctx.out_dir)
        result, console = runner.start(
            self.tree,
            script,
            install=bool(params.get("install_missing", True)),
            params=params,
            work_dir=Path(ctx.work_dir),
            log=lambda values, step: ctx.log(values, step=step),
            should_stop=ctx.should_stop,
            timeout_s=float(params.get("timeout_s", 3600)),
        )
        (out_dir / "console.txt").write_text(console[-2_000_000:], encoding="utf-8")
        self.kept = runner.keep_files(
            self.tree, result.files, out_dir / "outputs", float(params.get("max_output_mb", 256))
        )
        self.result, self.console = result, console
        document = result.to_json()
        document["kept"] = self.kept
        (out_dir / "script.json").write_text(json.dumps(document, indent=1))
        attach(ctx, out_dir / "script.json", out_dir / "console.txt")
        attach_outputs(
            ctx, out_dir / "outputs", self.kept, int(params.get("max_output_files", 200))
        )
        if result.status == "needs":
            raise FrameworkError(f"{script} {result.error}", stage="train")
        if result.status in ("failed", "timeout"):
            raise FrameworkError(f"{script} {result.status}: {result.error}", stage="train")

    def evaluate(self, ctx: Any) -> dict[str, float]:
        """What the script reported, and how it compares with the numbers the PINNeAPPle
        repository recorded for the same script."""
        result = self.result
        if result is None or self.tree is None:
            raise FrameworkError("the script has not run in this process", stage="evaluate")
        metrics: dict[str, float] = {
            "eval/exit_code": float(result.exit_code or 0),
            "eval/seconds": result.seconds,
            "eval/files": float(len(result.files)),
            "eval/steps": float(result.steps),
            "eval/gpus_used": float(result.gpus_used),
        }
        if result.loss_last is not None:
            metrics["eval/loss_last"] = result.loss_last
        for name, value in result.metrics.items():
            if name.startswith("stdout."):
                metrics["script/" + name[len("stdout.") :]] = value
        named, values = runner.produced(self.tree, result.files, self.console, result.metrics)
        rows = runner.compare_recorded(
            named,
            values,
            runner.recorded_metrics(self.tree, result.script),
            float(ctx.params.get("tolerance", 0.25)),
        )
        counts = runner.tally(rows)
        metrics["eval/recorded"] = float(len(rows) - counts["timing"])
        metrics["eval/recorded_agree"] = float(counts["agrees"] + counts["reproduced"])
        metrics["eval/recorded_differ"] = float(counts["differs"])
        (Path(ctx.out_dir) / "recorded.json").write_text(json.dumps(rows, indent=1))
        attach(ctx, Path(ctx.out_dir) / "recorded.json")
        return metrics

    def visualise(self, ctx: Any) -> None:
        """Arrays the script saved that are fields on a grid, as 2D/3D results."""
        if self.tree is None:
            return
        shown = 0
        for name in self.kept:
            path = Path(ctx.out_dir) / "outputs" / name
            if path.suffix not in (".npy", ".npz") or shown >= 6:
                continue
            fields = grid_arrays(path)
            by_shape: dict[tuple[int, ...], dict[str, np.ndarray]] = {}
            for key, array in fields.items():
                by_shape.setdefault(array.shape, {})[key] = array
            for group in by_shape.values():
                sample = "".join(c if c.isalnum() else "-" for c in Path(name).stem)[:48] or "array"
                ctx.fields(
                    f"{sample}-{shown}",
                    kind="grid",
                    fields={("f_" + k if not k[:1].isalpha() else k): v for k, v in group.items()},
                    meta={"file": name, "axes": "array indices"},
                )
                shown += 1


class Suite:
    """Many example scripts in one run: the health report of the catalogue on this machine."""

    def __init__(self) -> None:
        self.tree: Path | None = None
        self.rows: list[dict[str, Any]] = []

    def selection(self, ctx: Any) -> list[str]:
        assert self.tree is not None
        scripts = listed_scripts(self.tree)
        include = ctx.params.get("include") or ["*"]
        exclude = ctx.params.get("exclude") or []
        chosen = [
            s
            for s in scripts
            if any(fnmatch.fnmatch(s, pattern) for pattern in include)
            and not any(fnmatch.fnmatch(s, pattern) for pattern in exclude)
        ]
        index, total = shard_of(ctx.params)
        if total > 1:  # whole example folders: their scripts share files
            folders = {s: self.folder_of(s) for s in chosen}
            sizes: dict[Path, int] = {}
            for folder in folders.values():
                sizes[folder] = sizes.get(folder, 0) + 1
            parts = split_groups(sizes, total)
            chosen = [s for s in chosen if parts[folders[s]] == index - 1]
        if ctx.params.get("order") == "given":
            # as `include` lists them: the first pattern a script matches is its place
            chosen.sort(
                key=lambda s: next(i for i, p in enumerate(include) if fnmatch.fnmatch(s, p))
            )
        limit = int(ctx.params.get("limit", 0))
        return chosen[:limit] if limit else chosen

    def folder_of(self, script: str) -> Path:
        """The example folder a script belongs to."""
        assert self.tree is not None
        manifest = runner.manifest_of(self.tree, script)
        return manifest.parent if manifest is not None else (self.tree / script).parent

    def prepare(self, ctx: Any) -> None:
        self.tree = upstream.source_tree(ctx)
        chosen = self.selection(ctx)
        record = upstream.source_record(self.tree)
        record["scripts"] = chosen
        (Path(ctx.out_dir) / "source.json").write_text(json.dumps(record, indent=1))
        ctx.log({"suite/selected": float(len(chosen))})

    def train(self, ctx: Any) -> None:
        if self.tree is None:
            self.prepare(ctx)
        assert self.tree is not None
        tree, params, out_dir = self.tree, ctx.params, Path(ctx.out_dir)
        chosen = self.selection(ctx)
        table = out_dir / "suite.jsonl"
        done: dict[str, dict[str, Any]] = {}
        earlier = ctx.resume_from if ctx.resume_from and Path(ctx.resume_from).is_file() else None
        for source in (earlier, table if table.is_file() else None):
            if source is None:
                continue
            for line in Path(source).read_text().splitlines():
                row = json.loads(line)
                done[row["script"]] = row
        self.rows = list(done.values())
        # workers: 0 leaves one processor free and uses the rest
        workers = int(params.get("workers", 1)) or max(cpus() - 1, 1)
        if int(params.get("threads", 1)) == 0:  # share the processors between the scripts
            params = {**params, "threads": max(cpus() // workers, 1)}
        print(f"{workers} scripts side by side on {cpus()} processors", flush=True)
        timeout = float(params.get("timeout_s", 300))
        tolerance = float(params.get("tolerance", 0.25))
        keep_mb = float(params.get("max_output_mb", 8))
        console_dir = out_dir / "console"
        console_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        lock = threading.Lock()

        def report(row: dict[str, Any], handle: Any) -> None:
            with lock:
                self.rows.append(row)
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                counts = self.counts()
                counts["suite/elapsed_s"] = time.monotonic() - started
                ctx.log(counts, step=len(self.rows))
                ctx.progress(len(self.rows) / max(len(chosen), 1), row["script"])
                if len(self.rows) % 10 == 0:
                    ctx.checkpoint(table, step=len(self.rows))
                line = f"[{len(self.rows)}/{len(chosen)}] {row['status']:8s} "
                line += f"{row['seconds']:8.1f}s  {row['script']}"
                if row["status"] != "ok" and row.get("error"):
                    line += "  " + str(row["error"])[-240:]
                print(line, flush=True)

        minutes = float(params.get("max_minutes", 0))

        def left() -> float:
            """Seconds until the run has to end; no script starts, or runs, beyond that."""
            return 60 * minutes - (time.monotonic() - started) if minutes > 0 else float("inf")

        def one(script: str, folder: Path) -> dict[str, Any]:
            def attempt(
                settings: Mapping[str, Any], seconds: float
            ) -> tuple[runner.ScriptResult, str]:
                return runner.start(
                    tree,
                    script,
                    install=bool(params.get("install_missing", True)),
                    params=settings,
                    work_dir=Path(ctx.work_dir),
                    echo=None,
                    should_stop=ctx.should_stop,
                    timeout_s=max(min(seconds, left()), 1.0),
                    collect=folder,
                )

            allowed = min(timeout, left())
            result, console = attempt(params, timeout)
            short = bool(params.get("short"))
            if (
                result.status == "timeout"
                and not short
                and short_flag(tree, script)
                and left() > 60
            ):
                # too long for a suite: the short run the script itself offers
                short = True
                result, console = attempt(
                    {**params, "short": True}, float(params.get("short_timeout_s", timeout))
                )
            name = script.replace("/", "__")
            (console_dir / f"{name}.txt").write_text(console[-200_000:], encoding="utf-8")
            row = result.to_json()
            row["short"] = short
            row["allowed_s"] = round(allowed)
            row["kept"] = runner.keep_files(tree, result.files, out_dir / "outputs" / name, keep_mb)
            named, values = runner.produced(tree, result.files, console, result.metrics)
            row["recorded"] = runner.compare_recorded(
                named, values, runner.recorded_metrics(tree, script), tolerance
            )
            row["metrics"] = dict(list(row["metrics"].items())[:40])
            return row

        # the scripts of one example folder run one after another (they share files, and a
        # later one may read what an earlier one wrote); folders run side by side
        groups: dict[tuple[Path, str], list[str]] = {}
        for script in chosen:
            if script in done:
                continue
            folder = self.folder_of(script)
            alone = any(fnmatch.fnmatch(script, p) for p in params.get("side_by_side") or [])
            groups.setdefault((folder, script if alone else ""), []).append(script)

        def folder_run(folder: Path, names: list[str], handle: Any) -> None:
            for script in names:
                if ctx.should_stop() or left() <= 0:
                    return
                try:
                    row = one(script, folder)
                except Exception as exc:  # noqa: BLE001 - one script must not end the suite
                    row = {"script": script, "status": "failed", "seconds": 0.0, "error": str(exc)}
                report(row, handle)

        with ThreadPoolExecutor(workers) as pool, table.open("a") as handle:
            # the longest folders first, so that none is left to run alone at the end
            order = list(groups.items())
            if params.get("order") != "given":
                order.sort(key=lambda group: -len(group[1]))
            futures = [pool.submit(folder_run, key[0], names, handle) for key, names in order]
            for future in futures:
                future.result()
        ctx.checkpoint(table, step=len(self.rows), best=True)
        attach(ctx, table)
        budget = int(params.get("max_output_files", 400))
        for row in self.rows:
            name = row["script"].replace("/", "__")
            if row["status"] != "ok":
                attach(ctx, console_dir / f"{name}.txt")
            if budget > 0 and row.get("kept"):
                visual = [k for k in row["kept"] if Path(k).suffix.lower() in runner.FIGURES]
                budget -= attach_outputs(ctx, out_dir / "outputs" / name, visual, min(budget, 4))

    def counts(self) -> dict[str, float]:
        out = {"suite/done": float(len(self.rows))}
        for status in ("ok", "failed", "timeout", "stopped", "needs"):
            out[f"suite/{status}"] = float(sum(r["status"] == status for r in self.rows))
        return out

    def by_example(self) -> dict[str, dict[str, Any]]:
        """The rows gathered per example folder. A recorded number belongs to the folder,
        not to one script, so it counts with the best outcome any script of the folder had."""
        assert self.tree is not None
        order = ("agrees", "reproduced", "differs", "not produced")
        out: dict[str, dict[str, Any]] = {}
        for row in self.rows:
            folder = self.folder_of(row["script"])
            entry = out.setdefault(
                folder.relative_to(self.tree).as_posix(),
                {"scripts": 0, "ok": 0, "seconds": 0.0, "recorded": {}},
            )
            entry["scripts"] += 1
            entry["ok"] += row["status"] == "ok"
            entry["seconds"] += float(row.get("seconds", 0.0))
            for item in row.get("recorded", []):
                if item["status"] == "timing":
                    continue
                best = entry["recorded"].get(item["name"], "not produced")
                if order.index(item["status"]) <= order.index(best):
                    entry["recorded"][item["name"]] = item["status"]
        for entry in out.values():
            statuses = list(entry.pop("recorded").values())
            entry["recorded"] = len(statuses)
            for status in order:
                entry[status.replace(" ", "_")] = statuses.count(status)
        return out

    def evaluate(self, ctx: Any) -> dict[str, float]:
        rows = self.rows
        examples = self.by_example()

        def total(key: str) -> float:
            return float(sum(entry[key] for entry in examples.values()))

        metrics = {
            "eval/scripts": float(len(rows)),
            "eval/ok": float(sum(r["status"] == "ok" for r in rows)),
            "eval/failed": float(sum(r["status"] == "failed" for r in rows)),
            "eval/timeout": float(sum(r["status"] == "timeout" for r in rows)),
            "eval/needs": float(sum(r["status"] == "needs" for r in rows)),
            "eval/trained": float(sum(r.get("steps", 0) > 0 for r in rows)),
            "eval/used_gpu": float(sum(r.get("gpus_used", 0) > 0 for r in rows)),
            "eval/examples": float(len(examples)),
            "eval/not_started": float(max(len(self.selection(ctx)) - len(rows), 0)),
            "eval/recorded": total("recorded"),
            "eval/recorded_agree": total("agrees") + total("reproduced"),
            "eval/recorded_differ": total("differs"),
            "eval/script_seconds": float(sum(r.get("seconds", 0.0) for r in rows)),
        }
        summary = {
            "metrics": metrics,
            "environment": {"cpus": cpus(), "workers": ctx.params.get("workers", 1)},
            "examples": examples,
            "failed": [
                {"script": r["script"], "status": r["status"], "error": r.get("error", "")}
                for r in rows
                if r["status"] != "ok"
            ],
        }
        (Path(ctx.out_dir) / "suite.json").write_text(json.dumps(summary, indent=1))
        attach(ctx, Path(ctx.out_dir) / "suite.json")
        require_some(rows, "scripts")
        return metrics


class _Part:
    """The context of one preset inside a gallery run: its own settings and folder, the
    gallery's resources, fields and files. Its metrics carry the preset's name."""

    def __init__(self, ctx: Any, name: str, params: dict[str, Any]) -> None:
        self._ctx, self._name = ctx, name
        self.params = params
        self.out_dir = Path(ctx.out_dir) / "presets" / name
        self.checkpoint_dir = self.out_dir / "checkpoints"
        self.export_dir = self.out_dir / "export"
        self.resources = ctx.resources
        self.resume_from = None
        self.checkpoint_path = None
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def log(self, values: Mapping[str, float], step: int | None = None) -> None:
        kept = {
            f"preset/{self._name}/{key.split('/', 1)[-1]}": value
            for key, value in values.items()
            if key in ("train/loss", "train/steps_per_s")
        }
        if kept:
            self._ctx.log(kept, step=step)

    def progress(self, fraction: float, message: str = "") -> None:
        return None

    def checkpoint(self, path: Any, step: int | None = None, **kwargs: Any) -> None:
        return None

    def should_stop(self) -> bool:
        return bool(self._ctx.should_stop())

    def fields(self, sample: str, **kwargs: Any) -> None:
        self._ctx.fields(sample, **kwargs)

    def artifact(self, path: Any, name: str | None = None) -> None:
        self._ctx.artifact(path, name=f"presets/{self._name}/{name or Path(path).name}")

    def exported(self, path: Any, format: str, **kwargs: Any) -> None:
        self._ctx.exported(path, format, **kwargs)


class Gallery:
    """Many problem presets in one run: each is prepared, trained, evaluated against its
    reference and shown as a field of the same run."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def selection(self, ctx: Any) -> list[str]:
        import pinneapple as pp  # pyright: ignore[reportMissingImports]

        include = ctx.params.get("include") or ["*"]
        exclude = ctx.params.get("exclude") or []
        index, total = shard_of(ctx.params)
        return [
            name
            for name in [*pp.list_presets(), *CASES]
            if any(fnmatch.fnmatch(name, pattern) for pattern in include)
            and not any(fnmatch.fnmatch(name, pattern) for pattern in exclude)
        ][index - 1 :: total]

    def prepare(self, ctx: Any) -> None:
        chosen = self.selection(ctx)
        (Path(ctx.out_dir) / "presets.json").write_text(json.dumps({"presets": chosen}, indent=1))
        ctx.log({"gallery/selected": float(len(chosen))})

    def train(self, ctx: Any) -> None:
        from .solve import Solve, verdict

        chosen = self.selection(ctx)
        table = Path(ctx.out_dir) / "presets.jsonl"
        own = {
            k: v for k, v in ctx.params.items() if k not in ("mode", "include", "exclude", "shard")
        }
        formats = [str(f) for f in own.pop("export", ["native", "onnx"])]
        minutes, begun = float(own.pop("max_minutes", 0)), time.monotonic()
        with table.open("a") as handle:
            for index, name in enumerate(chosen, start=1):
                if ctx.should_stop() or (minutes > 0 and time.monotonic() - begun > 60 * minutes):
                    break
                row: dict[str, Any] = {"preset": name, "status": "ok"}
                started = time.monotonic()
                kind = "case" if name in CASES else "problem"
                part = _Part(ctx, name, {**own, "mode": "solve", kind: name})
                run = Solve()
                try:
                    run.prepare(part)
                    row["reference"] = run.reference_method or None
                    run.train(part)
                    row["steps"] = run.steps_done
                    row["train_seconds"] = round(time.monotonic() - started, 2)
                    row["metrics"] = run.evaluate(part)
                    row["verdict"] = verdict(row["metrics"], run.scaling)
                    row["training"] = run.settings.training if run.settings else ""
                    if run.scaling is not None:
                        row["undriven"] = run.scaling.undriven
                    row["exports"] = []
                    for fmt in formats:
                        try:
                            run.export(part, fmt)
                            row["exports"].append(fmt)
                        except Exception as exc:  # noqa: BLE001 - a format a model cannot take
                            row.setdefault("export_errors", {})[fmt] = str(exc)[:200]
                    run.visualise(part)
                except Exception as exc:  # noqa: BLE001 - one preset must not end the gallery
                    row["status"] = "failed"
                    row["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}"
                row["seconds"] = round(time.monotonic() - started, 2)
                self.rows.append(row)
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                values = {
                    "gallery/done": float(len(self.rows)),
                    "gallery/ok": float(sum(r["status"] == "ok" for r in self.rows)),
                    "gallery/failed": float(sum(r["status"] == "failed" for r in self.rows)),
                }
                error = (row.get("metrics") or {}).get("eval/rel_l2")
                if error is not None:
                    values[f"preset/{name}/rel_l2"] = float(error)
                ctx.log(values, step=index)
                ctx.progress(index / max(len(chosen), 1), name)
                note = row.get("verdict") or row.get("error", "")
                if error is not None:
                    note = f"rel L2 {error:.3e}, {note}"
                head = f"[{index}/{len(chosen)}] {row['status']:6s} {row['seconds']:7.1f}s"
                print(f"{head}  {name}  {note}", flush=True)
        ctx.checkpoint(table, step=len(self.rows), best=True)
        attach(ctx, table)

    def evaluate(self, ctx: Any) -> dict[str, float]:
        rows = self.rows
        errors = [
            r["metrics"]["eval/rel_l2"]
            for r in rows
            if r["status"] == "ok" and "eval/rel_l2" in (r.get("metrics") or {})
        ]
        metrics = {
            "eval/presets": float(len(rows)),
            "eval/ok": float(sum(r["status"] == "ok" for r in rows)),
            "eval/failed": float(sum(r["status"] == "failed" for r in rows)),
            "eval/with_reference": float(len(errors)),
            "eval/match_reference": float(
                sum(r.get("verdict") == "matches the reference" for r in rows)
            ),
            "eval/not_solved": float(
                sum(
                    str(r.get("verdict", "")).startswith(("did not", "does not", "nothing"))
                    for r in rows
                )
            ),
            "eval/seconds": float(sum(r["seconds"] for r in rows)),
        }
        if errors:
            metrics["eval/rel_l2_median"] = float(np.median(errors))
            metrics["eval/rel_l2_below_10_percent"] = float(sum(e < 0.1 for e in errors))
        (Path(ctx.out_dir) / "gallery.json").write_text(
            json.dumps({"metrics": metrics, "presets": rows}, indent=1)
        )
        attach(ctx, Path(ctx.out_dir) / "gallery.json")
        require_some(rows, "presets")
        return metrics


class Datasets:
    """PINNeAPPle's dataset registry as a data-preparation run: every selected dataset is
    loaded (generated in place, or downloaded by its loader), stored with the run, and its
    gridded arrays are shown as fields."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.loaded: dict[str, dict[str, np.ndarray]] = {}

    def prepare(self, ctx: Any) -> None:
        from pinneapple_data import datasets as registry  # pyright: ignore[reportMissingImports]

        include = ctx.params.get("include") or ["*"]
        exclude = ctx.params.get("exclude") or []
        chosen = [
            name
            for name in registry.dataset_ids()
            if any(fnmatch.fnmatch(name, pattern) for pattern in include)
            and not any(fnmatch.fnmatch(name, pattern) for pattern in exclude)
        ]
        folder = Path(ctx.out_dir) / "data"
        folder.mkdir(parents=True, exist_ok=True)
        limit = int(float(ctx.params.get("max_dataset_mb", 256)) * 2**20)
        for index, name in enumerate(chosen, start=1):
            if ctx.should_stop():
                break
            info = registry.dataset_info(name)
            row: dict[str, Any] = {
                "dataset": name,
                "name": info.name,
                "category": info.category,
                "licence": info.license,
                "reference": info.reference,
                "status": "ok",
            }
            started = time.monotonic()
            try:
                data = registry.load_dataset(name, **dict(ctx.params.get("options") or {}))
                arrays = {
                    str(k): np.asarray(v)
                    for k, v in data.items()
                    if isinstance(v, np.ndarray) and v.dtype.kind in "fiub"
                }
                row["arrays"] = {k: list(v.shape) for k, v in arrays.items()}
                row["bytes"] = int(sum(v.nbytes for v in arrays.values()))
                if arrays and row["bytes"] <= limit:
                    with (folder / f"{name}.npz").open("wb") as handle:
                        np.savez_compressed(handle, **arrays)  # type: ignore[arg-type]
                    row["file"] = f"data/{name}.npz"
                    self.loaded[name] = arrays
            except Exception as exc:  # noqa: BLE001 - a dataset that does not load is the record
                row["status"] = "failed"
                row["error"] = f"{type(exc).__name__}: {(str(exc).splitlines() or [''])[0][:300]}"
            row["seconds"] = round(time.monotonic() - started, 2)
            self.rows.append(row)
            ctx.log(
                {
                    "datasets/done": float(len(self.rows)),
                    "datasets/ok": float(sum(r["status"] == "ok" for r in self.rows)),
                },
                step=index,
            )
            ctx.progress(index / max(len(chosen), 1), name)
            print(f"[{index}/{len(chosen)}] {row['status']:6s} {name}", flush=True)
        (Path(ctx.out_dir) / "datasets.json").write_text(json.dumps(self.rows, indent=1))
        attach(ctx, Path(ctx.out_dir) / "datasets.json")
        attach(ctx, *[folder / f"{row['dataset']}.npz" for row in self.rows if row.get("file")])

    def evaluate(self, ctx: Any) -> dict[str, float]:
        rows = self.rows
        return {
            "eval/datasets": float(len(rows)),
            "eval/ok": float(sum(r["status"] == "ok" for r in rows)),
            "eval/failed": float(sum(r["status"] == "failed" for r in rows)),
            "eval/megabytes": float(sum(r.get("bytes", 0) for r in rows)) / 2**20,
        }

    def visualise(self, ctx: Any) -> None:
        shown = 0
        for name, arrays in self.loaded.items():
            fields = {
                key: np.asarray(array, dtype=np.float32)
                for key, array in arrays.items()
                if array.ndim in (2, 3) and min(array.shape) >= 8 and np.isfinite(array).all()
            }
            by_shape: dict[tuple[int, ...], dict[str, np.ndarray]] = {}
            for key, array in fields.items():
                by_shape.setdefault(array.shape, {})[key] = array
            if not by_shape or shown >= int(ctx.params.get("max_samples", 24)):
                continue
            group = max(by_shape.values(), key=len)
            ctx.fields(
                "".join(c if c.isalnum() else "-" for c in name),
                kind="grid",
                fields={
                    (k if k[:1].isalpha() else "f_" + k): v for k, v in list(group.items())[:6]
                },
                meta={"dataset": name, "axes": "array indices"},
            )
            shown += 1


def mode_of(params: Mapping[str, Any]) -> str:
    """Which kind of run the settings describe: ``solve``, ``script``, ``suite`` (many
    scripts), ``gallery`` (many problem presets) or ``datasets``."""
    mode = str(params.get("mode") or ("script" if params.get("script") else "solve"))
    if mode not in MODES:
        raise FrameworkError(f"params.mode {mode!r}: use one of {', '.join(MODES)}")
    return mode
