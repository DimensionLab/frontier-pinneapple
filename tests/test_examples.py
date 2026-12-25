# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("frontier.frameworks")

from frontier.frameworks import FrameworkError, Unsupported  # noqa: E402

from frontier_pinneapple import examples  # noqa: E402
from frontier_pinneapple.adapter import PinneappleAdapter  # noqa: E402


def test_mode_follows_the_settings() -> None:
    assert examples.mode_of({"problem": "burgers_1d"}) == "solve"
    assert examples.mode_of({"script": "examples/a.py"}) == "script"
    assert examples.mode_of({"mode": "suite"}) == "suite"
    assert examples.mode_of({"mode": "gallery"}) == "gallery"
    with pytest.raises(FrameworkError, match="params.mode"):
        examples.mode_of({"mode": "other"})


def test_listed_scripts_are_the_ones_manifests_name(tree: Path) -> None:
    assert examples.listed_scripts(tree) == ["examples/toy/run.py", "examples/toy/slow.py"]


def test_one_script_as_a_run(context: Any, tree: Path) -> None:
    (tree / "examples/toy/run.py").write_text(
        (tree / "examples/toy/run.py")
        .read_text()
        .replace(
            "sys.exit(",
            "import numpy as np\nnp.save('examples/toy/field.npy', np.ones((9, 12)))\nsys.exit(",
        )
    )
    ctx = context({"mode": "script", "script": "examples/toy/run.py", "source_dir": str(tree)})
    adapter = PinneappleAdapter()
    adapter.prepare(ctx)
    adapter.train(ctx)
    assert (2, {"script/loss": 0.25, "script/pde": 0.125}) in ctx.recorded.metrics
    assert (ctx.out_dir / "outputs/examples/toy/figure.png").is_file()
    assert "relative L2 error" in (ctx.out_dir / "console.txt").read_text()
    registered = {str(name) for _, name in ctx.recorded.artifacts}
    assert {"source.json", "script.json", "console.txt"} <= registered
    assert "outputs/examples/toy/figure.png" in registered
    metrics = dict(adapter.evaluate(ctx) or {})
    assert metrics["eval/exit_code"] == 0.0 and metrics["script/relative_l2_error"] == 0.031
    # exit code and relative L2 agree by name; rmse differs; the round count and the stress
    # are not produced by this script
    assert metrics["eval/recorded"] == 4.0 and metrics["eval/recorded_agree"] == 1.0
    assert metrics["eval/recorded_differ"] == 1.0
    rows = {r["name"]: r["status"] for r in json.loads((ctx.out_dir / "recorded.json").read_text())}
    assert rows["result.rmse"] == "differs" and rows["stdout.wall_time"] == "timing"
    adapter.visualise(ctx)
    sample, payload = ctx.recorded.fields[0]
    assert payload["kind"] == "grid" and payload["fields"]["field"].shape == (9, 12)
    with pytest.raises(Unsupported):
        adapter.export(ctx, "onnx")
    with pytest.raises(Unsupported):
        adapter.infer(ctx, {"x": np.zeros((1, 2))})


def test_a_failing_script_fails_the_run_after_recording_it(context: Any, tree: Path) -> None:
    ctx = context(
        {"mode": "script", "script": "examples/toy/run.py", "args": [2], "source_dir": str(tree)}
    )
    adapter = PinneappleAdapter()
    with pytest.raises(FrameworkError, match="examples/toy/run.py failed"):
        adapter.train(ctx)
    assert json.loads((ctx.out_dir / "script.json").read_text())["exit_code"] == 2
    missing = context({"mode": "script", "script": "examples/none.py", "source_dir": str(tree)})
    with pytest.raises(FrameworkError, match="not a file of the PINNeAPPle repository"):
        PinneappleAdapter().prepare(missing)


def test_a_suite_reports_every_script(context: Any, tree: Path) -> None:
    ctx = context(
        {"mode": "suite", "source_dir": str(tree), "timeout_s": 20, "workers": 2, "include": ["*"]}
    )
    adapter = PinneappleAdapter()
    adapter.prepare(ctx)
    adapter.train(ctx)
    rows = [json.loads(line) for line in (ctx.out_dir / "suite.jsonl").read_text().splitlines()]
    assert {r["script"]: r["status"] for r in rows} == {
        "examples/toy/run.py": "ok",
        "examples/toy/slow.py": "timeout",
    }
    assert ctx.recorded.metrics[-1][1]["suite/done"] == 2.0
    metrics = dict(adapter.evaluate(ctx) or {})
    assert metrics["eval/scripts"] == 2.0 and metrics["eval/ok"] == 1.0
    assert metrics["eval/timeout"] == 1.0 and metrics["eval/examples"] == 1.0
    assert metrics["eval/recorded_agree"] == 1.0 and metrics["eval/recorded_differ"] == 1.0
    summary = json.loads((ctx.out_dir / "suite.json").read_text())
    assert summary["examples"]["examples/toy"]["ok"] == 1
    assert summary["failed"][0]["script"] == "examples/toy/slow.py"
    with pytest.raises(Unsupported):
        adapter.visualise(ctx)

    # a second attempt runs only what the first did not finish
    again = context(
        {"mode": "suite", "source_dir": str(tree), "timeout_s": 20, "include": ["*"]},
        resume_from=ctx.out_dir / "suite.jsonl",
    )
    PinneappleAdapter().train(again)
    assert again.recorded.metrics == [(None, {"suite/selected": 2.0})]


def test_a_run_in_which_nothing_worked_fails() -> None:
    bad = {"status": "failed", "error": "ValueError: unknown params ['window']"}
    with pytest.raises(FrameworkError, match="none of the 2 presets worked: ValueError: unknown"):
        examples.require_some([bad, bad], "presets")
    examples.require_some([bad, {"status": "ok"}], "presets")
    examples.require_some([], "presets")


def test_a_suite_is_split_between_machines_by_example_folder(tmp_path: Path) -> None:
    parts = examples.split_groups({"a": 5, "b": 3, "c": 2, "d": 1}, 2)
    assert parts == {"a": 0, "b": 1, "c": 1, "d": 0}
    assert examples.shard_of({}) == (1, 1) and examples.shard_of({"shard": "2/4"}) == (2, 4)
    for wrong in ("0/2", "3/2", "2", "a/b"):
        with pytest.raises(FrameworkError, match="params.shard"):
            examples.shard_of({"shard": wrong})


def test_the_processors_of_a_container_are_its_quota(tmp_path: Path) -> None:
    (tmp_path / "cpu.max").write_text("100000 100000\n")
    assert examples.cpus(tmp_path) == 1
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert examples.cpus(tmp_path) >= 1
    assert examples.cpus(tmp_path / "none") >= 1


@pytest.mark.framework
def test_a_gallery_solves_each_preset_in_its_own_folder(context: Any) -> None:
    pytest.importorskip("pinneapple")
    from frontier.frameworks.context import Resources

    params = {
        "mode": "gallery", "include": ["burgers_1d", "sir_epidemic"], "epochs": 6,
        "n_collocation": 64, "grid": 9, "film_frames": 2, "export": ["native"],
    }  # fmt: skip
    ctx = context(params, resources=Resources(device="cpu"))
    adapter = PinneappleAdapter()
    adapter.prepare(ctx)
    adapter.train(ctx)
    metrics = dict(adapter.evaluate(ctx) or {})
    assert metrics["eval/presets"] == 2.0 and metrics["eval/ok"] == 2.0
    assert metrics["eval/with_reference"] >= 1.0
    assert [sample for sample, _ in ctx.recorded.fields] == ["burgers_1d", "sir_epidemic"]
    assert (ctx.out_dir / "presets/burgers_1d/export/native/model.pt").is_file()
    keys = {key for _, values in ctx.recorded.metrics for key in values}
    assert {"gallery/done", "preset/burgers_1d/loss", "preset/burgers_1d/rel_l2"} <= keys
    rows = json.loads((ctx.out_dir / "gallery.json").read_text())["presets"]
    assert [r["preset"] for r in rows] == ["burgers_1d", "sir_epidemic"]
    adapter.visualise(ctx)
    with pytest.raises(Unsupported):
        adapter.export(ctx, "onnx")


@pytest.mark.framework
def test_datasets_are_loaded_stored_and_shown(context: Any) -> None:
    pytest.importorskip("pinneapple_data")
    ctx = context({"mode": "datasets", "include": ["burgers_1d", "lorenz63", "no_such_*"]})
    adapter = PinneappleAdapter()
    adapter.prepare(ctx)
    rows = {r["dataset"]: r for r in json.loads((ctx.out_dir / "datasets.json").read_text())}
    assert set(rows) == {"burgers_1d", "lorenz63"} and rows["burgers_1d"]["status"] == "ok"
    assert rows["burgers_1d"]["licence"] and (ctx.out_dir / "data/burgers_1d.npz").is_file()
    metrics = dict(adapter.evaluate(ctx) or {})
    assert metrics["eval/datasets"] == 2.0 and metrics["eval/ok"] == 2.0
    adapter.visualise(ctx)
    with pytest.raises(Unsupported):
        adapter.train(ctx)


def test_a_suite_keeps_a_given_order_and_ends_on_time(tmp_path: Path) -> None:
    folder = tmp_path / "examples" / "slow"
    folder.mkdir(parents=True)
    names = ["a.py", "b.py", "c.py"]
    (folder / "experiment.json").write_text(json.dumps({"scripts": names}))
    for name in names:
        (folder / name).write_text("import time; time.sleep(60)")
    suite = examples.Suite()
    suite.tree = tmp_path
    include = ["examples/slow/c.py", "examples/slow/a.py", "examples/slow/b.py"]
    params = {"include": include, "order": "given", "max_minutes": 0.03, "timeout_s": 60}
    ctx = SimpleNamespace(
        params=params, out_dir=tmp_path / "out", work_dir=tmp_path / "work", resume_from=None,
        should_stop=lambda: False, log=lambda *a, **k: None, progress=lambda *a: None,
        checkpoint=lambda *a, **k: None, artifact=lambda *a, **k: None,
    )  # fmt: skip
    assert suite.selection(ctx) == include
    (tmp_path / "out").mkdir()
    started = time.monotonic()
    suite.train(ctx)
    assert time.monotonic() - started < 30
    assert [r["script"] for r in suite.rows] == include[:1]  # the others never started
    assert suite.rows[0]["status"] == "timeout" and suite.rows[0]["allowed_s"] <= 2
