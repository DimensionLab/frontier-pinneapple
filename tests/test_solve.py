# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("frontier.frameworks")

from frontier_pinneapple import scaling, solve  # noqa: E402


def problem(coords: tuple[str, ...]) -> Any:
    return SimpleNamespace(
        coords=coords,
        fields=("u",),
        domain_bounds={c: (0.0, 1.0 + i) for i, c in enumerate(coords)},
    )


def test_layout_of_coordinates() -> None:
    assert solve.layout(["t"]) == (["t"], None, True)
    assert solve.layout(["x", "t"]) == (["x", "t"], None, True)
    assert solve.layout(["x", "y"]) == (["x", "y"], None, False)
    assert solve.layout(["x", "y", "t"]) == (["x", "y"], "t", False)
    assert solve.layout(["x", "y", "z", "t"]) == (["x", "y", "z"], "t", False)
    assert solve.layout(["S", "v", "tau"]) == (["S", "v"], "tau", False)


def test_axes_and_points_follow_the_problem() -> None:
    grid = solve.axes(problem(("x", "t")), [5, 3])
    assert list(grid) == ["x", "t"] and grid["t"][-1] == 2.0
    assert solve.points(grid).shape == (15, 2)
    assert len(solve.axes(problem(("x", "y", "z")), None)["z"]) == solve.DEFAULT_GRID[3]
    with pytest.raises(ValueError, match="one count per coordinate"):
        solve.axes(problem(("x", "t")), [5])


def test_settings_refuse_what_they_do_not_know() -> None:
    settings = solve.Settings.read({"mode": "solve", "problem": "burgers_1d", "epochs": 10})
    assert settings.epochs == 10 and settings.architecture == "modified_mlp"
    with pytest.raises(ValueError, match="unknown params"):
        solve.Settings.read({"problem": "burgers_1d", "epoch": 10})
    with pytest.raises(ValueError, match="params.problem"):
        solve.Settings.read({"epochs": 10})


def test_film_plane_holds_the_other_coordinates() -> None:
    run = solve.Solve()
    run.problem = problem(("x", "y", "z", "t"))
    run.grid = solve.axes(run.problem, [4, 5, 3, 6])
    plane, across, held = run.plane()
    assert across == ["x", "y"] and plane.shape == (20, 4)
    assert held == {"z": run.grid["z"][1], "t": run.grid["t"][-1]}
    values = solve.points(run.grid)[:, :1] * 10 + solve.points(run.grid)[:, 3:4]  # 10 x + t
    cut = run._on_plane(values, across, held)
    assert cut.shape == (4, 5, 1)
    assert np.allclose(cut[:, 0, 0], run.grid["x"] * 10 + run.grid["t"][-1])


def written(paths: Any) -> list[str]:
    return [Path(p).name for p in paths]


def test_an_integral_equation_gets_quadrature_nodes_not_thousands_of_points() -> None:
    def of(kind: str) -> Any:
        return SimpleNamespace(pde=SimpleNamespace(kind=kind))

    assert solve.collocation(of("fredholm2"), 4096) == solve.INTEGRAL_NODES
    assert solve.collocation(of("volterra2"), 64) == 64
    assert solve.collocation(of("burgers"), 4096) == 4096


def test_the_verdict_does_not_call_a_finished_run_a_solved_problem() -> None:
    good = {"eval/rel_l2": 0.03, "eval/r2": 0.995, "eval/loss_fell": 1e4}
    assert solve.verdict(good) == "matches the reference"
    # a nearly constant field: small relative error, nothing learned
    assert solve.verdict({"eval/rel_l2": 0.007, "eval/r2": -20.9}) == "differs from the reference"
    assert solve.verdict({"eval/rel_l2": 0.34}) == "differs from the reference"
    assert solve.verdict({"eval/loss_fell": 0.96}).startswith("did not learn")
    assert solve.verdict({"eval/loss_fell": 1.7e6}).startswith("loss fell")
    assert solve.verdict({}) == "not trained"
    level = {"eval/loss_fell": 5.0, "eval/residual_level": 0.012}
    assert solve.verdict(level).startswith("meets its equations and conditions to 1.2%")
    assert solve.verdict({**level, "eval/residual_level": 0.4}).startswith("does not meet")
    rest = scaling.Scaling({}, {}, constant=True)
    assert solve.verdict(good, rest).startswith("nothing to solve")


def test_a_time_dependent_field_is_a_valid_sample(tmp_path: Path) -> None:
    pytest.importorskip("frontier_data")  # writes the fields
    from frontier.frameworks.fields import write_sample

    x, t = np.linspace(0, 1, 9), np.linspace(0, 1, 5)
    field = np.random.default_rng(0).random((5, 9, 9))
    payload = {
        "kind": "grid", "fields": {"u": field}, "reference": {"u": field}, "times": t,
        "coords": {"x": x, "y": x},
        "meta": solve.sample_meta(["x", "y"], "t", {"z": 0.5}, "analytic"),
    }  # fmt: skip
    assert write_sample(tmp_path, "wave", payload).is_file()


@pytest.mark.framework
def test_a_preset_goes_through_every_stage(context: Any, tmp_path: Path) -> None:
    pytest.importorskip("pinneapple")
    from frontier.frameworks.context import Resources

    from frontier_pinneapple.adapter import PinneappleAdapter

    params = {
        "mode": "solve", "problem": "burgers_1d", "epochs": 12, "n_collocation": 64, "grid": 9,
        "reference": "analytic", "checkpoint_every": 5, "film_frames": 3, "log_seconds": 0.0,
    }  # fmt: skip
    ctx = context(params, resources=Resources(device="cpu"))
    adapter = PinneappleAdapter()
    adapter.prepare(ctx)
    record = json.loads((ctx.out_dir / "data" / "problem.json").read_text())
    assert record["coords"] == ["x", "t"] and record["reference"]["method"] == "analytic"
    adapter.train(ctx)
    steps = [step for step, values in ctx.recorded.metrics if "train/loss" in values]
    assert steps[-1] == 12 and "train/loss_pde" in ctx.recorded.metrics[-1][1]
    saved = [Path(c["path"]).name for c in ctx.recorded.checkpoints]
    assert saved == ["step-0000005.pt", "step-0000010.pt", "final.pt"]
    metrics = dict(adapter.evaluate(ctx) or {})
    assert metrics["eval/rel_l2"] > 0.0 and "eval/final_loss" in metrics
    out = adapter.infer(ctx, {"x": np.array([[0.0, 0.5], [0.5, 1.0]])})
    assert out["u"].shape == (2,)
    assert adapter.infer(ctx, {"x": np.array([0.0, 0.5]), "t": np.array([0.5, 1.0])})["u"] == (
        pytest.approx(out["u"])
    )
    assert written(adapter.export(ctx, "native")) == ["model.pt", "model.json"]
    assert written(adapter.export(ctx, "fields")) == ["fields.csv", "fields.npz"]
    adapter.visualise(ctx)
    sample, payload = ctx.recorded.fields[0]
    assert sample == "burgers_1d" and payload["fields"]["u"].shape == (9, 9)
    assert payload["reference"]["u"].shape == (9, 9) and list(payload["coords"]) == ["x", "y"]
    names = [str(name) for _, name in ctx.recorded.artifacts]
    films = sorted(n.rsplit(".", 1)[0] for n in names if n.startswith("media/"))
    assert films == ["media/burgers_1d-over-t", "media/burgers_1d-u-training"]
    assert {"data/problem.json", "data/reference.npz", "evaluation.json"} <= set(names)

    # a later process restores the model from the checkpoint and predicts the same
    later = context(params, checkpoint_path=ctx.out_dir / "checkpoints" / "final.pt")
    fresh = PinneappleAdapter()
    fresh.load(later)
    again = fresh.infer(later, {"x": np.array([[0.0, 0.5], [0.5, 1.0]])})
    assert again["u"] == pytest.approx(out["u"], rel=1e-5)

    # training continues from a checkpoint for the steps that are left
    resumed = context(params, resume_from=ctx.out_dir / "checkpoints" / "step-0000010.pt")
    more = PinneappleAdapter()
    more.train(resumed)
    assert [step for step, _ in resumed.recorded.metrics][-1] == 12
