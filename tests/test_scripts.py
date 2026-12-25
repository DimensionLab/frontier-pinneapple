# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from frontier_pinneapple import scripts


def test_progress_line_gives_step_and_named_numbers() -> None:
    assert scripts.progress_metrics("epoch 200 | loss=1.5e-3 | pde=2e-4") == (
        200,
        {"script/loss": 1.5e-3, "script/pde": 2e-4},
    )
    assert scripts.progress_metrics("[Step 10] loss: 0.5") == (10, {"script/loss": 0.5})
    assert scripts.progress_metrics("Iter 3  loss 0.25  bc 0.5") == (
        3,
        {"script/loss": 0.25, "script/bc": 0.5},
    )
    assert scripts.progress_metrics("saved figure to out.png") is None
    assert scripts.progress_metrics("epoch 5 done") is None


def test_stdout_metrics_keep_the_last_value_of_a_name() -> None:
    text = "RMSE: 0.5\n  - Relative L2 error = 3.1e-2 %\nRMSE: 0.25\nnot a metric line at all\n"
    assert scripts.stdout_metrics(text) == {"stdout.rmse": 0.25, "stdout.relative_l2_error": 0.031}


def test_flatten_numbers_names_nested_values() -> None:
    document = {
        "a": 1,
        "b": {"c": 2.5, "flag": True, "d": {"e": 3}},
        "text": "x",
        "bad": float("nan"),
    }
    assert scripts.flatten_numbers(document) == {"a": 1.0, "b.c": 2.5, "b.d.e": 3.0}


def test_recorded_metrics_are_the_ones_of_the_example(tree: Path) -> None:
    recorded = scripts.recorded_metrics(tree, "examples/toy/run.py")
    assert {m["name"]: m["value"] for m in recorded} == {
        "exit_code": 0.0,
        "stdout.relative_l2_error": 0.03,
        "stdout.wall_time": 9.0,
        "result.rmse": 0.2,
        "peak stress [bracket]": 123.4567,
        "cases": 3.0,
    }
    # a number recorded for another script of the folder is not this script's
    assert "stdout.other" in {
        m["name"] for m in scripts.recorded_metrics(tree, "examples/toy/slow.py")
    }
    assert scripts.recorded_metrics(tree, "nowhere/x.py") == []


def test_compare_by_name_then_by_value() -> None:
    recorded = [
        {"name": "exit_code", "value": 0.0},
        {"name": "stdout.relative_l2_error", "value": 0.03},
        {"name": "stdout.wall_time", "value": 9.0},
        {"name": "train time", "value": 2.0, "unit": "s"},
        {"name": "result.rmse", "value": 0.2},
        {"name": "peak stress [bracket]", "value": 123.4567},
        {"name": "cases", "value": 3.0},
        {"name": "never computed", "value": 0.777777},
    ]
    named = {
        "exit_code": 0.0, "stdout_relative_l2_error": 0.031, "stdout_wall_time": 1.5,
        "result_rmse": 0.02,
    }  # fmt: skip
    rows = scripts.compare_recorded(named, sorted([3.0, 123.45671, 0.5]), recorded)
    assert {row["name"]: row["status"] for row in rows} == {
        "exit_code": "timing",
        "stdout.relative_l2_error": "agrees",
        "stdout.wall_time": "timing",
        "train time": "timing",
        "result.rmse": "differs",
        "peak stress [bracket]": "reproduced",
        "cases": "not produced",  # a round number proves nothing when found by value
        "never computed": "not produced",
    }
    assert scripts.tally(rows) == {
        "agrees": 1, "reproduced": 1, "differs": 1, "not produced": 2, "timing": 3,
    }  # fmt: skip


def test_produced_numbers_come_from_console_names_and_json(tree: Path) -> None:
    (tree / "out.json").write_text('{"a": {"rel_error": 0.25, "list": [1.5, {"deep": 7.25}]}}')
    named, values = scripts.produced(
        tree, ["out.json", "missing.json"], "loss 0.125 at step 10\nv1.2.3", {"stdout.rmse": 0.5}
    )
    assert named["rmse"] == 0.5 and named["stdout_rmse"] == 0.5
    assert named["rel_error"] == 0.25 and named["a_rel_error"] == 0.25 and named["deep"] == 7.25
    assert values == sorted([0.5, 0.25, 1.5, 7.25, 0.125, 10.0])
    assert scripts.significant(123.4567) == 7 and scripts.significant(3.0) == 1
    assert scripts.significant(0.00012) == 2


def test_run_script_streams_collects_and_compares(tree: Path, tmp_path: Path) -> None:
    logged: list[tuple[dict[str, float], int | None]] = []
    result, console = scripts.run_script(
        tree,
        "examples/toy/run.py",
        work_dir=tmp_path / "work",
        log=lambda values, step: logged.append((dict(values), step)),
        echo=None,
    )
    assert result.status == "ok" and result.exit_code == 0
    assert ({"script/loss": 0.25, "script/pde": 0.125}, 2) in logged
    assert sorted(result.files) == ["examples/toy/figure.png", "examples/toy/result.json"]
    assert result.metrics["stdout.relative_l2_error"] == 0.031
    assert result.metrics["result.rmse"] == 0.02 and result.metrics["result.nested.n"] == 3.0
    assert "relative L2 error" in console
    kept = scripts.keep_files(tree, result.files, tmp_path / "kept")
    assert kept[0] == "examples/toy/figure.png"  # figures first
    assert json.loads((tmp_path / "kept" / "examples/toy/result.json").read_text())["rmse"] == 0.02


def test_run_script_reports_failure_and_timeout(tree: Path, tmp_path: Path) -> None:
    failed, _ = scripts.run_script(
        tree, "examples/toy/run.py", args=["3"], work_dir=tmp_path / "work", echo=None
    )
    assert failed.status == "failed" and failed.exit_code == 3
    slow, _ = scripts.run_script(
        tree, "examples/toy/slow.py", work_dir=tmp_path / "work", echo=None, timeout_s=1.0
    )
    assert slow.status == "timeout" and slow.metrics["exit_code"] == -1.0


def test_keep_files_leaves_out_what_does_not_fit(tree: Path, tmp_path: Path) -> None:
    (tree / "big.bin").write_bytes(b"0" * 2048)
    (tree / "small.txt").write_text("x")
    kept = scripts.keep_files(tree, ["big.bin", "small.txt"], tmp_path / "kept", max_mb=0.001)
    assert kept == ["small.txt"]
    assert json.loads((tmp_path / "kept" / "left-out.json").read_text())[0]["file"] == "big.bin"


def test_a_missing_optional_package_is_installed_once(
    tree: Path, tmp_path: Path, monkeypatch: Any
) -> None:
    marker = tmp_path / "installed"
    (tree / "examples/toy/needs.py").write_text(
        "import os, sys\n"
        f"if not os.path.exists({str(marker)!r}):\n"
        "    raise ModuleNotFoundError(\"No module named 'sklearn.linear_model'\")\n"
        "print('fit: 1.0')\n"
    )
    asked: list[str] = []

    def install(module: str) -> bool:
        asked.append(module)
        marker.write_text("x")
        return module in scripts.requirements.KNOWN

    monkeypatch.setattr(scripts.requirements, "install", install)
    result, _ = scripts.run_with_packages(
        tree, "examples/toy/needs.py", work_dir=tmp_path / "work", echo=None
    )
    assert result.status == "ok" and result.installed == ["sklearn"] and asked == ["sklearn"]
    marker.unlink()
    kept, _ = scripts.run_with_packages(
        tree, "examples/toy/needs.py", install=False, work_dir=tmp_path / "work", echo=None
    )
    assert kept.status == "failed" and kept.needs == "sklearn"
    assert kept.error.startswith("needs the Python package scikit-learn")


def test_only_listed_packages_are_ever_installed() -> None:
    assert (
        scripts.requirements.missing_module("x\nModuleNotFoundError: No module named 'a.b'") == "a"
    )
    assert scripts.requirements.missing_module("fine") is None
    assert scripts.requirements.install("surely_not_a_listed_module") is False


def test_a_package_pinneapple_names_is_looked_up_in_the_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from frontier_pinneapple import requirements

    trace = "Traceback\nImportError: USD BRep is not available: pip install usd-brep (CPython 3.12)"
    assert requirements.missing_module(trace) == "usd-brep"
    assert requirements.requirement("usd-brep") == "usd-brep>=2,<3"
    named = "ModuleNotFoundError: No module named 'sklearn.linear_model'"
    assert requirements.missing_module(named) == "sklearn"
    monkeypatch.setattr(requirements, "extras", lambda: {"astro"})
    hint = 'ImportError: orbits need more: pip install "pinneapple[astro]"'
    assert requirements.missing_module(hint) == "pinneapple[astro]"
    assert requirements.requirement("pinneapple[astro]") == "pinneapple[astro]"
    for other in ("pinneapple[none]", "pinneapple", "left-pad", "sklearn_evil"):
        assert requirements.requirement(other) is None
        assert requirements.install(other) is False


def test_messages_that_name_a_package_in_other_words() -> None:
    from frontier_pinneapple import requirements

    for said, wanted in {
        "Original import error: No module named 'cadquery'": "cadquery>=2.4",
        'ImportError: HTTPFileSystem requires "requests" and "aiohttp" to be installed': "aiohttp",
        "FileNotFoundError: No kernel found. `pip install skyfield-data` (bundles it)": "skyfield",
        "ImportError: No physicsnemo.\nModuleNotFoundError: No module named 'modulus'": "nvidia-",
        "ImportError: PyEMD is required. Install with: pip install EMD-signal": "EMD-signal",
    }.items():
        found = requirements.missing_module(said)
        assert found and (requirements.requirement(found) or "").startswith(wanted), said
    # a package of that name exists on the index and is something else entirely
    assert requirements.requirement("gamut") is None


def test_a_missing_program_is_recognised_and_only_listed_ones_are_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from frontier_pinneapple import requirements

    said = "RuntimeError: blockMesh failed, see _out/mesh/log.blockMesh"
    assert requirements.missing_program(said) == "openfoam"
    assert requirements.missing_program("SolverUnavailable: ccx is not on PATH: x") == "ccx"
    assert requirements.missing_program("WARN| libOSMesa not found. It appears") == "osmesa"
    assert requirements.missing_program("ValueError: a mesh is needed") is None
    monkeypatch.setattr(requirements.shutil, "which", lambda name: None)
    assert requirements.install_program("ccx") is False
