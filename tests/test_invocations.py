# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

import frontier_pinneapple
from frontier_pinneapple import instrument, invocations, scripts

PACKAGE = Path(frontier_pinneapple.__file__).parent
TOY = "examples/toy/run.py"


def test_the_table_names_scripts_of_the_catalogue() -> None:
    document = tomllib.loads((PACKAGE / "framework.toml").read_text(encoding="utf-8"))
    known = {e["params"].get("script") for e in document["examples"].values()}
    for script, entry in invocations.table().items():
        assert script in known, script
        assert set(entry) <= {
            "args",
            "before",
            "needs",
            "how",
            "key",
            "env",
            "torchrun",
            "note",
            "defect",
        }, script
        assert entry, script
        for step in entry.get("before", ()):
            assert step["makes"] and bool(step.get("run")) != bool(step.get("fetch")), script
            if step.get("run"):
                assert step["run"][0] in known, script


def test_a_note_is_in_the_description_of_the_example() -> None:
    document = tomllib.loads((PACKAGE / "framework.toml").read_text(encoding="utf-8"))
    summaries = {
        e["params"].get("script"): e.get("summary", "") for e in document["examples"].values()
    }
    noted = {s: e["note"] for s, e in invocations.table().items() if e.get("note")}
    assert noted
    for script, note in noted.items():
        assert note in summaries[script], script


def test_the_black_hole_steps_choose_and_test_on_different_data() -> None:
    args = invocations.table()["examples/black_hole_weather/family.py"]["args"]
    runs = [args[args.index(flag) + 1] for flag in ("--train", "--val", "--test")]
    assert len(set(runs)) == 3
    args = invocations.table()["examples/black_hole_weather/evaluate.py"]["args"]
    assert args[args.index("--split") + 1] == "test"


def test_arguments_come_from_the_table_unless_the_run_gives_its_own(
    tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = {"args": ["0"], "needs": "a key (TOY_KEY)", "key": "TOY_KEY"}
    monkeypatch.setattr(invocations, "table", lambda: {TOY: entry})
    monkeypatch.delenv("TOY_KEY", raising=False)
    assert invocations.invocation(tree, TOY, {}).needs == "a key (TOY_KEY)"
    assert invocations.invocation(tree, TOY, {"env": {"TOY_KEY": "x"}}).needs == ""
    own = invocations.invocation(tree, TOY, {"args": [3]})
    assert own.args == ("3",) and own.needs == ""


def test_short_uses_the_option_a_script_offers(tree: Path) -> None:
    script = tree / "examples/toy/cli.py"
    script.write_text("p.add_argument('--smoke', action='store_true')\n")
    assert invocations.short_flag(tree, "examples/toy/cli.py") == "--smoke"
    assert invocations.invocation(tree, "examples/toy/cli.py", {"short": True}).args == ("--smoke",)
    assert invocations.invocation(tree, "examples/toy/cli.py", {}).args == ()
    assert invocations.short_flag(tree, TOY) is None


def test_input_is_prepared_once_and_patterns_are_resolved(
    tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tree / "examples/toy/make.py").write_text(
        "import pathlib, sys\npathlib.Path(sys.argv[1]).write_text('made')\n"
    )
    (tree / "examples/toy/use.py").write_text("import sys\nprint(open(sys.argv[1]).read())\n")
    table = {
        "examples/toy/use.py": {
            "args": ["newest:examples/toy/*.txt"],
            "before": [
                {
                    "run": ["examples/toy/make.py", "examples/toy/a.txt"],
                    "makes": "examples/toy/a.txt",
                }
            ],
        }
    }
    monkeypatch.setattr(invocations, "table", lambda: table)
    options: dict[str, Any] = {
        "params": {}, "timeout_s": 60, "work_dir": tmp_path / "work", "echo": None,
    }  # fmt: skip
    result, console = scripts.start(tree, "examples/toy/use.py", **options)
    assert result.status == "ok" and console.strip() == "made"
    assert result.args == ["examples/toy/a.txt"] and len(result.before) == 1
    result, _ = scripts.start(tree, "examples/toy/use.py", **options)
    assert result.before == []


def test_a_renamed_package_is_found_under_its_old_name(tmp_path: Path) -> None:
    package = tmp_path / "new_home" / "series"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text("")
    (package / "__init__.py").write_text("from .spec import Spec\n")
    (package / "spec.py").write_text("class Spec: pass\n")
    (tmp_path / "still_there").mkdir()
    (tmp_path / "still_there" / "__init__.py").write_text("KEPT = 1\n")
    code = (
        "import sys\n"
        "from frontier_pinneapple import instrument\n"
        "instrument.MOVED = {'old_series': 'new_home.series'}\n"
        "instrument.HOMES = {'still_there': 'new_home.series'}\n"
        "sys.meta_path.insert(0, instrument._Moved())\n"
        "sys.meta_path.append(instrument._Homes())\n"
        "from old_series import Spec\n"
        "from old_series.spec import Spec as Same\n"
        "import new_home.series.spec as real\n"
        "assert Spec is Same is real.Spec and real.__name__ == 'new_home.series.spec'\n"
        "from still_there import KEPT, Spec as Third\n"
        "from still_there.spec import Spec as Fourth\n"
        "assert Third is Fourth is Spec\n"
        "import importlib; importlib.reload(real)\n"
        "try:\n    from still_there import nothing\nexcept ImportError:\n    pass\n"
        "try:\n    import old_series.none\nexcept ModuleNotFoundError:\n    print('fine')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert done.stdout.strip() == "fine", done.stderr
    assert all("." in new for new in instrument.MOVED.values())
