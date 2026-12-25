# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

import frontier_pinneapple
from frontier_pinneapple import catalogue, upstream, wording

PACKAGE = Path(frontier_pinneapple.__file__).parent


def document() -> dict:
    return tomllib.loads((PACKAGE / "framework.toml").read_text(encoding="utf-8"))


def test_the_catalogue_is_valid_for_frontier() -> None:
    spec = pytest.importorskip("frontier.frameworks.spec")
    framework = spec.load(PACKAGE)
    assert framework.id == frontier_pinneapple.FRAMEWORK
    assert framework.version == upstream.CATALOGUE_VERSION
    assert framework.runtime.adapter == "frontier_pinneapple.adapter:PinneappleAdapter"
    assert len(framework.examples) > 400


def test_every_example_says_what_it_runs_and_where_it_comes_from() -> None:
    examples = document()["examples"]
    for ident, example in examples.items():
        params = example["params"]
        assert example["title"] and example["source"].startswith(upstream.REPOSITORY), ident
        if params["mode"] == "script":
            assert params["script"].endswith(".py"), ident
            assert example["source"].endswith(params["script"]), ident
            assert example["dataset"]["licence"] == "Apache-2.0", ident
        elif params["mode"] == "solve":
            assert params.get("problem") or params.get("case"), ident
            assert example["view"]["fields"], ident
            assert "visualise" in example["stages"] and "export" in example["stages"], ident
    modes = {example["params"]["mode"] for example in examples.values()}
    assert modes == {"script", "solve", "suite", "gallery", "datasets"}


def test_the_wheel_needs_only_the_interface_and_a_run_declares_the_rest() -> None:
    """An extension is installed on every machine of a server; PINNeAPPle and PyTorch only
    where a PINNeAPPle run provisions them."""
    path = PACKAGE.parents[1] / "pyproject.toml"
    if not path.is_file():
        pytest.skip("needs the source tree")
    project = tomllib.loads(path.read_text(encoding="utf-8"))["project"]
    names = {re.split(r"[<>=!~ \[]", d)[0] for d in project["dependencies"]}
    assert names == {"frontier-plugins", "numpy"}
    extra = project["optional-dependencies"]["pinneapple"]
    assert extra == document()["environment"]["python"]


def test_manifest_and_package_agree() -> None:
    plugin = tomllib.loads((PACKAGE / "plugin.toml").read_text())
    assert plugin["version"] == frontier_pinneapple.__version__
    assert plugin["frameworks"] == {"pinneapple": "frontier_pinneapple"}


def test_example_ids_and_titles() -> None:
    assert catalogue.example_id("examples/quickstart/02_solve_and_compare.py") == (
        "quickstart-02-solve-and-compare"
    )
    assert catalogue.example_id("templates/01_basic_pinn.py") == "template-01-basic-pinn"
    assert catalogue.example_id("examples/oilfield_reservoir_demo.py") == "oilfield-reservoir-demo"
    assert (
        catalogue.example_id("docs/program/walkthrough/code/04_solve.py") == "walkthrough-04-solve"
    )
    said = "02 — Solve a problem and compare.\n\nMore."
    assert wording.title(said, "") == "Solve a problem and compare"
    assert wording.title("", "Heat 1D") == "Heat 1D"


def test_values_are_written_as_toml() -> None:
    lines = catalogue.table(
        "examples.a.params",
        {
            "text": 'say "hi" — ok',
            "n": 3,
            "x": 0.5,
            "flag": True,
            "list": ["a", 1],
            "env": {"A_B": "1"},
            "empty": "",
        },
    )
    parsed = tomllib.loads("\n".join(lines))["examples"]["a"]["params"]
    assert parsed == {
        "text": 'say "hi" — ok',
        "n": 3,
        "x": 0.5,
        "flag": True,
        "list": ["a", 1],
        "env": {"A_B": "1"},
    }


def test_catalogue_from_a_tree(tree: Path) -> None:
    text = catalogue.build(tree, {}, {"toy-run": {"hardware": {"minutes": 2.0}}}, "9.9.9")
    examples = tomllib.loads(text)["examples"]
    run = examples["toy-run"]
    assert run["params"] == {"mode": "script", "script": "examples/toy/run.py", "timeout_s": 3600}
    assert run["expected"]["script/relative_l2_error"]["value"] == 0.03
    assert run["hardware"]["minutes"] == 2.0
    assert run["source"].endswith("/blob/v9.9.9/examples/toy/run.py")
    assert "toy-helper" not in examples and "toy-slow" in examples


def test_a_preset_that_solves_nothing_says_so_before_it_runs() -> None:
    examples = document()["examples"]
    notes = catalogue.preset_notes()
    known = {e["params"].get("problem"): e for e in examples.values()}
    for name, note in notes.items():
        if name in known:
            assert note in known[name]["summary"], name
    assert 10 <= len(catalogue.showcase()) <= 15
    showcased = [k for k, e in examples.items() if "showcase" in e.get("tags", [])]
    assert showcased  # those of them a run has matched with its reference
    for ident in showcased:
        assert examples[ident]["params"].get("problem") not in notes, ident
        assert any(t.startswith("reference-") for t in examples[ident]["tags"]), ident
        assert examples[ident]["view"]["dims"] >= 2, ident


def test_every_card_is_plain_language() -> None:
    """Titles and summaries are what users read on the template cards."""
    raw = re.compile(
        r"\busage\b|[-=~_*#]{3,}|\.py\b|\bpython |\w/\w+/|::|:\w+:|``|\bexamples/|\b[a-z]+_[a-z_]+",
        re.IGNORECASE,
    )
    examples = document()["examples"]
    titles: dict[str, list[str]] = {}
    for ident, example in examples.items():
        title, summary = example["title"], example.get("summary", "")
        for text in (title, summary):
            assert not raw.search(text), f"{ident}: {text}"
        assert 4 <= len(title) <= 100 and not title.endswith(("…", ".", ":")), f"{ident}: {title}"
        assert summary and summary[-1] in ".!?" and "…" not in summary, f"{ident}: {summary}"
        titles.setdefault(title.lower(), []).append(ident)
    assert not {t: i for t, i in titles.items() if len(i) > 1}


def test_the_showcases_have_their_own_words() -> None:
    examples = document()["examples"]
    cards = catalogue.showcase()
    shown = {k for k, e in examples.items() if "showcase" in e.get("tags", [])}
    assert shown and shown <= set(cards) <= set(examples)
    assert all(": matches the reference" in examples[k]["summary"] for k in shown)
    for ident, card in cards.items():
        assert examples[ident]["title"] == card["title"]
        assert examples[ident]["summary"].startswith(card["text"])
        assert re.search(r"\b[23]D\b", card["text"]), ident


def test_every_script_says_whether_it_ran() -> None:
    examples = [e for e in document()["examples"].values() if e["params"]["mode"] == "script"]
    ends = (
        *(text.split(": ", 1)[-1] for text in catalogue.CHECKED.values()),
        "Not run in our checks yet.",
        "Not run in our checks.",
    )
    ends += tuple(f"{why}." for why in catalogue.WHY.values())
    ends += (" minutes, before its end.", "it takes longer than an hour here.")
    assert len(examples) > 400
    assert all(e["summary"].endswith(ends) for e in examples)
    now = {"status": "ok", "version": upstream.CATALOGUE_VERSION}
    assert catalogue.checked(now, {}) == (
        f"Checked with PINNeAPPle {upstream.CATALOGUE_VERSION} on a cloud GPU: it runs to the end."
    )
    assert "with PINNeAPPle 1.0.0, unchanged in" in catalogue.checked(
        {**now, "version": "1.0.0"}, {}
    )
    hollow = catalogue.checked({"status": "hollow", "why": "program"}, {})
    assert "ends without an error, but its main part does not run, because it needs" in hollow
    assert "after 10 minutes" in catalogue.checked({"status": "timeout", "minutes": 10}, {})
    assert catalogue.checked({"status": "timeout", "minutes": 60}, {}).endswith("an hour here.")
    assert catalogue.checked({"status": "ok"}, {"needs": "a key"}) == "Not run in our checks."


def test_raw_docstrings_do_not_reach_a_card() -> None:
    doc = """Example 07: heat in a ``fin``.

    Usage
    -----
        python examples/heat/fin.py --out runs/fin

    The fin of a heat sink is cooled by air on both of its sides (see ``docs/fin.md``). More text.

    - a list
    """
    assert wording.title(doc, "") == "Heat in a fin"
    assert wording.summary(doc, "x = 1", {}) == (
        "The fin of a heat sink is cooled by air on both of its sides."
    )
    source = "loss.backward()\n# 3D 3D 3D"
    assert wording.facts(source) == "Trains a network; works in 3D."
    assert wording.facts("x = 1", trained=False) == "Trains nothing."
    assert wording.words("em_wire_az") == "Electromagnetic wire"
    assert (
        wording.plain("held by an overflow (skimmer) 0.5 m high") == "held by an skimmer 0.5 m high"
    )
    known = {"defect": "it stops at once."}
    assert wording.summary("Fins.", "x = 1", known).endswith("Known defect: it stops at once.")
