# SPDX-License-Identifier: Apache-2.0
"""Builds the example catalogue of ``framework.toml`` from a PINNeAPPle repository.

    python -m frontier_pinneapple.catalogue <repository> [--presets presets.json]
                                             [--measured measured.json] [--check]

Every script an ``experiment.json`` of the repository lists becomes one example (a run of
that script), and every problem preset that trains from its name becomes one (a solve run).
The file is written beside this module; ``--check`` only says whether it would change.
``presets.json`` comes from ``python -m frontier_pinneapple.catalogue --probe-presets``,
run where PINNeAPPle is installed. ``measured.json`` holds what reference runs measured
(``{example id: {"expected": {...}, "hardware": {...}}}``) and overrides the defaults.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

from . import cases, invocations, solve, upstream, wording

HERE = Path(__file__).parent
TARGET = HERE / "framework.toml"
MEASURED = HERE / "measured.json"
PRESETS = HERE / "presets.json"
ROOTS = ("examples", "templates", "docs")
ERROR_WORDS = re.compile(r"(err|rmse|mae|l2|residual|loss|mse|linf)", re.IGNORECASE)
TIME_COORDS = ("t", "tau", "time")
PRESETS_PATH = "src/pinneapple_physics/pde_environment/presets"


def quote(value: Any) -> str:
    """A TOML value."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(quote(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{bare(k)} = {quote(v)}" for k, v in value.items()) + " }"
    raise TypeError(f"cannot write {type(value).__name__} to TOML")


def bare(key: str) -> str:
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else json.dumps(key)


def table(path: str, values: dict[str, Any]) -> list[str]:
    lines = [f"[{path}]"]
    lines += [f"{bare(k)} = {quote(v)}" for k, v in values.items() if v not in (None, "", [], {})]
    return lines


def slug(text: str) -> str:
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", text.lower())).strip("-")


def example_id(script: str) -> str:
    parts = Path(script).with_suffix("").parts
    if parts[0] == "examples":
        parts = parts[1:]
    elif parts[0] == "templates":
        parts = ("template", *parts[1:])
    elif parts[0] == "docs":
        parts = ("walkthrough", parts[-1])
    return slug("-".join(parts))


def label(group: str) -> str:
    """An example folder as words: ``getting_started`` -> ``Getting started``."""
    words = group.replace("/", " / ").replace("_", " ").strip()
    return words[:1].upper() + words[1:]


def clean(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", re.sub(r"[`*#]+", "", text)).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(",;:.")
    return cut + "…"


def docstring(path: Path) -> str:
    try:
        return (
            ast.get_docstring(ast.parse(path.read_text(encoding="utf-8", errors="replace"))) or ""
        )
    except SyntaxError:
        return ""


def recorded_for(document: dict[str, Any], script: str) -> dict[str, float]:
    out = {}
    metrics = document.get("metrics")
    for metric in metrics if isinstance(metrics, list) else []:
        if not isinstance(metric, dict):
            continue
        value = metric.get("value")
        mine = str(metric.get("how") or "").endswith(f"of {script}")
        if mine and isinstance(value, (int, float)) and not isinstance(value, bool):
            out[str(metric.get("name"))] = float(value)
    return out


def script_examples(
    tree: Path, version: str, measured: dict[str, Any]
) -> list[tuple[str, list[str]]]:
    archive = {
        "name": f"PINNeAPPle repository {version}: the example's script and the files it reads",
        "source": upstream.archive_url(version),
        "licence": "Apache-2.0",
        "size_mb": 633,
    }
    out: list[tuple[str, list[str]]] = []
    seen: set[str] = set()
    for root in ROOTS:
        for manifest in sorted((tree / root).rglob("experiment.json")):
            document = json.loads(manifest.read_text(encoding="utf-8"))
            folder = manifest.parent.relative_to(tree).as_posix()
            group = folder.split("/", 1)[1] if "/" in folder else folder
            for name in document.get("scripts") or []:
                path = manifest.parent / str(name)
                script = path.relative_to(tree).as_posix()
                ident = example_id(script)
                if not path.is_file() or ident in seen:
                    continue
                seen.add(ident)
                text = path.read_text(encoding="utf-8", errors="replace")
                doc = docstring(path)
                recorded = recorded_for(document, script)
                tags = ["script", slug(group.split("/")[0])]
                if document.get("domain"):
                    tags.append(slug(str(document["domain"]))[:40])
                tags += [slug(str(m))[:30] for m in (document.get("methods") or [])[:4]]
                uses_gpu = "cuda" in text
                if uses_gpu:
                    tags.append("gpu")
                extra = measured.get(ident, {})
                entry = invocations.table().get(script, {})
                domain = str(document.get("domain") or "")
                if domain in ("", "general"):
                    domain = wording.words(group.split("/")[0])
                described = [str(document.get(k) or "") for k in ("description", "title")]
                name = wording.words(path.stem if path.stem != "run" else path.parent.name)
                area = wording.words(group.split("/")[0])
                title = wording.title(doc, "") or (name if name == area else f"{area}: {name}")
                summary = wording.summary(
                    doc,
                    text,
                    entry,
                    described,
                    extra.get("trained"),
                    domain,
                )
                summary = f"{summary} {checked(extra, entry)}"
                topic = wording.plain(str(document.get("title") or ""))
                params: dict[str, Any] = {"mode": "script", "script": script, "timeout_s": 3600}
                params.update(extra.get("params", {}))
                lines = table(
                    f"examples.{ident}",
                    {
                        "title": title,
                        "summary": summary,
                        "problem": topic if wording.acceptable(topic) else label(group),
                        "tags": list(dict.fromkeys(t for t in tags if t)),
                        "source": upstream.script_url(script, version),
                        "stages": ["prepare", "train", "evaluate", "visualise"],
                    },
                )
                lines += table(f"examples.{ident}.params", params)
                smoke: dict[str, Any] = {"timeout_s": 900, "short": True}
                if folder == "examples/quickstart":
                    smoke["env"] = {"PINNEAPPLE_QUICKSTART_SMOKE": "1"}
                lines += table(f"examples.{ident}.smoke", smoke)
                lines += table(f"examples.{ident}.dataset", archive)
                expected: dict[str, dict[str, Any]] = {
                    "eval/exit_code": {
                        "value": 0.0,
                        "tolerance": 0.0,
                        "direction": "lower",
                        "note": "the script finishes without an error",
                    }
                }
                errors = [k for k in recorded if k.startswith("stdout.") and ERROR_WORDS.search(k)]
                for key in errors[:3]:
                    if recorded[key] > 0:
                        expected["script/" + key[len("stdout.") :]] = {
                            "value": recorded[key],
                            "tolerance": 0.5,
                            "direction": "lower",
                            "note": "printed by the script; recorded in the PINNeAPPle repository",
                        }
                expected.update(extra.get("expected", {}))
                for key, entry in expected.items():
                    lines += table(f"examples.{ident}.expected.{json.dumps(key)}", entry)
                hardware: dict[str, Any] = {"gpus": 1 if uses_gpu else 0, "min_gpus": 0}
                seconds = recorded.get("script_seconds")
                if seconds:
                    hardware["minutes"] = round(seconds / 60.0, 2)
                    hardware["reference"] = (
                        "as recorded in the PINNeAPPle repository (CPU, one thread)"
                    )
                hardware.update(extra.get("hardware", {}))
                lines += table(f"examples.{ident}.hardware", hardware)
                lines += [
                    f"[[examples.{ident}.plots]]",
                    'title = "Loss"',
                    'keys = ["train/loss"]',
                    "log_y = true",
                ]
                out.append((ident, lines))
    return out


def showcase() -> dict[str, dict[str, str]]:
    """The examples shown first, with their hand-written card text (``showcase.toml``)."""
    return tomllib.loads((HERE / "showcase.toml").read_text(encoding="utf-8"))


#: Equations as a reader knows them, where the identifier's own words are not enough.
EQUATIONS = {
    "burgers": "Burgers' equation",
    "laplace": "Laplace's equation",
    "poisson": "Poisson's equation",
    "helmholtz": "the Helmholtz equation",
    "darcy": "Darcy flow",
    "incompressible_navier_stokes_2d": "the incompressible Navier-Stokes equations",
    "navier_stokes_incompressible": "the incompressible Navier-Stokes equations",
    "navier_stokes_energy_2d": "the Navier-Stokes equations with heat transport",
    "linear_elasticity": "linear elasticity",
    "linear_elasticity_plane_stress": "linear elasticity in plane stress",
    "linear_elasticity_plane_strain": "linear elasticity in plane strain",
    "axisymmetric_linear_elasticity": "axisymmetric linear elasticity",
    "heat_equation": "the heat equation",
    "heat_equation_transient": "the transient heat equation",
    "heat_equation_steady": "steady heat conduction",
    "heat_equation_steady_multilayer": "steady heat conduction through layers",
    "wave_equation": "the wave equation",
    "phonon_bte_1d_gray": "a simple phonon transport equation",
    "compressible_euler_2d": "the compressible Euler equations",
    "compressible_euler_rotating_3d": "the compressible Euler equations in a rotating frame",
    "compressible_euler_axisymmetric": "the axisymmetric compressible Euler equations",
    "euler_compressible_1d": "the compressible Euler equations",
    "compressor_meanline_1d": "the mean-line equations of a compressor",
    "bekker_wong_terramechanics": "the Bekker-Wong model of a wheel on soil",
    "black_scholes_1d": "the Black-Scholes equation",
    "heston_pde_2d": "the Heston equation for option prices",
    "shallow_water_2d": "the shallow-water equations",
    "stommel_gyre_2d": "Stommel's equation of a wind-driven ocean",
    "cr3bp_planar_synodic": "the restricted three-body problem",
    "kepler_two_body_orbit": "the motion of two bodies under gravity",
    "satellite_j2_perturbation": "a satellite orbit around a flattened Earth",
    "space_debris_cw_relative_motion": "the relative motion of two objects in orbit",
    "spacecraft_attitude_euler_rotation": "the rotation of a spacecraft",
    "lane_emden_polytrope": "the Lane-Emden equation for the density of a star",
    "schwarzschild_light_bending_weak_field": "the path of light past a massive body",
    "shakura_sunyaev_disk_1d": "the energy flux of an accretion disk",
    "reaction_diffusion_2d": "a reaction-diffusion equation",
    "maxwell_tm_frequency": "Maxwell's equations at one frequency",
    "maxwell_tm": "Maxwell's equations",
    "maxwell_tm_integral": "Maxwell's equations in integral form",
    "eddy_current_az": "the eddy-current equation",
    "electrostatics": "electrostatics",
    "electrostatics_integral": "Gauss's law in integral form",
    "magnetostatics_az": "magnetostatics",
    "phase_field_fracture_2d": "a phase-field model of fracture",
    "opinion_dynamics_2d": "a model of how opinions spread",
    "pk_two_compartment_ode": "a two-compartment model of a drug in the body",
    "sir_ode": "the SIR model of an epidemic",
    "thermoelasticity_2d": "thermoelasticity",
    "axisymmetric_linear_elasticity_torsion": "axisymmetric linear elasticity with torsion",
    "fredholm2": "a Fredholm integral equation",
    "volterra2": "a Volterra integral equation",
}


#: Presets whose coordinate ``t`` is a radius or an angle, not time.
RADIAL = {"lane_emden_polytrope", "shakura_sunyaev_accretion_disk"}
ANGULAR = {"schwarzschild_light_bending_weak_field"}


def preset_text(name: str, row: dict[str, Any], reference: str | None) -> tuple[str, str]:
    """Title and first sentence of a preset without a hand-written card."""
    coords = list(row["coords"])
    timed = any(c.lower() in TIME_COORDS for c in coords)
    axes = len([c for c in coords if c.lower() not in TIME_COORDS])
    kind = str(row.get("pde") or "")
    equation = EQUATIONS.get(kind) or wording.words(re.sub(r"_?[123]d(?=_|$)", "", kind))
    equation = equation if kind in EQUATIONS else equation[:1].lower() + equation[1:]
    where = f"in {axes}D" + (" over time" if timed else "") if axes else "over time"
    if name in RADIAL | ANGULAR:
        where = "over its radius" if name in RADIAL else "over its angle"
    checked = {
        "analytic": "compared with the exact solution",
        "reference": "compared with a classical solver",
        "fem": "compared with finite elements",
    }.get(str(reference), "without a reference solution to compare with")
    return wording.words(name), (
        f"Trains a physics-informed network on {equation} {where}, {checked}."
    )


def dimensions(coords: list[str]) -> int:
    """How many axes the viewer shows a problem on."""
    space = [c for c in coords if c.lower() not in TIME_COORDS]
    if len(coords) == 1:
        return 1
    return 2 if len(space) == 2 or (len(space) < len(coords) and len(space) <= 1) else 3


def preset_tables(
    ident: str, params: dict[str, Any], extra: dict[str, Any], coords: list[str], fields: list[str]
) -> list[str]:
    """The tables every solve example has after its description."""
    lines: list[str] = []
    dims = dimensions(coords)
    lines += table(f"examples.{ident}.params", params)
    lines += table(f"examples.{ident}.smoke", {"epochs": 30, "n_collocation": 256, "grid": 9})
    lines += table(
        f"examples.{ident}.dataset",
        {"name": "collocation points sampled from the problem's domain", "source": "generated"},
    )
    for key, entry in extra.get("expected", {}).items():
        lines += table(f"examples.{ident}.expected.{json.dumps(key)}", entry)
    hardware = {"gpus": 1, "min_gpus": 0, "distribution": "single"}
    hardware.update(extra.get("hardware", {}))
    lines += table(f"examples.{ident}.hardware", hardware)
    lines += [
        f"[[examples.{ident}.plots]]",
        'title = "Loss"',
        'keys = ["train/loss", "train/loss_pde"]',
        "log_y = true",
    ]
    lines += [
        f"[[examples.{ident}.plots]]",
        'title = "Speed"',
        'keys = ["train/steps_per_s"]',
    ]
    lines += table(f"examples.{ident}.view", {"kind": "grid", "dims": dims, "fields": fields[:6]})
    return lines


def reference_of(row: dict[str, Any]) -> str | None:
    """The first method that gives this preset a reference it can be judged by."""
    kind = str(row.get("pde") or "")
    if row.get("analytic") == "ok" or kind in cases.KNOWN:
        return "analytic"
    if row.get("reference") == "ok" and kind in solve.SOLVED_CLASSICALLY:
        return "reference"
    return "fem" if row.get("fem") == "ok" else None


def preset_notes() -> dict[str, str]:
    """What a user has to know about a preset before running it (``preset_notes.toml``)."""
    groups = tomllib.loads((HERE / "preset_notes.toml").read_text(encoding="utf-8"))
    return {name: str(g["text"]) for g in groups.values() for name in g["presets"]}


#: What was checked, and with which PINNeAPPle.
CHECK = "Checked on a cloud GPU: "


def with_version(text: str, extra: dict[str, Any]) -> str:
    """A result with the PINNeAPPle version it is of. A result of an earlier version is kept only
    where the code it ran is the same in the version of the catalogue."""
    version, now = str(extra.get("version", upstream.MEASURED_WITH)), upstream.CATALOGUE_VERSION
    what = f"with PINNeAPPle {version}" + ("" if version == now else f", unchanged in {now},")
    return text.replace("Checked on", f"Checked {what} on", 1).replace(
        "Measured:", f"Measured {what.rstrip(',')}:", 1
    )


#: What a check of an example script on a cloud GPU found, as the last words of its card.
CHECKED = {
    "ok": CHECK + "it runs to the end.",
    "short": CHECK + "its own short version runs to the end.",
    "serves": CHECK + "it does its work, then shows the result on a web page until it is stopped.",
    "failed": CHECK + "it stops with an error.",
    # no error is no result: these ended without one, and their output says what was missing
    "hollow": CHECK + "it ends without an error, but its main part does not run.",
    "nan": CHECK + "it runs to the end, but results it reports are not numbers (nan).",
    "helper": "This file only holds functions for the other scripts of its folder.",
}


#: Why a script stops, where the check could tell.
WHY = {
    "api": "it uses functions in a form that PINNeAPPle or its packages no longer have",
    "file": "it reads a file that is not in the repository, or that an earlier step did not write",
    "program": "it needs a package or program that is not installed with it",
    "device": "it mixes data on the processor and on the GPU",
}


def checked(extra: dict[str, Any], entry: dict[str, Any]) -> str:
    """Whether the script ran; a script that needs something a check does not have says so
    at the start of its card."""
    if entry.get("needs"):
        return "Not run in our checks."
    if extra.get("status") == "timeout":
        minutes = int(extra.get("minutes", 7))
        return with_version(CHECK, extra) + (
            "it takes longer than an hour here."
            if minutes >= 60
            else f"it was stopped after {minutes} minutes, before its end."
        )
    said = with_version(
        CHECKED.get(str(extra.get("status", "")), "Not run in our checks yet."), extra
    )
    why = WHY.get(str(extra.get("why", "")))
    if not why:
        return said
    return said.replace("it stops with an error.", f"it stops, because {why}.").replace(
        "its main part does not run.", f"its main part does not run, because {why}."
    )


def first(extra: dict[str, Any]) -> list[str]:
    """The tag of the examples shown first: only what a run has matched with its reference."""
    return ["showcase"] if str(extra.get("verdict", "")).startswith("matches") else []


def outcome(extra: dict[str, Any]) -> str:
    """What a reference run measured, as the first words of an example's description."""
    verdict = str(extra.get("verdict", ""))
    return with_version(f"Measured: {verdict}.", extra) if verdict else "Not measured yet."


def case_examples(presets: dict[str, Any], measured: dict[str, Any]) -> list[tuple[str, list[str]]]:
    """One example per case: a preset with the source it needs and its exact solution."""
    out: list[tuple[str, list[str]]] = []
    cards = showcase()
    for name, case in cases.CASES.items():
        if case.problem not in presets:
            continue
        row, ident = presets[case.problem], f"case-{name}"
        coords, fields = list(row["coords"]), list(row["fields"])
        extra = measured.get(ident, {})
        lines = table(
            f"examples.{ident}",
            {
                "title": cards[ident]["title"],
                "summary": f"{cards[ident]['text']} {outcome(extra)}",
                "problem": f"{str(row.get('pde') or '').replace('_', ' ')}: "
                f"fields {', '.join(fields)} over {', '.join(coords)}",
                "tags": first(extra) + ["preset", "pinn", f"{len(coords)}d", "reference-analytic"],
                "source": f"{upstream.REPOSITORY}/tree/"
                f"{upstream.tag(upstream.CATALOGUE_VERSION)}/{PRESETS_PATH}",
                "stages": ["prepare", "train", "evaluate", "export", "visualise"],
            },
        )
        params = {
            "mode": "solve", "case": name, "architecture": "modified_mlp", "epochs": 40000,
            "n_collocation": 4096, "lr": 1e-3, "seed": 0,
        }  # fmt: skip
        params.update(extra.get("params", {}))
        out.append((ident, lines + preset_tables(ident, params, extra, coords, fields)))
    return out


def preset_examples(
    presets: dict[str, Any], version: str, measured: dict[str, Any]
) -> list[tuple[str, list[str]]]:
    out: list[tuple[str, list[str]]] = []
    notes, cards = preset_notes(), showcase()
    for name, row in sorted(presets.items()):
        if row.get("pinn") != "ok":
            continue
        ident = "solve-" + slug(name)
        coords, fields = list(row["coords"]), list(row["fields"])
        reference = reference_of(row)
        domain = ", ".join(f"{c} in [{a:g}, {b:g}]" for c, (a, b) in row["bounds"].items())
        space = [c for c in coords if c.lower() not in TIME_COORDS]
        has_time = len(space) < len(coords)
        extra = measured.get(ident, {})
        params: dict[str, Any] = {
            "mode": "solve",
            "problem": name,
            "architecture": "modified_mlp",
            "epochs": 40000,
            "n_collocation": 4096,
            "lr": 1e-3,
            "seed": 0,
            "reference": reference or "none",
        }
        params.update(extra.get("params", {}))
        equation = str(row.get("pde") or "").replace("_", " ")
        card, text = preset_text(name, row, reference)
        if ident in cards:
            card, text = cards[ident]["title"], cards[ident]["text"]
        lines = table(
            f"examples.{ident}",
            {
                "title": card,
                "summary": " ".join(x for x in (text, notes.get(name), outcome(extra)) if x),
                "problem": f"{equation}: fields {', '.join(fields)} over {domain}",
                "tags": (first(extra) if ident in cards else [])
                + ["preset", "pinn", f"{len(coords)}d"]
                + (["time-dependent"] if has_time else [])
                + ([f"reference-{reference}"] if reference else ["no-reference"]),
                "source": f"{upstream.REPOSITORY}/tree/{upstream.tag(version)}/{PRESETS_PATH}",
                "stages": ["prepare", "train", "evaluate", "export", "visualise"],
            },
        )
        lines += preset_tables(ident, params, extra, coords, fields)
        out.append((ident, lines))
    return out


def template(name: str, version: str) -> str:
    """A hand-written part of ``framework.toml`` with the version filled in."""
    text = (HERE / name).read_text(encoding="utf-8")
    for key, value in (
        ("@VERSION@", version),
        ("@TAG@", upstream.tag(version)),
        ("@REPOSITORY@", upstream.REPOSITORY),
        ("@ARCHIVE@", upstream.archive_url(version)),
    ):
        text = text.replace(key, value)
    return text


def build(tree: Path, presets: dict[str, Any], measured: dict[str, Any], version: str) -> str:
    parts = [template("catalogue_header.toml", version)]
    examples = preset_examples(presets, version, measured)
    examples += case_examples(presets, measured)
    examples += script_examples(tree, version, measured)
    parts.append(f"\n# ---- problem presets and example scripts: {len(examples)} examples ----")
    for _ident, lines in examples:
        parts.append("\n" + "\n".join(lines))
    parts.append("\n" + template("catalogue_fixed.toml", version))
    return "\n".join(parts).rstrip() + "\n"


def _limited(seconds: int, call: Any) -> str:
    """``ok``, or why ``call`` failed, giving up after ``seconds``."""
    import signal

    def expired(signum: int, frame: Any) -> None:
        raise TimeoutError(f"did not finish in {seconds} s")

    has_alarm = hasattr(signal, "SIGALRM")
    if has_alarm:
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(seconds)
    try:
        call()
        return "ok"
    except Exception as exc:  # noqa: BLE001 - the reason is the record
        return f"{type(exc).__name__}: {(str(exc).splitlines() or [''])[0][:200]}"
    finally:
        if has_alarm:
            signal.alarm(0)


def probe_presets(known: dict[str, Any] | None = None, seconds: int = 300) -> dict[str, Any]:
    """Which presets train from their name and which reference each has (needs PINNeAPPle).
    Rows of ``known`` are kept as they are."""
    import warnings

    import pinneapple as pp  # pyright: ignore[reportMissingImports]

    warnings.simplefilter("ignore")
    out: dict[str, Any] = dict(known or {})
    for name in pp.list_presets():
        if name in out:
            continue
        spec = pp.get_preset(name)
        row: dict[str, Any] = {
            "coords": list(spec.coords),
            "fields": list(spec.fields),
            "pde": getattr(spec.pde, "kind", None),
            "bounds": {k: [float(a), float(b)] for k, (a, b) in dict(spec.domain_bounds).items()},
        }
        row["pinn"] = _limited(
            seconds, lambda name=name: pp.solve(name, method="pinn", epochs=1, n_collocation=64)
        )
        for method in ("analytic", "reference", "fem"):
            row[method] = _limited(
                seconds, lambda name=name, method=method: pp.solve(name, method=method)
            )
        out[name] = row
        print(name, row["pinn"][:40], row["reference"][:40], file=sys.stderr, flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m frontier_pinneapple.catalogue", description=__doc__
    )
    parser.add_argument(
        "repository", nargs="?", help="a PINNeAPPle checkout at the catalogue's tag"
    )
    parser.add_argument("--presets", type=Path, default=PRESETS)
    parser.add_argument("--measured", type=Path, default=MEASURED)
    parser.add_argument("--version", default=upstream.CATALOGUE_VERSION)
    parser.add_argument(
        "--check", action="store_true", help="exit 1 when framework.toml would change"
    )
    parser.add_argument("--probe-presets", action="store_true", help="write presets.json and exit")
    args = parser.parse_args(argv)
    if args.probe_presets:
        known = json.loads(args.presets.read_text()) if args.presets.is_file() else {}
        args.presets.write_text(json.dumps(probe_presets(known), indent=1, sort_keys=True) + "\n")
        return 0
    if not args.repository:
        parser.error("name the PINNeAPPle checkout")
    presets = json.loads(args.presets.read_text()) if args.presets.is_file() else {}
    measured = json.loads(args.measured.read_text()) if args.measured.is_file() else {}
    text = build(Path(args.repository), presets, measured, args.version)
    if args.check:
        return 0 if TARGET.is_file() and TARGET.read_text(encoding="utf-8") == text else 1
    TARGET.write_text(text, encoding="utf-8")
    print(f"{TARGET}: {text.count('[examples.') - text.count('.params]') * 0} tables")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
