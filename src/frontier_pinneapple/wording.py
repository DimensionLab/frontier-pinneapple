# SPDX-License-Identifier: Apache-2.0
"""What the template cards say: a title and one or two plain sentences per example.

An example script describes itself in its docstring, which mixes prose with usage lines,
underlined headings, lists and file names. The rules here keep the first sentence of real
prose, and :func:`facts` adds what can be read from the script: whether it trains a network and
in how many dimensions it works. Text that breaks a rule is dropped, never repaired by guessing.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

TITLE_LENGTH = 90
SENTENCE_LENGTH = 260

#: What must not reach a card: usage text, underlines, paths, code and command lines.
RAW = re.compile(
    r"\busage\b|[-=~_*#]{3,}|##|\bpython3?\s+-|\bpython3?\s+\S+\.py|\bpip install\b|"
    r"\.(?:py|json|jsonl|ya?ml|toml|md|png|gif|mp4|zip|csv|npz|npy|stl|html|dxf|pt|txt|ipynb)\b|"
    r"\w[\w.-]*/[\w.-]+/|\bexamples/|\bdocs/|(?<!\w)--?[a-zA-Z][\w-]+|::|:\w+:|\w\(\)|"
    r"\b\w+\.\w+\.\w+|\w_\w|[{}<>|`$\\=≈→√∇∂²³₀₁₂φψωνε]|\w/(?=[\s.,)]|$)|https?:|#\d+|\bissue\b|\bPR\b",
    re.IGNORECASE,
)
_FOREIGN = re.compile(r"\b(?:não|uma|para|dos|das|também|são|pelo|cada)\b", re.IGNORECASE)
_LIST = re.compile(r"\s(?:[-*•]\s|\(?\d{1,2}[.)]\s)")
_OPENERS = re.compile(
    r"^(?:(?:example|demo|script|stage|step|part|visuali[sz]ation|quickstart)\s*\d*\w?(?:\s+of\s+[^:]{3,50})?\s*[:.—-]+\s*|"
    r"\d+\w?(?:[.):]+\s+|\s+[—-]\s+))+",
    re.IGNORECASE,
)
#: Full stops that do not end a sentence.
_SHORT = re.compile(r"\b(al|e\.g|i\.e|approx|vs|cf|Fig|Eq|No|resp|incl|ca)\.")
_NAMES = {
    "em": "Electromagnetic", "tm": "TM", "te": "TE", "2d": "2D", "3d": "3D", "1d": "1D",
    "cw": "CW", "nfw": "NFW", "pcb": "PCB", "cpu": "CPU", "cr3bp": "Three-body (CR3BP)",
    "ns": "Navier-Stokes", "pk": "Pharmacokinetic", "sir": "SIR", "tc50": "TC50", "pde": "PDE",
    "az": "", "pinn": "PINN", "fno": "FNO", "cfd": "CFD", "fdm": "FDM", "fem": "FEM",
    "lbm": "LBM", "llm": "LLM", "usd": "USD", "onnx": "ONNX", "uq": "UQ", "rom": "ROM",
    "gnn": "GNN", "ode": "ODE", "stl": "STL", "ddp": "DDP", "hht": "HHT", "fft": "FFT",
    "lstm": "LSTM", "api": "API", "naca": "NACA", "mhd": "MHD", "burgers": "Burgers",
    "darcy": "Darcy", "helmholtz": "Helmholtz", "poisson": "Poisson", "laplace": "Laplace",
    "heston": "Heston", "kepler": "Kepler", "stokes": "Stokes", "fredholm": "Fredholm",
    "volterra": "Volterra", "lame": "Lamé", "mises": "Mises",
    "black": "Black", "scholes": "Scholes",
    "shakura": "Shakura", "sunyaev": "Sunyaev", "lane": "Lane", "emden": "Emden",
    "bekker": "Bekker", "wong": "Wong", "yaml": "YAML", "gpu": "GPU", "cad": "CAD",
    "cadquery": "CadQuery", "deeponet": "DeepONet", "xtfc": "X-TFC", "pod": "POD", "dmd": "DMD",
    "ts": "time-series models", "timeseries": "time-series", "synth": "synthetic",
    "f1": "Formula 1",
    "spm": "SPM", "pmsm": "PMSM", "sdf": "SDF", "upd": "UPD", "doe": "design of experiments",
    "nvidia": "NVIDIA", "openfoam": "OpenFOAM", "lj": "Lennard-Jones", "md": "molecular dynamics",
    "hilbert": "Hilbert", "huang": "Huang", "pinns": "PINNs", "http": "HTTP", "cli": "CLI",
}  # fmt: skip


def words(name: str) -> str:
    """An identifier as words: ``em_wire_az`` -> ``Electromagnetic wire``."""
    parts = [p for p in re.split(r"[_\-\s]+", name) if p and not (p.isdigit() and len(p) <= 2)]
    out = " ".join(w for w in (_NAMES.get(p.lower(), p) for p in parts) if w)
    return out[:1].upper() + out[1:]


def plain(text: str) -> str:
    """Prose without its mark-up: roles, literals and emphasis become their words."""
    text = re.sub(r":\w+:`~?([^`<]+?)(?:\s*<[^>]*>)?`", lambda m: m.group(1).split(".")[-1], text)
    text = re.sub(r"``([^`]*)``|`([^`]*)`", lambda m: m.group(1) or m.group(2) or "", text)
    text = re.sub(
        r"\*\*([^*]+)\*\*|(?<!\w)\*([^*\s][^*]*)\*", lambda m: m.group(1) or m.group(2), text
    )
    # a technical word followed by its plainer name in brackets: the plainer one is enough
    text = re.sub(r"\b\w+ \((skimmer)\)", r"\1", text)
    # an aside that is only code or a path says nothing on a card
    text = re.sub(r"\s*\(([^()]*)\)", lambda m: "" if RAW.search(m.group(1)) else m.group(0), text)
    return re.sub(r"\s+", " ", text).strip()


def acceptable(sentence: str) -> bool:
    return not RAW.search(sentence) and not _FOREIGN.search(sentence)


def sentences(paragraph: str) -> list[str]:
    """The sentences of a paragraph up to its first list; a heading or a lead-in to a list
    is not one."""
    if re.search(r"^\s*[-=~^*#]{3,}\s*$", paragraph, re.MULTILINE):
        return []
    lines = paragraph.strip().splitlines()
    if lines and re.match(r"\s*(?:[-*•]|\(?\d{1,2}[.)])\s", lines[0]):
        return []
    if any(len(line) - len(line.lstrip()) >= 4 for line in lines[:1]):
        return []  # an indented block is code
    kept = _LIST.split(plain(paragraph))[0].strip()
    return [s for s in _split(kept) if not s.endswith(":")]


def _split(text: str) -> list[str]:
    """Text as sentences, with the full stops of abbreviations left alone."""
    held = _SHORT.sub(lambda m: m.group(1) + "\0", text)
    found = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])", held)
    return [s.replace("\0", ".").strip() for s in found if s.strip()]


def whole(sentence: str) -> bool:
    """Whether a sentence is complete: nothing cut off, every bracket closed."""
    return sentence.count("(") == sentence.count(")") and not re.search(
        r"(?:[,;:(–—-]|\bet al\.?|\b(?:and|or|the|of|with|to|in))\.?$", sentence
    )


def first_sentence(paragraphs: Iterable[str]) -> str:
    """The first sentence of real prose: long enough to say something, short enough to read."""
    for paragraph in paragraphs:
        for found in sentences(paragraph):
            sentence = _OPENERS.sub("", found).strip()
            count = len(sentence.split())
            if count < 6 or len(sentence) > SENTENCE_LENGTH or not whole(sentence):
                continue
            if acceptable(sentence):
                sentence = sentence[0].upper() + sentence[1:]
                return sentence if sentence[-1] in ".!?" else sentence + "."
    return ""


def shorten(text: str, limit: int) -> str:
    """Text cut at a clause, not in the middle of one."""
    if len(text) <= limit:
        return text
    for mark in (": ", "; ", " — ", " -- ", ", ", " ("):
        head = text[: limit + 1].rsplit(mark, 1)[0] if mark in text[: limit + 1] else ""
        if len(head) >= 20:
            return head.rstrip(" ,;:.")
    return text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:.")


def title(docstring: str, fallback: str) -> str:
    """The first sentence of a docstring as a title, or the file's own name as words."""
    head = docstring.strip().split("\n\n")[0]
    line = _OPENERS.sub("", plain(head)).strip()
    line = (_split(line) or [""])[0].rstrip(" .:")
    line = shorten(line, TITLE_LENGTH)
    if len(line.split()) < 2 or not acceptable(line) or not whole(line):
        return fallback
    return line[0].upper() + line[1:]


_TRAINS = re.compile(
    r"\.backward\(|\bTrainer\(|\bsolve_pde\(|method=[\"']pinn|train_within_budget|run_benchmark\(|"
    r"\btrain_\w+\(|SurrogatePipeline|run_experiment\(|fit_surrogate\(|benchmark\.run\(|\bfinetune\(|"
    r"\.fit\([^)]*(?:epochs|loader)|optim\.(?:Adam|SGD|LBFGS)"
)


def facts(source: str, about: str = "", trained: bool | None = None) -> str:
    """What the script does: trains or not, and in which dimensions. ``trained`` is what a run
    measured; without one, training is claimed only where the source shows it, and nothing is
    said where it does not (a library call may train out of sight)."""
    spatial = ""
    for text, times in ((about, 1), (source, 3)):
        for mark in ("3", "2"):
            if not spatial and len(re.findall(rf"\b{mark}[- ]?[dD]\b", text)) >= times:
                spatial = f"{mark}D"
    if trained or (trained is None and _TRAINS.search(source)):
        kind = "Trains a network"
    else:
        kind = "" if trained is None else "Trains nothing"
    if kind and spatial:
        return f"{kind}; works in {spatial}."
    return f"{kind}." if kind else f"Works in {spatial}." if spatial else ""


def summary(
    docstring: str,
    source: str,
    entry: Mapping[str, object],
    described: Iterable[str] = (),
    trained: bool | None = None,
    group: str = "",
) -> str:
    """The card of a script: what it does, the facts, then what a user has to know first."""
    paragraphs = [p for p in re.split(r"\n\s*\n", docstring) if p.strip()]
    head = paragraphs[:1]
    said = first_sentence([*paragraphs[1:], *described, *head])
    known = title(docstring, "").lower()
    if known and (said.lower().startswith(known) or known.startswith(said.rstrip(".").lower())):
        rest = [p for p in [*paragraphs[1:], *described] if said.rstrip(".") not in plain(p)]
        said = first_sentence(rest)
        said = "" if said.lower().startswith(known) else said
    if not said and group:
        topic = group if group[:2].isupper() else group[:1].lower() + group[1:]
        said = f"One of PINNeAPPle's examples on {topic}."
    parts = [said, facts(source, docstring, trained)]
    if entry.get("needs"):
        parts.insert(0, f"Needs {entry['needs']}.")
    if entry.get("defect"):
        parts.append(f"Known defect: {entry['defect']}")
    if entry.get("note"):
        parts.append(str(entry["note"]))
    return " ".join(p for p in parts if p)
