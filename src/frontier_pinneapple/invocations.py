# SPDX-License-Identifier: Apache-2.0
"""How each example script is started: its arguments and what has to exist before it runs.

Most scripts run without arguments. The ones that do not are listed in ``invocations.toml``
with the smallest settings that still show the whole example, the steps that prepare their
input, and, where a run cannot prepare it, what they need.
"""

from __future__ import annotations

import os
import re
import shutil
import tomllib
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

FILE = Path(__file__).with_name("invocations.toml")
NEWEST = "newest:"
SHORT_FLAGS = ("--smoke", "--quick", "--fast", "--short")


@dataclass(frozen=True)
class Step:
    """One preparation step: a script to run or a file to fetch, unless ``makes`` exists."""

    makes: str
    run: tuple[str, ...] = ()
    fetch: str = ""


@dataclass(frozen=True)
class Invocation:
    args: tuple[str, ...] = ()
    before: tuple[Step, ...] = field(default=())
    needs: str = ""
    env: Mapping[str, str] = field(default_factory=dict)
    note: str = ""
    processes: int = 0  # started by PyTorch's launcher with this many processes


def visible_gpus() -> int:
    """How many GPUs a script started here sees."""
    from frontier.frameworks import launch

    return len(launch.visible_gpus())


@cache
def table() -> dict[str, dict[str, Any]]:
    return tomllib.loads(FILE.read_text(encoding="utf-8"))


def short_flag(tree: Path, script: str) -> str | None:
    """The option a script itself offers for a short run, if it has one."""
    text = (tree / script).read_text(encoding="utf-8", errors="replace")
    for flag in SHORT_FLAGS:
        if re.search(rf"add_argument\(\s*[\"']{flag}[\"'][^)]*store_true", text):
            return flag
    return None


def invocation(tree: Path, script: str, params: Mapping[str, Any]) -> Invocation:
    """How to start ``script`` with the run's ``params``: ``args`` replaces the arguments
    of the table, ``short`` adds the option the script offers for a short run."""
    entry = table().get(script, {})
    own = params.get("args")
    if own:
        args = [str(a) for a in own]
        needs = ""
    else:
        args = [str(a) for a in entry.get("args", ())]
        needs = "; ".join(str(entry[k]) for k in ("needs", "how") if entry.get(k))
        key = str(entry.get("key", ""))
        given = {**os.environ, **{str(k): v for k, v in dict(params.get("env") or {}).items()}}
        if key and given.get(key):
            needs = ""
        if params.get("short") and (flag := short_flag(tree, script)) and flag not in args:
            args.append(flag)
    before = tuple(
        Step(makes=str(s["makes"]), run=tuple(map(str, s.get("run", ()))), fetch=s.get("fetch", ""))
        for s in entry.get("before", ())
    )
    env = {str(k): str(v) for k, v in dict(entry.get("env") or {}).items()}
    processes = max(visible_gpus(), 1) if entry.get("torchrun") else 0
    note = str(entry.get("note", ""))
    return Invocation(tuple(args), before, needs, env, note, processes)


def resolve(tree: Path, args: tuple[str, ...]) -> list[str]:
    """The arguments with every ``newest:<pattern>`` replaced by what it stands for."""
    out: list[str] = []
    for arg in args:
        if arg.startswith(NEWEST):
            found = sorted(tree.glob(arg[len(NEWEST) :]), key=lambda p: p.stat().st_mtime)
            if not found:
                raise FileNotFoundError(f"nothing matches {arg[len(NEWEST) :]}")
            arg = found[-1].relative_to(tree).as_posix()
        out.append(arg)
    return out


def fetch(tree: Path, step: Step, timeout_s: float = 600.0) -> None:
    """Download the file of a step; a broken download leaves nothing behind."""
    target = tree / step.makes
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    request = urllib.request.Request(step.fetch, headers={"User-Agent": "frontier-pinneapple"})  # noqa: S310
    try:
        with (
            urllib.request.urlopen(request, timeout=timeout_s) as response,  # noqa: S310
            part.open("wb") as handle,
        ):
            shutil.copyfileobj(response, handle)
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
