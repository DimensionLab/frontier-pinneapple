# SPDX-License-Identifier: Apache-2.0
"""The catalogue is of one PINNeAPPle version: a run must not get another one by itself."""

from __future__ import annotations

import tomllib
from pathlib import Path

from frontier_pinneapple import upstream

ROOT = Path(upstream.__file__).parent
LIMIT = "pinneapple>=1.2.0,<1.3"


def test_a_run_gets_the_version_the_catalogue_was_checked_with() -> None:
    assert upstream.CATALOGUE_VERSION == "1.2.0"
    header = tomllib.loads((ROOT / "framework.toml").read_text(encoding="utf-8"))
    assert LIMIT in header["environment"]["python"]
    project = tomllib.loads((ROOT.parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    assert LIMIT in project["project"]["optional-dependencies"]["pinneapple"]
