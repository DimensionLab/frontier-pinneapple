# SPDX-License-Identifier: Apache-2.0
"""The PINNeAPPle source tree that belongs to the installed PINNeAPPle.

The example scripts are not part of the PINNeAPPle wheel: they live in its repository. A run
that executes one gets the repository at the tag of the installed version, once per data
folder, and runs the script from the root of that tree as its own guide says.
"""

from __future__ import annotations

import json
import os
import shutil
import tarfile
from importlib import metadata
from pathlib import Path
from typing import Any

REPOSITORY = "https://github.com/PINNeAPPle-Labs/PINNeAPPle"
DISTRIBUTION = "pinneapple"
#: The release this extension's example catalogue was built from.
CATALOGUE_VERSION = "1.2.0"
#: The version the results in measured.json are of, where an entry names none. The scripts and the
#: library code they run are the same in both; entries this does not hold for name their version.
MEASURED_WITH = "1.1.1"
#: Top-level folders a script never needs; left out to keep the tree small.
SKIPPED = ("lab", ".github")
#: `docs/` holds the walkthrough scripts and nothing else a script reads.
KEPT_UNDER_DOCS = "docs/program/walkthrough"

_MARKER = ".frontier-source.json"


def installed_version() -> str:
    """Version of the installed PINNeAPPle, or the catalogue's when it is not installed."""
    try:
        return metadata.version(DISTRIBUTION)
    except metadata.PackageNotFoundError:
        return CATALOGUE_VERSION


def tag(version: str) -> str:
    return f"v{version}"


def archive_url(version: str) -> str:
    return f"{REPOSITORY}/archive/refs/tags/{tag(version)}.tar.gz"


def script_url(script: str, version: str = CATALOGUE_VERSION) -> str:
    return f"{REPOSITORY}/blob/{tag(version)}/{script}"


def _wanted(parts: tuple[str, ...]) -> bool:
    if not parts:
        return False
    if parts[0] in SKIPPED:
        return False
    if parts[0] == "docs":
        return "/".join(parts).startswith(KEPT_UNDER_DOCS)
    return True


def unpack(archive: Path, target: Path) -> None:
    """Unpack a repository archive into ``target`` without its top-level folder."""
    staging = target.with_name(target.name + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    with tarfile.open(archive) as tar:
        for member in tar:
            parts = Path(member.name).parts[1:]
            if not _wanted(parts) or not (member.isfile() or member.isdir()):
                continue
            member.name = str(Path(*parts))
            tar.extract(member, staging, filter="data")
    if target.exists():
        shutil.rmtree(target)
    staging.rename(target)


#: Folders PINNeAPPle renamed while their scripts still read files under the old name.
RENAMED = {
    "examples/pinneapple_arena": "examples/benchmark_suite",
    "examples/pinneapple_data": "examples/data_pipeline",
    "examples/pinneapple_design": "examples/geometry",
    "examples/pinneapple_models": "examples/architectures",
    "examples/pinneapple_models_showcase": "examples/architectures",
    "examples/pinneapple_problemdesign": "examples/problem_designer",
    "examples/pinneapple_researcher": "examples/hpo_experiments",
    "examples/pinneapple_solvers": "examples/numerical_solvers",
    "examples/pinneapple_timeseries": "examples/time_series",
    "configs": "projects/configs",
}


def link_renamed(tree: Path) -> list[str]:
    """Links from the old names of folders to the folders; the names that were made.
    Only for the tree this package unpacked, never in a checkout of the user's."""
    made = []
    for old, new in RENAMED.items():
        link, folder = tree / old, tree / new
        if link.exists() or link.is_symlink() or not folder.is_dir():
            continue
        try:
            link.symlink_to(os.path.relpath(folder, link.parent), target_is_directory=True)
        except OSError:  # a file system without links: the script says which file it misses
            break
        made.append(old)
    return made


def source_tree(ctx: Any) -> Path:
    """The repository tree for this run.

    ``params.source_dir`` names a checkout to use as it is. Otherwise the archive of the
    installed version's tag is fetched into the framework's data folder and unpacked once.
    """
    explicit = ctx.params.get("source_dir")
    if explicit:
        tree = Path(str(explicit)).expanduser()
        if not (tree / "examples").is_dir():
            raise FileNotFoundError(f"source_dir {tree} has no examples folder")
        return tree
    version = str(ctx.params.get("source_version") or installed_version())
    tree = Path(ctx.data_dir) / f"source-{tag(version)}"
    marker = tree / _MARKER
    if marker.is_file():
        link_renamed(tree)
        return tree
    archive = ctx.fetch(archive_url(version), name=f"PINNeAPPle-{version}.tar.gz")
    unpack(Path(archive), tree)
    link_renamed(tree)
    marker.write_text(json.dumps({"repository": REPOSITORY, "tag": tag(version)}))
    return tree


def source_record(tree: Path) -> dict[str, Any]:
    """What the tree is, for the run's record."""
    marker = tree / _MARKER
    if marker.is_file():
        return dict(json.loads(marker.read_text()))
    return {"repository": REPOSITORY, "tag": "", "checkout": "user"}
