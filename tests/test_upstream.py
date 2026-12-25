# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import io
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from frontier_pinneapple import upstream


def archive(path: Path) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name in (
            "PINNeAPPle-9/examples/a/run.py",
            "PINNeAPPle-9/docs/guide.md",
            "PINNeAPPle-9/docs/program/walkthrough/code/01.py",
            "PINNeAPPle-9/lab/big.bin",
            "PINNeAPPle-9/data/table.csv",
        ):
            info = tarfile.TarInfo(name)
            info.size = 2
            tar.addfile(info, io.BytesIO(b"x\n"))
    return path


def test_unpack_keeps_what_scripts_need(tmp_path: Path) -> None:
    target = tmp_path / "source"
    upstream.unpack(archive(tmp_path / "a.tar.gz"), target)
    kept = sorted(p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file())
    assert kept == ["data/table.csv", "docs/program/walkthrough/code/01.py", "examples/a/run.py"]


def test_source_tree_is_fetched_once(tmp_path: Path) -> None:
    packed = archive(tmp_path / "a.tar.gz")
    calls: list[str] = []

    def fetch(url: str, name: str | None = None, sha256: str | None = None) -> Path:
        calls.append(url)
        return packed

    ctx = SimpleNamespace(params={"source_version": "9"}, data_dir=tmp_path / "data", fetch=fetch)
    tree = upstream.source_tree(ctx)
    assert (tree / "examples/a/run.py").is_file()
    assert upstream.source_tree(ctx) == tree and calls == [upstream.archive_url("9")]
    assert upstream.source_record(tree)["tag"] == "v9"


def test_a_named_checkout_is_used_as_it_is(tmp_path: Path) -> None:
    (tmp_path / "checkout" / "examples").mkdir(parents=True)
    ctx = SimpleNamespace(params={"source_dir": str(tmp_path / "checkout")}, data_dir=tmp_path)
    assert upstream.source_tree(ctx) == tmp_path / "checkout"
    with pytest.raises(FileNotFoundError):
        upstream.source_tree(
            SimpleNamespace(params={"source_dir": str(tmp_path)}, data_dir=tmp_path)
        )


def test_renamed_example_folders_are_found_under_their_old_name(tmp_path: Path) -> None:
    configs = tmp_path / "examples" / "benchmark_suite" / "configs"
    configs.mkdir(parents=True)
    (configs / "task.yaml").write_text("a: 1")
    (tmp_path / "projects" / "configs").mkdir(parents=True)
    assert upstream.link_renamed(tmp_path) == ["examples/pinneapple_arena", "configs"]
    assert (tmp_path / "configs").resolve() == (tmp_path / "projects" / "configs").resolve()
    old = tmp_path / "examples" / "pinneapple_arena" / "configs" / "task.yaml"
    assert old.read_text() == "a: 1"
    assert upstream.link_renamed(tmp_path) == []  # a second run finds them there
