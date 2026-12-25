# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from frontier_pinneapple import film, solve  # noqa: E402


def test_field_film_with_and_without_reference(tmp_path: Path) -> None:
    x, y = np.linspace(0, 1, 12), np.linspace(0, 2, 9)
    truth = np.outer(np.sin(x), np.cos(y))
    frames = np.stack([truth * scale for scale in (0.2, 0.6, 1.0)])
    labels = ["training step 0", "training step 10", "training step 20"]
    with_reference = film.field_film(
        tmp_path / "a", frames, truth, x=x, y=y, labels=labels, name="u", fps=2
    )
    alone = film.field_film(tmp_path / "b", frames, None, x=x, y=y, labels=labels, name="u", fps=2)
    for path in (with_reference, alone):
        assert path.suffix in (".mp4", ".gif") and path.stat().st_size > 1000


def test_curve_film_of_two_fields(tmp_path: Path) -> None:
    t = np.linspace(0, 1, 20)
    truth = np.stack([np.sin(t), np.cos(t)], axis=1)
    frames = np.stack([truth * scale for scale in (0.5, 1.0)])
    path = film.curve_film(
        tmp_path / "c", frames, truth, x=t, labels=["step 0", "step 5"], names=["a", "b"], fps=2
    )
    assert path.stat().st_size > 1000


def test_film_data_is_kept_without_ffmpeg_and_rendered_later(tmp_path: Path, monkeypatch) -> None:
    x, y = np.linspace(0, 1, 10), np.linspace(0, 1, 8)
    frames = np.stack([np.outer(x, y) * scale for scale in (0.5, 1.0)])
    monkeypatch.setattr(film, "_ffmpeg", lambda: None)
    gif = film.make(
        tmp_path / "u", "field", frames, frames[-1], x=x, y=y, labels=["a", "b"], name="u",
        axes=("x", "t"), caption="c", fps=2,
    )  # fmt: skip
    assert gif.suffix == ".gif" and (tmp_path / "u.film.npz").is_file()
    monkeypatch.undo()
    assert film.main([str(tmp_path)]) == 0
    assert (tmp_path / "u.mp4").is_file() or (tmp_path / "u.gif").stat().st_size > 1000


@pytest.mark.parametrize(
    ("axes", "height", "aspect"),
    [(("x", "y"), 1.0, 1.0), (("x", "t"), 1.0, "auto"), (("x", "y"), 0.01, "auto")],
)
def test_only_two_lengths_share_a_scale(tmp_path: Path, monkeypatch, axes, height, aspect) -> None:
    seen: list[object] = []
    plt = film._pyplot()
    monkeypatch.setattr(plt, "close", lambda figure: seen.append(figure.axes[0].get_aspect()))
    frames = np.random.default_rng(0).random((2, 6, 5))
    x, y = np.linspace(0, 1, 6), np.linspace(0, height, 5)
    film.field_film(tmp_path / "f", frames, None, x=x, y=y, labels=["", ""], name="u", axes=axes)
    assert seen == [aspect]


def test_a_volume_is_cut_where_its_fields_show() -> None:
    grid = {c: np.linspace(-0.5, 0.5, 9) for c in ("x", "y", "z")}
    x, _, z = np.meshgrid(*grid.values(), indexing="ij")
    run = solve.Solve()
    run.problem, run.grid = SimpleNamespace(coords=("x", "y", "z")), grid
    assert run._cut("z") == 4  # without a reference: the middle
    wave = np.cos(np.pi * x)
    run.truth = np.stack([wave * np.cos(np.pi * z), wave * np.sin(2 * np.pi * z)], -1).reshape(
        -1, 2
    )
    # the second field vanishes in the middle; these two cuts show both equally well
    assert abs(grid["z"][run._cut("z")]) in (0.125, 0.25)
    run.truth = run.truth[:, :1]
    assert run._cut("z") == 4


def test_the_error_colours_fit_all_frames_of_a_moving_field(tmp_path: Path, monkeypatch) -> None:
    seen: list[float] = []
    plt = film._pyplot()
    monkeypatch.setattr(
        plt, "close", lambda figure: seen.append(figure.axes[2].images[0].get_clim()[1])
    )
    x = np.linspace(0, 1, 6)
    truth = np.zeros((3, 6, 6))
    frames = truth + np.array([0.1, 0.5, 0.0])[:, None, None]
    how = {"x": x, "y": x, "labels": ["", "", ""], "name": "u"}
    film.field_film(tmp_path / "moving", frames, truth, **how)
    frames[-1] = 0.2
    film.field_film(tmp_path / "learning", frames, truth[0], **how)
    assert seen == [0.5, 0.2]
