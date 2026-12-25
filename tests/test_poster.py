# SPDX-License-Identifier: Apache-2.0
"""The pictures without text, on simple formulas and in the size of a thumbnail."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from frontier_pinneapple import poster  # noqa: E402

LOOK = poster.Look(size=(160, 90), steps=90, samples=1.0, film_samples=1.0)
FINE = {"surface": 65, "volume": 33, "times": 9}


def show(evaluate, bounds, space, time=None, wave=""):
    return poster.scene(evaluate, bounds, space, time, wave, torch.device("cpu"), LOOK, FINE)


def ripple(x: np.ndarray) -> np.ndarray:
    return np.stack([np.sin(4 * x[:, 0]), np.cos(4 * x[:, 0]) * x[:, 1]], axis=1)


BOX = {"x": (-1.0, 1.0), "y": (-1.0, 1.0), "z": (-1.0, 1.0), "t": (0.0, 2.0)}


@pytest.mark.parametrize(
    ("space", "time", "wave"),
    [
        (["x", "t"], None, ""),
        (["x", "y"], None, "complex"),
        (["x", "y"], "t", ""),
        (["x", "y", "z"], None, "real"),
    ],
)
def test_a_scene_fills_the_middle_and_its_loop_closes(space, time, wave) -> None:
    scene = show(ripple, BOX, space, time, wave)
    first, middle, last = (scene(p, LOOK.size).numpy() for p in (0.0, 0.4, 1.0))
    assert first.shape == (90, 160, 3) and np.isfinite(first).all()
    assert first.min() >= 0 and first.max() <= 1
    assert first[30:60, 60:100].max() > 0.5  # the field is lit
    assert first[:4].max() < 0.2 and first[-4:].max() < 0.2  # nothing touches the frame
    assert np.abs(first - last).max() < 1e-3  # the loop closes
    assert np.abs(first - middle).max() > 0.1  # and moves


def test_a_hill_is_drawn_as_a_hill() -> None:
    hill = show(lambda x: np.exp(-6 * (x**2).sum(1))[:, None], BOX, ["x", "y"])(0.0, LOOK.size)
    red = (hill[..., 0] - hill[..., 2]).numpy()
    row, column = np.unravel_index(np.argmax(red), red.shape)
    lowest = np.argwhere((hill[..., 2] - hill[..., 0]).numpy() > 0.2)[:, 0]
    assert abs(column - 80) < 12  # the top is in the middle
    assert row < np.median(lowest)  # and above the plain around it


def test_the_still_and_the_loop_are_written(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    monkeypatch.setattr(poster, "SECONDS", 0.2)
    written = poster.write(tmp_path, "u", show(ripple, BOX, ["x", "y"]), LOOK)
    assert written[0].name == "u-poster.png" and Image.open(written[0]).size == (160, 90)
    assert all(path.stat().st_size > 500 for path in written)
