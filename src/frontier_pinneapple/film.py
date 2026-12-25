# SPDX-License-Identifier: Apache-2.0
"""Films of a solve run: the field while the network learns it, and the field over time.

A frame shows the prediction, the reference and the absolute error side by side on the same
colour scale (the error on its own), or, for a problem in one coordinate, the predicted and
the reference curves. Films are MP4 where ``ffmpeg`` is installed. Elsewhere they are a
small animated GIF, and the film's data is stored beside it (``<name>.film.npz``) so that

    python -m frontier_pinneapple.film <run folder or .film.npz files>

writes the MP4 on any machine that has ``ffmpeg``. Both are drawn with Matplotlib, which
PINNeAPPle already depends on.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

BACKGROUND = "#0e1117"
INK = "#e6e6e6"
MUTED = "#8b949e"
ACCENT = "#ffb000"
#: coordinates that are lengths; time, prices or speeds have no common scale with them
LENGTHS = {"x", "y", "z", "r"}


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    return plt


def _ffmpeg() -> str | None:
    """``ffmpeg`` on the path, else the one the ``imageio-ffmpeg`` package brings."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        from imageio_ffmpeg import get_ffmpeg_exe  # pyright: ignore[reportMissingImports]

        return str(get_ffmpeg_exe())
    except (ImportError, RuntimeError):
        return None


def _writer(path: Path, fps: int) -> tuple[Any, Path, int]:
    """The writer, the file it writes and the resolution: MP4 at 150 dpi with ffmpeg, a
    smaller animated GIF without it."""
    import matplotlib
    from matplotlib import animation

    program = _ffmpeg()
    if program:
        matplotlib.rcParams["animation.ffmpeg_path"] = program
        even = "scale=trunc(iw/2)*2:trunc(ih/2)*2"  # H.264 needs even sides
        writer = animation.FFMpegWriter(
            fps=fps, codec="libx264", extra_args=["-vf", even, "-pix_fmt", "yuv420p", "-crf", "18"]
        )
        return writer, path.with_suffix(".mp4"), 150
    return animation.PillowWriter(fps=fps), path.with_suffix(".gif"), 80


def _style(ax: Any, title: str) -> None:
    ax.set_facecolor(BACKGROUND)
    ax.set_title(title, color=INK, fontsize=12, pad=8)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#30363d")


def field_film(
    path: Path,
    predicted: np.ndarray,
    reference: np.ndarray | None,
    *,
    x: np.ndarray,
    y: np.ndarray,
    labels: Sequence[str],
    name: str,
    axes: tuple[str, str] = ("x", "y"),
    caption: str = "",
    fps: int = 12,
) -> Path:
    """A film of a 2D field: ``predicted`` is ``(frames, len(x), len(y))``; ``reference``
    has the same shape, is one image ``(len(x), len(y))`` for every frame, or is ``None``.
    Two lengths are drawn to the same scale, so that a circle is round. The error's colours
    are those of the last frame while a network learns (one image is the reference), else of
    all frames."""
    plt = _pyplot()
    predicted = np.asarray(predicted, dtype=np.float64)
    frames = len(predicted)
    truth = None
    learning = False
    if reference is not None:
        truth = np.asarray(reference, dtype=np.float64)
        learning = truth.ndim == 2
        if learning:
            truth = np.broadcast_to(truth, predicted.shape)
    scale = truth if truth is not None else predicted[-1:]
    low, high = float(np.nanmin(scale)), float(np.nanmax(scale))
    if high - low < 1e-12:
        low, high = low - 1.0, high + 1.0
    panels = 1 if truth is None else 3
    aspect = (float(y[-1] - y[0]) or 1.0) / (float(x[-1] - x[0]) or 1.0)
    panel_width = 4.6
    # a panel's colour bar and labels leave about three quarters of its width to the picture
    height = float(np.clip(0.78 * panel_width * aspect, 2.6, 5.4)) + 1.5
    figure, axs = plt.subplots(1, panels, figsize=(panel_width * panels + 0.6, height), dpi=150)
    axs = np.atleast_1d(axs)
    figure.patch.set_facecolor(BACKGROUND)
    extent = (float(x[0]), float(x[-1]), float(y[0]), float(y[-1]))
    # a very long or thin domain would leave a line of a picture: that one fills its panel
    true_shape = set(axes) <= LENGTHS and 1 / 3 <= aspect <= 3
    shown = {
        "origin": "lower",
        "extent": extent,
        "aspect": "equal" if true_shape else "auto",
        "interpolation": "bilinear",
    }
    images = [axs[0].imshow(predicted[0].T, cmap="turbo", vmin=low, vmax=high, **shown)]
    titles = [f"{name}: PINNeAPPle"]
    if truth is not None:
        errors = np.abs(predicted - truth)
        error_high = float(np.nanmax(errors[-1] if learning else errors)) or 1.0
        images.append(axs[1].imshow(truth[0].T, cmap="turbo", vmin=low, vmax=high, **shown))
        images.append(
            axs[2].imshow(
                np.abs(predicted[0] - truth[0]).T, cmap="magma", vmin=0.0, vmax=error_high, **shown
            )
        )
        titles += [f"{name}: reference", "absolute error"]
    for ax, image, title in zip(axs, images, titles, strict=True):
        _style(ax, title)
        ax.set_xlabel(axes[0], color=MUTED, fontsize=9)
        ax.set_ylabel(axes[1], color=MUTED, fontsize=9)
        bar = figure.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
        bar.ax.tick_params(colors=MUTED, labelsize=7)
        bar.outline.set_edgecolor("#30363d")
    header = figure.text(0.012, 0.965, "", color=ACCENT, fontsize=12, va="top", ha="left")
    if panels == 1:  # one panel is too narrow for both texts on one line
        figure.text(0.012, 0.012, caption, color=MUTED, fontsize=8, va="bottom", ha="left")
    else:
        figure.text(0.988, 0.965, caption, color=MUTED, fontsize=9, va="top", ha="right")
    figure.tight_layout(rect=(0, 0.04 if panels == 1 else 0, 1, 0.92))
    writer, target, dpi = _writer(path, fps)
    target.parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(figure, str(target), dpi=dpi):
        for index in range(frames):
            images[0].set_data(predicted[index].T)
            if truth is not None:
                images[1].set_data(truth[index].T)
                images[2].set_data(np.abs(predicted[index] - truth[index]).T)
            header.set_text(labels[index])
            writer.grab_frame(facecolor=BACKGROUND)
        for _ in range(max(fps, 1)):  # hold the last frame for a second
            writer.grab_frame(facecolor=BACKGROUND)
    plt.close(figure)
    return target


def curve_film(
    path: Path,
    predicted: np.ndarray,
    reference: np.ndarray | None,
    *,
    x: np.ndarray,
    labels: Sequence[str],
    names: Sequence[str],
    axis: str = "x",
    caption: str = "",
    fps: int = 12,
) -> Path:
    """A film of curves: ``predicted`` is ``(frames, len(x), n_fields)``; ``reference`` has
    the same shape, is ``(len(x), n_fields)`` for every frame, or is ``None``."""
    plt = _pyplot()
    predicted = np.asarray(predicted, dtype=np.float64)
    truth = None
    if reference is not None:
        truth = np.asarray(reference, dtype=np.float64)
        if truth.ndim == 2:
            truth = np.broadcast_to(truth, predicted.shape)
    scale = truth if truth is not None else predicted
    low, high = float(np.nanmin(scale)), float(np.nanmax(scale))
    margin = 0.08 * ((high - low) or 1.0)
    figure, ax = plt.subplots(figsize=(9.6, 5.4), dpi=150)
    figure.patch.set_facecolor(BACKGROUND)
    _style(ax, "")
    colours = ["#58a6ff", "#ffb000", "#3fb950", "#f778ba", "#a371f7", "#ff7b72"]
    solid, dashed = [], []
    for index, field in enumerate(names):
        colour = colours[index % len(colours)]
        if truth is not None:
            dashed.append(
                ax.plot(x, truth[0, :, index], "--", color=colour, lw=1.4, alpha=0.75,
                        label=f"{field} reference")[0]
            )  # fmt: skip
        solid.append(ax.plot(x, predicted[0, :, index], color=colour, lw=2.2, label=field)[0])
    ax.set_xlim(float(x[0]), float(x[-1]))
    ax.set_ylim(low - margin, high + margin)
    ax.set_xlabel(axis, color=MUTED)
    ax.grid(color="#21262d", lw=0.6)
    legend = ax.legend(facecolor=BACKGROUND, edgecolor="#30363d", fontsize=8, ncols=2)
    for text in legend.get_texts():
        text.set_color(INK)
    header = figure.text(0.012, 0.965, "", color=ACCENT, fontsize=12, va="top", ha="left")
    figure.text(0.988, 0.965, caption, color=MUTED, fontsize=9, va="top", ha="right")
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    writer, target, dpi = _writer(path, fps)
    target.parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(figure, str(target), dpi=dpi):
        for index in range(len(predicted)):
            for field, line in enumerate(solid):
                line.set_ydata(predicted[index, :, field])
            for field, line in enumerate(dashed):
                assert truth is not None
                line.set_ydata(truth[index, :, field])
            header.set_text(labels[index])
            writer.grab_frame(facecolor=BACKGROUND)
        for _ in range(max(fps, 1)):
            writer.grab_frame(facecolor=BACKGROUND)
    plt.close(figure)
    return target


def make(
    path: Path, kind: str, predicted: np.ndarray, reference: np.ndarray | None, **how: Any
) -> Path:
    """Write one film (``kind``: ``field`` or ``curve``). Without ``ffmpeg`` the film is a
    GIF and its data is stored beside it for :func:`render`."""
    draw = field_film if kind == "field" else curve_film
    target = draw(path, predicted, reference, **how)
    if target.suffix != ".mp4":
        arrays: dict[str, Any] = {"predicted": np.asarray(predicted, dtype=np.float32)}
        if reference is not None:
            arrays["reference"] = np.asarray(reference, dtype=np.float32)
        plain: dict[str, Any] = {"kind": kind}
        for key, value in how.items():
            if isinstance(value, np.ndarray):
                arrays[f"axis_{key}"] = value
            else:
                plain[key] = list(value) if isinstance(value, tuple) else value
        arrays["how"] = np.array(json.dumps(plain))
        with path.with_name(path.name + ".film.npz").open("wb") as handle:
            np.savez_compressed(handle, **arrays)
    return target


def render(source: Path) -> Path:
    """The film of a ``.film.npz`` file, written beside it."""
    with np.load(source, allow_pickle=False) as store:
        how = json.loads(str(store["how"]))
        kind = how.pop("kind")
        how.update({k[5:]: store[k] for k in store.files if k.startswith("axis_")})
        predicted = store["predicted"]
        reference = store["reference"] if "reference" in store.files else None
    if "axes" in how:
        how["axes"] = tuple(how["axes"])
    draw = field_film if kind == "field" else curve_film
    return draw(
        source.with_name(source.name.removesuffix(".film.npz")), predicted, reference, **how
    )


def main(argv: list[str] | None = None) -> int:
    names = list(sys.argv[1:] if argv is None else argv)
    if not names:
        print("usage: python -m frontier_pinneapple.film <run folder or .film.npz files>")
        return 2
    for name in names:
        path = Path(name)
        sources = sorted(path.rglob("*.film.npz")) if path.is_dir() else [path]
        for source in sources:
            print(render(source))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
