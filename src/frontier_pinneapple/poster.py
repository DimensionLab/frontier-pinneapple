# SPDX-License-Identifier: Apache-2.0
"""Pictures of a trained network without text: a lit surface or a glowing volume.

``params.poster: true`` renders the field a solve run learned as a still (PNG) and a short
seamless loop (MP4) in 1920 x 1080 on a dark background. The network itself is evaluated,
finer than the evaluation grid; nothing of the reference is drawn. The rays are marched with
PyTorch on the device the run used.

- two coordinates: the field as height and colour, seen from a gently moving camera;
- two space coordinates and time: the same surface, moving in time and back;
- a real and an imaginary part: the wave they describe, over one period;
- three space coordinates: a volume, positive and negative values in two colours. A field at
  one frequency swings through one period.
"""

from __future__ import annotations

import math
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SIZE = (1920, 1080)
FPS = 30
SECONDS = 6
#: background colour at the centre and at the edge of the picture
CENTRE, EDGE = (0.055, 0.070, 0.094), (0.016, 0.020, 0.028)


@dataclass(frozen=True)
class Look:
    """Size of the picture and the effort spent on it."""

    size: tuple[int, int] = SIZE
    steps: int = 360
    samples: float = 2.0  # rays per pixel along each side, for the still
    film_samples: float = 1.5


def colours(name: str, count: int = 512) -> np.ndarray:
    import matplotlib

    return np.asarray(matplotlib.colormaps[name](np.linspace(0, 1, count)))[:, :3]


def _unit(v: Any) -> Any:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)


class Camera:
    """A perspective camera on a circle around the origin; ``sway`` in [-1, 1]."""

    def __init__(self, distance: float, height: float, turn: float, zoom: float) -> None:
        self.distance, self.height, self.turn, self.zoom = distance, height, turn, zoom

    def rays(self, size: tuple[int, int], sway: float, device: Any) -> tuple[Any, Any]:
        import torch

        width, tall = size
        angle = math.radians(self.turn + 9.0 * sway)
        eye = torch.tensor(
            [self.distance * math.cos(angle), self.distance * math.sin(angle), self.height],
            device=device,
        )
        ahead = _unit(-eye)
        right = _unit(torch.linalg.cross(ahead, torch.tensor([0.0, 0.0, 1.0], device=device)))
        up = torch.linalg.cross(right, ahead)
        y, x = torch.meshgrid(
            torch.linspace(1, -1, tall, device=device),
            torch.linspace(-width / tall, width / tall, width, device=device),
            indexing="ij",
        )
        return eye, _unit(ahead + (x[..., None] * right + y[..., None] * up) / self.zoom)


def _background(size: tuple[int, int], device: Any) -> Any:
    import torch

    width, tall = size
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, tall, device=device),
        torch.linspace(-1, 1, width, device=device),
        indexing="ij",
    )
    far = (0.8 * x**2 + 0.8 * y**2).clamp(0, 1)[..., None]
    centre, edge = torch.tensor(CENTRE, device=device), torch.tensor(EDGE, device=device)
    return centre * (1 - far) + edge * far


def _through(eye: Any, ray: Any, half: Any) -> tuple[Any, Any]:
    """Where rays enter and leave the box ``[-half, half]``."""
    import torch

    safe = torch.where(ray.abs() < 1e-9, torch.full_like(ray, 1e-9), ray)
    a, b = (-half - eye) / safe, (half - eye) / safe
    return torch.minimum(a, b).amax(-1).clamp_min(0), torch.maximum(a, b).amin(-1)


def _look_up(table: Any, value: Any) -> Any:
    """Colours of values in [0, 1]."""
    at = value.clamp(0, 1) * (len(table) - 1)
    low = at.floor().long().clamp(max=len(table) - 2)
    part = (at - low)[..., None]
    return table[low] * (1 - part) + table[low + 1] * part


def surface(
    field: Any, tint: Any, camera: Camera, sway: float, size: tuple[int, int], look: Look,
    table: Any, sides: tuple[float, float], height: float,
) -> Any:  # fmt: skip
    """A frame of ``field`` (values in [-1, 1], ``(nx, ny)``) as a lit surface; ``tint`` has
    the same shape and gives the colour in [0, 1]."""
    import torch
    import torch.nn.functional as fn

    device = field.device
    half = torch.tensor([sides[0], sides[1], height], device=device)
    dx, dy = 2 * sides[0] / (field.shape[0] - 1), 2 * sides[1] / (field.shape[1] - 1)
    slope_x, slope_y = torch.gradient(field * height, spacing=(dx, dy))
    maps = torch.stack([field * height, slope_x, slope_y, tint])[None]

    def read(points: Any, channels: slice) -> Any:
        at = torch.stack([points[..., 1] / sides[1], points[..., 0] / sides[0]], -1)
        picked = fn.grid_sample(
            maps[:, channels], at.reshape(1, 1, -1, 2), align_corners=True, padding_mode="border"
        )
        return picked.reshape(-1, *points.shape[:-1])

    eye, ray = camera.rays(size, sway, device)
    near, far = _through(eye, ray, half * torch.tensor([1.0, 1.0, 1.02], device=device))
    inside = far > near
    ray, near, far = ray[inside], near[inside], far[inside]

    def above(t: Any) -> Any:
        points = eye + ray * t[..., None]
        return points[..., 2] - read(points, slice(0, 1))[0]

    step = (far - near) / look.steps
    before, hit = above(near), torch.full_like(near, math.inf)
    for i in range(1, look.steps + 1):
        now = above(near + step * i)
        crossed = (now * before <= 0) & torch.isinf(hit)
        share = before / torch.where((before - now).abs() < 1e-12, 1e-12, before - now)
        hit = torch.where(crossed, near + step * (i - 1 + share.clamp(0, 1)), hit)
        before = now
    seen = torch.isfinite(hit)
    points = eye + ray[seen] * hit[seen][..., None]
    _, sx, sy, value = read(points, slice(0, 4))
    normal = _unit(torch.stack([-sx, -sy, torch.ones_like(sx)], -1))
    view = -ray[seen]
    normal = torch.where((normal * view).sum(-1, keepdim=True) < 0, -normal, normal)
    key = _unit(torch.tensor([0.35, -0.75, 0.95], device=device))
    fill = _unit(torch.tensor([-0.8, 0.5, 0.35], device=device))
    # soft shadow: how closely the light's ray passes above the surface
    shade = torch.ones_like(sx)
    for i in range(1, 41):
        way = i * 0.035
        p = points + normal * 0.012 + key * way
        within = (p[..., 0].abs() < sides[0]) & (p[..., 1].abs() < sides[1])
        gap = (p[..., 2] - read(p, slice(0, 1))[0]) / (0.10 * way + 0.01)
        shade = torch.where(within, torch.minimum(shade, gap.clamp(0, 1)), shade)
    base = _look_up(table, value) ** 2.0  # colours are blended as light
    diffuse = (normal @ key).clamp_min(0) * (0.35 + 0.65 * shade)
    shine = (normal * _unit(view + key)).sum(-1).clamp_min(0) ** 60 * shade
    rim = (1 - (normal * view).sum(-1).clamp(0, 1)) ** 4
    light = 0.30 + 0.85 * diffuse + 0.20 * (normal @ fill).clamp_min(0)
    colour = base * light[..., None] + 0.14 * shine[..., None] + 0.10 * rim[..., None] * base
    picture = _background(size, device) ** 2.0
    flat = picture[inside]
    flat[seen] = colour
    picture[inside] = flat
    return picture.clamp(0, 1).sqrt()


def volume(
    field: Any, camera: Camera, sway: float, size: tuple[int, int], look: Look,
    warm: Any, cold: Any, sides: tuple[float, float, float], density: float = 7.0,
) -> Any:  # fmt: skip
    """A frame of ``field`` (values in [-1, 1], ``(nx, ny, nz)``) as a glowing volume."""
    import torch
    import torch.nn.functional as fn

    device = field.device
    half = torch.tensor(sides, device=device)
    eye, ray = camera.rays(size, sway, device)
    near, far = _through(eye, ray, half)
    inside = far > near
    direction, near, far = ray[inside], near[inside], far[inside]
    step = (far - near) / look.steps
    data = field[None, None]
    slopes = torch.stack(torch.gradient(field))[None]
    lamp = _unit(torch.tensor([0.35, -0.75, 0.95], device=device))
    # a fixed offset per ray hides the steps
    jitter = torch.rand(near.shape, generator=torch.Generator(device).manual_seed(0), device=device)
    left = torch.ones_like(near)
    light = torch.zeros(*near.shape, 3, device=device)
    for i in range(look.steps):
        points = eye + direction * (near + step * (i + jitter))[..., None]
        at = (points / half).flip(-1).reshape(1, 1, 1, -1, 3)
        value = fn.grid_sample(data, at, align_corners=True, padding_mode="border").reshape(-1)
        size_of = value.abs()
        body = ((size_of - 0.10) / 0.9).clamp(0, 1) ** 1.6
        shells = sum(torch.exp(-(((size_of - level) / 0.018) ** 2)) for level in (0.3, 0.55, 0.8))
        gone = 1 - torch.exp(-density * (body + 0.55 * shells) * step)
        colour = torch.where(value[..., None] > 0, _look_up(warm, size_of), _look_up(cold, size_of))
        # each layer is lit like a surface: its normal points to smaller magnitudes
        slope = fn.grid_sample(slopes, at, align_corners=True, padding_mode="border")
        normal = -_unit(slope.reshape(3, -1).T) * torch.sign(value)[..., None]
        lit = 0.38 + 0.80 * (0.5 + 0.5 * (normal @ lamp)) ** 1.5
        glint = 0.25 * (normal * _unit(lamp - direction)).sum(-1).clamp_min(0) ** 40
        light += (left * gone)[..., None] * (colour**2.0 * lit[..., None] + glint[..., None])
        left = left * (1 - gone)
    picture = _background(size, device) ** 2.0
    picture[inside] = picture[inside] * left[..., None] + 1.25 * light
    return _edges(picture, eye, ray, half).clamp(0, 1).sqrt()


def _edges(picture: Any, eye: Any, ray: Any, half: Any) -> Any:
    """Faint lines along the edges of the box."""
    import torch

    corners = [
        torch.tensor([float(a), float(b), float(c)], device=ray.device) * half
        for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)
    ]  # fmt: skip
    for i, start in enumerate(corners):
        for end in corners[i + 1 :]:
            along = end - start
            if int((along.abs() > 1e-9).sum()) != 1:
                continue
            # the nearest points of the ray and of the edge
            w = eye - start
            b, d = ray @ along, ray @ w
            c, e = along @ along, along @ w
            s = ((e - b * d) / (c - b * b).clamp_min(1e-9)).clamp(0, 1)
            t = (s * b - d).clamp_min(1e-6)
            gap = (eye + ray * t[..., None] - start - along * s[..., None]).norm(dim=-1) / t
            picture = picture + 0.10 * torch.exp(-((gap / 0.0011) ** 2))[..., None]
    return picture


def _to_size(frame: Any, size: tuple[int, int]) -> np.ndarray:
    """A picture rendered finer brought to ``size``, as bytes, with noise against banding."""
    import torch
    import torch.nn.functional as fn

    small = fn.interpolate(
        frame.permute(2, 0, 1)[None], size=(size[1], size[0]), mode="bilinear", antialias=True
    )[0].permute(1, 2, 0)
    noise = torch.rand(small.shape, generator=torch.Generator(small.device).manual_seed(1),
                       device=small.device)  # fmt: skip
    return (small * 255 + noise).clamp(0, 255).to(torch.uint8).cpu().numpy()


Scene = Callable[[float, tuple[int, int]], Any]


def scene(
    evaluate: Callable[[np.ndarray], np.ndarray], bounds: dict[str, tuple[float, float]],
    space: list[str], time: str | None, wave: str, device: Any, look: Look,
    fine: dict[str, int],
) -> Scene:  # fmt: skip
    """The picture at ``phase`` in [0, 1) of the loop. ``wave`` is ``complex`` (the first two
    fields are the real and the imaginary part), ``real`` (one field at a frequency) or empty."""
    import torch

    def tensor(array: np.ndarray) -> Any:
        return torch.as_tensor(array, dtype=torch.float32, device=device)

    def axis(name: str, count: int) -> np.ndarray:
        return np.linspace(*bounds[name], count)

    def on(axes: list[np.ndarray]) -> np.ndarray:
        mesh = np.meshgrid(*axes, indexing="ij")
        values = evaluate(np.stack([m.ravel() for m in mesh], axis=1))
        return values.reshape(*[len(a) for a in axes], -1)

    lengths = [bounds[c][1] - bounds[c][0] for c in space]
    if len(space) == 3:
        a, b, c = (0.92 * length / max(lengths) for length in lengths)
        field = tensor(on([axis(c, fine["volume"]) for c in space])[..., 0])
        field = field / field.abs().max()
        warm, cold = tensor(colours("YlOrBr_r")), tensor(colours("GnBu_r"))
        camera = Camera(distance=5.2, height=2.3, turn=-58, zoom=3.2)

        def show(phase: float, size: tuple[int, int]) -> Any:
            swing = math.cos(2 * math.pi * phase) if wave else 1.0
            sway = math.sin(2 * math.pi * phase)
            return volume(field * swing, camera, sway, size, look, warm, cold, (a, b, c))

        return show

    names = space if time is None or len(space) == 2 else [*space, time]
    moving = time if time is not None and len(space) == 2 else None
    lengths = [bounds[c][1] - bounds[c][0] for c in names]
    ratio = (
        min(max(lengths[1] / lengths[0], 0.55), 1.8) if set(names) <= {"x", "y", "z", "r"} else 0.8
    )
    sides = (1.15, 1.15 * ratio) if ratio <= 1 else (1.15 / ratio, 1.15)
    plane = [axis(c, fine["surface"]) for c in names]
    if moving is None:
        learned = on(plane)
        stack = learned[..., :2] if wave == "complex" else learned[..., 0]
    else:
        stack = np.moveaxis(on([*plane, axis(moving, fine["times"])])[..., 0], -1, 0)
    table = tensor(colours("turbo"))
    # a problem in x and t is seen from its last instant, where most has happened
    late = names[1].lower() in ("t", "tau")
    camera = Camera(distance=4.4, height=2.5, turn=62 if late else -62, zoom=3.3)
    values = tensor(stack)
    if wave == "complex":
        top = values.norm(dim=-1).max()
        low, high = -top, top
    else:
        low, high = values.min(), values.max()

    def frame(phase: float) -> Any:
        if wave == "complex":
            angle = 2 * math.pi * phase
            return values[..., 0] * math.cos(angle) + values[..., 1] * math.sin(angle)
        if moving is None:
            return values
        # there and back, so that the loop closes
        at = (0.5 - 0.5 * math.cos(2 * math.pi * phase)) * (len(values) - 1)
        first = min(int(at), len(values) - 2)
        return values[first] * (1 - (at - first)) + values[first + 1] * (at - first)

    def show(phase: float, size: tuple[int, int]) -> Any:
        tint = (frame(phase) - low) / (high - low).clamp_min(1e-12)
        sway = math.sin(2 * math.pi * phase)
        return surface(
            2 * tint - 1, tint, camera, sway, size, look, table, sides, 0.42
        )  # fmt: skip

    return show


def _finer(size: tuple[int, int], by: float) -> tuple[int, int]:
    return round(size[0] * by), round(size[1] * by)


def write(folder: Path, stem: str, show: Scene, look: Look, still_at: float = 0.12) -> list[Path]:
    """The still and the loop of a scene."""
    from PIL import Image

    from . import film

    folder.mkdir(parents=True, exist_ok=True)
    still = folder / f"{stem}-poster.png"
    picture = _to_size(show(still_at, _finer(look.size, look.samples)), look.size)
    Image.fromarray(picture).save(still)
    program = film._ffmpeg()
    if program is None:
        return [still]
    loop = folder / f"{stem}-poster.mp4"
    count = max(round(FPS * SECONDS), 2)

    def frames() -> Iterator[bytes]:
        for index in range(count):
            shown = show(index / count, _finer(look.size, look.film_samples))
            yield _to_size(shown, look.size).tobytes()

    command = [
        program, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{look.size[0]}x{look.size[1]}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(loop),
    ]  # fmt: skip
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert encoder.stdin is not None
    for data in frames():
        encoder.stdin.write(data)
    encoder.stdin.close()
    if encoder.wait() != 0:
        return [still]
    return [still, loop]
