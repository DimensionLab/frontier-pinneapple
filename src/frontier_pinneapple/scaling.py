# SPDX-License-Identifier: Apache-2.0
"""Training a preset in dimensionless variables, with its equations unchanged.

``pinneapple.solve`` trains a problem in the units it is written in: a network whose inputs
and outputs are of order one is asked for metres, pascals and seconds, and a residual of
``1e12`` hides a boundary condition of ``1``. PINNeAPPle has the remedy,
``pinneapple_analysis.condition.condition_report`` (a scale per variable, a weight per loss
term), but its solver does not call it. This module does, for the duration of one solve:

- every coordinate is mapped from its domain to ``[-1, 1]`` and every field from a
  characteristic range, inside the network's wrapper (:func:`wrap`). PINNeAPPle still
  evaluates its own residuals in physical units, by automatic differentiation through the
  wrapper, so the equations, the conditions and their values are the published ones;
- every equation and every condition enters the loss divided by its own size.

The characteristic sizes are measured, not looked up: the declared ``field_ranges`` of a
preset can be wrong by orders of magnitude. The compiled loss is evaluated on smooth probe
fields; a field whose conditions give no range (a displacement held at zero, a pressure) takes
the size at which its own terms balance what drives it. A field nothing drives is reported:
as published, such a preset has a constant or undetermined solution.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

SUFFIX = {"dirichlet": "bc", "neumann": "bc", "robin": "bc", "initial": "ic"}


@dataclass
class Scaling:
    """How one problem is made dimensionless."""

    coords: dict[str, tuple[float, float]]  # name -> (centre, half width)
    fields: dict[str, tuple[float, float]]  # name -> (offset, size)
    equations: list[float] = field(default_factory=list)  # size of each equation's residual
    conditions: dict[str, float] = field(default_factory=dict)  # size of each condition
    undriven: list[str] = field(default_factory=list)  # fields nothing in the problem drives
    constant: bool = False  # the conditions hold every field at one constant

    def to_dict(self) -> dict[str, Any]:
        return {
            "coords": {k: list(v) for k, v in self.coords.items()},
            "fields": {k: list(v) for k, v in self.fields.items()},
            "equations": list(self.equations),
            "conditions": dict(self.conditions),
            "undriven": list(self.undriven),
            "constant": self.constant,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Scaling:
        def pairs(rows: Mapping[str, Sequence[float]]) -> dict[str, tuple[float, float]]:
            return {k: (float(v[0]), float(v[1])) for k, v in rows.items()}

        return cls(
            coords=pairs(data["coords"]),
            fields=pairs(data["fields"]),
            equations=[float(v) for v in data.get("equations", [])],
            conditions={k: float(v) for k, v in dict(data.get("conditions", {})).items()},
            undriven=list(data.get("undriven", [])),
            constant=bool(data.get("constant", False)),
        )


def wrap(net: Any, scaling: Scaling) -> Any:
    """``net`` as a model in physical units: ``offset + size * net((x - centre) / width)``."""
    import torch

    class Scaled(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = net
            like = next(net.parameters())
            for name, rows, index in (
                ("centre", scaling.coords, 0),
                ("width", scaling.coords, 1),
                ("offset", scaling.fields, 0),
                ("size", scaling.fields, 1),
            ):
                values = [row[index] for row in rows.values()]
                self.register_buffer(name, torch.tensor(values, dtype=like.dtype).to(like.device))

        def forward(self, x: Any) -> Any:
            y = self.net((x - self.centre) / self.width)
            return self.offset + self.size * getattr(y, "y", y)

    return Scaled()


#: Probe fields averaged over: one wave alone may vanish on a face.
PROBES = 4


def probe(
    scaling: Scaling,
    waving: Mapping[str, float],
    base: Mapping[str, float],
    like: Any,
    seed: int = 0,
) -> Any:
    """A smooth test field: ``base`` everywhere, plus a wave of the given height for each
    field in ``waving``. The waves are of order one in the dimensionless coordinates and the
    same for the same ``seed``."""
    import torch

    rng = np.random.default_rng(7 + seed)
    names, count = list(scaling.fields), len(scaling.coords)
    turns = rng.uniform(0.6, 1.4, (len(names), count)) * (math.pi / 2)
    turns *= rng.choice([-1.0, 1.0], turns.shape)
    phase = rng.uniform(0, 2 * math.pi, len(names))

    class Probe(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.heights = torch.nn.Parameter(
                torch.tensor([float(waving.get(n, 0.0)) for n in names]).to(like)
            )

        def forward(self, x: Any) -> Any:
            def tensor(values: Any) -> Any:
                return torch.as_tensor(np.asarray(values), dtype=x.dtype, device=x.device)

            centre = tensor([v[0] for v in scaling.coords.values()])
            width = tensor([v[1] for v in scaling.coords.values()])
            inner = (x - centre) / width
            wave = math.sqrt(2.0) * torch.sin(inner @ tensor(turns).T + tensor(phase))
            return tensor([float(base.get(n, 0.0)) for n in names]) + self.heights * wave

    return Probe()


def condition_values(conditions: Sequence[Any], batch: Mapping[str, Any]) -> dict[str, list[float]]:
    """The values the conditions give each field: ``[lowest, highest]`` per field."""
    out: dict[str, list[float]] = {}
    for condition in conditions:
        if condition.kind not in ("dirichlet", "initial", "data"):
            continue
        suffix = SUFFIX.get(condition.kind, "data")
        x = batch.get(f"x_{suffix}")
        mask = batch.get(f"mask_{condition.name}")
        if x is None or (mask is not None and not bool(mask.any())):
            continue
        chosen = x if mask is None else x[mask.bool()]
        values = np.asarray(
            condition.values(chosen.detach().cpu().numpy(), dict(batch.get("ctx") or {})),
            dtype=np.float64,
        ).reshape(len(chosen), -1)
        for index, name in enumerate(condition.fields):
            column = values[:, min(index, values.shape[1] - 1)]
            low, high = float(column.min()), float(column.max())
            row = out.setdefault(name, [low, high])
            row[0], row[1] = min(row[0], low), max(row[1], high)
    return out


def _mean_squares(loss: Any, model: Any, batch: Any) -> tuple[np.ndarray, dict[str, float]]:
    """Mean square of every equation's residual and of every condition for one model."""
    out = loss(model, None, batch)
    residual = loss.last_pde_residual.detach().cpu().double()
    squares = (residual**2).mean(dim=0).numpy()
    terms = {
        name.split("_", 1)[1]: float(value.detach())
        for name, value in out.items()
        if name not in ("total", "pde")
    }
    return squares, terms


def measure(
    loss: Any,
    problem: Any,
    batch: Mapping[str, Any],
    declared: Mapping[str, tuple[float, float]] | None = None,
) -> Scaling:
    """The :class:`Scaling` of ``problem``, from its compiled ``loss`` on one ``batch``."""
    declared = {k: (float(a), float(b)) for k, (a, b) in dict(declared or {}).items() if b > a}
    names = list(problem.fields)
    coords = {
        c: (0.5 * (float(a) + float(b)), 0.5 * (float(b) - float(a)) or 1.0)
        for c, (a, b) in ((c, problem.domain_bounds[c]) for c in problem.coords)
    }
    given = condition_values(problem.conditions, batch)
    base, size, moving = {}, {}, {}
    for name in names:
        low, high = given.get(name, [0.0, 0.0])
        if high > low:
            base[name], size[name] = 0.5 * (low + high), 0.5 * (high - low)
            moving[name] = size[name]
        elif low != 0.0:
            a, b = declared.get(name, (low - abs(low), low + abs(low)))
            base[name], size[name] = 0.5 * (a + b), 0.5 * (b - a)
            moving[name] = 0.0  # one constant value: no variation is known to drive anything
    scaling = Scaling(coords, {n: (base.get(n, 0.0), size.get(n, 1.0)) for n in names})
    like = batch["x_col"]

    def squares(waving: Mapping[str, float]) -> tuple[np.ndarray, dict[str, float]]:
        """Average over several waves and their opposites, which drops what is linear in
        them."""
        opposite = {k: -v for k, v in waving.items()}
        rows = [
            _mean_squares(loss, probe(scaling, heights, base, like, seed), batch)
            for seed in range(PROBES)
            for heights in (waving, opposite)
        ]
        equations = np.mean([row[0] for row in rows], axis=0)
        return equations, {k: float(np.mean([row[1][k] for row in rows])) for k in rows[0][1]}

    unknown = [n for n in names if n not in size]
    for _ in range(len(unknown)):
        # what is known drives the rest; each round may find the size of a further field
        still = squares(moving)
        found: dict[str, float] = {}
        for name in unknown:
            low, high = declared.get(name, (-1.0, 1.0))
            answer = _answering_size(squares, moving, still, name, 0.5 * (high - low))
            if answer is not None:
                found[name] = answer
        if not found:
            break
        for name, value in found.items():
            size[name] = moving[name] = value
            base[name] = 0.0
        unknown = [n for n in unknown if n not in found]
    for name in unknown:
        low, high = declared.get(name, (-1.0, 1.0))
        size[name], base[name] = 0.5 * (high - low), 0.0
    scaling.fields = {n: (base[n], size[n]) for n in names}
    scaling.undriven = unknown
    typical, terms = squares(size)
    scaling.equations = [math.sqrt(v) if v > 0 and math.isfinite(v) else 1.0 for v in typical]
    scaling.conditions = {
        k: math.sqrt(v) if v > 0 and math.isfinite(v) else 1.0 for k, v in terms.items()
    }
    scaling.constant = (
        bool(names)
        and not any(moving.get(n) for n in names)
        and _at_rest(loss, probe(scaling, {}, _constants(given, base), like), batch, scaling)
    )
    return scaling


def _answering_size(
    squares: Callable[[Mapping[str, float]], tuple[np.ndarray, dict[str, float]]],
    moving: Mapping[str, float],
    still: tuple[np.ndarray, dict[str, float]],
    name: str,
    trial: float,
) -> float | None:
    """The size at which field ``name`` balances what drives it, the largest over the
    equations and conditions it enters; None when nothing drives it. The field is tried
    larger and larger, because a trial far too small does not show beside its drive."""
    drives = [*still[0], *still[1].values()]
    for _ in range(12):
        tried = squares({**moving, name: trial})
        sizes = []
        for drive, answer in zip(drives, [*tried[0], *tried[1].values()], strict=True):
            own = answer - drive
            if drive > 0 and math.isfinite(answer) and own > 1e-3 * drive:
                sizes.append(trial * math.sqrt(drive / own))
        if sizes:
            return max(sizes)
        trial *= 1e3
    return None


def _constants(given: Mapping[str, Sequence[float]], base: Mapping[str, float]) -> dict[str, float]:
    return {n: float(given[n][0]) if n in given else 0.0 for n in base}


def _at_rest(loss: Any, model: Any, batch: Any, scaling: Scaling) -> bool:
    """Whether a field that is constant everywhere already solves the problem."""
    squares, terms = _mean_squares(loss, model, batch)
    level = [math.sqrt(v) / m for v, m in zip(squares, scaling.equations, strict=True)]
    level += [math.sqrt(v) / scaling.conditions[k] for k, v in terms.items()]
    return max(level, default=1.0) < 1e-4


def report(scaling: Scaling) -> dict[str, Any]:
    """PINNeAPPle's own conditioning report for these sizes: its scales and loss weights."""
    from pinneapple_analysis.condition import (  # pyright: ignore[reportMissingImports]
        condition_report,
    )

    terms = {f"equation {i + 1}": m for i, m in enumerate(scaling.equations)}
    terms.update({f"condition {k}": m for k, m in scaling.conditions.items()})
    made = condition_report(
        coordinates={k: (c - w, c + w) for k, (c, w) in scaling.coords.items()},
        fields={k: (c - s, c + s) for k, (c, s) in scaling.fields.items()},
        residual_terms=terms,
    )
    return dict(made.to_dict())


def scaled_loss(
    compile_problem: Callable[..., Any], spec: Any, scaling: Scaling, weights: Any = None
) -> Callable[[Any, Any], dict[str, Any]]:
    """The published loss with every term divided by its size.

    PINNeAPPle compiles the same specification again with other condition weights, and the
    residual it exposes per equation is summed here. The weights PINNeAPPle and the preset put
    on the conditions keep their proportions.
    """
    import torch
    from pinneapple_physics.pinn_solver.compiler.autograd_ops import (  # pyright: ignore[reportMissingImports]
        derivative_cache,
    )
    from pinneapple_physics.pinn_solver.compiler.loss import (  # pyright: ignore[reportMissingImports]
        LossWeights,
    )

    weights = weights or LossWeights()
    given = [float(c.weight) for c in spec.conditions if float(c.weight) > 0]
    mean = sum(given) / len(given) if given else 1.0
    conditions = tuple(
        replace(c, weight=float(c.weight) / mean / scaling.conditions.get(c.name, 1.0) ** 2)
        for c in spec.conditions
    )
    compiled = compile_problem(
        replace(spec, conditions=conditions), weights=replace(weights, w_pde=0.0)
    )
    sizes = scaling.equations

    def loss(model: Any, batch: Any) -> dict[str, Any]:
        with derivative_cache():  # equations that share a derivative compute it once
            out = compiled(model, None, batch)
        residual = compiled.last_pde_residual
        relative = residual / torch.as_tensor(sizes, dtype=residual.dtype, device=residual.device)
        equation = (relative**2).mean()
        terms: dict[str, Any] = {"pde": equation.detach()}
        for name, value in out.items():
            if name not in ("total", "pde"):
                size = scaling.conditions.get(name.split("_", 1)[1], 1.0)
                terms[name] = value.detach() / size / size
        terms["total"] = out["total"] + float(weights.w_pde) * equation
        return terms

    return loss


class Plateau:
    """Decides from the training loss alone when a solve has converged.

    The mean loss of each window of steps is compared with the best window so far. A window
    that is not ``better`` by the given fraction lowers the learning rate; after the last
    lowering it ends the training. The reference solution is never looked at.
    """

    def __init__(self, window: int = 1000, better: float = 0.1, lowerings: int = 3) -> None:
        self.window, self.better, self.left = int(window), float(better), int(lowerings)
        self.best = math.inf
        self.total: Any = 0.0
        self.count = 0

    def step(self, loss: Any, average: Callable[[Any], float] = float) -> str:
        """``""`` (go on), ``"lower"`` (lower the learning rate) or ``"converged"``."""
        self.total = self.total + loss
        self.count += 1
        if self.count < self.window:
            return ""
        mean = average(self.total / self.count)
        self.total, self.count = 0.0, 0
        if mean < self.best * (1.0 - self.better):
            self.best = mean
            return ""
        self.best = min(self.best, mean)
        if self.left <= 0:
            return "converged"
        self.left -= 1
        return "lower"
