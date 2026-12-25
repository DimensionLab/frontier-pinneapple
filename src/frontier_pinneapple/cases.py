# SPDX-License-Identifier: Apache-2.0
"""Presets that need a source to be a problem, with one, and the exact solution it has.

Several PINNeAPPle presets describe an equation with zero boundaries and leave the source to
the caller (``ctx["source_fn"]``, ``ctx["body_force_fn"]``): solved from their name alone, the
answer is zero everywhere. A case supplies the source PINNeAPPle asks for. For the first
four it is derived from a chosen exact solution (the method of manufactured solutions), so
the error of the network is known everywhere; the halo's density and potential are
PINNeAPPle's own, and the wind-driven ocean has a textbook solution.

:func:`known_solution` gives the exact solution of presets for which PINNeAPPle has none.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

Field = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Case:
    """A preset with its source."""

    problem: str
    exact: tuple[str, ...] = ()  # one expression per field; () when there is a function for it
    preset: dict[str, float] = field(default_factory=dict)  # parameters of the preset


CASES: dict[str, Case] = {
    "poisson-2d-two-modes": Case(
        "poisson_2d",
        ("sin(pi*x)*sin(pi*y) + sin(2*pi*x)*sin(3*pi*y)/2",),
    ),
    "helmholtz-3d-two-modes": Case(
        "helmholtz_acoustics_3d",
        ("cos(pi*x)*cos(pi*y)*cos(pi*z) + sin(2*pi*x)*sin(2*pi*y)*sin(2*pi*z)/2",),
    ),
    "heat-3d-moving-source": Case(
        "transient_heat_3d",
        ("(1 - exp(-3*t))*cos(pi*x)*cos(pi*y)*cos(pi*z)*(1 + 3*sin(2*pi*(x + t))/5)",),
    ),
    "elasticity-3d-body-force": Case(
        "linear_elasticity_3d_industry",
        (
            "cos(pi*x)*cos(pi*y)*cos(pi*z)/20",
            "sin(2*pi*x)*sin(2*pi*y)*cos(pi*z)/30",
            "cos(pi*x)*sin(2*pi*y)*sin(2*pi*z)/40",
        ),
    ),
    "dark-matter-halo": Case(
        "nfw_dark_matter_potential",
    ),
    # the preset's friction gives a coastal current 5 km wide in a basin of 1000 km; with
    # this one it is 100 km wide, as in the usual picture of the model
    "ocean-gyre": Case("climate_ocean_gyre", preset={"r": 2e-6}),
}


def _symbolic(case: Case, problem: Any) -> tuple[dict[str, Any], Field]:
    """The source that makes ``case.exact`` the solution, and that solution."""
    import sympy as sp

    coords = list(problem.coords)
    names = {c: sp.Symbol(c, real=True) for c in coords}
    read: Any = sp.sympify  # its published types do not cover text with local names
    exact = [read(text, locals=names) for text in case.exact]
    space = [names[c] for c in coords if c != "t"]
    params = dict(problem.pde.params or {})

    def laplacian(u: Any) -> Any:
        return sum(sp.diff(u, s, 2) for s in space)

    kind = problem.pde.kind
    if kind == "poisson":
        key, source = "source_fn", [laplacian(exact[0])]
    elif kind == "helmholtz":
        key, source = "source_fn", [laplacian(exact[0]) + float(params["k"]) ** 2 * exact[0]]
    elif kind == "heat_equation":
        rate = sp.diff(exact[0], names["t"])
        key, source = "source_fn", [rate - float(params["alpha"]) * laplacian(exact[0])]
    elif kind == "linear_elasticity":
        lam, mu = float(params["lambda"]), float(params["mu"])
        divergence = sum(sp.diff(u, s) for u, s in zip(exact, space, strict=True))
        key = "body_force_fn"
        source = [
            -((lam + mu) * sp.diff(divergence, s) + mu * laplacian(u))
            for u, s in zip(exact, space, strict=True)
        ]
    else:
        raise ValueError(f"no source is known for the equation {kind!r}")

    def numeric(expressions: list[Any]) -> Field:
        functions = [sp.lambdify(list(names.values()), e, "numpy") for e in expressions]

        def evaluate(x: np.ndarray) -> np.ndarray:
            x = np.asarray(x, dtype=np.float64)
            columns = [x[:, i] for i in range(x.shape[1])]
            rows = [np.broadcast_to(f(*columns), len(x)) for f in functions]
            return np.stack(rows, axis=1).astype(np.float64)

        return evaluate

    force = numeric(source)
    return {key: lambda x, ctx=None: force(x)}, numeric(exact)


def _halo(problem: Any) -> tuple[dict[str, Any], Field]:
    from pinneapple_physics.pde_environment.presets import (  # pyright: ignore[reportMissingImports]
        astrophysics,
    )

    given = inspect.signature(astrophysics.nfw_dark_matter_potential).parameters
    halo = [float(given[name].default) for name in ("G", "rho_s", "rs")]
    density = astrophysics.nfw_source_fn(*halo)

    def exact(x: np.ndarray) -> np.ndarray:
        radius = np.sqrt((np.asarray(x, dtype=np.float64) ** 2).sum(axis=1))
        radius = np.maximum(radius, 1e-6)  # the potential is finite at the centre
        return np.asarray(astrophysics.nfw_potential_exact(radius, *halo)).reshape(-1, 1)

    return {"source_fn": density}, exact


def _gyre(problem: Any) -> tuple[dict[str, Any], Field]:
    """The wind over the basin and Stommel's (1948) stream function of the flow it drives."""
    given = problem.pde.params
    beta, friction = float(given["beta"]), float(given["r"])
    length = float(problem.domain_bounds["x"][1])
    k = math.pi / float(problem.domain_bounds["y"][1])
    strength = float(given["tau0"]) * k / (float(given["rho0"]) * float(given["H"]))
    root = math.sqrt((beta / (2 * friction)) ** 2 + k**2)
    slow, fast = -beta / (2 * friction) + root, -beta / (2 * friction) - root
    inland = strength / (friction * k**2)
    # psi = 0 on both coasts; exp(slow * length) is kept out of the way of an overflow
    a = inland * (1 - math.exp(fast * length)) / (1 - math.exp((fast - slow) * length))
    b = inland - a * math.exp(-slow * length)

    def exact(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        along = a * np.exp(slow * (x[:, 0] - length)) + b * np.exp(fast * x[:, 0]) - inland
        return (along * np.sin(k * x[:, 1]))[:, None]

    def wind(x: np.ndarray, ctx: Any = None) -> np.ndarray:
        return strength * np.sin(k * np.asarray(x, dtype=np.float64)[:, 1:2])

    return {"source_fn": wind}, exact


def _option_price(problem: Any) -> Field:
    """The price of a European call (Black and Scholes, 1973)."""
    given = problem.pde.params
    sigma, rate, strike = (float(given[name]) for name in ("sigma", "r", "K"))

    def normal(z: np.ndarray) -> np.ndarray:
        return 0.5 * (1 + np.vectorize(math.erf, otypes=[float])(z / math.sqrt(2)))

    def exact(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        share, left = np.maximum(x[:, 0], 1e-12), x[:, 1]
        width = sigma * np.sqrt(np.maximum(left, 1e-12))
        d1 = (np.log(share / strike) + (rate + sigma**2 / 2) * left) / width
        price = share * normal(d1) - strike * np.exp(-rate * left) * normal(d1 - width)
        return np.where(left <= 0, np.maximum(share - strike, 0.0), price)[:, None]

    return exact


#: Equations whose presets have an exact solution PINNeAPPle does not know.
KNOWN = {"black_scholes_1d": _option_price}


def known_solution(problem: Any) -> Field | None:
    """The exact solution of a preset as published, or None."""
    make = KNOWN.get(problem.pde.kind)
    return make(problem) if make else None


def build(name: str, problem: Any) -> tuple[dict[str, Any], Field]:
    """The context PINNeAPPle's solver takes for case ``name``, and its exact solution."""
    if name not in CASES:
        raise ValueError(f"unknown case {name!r}; known: {', '.join(sorted(CASES))}")
    case = CASES[name]
    if case.exact:
        return _symbolic(case, problem)
    return _gyre(problem) if case.problem == "climate_ocean_gyre" else _halo(problem)
