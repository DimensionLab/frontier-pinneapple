# SPDX-License-Identifier: Apache-2.0
"""The sources of the cases belong to their exact solutions: checked by central differences,
without training anything."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("sympy")

from frontier_pinneapple import cases, solve  # noqa: E402

STEP = 1e-3
POINTS = np.random.default_rng(3).uniform(-0.4, 0.4, (40, 4))


def problem(kind: str, coords: str, **params: float) -> Any:
    return SimpleNamespace(coords=tuple(coords), pde=SimpleNamespace(kind=kind, params=params))


def second(field: Callable[[np.ndarray], np.ndarray], x: np.ndarray, i: int, j: int) -> np.ndarray:
    a, b = np.zeros(x.shape[1]), np.zeros(x.shape[1])
    a[i], b[j] = STEP, STEP
    corners = field(x + a + b) - field(x + a - b) - field(x - a + b) + field(x - a - b)
    return corners / (4 * STEP**2)


def laplacian(field: Callable[[np.ndarray], np.ndarray], x: np.ndarray, axes: int) -> np.ndarray:
    return np.sum([second(field, x, i, i) for i in range(axes)], axis=0)


def test_scalar_sources_belong_to_their_solutions() -> None:
    x = POINTS[:, :2] + 0.5
    source, exact = cases.build("poisson-2d-two-modes", problem("poisson", "xy"))
    assert np.allclose(source["source_fn"](x, {}), laplacian(exact, x, 2), rtol=1e-3, atol=1e-2)

    x = POINTS[:, :3]
    source, exact = cases.build("helmholtz-3d-two-modes", problem("helmholtz", "xyz", k=10.0))
    expected = laplacian(exact, x, 3) + 100.0 * exact(x)
    assert np.allclose(source["source_fn"](x, {}), expected, rtol=1e-3, atol=1e-2)

    x = POINTS + np.array([0, 0, 0, 0.5])
    source, exact = cases.build(
        "heat-3d-moving-source", problem("heat_equation", "xyzt", alpha=1e-3)
    )
    dt = np.array([0, 0, 0, STEP])
    rate = (exact(x + dt) - exact(x - dt)) / (2 * STEP)
    expected = rate - 1e-3 * laplacian(exact, x, 3)
    assert np.allclose(source["source_fn"](x, {}), expected, rtol=1e-3, atol=1e-3)
    assert np.allclose(exact(x * np.array([1, 1, 1, 0])), 0.0)  # starts cold


def test_the_body_force_balances_the_stress() -> None:
    x, lam, mu = POINTS[:, :3], 1.5, 0.7
    block = problem("linear_elasticity", "xyz", **{"lambda": lam, "mu": mu})
    source, exact = cases.build("elasticity-3d-body-force", block)
    force = source["body_force_fn"](x, {})
    for i in range(3):
        grad_div = sum(second(exact, x, i, j)[:, j] for j in range(3))
        balance = (lam + mu) * grad_div + mu * laplacian(exact, x, 3)[:, i] + force[:, i]
        assert np.abs(balance).max() < 1e-3
    faces = np.concatenate(
        [np.where(np.arange(3) == i, s, x) for i in range(3) for s in (-0.5, 0.5)]
    )
    assert np.abs(exact(faces)).max() < 1e-12  # held on every face


def test_a_case_names_its_preset() -> None:
    settings = solve.Settings.read({"case": "poisson-2d-two-modes"})
    assert settings.problem == "poisson_2d" and settings.training == "scaled"
    with pytest.raises(ValueError, match="unknown case"):
        solve.Settings.read({"case": "none"})
    with pytest.raises(ValueError, match="scaled or published"):
        solve.Settings.read({"problem": "burgers_1d", "training": "fast"})


def test_the_halo_is_finite_at_its_centre() -> None:
    pytest.importorskip("pinneapple_physics")
    _, exact = cases.build("dark-matter-halo", None)
    values = exact(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))[:, 0]
    assert values[0] == pytest.approx(-4 * np.pi, rel=1e-4)
    assert values[1] == pytest.approx(-4 * np.pi * np.log(2.0))


def test_the_ocean_balances_wind_friction_and_rotation() -> None:
    beta, friction, length, width = 2e-11, 2e-6, 1e6, 5e5
    basin = problem("stommel_gyre_2d", "xy", beta=beta, r=friction, tau0=0.1, rho0=1025.0, H=500.0)
    basin.domain_bounds = {"x": (0.0, length), "y": (0.0, width)}
    source, exact = cases.build("ocean-gyre", basin)

    def unit(x: np.ndarray) -> np.ndarray:  # the basin in units of its own sides
        return exact(x * np.array([length, width]))

    x = POINTS[:, :2] + 0.5
    dx = np.array([STEP, 0.0])
    drift = (unit(x + dx) - unit(x - dx)) / (2 * STEP * length)
    spread = second(unit, x, 0, 0) / length**2 + second(unit, x, 1, 1) / width**2
    forcing = source["source_fn"](x * np.array([length, width]), {})
    assert np.allclose(friction * spread + beta * drift, forcing, rtol=0, atol=2e-3 * forcing.max())
    size = np.abs(unit(x)).max()
    walls = np.concatenate([np.where(np.arange(2) == i, s, x) for i in range(2) for s in (0, 1)])
    assert np.abs(unit(walls)).max() < 1e-9 * size
    west, east = unit(np.array([[0.08, 0.5]])), unit(np.array([[0.92, 0.5]]))
    assert abs(west[0, 0]) > 2 * abs(east[0, 0])  # the current is on the western side


def test_the_option_price_solves_its_equation() -> None:
    sigma, rate, strike = 0.2, 0.05, 100.0
    option = problem("black_scholes_1d", "ab", sigma=sigma, r=rate, K=strike)
    exact = cases.known_solution(option)
    assert exact is not None

    def unit(x: np.ndarray) -> np.ndarray:  # share prices in units of the strike
        return exact(x * np.array([strike, 1.0]))

    x = POINTS[:, :2] * np.array([0.5, 1.0]) + np.array([1.0, 0.6])
    ds, dt = np.array([STEP, 0.0]), np.array([0.0, STEP])
    share = x[:, :1]
    slope = (unit(x + ds) - unit(x - ds)) / (2 * STEP)
    change = (unit(x + dt) - unit(x - dt)) / (2 * STEP)
    expected = sigma**2 / 2 * share**2 * second(unit, x, 0, 0) + rate * share * slope
    assert np.allclose(change, expected - rate * unit(x), atol=2e-2)
    assert np.allclose(exact(np.array([[100.0, 1.0]])), 10.4506, atol=1e-3)  # a textbook value
    assert np.allclose(exact(np.array([[130.0, 0.0], [0.0, 0.5]])), [[30.0], [0.0]])


def test_a_solver_that_does_not_know_the_equation_is_no_reference(monkeypatch) -> None:
    import sys

    def solved(problem: Any, method: str) -> Any:
        if method != "reference":
            raise ValueError("does not apply")
        return SimpleNamespace(predict=None, info={})

    monkeypatch.setitem(sys.modules, "pinneapple", SimpleNamespace(solve=solved))
    found, why = solve.reference_solution(problem("stommel_gyre_2d", "xy"), "auto")
    assert found is None and "no classical solver for stommel_gyre_2d" in why
    assert solve.reference_solution(problem("poisson", "xy"), "auto")[1] == "reference"
