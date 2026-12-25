# SPDX-License-Identifier: Apache-2.0
"""The scaling of a problem, on small stand-ins for PINNeAPPle's compiled loss: evaluated,
never trained."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from frontier_pinneapple import scaling  # noqa: E402

PASCAL = 2.1e11


def gradient(y: Any, x: Any) -> Any:
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


def condition(name: str, kind: str, fields: tuple[str, ...], value: list[float]) -> Any:
    return SimpleNamespace(
        name=name, kind=kind, fields=fields, weight=1.0,
        values=lambda x, ctx: np.tile(np.asarray(value, dtype=np.float32), (len(x), 1)),
    )  # fmt: skip


def bar(load: float) -> tuple[Any, Any, Any]:
    """A bar in tension: ``E u'' = 0``, ``u(0) = 0``, ``E u'(L) = load``."""
    length = 0.02
    problem = SimpleNamespace(
        coords=("x",), fields=("u",), domain_bounds={"x": (0.0, length)},
        conditions=(
            condition("held", "dirichlet", ("u",), [0.0]),
            condition("load", "neumann", ("u",), [load]),
        ),
    )  # fmt: skip
    ends = torch.tensor([[0.0]] * 8 + [[length]] * 8)
    batch = {
        "x_col": torch.linspace(0, length, 64)[:, None], "x_bc": ends,
        "mask_held": torch.arange(16) < 8, "mask_load": torch.arange(16) >= 8, "ctx": {},
    }  # fmt: skip

    def loss(model: Any, y_hat: Any, batch: Any) -> dict[str, Any]:
        x = batch["x_col"].clone().requires_grad_(True)
        compiled.last_pde_residual = PASCAL * gradient(gradient(model(x), x), x)
        held = model(batch["x_bc"][batch["mask_held"]])
        tip = batch["x_bc"][batch["mask_load"]].clone().requires_grad_(True)
        pull = PASCAL * gradient(model(tip), tip) - load
        return {
            "pde": (compiled.last_pde_residual**2).mean(),
            "bc_held": (held**2).mean(),
            "bc_load": (pull**2).mean(),
            "total": torch.zeros(()),
        }

    compiled: Any = loss
    return problem, batch, compiled


def test_a_displacement_gets_the_size_its_load_gives_it() -> None:
    problem, batch, loss = bar(load=1e6)
    # the preset declares a range a thousand times too large, as published presets do
    found = scaling.measure(loss, problem, batch, {"u": (-0.01, 0.01)})
    expected = 1e6 / PASCAL * 0.02
    assert found.undriven == [] and not found.constant
    assert expected / 5 < found.fields["u"][1] < expected * 5
    assert found.coords["x"] == pytest.approx((0.01, 0.01))
    # the sizes the terms are divided by are those of a field of that size
    assert found.conditions["held"] == pytest.approx(found.fields["u"][1], rel=1.0)
    assert found.conditions["load"] == pytest.approx(2**0.5 * 1e6, rel=0.5)


def test_a_load_is_found_however_small_the_declared_range_is() -> None:
    problem, batch, loss = bar(load=1e6)
    expected = 1e6 / PASCAL * 0.02
    for declared in (1e-14, 1e-3, 1e3):
        found = scaling.measure(loss, problem, batch, {"u": (-declared, declared)})
        assert found.undriven == [], declared
        assert expected / 5 < found.fields["u"][1] < expected * 5, declared


def test_a_problem_without_a_load_has_nothing_to_solve() -> None:
    problem, batch, loss = bar(load=0.0)
    found = scaling.measure(loss, problem, batch)
    assert found.undriven == ["u"] and found.constant


def test_the_wrapped_network_speaks_physical_units() -> None:
    net = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        net.weight[:] = torch.tensor([[1.0, 2.0]])
    scales = scaling.Scaling({"x": (5.0, 5.0), "t": (0.0, 1e-9)}, {"T": (300.0, 20.0)})
    model = scaling.wrap(net, scales)
    out = model(torch.tensor([[10.0, 0.0], [0.0, 1e-9]]))
    assert out[:, 0].tolist() == pytest.approx([320.0, 320.0])
    again = scaling.Scaling.from_dict(scales.to_dict())
    assert again == scales


def test_training_ends_when_the_loss_stops_falling() -> None:
    plateau = scaling.Plateau(window=10, lowerings=2)
    said = [plateau.step(1.0 / (1 + step)) for step in range(200)]
    assert "converged" not in said[:60]
    flat = scaling.Plateau(window=10, lowerings=2)
    said = [flat.step(1.0) for _ in range(40)]
    assert [w for w in said if w] == ["lower", "lower", "converged"]


def test_the_sizes_are_pinneapples_own_weights() -> None:
    pytest.importorskip("pinneapple_analysis")
    problem, batch, loss = bar(load=1e6)
    found = scaling.measure(loss, problem, batch)
    made = scaling.report(found)
    size = found.conditions["load"]
    assert made["residuals"]["condition load"] == pytest.approx(size**-2)
    assert made["coordinates"]["x"]["scale"] == pytest.approx(0.01)
