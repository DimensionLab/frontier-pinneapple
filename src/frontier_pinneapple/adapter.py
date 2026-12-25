# SPDX-License-Identifier: Apache-2.0
"""PINNeAPPle's lifecycle for Frontier.

A run is one of three kinds, chosen by ``params.mode``:

``solve``
    A PINNeAPPle problem preset trained with a registry model (or solved by a classical
    method), evaluated against its reference solution, exported, and shown as fields.
``script``
    One example script of the PINNeAPPle repository, run as its guide says, with its loss
    live, its files kept and its numbers compared with the ones the repository recorded.
``suite``
    Many example scripts in one run.
``gallery``
    Many problem presets in one run, each with its fields and films.
``datasets``
    Datasets of PINNeAPPle's registry loaded, stored with the run and shown as fields.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from frontier.frameworks import Adapter, Context, Unsupported

from .examples import Datasets, Gallery, Script, Suite, mode_of
from .solve import Solve

_SCRIPT_ONLY = (
    "an example script decides itself what it predicts and exports; what it wrote is in the "
    "run's outputs folder"
)
_ONE_MODEL = "this run holds no single model; predict or export with a run of one preset"


class PinneappleAdapter(Adapter):
    """Dispatches each stage to the kind of run the settings describe."""

    def __init__(self) -> None:
        self._runs: dict[str, Any] = {}

    def _run(self, ctx: Context) -> Any:
        mode = mode_of(ctx.params)
        if mode not in self._runs:
            kinds = {
                "solve": Solve,
                "script": Script,
                "suite": Suite,
                "gallery": Gallery,
                "datasets": Datasets,
            }
            self._runs[mode] = kinds[mode]()
        return self._runs[mode]

    def prepare(self, ctx: Context) -> None:
        self._run(ctx).prepare(ctx)

    def train(self, ctx: Context) -> None:
        run = self._run(ctx)
        if isinstance(run, Datasets):
            raise Unsupported("a datasets run prepares data; train with a preset or a script")
        run.train(ctx)

    def evaluate(self, ctx: Context) -> Mapping[str, float] | None:
        return self._run(ctx).evaluate(ctx)

    def infer(self, ctx: Context, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        run = self._run(ctx)
        if not isinstance(run, Solve):
            raise Unsupported(_ONE_MODEL if isinstance(run, (Gallery, Datasets)) else _SCRIPT_ONLY)
        return run.infer(ctx, inputs)

    def export(self, ctx: Context, format: str) -> Path | list[Path] | None:
        run = self._run(ctx)
        if not isinstance(run, Solve):
            raise Unsupported(_ONE_MODEL if isinstance(run, (Gallery, Datasets)) else _SCRIPT_ONLY)
        return run.export(ctx, format)

    def visualise(self, ctx: Context) -> None:
        run = self._run(ctx)
        if isinstance(run, Suite):
            raise Unsupported("a suite of scripts has no single field to show; run one script")
        if isinstance(run, Gallery):
            return  # each preset wrote its fields when it was solved
        run.visualise(ctx)

    def load(self, ctx: Context) -> None:
        run = self._run(ctx)
        if not isinstance(run, Solve):
            raise Unsupported(_ONE_MODEL if isinstance(run, (Gallery, Datasets)) else _SCRIPT_ONLY)
        run.load(ctx)
