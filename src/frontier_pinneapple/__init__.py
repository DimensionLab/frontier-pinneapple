# SPDX-License-Identifier: Apache-2.0
"""PINNeAPPle in Frontier.

PINNeAPPle is an open-source physics-AI framework (PINNs, neural operators, classical
reference solvers, validation). This extension makes its problem presets, its model
registry and every example of its repository runnable as Frontier runs: prepare, train with
live metrics, evaluate against the reference solution, infer, export, and 2D/3D fields.

Importing this package imports neither PINNeAPPle nor PyTorch; the adapter does.
"""

from __future__ import annotations

__all__ = ["FRAMEWORK", "__version__"]
__version__ = "0.1.0"

#: The framework id: the value of ``framework:`` in a run's settings.
FRAMEWORK = "pinneapple"
