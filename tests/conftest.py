# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A small stand-in for the PINNeAPPle repository: one example folder with a manifest."""
    folder = tmp_path / "tree" / "examples" / "toy"
    folder.mkdir(parents=True)
    (folder / "run.py").write_text(
        "import json, sys\n"
        "print('epoch 1 | loss=0.5 | pde=0.25')\n"
        "print('epoch 2 | loss=0.25 | pde=0.125')\n"
        "print('relative L2 error: 0.031')\n"
        "print('wall time: 1.5 s')\n"
        "json.dump({'rmse': 0.02, 'nested': {'n': 3}}, open('examples/toy/result.json', 'w'))\n"
        "open('examples/toy/figure.png', 'wb').write(b'png')\n"
        "sys.exit(int(sys.argv[1]) if len(sys.argv) > 1 else 0)\n"
    )
    (folder / "slow.py").write_text("import time\ntime.sleep(60)\n")
    (folder / "helper.py").write_text("VALUE = 1\n")
    how = "recorded by the Lab run x of examples/toy/"
    manifest = {
        "schema": "pinneapple.experiment/1",
        "id": "examples/toy",
        "title": "Toy",
        "scripts": ["run.py", "slow.py"],
        "metrics": [
            {"name": "exit_code", "value": 0, "how": how + "run.py"},
            {"name": "stdout.relative_l2_error", "value": 0.03, "how": how + "run.py"},
            {"name": "stdout.wall_time", "value": 9.0, "how": how + "run.py"},
            {"name": "result.rmse", "value": 0.2, "how": how + "run.py"},
            {"name": "stdout.other", "value": 1.0, "how": how + "slow.py"},
            {"name": "peak stress [bracket]", "value": 123.4567, "unit": "MPa", "how": "FEM"},
            {"name": "cases", "value": 3, "how": "count"},
            {"name": "flag", "value": True, "how": "a verdict"},
            "a note that is not a metric",
        ],
    }
    (folder / "experiment.json").write_text(json.dumps(manifest))
    return tmp_path / "tree"


@pytest.fixture
def context(tmp_path: Path) -> Any:
    """Builds a ``frontier.frameworks.Context`` that records what a stage reports."""
    frameworks = pytest.importorskip("frontier.frameworks")
    from frontier.frameworks.context import Context, RecordingSink, Resources

    import frontier_pinneapple

    framework = frameworks.spec.load(Path(frontier_pinneapple.__file__).parent)

    def make(params: dict[str, Any], **kwargs: Any) -> Any:
        sink = RecordingSink()
        ctx = Context(
            framework=framework,
            out_dir=tmp_path / "out",
            data_dir=tmp_path / "data",
            work_dir=tmp_path / "work",
            params=params,
            resources=kwargs.pop("resources", Resources()),
            sink=sink,
            **kwargs,
        )
        ctx.out_dir.mkdir(parents=True, exist_ok=True)
        ctx.recorded = sink.seen  # type: ignore[attr-defined]
        return ctx

    return make
