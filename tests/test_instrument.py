# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from frontier_pinneapple import instrument

TRAINING = """
import sys
print("argv", sys.argv[1:], __name__)
import torch
model = torch.nn.Linear(2, 1)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(40):
    optimizer.zero_grad()
    loss = (model(torch.ones(8, 2)) - 1.0).pow(2).mean()
    loss.backward()
    optimizer.step()
"""


def run(script: Path, events: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, **{instrument.EVENTS: str(events), instrument.INTERVAL: "0"})
    return subprocess.run(
        [sys.executable, "-m", "frontier_pinneapple.instrument", str(script), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.framework
def test_training_is_observed_without_changing_the_script(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    script = tmp_path / "train.py"
    script.write_text(TRAINING)
    events = tmp_path / "events.jsonl"
    done = run(script, events, "--flag", "1")
    assert done.returncode == 0, done.stderr
    assert "argv ['--flag', '1'] __main__" in done.stdout
    rows = [json.loads(line) for line in events.read_text().splitlines()]
    metrics = [r for r in rows if r["event"] == "metrics"]
    assert metrics[-1]["step"] == 40
    assert metrics[-1]["values"]["train/lr"] == 0.01
    assert metrics[-1]["values"]["train/loss"] < metrics[0]["values"]["train/loss"]
    assert [r["step"] for r in metrics] == sorted({r["step"] for r in metrics})
    assert rows[-1]["event"] == "summary" and rows[-1]["steps"] == 40


def test_a_script_without_pytorch_runs_and_keeps_its_exit_code(tmp_path: Path) -> None:
    script = tmp_path / "plain.py"
    script.write_text("import sys\nprint('hello')\nsys.exit(4)\n")
    events = tmp_path / "events.jsonl"
    done = run(script, events)
    assert done.returncode == 4 and done.stdout.strip() == "hello"
    rows = [json.loads(line) for line in events.read_text().splitlines()]
    assert rows == [{"event": "summary", "steps": 0, "backwards": 0}]
