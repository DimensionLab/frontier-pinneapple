# SPDX-License-Identifier: Apache-2.0
"""Use a trained model outside this repository: as an ONNX file, and as an HTTP service.

    python examples/deploy.py runs/poisson

Asks the ONNX file and the service for the field at the same points and compares the answers.
Neither needs PINNeAPPle where the model is used: ONNX needs ``onnxruntime``, the service any
program that can send JSON.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime


def ask_onnx(model: Path, points: np.ndarray) -> np.ndarray:
    session = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    return session.run(None, {session.get_inputs()[0].name: points})[0][:, 0]


def ask_service(url: str, points: np.ndarray) -> np.ndarray:
    body = json.dumps({"inputs": {"x": points.tolist()}}).encode()
    request = urllib.request.Request(
        f"{url}/v1/infer", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=60) as reply:
        outputs = json.load(reply)["outputs"]
    return np.asarray(next(iter(outputs.values())), dtype=np.float32).reshape(-1)


def wait_until_ready(url: str, service: subprocess.Popen, seconds: float = 120) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if service.poll() is not None:
            raise SystemExit("The service stopped; its message is above.")
        try:
            urllib.request.urlopen(f"{url}/v1/health", timeout=2)
            return
        except OSError:
            time.sleep(0.5)
    raise SystemExit("The service did not answer in time.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask an ONNX file and an HTTP service.")
    ap.add_argument("run", type=Path, help="the folder of a finished run")
    ap.add_argument("--port", type=int, default=8910)
    args = ap.parse_args()
    points = np.random.default_rng(0).random((5, 2), dtype=np.float32)

    model = args.run / "export" / "onnx" / "model.onnx"
    from_file = ask_onnx(model, points)
    print(f"ONNX file: {model} ({model.stat().st_size / 1024:.0f} KB)")

    # the same as typing: python -m frontier.frameworks serve --run runs/poisson
    url = f"http://127.0.0.1:{args.port}"
    command = [sys.executable, "-m", "frontier.frameworks", "serve", "--run", str(args.run)]
    service = subprocess.Popen([*command, "--port", str(args.port)])
    try:
        wait_until_ready(url, service)
        from_service = ask_service(url, points)
    finally:
        service.terminate()
        service.wait(timeout=30)
    print(f"Service:   POST {url}/v1/infer")

    print("     x       y     ONNX   service")
    for (x, y), a, b in zip(points, from_file, from_service, strict=True):
        print(f"{x:7.3f} {y:7.3f} {a:8.4f} {b:8.4f}")
    gap = float(np.abs(from_file - from_service).max())
    print(f"Largest difference: {gap:.1e}")
    if gap > 1e-4:
        raise SystemExit("The two do not agree. Please open an issue with this output.")


if __name__ == "__main__":
    main()
