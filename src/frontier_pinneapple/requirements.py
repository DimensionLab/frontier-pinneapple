# SPDX-License-Identifier: Apache-2.0
"""Optional packages an example script may need, installed when a script asks for one.

PINNeAPPle keeps most of its dependencies optional, and a script names the ones it needs
only by importing them. When a script stops with ``No module named 'x'`` and ``x`` is in the
list below, the package is installed and the script is run again. The list is closed on
purpose: a module name that is not in it is reported, never looked up on a package index.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
import sys
import threading
from importlib import metadata
from pathlib import Path

#: import name -> requirement. PINNeAPPle's own extras name the same packages.
KNOWN: dict[str, str] = {
    "imageio_ffmpeg": "imageio-ffmpeg>=0.5",
    "sklearn": "scikit-learn>=1.4",
    "h5py": "h5py>=3.8",
    "trimesh": "trimesh>=4.0",
    "meshio": "meshio>=5.3",
    "pyvista": "pyvista>=0.43",
    "plotly": "plotly>=5.18",
    "statsmodels": "statsmodels>=0.14",
    "pywt": "pywavelets>=1.6",
    "pyarrow": "pyarrow>=14",
    "optuna": "optuna>=3.6",
    "numba": "numba>=0.59",
    "xgboost": "xgboost>=2.0",
    "lightgbm": "lightgbm>=4.0",
    "catboost": "catboost>=1.2",
    "onnx": "onnx>=1.16",
    "onnxruntime": "onnxruntime>=1.18",
    "onnxscript": "onnxscript>=0.1",
    "huggingface_hub": "huggingface-hub>=0.24",
    "safetensors": "safetensors>=0.4",
    "requests": "requests>=2.31",
    "imageio": "imageio>=2.34",
    "PIL": "pillow>=10",
    "networkx": "networkx>=3",
    "seaborn": "seaborn>=0.13",
    "skimage": "scikit-image>=0.22",
    "joblib": "joblib>=1.3",
    "psutil": "psutil>=5.9",
    "manifold3d": "manifold3d>=2.4",
    "cadquery": "cadquery>=2.4",
    "gmsh": "gmsh>=4.11",
    "fmpy": "fmpy>=0.3.20",
    "pythonfmu": "pythonfmu>=0.6",
    "mujoco": "mujoco>=3.1",
    "CoolProp": "coolprop>=6.6",
    "astropy": "astropy>=6.0",
    "fastapi": "fastapi>=0.111",
    "httpx": "httpx>=0.27",
    "flask": "flask>=3",
    "pptx": "python-pptx>=0.6",
    "torch_geometric": "torch_geometric>=2.6",
    "physicsnemo": "nvidia-physicsnemo>=2.2,<3",
    "usd_brep": "usd-brep>=2,<3",
    "pxr": "usd-core>=24.11",
    "openmm": "openmm>=8.1",
    "pdbfixer": "pdbfixer>=1.9",
    "newton": "newton[importers]>=1.6",
    "modulus": "nvidia-physicsnemo>=2.2,<3",  # the old name of physicsnemo
    "netCDF4": "netCDF4>=1.6",
    "tfrecord": "tfrecord>=1.14",
    "PyEMD": "EMD-signal>=1.6",
    "aiohttp": "aiohttp>=3.9",
    "skyfield_data": "skyfield-data>=6.0",
}

#: Programs a script starts, as Debian packages: name -> (packages, how its absence reads).
PROGRAMS: dict[str, tuple[str, re.Pattern[str]]] = {
    "openfoam": (
        "openfoam",
        re.compile(
            r"blockMesh failed|OpenFOAM (?:executable )?(?:is )?not (?:installed|found|encontrado)|"
            r"openfoam/etc/bashrc|OpenFOAM não encontrado|: '(?:blockMesh|simpleFoam|foamRun)'"
        ),
    ),
    "ccx": (
        "calculix-ccx",
        re.compile(r"ccx is not on PATH|needs CalculiX|install ccx|No such file[^\n]*'ccx'"),
    ),
    "gmsh": ("gmsh", re.compile(r"needs a gmsh executable|No such file[^\n]*'gmsh'")),
    "osmesa": ("libosmesa6", re.compile(r"libOSMesa not found")),
    "getdp": (
        "getdp gmsh",
        re.compile(r"getdp executables are required|No such file[^\n]*'getdp'"),
    ),
}

_MISSING = re.compile(
    r"(?:ModuleNotFoundError|[Ii]mport error): No module named '([A-Za-z_][\w.]*)'|"
    r"ImportError: [^\n]* and \"(\w+)\" to be installed"
)
_HINT = re.compile(
    r"(?:ImportError|RuntimeError|ModuleNotFoundError|FileNotFoundError): .*?pip install [\"']*"
    r"([A-Za-z][\w.-]*(?:\[[\w,-]+\])?)"
)
_LOCK = threading.Lock()


def distribution(requirement: str) -> str:
    """The normalised distribution name of a requirement, without extras and versions."""
    return re.split(r"[<>=!~;\[ ]", requirement, maxsplit=1)[0].lower().replace("_", "-")


def extras() -> set[str]:
    """The optional extras the installed PINNeAPPle declares."""
    try:
        return set(metadata.metadata("pinneapple").get_all("Provides-Extra") or [])
    except metadata.PackageNotFoundError:
        return set()


def requirement(name: str) -> str | None:
    """What to install for ``name``: a module or distribution of the closed list, or
    ``pinneapple[extra]`` with an extra PINNeAPPle declares. None for anything else."""
    if name in KNOWN:
        return KNOWN[name]
    base = distribution(name)
    if base == "pinneapple":
        wanted = set(re.findall(r"[\w-]+", name.partition("[")[2]))
        return f"pinneapple[{','.join(sorted(wanted))}]" if wanted and wanted <= extras() else None
    return next((r for r in KNOWN.values() if distribution(r) == base), None)


def missing_module(console: str) -> str | None:
    """What a script could not import, from the end of its output: the top-level module, or
    the distribution PINNeAPPle's own message says to install."""
    tail = console[-4000:]
    found = _MISSING.findall(tail)
    if found:
        return next(name for name in found[-1] if name).split(".")[0]
    hints = _HINT.findall(tail)
    return hints[-1] if hints else None


def install(module: str) -> bool:
    """Install the package that provides ``module``; False when it is not in the list or
    the installation fails. One installation runs at a time."""
    wanted = requirement(module)
    if wanted is None:
        return False
    uv = shutil.which("uv")
    command = (
        [uv, "pip", "install", "--python", sys.executable, wanted]
        if uv
        else [sys.executable, "-m", "pip", "install", wanted]
    )
    with _LOCK:
        done = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603
    return done.returncode == 0


def missing_program(console: str) -> str | None:
    """The program of :data:`PROGRAMS` a script stopped for, from the end of its output."""
    tail = console[-6000:]
    return next((name for name, (_, sign) in PROGRAMS.items() if sign.search(tail)), None)


def install_program(name: str) -> bool:
    """Install a listed program from the system's packages, where this process may: as root on
    a Debian or Ubuntu system, which is what a cloud environment is."""
    packages = PROGRAMS[name][0].split()
    apt = shutil.which("apt-get")
    if apt is None or not hasattr(os, "geteuid") or os.geteuid() != 0:
        return False
    env = {**os.environ, "DEBIAN_FRONTEND": "noninteractive"}
    with _LOCK:
        for command in (
            [apt, "update", "-q"],
            [apt, "install", "-y", "-q", "--no-install-recommends", *packages],
        ):
            done = subprocess.run(  # noqa: S603
                command, env=env, capture_output=True, text=True, check=False
            )
    return done.returncode == 0


def ffmpeg_folder(folder: Path) -> str | None:
    """A folder to put on ``PATH`` so that scripts find ``ffmpeg``: ``None`` when the system
    has one or the ``imageio-ffmpeg`` package is not there."""
    if shutil.which("ffmpeg"):
        return None
    try:
        from imageio_ffmpeg import get_ffmpeg_exe  # pyright: ignore[reportMissingImports]

        program = Path(get_ffmpeg_exe())
    except (ImportError, RuntimeError):
        return None
    folder.mkdir(parents=True, exist_ok=True)
    link = folder / "ffmpeg"
    if not link.exists():
        with contextlib.suppress(FileExistsError):
            link.symlink_to(program)
    return str(folder)
