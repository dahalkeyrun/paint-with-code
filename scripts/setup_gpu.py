"""Set up the GPU computer (Linux or Windows, NVIDIA). Run it with a normal Python 3.10-3.13:

  python scripts/setup_gpu.py

It makes .venv-gpu, installs CUDA torch and the pinned training packages there, draws the pictures of
runs that are in git without pictures, and checks the machine. Running it again is safe.
Do not use `uv sync` on that computer: it installs the CPU build of torch.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".venv-gpu"
PY = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
TORCH = ["torch==2.11.0", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu128"]  # T2 used 2.11.0


def run(*args: str) -> None:
    print("+", *args, flush=True)
    subprocess.run([str(PY), *args], cwd=ROOT, check=True, env=os.environ | {"PYTHONUTF8": "1"})


def undrawn() -> list[str]:
    out = []
    for p in sorted((ROOT / "results/runs").glob("*/samples.jsonl")):
        names = [s["image"] for s in map(json.loads, p.read_text().splitlines()) if s["image"]]
        if any(not (p.parent / "images" / n).exists() for n in names):
            out.append(p.parent.name)
    return out


def main() -> int:
    if not (3, 10) <= sys.version_info[:2] <= (3, 13):
        print("Python 3.10 to 3.13 is needed, this is", sys.version.split()[0])
        return 1
    if not PY.exists():
        venv.create(ENV, with_pip=True)
    try:
        run("-m", "pip", "install", "-q", "--upgrade", "pip")
        run("-m", "pip", "install", "-q", *TORCH)
        run("-m", "pip", "install", "-q", "-r", "training/requirements-kaggle.txt")
        run("-m", "pip", "install", "-q", "-e", ".[web,dev]")
        if names := undrawn():
            run("scripts/rerender.py", *names)
        run("scripts/auto_loop.py", "--check")
    except subprocess.CalledProcessError as e:
        print("STOP: a step failed, see the message above. Exit code", e.returncode)
        return 1
    print("\nSETUP OK. Activate it:", r".venv-gpu\Scripts\Activate.ps1" if os.name == "nt" else ". .venv-gpu/bin/activate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
