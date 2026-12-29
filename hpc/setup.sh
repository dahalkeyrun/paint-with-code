#!/usr/bin/env bash
# Once, on a node with internet:  bash hpc/setup.sh
# Makes two environments (training and judge) and downloads the models to $HF_HOME. Needs about 150 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-$PWD/.hf}"
MODEL="${MODEL:-Qwen/Qwen3.5-35B-A3B}"
JUDGE="${JUDGE:-Qwen/Qwen3-VL-8B-Instruct}"
python3 -m venv .venv-train
.venv-train/bin/pip install -r training/requirements-hpc.txt
.venv-train/bin/pip install --no-deps -e .
python3 -m venv .venv-judge          # vLLM pins its own torch, so it stays apart
.venv-judge/bin/pip install vllm
for m in "$MODEL" "$JUDGE" openai/clip-vit-large-patch14 facebook/dinov2-small; do .venv-train/bin/hf download "$m"; done
.venv-train/bin/python scripts/build_mithila.py --download
.venv-train/bin/pip freeze > hpc/train-versions.txt
.venv-judge/bin/pip freeze > hpc/judge-versions.txt
