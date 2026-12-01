"""Compare prompts and base models on one or more NVIDIA GPUs (Kaggle, Colab or your own).

  python scripts/gpu_compare.py --check      # is this machine ready? loads nothing big
  python scripts/gpu_compare.py --dry-run    # show the jobs
  python scripts/gpu_compare.py              # run; finished jobs are skipped on a rerun
  python scripts/gpu_compare.py --include-3b # adds Qwen2.5-Coder-3B: research licence, you accept it by using it

Each job is one scripts/generate.py process on one GPU, so two GPUs do two jobs at a time.
These are 'smoke' runs for choosing a setup. They are not results.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from PIL import Image, ImageDraw

from paintcode.config import REPORTS, load_domain
from paintcode.prompts import VERSIONS, copied_share
from paintcode.store import load_samples, run_dir, summarize

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"15b": "Qwen/Qwen2.5-Coder-1.5B-Instruct", "q35-2b": "Qwen/Qwen3.5-2B"}
MODEL_3B = {"3b": "Qwen/Qwen2.5-Coder-3B-Instruct"}


def make_jobs(models: dict[str, str], prefix: str, prompts: tuple[str, ...] = VERSIONS) -> list[dict]:
    return [{"run": f"{prefix}-{key}-{v}", "model": repo, "prompt": v}
            for key, repo in models.items() for v in prompts]


def state(job: dict, expected: int) -> str:
    d = run_dir(job["run"])
    if not d.exists():
        return "new"
    return "done" if len(load_samples(job["run"])) == expected else "partial"


def run_jobs(jobs: list[dict], devices: list[str], per_subject: int, max_new: int, logs: Path) -> list[dict]:
    todo: queue.Queue = queue.Queue()
    for j in jobs:
        todo.put(j)

    def worker(device: str) -> None:
        env = os.environ | {"CUDA_VISIBLE_DEVICES": device, "PYTHONUNBUFFERED": "1"}
        while True:
            try:
                j = todo.get_nowait()
            except queue.Empty:
                return
            cmd = [sys.executable, str(ROOT / "scripts/generate.py"), "--run", j["run"], "--method", "smoke",
                   "--model", j["model"], "--prompt", j["prompt"], "--split", "train",
                   "--per-subject", str(per_subject), "--max-new-tokens", str(max_new)]
            print(f"start {j['run']} on {device or 'cpu'}", flush=True)
            t = time.time()
            with open(logs / f"{j['run']}.log", "w") as f:
                j["exit"] = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
            j["seconds"] = round(time.time() - t)
            print(f"end   {j['run']} exit {j['exit']} after {j['seconds']} s", flush=True)

    threads = [threading.Thread(target=worker, args=(d,)) for d in devices]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return jobs


def sheet(run: str, out: Path) -> None:
    """All samples in order, rejected ones as labelled boxes, so nothing is hidden."""
    s = load_samples(run)
    w = Image.new("RGB", (6 * 220, ((len(s) + 5) // 6) * 250), "white")
    d = ImageDraw.Draw(w)
    for k, x in enumerate(s):
        X, Y = k % 6 * 220, k // 6 * 250
        if x["image"]:
            w.paste(Image.open(run_dir(run) / "images" / x["image"]).resize((212, 212)), (X, Y))
        else:
            d.rectangle((X, Y, X + 211, Y + 211), outline="gray")
            d.text((X + 8, Y + 90), f"rejected: {x['reason'][:28]}", fill="black")
        d.text((X, Y + 214), f"{x['subject'][:32]}", fill="black")
        d.text((X, Y + 228), f"reward {x['reward']:.2f}", fill="black")
    w.save(out)


def report(jobs: list[dict], expected: int, name: str) -> list[dict]:
    rows = []
    for j in jobs:
        s = load_samples(j["run"]) if run_dir(j["run"]).exists() else []
        valid = [x for x in s if x["valid"]]
        rows.append({**j, "complete": len(s) == expected, **summarize(s),
                     "in_20_35_shapes": sum(20 <= x["shapes"] <= 35 for x in valid),
                     "best_reward": max((x["reward"] for x in s), default=None),
                     "copied_share": sum(copied_share(x["svg"]) for x in valid) / len(valid) if valid else None})
        if s:
            sheet(j["run"], REPORTS / f"{name}_{j['run']}.png")
    (REPORTS / f"{name}.json").write_text(json.dumps(rows, indent=1))
    f = lambda v: "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)
    cols = ["run", "complete", "n", "valid_rate", "reward", "best_reward", "style", "subject_score",
            "in_20_35_shapes", "copied_share"]
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(f(r.get(c)) for c in cols))
    return rows


def check_machine(models: dict[str, str]) -> int:
    import torch
    print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.cuda.is_available())
    if not torch.cuda.is_available():
        print("NOT READY: no NVIDIA GPU visible to torch")
        return 1
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {p.name}, {p.total_memory / 2**30:.1f} GB, bf16 {torch.cuda.is_bf16_supported(including_emulation=False)}")
        if p.total_memory < 10 * 2**30:
            print("  under 10 GB: 4 pictures at a time, CLIP on the CPU")
    x = torch.randn(512, 512, device="cuda")
    print("matrix test finite:", bool(torch.isfinite(x @ x).all()))
    from transformers import AutoConfig
    for repo in models.values():
        print(repo, "config type", AutoConfig.from_pretrained(repo).model_type)
    print("READY")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--include-3b", action="store_true")
    ap.add_argument("--models", nargs="+", choices=[*MODELS, *MODEL_3B], help="only these; naming 3b accepts its licence")
    ap.add_argument("--prompts", nargs="+", choices=VERSIONS, default=list(VERSIONS))
    ap.add_argument("--per-subject", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=1800)
    ap.add_argument("--prefix", default="cmp")
    ap.add_argument("--cpu-smoke", metavar="TINY_MODEL", help="code path test on CPU with a tiny model")
    a = ap.parse_args()
    models = {"tiny": a.cpu_smoke} if a.cpu_smoke else MODELS | (MODEL_3B if a.include_3b else {})
    if a.models:
        models = {k: (MODELS | MODEL_3B)[k] for k in a.models}
    if a.check:
        return check_machine(models)
    expected = a.per_subject * len(load_domain("oil_landscape").train_subjects)
    jobs = make_jobs(models, a.prefix, tuple(a.prompts))
    states = {j["run"]: state(j, expected) for j in jobs}
    for j in jobs:
        print(f"{states[j['run']]:8s}{j['run']:22s}{j['model']}  prompt {j['prompt']}  {expected} samples")
    if a.dry_run:
        return 0
    if partial := [r for r, st in states.items() if st == "partial"]:
        print("STOP: unfinished runs exist:", partial, "\nUse a new --prefix. Runs are never overwritten.")
        return 1
    if a.cpu_smoke:
        devices = [""]
    else:
        import torch
        if not torch.cuda.is_available():
            print("STOP: no GPU. Use --check to see why.")
            return 1
        # keep ids given by the user or the cluster, else number all visible GPUs
        given = os.environ.get("CUDA_VISIBLE_DEVICES")
        devices = given.split(",") if given else [str(i) for i in range(torch.cuda.device_count())]
    name = f"gpu_compare_{a.prefix}"
    logs = REPORTS / f"{name}_logs"
    logs.mkdir(parents=True, exist_ok=True)
    run_jobs([j for j in jobs if states[j["run"]] == "new"], devices, a.per_subject, a.max_new_tokens, logs)
    rows = report(jobs, expected, name)
    failed = [r["run"] for r in rows if not r["complete"]]
    for r in failed:
        log = logs / f"{r}.log"
        print(f"\nFAILED {r}:\n" + (log.read_text(errors="replace")[-1500:] if log.exists() else "no log"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
