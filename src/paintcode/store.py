"""Save and load runs: results/runs/<run>/{meta.json,samples.jsonl,images/*.png}."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from .config import RUNS

RUN_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,60}")
METHODS = ("handwritten", "base", "best_of_n", "sft", "grpo", "smoke", "rollout")


def run_dir(name: str) -> Path:
    if not RUN_RE.fullmatch(name):
        raise ValueError("bad run name: use lowercase letters, digits, - and _")
    return RUNS / name


def create_run(name: str, method: str, domain: str, model: str, notes: str = "",
               **extra: object) -> Path:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    d = run_dir(name)
    if d.exists():
        raise FileExistsError(f"run {name} exists; never overwrite results, pick a new name")
    (d / "images").mkdir(parents=True)
    meta = {"name": name, "method": method, "domain": domain, "model": model, "notes": notes,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), **extra}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    return d


def append(name: str, rows: list[dict], images: list[Image.Image | None],
           replies: list[str], step: int = 0) -> None:
    d = run_dir(name)
    path = d / "samples.jsonl"
    n = len(load_samples(name))
    with open(path, "a") as f:
        for i, (row, img, reply) in enumerate(zip(rows, images, replies, strict=True)):
            rec = {"id": n + i, "step": step, **row, "reply": reply[:30_000], "image": None}
            if img is not None:
                rec["image"] = f"{n + i:05d}.png"
                img.save(d / "images" / rec["image"])
            f.write(json.dumps(rec) + "\n")


def load_meta(name: str) -> dict:
    return json.loads((run_dir(name) / "meta.json").read_text())


def load_samples(name: str) -> list[dict]:
    path = run_dir(name) / "samples.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def list_runs() -> list[str]:
    return sorted(p.parent.name for p in RUNS.glob("*/meta.json")) if RUNS.exists() else []


def summarize(samples: list[dict]) -> dict:
    n = len(samples)
    if not n:
        return {"n": 0}
    mean = lambda k: (sum(v) / len(v) if (v := [s[k] for s in samples if s.get(k) is not None]) else None)
    return {"n": n, "valid_rate": sum(s["valid"] for s in samples) / n,
            "reward": mean("reward"), "style": mean("style"),
            "subject_score": mean("subject_score"), "reference": mean("reference"),
            "heldout_dino": mean("heldout_dino")}
