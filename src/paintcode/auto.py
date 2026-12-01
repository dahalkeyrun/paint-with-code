"""Logic of the automatic loop (scripts/auto_loop.py). No models are loaded here.

The loop is SFT on the model's own best samples, repeated. It is NOT RL.
It uses the training reward only. Held-out paintings, held-out subjects and
DINOv2 are never used, and it never writes human ratings.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import store
from .config import ROOT

AUTO = ROOT / "outputs" / "auto"
MIN_GAIN = 0.01  # a smaller rise of the mean reward counts as no progress
MIN_UNIQUE = 0.5  # fewer different drawings than this means the model repeats itself


def status_path(run: str) -> Path:
    store.run_dir(run)  # validates the name
    return AUTO / f"{run}.json"


def stop_path(run: str) -> Path:
    return status_path(run).with_suffix(".stop")


def load_status(run: str) -> dict | None:
    p = status_path(run)
    return json.loads(p.read_text()) if p.exists() else None


def save_status(run: str, status: dict) -> None:
    """Replace the whole file, so the web app never reads half of it."""
    p = status_path(run)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=1))
    for wait in (0.05, 0.2, 1.0, None):
        try:
            tmp.replace(p)
            return
        except PermissionError:  # Windows, while the web app is reading it
            if wait is None:
                raise
            time.sleep(wait)


def list_loops() -> list[str]:
    return sorted(p.stem for p in AUTO.glob("*.json") if store.RUN_RE.fullmatch(p.stem)) if AUTO.exists() else []


def round_stats(samples: list[dict], rnd: int) -> dict:
    """All samples of one round count; rejected ones have reward 0."""
    g = [s for s in samples if s["step"] == rnd]
    valid = [s for s in g if s["valid"]]
    return {"round": rnd, "n": len(g), "valid": len(valid),
            "mean": sum(s["reward"] for s in g) / len(g) if g else 0.0,
            "best": max((s["reward"] for s in g), default=0.0),
            "unique": len({s["svg"] for s in valid}) / len(valid) if valid else 0.0}


def missing(samples: list[dict], rnd: int, subjects: tuple[str, ...], per_subject: int) -> dict[str, int]:
    """What is still to be painted in a round, so an interrupted round continues."""
    have = [s["subject"] for s in samples if s["step"] == rnd]
    return {s: n for s in subjects if (n := per_subject - have.count(s)) > 0}


def decide(rounds: list[dict], target: float, patience: int, max_rounds: int) -> str | None:
    """Reason to stop after the finished rounds, or None to continue."""
    last = rounds[-1]
    if last["valid"] == 0:
        return "nothing to learn from: no valid picture in the last round"
    if last["unique"] < MIN_UNIQUE:
        return "collapsed: most valid pictures of the last round are identical copies"
    if last["mean"] >= target:
        return "target reached"
    if len(rounds) >= max_rounds:
        return "round limit reached"
    best, at = rounds[0]["mean"], 0
    for i, r in enumerate(rounds):
        if r["mean"] >= best + MIN_GAIN:
            best, at = r["mean"], i
    if len(rounds) - 1 - at >= patience:
        return f"no progress for {patience} rounds"
    return None
