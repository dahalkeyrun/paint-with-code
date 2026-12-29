"""The three Mithila rewards that the study compares. Weights are fixed before the first real run.

  judge  closest to the base work     rules  only checkable rules     both  half and half
Every arm: 0.05 valid + 0.05 enough shapes + 0.20 subject (CLIP) + 0.70 style from the arm.
"""
from __future__ import annotations

from typing import Any

from PIL import Image

from .config import Domain
from .reward import MIN_COVERAGE, score_replies
from .rules import NAMES, score_rules

ARMS = {"judge": (0.70, 0.0), "rules": (0.0, 0.70), "both": (0.35, 0.35)}
VALID, SHAPES, SUBJECT = 0.05, 0.05, 0.20
ENOUGH_SHAPES = 30


def combine(row: dict, arm: str) -> float | None:
    """Reward of one scored row. Also used to compare the arms on the same pictures later."""
    if not row["valid"]:
        return 0.0
    w_judge, w_rules = ARMS[arm]
    if w_judge and row["judge"] is None:
        return None
    style = w_rules * row["rules"] + (w_judge * row["judge"] if w_judge else 0.0)
    return (VALID + SHAPES * min(1.0, row["shapes"] / ENOUGH_SHAPES)
            + (SUBJECT * row["subject_score"] + style) * min(1.0, row["coverage"] / MIN_COVERAGE))


def score_arm(replies: list[str], subjects: list[str], domain: Domain, scorer: Any, arm: str,
              judge: Any = None, seed: int = 0) -> tuple[list[dict], list[Image.Image | None]]:
    """Rejected SVG gets 0. If the judge fails, reward is None and the trainer skips that picture."""
    if ARMS[arm][0] and judge is None:
        raise ValueError(f"arm {arm} needs a judge")
    rows, images = score_replies(replies, subjects, domain, scorer)
    ok = [i for i, r in enumerate(rows) if r["valid"]]
    if any(images[i] is None for i in ok) or domain.texture != "none":
        raise ValueError("arms score the flat picture; the style must have texture 'none'")
    verdicts = judge.score([images[i] for i in ok], [subjects[i] for i in ok], seed) if judge is not None and ok else [None] * len(ok)
    for row in rows:
        row.update(clip_reward=row["reward"], arm=arm, judge=None, rules=None, reward=0.0)
    for i, verdict in zip(ok, verdicts):
        row, parts = rows[i], score_rules(images[i])
        row.update({f"rule_{k}": parts[k] for k in NAMES}, rules=sum(parts.values()) / len(parts), judge=verdict)
        row["reward"] = combine(row, arm)
    return rows, images
