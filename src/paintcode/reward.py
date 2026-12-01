"""Turn raw model replies into rewards. The only reward code in the project."""
from __future__ import annotations

from typing import Any

from PIL import Image

from .config import Domain
from .gate import check
from .render import render

WEIGHTS = {"style": 0.4, "subject": 0.4, "reference": 0.2}
VALID_BONUS = 0.05
MIN_COVERAGE = 0.15


def combine(parts: dict[str, float], cover: float) -> float:
    quality = sum(WEIGHTS[k] * parts[k] for k in WEIGHTS)
    return VALID_BONUS + (1 - VALID_BONUS) * quality * min(1.0, cover / MIN_COVERAGE)


def score_replies(replies: list[str], subjects: list[str], domain: Domain,
                  scorer: Any) -> tuple[list[dict], list[Image.Image | None]]:
    """Score replies. Rejected replies get 0. Infrastructure errors raise:
    a crashed scorer must never be recorded as a bad painting."""
    if len(replies) != len(subjects):
        raise ValueError("replies and subjects differ in length")
    rows: list[dict] = []
    images: list[Image.Image | None] = []  # textured, for people to look at
    flats: list[Image.Image | None] = []  # untextured, for scoring
    drawn: dict[str, tuple] = {}  # equal drawings are rendered once
    for reply, subject in zip(replies, subjects, strict=True):
        g = check(reply)
        row = {"subject": subject, "valid": g.ok, "reason": g.reason, "shapes": g.shapes,
               "svg": g.svg, "reward": 0.0, "style": None, "subject_score": None,
               "reference": None, "coverage": None}
        img = flat = None
        if g.ok:
            try:
                if g.svg not in drawn:
                    drawn[g.svg] = render(g, domain.texture)
                img, flat, row["coverage"] = drawn[g.svg]
            except ValueError as e:  # resvg refuses this drawing: the model's fault
                row.update(valid=False, reason=f"render failed: {str(e)[:80]}")
        rows.append(row)
        images.append(img)
        flats.append(flat)
    ok = [i for i, im in enumerate(flats) if im is not None]
    parts = scorer.score([flats[i] for i in ok], [subjects[i] for i in ok])
    for i, p in zip(ok, parts, strict=True):
        rows[i].update(style=p["style"], subject_score=p["subject"], reference=p["reference"],
                       reward=combine(p, rows[i]["coverage"]))
    return rows, images
