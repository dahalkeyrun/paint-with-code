"""Mithila style rules measured on the flat picture. No model, a few milliseconds, each 0..1.

  border   a straight frame line on all four sides with a repeating pattern beside the edge
  outline  colour edges that have a dark line on them; too much black lowers it
  filled   little plain background
  colours  several strong colours

They describe conventions in research/mithila/documents.md section 8. They can be cheated, so they are
reported one by one. They are not a measure of art quality or of authentic Mithila painting.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

NAMES = ("border", "outline", "filled", "colours")
SIZE = 256
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _clip(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _border(gray: np.ndarray) -> float:
    """The weakest side counts, so one decorated side is not a border."""
    sides = []
    for turned in (gray, gray[::-1], gray.T, gray.T[::-1]):
        zone = turned[:SIZE // 5]
        # a frame line: one row that gets darker (or lighter) across nearly the whole width.
        # Busy texture changes both ways at once, so the two directions are counted apart.
        step = zone[2:] - zone[:-2]
        line = 0.0
        for way in (step > 20, step < -20):
            thick = (way[:-2] | way[1:-1] | way[2:])[:, 8:-8].mean(1).max()
            line = max(line, _clip((thick - 0.5) / 0.3))
        # a pattern: brightness changes ALONG the edge in most of 16 pieces
        band = zone[3:SIZE // 10]
        change = np.abs(np.diff(band, axis=1)) > 25
        pieces = np.array_split(change, 16, axis=1)
        pattern = float(np.mean([p.any(axis=0).mean() > 0.12 for p in pieces]))
        sides.append(line * pattern)
    return min(sides)


def _outline(img: Image.Image) -> float:
    """Measured at full size: thin lines fade when a picture is made smaller."""
    rgb = np.asarray(img.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32)
    gray = rgb @ LUMA
    gx = np.abs(rgb[:, 2:] - rgb[:, :-2]).max(2)[1:-1]
    gy = np.abs(rgb[2:] - rgb[:-2]).max(2)[:, 1:-1]
    edge = np.maximum(gx, gy) > 50
    if edge.mean() < 0.01:
        return 0.0
    darkest = np.min([gray[1 + y:511 + y, 1 + x:511 + x] for y in (-1, 0, 1) for x in (-1, 0, 1)], axis=0)
    too_black = _clip(((gray < 60).mean() - 0.45) / 0.25)
    return _clip(((darkest < 95)[edge].mean() - 0.2) / 0.5) * (1 - too_black)


def _filled(gray: np.ndarray) -> float:
    b = 8
    blocks = gray.reshape(SIZE // b, b, SIZE // b, b).transpose(0, 2, 1, 3).reshape(-1, b * b)
    plain = float((blocks.std(1) < 7).mean())
    return _clip((0.75 - plain) / 0.5)


def _colours(img: Image.Image) -> float:
    hsv = np.asarray(img.convert("HSV"), dtype=np.int32)
    h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1], hsv[..., 2]
    strong = (s > 90) & (v > 70)
    # red, orange, yellow, green, blue, pink and purple
    limits = [(345, 375), (15, 40), (40, 70), (70, 170), (170, 260), (260, 345)]
    shares = [((((h >= a) & (h < z)) | ((h + 360 >= a) & (h + 360 < z))) & strong).mean() for a, z in limits]
    return _clip(sum(x > 0.015 for x in shares) / 4)


def score_rules(img: Image.Image) -> dict[str, float]:
    small = img.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    rgb = np.asarray(small, dtype=np.float32)
    gray = rgb @ LUMA
    return {"border": _border(gray), "outline": _outline(img),
            "filled": _filled(gray), "colours": _colours(small)}
