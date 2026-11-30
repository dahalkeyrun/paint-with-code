"""Render gated SVG to an image and apply the fixed style texture."""
from __future__ import annotations

import io
from functools import lru_cache

import numpy as np
import resvg_py
from PIL import Image

from .config import CANVAS
from .gate import GateResult


def rasterize(gated: GateResult) -> Image.Image:
    """Render. Takes a GateResult, not a string, so unchecked SVG cannot get in."""
    if not gated.ok:
        raise ValueError("refusing to render rejected svg")
    png = bytes(resvg_py.svg_to_bytes(svg_string=gated.svg, background="#ffffff",
                                      width=CANVAS, height=CANVAS, skip_system_fonts=True))
    return Image.open(io.BytesIO(png)).convert("RGB")


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of a 2-D array with reflected edges."""
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k = (k / k.sum()).astype(np.float32)
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(a, pad, mode="reflect")
        a = sum(w * np.take(p, np.arange(n, n + a.shape[axis]), axis=axis) for n, w in enumerate(k))
    return a


@lru_cache(maxsize=1)
def _noise() -> tuple[np.ndarray, ...]:
    """Fixed noise: the texture rule must be the same for every method."""
    rng = np.random.default_rng(0)

    def smooth(sigma: float) -> np.ndarray:
        n = _blur(rng.random((CANVAS, CANVAS)).astype(np.float32), sigma)
        return (n - n.mean()) / n.std()

    y, x = np.mgrid[:CANVAS, :CANVAS].astype(np.float32)
    weave = np.sin(x * 2 * np.pi / 4) * np.sin(y * 2 * np.pi / 4)
    return smooth(0.8), smooth(45), smooth(14), smooth(14), weave


def _follow(a: np.ndarray, ux: np.ndarray, uy: np.ndarray, steps: int) -> np.ndarray:
    """Average a 2-D or 3-D array along the stroke direction (line integral convolution)."""
    y0, x0 = np.mgrid[:CANVAS, :CANVAS].astype(np.float32)
    total = a.copy()
    for sign in (1, -1):
        x, y = x0.copy(), y0.copy()
        dx, dy = sign * ux, sign * uy
        for _ in range(steps):
            x, y = x + dx, y + dy
            xi = np.clip(np.rint(x), 0, CANVAS - 1).astype(np.intp)
            yi = np.clip(np.rint(y), 0, CANVAS - 1).astype(np.intp)
            total += a[yi, xi]
            # keep the direction consistent: the field is an axis, not an arrow
            nx, ny = ux[yi, xi], uy[yi, xi]
            flip = np.where(nx * dx + ny * dy < 0, -1.0, 1.0).astype(np.float32)
            dx, dy = nx * flip, ny * flip
    return total / (2 * steps + 1)


def oil_texture(img: Image.Image) -> Image.Image:
    """Brush strokes that follow the shapes, with raised paint and faint canvas."""
    grain, swirl, wx, wy, weave = _noise()
    a = np.asarray(img, dtype=np.float32)
    # 1. slightly hand-drawn edges (smooth, about 1.5 px)
    y, x = np.mgrid[:CANVAS, :CANVAS]
    a = a[np.clip(y + 1.5 * wy, 0, CANVAS - 1).astype(int), np.clip(x + 1.5 * wx, 0, CANVAS - 1).astype(int)]
    # 2. stroke direction: along edges where there are edges, gently wavy elsewhere
    gy, gx = np.gradient(_blur(a.mean(2), 2))
    jxx, jyy, jxy = (_blur(v, 7) for v in (gx * gx, gy * gy, gx * gy))
    calm = 2 * (0.35 * swirl)
    weight = 4.0
    angle = 0.5 * np.arctan2(2 * -jxy + weight * np.sin(calm), jyy - jxx + weight * np.cos(calm))
    ux, uy = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    # 3. drag colour along the strokes, then raise bristle ridges
    paint = _follow(a, ux, uy, 5)
    ridges = _follow(grain, ux, uy, 14)
    ridges = (ridges - ridges.mean()) / ridges.std()
    broad = _blur(ridges, 2.2)
    broad /= broad.std()
    height = 0.6 * ridges + 0.9 * broad + paint.mean(2) / 90
    hy, hx = np.gradient(height)
    light = np.clip(1 + 0.20 * (hx + hy) + 0.035 * broad + 0.008 * weave, 0.75, 1.25)
    out = paint * light[..., None] + 14 * np.clip(hx + hy - 0.7, 0, 1)[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


TEXTURES = {"none": lambda im: im, "oil": oil_texture}


def coverage(img: Image.Image) -> float:
    """Share of pixels that differ clearly from the most common colour. 0 = blank."""
    a = np.asarray(img.resize((128, 128)), dtype=np.int32)
    coarse = a // 16
    keys = coarse[..., 0] * 256 + coarse[..., 1] * 16 + coarse[..., 2]
    values, counts = np.unique(keys, return_counts=True)
    mode = a[keys == values[counts.argmax()]].mean(0)
    return float((np.sqrt(((a - mode) ** 2).sum(-1)) > 32).mean())


def render(gated: GateResult, texture: str) -> tuple[Image.Image, Image.Image, float]:
    """Return (display image, flat image, coverage of the flat image).

    Score only the flat image. The texture makes any drawing look painted, so
    scoring it would reward the renderer instead of the model.
    """
    flat = rasterize(gated)
    return TEXTURES[texture](flat), flat, coverage(flat)
