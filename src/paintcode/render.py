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


@lru_cache(maxsize=1)
def _noise() -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(0)  # fixed: the texture must be identical for every method
    ky = np.fft.fftfreq(CANVAS)[:, None]
    kx = np.fft.fftfreq(CANVAS)[None]

    def smooth(sx: float, sy: float) -> np.ndarray:
        f = np.fft.fft2(rng.random((CANVAS, CANVAS)))
        r = np.fft.ifft2(f * np.exp(-2 * np.pi**2 * ((kx * sx) ** 2 + (ky * sy) ** 2))).real
        return (r - r.mean()) / r.std()

    return smooth(18, 6), smooth(18, 6), smooth(22, 0.9), smooth(5, 5)


def oil_texture(img: Image.Image) -> Image.Image:
    dx, dy, bristle, canvas = _noise()
    a = np.asarray(img, dtype=np.float32)
    y, x = np.mgrid[:CANVAS, :CANVAS]
    warped = a[np.clip(y + 3 * dy, 0, CANVAS - 1).astype(int),
               np.clip(x + 6 * dx, 0, CANVAS - 1).astype(int)]
    gy, gx = np.gradient(bristle * 0.8 + warped.mean(2) / 40)
    light = np.clip(1 + 0.13 * (gy + gx), 0.72, 1.28)
    out = warped * light[..., None] + 4 * canvas[..., None]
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
