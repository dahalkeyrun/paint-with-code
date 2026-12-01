"""The prompt given to the model. Baselines and RL must use the same prompt."""
from __future__ import annotations

import re

from .config import Domain

SYSTEM = """You paint by writing SVG code.
Rules:
- Reply with exactly one <svg> element and nothing else.
- Start with <svg viewBox="0 0 512 512" xmlns="http://www.w3.org/2000/svg">.
- Use only: rect, circle, ellipse, line, polyline, polygon, path, g.
- Use only plain attributes such as fill, stroke, stroke-width, opacity, transform. No style, class, id, text, image, filter, gradient or script.
- Colours must be hex such as #4a7ab0.
- The first shape is a rect that fills the whole canvas.
- Use 20 to 35 shapes. Close the </svg> tag.
{hint}"""


# Version 2 adds one worked example. The example subject (a desert) is never a
# train or held-out subject, and the same example is used for every subject.
EXAMPLE_REQUEST = "Paint a desert with sand dunes."
EXAMPLE_SVG = (
    '<svg viewBox="0 0 512 512" xmlns="http://www.w3.org/2000/svg">'
    '<rect x="0" y="0" width="512" height="512" fill="#f2c98a"/>'
    '<rect x="0" y="0" width="512" height="90" fill="#8fb6d6"/>'
    '<rect x="0" y="80" width="512" height="90" fill="#c9cfc4"/>'
    '<rect x="0" y="160" width="512" height="90" fill="#f0d9a8"/>'
    '<path d="M20,40 q50,-8 110,0" fill="none" stroke="#a9c8df" stroke-width="14"/>'
    '<path d="M190,60 q50,6 110,0" fill="none" stroke="#b9d0de" stroke-width="16"/>'
    '<path d="M340,35 q50,-6 110,0" fill="none" stroke="#9dc0da" stroke-width="14"/>'
    '<path d="M60,120 q50,5 110,0" fill="none" stroke="#d8d4bf" stroke-width="16"/>'
    '<path d="M260,130 q50,-7 110,0" fill="none" stroke="#e2dcc0" stroke-width="18"/>'
    '<circle cx="390" cy="120" r="30" fill="#fff4cf"/>'
    '<path d="M0,300 Q120,210 260,280 T512,240 L512,512 L0,512 Z" fill="#d9a066"/>'
    '<path d="M0,370 Q160,290 320,360 T512,330 L512,512 L0,512 Z" fill="#c4854c"/>'
    '<path d="M0,450 Q200,380 360,440 T512,420 L512,512 L0,512 Z" fill="#a96b3a"/>'
    '<path d="M40,310 q55,-14 120,0" fill="none" stroke="#e6b57a" stroke-width="10"/>'
    '<path d="M210,305 q55,-10 120,0" fill="none" stroke="#cf955c" stroke-width="12"/>'
    '<path d="M370,290 q55,-12 120,0" fill="none" stroke="#e0ab70" stroke-width="10"/>'
    '<path d="M20,395 q55,-12 120,0" fill="none" stroke="#b8783f" stroke-width="12"/>'
    '<path d="M180,385 q55,-14 120,0" fill="none" stroke="#d09258" stroke-width="12"/>'
    '<path d="M350,375 q55,-10 120,0" fill="none" stroke="#b5743d" stroke-width="12"/>'
    '<path d="M60,470 q55,-12 120,0" fill="none" stroke="#8f5a30" stroke-width="14"/>'
    '<path d="M230,465 q55,-10 120,0" fill="none" stroke="#b87a45" stroke-width="14"/>'
    '<path d="M390,455 q55,-12 120,0" fill="none" stroke="#95602f" stroke-width="14"/>'
    '</svg>'
)
EXTRA = """
- Never use defs, linearGradient or any other tag.
- Keep every coordinate between -100 and 612. Never repeat the same shape.
- Fill the whole canvas: sky at the top, land or water below it.
Paint the new subject. Do not copy the shapes of the earlier painting."""

VERSIONS = ("v1", "v2")


def build_messages(domain: Domain, subject: str, version: str = "v1") -> list[dict[str, str]]:
    if version not in VERSIONS:
        raise ValueError(f"version must be one of {VERSIONS}")
    system = SYSTEM.format(hint=domain.style_hint)
    request = {"role": "user", "content": f"Paint {subject}."}
    if version == "v1":
        return [{"role": "system", "content": system}, request]
    return [{"role": "system", "content": system + EXTRA},
            {"role": "user", "content": EXAMPLE_REQUEST},
            {"role": "assistant", "content": EXAMPLE_SVG}, request]


def copied_share(svg: str) -> float:
    """Share of the shapes in a drawing that are identical to shapes of the example."""
    shapes = lambda t: [" ".join(x.split()).replace(" />", "/>") for x in
                        re.findall(r"<(?:rect|circle|ellipse|line|polyline|polygon|path)\b[^>]*>", t)]
    mine, example = shapes(svg), set(shapes(EXAMPLE_SVG))
    return sum(x in example for x in mine) / len(mine) if mine else 0.0
