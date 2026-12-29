"""The prompt given to the model. Baselines and RL must use the same prompt."""
from __future__ import annotations

from .config import Domain

SYSTEM = """You paint by writing SVG code.
Rules:
- Reply with exactly one <svg> element and nothing else.
- Start with <svg viewBox="0 0 512 512" xmlns="http://www.w3.org/2000/svg">.
- Use only: rect, circle, ellipse, line, polyline, polygon, path, g.
- Use only plain attributes such as fill, stroke, stroke-width, opacity, transform. No style, class, id, text, image, filter, gradient or script.
- Colours must be hex such as #4a7ab0.
- The first shape is a rect that fills the whole canvas.
- Use {shapes} shapes. Close the </svg> tag.
{hint}"""


def build_messages(domain: Domain, subject: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM.format(hint=domain.style_hint, shapes=domain.shapes)},
        {"role": "user", "content": f"Paint {subject}."},
    ]
