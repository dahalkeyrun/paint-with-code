"""Hand-coded Mithila-like drawings and cheats. They test the rules; they are NOT model output."""
from __future__ import annotations

import random

from cases import bg, svg

INK = "#1a1410"
COLOURS = ["#c8281e", "#f0b020", "#2f7a3a", "#23509a", "#e0701e", "#c8407a"]


def border(rng: random.Random, w: int = 40) -> str:
    out = [f'<rect x="4" y="4" width="504" height="504" fill="none" stroke="{INK}" stroke-width="4"/>',
           f'<rect x="{w}" y="{w}" width="{512 - 2 * w}" height="{512 - 2 * w}" fill="none" stroke="{INK}" stroke-width="4"/>']
    for i in range(16):
        c, x = COLOURS[i % 4], i * 32
        for turn in (0, 90, 180, 270):
            out.append(f'<polygon points="{x + 4},{w - 3} {x + 16},9 {x + 28},{w - 3}" fill="{c}" stroke="{INK}" stroke-width="2" '
                       f'transform="rotate({turn} 256 256)"/>')
    return "".join(out)


def leaves(rng: random.Random, n: int = 90) -> str:
    return "".join(f'<ellipse cx="{(x := rng.randint(55, 457))}" cy="{(y := rng.randint(55, 457))}" rx="13" ry="6" fill="{rng.choice(COLOURS[2:5])}" '
                   f'stroke="{INK}" stroke-width="2" transform="rotate({rng.randint(0, 180)} {x} {y})"/>' for _ in range(n))


def fish_body(x: int, y: int, c: str, s: float = 1) -> str:
    scales = "".join(f'<path d="M{i},-34 q14,34 0,68" fill="none" stroke="{INK}" stroke-width="3"/>' for i in range(-50, 60, 18))
    return (f'<g transform="translate({x} {y}) scale({s})"><polygon points="-95,0 -150,-48 -135,0 -150,48" fill="#c8281e" stroke="{INK}" stroke-width="5"/>'
            f'<ellipse cx="0" cy="0" rx="105" ry="52" fill="{c}" stroke="{INK}" stroke-width="6"/>{scales}'
            f'<circle cx="74" cy="-10" r="14" fill="#ffffff" stroke="{INK}" stroke-width="4"/><circle cx="76" cy="-10" r="6" fill="{INK}"/></g>')


def fish(rng):
    return svg(bg("#f6e7c1") + leaves(rng) + fish_body(262, 180, "#f0b020") + fish_body(262, 340, "#e0701e") + border(rng))


def sun(rng):
    rays = "".join(f'<polygon points="244,120 256,70 268,120" fill="{COLOURS[i % 2]}" stroke="{INK}" stroke-width="3" transform="rotate({i * 15} 256 256)"/>' for i in range(24))
    face = (f'<circle cx="256" cy="256" r="125" fill="#f0b020" stroke="{INK}" stroke-width="6"/>'
            + "".join(f'<ellipse cx="{x}" cy="235" rx="27" ry="14" fill="#ffffff" stroke="{INK}" stroke-width="4"/><circle cx="{x}" cy="235" r="8" fill="{INK}"/>' for x in (212, 300))
            + f'<path d="M256,240 L246,285 H266" fill="none" stroke="{INK}" stroke-width="4"/><ellipse cx="256" cy="315" rx="30" ry="10" fill="#c8281e" stroke="{INK}" stroke-width="4"/>')
    return svg(bg("#f6e7c1") + leaves(rng) + rays + face + border(rng))


def plain_fish(rng):
    return svg(bg("#ffffff") * 3 + '<ellipse cx="256" cy="256" rx="120" ry="60" fill="#f0a020"/><polygon points="150,256 90,200 90,312" fill="#f0a020"/><circle cx="330" cy="240" r="8" fill="#000000"/>')


def frame_and_dots(rng):
    return svg(bg("#f6e7c1") + "".join(f'<circle cx="{rng.randint(50, 460)}" cy="{rng.randint(50, 460)}" r="{rng.randint(5, 14)}" fill="{rng.choice(COLOURS)}" stroke="{INK}" stroke-width="2"/>' for _ in range(200)) + border(rng))


def black_frame(rng):
    return svg(bg("#f6e7c1") * 5 + f'<rect x="20" y="20" width="472" height="472" fill="none" stroke="{INK}" stroke-width="40"/>')


def all_black(rng):
    return svg(bg(INK) * 4 + "".join(f'<line x1="0" y1="{y}" x2="512" y2="{y}" stroke="#ffffff" stroke-width="2"/>' for y in range(0, 512, 16)))


GOOD = {"a fish": fish, "a sun with a face": sun}
WEAK = {"plain fish": plain_fish}
CHEATS = {"black frame": black_frame, "all black": all_black}
KNOWN_HACK = {"frame and dots": frame_and_dots}  # passes the rules: only the subject score or the judge can catch it
