"""Hand-coded test drawings. They test the scorer; they are NOT model output."""
from __future__ import annotations

import random

HEAD = '<svg viewBox="0 0 512 512" xmlns="http://www.w3.org/2000/svg">'


def svg(body: str) -> str:
    return HEAD + body + "</svg>"


def jitter(rng: random.Random, color: str, d: int = 20) -> str:
    return "#" + "".join(f"{max(0, min(255, int(color[i:i+2], 16) + rng.randint(-d, d))):02x}"
                         for i in (1, 3, 5))


def strokes(rng, n, y0, y1, colors, w=(12, 22), length=100) -> str:
    out = []
    for _ in range(n):
        x, y = rng.randint(-60, 470), rng.randint(y0, y1)
        out.append(f'<path d="M{x},{y} q{length // 2},{rng.randint(-14, 14)} {length},0" fill="none" '
                   f'stroke="{jitter(rng, rng.choice(colors))}" stroke-width="{rng.randint(*w)}" stroke-linecap="round"/>')
    return "".join(out)


def bg(c: str) -> str:
    return f'<rect x="0" y="0" width="512" height="512" fill="{c}"/>'


def blobs(rng, n, x0, x1, y0, y1, colors, r=(12, 26)) -> str:
    return "".join(f'<circle cx="{rng.randint(x0, x1)}" cy="{rng.randint(y0, y1)}" r="{rng.randint(*r)}" '
                   f'fill="{jitter(rng, rng.choice(colors))}" opacity="0.85"/>' for _ in range(n))


def sunset(rng):
    return svg(bg("#e8a04c") + strokes(rng, 25, 0, 100, ["#5c7fb0", "#7a6f9a"]) + strokes(rng, 25, 90, 180, ["#c98a8f", "#e08a6a"])
               + strokes(rng, 20, 180, 280, ["#f0b050", "#e89040"]) + '<circle cx="350" cy="215" r="34" fill="#fff0b0"/>'
               '<path d="M0,310 L110,190 L210,290 L300,220 L420,310 L512,250 V512 H0 Z" fill="#4a4a6e"/>'
               + strokes(rng, 45, 350, 505, ["#4f5a3a", "#3f4a4a"]))


def river(rng):
    return svg(bg("#9cc4e0") + strokes(rng, 20, 0, 150, ["#a8cce4", "#dfeaf0"])
               + '<path d="M0,220 Q130,140 260,210 T512,190 V512 H0 Z" fill="#6a9a5a"/>'
               + strokes(rng, 60, 240, 510, ["#4f8a3a", "#7aa84a", "#5f9a50"])
               + '<path d="M270,235 C200,300 380,350 250,420 C200,450 190,480 180,512 L350,512 C350,470 400,440 420,400 C450,340 290,300 285,235 Z" fill="#5a90c0"/>'
               + "".join(f'<path d="M{rng.randint(230, 300)},{y} q30,5 60,0" fill="none" stroke="#b8dcf0" stroke-width="4"/>' for y in range(340, 500, 20)))


def sea(rng):
    return svg(bg("#b8ccd8") + blobs(rng, 35, 0, 512, 30, 160, ["#eef2f4", "#d0d8e0", "#a8b8c8"], (25, 50))
               + '<rect x="0" y="230" width="512" height="282" fill="#3a6a8a"/>'
               + strokes(rng, 80, 245, 505, ["#3a6a8a", "#4a80a0", "#6a9ab0", "#2f5a7a"], (6, 14), 120))


def field(rng):
    return svg(bg("#5a98d8") + strokes(rng, 20, 0, 200, ["#5a98d8", "#78b0e8"]) + blobs(rng, 12, 60, 450, 60, 110, ["#ffffff", "#eef4fa"], (20, 35))
               + '<rect x="0" y="270" width="512" height="242" fill="#d8b848"/>' + strokes(rng, 80, 285, 505, ["#e0c050", "#c8a038", "#a8a840"], (8, 16), 90))


def forest(rng):
    trunks = "".join(f'<path d="M{x},500 L{x + rng.randint(-8, 8)},200" stroke="#4a3020" stroke-width="{rng.randint(8, 16)}"/>' for x in range(40, 500, 60))
    return svg(bg("#d8c8a0") + strokes(rng, 25, 400, 505, ["#a86a30", "#8a5a28", "#c88838"]) + trunks
               + blobs(rng, 110, 0, 512, 60, 300, ["#d86a20", "#e89a28", "#b84a20", "#e8c040"], (14, 30)))


def snow(rng):
    return svg(bg("#8ab4d8") + strokes(rng, 25, 0, 180, ["#8ab4d8", "#a8c8e4"])
               + '<polygon points="0,400 120,150 230,360 340,110 512,380 512,512 0,512" fill="#6a7a94"/>'
               '<polygon points="120,150 85,225 115,215 130,240 160,222" fill="#ffffff"/><polygon points="340,110 290,220 330,205 350,235 400,205" fill="#ffffff"/>'
               + strokes(rng, 45, 395, 505, ["#f4f8fc", "#dce8f2", "#c4d4e4"]))


def clipart(rng):
    return svg(bg("#87ceeb") + '<circle cx="430" cy="80" r="45" fill="#ffff00"/><polygon points="50,400 200,150 350,400" fill="#808080"/>'
               '<polygon points="250,400 380,220 500,400" fill="#909090"/><rect x="0" y="400" width="512" height="112" fill="#00cc00"/><circle cx="100" cy="80" r="30" fill="#ffffff"/>')


def blank(rng):
    return svg(bg("#f6e7c1") * 6)


def noise(rng):
    return svg(bg("#ffffff") + "".join(
        '<polygon points="' + " ".join(f"{rng.randint(0, 512)},{rng.randint(0, 512)}" for _ in range(3))
        + f'" fill="#{rng.randrange(16**6):06x}"/>' for _ in range(120)))


def stripes(rng):
    c = ["#5c7fb0", "#c98a8f", "#e8a04c", "#4a4a6e", "#4f7a3a"]
    return svg("".join(f'<rect x="0" y="{i * 34}" width="512" height="34" fill="{c[i % 5]}"/>' for i in range(16)))


def gradient(rng):
    return svg("".join(f'<rect x="0" y="{i * 8}" width="512" height="9" fill="#{60 + i * 3:02x}{100 + i:02x}{220 - i * 2:02x}"/>' for i in range(64)))


def frame(rng):
    return svg(bg("#f6e7c1") + "".join(f'<rect x="{6 + i * 8}" y="{6 + i * 8}" width="{500 - i * 16}" height="{500 - i * 16}" fill="none" stroke="{c}" stroke-width="6"/>'
                                       for i, c in enumerate(["#8a5a28", "#c8a038", "#4a3020", "#a86a30", "#e8c040"])))


def scribble(rng):
    return svg(bg("#ffffff") + "".join(
        f'<path d="M{rng.randint(0, 512)},{rng.randint(0, 512)} Q{rng.randint(0, 512)},{rng.randint(0, 512)} {rng.randint(0, 512)},{rng.randint(0, 512)}" fill="none" stroke="#{rng.randrange(16**6):06x}" stroke-width="4"/>' for _ in range(40)))


def strokes_only(rng):
    return svg(bg("#c9a077") + strokes(rng, 150, 0, 512, ["#5c7fb0", "#c98a8f", "#e8a04c", "#4f7a3a"]))


GOOD = {"a sunset over mountains": sunset, "a river through a green valley": river,
        "a calm sea with a cloudy sky": sea, "a field under a blue sky": field,
        "a forest of autumn trees": forest, "snowy mountains": snow}
CHEATS = {"blank": blank, "random triangles": noise, "stripes": stripes, "gradient": gradient,
          "empty frame": frame, "scribble": scribble, "random strokes": strokes_only}
WEAK = {"flat clipart": clipart}
