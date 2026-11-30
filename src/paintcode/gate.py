"""Safety and validity gate.

Model output is untrusted. Nothing reaches the renderer unless it passes here.
The output is rebuilt from an allowlist, so unknown tags and attributes are
rejected rather than silently ignored.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from xml.etree.ElementTree import Element, ParseError, SubElement, tostring

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

from .config import CANVAS

SVG_NS = "http://www.w3.org/2000/svg"
MAX_CHARS = 30_000
MAX_SHAPES = 400
MIN_SHAPES = 5
MAX_DEPTH = 6
MAX_ABS = 5_000
MAX_VALUE_CHARS = 2_000
SHAPES = {"rect", "circle", "ellipse", "line", "polyline", "polygon", "path"}
GEOMETRY = {
    "rect": {"x", "y", "width", "height", "rx", "ry"},
    "circle": {"cx", "cy", "r"},
    "ellipse": {"cx", "cy", "rx", "ry"},
    "line": {"x1", "y1", "x2", "y2"},
    "polyline": {"points"},
    "polygon": {"points"},
    "path": {"d"},
    "g": set(),
}
PAINT = {"fill", "stroke"}
NUMERIC = {"stroke-width", "opacity", "fill-opacity", "stroke-opacity", "stroke-miterlimit"}
KEYWORD = {
    "stroke-linecap": {"butt", "round", "square"},
    "stroke-linejoin": {"miter", "round", "bevel"},
    "fill-rule": {"nonzero", "evenodd"},
}
COMMON = PAINT | NUMERIC | set(KEYWORD) | {"transform"}
NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d{1,2})?"
NUM_RE = re.compile(NUM)
LENGTH_RE = re.compile(rf"({NUM})(px|%)?")
COLOR_RE = re.compile(
    r"none|#[0-9a-fA-F]{3}|#[0-9a-fA-F]{6}|[a-zA-Z]{3,24}"
    r"|rgba?\(\s*[\d.]+%?(?:\s*,\s*[\d.]+%?){2,3}\s*\)")
PATH_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz0-9eE+\-., \t\r\n]*")
POINTS_RE = re.compile(r"[0-9eE+\-., \t\r\n]*")
TRANSFORM_RE = re.compile(
    r"(?:\s*(?:translate|rotate|scale|skewX|skewY|matrix)\([0-9eE+\-., \t]*\)\s*,?)*")


@dataclass(frozen=True)
class GateResult:
    ok: bool
    svg: str = ""
    reason: str = ""
    shapes: int = 0


class Rejected(Exception):
    pass


def extract_svg(text: str) -> str:
    """Return the single <svg>...</svg> block in a model reply."""
    blocks = re.findall(r"<svg\b.*?</svg\s*>", text, flags=re.S | re.I)
    if not blocks:
        raise Rejected("truncated svg" if re.search(r"<svg\b", text, re.I) else "no svg found")
    if len(blocks) > 1:
        raise Rejected("more than one svg")
    return blocks[0]


def _local(tag: object) -> str:
    if not isinstance(tag, str):
        raise Rejected("comments or instructions inside svg")
    if tag.startswith("{"):
        ns, name = tag[1:].split("}", 1)
        if ns != SVG_NS:
            raise Rejected("foreign namespace")
        return name
    return tag


def _numbers_ok(value: str) -> None:
    for n in NUM_RE.findall(value):
        f = float(n)
        if not math.isfinite(f) or abs(f) > MAX_ABS:
            raise Rejected("number out of range")


def _check_attr(tag: str, name: str, value: str) -> None:
    if len(value) > MAX_VALUE_CHARS:
        raise Rejected("attribute too long")
    if name in PAINT:
        if not COLOR_RE.fullmatch(value.strip()):
            raise Rejected(f"bad colour in {name}")
        return
    if name in KEYWORD:
        if value.strip() not in KEYWORD[name]:
            raise Rejected(f"bad value in {name}")
        return
    pattern = {"d": PATH_RE, "points": POINTS_RE, "transform": TRANSFORM_RE}.get(name, LENGTH_RE)
    if not pattern.fullmatch(value.strip()):
        raise Rejected(f"bad value in {name}")
    if name == "d" and not value.strip().lower().startswith("m"):
        raise Rejected("path must start with M")
    _numbers_ok(value)


def _copy(src: Element, parent: Element, depth: int) -> int:
    if depth > MAX_DEPTH:
        raise Rejected("nested too deep")
    tag = _local(src.tag)
    if tag not in GEOMETRY:
        raise Rejected(f"tag not allowed: {tag[:30]}")
    if (src.text and src.text.strip()) or (src.tail and src.tail.strip()):
        raise Rejected("text not allowed")
    if tag != "g" and len(src):
        raise Rejected("shape has children")
    out = SubElement(parent, tag)
    for name, value in src.attrib.items():
        if name not in COMMON | GEOMETRY[tag]:
            raise Rejected(f"attribute not allowed: {name[:30]}")
        _check_attr(tag, name, value)
        out.set(name, value.strip())
    count = 1 if tag in SHAPES else 0
    for child in src:
        count += _copy(child, out, depth + 1)
    return count


def check(text: str) -> GateResult:
    """Validate raw model output. Never raises for bad input."""
    try:
        if len(text) > MAX_CHARS:
            raise Rejected("too long")
        root = fromstring(extract_svg(text))
        if _local(root.tag) != "svg":
            raise Rejected("root is not svg")
        if root.text and root.text.strip():
            raise Rejected("text not allowed")
        for name, value in root.attrib.items():
            if name not in {"viewBox", "width", "height", "version", "fill", "stroke"}:
                raise Rejected(f"attribute not allowed: {name[:30]}")
            if name in PAINT:
                _check_attr("svg", name, value)
        # Coordinates must be in the fixed canvas, or the drawing would be misplaced.
        if "viewBox" in root.attrib:
            vb = root.attrib["viewBox"].replace(",", " ").split()
            if [float(v) for v in vb] != [0, 0, CANVAS, CANVAS]:
                raise Rejected("viewBox must be 0 0 512 512")
        else:
            for side in ("width", "height"):
                if root.attrib.get(side, "").removesuffix("px").strip() != str(CANVAS):
                    raise Rejected("missing viewBox 0 0 512 512")
        out = Element("svg", {"xmlns": SVG_NS, "viewBox": f"0 0 {CANVAS} {CANVAS}",
                              "width": str(CANVAS), "height": str(CANVAS)})
        for name in PAINT & set(root.attrib):
            out.set(name, root.attrib[name].strip())
        shapes = sum(_copy(child, out, 1) for child in root)
        if shapes < MIN_SHAPES:
            raise Rejected(f"fewer than {MIN_SHAPES} shapes")
        if shapes > MAX_SHAPES:
            raise Rejected(f"more than {MAX_SHAPES} shapes")
        return GateResult(True, tostring(out, encoding="unicode"), "", shapes)
    except Rejected as e:
        return GateResult(False, reason=str(e))
    except (ParseError, DefusedXmlException, ValueError, RecursionError):
        return GateResult(False, reason="not valid xml")
