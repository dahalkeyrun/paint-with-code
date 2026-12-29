"""Build the Mithila reference set from data/curation/mithila.csv, the one table of labels and credits.

  uv run python scripts/build_mithila.py             # use the originals in data/candidates/mithila/originals
  uv run python scripts/build_mithila.py --download  # fetch missing originals first, slowly

Writes data/references/mithila/{train,heldout}/<id>.jpg, manifest.csv and research/images/CREDITS.md.
`corners` holds the painting's corners as fractions of width and height: top-left, bottom-left, bottom-right, top-right.
"""
from __future__ import annotations

import argparse
import csv
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "data" / "curation" / "mithila.csv"
ORIGINALS = ROOT / "data" / "candidates" / "mithila" / "originals"
OUT = ROOT / "data" / "references" / "mithila"
MAX_SIDE = 1024
MANIFEST = ["file", "split", "title", "artist", "date", "technique", "license", "source_url", "image_url"]


def load_table(path: Path = TABLE) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(set)
    for r in rows:
        if r["decision"] != "keep":
            continue
        if r["split"] not in ("train", "heldout"):
            raise ValueError(f"{r['id']}: split must be train or heldout")
        for k in ("artist", "license", "source_url", "group"):
            if not r[k]:
                raise ValueError(f"{r['id']}: {k} is empty; write 'unknown' for an unknown artist")
        groups[r["group"]].add(r["split"])
    if mixed := [g for g, s in groups.items() if len(s) > 1]:
        raise ValueError(f"the same artist or collection is in both splits: {mixed}")
    return rows


def download(url: str, to: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "mithila-reference-set/1.0"})
    for _ in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                to.write_bytes(r.read())
            time.sleep(4)
            return
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(min(90, int(e.headers.get("Retry-After") or 30)))
    raise RuntimeError(f"rate limited: {url}")


def straighten(raw: Image.Image, corners: str) -> Image.Image:
    img = raw.convert("RGB")
    if corners:  # corners refer to the stored pixels, before rotation
        v = [float(x) for x in corners.split()]
        p = [(v[i] * img.width, v[i + 1] * img.height) for i in range(0, 8, 2)]
        dist = lambda a, b: ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5  # noqa: E731
        size = (round((dist(p[0], p[3]) + dist(p[1], p[2])) / 2), round((dist(p[0], p[1]) + dist(p[3], p[2])) / 2))
        img = img.transform(size, Image.Transform.QUAD, [c for xy in p for c in xy], Image.Resampling.BICUBIC)
    img.getexif()[0x0112] = raw.getexif().get(0x0112, 1)
    img = ImageOps.exif_transpose(img)
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return img


def credits(rows: list[dict]) -> str:
    out = ["# Image credits", "", "Made by `scripts/build_mithila.py` from `data/curation/mithila.csv`. Do not edit by hand.", "",
           "Thank you to every artist. \"unknown\" means the source does not name the painter: if you know who painted it, tell us.",
           "A free licence on a photo does not always cover the painting in it; the note says where this is unclear.", "",
           "The pictures are in `data/references/mithila/`. **We changed them:** resized to at most 1024 px, and some cropped or straightened.",
           "Each picture keeps its own licence, listed below; the licence of this project's code does not apply to them.",
           "The CC BY-NC-SA pictures may not be used commercially.",
           "Is this your work and you want it removed or credited differently? Open an issue on this repository and we will do it.", ""]
    for split, name in (("train", "Used in training"), ("heldout", "Held out for evaluation")):
        rs = [r for r in rows if r["decision"] == "keep" and r["split"] == split]
        out += [f"## {name} ({len(rs)})", "", "| ID | Painting | Artist | Origin | Photo or collection | Licence | Note |", "|---|---|---|---|---|---|---|"]
        for r in rs:
            c = {k: v.replace("|", "/") for k, v in r.items()}
            out.append(f"| {c['id']} | [{c['title']}]({r['source_url']}) | {c['artist']} | {c['origin']} | {c['credit']} | [{c['license']}]({r['license_url']}) | {c['rights_note']} |")
        out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    rows = load_table()
    keep = [r for r in rows if r["decision"] == "keep"]
    ORIGINALS.mkdir(parents=True, exist_ok=True)
    if a.download:
        for r in keep:
            if not (ORIGINALS / r["file"]).exists():
                print("fetching", r["id"], flush=True)
                download(r["image_url"], ORIGINALS / r["file"])
    if missing := [r["id"] for r in keep if not (ORIGINALS / r["file"]).exists()]:
        raise SystemExit(f"missing originals: {missing}. Run again with --download")
    for split in ("train", "heldout"):
        (OUT / split).mkdir(parents=True, exist_ok=True)
        wanted = {f"{r['id']}.jpg" for r in keep if r["split"] == split}
        for old in (OUT / split).glob("*.jpg"):
            if old.name not in wanted:
                old.unlink()  # a rebuilt copy; the original stays in ORIGINALS
    for r in keep:
        straighten(Image.open(ORIGINALS / r["file"]), r["corners"]).save(OUT / r["split"] / f"{r['id']}.jpg", quality=92)
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, MANIFEST, extrasaction="ignore")
        w.writeheader()
        w.writerows({**r, "file": f"{r['split']}/{r['id']}.jpg", "technique": "Mithila painting"} for r in keep)
    (ROOT / "research" / "images" / "CREDITS.md").write_text(credits(rows), encoding="utf-8")
    print({s: sum(r["split"] == s for r in keep) for s in ("train", "heldout")}, "pictures")


if __name__ == "__main__":
    main()
