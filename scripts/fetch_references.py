"""Download reference paintings.

Two steps, because museum keyword search returns wrong images (for example
"Virgin and Child in a Landscape") and a person must look at every one:

  python scripts/fetch_references.py candidates   # search -> data/candidates/ (not in git)
  python scripts/fetch_references.py build        # curation.json -> data/references/

Source: Cleveland Museum of Art Open Access API. Only records whose
share_license_status is CC0 are kept.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "data" / "candidates" / "oil_landscape"
REFS = ROOT / "data" / "references" / "oil_landscape"
CURATION = ROOT / "data" / "curation" / "oil_landscape.json"
API = "https://openaccess-api.clevelandart.org/api/artworks/"
QUERIES = ["landscape", "river", "sea", "mountain", "tree", "sunset", "forest",
           "field", "coast", "lake", "valley", "waterfall", "winter", "meadow"]
UA = {"User-Agent": "generic-client/1.0"}


def get(url: str) -> bytes:
    err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=UA)
            return urllib.request.urlopen(req, timeout=60).read()
        except (urllib.error.URLError, TimeoutError) as e:
            err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed: {url}: {err}")


def search() -> dict[int, dict]:
    found: dict[int, dict] = {}
    for q in QUERIES:
        skip = 0
        while True:
            params = {"q": q, "type": "Painting", "cc0": 1, "has_image": 1,
                      "technique": "oil", "limit": 100, "skip": skip}
            page = json.loads(get(API + "?" + urllib.parse.urlencode(params)))
            for art in page["data"]:
                if art.get("share_license_status") != "CC0":
                    continue
                web = (art.get("images") or {}).get("web") or {}
                if web.get("url"):
                    found[art["id"]] = {
                        "id": art["id"], "title": art["title"],
                        "artist": "; ".join(c["description"] for c in art.get("creators") or []),
                        "date": art.get("creation_date") or "",
                        "technique": art.get("technique") or "",
                        "license": art["share_license_status"],
                        "source_url": art["url"], "image_url": web["url"],
                        "queries": found.get(art["id"], {}).get("queries", []) + [q],
                    }
            skip += 100
            if skip >= page["info"]["total"]:
                break
    return found


def candidates() -> None:
    CAND.mkdir(parents=True, exist_ok=True)
    found = search()
    (CAND / "candidates.json").write_text(json.dumps(list(found.values()), indent=1))
    failed = 0
    for art in found.values():
        out = CAND / f"{art['id']}.jpg"
        if out.exists():
            continue
        try:
            out.write_bytes(get(art["image_url"]))
        except RuntimeError as e:
            failed += 1
            print(e)
        time.sleep(0.15)
    print(f"{len(found)} candidates, {failed} failed downloads, in {CAND}")


def build() -> None:
    cur = json.loads(CURATION.read_text())
    arts = {a["id"]: a for a in json.loads((CAND / "candidates.json").read_text())}
    rows = []
    for split in ("train", "heldout"):
        folder = REFS / split
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.jpg"):
            old.unlink()
        for art_id in cur[split]:
            art = arts[art_id]
            img = Image.open(CAND / f"{art_id}.jpg").convert("RGB")
            img.thumbnail((640, 640))  # keeps the git repository small
            img.save(folder / f"{art_id}.jpg", quality=90)
            rows.append({"file": f"{split}/{art_id}.jpg", "split": split,
                         **{k: art[k] for k in ("title", "artist", "date", "technique",
                                                "license", "source_url", "image_url")}})
    with open(REFS / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} references in {REFS}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=["candidates", "build"])
    {"candidates": candidates, "build": build}[ap.parse_args().step]()
