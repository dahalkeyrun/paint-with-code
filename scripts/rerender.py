"""Redraw the saved pictures of runs with the current display texture.

  python scripts/rerender.py RUN [RUN ...]
Uses the stored code. Scores and samples.jsonl are not touched, because scoring
uses the flat picture. Redraw every run together so methods stay comparable.
"""
from __future__ import annotations

import argparse

from paintcode.config import load_domain
from paintcode.gate import check
from paintcode.render import render
from paintcode.store import load_meta, load_samples, run_dir

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("runs", nargs="+")
for name in ap.parse_args().runs:
    texture = load_domain(load_meta(name)["domain"]).texture
    (run_dir(name) / "images").mkdir(exist_ok=True)  # git has only the code of some runs
    n = 0
    for s in load_samples(name):
        if s["image"]:
            render(check(s["reply"]), texture)[0].save(run_dir(name) / "images" / s["image"])
            n += 1
    print(f"{name}: {n} pictures redrawn")
