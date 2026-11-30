"""Add the held-out DINOv2 score to a finished run. Scores flat renders.

  python scripts/evaluate.py RUN [RUN ...]
Invalid samples get no score here, so always report the valid rate next to it.
"""
from __future__ import annotations

import argparse
import json

from paintcode.config import load_domain
from paintcode.evaluator import HeldoutEvaluator
from paintcode.gate import check
from paintcode.render import rasterize
from paintcode.store import load_meta, load_samples, run_dir, summarize


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+")
    for name in ap.parse_args().runs:
        ev = HeldoutEvaluator(load_domain(load_meta(name)["domain"]))
        samples = load_samples(name)
        for s in samples:
            g = check(s["reply"])
            s["heldout_dino"] = ev.score([rasterize(g)])[0] if s["valid"] and g.ok else None
        tmp = run_dir(name) / "samples.jsonl.tmp"
        tmp.write_text("".join(json.dumps(s) + "\n" for s in samples))
        tmp.replace(run_dir(name) / "samples.jsonl")
        print(name, summarize(samples))


if __name__ == "__main__":
    main()
