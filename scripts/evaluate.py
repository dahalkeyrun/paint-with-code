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
    evaluators: dict[str, HeldoutEvaluator] = {}  # load the model once per domain
    for name in ap.parse_args().runs:
        domain = load_meta(name)["domain"]
        if domain not in evaluators:
            evaluators[domain] = HeldoutEvaluator(load_domain(domain))
        samples = load_samples(name)
        todo = []
        for s in samples:
            g = check(s["reply"])
            s["heldout_dino"] = None
            if s["valid"] and g.ok:
                todo.append((s, rasterize(g)))
        for i in range(0, len(todo), 16):
            part = todo[i:i + 16]
            for (s, _), v in zip(part, evaluators[domain].score([im for _, im in part]), strict=True):
                s["heldout_dino"] = v
        tmp = run_dir(name) / "samples.jsonl.tmp"
        tmp.write_text("".join(json.dumps(s) + "\n" for s in samples))
        tmp.replace(run_dir(name) / "samples.jsonl")
        print(name, summarize(samples))


if __name__ == "__main__":
    main()
