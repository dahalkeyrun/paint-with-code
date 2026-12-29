"""Keep the highest-reward sample per group of N from an existing base run.

  python scripts/best_of_n.py --source base-15b --run bo8-15b --n 8

Groups are consecutive samples of one subject. The gain in reward is partly
automatic, because samples are picked by that reward. Compare methods with the
held-out score and blind human ratings.
"""
from __future__ import annotations

import argparse
from itertools import groupby

from PIL import Image

from paintcode.arms import ARMS, combine
from paintcode.store import append, create_run, load_meta, load_samples, run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--arm", choices=sorted(ARMS), help="pick by this Mithila reward")
    a = ap.parse_args()
    meta = load_meta(a.source)
    if meta["method"] not in ("base", "smoke"):
        ap.error("the source must be a base run")
    best = []
    for _, group in groupby(load_samples(a.source), key=lambda s: s["subject"]):
        g = [{**s, "reward": combine(s, a.arm), "arm": a.arm} for s in group] if a.arm else list(group)
        for i in range(0, len(g) - len(g) % a.n, a.n):  # drop incomplete groups
            best.append(max(g[i:i + a.n], key=lambda s: -1.0 if s["reward"] is None else s["reward"]))
    if not best:
        ap.error("no complete group of N samples in the source run")
    create_run(a.run, "best_of_n", meta["domain"], meta["model"], source=a.source, n=a.n, trained_arm=a.arm)
    for s in best:
        img = Image.open(run_dir(a.source) / "images" / s["image"]) if s["image"] else None
        row = {k: v for k, v in s.items() if k not in ("id", "image", "reply", "step", "heldout_dino")}
        append(a.run, [row], [img], [s["reply"]])
    print(f"kept {len(best)} samples in {a.run}")


if __name__ == "__main__":
    main()
