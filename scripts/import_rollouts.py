"""Copy training samples from outputs/<run>/rollouts into the web app.

  python scripts/import_rollouts.py --source outputs/grpo-1 --run grpo-1-rollouts

They show learning over time. They are NOT evaluation results: use generate.py
on the final adapter for those. They are left out of Compare and Rate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from paintcode.store import append, create_run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--run", required=True)
    ap.add_argument("--every", type=int, default=1, help="keep every Nth step")
    a = ap.parse_args()
    folder = a.source / "rollouts"
    recs = [json.loads(line) for line in open(folder / "samples.jsonl")]
    args = a.source / "args.json"  # missing if training was cut off
    info = json.loads(args.read_text()) if args.exists() else {}
    create_run(a.run, "rollout", info.get("domain", "oil_landscape"), info.get("model", "unknown"),
               notes="Samples saved during training. Not evaluation results.", source=str(a.source))
    kept = 0
    for r in recs:
        if r["step"] % a.every:
            continue
        image = r.pop("image")
        img = Image.open(folder / Path(image).name) if image else None
        step, reply = r.pop("step"), r.pop("reply")
        append(a.run, [r], [img], [reply], step)
        kept += 1
    print(f"imported {kept} samples into {a.run}")


if __name__ == "__main__":
    main()
