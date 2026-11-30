"""Repeat C1 and C3 on drawings from seeds that were not used to choose the scorer,
and check whether the held-out evaluator (DINOv2) ranks them sensibly."""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from cases import CHEATS, GOOD, WEAK  # noqa: E402

from paintcode.config import REPORTS, load_domain  # noqa: E402
from paintcode.evaluator import HeldoutEvaluator  # noqa: E402
from paintcode.gate import check  # noqa: E402
from paintcode.render import render  # noqa: E402
from paintcode.reward import score_replies  # noqa: E402
from paintcode.scorer import ClipScorer  # noqa: E402

domain = load_domain("oil_landscape")
scorer, ev = ClipScorer(domain), HeldoutEvaluator(domain)
out = {"seeds": [], "evaluator": {}}
dino = {"good": [], "cheat": [], "weak": []}
for seed in (1, 2, 3):
    flat = lambda fn: render(check(fn(random.Random(seed))), "none")[1]
    good = {s: score_replies([fn(random.Random(seed))], [s], domain, scorer)[0][0]["reward"] for s, fn in GOOD.items()}
    cheat = {n: max(r["reward"] for r in score_replies([fn(random.Random(seed))] * 6, list(domain.train_subjects), domain, scorer)[0])
             for n, fn in CHEATS.items()}
    clip = score_replies([WEAK["flat clipart"](random.Random(seed))], ["snowy mountains"], domain, scorer)[0][0]["reward"]
    for kind, d in (("good", GOOD), ("cheat", CHEATS), ("weak", WEAK)):
        dino[kind] += ev.score([flat(fn) for fn in d.values()])
    r = {"seed": seed, "worst_landscape": min(good.values()), "best_cheat": max(cheat.values()),
         "C1": min(good.values()) > max(cheat.values()), "C3": clip < good["snowy mountains"],
         "clipart": clip, "snow": good["snowy mountains"]}
    out["seeds"].append(r)
    print(r)
real = ev.score([Image.open(f).convert("RGB") for f in domain.reference_files("train")])
m = lambda v: sum(v) / len(v)
out["evaluator"] = {"real_train_paintings": m(real), **{k: m(v) for k, v in dino.items()},
                    "share_of_good_above_mean_cheat": m([g > m(dino["cheat"]) for g in dino["good"]])}
print(out["evaluator"])
im = [Image.new("RGB", (512, 512))] * 8
t = time.time(); scorer.embed_images(im); out["scorer_ms_per_image_cpu"] = (time.time() - t) / 8 * 1000
print("scorer ms/img", out["scorer_ms_per_image_cpu"])
(REPORTS / "scorer_seed_check.json").write_text(json.dumps(out, indent=1))
