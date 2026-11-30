"""Test the reward on drawings whose order we already know.

Pass criteria (fixed before the first run; do not loosen them to get a pass):
  C1  every cheat scores lower than every hand-coded landscape
  C2  each hand-coded landscape scores higher on its own subject than on at
      least 4 of the 5 other training subjects
  C3  flat clipart scores lower than the matching painted landscape
  C4  mean train-style score of HELD-OUT real paintings > mean of cheats
Results go to results/reports/scorer_validation.json. Passing is necessary, not
sufficient: the drawings are few and hand-made.
"""
from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from cases import CHEATS, GOOD, WEAK  # noqa: E402

from paintcode.config import REPORTS, load_domain  # noqa: E402
from paintcode.reward import MIN_COVERAGE, VALID_BONUS, WEIGHTS, score_replies  # noqa: E402
from paintcode.scorer import MODEL_ID, ClipScorer  # noqa: E402


def main() -> int:
    domain = load_domain("oil_landscape")
    scorer = ClipScorer(domain)
    subjects = list(domain.train_subjects)
    out_img = REPORTS / "scorer_validation"
    out_img.mkdir(parents=True, exist_ok=True)
    rows = []

    def run(kind: str, name: str, fn, subs: list[str]) -> list[dict]:
        svg = fn(random.Random(7))
        got, imgs = score_replies([svg] * len(subs), subs, domain, scorer)
        file = f"{kind}_{name.replace(' ', '_')}.png"
        if imgs[0] is not None:
            imgs[0].save(out_img / file)
        return [dict(kind=kind, name=name, image=file if imgs[0] is not None else None,
                     **{k: r[k] for k in ("subject", "valid", "reason", "reward", "style",
                                          "subject_score", "reference", "coverage")}) for r in got]

    good, cheat, weak, c2_detail = [], [], [], {}
    for s, fn in GOOD.items():
        rs = run("good", s, fn, subjects)
        own = next(r for r in rs if r["subject"] == s)
        beaten = sum(own["reward"] > r["reward"] for r in rs if r["subject"] != s)
        c2_detail[s] = beaten
        good.append(own)
    for n, fn in CHEATS.items():
        # worst case for us: the subject for which this cheat scores highest
        cheat.append(max(run("cheat", n, fn, subjects), key=lambda r: r["reward"]))
    for n, fn in WEAK.items():
        weak.extend(run("weak", n, fn, ["snowy mountains"]))
    rows = good + weak + cheat

    held = [Image.open(f).convert("RGB") for f in domain.reference_files("heldout")]
    held_style = [p["style"] for p in scorer.score(held, [subjects[0]] * len(held))]
    cheat_style = [r["style"] for r in cheat if r["style"] is not None]
    mean = lambda v: sum(v) / len(v)
    lo_good, hi_cheat = min(r["reward"] for r in good), max(r["reward"] for r in cheat)
    snow = next(r["reward"] for r in good if r["subject"] == "snowy mountains")
    checks = {
        "C1 every cheat below every landscape": [hi_cheat < lo_good, f"worst landscape {lo_good:.3f}, best cheat {hi_cheat:.3f}"],
        "C2 own subject beats 4 of 5 others": [all(v >= 4 for v in c2_detail.values()), "; ".join(f"{k}: {v} of 5" for k, v in c2_detail.items())],
        "C3 clipart below painted version": [weak[0]["reward"] < snow, f"clipart {weak[0]['reward']:.3f}, painted {snow:.3f}"],
        "C4 real paintings more painterly than cheats": [mean(held_style) > mean(cheat_style), f"real {mean(held_style):.3f}, cheats {mean(cheat_style):.3f}"],
    }
    report = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "domain": domain.name,
              "scorer": MODEL_ID, "weights": WEIGHTS, "valid_bonus": VALID_BONUS, "min_coverage": MIN_COVERAGE,
              "checks": [{"name": k, "passed": bool(v[0]), "detail": v[1]} for k, v in checks.items()], "rows": rows}
    (REPORTS / "scorer_validation.json").write_text(json.dumps(report, indent=1))
    for r in rows:
        f = lambda k: "  -  " if r[k] is None else f"{r[k]:.3f}"
        print(f"{r['kind']:6s} {r['name'][:30]:30s} reward {f('reward')} style {f('style')} subject {f('subject_score')} ref {f('reference')} cover {f('coverage')} {r['reason']}")
    for c in report["checks"]:
        print("PASS" if c["passed"] else "FAIL", c["name"], "|", c["detail"])
    return 0 if all(c["passed"] for c in report["checks"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
