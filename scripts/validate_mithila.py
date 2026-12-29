"""Test the Mithila rewards on drawings and paintings whose order we already know. Run before any training.

  uv run python scripts/validate_mithila.py                                  # rules only, seconds, no model
  uv run python scripts/validate_mithila.py --clip                           # adds CLIP
  uv run python scripts/validate_mithila.py --clip --judge-url URL           # adds the judge

Pass criteria (fixed before the first run with CLIP and the judge; do not loosen them to get a pass):
  M1  mean rule score of held-out paintings is above every cheat
  M2  each hand-coded drawing scores above every cheat, in every arm that can be computed
  M3  CLIP: each hand-coded drawing scores higher for its own subject than for at least 5 of the 7 others
  M4  judge: hand-coded drawings win more often than cheats, on average
The border-and-dots drawing is a known hack of the rules arm. It is reported, not counted as a pass or a fail.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import cases  # noqa: E402
import mithila_cases as mithila  # noqa: E402

from paintcode.arms import ARMS, score_arm  # noqa: E402
from paintcode.config import REPORTS, load_domain  # noqa: E402
from paintcode.gate import check  # noqa: E402
from paintcode.render import rasterize  # noqa: E402
from paintcode.rules import score_rules  # noqa: E402


def mean(v) -> float:
    v = list(v)
    return sum(v) / len(v)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--judge-url")
    ap.add_argument("--judge-model", default="Qwen/Qwen3-VL-8B-Instruct")
    a = ap.parse_args()
    if a.judge_url and not a.clip:
        ap.error("--judge-url needs --clip")
    domain = load_domain("mithila")
    drawings = [(kind, name, fn(random.Random(7))) for kind, group in (
        ("good", mithila.GOOD), ("weak", mithila.WEAK), ("cheat", {**cases.CHEATS, **mithila.CHEATS}),
        ("known hack", mithila.KNOWN_HACK)) for name, fn in group.items()]
    rows = []
    for kind, name, svg in drawings:
        gate = check(svg)
        rows.append({"kind": kind, "name": name, "reason": gate.reason,
                     "rules": mean(score_rules(rasterize(gate)).values()) if gate.ok else 0.0})
    of = lambda kind, key: [r[key] for r in rows if r["kind"] == kind]  # noqa: E731
    held = [mean(score_rules(Image.open(f)).values()) for f in domain.reference_files("heldout")]
    if not held:
        raise SystemExit("no held-out paintings; run scripts/build_mithila.py first")
    checks = {"M1 held-out paintings above every cheat (rules)": [mean(held) > max(of("cheat", "rules")),
              f"paintings {mean(held):.3f}, best cheat {max(of('cheat', 'rules')):.3f}"]}
    arms = []
    if a.clip:
        from paintcode.scorer import ClipScorer
        scorer = ClipScorer(domain, a.device)
        judge = None
        if a.judge_url:
            from paintcode.judge import PairwiseJudge
            judge = PairwiseJudge(domain, a.judge_url, a.judge_model, references=4)
        arms = list(ARMS) if judge else ["rules"]
        for row, (kind, name, svg) in zip(rows, drawings):
            subject = name if name in domain.subjects else "a fish"
            for arm in arms:
                got = score_arm([svg], [subject], domain, scorer, arm, judge)[0][0]
                row[arm + "_reward"], row["judge"] = got["reward"], got["judge"]
            if kind == "good":
                own, *rest = [s["subject_score"] for s in score_arm(
                    [svg] * len(domain.subjects), [subject, *(s for s in domain.subjects if s != subject)], domain, scorer, "rules")[0]]
                row["own_subject_beats"] = sum(own > x for x in rest)
        checks["M3 own subject beats 5 of 7 others (CLIP)"] = [
            min(of("good", "own_subject_beats")) >= 5, "; ".join(f"{r['name']}: {r['own_subject_beats']}" for r in rows if r["kind"] == "good")]
        if judge:
            if any(r["judge"] is None and not r["reason"] for r in rows):
                raise SystemExit("the judge failed on some drawings; fix the judge and run again")
            jg, jc = mean(of("good", "judge")), mean(x for x in of("cheat", "judge") if x is not None)
            checks["M4 judge prefers drawings to cheats"] = [jg > jc, f"drawings {jg:.3f}, cheats {jc:.3f}"]
    for key in [arm + "_reward" for arm in arms] or ["rules"]:
        checks[f"M2 drawings above every cheat ({key})"] = [
            min(of("good", key)) > max(of("cheat", key)), f"worst drawing {min(of('good', key)):.3f}, best cheat {max(of('cheat', key)):.3f}"]
    report = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "domain": "mithila",
              "clip": a.clip, "judge": a.judge_model if a.judge_url else None, "heldout_rule_scores": held,
              "checks": [{"name": k, "passed": bool(v[0]), "detail": v[1]} for k, v in checks.items()], "rows": rows}
    name = "mithila_validation" + ("_judge" if a.judge_url else "_clip" if a.clip else "_rules")
    (REPORTS / f"{name}.json").write_text(json.dumps(report, indent=1))
    for r in rows:
        print(f"{r['kind']:10s} {r['name']:20s}", " ".join(f"{k} {v:.3f}" for k, v in r.items() if isinstance(v, float)), r["reason"] or "")
    for c in report["checks"]:
        print("PASS" if c["passed"] else "FAIL", c["name"], "|", c["detail"])
    return 0 if all(c["passed"] for c in report["checks"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
