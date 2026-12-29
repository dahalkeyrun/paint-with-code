"""Mithila rules, judge, reward arms and image table. No model is loaded."""
import csv
import random
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_mithila  # noqa: E402
import cases  # noqa: E402
import mithila_cases as cases_m  # noqa: E402

from paintcode import arms, judge  # noqa: E402
from paintcode.config import load_domain  # noqa: E402
from paintcode.gate import check  # noqa: E402
from paintcode.prompts import build_messages  # noqa: E402
from paintcode.render import rasterize  # noqa: E402
from paintcode.rules import NAMES, score_rules  # noqa: E402

D = load_domain("mithila")
FISH = cases_m.fish(random.Random(1))


class FakeScorer:
    def score(self, images, subjects):
        return [{"style": 0.5, "subject": 0.5, "reference": 0.5} for _ in images]


class FakeJudge:
    def __init__(self, answer=0.5):
        self.answer, self.seeds = answer, []

    def score(self, images, subjects, seed=0):
        self.seeds.append(seed)
        return [self.answer] * len(images)


def rules_of(svg):
    g = check(svg)
    assert g.ok, g.reason
    r = score_rules(rasterize(g))
    assert set(r) == set(NAMES) and all(0 <= v <= 1 for v in r.values())
    return sum(r.values()) / 4


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rules_rank_drawings_above_every_cheat(seed):
    good = min(rules_of(f(random.Random(seed))) for f in cases_m.GOOD.values())
    bad = max(rules_of(f(random.Random(seed))) for f in {**cases.CHEATS, **cases_m.CHEATS, **cases_m.WEAK}.values())
    assert good > bad + 0.2


def test_border_needs_all_four_sides():
    g = check(FISH)
    img = rasterize(g)
    assert score_rules(img)["border"] > 0.9
    ImageDraw.Draw(img).rectangle((0, 0, 512, 60), fill="#f6e7c1")
    assert score_rules(img)["border"] < 0.3


def test_solid_picture_scores_zero():
    for c in ("white", "black", "#c8281e"):
        r = score_rules(Image.new("RGB", (512, 512), c))
        assert r["border"] == r["outline"] == r["filled"] == 0 and r["colours"] <= 0.25  # one strong colour of four


def test_known_hack_is_still_known():
    """If this fails the rules changed: update the text that says rules alone can be cheated."""
    assert rules_of(cases_m.frame_and_dots(random.Random(3))) > 0.9


def test_arm_weights():
    for wj, wr in arms.ARMS.values():
        assert abs(wj + wr + arms.VALID + arms.SHAPES + arms.SUBJECT - 1) < 1e-9


@pytest.mark.parametrize("arm", list(arms.ARMS))
def test_invalid_svg_gets_zero_and_valid_is_in_range(arm):
    rows, images = arms.score_arm(["nothing", FISH], ["a fish"] * 2, D, FakeScorer(), arm, FakeJudge())
    assert rows[0]["reward"] == 0.0 and images[0] is None
    assert 0 < rows[1]["reward"] <= 1


def test_failed_judge_is_none_not_zero():
    for arm in ("judge", "both"):
        rows, _ = arms.score_arm([FISH], ["a fish"], D, FakeScorer(), arm, FakeJudge(None))
        assert rows[0]["reward"] is None
    rows, _ = arms.score_arm([FISH], ["a fish"], D, FakeScorer(), "rules", FakeJudge(None))
    assert rows[0]["reward"] > 0


def test_judge_arm_needs_a_judge():
    with pytest.raises(ValueError):
        arms.score_arm([FISH], ["a fish"], D, FakeScorer(), "judge")


def test_combine_matches_the_stored_reward():
    rows, _ = arms.score_arm([FISH], ["a fish"], D, FakeScorer(), "both", FakeJudge(0.8))
    assert arms.combine(rows[0], "both") == rows[0]["reward"]
    assert arms.combine(rows[0], "judge") > arms.combine({**rows[0], "judge": 0.1}, "judge")


def make_judge(tmp_path, monkeypatch, answer):
    (tmp_path / "train").mkdir()
    for i in range(5):
        Image.new("RGB", (40, 40), (i * 40, 0, 0)).save(tmp_path / "train" / f"r{i}.jpg")
    d = type(D)(**{**D.__dict__, "references": tmp_path})
    j = judge.PairwiseJudge(d, "http://127.0.0.1:1/v1", "m", references=2)
    monkeypatch.setattr(j, "ask", answer)
    return j


def test_judge_that_always_says_a_gives_half(tmp_path, monkeypatch):
    j = make_judge(tmp_path, monkeypatch, lambda a, b, s: "A")
    assert j.score([Image.new("RGB", (9, 9))] * 2, ["a fish"] * 2) == [0.5, 0.5]


def test_same_seed_gives_the_same_references(tmp_path, monkeypatch):
    seen = []
    me = Image.new("RGB", (9, 9), "white")
    j = make_judge(tmp_path, monkeypatch, lambda a, b, s: seen.append(frozenset((a, b))) or "A")
    j.score([me, me], ["a fish"] * 2, seed=4)
    assert len(seen) == 8 and len(set(seen)) == 2


def test_unreachable_judge_gives_none(tmp_path):
    (tmp_path / "train").mkdir()
    for i in range(2):
        Image.new("RGB", (9, 9)).save(tmp_path / "train" / f"{i}.jpg")
    d = type(D)(**{**D.__dict__, "references": tmp_path})
    j = judge.PairwiseJudge(d, "http://127.0.0.1:1/v1", "m", references=2, timeout=2)
    assert j.score([Image.new("RGB", (9, 9))], ["a fish"]) == [None]


def test_judge_never_sees_heldout_files():
    text = (ROOT / "src/paintcode/judge.py").read_text() + (ROOT / "src/paintcode/arms.py").read_text()
    assert "heldout" not in text and "evaluator" not in text


def test_every_kept_picture_has_a_credit_and_one_split():
    keep = [r for r in build_mithila.load_table() if r["decision"] == "keep"]
    assert len({r["id"] for r in keep}) == len(keep) and all(r["id"].isalnum() for r in keep)
    with open(ROOT / "data/references/mithila/manifest.csv", newline="", encoding="utf-8") as f:
        assert {r["file"] for r in csv.DictReader(f)} == {f"{r['split']}/{r['id']}.jpg" for r in keep}
    text = (ROOT / "research/images/CREDITS.md").read_text()
    assert all(r["source_url"] in text and r["artist"].replace("|", "/") in text for r in keep)


def test_table_refuses_one_artist_in_both_splits(tmp_path):
    rows = [{"id": str(i), "decision": "keep", "split": s, "group": "g", "artist": "x", "license": "CC0", "source_url": "u"}
            for i, s in enumerate(("train", "heldout"))]
    p = tmp_path / "t.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError, match="both splits"):
        build_mithila.load_table(p)


def test_prompt_asks_for_mithila_and_shape_count():
    text = " ".join(m["content"] for m in build_messages(D, "a fish"))
    assert "Mithila" in text and D.shapes in text and "20 to 35" not in text
