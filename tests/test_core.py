import random
import re
import sys
from pathlib import Path

import pytest
from PIL import Image

from paintcode import reward, store
from paintcode.config import list_domains, load_domain
from paintcode.gate import check
from paintcode.render import coverage, render

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from cases import CHEATS, GOOD, HEAD, WEAK  # noqa: E402

RECT = '<rect x="0" y="0" width="512" height="512" fill="#abc"/>'


def wrap(body, head=HEAD):
    return head + RECT * 5 + body + "</svg>"


def test_valid_and_fenced_reply():
    assert check(wrap("")).ok
    assert check("Sure!\n```svg\n" + wrap('<g transform="rotate(5)"><circle cx="5" cy="5" r="3" fill="red"/></g>') + "\n```").ok


@pytest.mark.parametrize("body", [
    "<script>alert(1)</script>", "<text x='1' y='1'>oil painting</text>", "<image href='http://x/y.png'/>",
    "<foreignObject/>", "<style>rect{}</style>", "<filter id='a'/>", "<use href='#a'/>", "<a/>", "<svg/>",
    '<rect onload="x()" width="5" height="5"/>', '<rect style="fill:red" width="5" height="5"/>',
    '<rect fill="url(http://x)" width="5" height="5"/>', '<rect fill="url(#a)" width="5" height="5"/>',
    '<circle cx="1e9" cy="5" r="5"/>', '<circle cx="nan" cy="5" r="5"/>', '<path d="L5,5"/>', '<path d="M0,0 bad"/>',
    '<rect width="5" height="5">hello</rect>', '<rect width="5" height="5" href="x"/>',
    '<rect width="5" height="5" transform="rotate(1) url(x)"/>',
])
def test_rejects_unsafe(body):
    assert not check(wrap(body)).ok


@pytest.mark.parametrize("text", [
    "", "no code", HEAD + RECT * 6, wrap("") + wrap(""), HEAD + RECT + "</svg>", HEAD + RECT * 401 + "</svg>",
    wrap("", '<svg viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">'),
    wrap("", '<svg xmlns="http://www.w3.org/2000/svg">'), wrap("<g>" * 10 + "</g>" * 10),
    '<!DOCTYPE svg [<!ENTITY a "b">]>' + wrap("&a;"), "x" * 40_000,
])
def test_rejects_bad_documents(text):
    r = check(text)
    assert not r.ok and r.reason


def test_error_never_raises_on_random_garbage():
    rng = random.Random(0)
    base = wrap('<path d="M0,0 L5,5"/>')
    for _ in range(500):
        s = list(base)
        for _ in range(5):
            s[rng.randrange(len(s))] = chr(rng.randrange(1, 300))
        check("".join(s))


def test_all_cases_render():
    for fn in [*GOOD.values(), *CHEATS.values(), *WEAK.values()]:
        g = check(fn(random.Random(7)))
        assert g.ok, g.reason
        shown, flat, cover = render(g, "oil")
        assert shown.size == flat.size == (512, 512) and 0 <= cover <= 1


def test_texture_is_deterministic_and_flat_is_untextured():
    g = check(GOOD["snowy mountains"](random.Random(1)))
    a, b = render(g, "oil"), render(g, "oil")
    assert a[0].tobytes() == b[0].tobytes() and a[0].tobytes() != a[1].tobytes()


def test_render_refuses_rejected():
    with pytest.raises(ValueError):
        render(check("bad"), "none")


def test_coverage():
    assert coverage(Image.new("RGB", (512, 512), "#f6e7c1")) == 0


class FakeScorer:
    def __init__(self): self.seen = []
    def score(self, images, subjects):
        self.seen += images
        return [{"style": 1.0, "subject": 1.0, "reference": 1.0} for _ in images]


def test_reward_order_and_invalid_is_zero():
    d, f = load_domain("oil_landscape"), FakeScorer()
    s = d.train_subjects[0]
    good = GOOD[s](random.Random(1))
    rows, images = reward.score_replies(["junk", good, "junk"], [s] * 3, d, f)
    assert [r["reward"] for r in rows] == [0.0, 1.0, 0.0] and images[0] is None
    assert f.seen[0].tobytes() == render(check(good), "oil")[1].tobytes()  # scored flat


def test_blank_gets_only_the_valid_bonus():
    d = load_domain("oil_landscape")
    rows, _ = reward.score_replies([CHEATS["blank"](random.Random(1))], [d.train_subjects[0]], d, FakeScorer())
    assert rows[0]["reward"] == reward.VALID_BONUS


def test_scorer_crash_is_not_a_zero():
    class Broken:
        def score(self, *a): raise RuntimeError("gpu lost")
    d = load_domain("oil_landscape")
    s = d.train_subjects[0]
    with pytest.raises(RuntimeError):
        reward.score_replies([GOOD[s](random.Random(1))], [s], d, Broken())


def test_weights_sum_to_one():
    assert abs(sum(reward.WEIGHTS.values()) - 1) < 1e-9


def test_domains_and_splits_do_not_overlap():
    for n in list_domains():
        d = load_domain(n)
        assert not set(d.train_subjects) & set(d.heldout_subjects)
        assert not {f.name for f in d.reference_files("train")} & {f.name for f in d.reference_files("heldout")}
    d = load_domain("oil_landscape")
    assert len(d.reference_files("train")) == 52 and len(d.reference_files("heldout")) == 12


def test_training_code_never_uses_the_evaluator():
    root = Path(__file__).parents[1]
    files = [*(root / "training").glob("*.py"), root / "src/paintcode/reward.py", root / "src/paintcode/scorer.py"]
    for f in files:
        assert "evaluator" not in f.read_text() and '"heldout")' not in f.read_text(), f


def test_store_roundtrip_and_no_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUNS", tmp_path)
    store.create_run("r-1", "base", "oil_landscape", "m")
    store.append("r-1", [{"valid": False, "reward": 0.0}], [None], ["x"])
    assert store.load_samples("r-1")[0]["id"] == 0 and store.list_runs() == ["r-1"]
    with pytest.raises(FileExistsError):
        store.create_run("r-1", "base", "oil_landscape", "m")
    for bad in ("../x", "A", ""):
        with pytest.raises(ValueError):
            store.run_dir(bad)


def test_equal_drawings_are_rendered_once_with_equal_rows(monkeypatch):
    d = load_domain("oil_landscape")
    good = GOOD[d.train_subjects[0]](random.Random(1))
    calls = []
    real = reward.render
    monkeypatch.setattr(reward, "render", lambda g, t: calls.append(1) or real(g, t))
    rows, images = reward.score_replies([good, good, "junk", good], list(d.train_subjects[:4]), d, FakeScorer())
    assert len(calls) == 1 and [r["valid"] for r in rows] == [True, True, False, True]
    assert rows[0]["coverage"] == rows[3]["coverage"] and images[0].tobytes() == images[3].tobytes()


def test_hub_uses_disk_first_then_downloads():
    from paintcode.hub import load
    calls = []

    class Cls:
        have = False

        @classmethod
        def from_pretrained(cls, repo, revision, local_files_only=False):
            calls.append(local_files_only)
            if local_files_only and not cls.have:
                raise OSError("not cached")
            return (repo, revision)

    assert load(Cls, "r", "v") == ("r", "v") and calls == [True, False]
    Cls.have = True
    calls.clear()
    assert load(Cls, "r", "v") == ("r", "v") and calls == [True]


def test_model_revisions_are_pinned():
    for f in ("scorer.py", "evaluator.py"):
        text = (Path(__file__).parents[1] / "src/paintcode" / f).read_text()
        assert re.search(r'REVISION = "[0-9a-f]{40}"', text) and "from_pretrained" not in text
