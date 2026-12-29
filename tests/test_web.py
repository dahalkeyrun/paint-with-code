import io
import random
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from paintcode import store
from paintcode.config import load_domain
from web import app as web

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from cases import GOOD  # noqa: E402

S = "snowy mountains"
SVG = GOOD[S](random.Random(1))


class Fake:
    def score(self, images, subjects=None):
        if subjects is None:
            return [0.5] * len(images)
        return [{"style": 0.5, "subject": 0.5, "reference": 0.5} for _ in images]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(web, "get_scorer", lambda d: Fake())
    monkeypatch.setattr(web, "get_evaluator", lambda d: Fake())
    return TestClient(web.app)


def test_pages_and_apis(client):
    for p in ("/", "/app.js", "/style.css", "/api/domains", "/api/runs", "/api/reports", "/api/references/oil_landscape"):
        assert client.get(p).status_code == 200, p
    assert len(client.get("/api/references/oil_landscape").json()) == 64


def test_score_svg(client):
    r = client.post("/api/score-svg", json={"domain": "oil_landscape", "svg": SVG, "subject": S}).json()
    assert r["valid"] and r["image"].startswith("data:image/png")
    r = client.post("/api/score-svg", json={"domain": "oil_landscape", "svg": "<svg><script/></svg>", "subject": S}).json()
    assert not r["valid"] and r["reward"] == 0
    assert client.post("/api/score-svg", json={"domain": "oil_landscape", "svg": SVG, "subject": "x"}).status_code == 422


def test_upload(client):
    buf = io.BytesIO()
    Image.new("RGB", (50, 40), "red").save(buf, "PNG")
    send = lambda data: client.post("/api/score-image", files={"file": ("a.png", data)}, data={"subject": S, "domain": "oil_landscape"})
    assert send(buf.getvalue()).json()["style"] == 0.5
    assert send(b"not an image").status_code == 415
    assert send(b"0" * (8 * 1024 * 1024 + 1)).status_code == 413


@pytest.mark.parametrize("p", [
    "/api/runs/..%2f..%2fetc", "/api/runs/nope", "/api/runs/demo_handwritten/images/..%2fmeta.json",
    "/api/references/oil_landscape/train/..%2f..%2fmanifest.csv", "/api/references/..%2fx",
    "/api/reports/scorer_validation/images/..%2fscorer_validation.json", "/..%2fapp.py", "/../app.py",
])
def test_no_path_traversal(client, p):
    assert client.get(p).status_code == 404


def test_other_hosts_refused(client):
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400


def test_blind_rating(client, monkeypatch, tmp_path):
    monkeypatch.setattr(store, "RUNS", tmp_path)
    monkeypatch.setattr(web, "RATINGS", tmp_path / "ratings.jsonl")
    assert client.get("/api/rate/next").json() == {"pair": None}
    for n, m in (("b", "base"), ("g", "grpo"), ("demo", "handwritten")):
        store.create_run(n, m, "oil_landscape", "x")
        store.append(n, [{"subject": S, "valid": True, "reward": 0.1}], [Image.new("RGB", (9, 9))], ["r"])
    p = client.get("/api/rate/next").json()
    assert set(p) == {"pair", "subject"}  # nothing reveals the method
    assert client.get(f"/api/rate/{p['pair']}/left.png").status_code == 200
    vote = {"pair": p["pair"], "choice": "left", "rater": "t"}
    assert client.post("/api/rate", json=vote).json() == {"saved": True}
    assert client.post("/api/rate", json=vote).status_code == 404
    h = client.get("/api/runs").json()["human"]
    assert set(h) == {"base", "grpo"} and sum(t["wins"] for t in h.values()) == 1


def make_base(tmp_path, monkeypatch, n=9):
    monkeypatch.setattr(store, "RUNS", tmp_path)
    monkeypatch.setattr(web, "CHECKS", tmp_path / "checks.jsonl")
    store.create_run("b", "base", "oil_landscape", "x")
    store.create_run("g", "grpo", "oil_landscape", "x")
    img = Image.new("RGB", (9, 9))
    rows = [{"subject": S, "valid": True, "reward": i / 10} for i in range(n)]
    store.append("b", rows, [img] * n, ["r"] * n)
    store.append("g", rows, [img] * n, ["r"] * n)


def test_scorer_check_hides_scores_until_target(client, monkeypatch, tmp_path):
    make_base(tmp_path, monkeypatch)
    for i in range(30):
        p = client.get("/api/check/next?rater=u").json()
        assert set(p) == {"pair", "subject"}
        assert client.get(f"/api/rate/{p['pair']}/left.png").status_code == 200
        left, right = web._pairs[p["pair"]]["left"], web._pairs[p["pair"]]["right"]
        assert left[1] == right[1] == "b"  # only base pictures
        assert "agreement" not in client.get("/api/check/summary?rater=u").json()
        better = "left" if left[2]["reward"] > right[2]["reward"] else "right"
        choice = "tie" if i == 0 else better if i < 25 else ("right" if better == "left" else "left")
        vote = {"pair": p["pair"], "choice": choice, "rater": "u"}
        assert client.post("/api/rate", json=vote).status_code == 404  # not a rating pair
        assert client.post("/api/check", json=vote).json() == {"saved": True}
        assert client.post("/api/check", json=vote).status_code == 404
    s = client.get("/api/check/summary?rater=u").json()
    assert (s["answered"], s["ties"], s["compared"], s["agree"]) == (30, 1, 29, 24)
    assert len({frozenset(c["ids"]) for c in web.load_checks()}) == 30  # no repeats
    assert client.get("/api/check/summary?rater=other").json()["answered"] == 0


def test_runs_split_by_subject(client, monkeypatch, tmp_path):
    make_base(tmp_path, monkeypatch, 2)
    store.append("b", [{"subject": "a rocky coast with waves", "valid": False, "reward": 0.0}], [None], ["r"])
    r = next(r for r in client.get("/api/runs").json()["runs"] if r["name"] == "b")
    assert (r["train"]["n"], r["heldout"]["n"], r["summary"]["n"]) == (2, 1, 3)


def test_reward_versions_are_rated_apart(client, monkeypatch, tmp_path):
    monkeypatch.setattr(store, "RUNS", tmp_path)
    for n, arm in (("j", "judge"), ("k", "rules")):
        store.create_run(n, "grpo", "mithila", "x", trained_arm=arm)
        store.append(n, [{"subject": "a fish", "valid": True, "reward": 0.1}], [Image.new("RGB", (9, 9))], ["r"])
    assert set(web.rateable()[("mithila", "a fish")]) == {"grpo:judge", "grpo:rules"}


def test_mithila_svg_gets_the_rules_reward(client):
    import random
    from mithila_cases import fish
    svg = fish(random.Random(1))
    r = client.post("/api/score-svg", json={"svg": svg, "subject": "a fish", "domain": "mithila"})
    if not load_domain("mithila").reference_files("train"):
        assert r.status_code == 409  # a fresh copy has no pictures yet
        return
    assert set(r.json()["rules"]) == {"border", "outline", "filled", "colours"} and r.json()["reward"] > 0.8


def test_style_without_pictures_is_refused(client, monkeypatch, tmp_path):
    d = load_domain("mithila")
    monkeypatch.setattr(web, "load_domain", lambda n: type(d)(**{**d.__dict__, "references": tmp_path}))
    assert client.post("/api/score-svg", json={"svg": SVG, "subject": "a fish", "domain": "mithila"}).status_code == 409
