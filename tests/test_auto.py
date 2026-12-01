import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from paintcode import auto, store
from web import app as web

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("auto_loop", ROOT / "scripts/auto_loop.py")
al = importlib.util.module_from_spec(spec)
spec.loader.exec_module(al)
SUBJECTS = al.load_domain("oil_landscape").train_subjects


def row(subject="x", valid=True, reward=0.2, svg="<a>"):
    return {"subject": subject, "valid": valid, "reward": reward, "svg": svg, "reason": ""}


def rnd(mean, valid=10, unique=1.0):
    return {"mean": mean, "valid": valid, "unique": unique}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUNS", tmp_path / "results" / "runs")
    monkeypatch.setattr(auto, "AUTO", tmp_path / "outputs" / "auto")
    monkeypatch.setattr(al, "ROOT", tmp_path)
    with al.socket.socket() as s:  # a free port, so a real loop on this computer does not matter
        s.bind(("127.0.0.1", 0))
        monkeypatch.setattr(al, "LOCK_PORT", s.getsockname()[1])
    return tmp_path


def test_round_stats_counts_rejected_as_zero():
    s = [row(reward=0.4) | {"step": 1}, row(reward=0.4) | {"step": 1}, row(valid=False, reward=0.0) | {"step": 1}, row() | {"step": 0}]
    r = auto.round_stats(s, 1)
    assert r["n"] == 3 and r["valid"] == 2 and r["mean"] == pytest.approx(0.8 / 3) and r["unique"] == 0.5
    assert auto.round_stats([], 0)["mean"] == 0.0


def test_missing_continues_an_interrupted_round():
    s = [row("a") | {"step": 2}, row("b") | {"step": 1}]
    assert auto.missing(s, 2, ("a", "b"), 2) == {"a": 1, "b": 2}
    assert auto.missing(s, 2, ("a",), 1) == {}


@pytest.mark.parametrize("rounds,word", [
    ([rnd(0.5)], "target"), ([rnd(0.1)], None), ([rnd(0.0, valid=0)], "no valid"),
    ([rnd(0.9, unique=0.1)], "collapsed"),  # a high reward from copies is not success
    ([rnd(0.1), rnd(0.2), rnd(0.2), rnd(0.2)], "no progress"), ([rnd(0.1), rnd(0.2), rnd(0.2)], None),
    ([rnd(0.1 + i / 50) for i in range(6)], "round limit"),
])
def test_decide(rounds, word):
    got = auto.decide(rounds, 0.45, 2, 6)
    assert (got is None) if word is None else word in got


def run_loop(monkeypatch, home, paint_reward, argv=()):
    calls = []

    def fake(cmd, log):
        calls.append(cmd)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("x")
        if "--paint" in cmd:
            r = int(cmd[cmd.index("--paint") + 1])
            n = len(store.load_samples("auto-t"))
            rows = [row(s, svg=f"<{n}{i}>", reward=paint_reward(r)) for i, s in enumerate(SUBJECTS)]
            store.append("auto-t", rows, [None] * len(rows), ["x"] * len(rows), step=r)
        else:
            (home / "outputs" / cmd[cmd.index("--run") + 1]).mkdir(parents=True)
        return 0

    monkeypatch.setattr(al, "call", fake)
    monkeypatch.setattr(sys, "argv", ["x", "--run", "auto-t", "--cpu-smoke", "--no-web", "--per-subject", "1", *argv])
    return al.main(), calls


def test_loop_runs_until_the_target(home, monkeypatch):
    code, calls = run_loop(monkeypatch, home, lambda r: 0.2 + r / 10)
    st = auto.load_status("auto-t")
    assert code == 0 and st["state"] == "finished" and st["detail"] == "target reached"
    assert [x["round"] for x in st["rounds"]] == [0, 1, 2, 3]
    paints = [c for c in calls if "--paint" in c]
    assert "--adapter" not in paints[0] and paints[2][-1].endswith("final")  # later rounds use the learned adapter
    assert store.load_meta("auto-t")["method"] == "rollout" and "rollout" not in web.RATED_METHODS


def test_resume_continues_and_never_overwrites(home, monkeypatch):
    run_loop(monkeypatch, home, lambda r: 0.1, ["--max-rounds", "2"])
    before = store.load_samples("auto-t")
    with pytest.raises(SystemExit):  # the same name without --resume
        run_loop(monkeypatch, home, lambda r: 0.1)
    code, _ = run_loop(monkeypatch, home, lambda r: 0.1 + r / 10, ["--resume", "--max-rounds", "4"])
    after = store.load_samples("auto-t")
    assert code == 0 and after[:len(before)] == before and after[-1]["step"] == 3
    assert auto.load_status("auto-t")["detail"] == "round limit reached"


def test_failure_is_reported(home, monkeypatch):
    store.create_run("auto-t", "rollout", "oil_landscape", "m", loop="auto", per_subject=1, target=1.0, max_new_tokens=10)

    def fail(cmd, log):
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("boom")
        return 1

    monkeypatch.setattr(al, "call", fail)
    monkeypatch.setattr(sys, "argv", ["x", "--run", "auto-t", "--resume", "--cpu-smoke", "--no-web"])
    assert al.main() == 1 and auto.load_status("auto-t")["state"] == "failed"


def test_loop_never_uses_heldout_or_human_ratings():
    text = (ROOT / "scripts/auto_loop.py").read_text() + (ROOT / "src/paintcode/auto.py").read_text()
    for word in ("import evaluator", "evaluator import", "HeldoutEvaluator", "heldout_subjects", "ratings.jsonl", "scorer_check"):
        assert word not in text


def test_live_api(home):
    c = TestClient(web.app)
    assert c.get("/api/auto").json() == []
    for name in ("nope", "..%2fx", "A B"):
        assert c.get(f"/api/auto/{name}").status_code == 404
    store.create_run("auto-t", "rollout", "oil_landscape", "m", loop="auto")
    store.append("auto-t", [row(), row()], [None, None], ["x", "x"])
    auto.save_status("auto-t", {"run": "auto-t", "state": "running", "rounds": []})
    got = c.get("/api/auto/auto-t?after=0").json()
    assert [s["id"] for s in got["samples"]] == [1] and got["status"]["rounds"][0]["n"] == 2
    assert c.post("/api/auto/auto-t/stop").status_code == 403 and not auto.stop_path("auto-t").exists()
    assert c.post("/api/auto/auto-t/stop", headers={"X-Paintcode": "1"}).json()["stopping"] and auto.stop_path("auto-t").exists()
    auto.save_status("auto-t", {"run": "auto-t", "state": "finished", "rounds": []})
    assert c.post("/api/auto/auto-t/stop", headers={"X-Paintcode": "1"}).status_code == 409


def test_only_one_loop_at_a_time(home, monkeypatch):
    with al.socket.socket() as s:
        s.bind(("127.0.0.1", al.LOCK_PORT))
        with pytest.raises(SystemExit):
            run_loop(monkeypatch, home, lambda r: 0.1)
    assert not store.run_dir("auto-t").exists()


def test_an_interrupt_is_recorded(home, monkeypatch):
    old = {s: al.signal.getsignal(s) for s in (al.signal.SIGTERM, al.signal.SIGINT)}
    try:
        code, _ = run_loop(monkeypatch, home, lambda r: al.signal.raise_signal(al.signal.SIGTERM))
    finally:
        for s, h in old.items():
            al.signal.signal(s, h)
    assert code == 0 and auto.load_status("auto-t")["state"] == "stopped"
