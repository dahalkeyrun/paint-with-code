import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from paintcode import store
from paintcode.config import load_domain
from paintcode.gate import check
from paintcode.prompts import EXAMPLE_REQUEST, EXAMPLE_SVG, build_messages, copied_share

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("gpu_compare", ROOT / "scripts/gpu_compare.py")
gc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gc)
D = load_domain("oil_landscape")


def test_v1_prompt_is_unchanged():
    # runs smoke-15b and base-try1 used this text
    h = hashlib.sha256(json.dumps(build_messages(D, "x")).encode()).hexdigest()
    assert h == "9d742ba535a4a288dcfe8a605fec1b51d4c74e005dc856ed71dcfdbaef1a82cc"


def test_example_is_valid_and_not_a_test_subject():
    g = check(EXAMPLE_SVG)
    assert g.ok and 20 <= g.shapes <= 35
    assert not any(s in EXAMPLE_REQUEST for s in D.subjects) and "desert" not in " ".join(D.subjects)
    m = build_messages(D, "snowy mountains", "v2")
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"]
    assert m[-1]["content"] == "Paint snowy mountains."
    with pytest.raises(ValueError):
        build_messages(D, "x", "v9")


def test_copied_share():
    assert copied_share(EXAMPLE_SVG) == copied_share(check(EXAMPLE_SVG).svg) == 1.0
    assert copied_share('<svg><rect x="1"/></svg>') == 0.0 and copied_share("") == 0.0


def test_3b_is_opt_in():
    assert not any("3B" in r for r in gc.MODELS.values())
    assert len(gc.make_jobs(gc.MODELS, "cmp")) == 4


def test_jobs_use_every_gpu_and_failures_are_reported(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(store, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(gc, "REPORTS", tmp_path)
    seen = []

    class Done:
        returncode = 1

    def fake(cmd, env, **kw):
        seen.append((cmd[cmd.index("--run") + 1], env["CUDA_VISIBLE_DEVICES"]))
        return Done()

    monkeypatch.setattr(gc.subprocess, "run", fake)
    jobs = gc.run_jobs(gc.make_jobs(gc.MODELS, "t"), ["0", "1"], 4, 10, tmp_path)
    assert sorted(r for r, _ in seen) == sorted(j["run"] for j in jobs) and {g for _, g in seen} <= {"0", "1"}
    rows = gc.report(jobs, 24, "r")
    assert all(not r["complete"] and r["exit"] == 1 for r in rows)


def test_partial_runs_are_not_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUNS", tmp_path)
    store.create_run("cmp-15b-v1", "smoke", "oil_landscape", "m")
    job = {"run": "cmp-15b-v1"}
    assert gc.state({"run": "cmp-none"}, 1) == "new" and gc.state(job, 1) == "partial"
    store.append("cmp-15b-v1", [{"valid": False, "reward": 0.0}], [None], ["x"])
    assert gc.state(job, 1) == "done"
    monkeypatch.setattr(sys, "argv", ["x", "--per-subject", "4"])
    assert gc.main() == 1


def test_one_model_and_prompt_can_be_chosen(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--models", "q35-2b", "--prompts", "v2", "--max-new-tokens", "2600",
                                      "--prefix", "cmp26", "--dry-run"])
    assert gc.main() == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1 and "cmp26-q35-2b-v2" in out[0]


def test_rerender_works_without_saved_pictures(tmp_path, monkeypatch):
    import runpy
    monkeypatch.setattr(store, "RUNS", tmp_path)
    store.create_run("r", "smoke", "oil_landscape", "m")
    (tmp_path / "r/images").rmdir()
    (tmp_path / "r/samples.jsonl").write_text(json.dumps({"reply": EXAMPLE_SVG, "image": "00000.png"}) + "\n")
    monkeypatch.setattr(sys, "argv", ["x", "r"])
    runpy.run_path(str(ROOT / "scripts/rerender.py"))
    assert (tmp_path / "r/images/00000.png").is_file()
