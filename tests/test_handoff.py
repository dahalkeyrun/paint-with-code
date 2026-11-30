import ast
import importlib.util
import json
import re
import shlex
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pf = load(ROOT / "scripts/preflight.py")
NOTEBOOKS = sorted((ROOT / "training").glob("*.ipynb"))


@pytest.mark.parametrize("nb", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_commands_exist(nb):
    for cell in json.loads(nb.read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
        ast.parse("\n".join(x for x in src.splitlines() if not x.startswith("!")))
        for line in src.splitlines():
            if m := re.match(r"!python ((?:scripts|training)/\S+\.py)(.*)", line):
                text = (ROOT / m.group(1)).read_text()
                for word in shlex.split(m.group(2).split("2>&1")[0]):
                    assert not word.startswith("--") or f'"{word}"' in text, (nb.name, word)


def test_generated_notebooks_are_up_to_date(tmp_path, monkeypatch):
    mk = load(ROOT / "training/make_notebooks.py")
    monkeypatch.setattr(mk, "HERE", tmp_path)
    mk.main()
    for p in tmp_path.glob("*.ipynb"):
        assert p.read_text() == (ROOT / "training" / p.name).read_text(), f"run make_notebooks.py: {p.name}"


def test_secret_and_credit_patterns():
    assert pf.SECRET.search("hf_" + "a" * 34) and pf.SECRET.search("ghp_" + "b" * 36)
    assert not pf.SECRET.search("hf jobs run, sk-learn")
    assert pf.CREDIT.search("Co-Authored-By: someone") and not pf.CREDIT.search("Add scorer check page")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    run = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)
    run("init", "-q")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    d = tmp_path / "results/runs/r"
    d.mkdir(parents=True)
    (d / "meta.json").write_text("{}")
    (d / "samples.jsonl").write_text('{"id": 0, "reward": 0.1}\n')
    run("add", "-A")
    run("commit", "-qm", "start")
    monkeypatch.setattr(pf, "ROOT", tmp_path)
    monkeypatch.setattr(pf, "LOCK", tmp_path / "frozen.json")
    return tmp_path, run


def test_preflight_catches_edited_results(repo):
    root, run = repo
    f = root / "results/runs/r/samples.jsonl"
    assert pf.check_results() == []
    f.write_text('{"id": 0, "reward": 0.1, "heldout_dino": 0.5}\n')
    assert pf.check_results() == []  # evaluate.py may add this
    f.write_text('{"id": 0, "reward": 0.9}\n')
    assert pf.check_results() == ["result edited: results/runs/r/samples.jsonl"]
    run("commit", "-qam", "hide it")
    assert pf.check_results() == ["result edited: results/runs/r/samples.jsonl"]  # still caught
    f.unlink()
    run("commit", "-qam", "delete it")
    assert pf.check_results() == ["result deleted: results/runs/r/samples.jsonl"]


def test_preflight_catches_files_and_commits(repo):
    root, run = repo
    (root / "m.safetensors").write_text("x")
    (root / "a.md").write_text("ghp_" + "c" * 36)
    (root / "big.dat").write_bytes(b"0" * (pf.MAX_BYTES + 1))
    assert len(pf.check_files()) == 3
    assert pf.check_commits() == []
    run("commit", "-q", "--allow-empty", "-m", "x\n\nCo-Authored-By: Bot <b@example.com>")
    assert len(pf.check_commits()) == 1


def test_preflight_catches_frozen_change(repo):
    root, _ = repo
    (root / "p.py").write_text("1")
    pf.LOCK.write_text(json.dumps({"files": {"p.py": pf.digest("p.py")}}))
    assert pf.check_frozen() == []
    (root / "p.py").write_text("2")
    assert len(pf.check_frozen()) == 1
