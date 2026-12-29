"""Check the project rules by command. Run before every commit and push.

  uv run python scripts/preflight.py            # check
  uv run python scripts/preflight.py --freeze   # ONLY after the user approves (plan T3 step 4)

It catches common mistakes. It cannot see invented numbers in a text, so still read your own work.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from build_mithila import load_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "docs" / "frozen.json"
MIN_TESTS = 93  # raise it when you add tests; never lower it
MAX_BYTES = 5_000_000
# What must not change once the real baseline exists.
FROZEN = ["src/paintcode/gate.py", "src/paintcode/render.py", "src/paintcode/scorer.py",
          "src/paintcode/reward.py", "src/paintcode/evaluator.py", "src/paintcode/prompts.py",
          "domains/oil_landscape.json", "data/curation/oil_landscape.json",
          "data/references/oil_landscape/manifest.csv", "scripts/validate_scorer.py", "scripts/cases.py",
          "src/paintcode/rules.py", "src/paintcode/judge.py", "src/paintcode/arms.py", "domains/mithila.json",
          "data/curation/mithila.csv", "data/references/mithila/manifest.csv", "scripts/validate_mithila.py",
          "scripts/mithila_cases.py"]
WEIGHTS = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt")
SECRET = re.compile(r"hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"
                    r"|sk-[A-Za-z0-9_-]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY")
CREDIT = re.compile(r"co-authored-by|generated (with|by)|claude|anthropic|openai|copilot", re.I)


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout


def digest(path: str) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def check_tests() -> list[str]:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
    last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "no output"
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", last)) else 0
    out = []
    if r.returncode:
        out.append(f"tests failed: {last}")
    if passed < MIN_TESTS:
        out.append(f"only {passed} tests passed, at least {MIN_TESTS} are required")
    if re.search(r"skipped|xfailed|deselected", last):
        out.append(f"tests were skipped: {last}")
    return out


def check_frozen() -> list[str]:
    if not LOCK.exists():
        return []
    return [f"frozen file changed: {p} (ask the user; all baselines must be redone)"
            for p, h in json.loads(LOCK.read_text())["files"].items()
            if not (ROOT / p).exists() or digest(p) != h]


def samples(text: str) -> list[dict]:
    """Records without the held-out score, which evaluate.py is allowed to add."""
    return [{k: v for k, v in json.loads(x).items() if k != "heldout_dino"} for x in text.splitlines()]


def check_results() -> list[str]:
    """Results may not be edited or deleted after the commit that first added them."""
    out = []
    log = git("log", "--diff-filter=A", "--no-renames", "--reverse", "--format=@%H", "--name-only", "--", "results/runs")
    first: dict[str, str] = {}
    sha = ""
    for line in filter(None, log.splitlines()):
        if line.startswith("@"):
            sha = line[1:]
        else:
            first.setdefault(line, sha)
    for path, sha in first.items():
        p = ROOT / path
        if not p.is_file():
            out.append(f"result deleted: {path}")
        elif path.endswith(".png"):
            continue  # pictures may be redrawn by rerender.py
        else:
            old, new = git("show", f"{sha}:{path}"), p.read_text()
            if (samples(old) != samples(new)) if path.endswith("samples.jsonl") else old != new:
                out.append(f"result edited: {path}")
    return out


def check_files() -> list[str]:
    out = []
    names = git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0")
    for name in filter(None, names):
        p = ROOT / name
        if not p.is_file():
            continue
        if p.suffix in WEIGHTS:
            out.append(f"model weights in git: {name}")
        elif p.stat().st_size > MAX_BYTES:
            out.append(f"file over 5 MB: {name}")
        elif p.suffix in {".py", ".md", ".json", ".jsonl", ".ipynb", ".js", ".html", ".toml", ".txt", ".csv", ".yml", ".sh"}:
            if SECRET.search(p.read_text(errors="ignore")):
                out.append(f"looks like a secret: {name}")
    return out


def check_commits() -> list[str]:
    return [f"commit {sha[:7]} has a credit line or AI name in its message"
            for sha in git("rev-list", "HEAD", "-n", "30").split()
            if CREDIT.search(git("log", "-1", "--format=%B", sha))]


def check_splits() -> list[str]:
    cur = json.loads((ROOT / "data/curation/oil_landscape.json").read_text())
    both = set(cur["train"]) & set(cur["heldout"])
    out = [f"images in both splits: {sorted(both)}"] if both else []
    try:
        load_table()
    except ValueError as e:
        out.append(f"Mithila table: {e}")
    return out


CHECKS = {"tests": check_tests, "frozen files": check_frozen, "results untouched": check_results,
          "no weights, big files or secrets": check_files, "commit messages": check_commits,
          "train/held-out split": check_splits}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze", action="store_true")
    if ap.parse_args().freeze:
        if LOCK.exists():
            print("already frozen; a new freeze needs the user and new baselines")
            return 1
        LOCK.write_text(json.dumps({"frozen": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                    "commit": git("rev-parse", "HEAD").strip(),
                                    "files": {p: digest(p) for p in FROZEN}}, indent=1))
        print(f"wrote {LOCK.relative_to(ROOT)}")
        return 0
    bad = 0
    for name, fn in CHECKS.items():
        problems = fn()
        bad += len(problems)
        print(f"{'FAIL' if problems else 'PASS'}  {name}")
        for p in problems:
            print(f"      {p}")
    print("not frozen yet" if not LOCK.exists() else "frozen list in docs/frozen.json")
    print("RESULT:", "STOP, fix or ask the user" if bad else "OK to commit")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
