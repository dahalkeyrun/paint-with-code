"""Paint, score, learn, repeat, without supervision, on one small NVIDIA GPU (6 GB).

  python scripts/auto_loop.py --check                 # is this machine ready?
  python scripts/auto_loop.py --run auto-1            # start, then open http://127.0.0.1:8000/#live
  python scripts/auto_loop.py --run auto-1 --resume   # continue after a crash, a stop or a reboot

One round: paint every TRAIN subject, score each picture with the reward, then SFT on the best
pictures so far. It stops at the target, at a limit, without progress, if the model only copies
itself, or when you press Stop on the Live page. Exit code 0 = stopped by a rule, 1 = error.

This is repeated best-of-N + SFT. It is NOT RL and the pictures are training samples, not results.
"""
from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from paintcode import auto
from paintcode.config import load_domain
from paintcode.prompts import VERSIONS, build_messages
from paintcode.store import append, create_run, load_meta, load_samples, run_dir

ROOT = Path(__file__).resolve().parents[1]
KEEP = ("model", "domain", "prompt", "per_subject", "batch", "top", "epochs", "temperature",
        "max_new_tokens", "seed", "target")
PROMPT_TOKENS = 1400  # v2 has about 1230; a cut drawing would teach unclosed svg
MIN_VRAM = 5.5 * 2**30
LOCK_PORT = 47613  # held while a loop runs: one loop per computer


def adapter_dir(run: str, rnd: int) -> Path:
    return ROOT / "outputs" / f"{run}-r{rnd:02d}"


def paint(run: str, rnd: int, adapter: str | None, device: str) -> None:
    """One round of painting. Runs in its own process, so that the GPU memory is free afterwards."""
    import torch
    from generate import generate, load_model
    from paintcode.reward import score_replies
    from paintcode.scorer import ClipScorer
    m = load_meta(run)
    domain = load_domain(m["domain"])
    scorer = ClipScorer(domain, "cpu")  # the same device for every round, and saves 1.7 GB of GPU memory
    tok, model = load_model(m["model"], adapter, device)
    batch = m["batch"]
    for subject, todo in auto.missing(load_samples(run), rnd, domain.train_subjects, m["per_subject"]).items():
        while todo:
            if auto.stop_path(run).exists():
                return
            n = min(batch, todo)
            torch.manual_seed(m["seed"] * 1_000_003 + len(load_samples(run)))
            try:
                replies = generate(tok, model, build_messages(domain, subject, m["prompt"]), n,
                                   m["max_new_tokens"], m["temperature"])
            except torch.cuda.OutOfMemoryError:
                if n == 1:
                    raise
                batch = max(1, n // 2)
                print(f"out of GPU memory, batch is now {batch}", flush=True)
                torch.cuda.empty_cache()
                continue
            rows, images = score_replies(replies, [subject] * n, domain, scorer)
            append(run, rows, images, replies, step=rnd)
            todo -= n
            print(f"round {rnd} {subject}", [round(r["reward"], 3) for r in rows], flush=True)
    if device == "cuda":
        print(f"peak GPU MiB {torch.cuda.max_memory_allocated() / 2**20:.0f}", flush=True)


def call(cmd: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
    with open(log, "ab") as f:
        return subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode


def loop(run: str, a: argparse.Namespace) -> int:
    m = load_meta(run)
    subjects = load_domain(m["domain"]).train_subjects
    tiny = ["--cpu-smoke"] if a.cpu_smoke else []
    status = {"run": run, "state": "running", "phase": "", "detail": "", "target": m["target"], "rounds": [],
              "expected": len(subjects) * m["per_subject"], "limit": a.max_rounds, "pid": os.getpid()}

    def say(**kw: object) -> None:
        status.update(kw, time=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        auto.save_status(run, status)
        print(status["state"], status["phase"], status["detail"], flush=True)

    def failed(what: str, log: Path) -> int:
        say(state="failed", detail=f"{what} failed, see {log.relative_to(ROOT).as_posix()}")
        print(log.read_text(errors="replace")[-2000:])
        return 1

    started, rnd = time.time(), 0
    try:
        while True:
            log = auto.AUTO / f"{run}-logs" / f"round{rnd:02d}.log"
            if auto.missing(load_samples(run), rnd, subjects, m["per_subject"]):
                say(phase="painting", detail=f"round {rnd}")
                cmd = ["scripts/auto_loop.py", "--run", run, "--paint", str(rnd), *tiny]
                if rnd:
                    cmd += ["--adapter", str(adapter_dir(run, rnd) / "final")]
                if call(cmd, log):
                    return failed("painting", log)
            if auto.stop_path(run).exists():
                say(state="stopped", detail="stopped by the user")
                return 0
            status["rounds"].append(auto.round_stats(load_samples(run), rnd))
            if reason := auto.decide(status["rounds"], m["target"], a.patience, a.max_rounds):
                # rounds already painted before a --resume are only replayed
                if not (adapter_dir(run, rnd + 1) / "DONE").exists():
                    say(state="finished", phase="", detail=reason)
                    return 0
            if time.time() - started > a.max_hours * 3600:
                say(state="stopped", detail=f"time limit of {a.max_hours} h reached, continue with --resume")
                return 0
            rnd += 1
            out = adapter_dir(run, rnd)
            if not (out / "DONE").exists():
                say(phase="learning", detail=f"before round {rnd}")
                if call(["training/train_sft.py", "--source", run, "--run", out.name, "--model", m["model"],
                         "--prompt", m["prompt"], "--top", str(m["top"]), "--epochs", str(m["epochs"]),
                         "--max-length", str(m["max_new_tokens"] + PROMPT_TOKENS),
                         "--unique", "--no-checkpoints", *tiny], log):
                    return failed("learning", log)
                (out / "DONE").write_text("")
    except KeyboardInterrupt:
        say(state="stopped", detail="interrupted, continue with --resume")
        return 0


def check_machine(model: str) -> int:
    import torch
    print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.cuda.is_available())
    if not torch.cuda.is_available():
        print("NOT READY: no NVIDIA GPU visible to torch (a CPU build of torch also shows this)")
        return 1
    p = torch.cuda.get_device_properties(0)
    free = torch.cuda.mem_get_info(0)[0]
    print(f"{p.name}, {p.total_memory / 2**30:.1f} GB, {free / 2**30:.1f} GB free, "
          f"bf16 {torch.cuda.is_bf16_supported(including_emulation=False)}")
    if free < MIN_VRAM * 0.85:
        print("NOT READY: too little free GPU memory. Close games, browsers and other GPU programs.")
        return 1
    import peft
    import trl
    from transformers import AutoConfig
    print("trl", trl.__version__, "peft", peft.__version__, model, AutoConfig.from_pretrained(model).model_type)
    print("READY")
    return 0


def interrupt(*_: object) -> None:
    raise KeyboardInterrupt  # subprocess.run then kills the child, so nothing keeps the GPU


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--resume", action="store_true", help="keeps the settings saved at the start")
    ap.add_argument("--no-web", action="store_true", help="do not start the web app")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--domain", default="oil_landscape")
    ap.add_argument("--prompt", default="v1", choices=VERSIONS)
    ap.add_argument("--target", type=float, default=0.45, help="mean reward of a whole round, rejected = 0")
    ap.add_argument("--max-rounds", type=int, default=20)
    ap.add_argument("--max-hours", type=float, default=10)
    ap.add_argument("--patience", type=int, default=4, help="stop after this many rounds without progress")
    ap.add_argument("--per-subject", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4, help="pictures written at the same time")
    ap.add_argument("--top", type=int, default=4, help="best pictures per subject to learn from")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=1800)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu-smoke", action="store_true", help="code path test on CPU with a tiny --model")
    ap.add_argument("--paint", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--adapter", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.check:
        return check_machine(a.model)
    if not a.run:
        ap.error("--run is needed")
    if min(a.per_subject, a.batch, a.top, a.max_rounds, a.patience) < 1:
        ap.error("counts must be at least 1")
    if a.paint is not None:
        paint(a.run, a.paint, a.adapter, "cpu" if a.cpu_smoke else "cuda")
        return 0
    if not a.cpu_smoke:
        import torch
        if not torch.cuda.is_available():
            ap.error("no GPU. Use --check to see why")
    for name in ("SIGTERM", "SIGHUP"):  # kill, or the terminal was closed
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), interrupt)
    lock = socket.socket()  # released by the system even after a crash, unlike a lock file
    try:
        lock.bind(("127.0.0.1", LOCK_PORT))
    except OSError:
        ap.error("a loop is already running on this computer")
    if a.resume:
        if not run_dir(a.run).exists() or load_meta(a.run).get("loop") != "auto":
            ap.error("--resume needs a run made by this script")
        auto.stop_path(a.run).unlink(missing_ok=True)
    else:
        if load_domain(a.domain).status != "active":
            ap.error("domain is not ready")
        if run_dir(a.run).exists() or list((ROOT / "outputs").glob(f"{a.run}-r[0-9]*")):
            ap.error("this run exists; use --resume or a new name")
        create_run(a.run, "rollout", notes="Automatic loop: repeated best-of-N + SFT, not RL. "
                   "Training samples, not results. 'Step' is the round.", loop="auto",
                   **{k: getattr(a, k) for k in KEEP})
    server = None
    if not a.no_web:
        server = subprocess.Popen([sys.executable, "-m", "web.app"], cwd=ROOT)
        print("Live page: http://127.0.0.1:8000/#live", flush=True)
    try:
        code = loop(a.run, a)
        if server and server.poll() is None:
            print("The loop has ended. The web app stays open; Ctrl+C closes it.", flush=True)
            try:
                server.wait()
            except KeyboardInterrupt:
                pass
        return code
    finally:
        lock.close()
        if server:
            server.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
