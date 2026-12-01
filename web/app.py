"""Local web app. Start: .venv/bin/python -m web.app   then open http://127.0.0.1:8000

Made for localhost. It has no login: do not expose it to the internet.
Uploads are scored in memory and never saved.
"""
from __future__ import annotations

import base64
import csv
import io
import json
import random
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from paintcode import auto, store
from paintcode.config import REPORTS, ROOT, list_domains, load_domain
from paintcode.reward import MIN_COVERAGE, WEIGHTS, score_replies

MAX_UPLOAD = 8 * 1024 * 1024
MAX_PIXELS = 40_000_000
RATED_METHODS = {"base", "best_of_n", "sft", "grpo"}
RATINGS = ROOT / "results" / "ratings.jsonl"
CHECKS = ROOT / "results" / "scorer_check.jsonl"
CHECK_TARGET = 30  # plan T4
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Paint with code")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
_lock = threading.Lock()
_scorers: dict[str, object] = {}
_evaluators: dict[str, object] = {}
_pairs: dict[str, dict] = {}


def get_scorer(domain):
    with _lock:
        if domain.name not in _scorers:
            from paintcode.scorer import ClipScorer
            _scorers[domain.name] = ClipScorer(domain)
        return _scorers[domain.name]


def get_evaluator(domain):
    with _lock:
        if domain.name not in _evaluators:
            from paintcode.evaluator import HeldoutEvaluator
            _evaluators[domain.name] = HeldoutEvaluator(domain)
        return _evaluators[domain.name]


def domain_or_error(name: str, subject: str | None = None):
    try:
        d = load_domain(name)
    except ValueError as e:
        raise HTTPException(404, str(e))
    if subject is not None:
        if subject not in d.subjects:
            raise HTTPException(422, "Unknown subject for this style.")
        if not d.reference_files("train"):
            raise HTTPException(409, f"{d.title} has no reference images yet, so it cannot be scored.")
    return d


def png_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def run_or_404(name: str) -> dict:
    try:
        return store.load_meta(name)
    except (ValueError, FileNotFoundError):
        raise HTTPException(404, "Run not found.")


@app.get("/api/domains")
def domains():
    out = []
    for n in list_domains():
        d = load_domain(n)
        out.append({"name": d.name, "title": d.title, "status": d.status,
                    "train_subjects": d.train_subjects, "heldout_subjects": d.heldout_subjects,
                    "references": {s: len(d.reference_files(s)) for s in ("train", "heldout")}})
    return out


def wins_by_method() -> dict[str, dict]:
    tally: dict[str, dict] = {}
    if RATINGS.exists():
        for line in RATINGS.read_text().splitlines():
            r = json.loads(line)
            for m in (r["left_method"], r["right_method"]):
                t = tally.setdefault(m, {"wins": 0, "comparisons": 0})
                t["comparisons"] += 1
            if r["winner_method"]:
                tally[r["winner_method"]]["wins"] += 1
    return tally


@app.get("/api/runs")
def runs():
    out = []
    for n in store.list_runs():
        meta, samples = store.load_meta(n), store.load_samples(n)
        held = set(load_domain(meta["domain"]).heldout_subjects)
        out.append({**meta, "summary": store.summarize(samples),
                    "train": store.summarize([s for s in samples if s["subject"] not in held]),
                    "heldout": store.summarize([s for s in samples if s["subject"] in held])})
    return {"runs": out, "human": wins_by_method()}


@app.get("/api/runs/{name}")
def run(name: str):
    return {"meta": run_or_404(name), "samples": store.load_samples(name)}


@app.get("/api/runs/{name}/images/{file}")
def run_image(name: str, file: str):
    run_or_404(name)
    if not (file.endswith(".png") and file[:-4].isdigit()):
        raise HTTPException(404)
    path = store.run_dir(name) / "images" / file
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


@app.get("/api/references/{domain}")
def references(domain: str):
    d = domain_or_error(domain)
    manifest = d.references / "manifest.csv"
    if not manifest.exists():
        return []
    with open(manifest, newline="") as f:
        return list(csv.DictReader(f))


@app.get("/api/references/{domain}/{split}/{file}")
def reference_image(domain: str, split: str, file: str):
    d = domain_or_error(domain)
    if split not in ("train", "heldout") or not (file.endswith(".jpg") and file[:-4].isalnum()):
        raise HTTPException(404)
    path = d.references / split / file
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


@app.get("/api/reports")
def reports():
    return {p.stem: json.loads(p.read_text()) for p in sorted(REPORTS.glob("*.json"))}


@app.get("/api/reports/scorer_validation/images/{file}")
def report_image(file: str):
    folder = (REPORTS / "scorer_validation").resolve()
    path = (folder / file).resolve()
    if path.parent != folder or path.suffix != ".png" or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


class SvgIn(BaseModel):
    svg: str = Field(max_length=60_000)
    subject: str = Field(max_length=200)
    domain: str = Field(default="oil_landscape", max_length=60)


@app.post("/api/score-svg")
def score_svg(body: SvgIn):
    d = domain_or_error(body.domain, body.subject)
    from paintcode.gate import check
    if not (g := check(body.svg)).ok:  # answer fast without loading models
        return {"valid": False, "reason": g.reason, "reward": 0.0, "image": None}
    rows, images = score_replies([body.svg], [body.subject], d, get_scorer(d))
    r = rows[0]
    out = {k: r[k] for k in ("valid", "reason", "shapes", "reward", "style", "subject_score",
                             "reference", "coverage")}
    out["image"] = png_url(images[0]) if images[0] is not None else None
    return out | {"weights": WEIGHTS, "min_coverage": MIN_COVERAGE}


@app.post("/api/score-image")
def score_image(file: UploadFile = File(...), subject: str = Form(..., max_length=200),
                domain: str = Form("oil_landscape", max_length=60)):
    d = domain_or_error(domain, subject)
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "The image is larger than 8 MB. Use a smaller one.")
    try:
        img = Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"])
        if img.width * img.height > MAX_PIXELS:
            raise HTTPException(413, "The image has too many pixels. Use a smaller one.")
        img = img.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(415, "This file is not a readable JPEG, PNG or WebP image.")
    img.thumbnail((1024, 1024))
    parts = get_scorer(d).score([img], [subject])[0]
    return {"style": parts["style"], "subject_score": parts["subject"],
            "reference": parts["reference"], "heldout_dino": get_evaluator(d).score([img])[0]}


def rateable() -> dict[tuple[str, str], dict[str, list]]:
    out: dict[tuple[str, str], dict[str, list]] = {}
    for n in store.list_runs():
        m = store.load_meta(n)
        if m["method"] in RATED_METHODS:
            for s in store.load_samples(n):
                if s["image"]:
                    out.setdefault((m["domain"], s["subject"]), {}).setdefault(m["method"], []).append((n, s))
    return {k: v for k, v in out.items() if len(v) > 1}


def _new_pair(kind: str, subject: str, domain: str, left: tuple, right: tuple) -> dict:
    """Remember a pair on the server and give the browser only an opaque id."""
    pid = uuid.uuid4().hex
    with _lock:
        while len(_pairs) > 500:
            _pairs.pop(next(iter(_pairs)))
        _pairs[pid] = {"kind": kind, "subject": subject, "domain": domain, "left": left, "right": right}
    return {"pair": pid, "subject": subject}


@app.get("/api/rate/next")
def rate_next():
    pool = rateable()
    if not pool:
        return {"pair": None}
    (domain, subject), methods = random.choice(list(pool.items()))
    sides = [(m, *random.choice(methods[m])) for m in random.sample(sorted(methods), 2)]
    return _new_pair("rate", subject, domain, *sides)


@app.get("/api/rate/{pid}/{side}.png")
def rate_image(pid: str, side: str):
    """Used by rating and the scorer check. Opaque address, so a rater cannot see which method made the picture."""
    if pid not in _pairs or side not in ("left", "right"):
        raise HTTPException(404)
    _, run_name, s = _pairs[pid][side]
    return FileResponse(store.run_dir(run_name) / "images" / s["image"],
                        headers={"Cache-Control": "no-store"})


def _take(pid: str, kind: str) -> dict | None:
    """Remove and return a pair: one vote per pair. Call with the lock held."""
    return _pairs.pop(pid) if _pairs.get(pid, {}).get("kind") == kind else None


class RateIn(BaseModel):
    pair: str = Field(max_length=64)
    choice: str = Field(pattern="^(left|right|tie)$")
    rater: str = Field(min_length=1, max_length=40)


@app.post("/api/rate")
def rate(body: RateIn):
    with _lock:
        p = _take(body.pair, "rate")
        if p is None:
            raise HTTPException(404, "This pair was already rated. Load the next one.")
        rec = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rater": body.rater,
               "domain": p["domain"], "subject": p["subject"], "choice": body.choice,
               "winner_method": None if body.choice == "tie" else p[body.choice][0]}
        for side in ("left", "right"):
            m, r, s = p[side]
            rec |= {f"{side}_method": m, f"{side}_run": r, f"{side}_id": s["id"]}
        with open(RATINGS, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return {"saved": True}


def load_checks() -> list[dict]:
    return [json.loads(x) for x in CHECKS.read_text().splitlines()] if CHECKS.exists() else []


@app.get("/api/check/next")
def check_next(rater: str = ""):
    """T4: a random pair of valid base-model pictures of one subject, scores hidden."""
    done = {frozenset(c["ids"]) | {c["run"]} for c in load_checks() if c["rater"] == rater}
    options = []
    for n in store.list_runs():
        m = store.load_meta(n)
        if m["method"] != "base":
            continue
        groups: dict[str, list] = {}
        for s in store.load_samples(n):
            if s["image"]:
                groups.setdefault(s["subject"], []).append(s)
        for subject, g in groups.items():
            options += [(m, n, subject, a, b) for i, a in enumerate(g) for b in g[i + 1:]
                        if frozenset((a["id"], b["id"])) | {n} not in done]
    if not options:
        return {"pair": None}
    m, n, subject, a, b = random.choice(options)
    if random.random() < 0.5:
        a, b = b, a
    return _new_pair("check", subject, m["domain"], ("base", n, a), ("base", n, b))


@app.post("/api/check")
def check_vote(body: RateIn):
    with _lock:
        p = _take(body.pair, "check")
        if p is None:
            raise HTTPException(404, "This pair was already answered. Load the next one.")
        (_, run_name, a), (_, _, b) = p["left"], p["right"]
        rec = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rater": body.rater,
               "run": run_name, "subject": p["subject"], "ids": [a["id"], b["id"]], "choice": body.choice,
               "rewards": [a["reward"], b["reward"]]}
        with open(CHECKS, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return {"saved": True}


@app.get("/api/check/summary")
def check_summary(rater: str = ""):
    """Agreement stays hidden until the rater has finished, so it cannot steer choices."""
    mine = [c for c in load_checks() if c["rater"] == rater]
    out = {"answered": len(mine), "target": CHECK_TARGET}
    if len(mine) >= CHECK_TARGET:
        used = [c for c in mine if c["choice"] != "tie" and c["rewards"][0] != c["rewards"][1]]
        agree = sum((c["choice"] == "left") == (c["rewards"][0] > c["rewards"][1]) for c in used)
        out |= {"ties": sum(c["choice"] == "tie" for c in mine), "compared": len(used), "agree": agree,
                "agreement": agree / len(used) if used else None}
    return out


@app.get("/api/auto")
def auto_loops():
    return [auto.load_status(n) for n in auto.list_loops()]


def loop_or_404(name: str) -> dict:
    try:
        status = auto.load_status(name)
    except ValueError:
        status = None
    if status is None:
        raise HTTPException(404, "Loop not found.")
    return status


@app.get("/api/auto/{name}")
def auto_feed(name: str, after: int = -1):
    """Status of one loop and its samples newer than `after`, newest last."""
    status = loop_or_404(name)
    samples = store.load_samples(name)
    rounds = status["rounds"]
    if samples and samples[-1]["step"] >= len(rounds):  # the unfinished round, so that its score moves too
        rounds = rounds + [auto.round_stats(samples, samples[-1]["step"])]
    return {"status": status | {"rounds": rounds}, "samples": [s for s in samples if s["id"] > after][-60:]}


@app.post("/api/auto/{name}/stop")
def auto_stop(name: str, x_paintcode: str = Header(default="")):
    """The header cannot be sent by another website without permission, so no other page can stop a loop."""
    if x_paintcode != "1":
        raise HTTPException(403, "Use the Stop button of the Live page.")
    if loop_or_404(name)["state"] != "running":
        raise HTTPException(409, "This loop is not running.")
    auto.stop_path(name).touch()
    return {"stopping": True}


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
