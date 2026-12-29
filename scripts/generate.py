"""Generate paintings with a model and save a scored run.

  python scripts/generate.py --run base-15b --method base --per-subject 8
  python scripts/generate.py --run grpo-1 --method grpo --adapter outputs/grpo-1/final --per-subject 8

best_of_n is computed from a base run by scripts/best_of_n.py, not here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from paintcode.arms import ARMS, score_arm
from paintcode.config import load_domain
from paintcode.judge import PairwiseJudge
from paintcode.models import chat_text, load_policy
from paintcode.prompts import build_messages
from paintcode.reward import score_replies
from paintcode.scorer import ClipScorer
from paintcode.store import append, create_run, load_samples, summarize


def load_model(name: str, adapter: str | None, device: str, load_4bit: bool = False):
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    model = load_policy(name, load_4bit, cpu=device == "cpu")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return tok, model.eval()


@torch.no_grad()
def generate(tok, model, messages, n: int, max_new: int, temperature: float,
             top_k: int = 0) -> list[str]:
    text = chat_text(tok, messages)
    inputs = tok([text], return_tensors="pt").to(model.device)
    out = model.generate(**inputs, do_sample=True, temperature=temperature, top_p=0.95, top_k=top_k,
                         num_return_sequences=n, max_new_tokens=max_new,
                         pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--method", required=True, choices=["base", "sft", "grpo", "smoke"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--adapter")
    ap.add_argument("--domain", default="oil_landscape")  # the Kaggle notebooks rely on this
    ap.add_argument("--split", default="all", choices=["train", "heldout", "all"])
    ap.add_argument("--per-subject", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=1800)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8, help="pictures generated at once")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--arm", choices=sorted(ARMS), help="Mithila reward; also stores judge and rule scores")
    ap.add_argument("--judge-url", help="without it only the rules arm can be scored")
    ap.add_argument("--judge-model", default="Qwen/Qwen3-VL-8B-Instruct")
    a = ap.parse_args()
    if a.method in ("sft", "grpo") and not a.adapter:
        ap.error(f"--method {a.method} needs --adapter")
    domain = load_domain(a.domain)
    subjects = {"train": domain.train_subjects, "heldout": domain.heldout_subjects,
                "all": domain.subjects}[a.split]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    tok, model = load_model(a.model, a.adapter, device, a.load_4bit)
    scorer = ClipScorer(domain, device)
    judge = PairwiseJudge(domain, a.judge_url, a.judge_model) if a.arm and a.judge_url else None
    trained_arm = None
    if a.adapter and (log := Path(a.adapter).parent / "args.json").exists():
        trained_arm = json.loads(log.read_text()).get("arm")
    create_run(a.run, a.method, a.domain, a.model, adapter=a.adapter, seed=a.seed,
               per_subject=a.per_subject, temperature=a.temperature,
               max_new_tokens=a.max_new_tokens, top_k=a.top_k, scored_with=a.arm, trained_arm=trained_arm)
    for s in subjects:
        for start in range(0, a.per_subject, a.batch):
            replies = generate(tok, model, build_messages(domain, s), min(a.batch, a.per_subject - start),
                               a.max_new_tokens, a.temperature, a.top_k)
            if a.arm:
                rows, images = score_arm(replies, [s] * len(replies), domain, scorer, a.arm, judge, seed=start)
            else:
                rows, images = score_replies(replies, [s] * len(replies), domain, scorer)
            append(a.run, rows, images, replies)
            print(s, [r["reward"] and round(r["reward"], 3) for r in rows], [r["reason"] for r in rows if not r["valid"]], flush=True)
    print(summarize(load_samples(a.run)))


if __name__ == "__main__":
    main()
