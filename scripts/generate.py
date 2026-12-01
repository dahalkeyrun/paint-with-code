"""Generate paintings with a model and save a scored run.

  python scripts/generate.py --run base-15b --method base --per-subject 8
  python scripts/generate.py --run grpo-1 --method grpo --adapter outputs/grpo-1/final --per-subject 8

best_of_n is computed from a base run by scripts/best_of_n.py, not here.
"""
from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from paintcode.config import load_domain
from paintcode.prompts import VERSIONS, build_messages
from paintcode.reward import score_replies
from paintcode.scorer import ClipScorer
from paintcode.store import append, create_run, load_samples, summarize


def load_model(name: str, adapter: str | None, device: str):
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    # bf16 where the hardware has it (and on CPU, for half the RAM), else fp16 (T4)
    bf16 = device == "cpu" or torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return tok, model.eval()


@torch.no_grad()
def generate(tok, model, messages, n: int, max_new: int, temperature: float) -> list[str]:
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)  # ignored by models without it
    inputs = tok([text], return_tensors="pt").to(model.device)
    out = model.generate(**inputs, do_sample=True, temperature=temperature, top_p=0.95, top_k=0,
                         num_return_sequences=n, max_new_tokens=max_new,
                         pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--method", required=True, choices=["base", "sft", "grpo", "smoke"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--adapter")
    ap.add_argument("--domain", default="oil_landscape")
    ap.add_argument("--split", default="all", choices=["train", "heldout", "all"])
    ap.add_argument("--per-subject", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=1800)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", default="v1", choices=VERSIONS)
    ap.add_argument("--batch", type=int, help="pictures written at once; default: all, or 4 on GPUs under 10 GB")
    ap.add_argument("--scorer-device", choices=["cpu", "cuda"], help="default: cpu on GPUs under 10 GB")
    a = ap.parse_args()
    if a.per_subject < 1 or (a.batch is not None and a.batch < 1):
        ap.error("--per-subject and --batch must be at least 1")
    if a.method in ("sft", "grpo") and not a.adapter:
        ap.error(f"--method {a.method} needs --adapter")
    domain = load_domain(a.domain)
    subjects = {"train": domain.train_subjects, "heldout": domain.heldout_subjects,
                "all": domain.subjects}[a.split]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    tok, model = load_model(a.model, a.adapter, device)
    small = device == "cuda" and torch.cuda.get_device_properties(0).total_memory < 10 * 2**30
    scorer = ClipScorer(domain, a.scorer_device or ("cpu" if small else device))
    batch = a.batch or (min(4, a.per_subject) if small else a.per_subject)
    create_run(a.run, a.method, a.domain, a.model, adapter=a.adapter, seed=a.seed,
               prompt=a.prompt, dtype=str(model.dtype), scorer_device=scorer.device, batch=batch, per_subject=a.per_subject, temperature=a.temperature,
               max_new_tokens=a.max_new_tokens)
    for s in subjects:
        for start in range(0, a.per_subject, batch):
            replies = generate(tok, model, build_messages(domain, s, a.prompt), min(batch, a.per_subject - start),
                               a.max_new_tokens, a.temperature)
            rows, images = score_replies(replies, [s] * len(replies), domain, scorer)
            append(a.run, rows, images, replies)
            print(s, [round(r["reward"], 3) for r in rows], [r["reason"] for r in rows if not r["valid"]], flush=True)
    if device == "cuda":
        print(f"peak GPU MiB {torch.cuda.max_memory_allocated() / 2**20:.0f}")
    print(summarize(load_samples(a.run)))


if __name__ == "__main__":
    main()
