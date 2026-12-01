"""Fallback: SFT on the model's own best samples (best-of-N + SFT).

This is not RL and must not be reported as GRPO.
  python training/train_sft.py --source base-15b --run sft-1
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse  # noqa: E402
from collections import defaultdict  # noqa: E402

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

from paintcode.config import load_domain  # noqa: E402
from paintcode.prompts import VERSIONS, build_messages  # noqa: E402
from paintcode.store import load_meta, load_samples  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--top", type=int, default=4, help="best samples kept per train subject")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--prompt", default="v1", choices=VERSIONS)
    ap.add_argument("--max-length", type=int, default=3000, help="prompt plus drawing, in tokens")
    ap.add_argument("--unique", action="store_true", help="count identical drawings of one subject once")
    ap.add_argument("--no-checkpoints", action="store_true", help="save only the final adapter")
    ap.add_argument("--cpu-smoke", action="store_true")
    a = ap.parse_args()
    if not a.cpu_smoke and not torch.cuda.is_available():
        ap.error("no GPU")
    domain = load_domain(load_meta(a.source)["domain"])
    by = defaultdict(list)
    for s in load_samples(a.source):
        if s["valid"] and s["subject"] in domain.train_subjects:  # held-out never enters training
            by[s["subject"]].append(s)
    if a.unique:
        by = {k: list({s["svg"]: s for s in v}.values()) for k, v in by.items()}
    rows = [{"prompt": build_messages(domain, subj, a.prompt),
             "completion": [{"role": "assistant", "content": s["svg"]}]}
            for subj, ss in by.items()
            for s in sorted(ss, key=lambda s: -s["reward"])[:a.top]]
    if not rows:
        ap.error("no valid training samples in the source run")
    print(f"{len(rows)} training examples")
    tok = AutoTokenizer.from_pretrained(a.model)
    # bf16 where the hardware has it (RTX 30/40), else fp16 (T4)
    bf16 = not a.cpu_smoke and torch.cuda.is_bf16_supported(including_emulation=False)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.float32 if a.cpu_smoke else torch.bfloat16 if bf16 else torch.float16)
    cfg = SFTConfig(
        output_dir=f"outputs/{a.run}", num_train_epochs=a.epochs, max_steps=1 if a.cpu_smoke else -1,
        per_device_train_batch_size=1, gradient_accumulation_steps=4, learning_rate=1e-4,
        max_length=a.max_length, fp16=not a.cpu_smoke and not bf16, bf16=bf16, use_cpu=a.cpu_smoke,
        gradient_checkpointing=not a.cpu_smoke, logging_steps=1, report_to="none",
        save_strategy="no" if a.no_checkpoints else "steps")
    trainer = SFTTrainer(
        model=model, args=cfg, train_dataset=Dataset.from_list(rows), processing_class=tok,
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
    trainer.train()
    trainer.save_model(f"outputs/{a.run}/final")
    if not a.cpu_smoke:
        print(f"peak GPU MiB {torch.cuda.max_memory_allocated() / 2**20:.0f}")


if __name__ == "__main__":
    main()
