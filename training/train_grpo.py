"""GRPO training. Run on a GPU (Kaggle T4). See docs/05-kaggle-guide.md.

Every step is saved under outputs/<run>/rollouts/ so it can be shown in the web app.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # Trainer would use DataParallel on 2 GPUs

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

from paintcode.config import load_domain  # noqa: E402
from paintcode.prompts import VERSIONS, build_messages  # noqa: E402
from paintcode.reward import score_replies  # noqa: E402
from paintcode.scorer import ClipScorer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--domain", default="oil_landscape")
    ap.add_argument("--subject", help="train on one subject only (30-step test)")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--max-completion-length", type=int, default=1800)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--save-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--prompt", default="v1", choices=VERSIONS)
    ap.add_argument("--scorer-device", choices=["cpu", "cuda"], help="default: cpu on GPUs under 10 GB")
    ap.add_argument("--cpu-smoke", action="store_true", help="tiny CPU check of the code path only")
    a = ap.parse_args()

    if not a.cpu_smoke and not torch.cuda.is_available():
        ap.error("no GPU. Use Kaggle or Colab, or --cpu-smoke to test the code path")
    out = Path("outputs") / a.run
    if out.exists() and not a.resume:
        ap.error(f"{out} exists; choose a new --run or pass --resume")
    domain = load_domain(a.domain)
    if domain.status != "active":
        ap.error(f"domain {domain.name} is not ready")
    subjects = [a.subject] if a.subject else list(domain.train_subjects)
    if not set(subjects) <= set(domain.train_subjects):
        ap.error("subject must be one of the domain's TRAIN subjects")  # never train on held-out
    device = "cpu" if a.cpu_smoke else "cuda"
    small = device == "cuda" and torch.cuda.get_device_properties(0).total_memory < 10 * 2**30
    scorer = ClipScorer(domain, a.scorer_device or ("cpu" if small else device))
    # bf16 where the hardware has it (RTX 30/40), else fp16 (T4)
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    (out / "rollouts").mkdir(parents=True, exist_ok=True)

    def paint_reward(prompts, completions, subject, trainer_state=None, **_):
        replies = [c[0]["content"] for c in completions]
        rows, images = score_replies(replies, subject, domain, scorer)
        step = trainer_state.global_step if trainer_state else 0
        with open(out / "rollouts" / "samples.jsonl", "a") as f:
            for i, (row, img, reply) in enumerate(zip(rows, images, replies)):
                rec = {**row, "step": step, "reply": reply, "image": None}
                if img is not None:
                    rec["image"] = f"s{step:04d}_{i}.png"
                    img.save(out / "rollouts" / rec["image"])
                f.write(json.dumps(rec) + "\n")
        rewards = [r["reward"] for r in rows]
        print(f"step {step} valid {sum(r['valid'] for r in rows)}/{len(rows)} "
              f"mean {sum(rewards) / len(rewards):.3f}", flush=True)
        return rewards

    count = max(a.steps, len(subjects))
    data = Dataset.from_list([{"prompt": build_messages(domain, s, a.prompt), "subject": s}
                              for s in (subjects[i % len(subjects)] for i in range(count))])
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.float32 if a.cpu_smoke else torch.bfloat16 if bf16 else torch.float16)
    cfg = GRPOConfig(
        output_dir=str(out), max_steps=a.steps, seed=a.seed,
        per_device_train_batch_size=1 if not a.cpu_smoke else a.generations,
        gradient_accumulation_steps=a.generations if not a.cpu_smoke else 1,
        num_generations=a.generations, max_completion_length=a.max_completion_length,
        temperature=a.temperature, top_p=0.95, top_k=0,
        learning_rate=a.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=5,
        scale_rewards="none", fp16=not a.cpu_smoke and not bf16, bf16=bf16,
        gradient_checkpointing=not a.cpu_smoke, use_cpu=a.cpu_smoke,
        logging_steps=1, save_steps=a.save_steps, save_total_limit=3, report_to="none")
    trainer = GRPOTrainer(
        model=model, reward_funcs=paint_reward, args=cfg, train_dataset=data, processing_class=tok,
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear",
                               task_type="CAUSAL_LM"))
    trainer.train(resume_from_checkpoint=a.resume)
    trainer.save_model(str(out / "final"))
    if device == "cuda":
        print(f"peak GPU MiB {torch.cuda.max_memory_allocated() / 2**20:.0f}")
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))


if __name__ == "__main__":
    main()
