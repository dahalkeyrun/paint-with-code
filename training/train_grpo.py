"""GRPO training. Run on a GPU, on the HPC with hpc/train.sh.

--arm judge|rules|both uses the Mithila rewards in arms.py; without it the CLIP reward is used.

Every step is saved under outputs/<run>/rollouts/ so it can be shown in the web app.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # Trainer would use DataParallel on 2 GPUs

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

from paintcode.arms import ARMS, score_arm  # noqa: E402
from paintcode.config import load_domain  # noqa: E402
from paintcode.judge import PairwiseJudge  # noqa: E402
from paintcode.models import chat_text, load_policy  # noqa: E402
from paintcode.prompts import build_messages  # noqa: E402
from paintcode.reward import score_replies  # noqa: E402
from paintcode.scorer import ClipScorer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--domain", default="oil_landscape")  # the Kaggle notebooks rely on this
    ap.add_argument("--subject", help="train on one subject only (30-step test)")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--max-completion-length", type=int, default=1800)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--save-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=0, help="20 is what the Qwen3.5 model card settings use")
    ap.add_argument("--arm", choices=sorted(ARMS))
    ap.add_argument("--judge-url", default="http://127.0.0.1:8100/v1")
    ap.add_argument("--judge-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--load-4bit", action="store_true", help="for GPUs too small for the full weights")
    ap.add_argument("--resume", action="store_true")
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
    scorer = ClipScorer(domain, device)
    judge = PairwiseJudge(domain, a.judge_url, a.judge_model) if a.arm and ARMS[a.arm][0] else None
    (out / "rollouts").mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))

    def paint_reward(prompts, completions, subject, trainer_state=None, **_):
        replies = [c if isinstance(c, str) else c[0]["content"] for c in completions]
        step = trainer_state.global_step if trainer_state else 0
        if a.arm:
            # with gradient accumulation the seed must be shared by the whole step
            rows, images = score_arm(replies, subject, domain, scorer, a.arm, judge, seed=a.seed * 100_000 + step)
        else:
            rows, images = score_replies(replies, subject, domain, scorer)
        with open(out / "rollouts" / "samples.jsonl", "a") as f:
            for i, (row, img, reply) in enumerate(zip(rows, images, replies)):
                rec = {**row, "step": step, "reply": reply, "image": None}
                if img is not None:
                    rec["image"] = f"s{step:04d}_{i}.png"
                    img.save(out / "rollouts" / rec["image"])
                f.write(json.dumps(rec) + "\n")
        rewards = [r["reward"] for r in rows]
        known = [r for r in rewards if r is not None]
        print(f"step {step} valid {sum(r['valid'] for r in rows)}/{len(rows)} "
              f"mean {sum(known) / max(1, len(known)):.3f} not judged {len(rewards) - len(known)}", flush=True)
        return rewards

    count = max(a.steps, len(subjects))
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    data = Dataset.from_list([{"prompt": chat_text(tok, build_messages(domain, s)), "subject": s}
                              for s in (subjects[i % len(subjects)] for i in range(count))])
    model = load_policy(a.model, a.load_4bit, a.cpu_smoke)
    bf16 = not a.cpu_smoke and torch.cuda.is_bf16_supported(including_emulation=False)
    cfg = GRPOConfig(
        output_dir=str(out), max_steps=a.steps, seed=a.seed,
        per_device_train_batch_size=1 if not a.cpu_smoke else a.generations,
        gradient_accumulation_steps=a.generations if not a.cpu_smoke else 1,
        num_generations=a.generations, max_completion_length=a.max_completion_length,
        temperature=a.temperature, top_p=0.95, top_k=a.top_k,
        learning_rate=a.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=5,
        scale_rewards="none", fp16=not a.cpu_smoke and not bf16, bf16=bf16,
        gradient_checkpointing=not a.cpu_smoke, use_cpu=a.cpu_smoke,
        logging_steps=1, save_steps=a.save_steps, save_total_limit=3, report_to="none")
    trainer = GRPOTrainer(
        model=model, reward_funcs=paint_reward, args=cfg, train_dataset=data, processing_class=tok,
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear",
                               task_type="CAUSAL_LM"))
    # A LoRA list that misses most layers trains almost nothing, and the run still looks normal.
    trained = {m.group(1) for n, p in trainer.model.named_parameters()
               if p.requires_grad and "visual" not in n and (m := re.search(r"layers\.(\d+)\.", n))}
    text_cfg = model.config.get_text_config()
    print(f"LoRA reaches {len(trained)} of {text_cfg.num_hidden_layers} layers, "
          f"{sum(p.numel() for p in trainer.model.parameters() if p.requires_grad):,} trained parameters", flush=True)
    if len(trained) != text_cfg.num_hidden_layers:
        raise RuntimeError("LoRA misses some layers")
    trainer.train(resume_from_checkpoint=a.resume)
    trainer.save_model(str(out / "final"))
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))


if __name__ == "__main__":
    main()
