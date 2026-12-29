# Running on the HPC

`bash hpc/probe.sh > probe.txt` lists the GPU, scheduler, limits and software of a node. It only reads.
Run it on the login node and again inside a GPU job.

## Main model: Qwen/Qwen3.5-35B-A3B (user's choice, 2026-12-30)
35B parameters in total, about 3B active per token (mixture of experts), Apache-2.0. [Model card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B).

- [Narreddi's post](https://surya.website/rling-qwen-to-paint-with-code) says Qwen only in its address; the text gives no size.
  "Qwen 3.5 35B" for that work comes from [Simon Willison](https://simonwillison.net/2026/Aug/25/pelican-watercolor/).
- [Paniego's reproduction](https://huggingface.co/blog/train-to-paint-with-code) states this exact model. Copy its settings first:
  one H200, bf16, LoRA on all linear layers, learning rate 5e-5, constant with 5 warmup steps, `scale_rewards="none"`, 8 pictures per step.
- Lesson from it: a hand-written LoRA layer list reached only 10 of 40 layers. Check which layers are really trained.

## GPU memory (calculated, not tested)
Weights in bf16: about 36B x 2 bytes = 72 GB, before training memory.

| GPU | Can it train the 35B model? |
|---|---|
| H200, 141 GB | yes, shown by the reproduction |
| 2 x 80 GB or more | probably, model split over both |
| 1 x 80 GB | very tight |
| 48 GB | only in 4-bit; must test that this model's fused expert layers can be compressed for training |
| 24 GB or less | no; use a smaller Qwen instead |

## Time (estimates, nothing measured on our side yet)
The reproduction took 15-18 min per step on one H200, 70-80% of it browser rendering. Our SVG renders in about 0.03 s,
which leaves 3-5.4 min per step. One run is 110 steps x 8 pictures.

| Stage | What | H200 hours |
|---|---|---|
| Check | `validate`, then 10 training steps | 1-2 |
| **Quick look** | 1 reward (judge + rules), 1 seed, plus pictures from the untrained model | 10-15 |
| Three rewards | 3 rewards x 1 seed, plus pictures | 25-40 |
| **Paper set** | 3 rewards x 3 seeds, best-of-N, evaluation, failed runs | 100-180 |

Days of non-stop running. Queue time is extra. Rows other than H200 are scaled by a guess of the GPU's speed.

| Hardware | Model | Quick look | Paper set |
|---|---|---|---|
| 8 x H100 80 GB or H200 | 35B | half a day | 1.5-3 days (3-4 runs at once) |
| 4 x H100 80 GB | 35B | half a day | 4-8 days (one run on 2-3 GPUs, judge on the last) |
| 1 x H200 141 GB | 35B, judge shares the GPU | half a day | 4-8 days |
| 2 x H100 80 GB | 35B: tight, one GPU trains and one judges; the rules reward can use both | about 1 day, if it fits | 5-10 days |
| 4 x A100 80 GB | 35B | about 1 day | 8-15 days |
| 48 GB cards (L40S, A6000) | 35B only in 4-bit: must be tested | 2-3 days | 2-4 weeks |
| 1 x 24 GB (RTX 3090, 4090) | 1.5B, not 35B | half a day | about 4 days |
| Kaggle T4, 30 h a week | 1.5B, not 35B | about 2 weeks | 14 weeks |
| This laptop | cannot train | - | - |

The 10-step check gives the real minutes per step. Replace these tables with it before starting long runs.

## Steps
```bash
bash hpc/probe.sh > probe.txt            # what does the machine have?
bash hpc/setup.sh                        # once, on a node with internet; about 150 GB
sbatch hpc/job.sh validate               # must pass before training
sbatch hpc/job.sh train both 0 10        # memory, seconds per step, LoRA reaches every layer
sbatch hpc/job.sh sample base-35b base   # untrained model, 32 pictures x 8 subjects
sbatch hpc/job.sh train both 0           # quick look: 110 steps
sbatch hpc/job.sh sample both-s0 grpo outputs/mithila-both-s0-110st/final
```
- A stopped `train` job continues from its last checkpoint when the same command is sent again.
- With 2 or more GPUs the last one runs the judge. With one GPU the judge takes a part of it (`JUDGE_MEMORY`).
- Change the `#SBATCH` lines to fit the machine. For 4-bit: `EXTRA=--load-4bit`. For a small model: `MODEL=Qwen/Qwen2.5-Coder-1.5B-Instruct MAX_TOKENS=1800`.
- **Never run on a GPU yet:** `setup.sh`, `job.sh`, the judge server, the 35B model and 4-bit.
