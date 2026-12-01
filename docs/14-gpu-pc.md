# 14. Working on the GPU PC (RTX 4050 laptop, 6 GB, 16 GB RAM)

The user decided on 2026-12-01 that all tests and work happen here. Kaggle (`05-kaggle-guide.md`) is the fallback if 6 GB is not enough.
**Nothing here has run on that computer yet.** Use branch `gpu-compare`. Replace `uv run python` by `python` in other guides.
Write every real number and every failure in `02-progress.md`.

## 1. Set up (once)
Needs git, Python 3.10-3.13 and an NVIDIA driver that supports CUDA 12.8.
```bash
git clone -b gpu-compare https://github.com/dahalkeyrun/paint-with-code.git && cd paint-with-code
python scripts/setup_gpu.py          # must end with SETUP OK
. .venv-gpu/bin/activate             # Windows PowerShell: .venv-gpu\Scripts\Activate.ps1
python scripts/preflight.py          # must end with OK to commit. Windows: first  $env:PYTHONUTF8=1
```
Plug in the charger and close programs that use the NVIDIA GPU. Later: `git pull`, then `python scripts/setup_gpu.py` again.

## 2. Order of work
| Step | Command | Who decides |
|---|---|---|
| A. Token-limit test | `python scripts/gpu_compare.py --models q35-2b --prompts v2 --max-new-tokens 2600 --prefix cmp26` | user picks model, prompt and limit |
| B. Loop, short | `python scripts/auto_loop.py --run auto-try --per-subject 2 --max-rounds 2` + CHOICE | |
| C. Loop, real | `python scripts/auto_loop.py --run auto-1` + CHOICE | |
| D. Freeze | `python scripts/preflight.py --freeze`, commit | **user approves** |
| E. Baseline T3 | `python scripts/generate.py --run base-15b --method base --per-subject 16` + CHOICE | |
| F. T4 | `python -m web.app`, page Check scorer | **user answers** |
| G. GRPO, one step | `python training/train_grpo.py --run k-test2 --steps 1 --generations 4` + CHOICE | |
| H. GRPO T5 | `python training/train_grpo.py --run k-30 --steps 30 --subject "a sunset over mountains"` + CHOICE | user, T6 |
| I. GRPO T7a or SFT T7b | `--run grpo-1 --steps 100`, or `training/train_sft.py --source base-15b --run sft-1 --max-length 4000` + model and prompt | |
| J. Evaluation T8 | `06-evaluation.md` | people rate |

CHOICE = the same three values everywhere, for example `--model Qwen/Qwen3.5-2B --prompt v2 --max-new-tokens 2600`.
For `train_grpo.py` the third one is called `--max-completion-length`; `train_sft.py` has no such limit. After step E nothing in CHOICE may change.
The run name `base-15b` is kept in other guides; use a name that fits the model and the same name in every later command.
Skip B and C if time is short: they are not needed for the report. Deadline: Sunday 6 December 2026.

## 3. What is different from Kaggle
- On GPUs under 10 GB: CLIP scores on the CPU, and `generate.py` writes 4 pictures at a time. Batch and scorer device are saved in `meta.json`.
- Training uses bf16 (T4: fp16). Numbers from the two computers are therefore not from the same setup. Do not mix them in one comparison.
- GRPO: T2 used 7.2 GB **with CLIP on the GPU**. Without it, 6 GB may be enough. Not known.

## 4. If GPU memory runs out
Write down the error. Change one thing: painting `--batch 2` then `--batch 1`; GRPO `--max-completion-length 1200`, then `--generations 4`;
then the 1.5B instead of the 2B. Same limits for every method. If GRPO still does not fit, use Kaggle for GRPO and say so.

## 5. Send results back
Commit real runs soon: `git add -f results/runs/NAME`, preflight, commit, push if the user asked. Never commit adapters (`outputs/`).
The `cmp-*` runs and `base-try1` are in git without pictures; `setup_gpu.py` redraws them from the code.
