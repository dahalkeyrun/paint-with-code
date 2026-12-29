# training

| File | Job | Tested |
|---|---|---|
| `train_grpo.py` | GRPO with LoRA | one step on a Kaggle T4 (T2); learning not tested |
| `kaggle_t2.ipynb` | the T2 notebook | executed once, passed |
| `train_sft.py` | fallback: SFT on best-of-N samples | CPU smoke only, 1 step |
| `kaggle_t3.ipynb` | T3 step 1, validity check | submitted 2026-12-01, see the progress log |
| `kaggle_t3b`, `t5`, `t7a`, `t7b` | one notebook per later task | never executed; only their syntax and options are tested |
| `make_notebooks.py` | writes those four | edit this, not the notebooks |
| `requirements-hpc.txt` | versions for the HPC, installed by `hpc/setup.sh` | not installed yet |
| `requirements-kaggle.txt` | pinned versions | worked on Kaggle in T2 |

Do
- HPC and the 35B model: follow `hpc/README.md`. Kaggle and the 1.5B model: follow `docs/05-kaggle-guide.md`. Run the 1-step test, then 30 steps, then the long run.
- Kaggle: use one GPU (`CUDA_VISIBLE_DEVICES=0` is the default; `hpc/job.sh` sets its own). Two visible GPUs make Trainer use DataParallel.
- Precision is chosen by the script: bf16 where the GPU has it, else fp16.
- Save every 10 steps and download `outputs/` before the session ends.
- Look at the pictures, not only the reward.

Do not
- Train with held-out subjects (the script refuses).
- Change several settings at once, or start the long run before the 30-step check passes.
- Report a reward curve as proof of better art.

If out of memory, change one thing at a time, in this order: `--max-completion-length 1200`, then
`--generations 4`, then the 0.5B model. Record the change. If `grad_norm` is nan, stop and report it.
