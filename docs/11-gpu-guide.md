# 11. GPU guide (branch `gpu-compare`)

This branch adds prompt **v2** (one worked example) and a comparison of base models. `main` is unchanged, and prompt v1 is the same text.
The comparison was started on Kaggle on 2026-12-01; see the progress log for the result.

## What it compares
| | v1, current prompt | v2, with example |
|---|---|---|
| Qwen2.5-Coder-1.5B (Apache-2.0) | `cmp-15b-v1` | `cmp-15b-v2` |
| Qwen3.5-2B (Apache-2.0) | `cmp-q35-2b-v1` | `cmp-q35-2b-v2` |
| Qwen2.5-Coder-3B, only with `--include-3b` | `cmp-3b-v1` | `cmp-3b-v2` |

24 paintings each, train subjects only. The 3B has the non-commercial **Qwen Research License**. Using it means accepting it, so the user
must read and decide: https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct/blob/main/LICENSE

## A. Kaggle (tested route for T2 and T3)
1. `git switch gpu-compare`, then pack only what the GPU needs (a full 20 MB zip got stuck):
   `git archive --format=zip -o /tmp/paintcode.zip HEAD src scripts domains data training pyproject.toml README.md AGENTS.md`
   Upload it as a **new version** of the private dataset and confirm "Replace files".
2. Import `training/kaggle_t3c_compare.ipynb`, GPU T4 x2, Internet on, Save & Run All.
3. Download `results.zip`, then `unzip -n results.zip` in the repository root.

## B. Your own NVIDIA GPU or a lab computer (not tested)
Do not use `uv sync` there: it installs the CPU build of torch. Needs Linux, Python 3.10-3.13, a recent NVIDIA driver, 10 GB of GPU memory or more.
With less than 10 GB (RTX 4050 laptop: 6 GB), use guide 14 instead.
```bash
git clone -b gpu-compare https://github.com/dahalkeyrun/paint-with-code.git && cd paint-with-code
python3 -m venv .venv-gpu && . .venv-gpu/bin/activate
pip install torch torchvision                      # CUDA build on Linux
pip install -r training/requirements-kaggle.txt pillow numpy
pip install --no-deps -e .
python scripts/gpu_compare.py --check              # must end with READY
python scripts/gpu_compare.py
```
The clone works only after this branch was pushed, and needs access to the private repository.

## C. Google Colab (not tested)
Runtime > T4 GPU. Upload `paintcode.zip` in the Files panel, then in one cell:
```
!unzip -q paintcode.zip -d paintcode
%cd paintcode
!pip install -q -r training/requirements-kaggle.txt && pip install -q --no-deps -e .
!python scripts/gpu_compare.py --check && python scripts/gpu_compare.py
!zip -q -r /content/results.zip results/runs results/reports
```
Download `results.zip` from the Files panel before the session ends.

## Output
`results/reports/gpu_compare_cmp.json` (table), one contact sheet PNG per run **including rejected samples**, and logs.

## Result (2026-12-01)
See the progress log. Follow-up: one model and prompt with a higher limit, guide 14 step A.

## Choosing
Look at valid rate, mean reward, copied share and the pictures. **The user** picks. Aim: the subject is recognisable in at least a quarter
of the pictures. A high `copied_share` means the model copies the example: do not choose it for its reward.
If nothing is good enough, ask the user about SFT on example drawings.

## Do not
Call these runs results, choose by looking only at the best pictures, change the gate or scorer to help a model, or merge this branch
into `main` before the user decides.

## If it fails
| Message | Do |
|---|---|
| `STOP: no GPU` | `--check`; on Kaggle choose T4 x2 |
| `STOP: unfinished runs` | new `--prefix`, for example `--prefix cmp2` |
| out of memory | `--per-subject 2 --prefix cmp2` |
| nan or inf probabilities (Qwen3.5 in fp16) | report it; do not change precision without asking |
