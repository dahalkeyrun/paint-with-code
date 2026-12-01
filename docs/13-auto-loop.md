# 13. Automatic loop on an RTX 4050 laptop (branch `gpu-compare`)

One command paints, scores, learns and repeats until a stop rule. The **Live** page shows new pictures and scores by itself.
**Not tested on an RTX 4050 yet.** See the progress log for what was tested.

## Each round
1. Paint every **train** subject, 8 pictures each, with the newest adapter.
2. Gate and CLIP score each picture (the same reward as everywhere). Rejected = 0.
3. SFT from the base model on the 4 best different drawings per subject of all rounds so far.

This is repeated best-of-N + SFT. It is **not RL**. Runs are saved as training samples and stay out of Compare, Rate and Check scorer.
Held-out subjects, held-out paintings and DINOv2 are never used. The loop does not write human ratings.
GRPO stays on Kaggle: T2 used 7.2 GB, and the laptop GPU has 6 GB.

## Install (once)
Needs Python 3.10-3.13 and a recent NVIDIA driver. Do not use `uv sync` there: it installs the CPU build of torch.
```bash
git clone -b gpu-compare https://github.com/dahalkeyrun/paint-with-code.git && cd paint-with-code
python -m venv .venv-gpu
. .venv-gpu/bin/activate            # Windows PowerShell: .venv-gpu\Scripts\Activate.ps1
pip install torch torchvision       # Windows: choose the CUDA command on https://pytorch.org/get-started/locally/
pip install -r training/requirements-kaggle.txt pillow numpy
pip install -e ".[web]"
python scripts/auto_loop.py --check # must end with READY
```
Plug in the charger, use performance mode, close games and browsers that use the NVIDIA GPU.

## Run
```bash
python scripts/auto_loop.py --run auto-try --per-subject 2 --max-rounds 2   # first: a short test
python scripts/auto_loop.py --run auto-1                                    # then: the real one
python scripts/auto_loop.py --run auto-1 --resume                           # continue after a stop or crash
```
Open http://127.0.0.1:8000/#live. Stop with the button (after the current batch) or Ctrl+C.
Choose the prompt with `--prompt v2` after the comparison (guide 11). Settings are saved at the start and kept by `--resume`.

## When it stops
| Rule | Default |
|---|---|
| mean reward of a whole round reaches the target | 0.45. The best cheat drawing on new seeds got 0.398 |
| no rise of 0.01 | 4 rounds |
| round and time limits | 20 rounds, 10 h (checked between rounds) |
| over half of the valid pictures are identical | at once. Reported as collapsed, even with a high reward |
| no valid picture | at once |

The target may never be reached. `base-try1` had a mean of 0.078. "No progress" is then the true outcome; report it.

## Reading it
CLIP picks the pictures **and** gives the score, so a rising score is expected and proves little. Look at the pictures.
For a claim, make an evaluation run with the adapter (new name, after the freeze) and follow `06-evaluation.md`:
`python scripts/generate.py --run NAME --method sft --adapter outputs/auto-1-r05/final --per-subject 16`

## If it fails
| Message | Do |
|---|---|
| `NOT READY: no NVIDIA GPU` | driver, or the CPU build of torch |
| out of GPU memory while painting | it halves the batch by itself; `--batch 2` in a new run if it fails anyway |
| out of GPU memory while learning | close other GPU programs, `--resume`; then the 0.5B model in a new run |
| `a loop is already running` | another window runs it |
| `failed` | the log is in `outputs/auto/NAME-logs/` |
| the Live page says running, but the computer restarted | `--resume` |
