# 2. Progress log (newest first)

## 2026-12-01 - comparison result, and all work moves to the GPU PC

Kaggle `paintcode-t3c` version 1: success, 1414 s, T4 x2, 24 samples per run. Files: `results/reports/gpu_compare_cmp*`, runs `cmp-*`.

| Run | Valid | Mean reward (rejected 0) | Best | 20-35 shapes | Copied share |
|---|---|---|---|---|---|
| cmp-15b-v1 | 14 | 0.068 | 0.380 | 0 | 0.000 |
| cmp-15b-v2 | 11 | 0.103 | 0.486 | 2 | 0.175 |
| cmp-q35-2b-v1 | 7 | 0.039 | 0.373 | 2 | 0.000 |
| cmp-q35-2b-v2 | 12 | 0.125 | 0.428 | 8 | 0.133 |

- All four contact sheets were looked at by the agent: about 2-3 of 24 recognisable in cmp-q35-2b-v2, fewer elsewhere. Below the aim of a quarter.
  **The user has not judged them.** Small gaps may be chance.
- Copies of the example: the two q35 fields with 0.37 and 0.26 share 82% and 69% of their shapes with it. 15b-v2 rivers (0.49, 0.44): 29% and 47%.
- All q35 rejections (17 and 12) were cut off at 1800 tokens. A rough check found a loop in 1 of 29, so the limit seems too low for it.
- Prompt length: v1 about 210 tokens, v2 about 1230. Peak GPU 5955 and 7237 MiB on the two T4s, with CLIP on the GPU.
- The user asked to continue on the GPU PC only. Prepared, **not run**: the 2600-token test (`14-gpu-pc.md` step A). It is not a frozen choice.
- Changed: `setup_gpu.py`; `--batch` and CPU scoring in `generate.py`; `--models`, `--prompts` in `gpu_compare.py`; CPU scoring and bf16 in
  `train_grpo.py`; `--max-length` in `train_sft.py` (3000 tokens would cut v2 drawings; the loop now uses its limit + 1400).
  Prompts, gate, renderer, scorer and reward are unchanged.
- Checked on CPU with a tiny random Qwen3.5: one SFT step, generate with that adapter in batches, one GRPO step. These show the code runs, not learning.
- The runs `cmp-*` and `base-try1` are in git without pictures, to keep the repository small.
- Not tested: the GPU PC, `setup_gpu.py` installing on a real NVIDIA machine, Windows.

## 2026-12-01 - automatic loop for an RTX 4050 laptop (branch `gpu-compare`)

- The user asked for painting, scoring, learning and the feed to run by themselves. Added `scripts/auto_loop.py`, `src/paintcode/auto.py`,
  a Live page and `docs/13-auto-loop.md`. It is repeated best-of-N + SFT, **not RL**. GRPO stays on Kaggle (T2: 7.2 GB, laptop GPU: 6 GB).
- Gate, renderer, scorer, reward, prompts and domain file are unchanged. `generate.py` now scores on the CPU if the GPU has under 10 GB, and
  `train_sft.py` uses bf16 where the GPU has it (T4: still fp16) and got `--unique` and `--no-checkpoints`.
- 96 tests pass; the new ones use fake painting and learning.
- CPU code path test in a throwaway copy, Qwen2.5-Coder-0.5B, 2 per subject, 900 tokens, **one** SFT step. Round 0: 9 of 12 valid, mean 0.089.
  Round 1 with the adapter: 8 of 12 painted, 5 valid, mean 0.059, then stopped because it was slow. Too few samples, **no sign of improvement**.
- Kill and `--resume` in the middle of a round worked; the first 12 samples stayed byte-identical. Live page viewed in light and dark.
- **Scorer warning:** a purple disc with a green disc got 0.34 for "snowy mountains", the best score of round 0. The loop would learn from it.
- The loop did not reach a stop rule with a real model (only in tests). Out-of-memory fallback and the Stop button in a browser: not tested.
- **Not tested: any NVIDIA GPU, so memory, speed and `--check` on an RTX 4050 are unknown. Windows not tested.**
- `git pull` over SSH failed (publickey). `git ls-remote` over the `gh` login showed no new remote commits on `gpu-compare`.

## 2026-12-01 - optimization, score-preserving only

See `12-optimization.md` for measurements. Scorer start 39.4 s to 0.4 s, repeated scoring 43.6 s to 7.2 s, differences about 1e-6.
A first attempt (embedding cache alone) barely helped, because the real cost was network checks. 80 tests pass. Branch `gpu-compare` only.
The Kaggle watcher stopped because the browser disconnected.

## 2026-12-01 - comparison started on Kaggle

- Dataset version 2 (private, 5 MB: src, scripts, domains, data, training, pyproject) from commit ca3fd85. A 20 MB upload got stuck, so
  web, docs and results were left out; the GPU code does not need them.
- Notebook `paintcode-t3c` version 1 started at once. `--check` printed READY: 2 x T4, 14.6 GB, no bf16. Two jobs run in parallel.
- **No result yet.** The 3B model is not included.

## 2026-12-01 - branch `gpu-compare` made

- The user asked for a branch that can run on a GPU before the comparison. It adds prompt v2, `scripts/gpu_compare.py`,
  `training/kaggle_t3c_compare.ipynb` and `docs/11-gpu-guide.md`. Prompt v1 has the same hash as on `main`.
- Checked on CPU only: the whole flow with a tiny random model (12 samples, all invalid as expected), rerun skips finished runs,
  a missing model is reported as failed, no GPU stops cleanly. 77 tests pass. **Not run on a GPU yet.**
- Qwen2.5-Coder-3B is opt-in, because its research licence is accepted by using it.

## 2026-12-01 - T3 step 1 result: validity passes, pictures do not

Kaggle `paintcode-t3` version 1 left the queue and ran 792.6 s on T4 x2. Run `base-try1`, method `smoke`, 48 samples, code 16b44d0, seed 0.
It is in the local app, not in git. Pictures were redrawn with the new texture; scores are from Kaggle.

| Measure | Value |
|---|---|
| Valid | 32 of 48 (66.7%); rough 95% range 53-78% |
| Mean reward, rejected as 0 | 0.078; best 0.40 |
| Style, subject, reference (valid only) | 0.106, 0.094, 0.068 |
| Valid per subject (of 8) | sunset 5, river 5, sea 5, field 6, forest 6, snow 5 |
| Shapes in valid pictures | median 7.5; only 1 of 32 has the requested 20-35 |
| Rejections | `defs` tag 7, truncated 5, number out of range 2, bad transform 1, fewer than 5 shapes 1 |
| Reward std inside a subject | 0.036 to 0.120 |

- All 5 truncated replies were cut off while repeating themselves.
- All 32 pictures were looked at. Almost none reads as the requested landscape. They are a few loose shapes.
- The 50% rule of T3 is met, so the plan says freeze. **The freeze was not done.** The pictures suggest the model or prompt is too weak
  for RL and for T4. The prompt and model are Red items, so this waits for the user.

## 2026-12-01 - architecture diagrams

- `docs/10-architecture.md`: parts, one GRPO step, task order, who and when. A local render check with mermaid-cli was blocked by a
  permission check. After the push, all five were viewed on GitHub and drew without errors.
- `paintcode-t3` still "Queued" 29 minutes after submission.

## 2026-12-01 - handoff kit

- `scripts/preflight.py` checks tests, frozen files, edited results, secrets, big files, commit messages and splits. `docs/09-agent-handbook.md` explains who may do what.
- `kaggle_grpo.ipynb` was replaced by one notebook per task, so Save & Run All cannot start later tasks. The four new ones were **never run on Kaggle**; tests only check syntax and option names.
- The freeze has **not** been done. The handbook has not been tried with a smaller model.
- `paintcode-t3` was still "Queued" 16 minutes after submission.

## 2026-12-01 - T3 waiting in the Kaggle queue; T4 page and subject split built

- `paintcode-t3` version 1 still showed "Queued" more than 9 minutes after submission. No result, no quota used. Cause not known.
- New app page **Check scorer** for T4, and Compare now splits train and held-out subjects. 59 tests pass. No human answers exist yet.

## 2026-12-01 - new display texture, T3 step 1 started

- The old texture drew horizontal stripes and jagged edges. The new one drags paint along the shapes and adds bristle ridges and light.
  It takes about 0.25 s per picture. It is still added by the renderer and is **not** learned.
- Scores did not change: `validate_scorer.py` before and after differ by 0.0 on all 14 drawings. All four checks pass.
- Pictures of `demo_handwritten` and `smoke-15b` were redrawn with `scripts/rerender.py`; their `samples.jsonl` checksums are the same.
- T3 step 1 was submitted as Kaggle notebook `paintcode-t3` version 1 (`training/kaggle_t3.ipynb`, 48 samples, code 16b44d0). It uses
  the old texture, so redraw that run after download. **No result yet.**
- Upload a new dataset version before `base-15b`, so that the baseline uses this texture.

## 2026-12-01 - T1 and T2 done, new UI

T1: phone verified, GPU T4 x2 and Internet available, quota 30 h per week, 0 used before T2 (Kaggle settings page).

T2: Kaggle notebook `paintcode-t2` version 1 (private), file `training/kaggle_t2.ipynb`, code commit 16b44d0.
`train_grpo.py --run k-test1 --steps 1 --generations 4` ended without an error and `final` exists.

| Measure | Value |
|---|---|
| Versions | Python 3.13, torch 2.11.0+cu130, trl 1.19.0, transformers 5.24.1 |
| Peak memory, GPU 0 | 7221 MiB with 4 generations (GPU 1 unused) |
| Step time | 140 s with 4 generations; first step, so it may include one-time costs |
| Samples | 2 of 4 valid, mean reward 0.042, reward std 0.054 |
| Length | mean 780, longest 1726 tokens, none cut off at 1800 |
| grad_norm | 0.0082, finite |

Limits
- The learning rate of this first step was 0 (warmup), so **no weight was changed**. T2 shows the code runs, not that it learns.
- 8 generations were not tested. At 140 s, 100 steps would take 3.9 h; with 8 generations it may be more.
- pip printed dependency conflicts for packages we do not use (for example cudf). Training was not affected.
- Four samples are too few to estimate the valid rate.

UI: rebuilt with CC0 paintings as headers, light and dark themes. Checked in headless Chromium.

Next: T3.

## 2026-11-30 - setup by an AI agent

### Done and checked
| What | Evidence |
|---|---|
| References | 245 CC0 candidates from the Cleveland Museum API, all looked at as thumbnails; 52 train + 12 held-out kept; `manifest.csv` |
| Gate, renderer, reward, storage | `uv run pytest`: 57 passed |
| Scorer | 4 of 4 checks on attempt 4; three earlier setups failed; `docs/04-scorer.md` |
| Fresh seeds | C1 and C3 pass on seeds 1, 2, 3; `results/reports/scorer_seed_check.json` |
| Held-out evaluator | DINOv2 mean: real train paintings 0.530, hand-coded landscapes 0.235, clipart 0.147, cheats 0.134 |
| Web app | server started, SVG and image scoring run with real models; all pages clicked through in headless Chromium, including upload and a blind vote with temporary runs; no browser errors |
| Base model, end to end | run `smoke-15b` in the app: 6 samples, 5 valid, mean reward 0.156 |
| GRPO and SFT code path | CPU, tiny random model, GRPO 2 steps plus resume, SFT 1 step |
| Other scripts | generate with adapter, best_of_n, evaluate, import_rollouts: run once with throwaway data |

### What the six base pictures tell us
Too few for conclusions. They use 5-12 shapes although the prompt asks for 20-35, and look crude. One was rejected for the colour
name `sandy brown`. Two earlier partial runs were stopped by a time limit and deleted: 0.5B had 2 of 4 valid (rewards 0.09),
1.5B had 1 of 2 valid (reward 0.579). Rewards vary a lot, so compare methods only with many samples.

### Not done or not known
- **No model has been trained.** In the GRPO smoke test every reward was 0, so learning itself is untested.
- GPU memory, GPU step time, Kaggle package compatibility and fp16 stability: unknown.
- The Kaggle notebook has never been executed.
- The scorer has not been compared with human ratings (T4).
- Mithila has a config file only: no images, no tests.
- p5.brush was not benchmarked on this laptop: that command was blocked by a permission check.
- Laptop generation is slow: the six 1.5B samples took well over ten minutes while other jobs were also running.

### Next
T1 (user: Kaggle phone verification), then T2.
