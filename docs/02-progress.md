# 2. Progress log (newest first)

## 2026-12-30 - Mithila: everything except the GPU part

Pictures: 36 paintings kept, 26 for training and 10 held out. 8 have a named artist or studio (Bharti Dayal, Bhuvana Meenakshi, Janakpur Art, Sunaina Thakur); for the other 28 the source gives no name. 3 are recorded as made in Nepal.
Labels were made by eye by an AI agent; no person has checked them.
The user asked to put the 36 pictures in the public repository; credits, licences and a removal note are in `research/images/CREDITS.md`. Not used although found: six Janakpur Women's Development
Center works on Commons, because their "copyright expired" tags cannot be right for living painters.

Added: rules, pairwise judge, three rewards, Mithila test drawings and cheats, 35B loading (bf16, several GPUs, optional 4-bit), a stop if LoRA
misses a layer, HPC job files. The app opens with Mithila and rates each reward version as its own method.

| Check on the laptop | Result |
|---|---|
| `validate_mithila.py`, rules only | pass: held-out paintings 0.853 on average, hand-coded drawings 0.995 or more, best cheat 0.512 |
| Known hack: good border, random dots inside | rules give it **1.000**. Rules alone can be cheated |
| Gond paintings under the rules | 0.62-0.83, so the rules do not separate Gond from Mithila well |
| Tests | 93 passed (fake CLIP and fake judge) |
| `hpc/job.sh` | dry run with stand-in programs for 1, 2 and 3 GPUs |
| App pages | headless Chromium, no errors |

The rules were adjusted twice while looking at 22 training and held-out paintings, so 0.853 is not an independent result.
**Not tested:** anything on a GPU, the 35B model, 4-bit, the real judge, CLIP on Mithila, `hpc/setup.sh`, and rating with real pairs.
Time per run in `hpc/README.md` is calculated from the open version of the base work, not measured.

## 2026-12-30 - plain academic UI

The user asked for a clean, plain UI in an academic style.
- Removed: painting headers, glass bars, grain, shadows, web fonts, the theme button. Deleted `web/static/art/` (6 copies of train
  references), `web/static/fonts/` and `theme.js`. The originals in `data/references/` are unchanged.
- New look: one column, system serif text, paper-style tables (rules above, below and under the header), numbers right-aligned,
  pictures with a thin border and a caption. Dark mode follows the system setting.
- No change to `app.py`, the API, blind rating rules, gate, renderer, scorer or results.
- Checked: all 7 pages and the detail dialog in headless Chromium (Playwright), light and dark, no browser errors. Two bugs found
  that way and fixed: empty blocks printed as "null", and pictures with a one-line caption sat 10 px lower.
- Not tested: real scoring on the Try it page (it would load CLIP on the laptop), and the Rate pages with real pairs (no runs exist).
- `docs/images/app_gallery.png` replaced with the new look.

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
