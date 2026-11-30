# 2. Progress log (newest first)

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
