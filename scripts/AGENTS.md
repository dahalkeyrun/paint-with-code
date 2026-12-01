# scripts

| Script | Use |
|---|---|
| `fetch_references.py` | `candidates`, then `build` |
| `validate_scorer.py` | four pass criteria on hand-coded drawings |
| `check_seeds.py` | the same idea on new random seeds, plus the evaluator check |
| `make_demo.py` | demo run (already in git; refuses to overwrite) |
| `generate.py` | sample a model and save a scored run |
| `best_of_n.py` | pick the best of N from a base run |
| `evaluate.py` | add the held-out score to runs |
| `import_rollouts.py` | show training samples in the app |
| `rerender.py` | redraw saved pictures after a texture change; scores stay |
| `preflight.py` | checks the rules; run before every commit and push |
| `gpu_compare.py` | compare prompts and models on GPUs (branch `gpu-compare`, `docs/11-gpu-guide.md`) |
| `auto_loop.py` | paint, score, SFT, repeat on one 6 GB GPU; not RL (`docs/13-auto-loop.md`) |
| `setup_gpu.py` | one command to set up the GPU PC (`docs/14-gpu-pc.md`) |
| `cases.py` | hand-coded drawings and cheats; not model output |

Do: run from the repository root with `uv run python scripts/NAME.py`. Use new run names.
Do not: change the pass criteria in `validate_scorer.py`, or add a drawing only because it passes.
