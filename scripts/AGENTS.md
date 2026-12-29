# scripts

| Script | Use |
|---|---|
| `fetch_references.py` | `candidates`, then `build` |
| `build_mithila.py` | build the Mithila set, manifest and `CREDITS.md` from `data/curation/mithila.csv`; `--download` fetches missing originals |
| `validate_mithila.py` | checks the Mithila rewards; rules only on the laptop, CLIP and judge on the HPC |
| `mithila_cases.py` | hand-coded Mithila-like drawings and cheats; not model output |
| `validate_scorer.py` | four pass criteria on hand-coded drawings |
| `check_seeds.py` | the same idea on new random seeds, plus the evaluator check |
| `make_demo.py` | demo run (already in git; refuses to overwrite) |
| `generate.py` | sample a model and save a scored run |
| `best_of_n.py` | pick the best of N from a base run |
| `evaluate.py` | add the held-out score to runs |
| `import_rollouts.py` | show training samples in the app |
| `rerender.py` | redraw saved pictures after a texture change; scores stay |
| `preflight.py` | checks the rules; run before every commit and push |
| `cases.py` | hand-coded drawings and cheats; not model output |

Do: run from the repository root with `uv run python scripts/NAME.py`. Use new run names.
Do not: change the pass criteria in `validate_scorer.py`, or add a drawing only because it passes.
