# Rules for AI agents

Read this file, then `docs/10-architecture.md` (diagrams), `docs/02-progress.md`, then the next open step in `research/plan.md` section 6 (`docs/03-plan.md` is the old oil plan).
Also read the `AGENTS.md` inside any folder you edit. If instructions conflict, the user wins, then this file.

## What this project is
A model writes SVG in the style of Mithila painting. `gate.py` checks it, `render.py` draws it, `arms.py` scores it
with a judge, rules and CLIP, and GRPO trains on the reward. Oil landscapes are the older test style. Deadline: Sunday 6 December 2026, possibly extended 2-3 days.

## Work loop
1. `git status` and `git pull`. Stop and ask if there are changes you did not make.
2. Do **one** task from the plan. Run its commands exactly.
3. Run `uv run python scripts/preflight.py`. It must end with `RESULT: OK to commit`.
4. Check the task's "Done when" line with real output, not from memory.
5. Update `docs/02-progress.md`: what you ran, the real numbers, what failed.
6. Commit with a short message. Push only if the user asked for it, with the steps in `docs/09-agent-handbook.md`.
7. Tell the user: what you ran, real output, what failed, what you did not test.

## Do
- Report failures and bad numbers exactly. A negative result is a valid result.
- Write "not tested" when you did not test something.
- Give every experiment a new run name. Record model, seed and arguments.
- Use the same prompt, gate, renderer, scorer and subjects for every method.
- Ask the user when a decision changes the method, the claims, cost, or sharing.

## Do not
- **Do not invent** results, scores, ratings, images, sources or citations.
- Do not edit `results/**` by hand, delete a bad run, or overwrite a run.
- Do not loosen a check, test or pass criterion to make it pass.
- Do not change reward weights, prompts or the scorer after the first real training run.
  If you must, ask first and redo **all** baselines.
- Do not train on held-out subjects or held-out references. Do not import `evaluator.py` in training.
- Do not score the textured image. Do not describe the texture as learned.
- Do not call best-of-N or SFT "RL". Do not call hand-coded drawings or `smoke` runs results.
- Do not render SVG that did not pass `gate.check`. Never put model SVG into HTML.
- Do not commit secrets, tokens, model weights, or images without a clear licence.
- Do not add dependencies, services or paid compute without asking.
- Do not add AI co-author or "generated with" lines to commits or pull requests.
- Do not force-push, rewrite history, or change repository visibility.

## Commands
```bash
uv sync --all-extras                          # install
uv run pytest                                 # tests, a few seconds
uv run python scripts/preflight.py            # rules check, before every commit and push
uv run python scripts/validate_mithila.py     # rules only, seconds; CLIP and judge run on the HPC
uv run python -m web.app                      # http://127.0.0.1:8000
```

## Facts you must not guess
- Laptop: i5-13500H, 15 GB RAM, no NVIDIA GPU. It is for app, scoring and tests, not training.
- Scorer: CLIP ViT-L/14, about 0.5 s per image on the laptop CPU.
- Evaluator: DINOv2-small with held-out references. CSD is derived from CLIP ViT-L/14, so it is **not** independent of the reward.
- T2 ran one GRPO step on a Kaggle T4: 7.2 GB peak and 140 s with 4 generations. 8 generations and learning are not tested.
- Kaggle user pages need the user. Do not ask for their password or make API tokens.
