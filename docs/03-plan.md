# 3. Step-by-step plan

> **Old plan (oil landscapes).** The project moved to Mithila painting on 2026-12-30. Use [research/plan.md](../research/plan.md).

Deadline: **Sunday 6 December 2026**, possibly 2-3 days more. Do tasks in order. Do not skip a "Done when".
Who: **U** = the user must do it, **A** = an AI agent can do it.

| Task | Day | Who | Status |
|---|---|---|---|
| T0 Setup, references, pipeline, app | Mon 30 | A | done |
| T1 Kaggle access | Mon 30 | U | done |
| T2 One GPU step | Tue 1 | U+A | done |
| T3 Baseline and prompt check | Tue 1 - Wed 2 | U+A | to do |
| T4 Human check of the scorer | Wed 2 | U | to do |
| T5 30-step GRPO | Thu 3 | U+A | to do |
| T6 Decision | Thu 3 night | U | to do |
| T7a Long GRPO **or** T7b best-of-N + SFT | Fri 4 | U+A | to do |
| T8 Evaluation and blind ratings | Sat 5 | U+A | to do |
| T9 Report and demo | Sun 6 | U+A | to do |
| T10 Second seed, then Mithila | extra days | U+A | optional |

## T1 Kaggle access (U)
1. Kaggle > Settings > Phone verification.
2. Open a notebook. Check that **GPU T4 x2** and **Internet on** can be chosen.
3. Write the weekly GPU quota shown into `02-progress.md`.

Done when: both options work. If SMS fails today, use free Colab (GPU access is not guaranteed).

## T2 One GPU step
1. Follow `05-kaggle-guide.md` sections 1-3, with `kaggle_t2.ipynb`.
2. Record torch, trl and transformers versions, peak GPU memory, and step time.

Done when: cell A ends without an error and `outputs/k-test1/final` exists.
If it fails: copy the full error into `02-progress.md`, fix one thing, try again. Memory errors: see `training/AGENTS.md`.

## T3 Baseline and prompt check
1. Run `kaggle_t3.ipynb` (it makes `base-try1`, 48 samples). Submitted on 2026-12-01.
2. Read every rejection reason. If valid rate is below 50%, the prompt may be changed **once**, for clarity only
   (for example a short example line). Do not change the gate. Then run `base-try2` as `smoke`.
3. If it is still below 50%: ask the user before trying `Qwen/Qwen2.5-Coder-3B-Instruct` (its licence is not Apache; check it first).
4. **Ask the user to approve the freeze.** Then `uv run python scripts/preflight.py --freeze`, commit, upload a **new dataset version**
   (guide sections 1-2; the old one has the old texture), and run `kaggle_t3b_baseline.ipynb` (`base-15b`, 16 per subject, all 8 subjects).
5. Download it and unzip into `results/runs/`. Open it in the app.

Done when: `base-15b` has 128 samples and the valid rate is written down. **From now on the prompt, gate, scorer and weights are frozen.**

## T4 Human check of the scorer (U)
1. Look at 30 random pairs of `base-15b` pictures of the same subject **without seeing scores**. Choose the better one.
   Use the **Check scorer** page of the app. It hides scores, saves every choice in `results/scorer_check.jsonl` and shows the
   agreement only after 30 answers.
2. Compare your choices with the reward order.

Done when: agreement is written down. 70% or more: continue. 55-70%: continue, and state it as a limit.
Below 55%: stop and ask; training on this reward is not justified. Thirty pairs is a small sample, so say so.

## T5 30-step GRPO
1. `kaggle_t5_grpo30.ipynb` (`k-30`, one subject). The last cells print the numbers you need.
2. Download, then `uv run python scripts/import_rollouts.py --source outputs/k-30 --run k-30-rollouts`.
3. In the app, compare steps 0-4 with steps 25-29.

Done when all of these are written down: step time, peak memory, mean reward of the first 10 and last 10 steps,
valid rate of both, and an honest sentence about whether the pictures look better.

## T6 Decision, Thursday night (U)
| What you see | Do |
|---|---|
| Runs, reward up, pictures not worse | T7a |
| Runs, reward flat | check `frac_reward_zero_std`, `grad_norm`, clipped ratio; one retry with `--lr 1e-4`; then T7b |
| Reward up, pictures worse | reward hacking: save the examples, do T7b, and report it |
| Does not run | T7b |

## T7a Long GRPO
Time needed = 100 x step time. If it is more than 9 hours, use fewer steps. Run `kaggle_t7a_grpo100.ipynb`, download, import rollouts.
Use the final checkpoint. Do not choose a checkpoint by held-out score.

## T7b Best-of-N + SFT (fallback, not RL)
1. Run `kaggle_t7b_sft.ipynb` with the T3 step 4 output as extra input. It trains and then makes 16 samples per subject.
2. In the report, write that this is SFT on selected samples and that GRPO was not completed.

## T8 Evaluation
Follow `06-evaluation.md`.

## T9 Report and demo
Follow `07-report-outline.md`. Demo: `uv run python -m web.app`, pages Gallery, Compare, Scorer tests, Try it.

## T10 Optional
Second seed first (`--seed 1`, new run name). Mithila only after that: see `data/AGENTS.md`.

## Out of scope
p5.brush, HPSv3, large judge models, Thangka or Paubha generation, more than one base model, public hosting.
