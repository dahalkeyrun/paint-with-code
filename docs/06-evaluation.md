# 6. Evaluation

Methods: **base**, **best-of-8**, and **GRPO** (or **SFT**). Same prompt, temperature 0.8, 16 samples for each of 8 subjects.

```bash
uv run python scripts/best_of_n.py --source base-15b --run bo8-15b --n 8
uv run python scripts/evaluate.py base-15b bo8-15b grpo-1
uv run python -m web.app
```

Report for each method, separately for the 6 train subjects and the 2 held-out subjects:
1. valid rate (and how many of how many)
2. mean reward, with rejected samples as 0
3. held-out DINOv2 score of valid samples
4. blind win rate, with the number of comparisons and raters

The Compare page shows all subjects together. For the split, read `samples.jsonl` by `subject`.

## Blind ratings
5-10 people, 20 pairs each, nickname only, on the Rate page (your laptop). Do not tell them which method is which. Keep every vote.
Best-of-8 has only 2 pictures per subject, so its pictures repeat often; mention it.

## Reading the numbers
- Best-of-8 will have a higher reward than base partly because it was picked by that reward.
- Higher reward with equal held-out score and equal ratings means the reward was learned, not better painting.
- One seed shows one outcome. Give counts and say "pilot". Do not write "significant" without a test.
- Show median and worst pictures too, not only the best.

## Do not
Pick favourite samples for the main figure, drop bad subjects, rate your own pairs after seeing scores, or fill missing numbers.
