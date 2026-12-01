# 12. Optimization and refactoring report (2026-12-01)

Measured on the laptop, which was busy at the time, so compare the columns with each other and not with older logs.

## Done: scores stay the same
| Change | Before | After | Evidence |
|---|---|---|---|
| Load models from disk first (`hub.py`) and cache reference embeddings | 39.4 s start | 0.4 s | references bit-identical |
| Embed and render equal drawings once | 43.6 s for 78 requests | 7.2 s | largest difference 1.0e-6 |
| `validate_scorer.py` with both | 254 s | 22 s | all 4 checks pass, largest difference under 1e-6 |
| `evaluate.py`: one model load, batches of 16 | one load per run | one load | ran on a copied run; speed not measured |
| Pinned model revisions | "latest" | fixed commit | same weights on every machine |
| Web: one `_new_pair` for both blind pages | two copies | one | tests |

The slow start was not computing. It was Hugging Face network checks: 40 s online, 0.2 s offline, for files already on disk.

## Where Kaggle time goes
T2 step: about 131 s writing paintings and scoring, about 13 s learning. So about 90% is **text generation**; our own code is small.
In T3, subjects where no painting hit the 1800-token limit took 62 and 76 s. Subjects with one took 126 to 136 s.
The longest reply decides the time of the whole group, and all 5 cut-off replies were repeating themselves.

## Proposed: needs the user, because it changes the experiment
| Idea | Possible gain | Risk |
|---|---|---|
| P1 Stop a reply that repeats itself | up to about half of the affected steps (guess from T3) | changes sampling; must apply to all methods; TRL has no simple switch for it |
| P2 Token limit 1800 to 1200 | up to a third | 1 valid reply had 1715 tokens, and v2 asks for longer drawings |
| P3 vLLM for generation | possibly several times | install trouble on Kaggle one week before the deadline |
| P4 4 tries instead of 8 | little time, less memory | noisier learning |

Recommendation: decide P1 after the comparison. Prompt v2 may already remove the repetition. Skip P3 for this deadline.

## Not worth doing now
- Faster texture: about 2 s of a 140 s step, display only.
- Splitting `web/app.py` or rewriting the JavaScript: it works and is tested.
- Style-only lint messages (29 found by ruff; none was a bug).
- Shrinking git history (25 MB): needs a history rewrite, which the rules forbid.

## Not checked
Speed on a GPU after these changes, and whether Kaggle used the same model commit before pinning (probably, not verified).
The running comparison uses the older upload, so it is not affected.
