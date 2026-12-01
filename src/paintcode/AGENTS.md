# src/paintcode

| File | Job | Rule |
|---|---|---|
| `gate.py` | rebuild SVG from an allowlist | never widen it without a test for the new tag and a user decision |
| `render.py` | SVG to flat image, then texture | texture is frozen from the first `base-15b` run; scoring uses the flat image |
| `scorer.py` | CLIP style, subject, reference, each 0..1 | uses train references only |
| `hub.py` | loads models from disk first, at pinned versions | never remove the pin |
| `reward.py` | the only reward code | invalid = 0; scorer crash must raise, never become 0 |
| `evaluator.py` | held-out DINOv2 score | never imported by training |
| `prompts.py` | one prompt for all methods | changing it invalidates earlier runs |
| `auto.py` | stop rules and status of the automatic loop | never use held-out data or human ratings |
| `store.py` | save and load runs | never overwrite a run |

Reward: `0.05 + 0.95 * (0.4 style + 0.4 subject + 0.2 reference) * min(1, coverage / 0.15)`.

Do: keep functions small, add a test in `tests/test_core.py` for each behaviour change, rerun
`scripts/validate_scorer.py` after any change to scorer, reward, render or domain JSON.
Do not: add network calls, catch broad exceptions, or tune numbers until the 14 test drawings pass.
