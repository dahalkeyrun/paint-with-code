# tests

`uv run python scripts/preflight.py` (it runs pytest) must pass before every commit. Tests use fake scorers, so they need no model download.
Passing tests do not show that a model learns anything.

When you add tests, raise `MIN_TESTS` in `scripts/preflight.py`. Never lower it.

Do: add a failing test before fixing a bug, and test rejected input as well as accepted input.
Do not: delete, skip or weaken a test to get green. If a test looks wrong, ask the user.
