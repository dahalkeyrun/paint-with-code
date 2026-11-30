"""Create the demo run from hand-coded drawings, so the web app has content.
These are NOT model output and must never be reported as results."""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from cases import GOOD  # noqa: E402

from paintcode.config import load_domain  # noqa: E402
from paintcode.reward import score_replies  # noqa: E402
from paintcode.scorer import ClipScorer  # noqa: E402
from paintcode.store import append, create_run  # noqa: E402

domain = load_domain("oil_landscape")
scorer = ClipScorer(domain)
create_run("demo_handwritten", "handwritten", domain.name, "none",
           notes="Hand-coded drawings for testing the app. Not model output.")
for subject, fn in GOOD.items():
    reply = fn(random.Random(7))
    rows, images = score_replies([reply], [subject], domain, scorer)
    append("demo_handwritten", rows, images, [reply])
