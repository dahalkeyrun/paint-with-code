"""Load Hugging Face files from disk first. Checking the hub on every start cost
about 40 s on a slow connection, and a pinned revision keeps scores reproducible."""
from __future__ import annotations

from typing import Any


def load(cls: Any, repo: str, revision: str) -> Any:
    try:
        return cls.from_pretrained(repo, revision=revision, local_files_only=True)
    except (OSError, ValueError):  # not downloaded yet
        return cls.from_pretrained(repo, revision=revision)
