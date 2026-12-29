"""Paths and domain (painting style) configuration."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(os.environ.get("PAINTCODE_ROOT", Path(__file__).resolve().parents[2]))
RUNS = ROOT / "results" / "runs"
REPORTS = ROOT / "results" / "reports"
CANVAS = 512


@dataclass(frozen=True)
class Domain:
    name: str
    title: str
    status: str
    references: Path
    texture: str
    train_subjects: tuple[str, ...]
    heldout_subjects: tuple[str, ...]
    style_prompts: tuple[str, ...]
    negative_prompts: tuple[str, ...]
    style_hint: str
    shapes: str = "20 to 35"  # asked for in the prompt

    @property
    def subjects(self) -> tuple[str, ...]:
        return self.train_subjects + self.heldout_subjects

    def reference_files(self, split: str) -> list[Path]:
        if split not in ("train", "heldout"):
            raise ValueError("split must be 'train' or 'heldout'")
        return sorted((self.references / split).glob("*.jpg"))


def load_domain(name: str) -> Domain:
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise ValueError("bad domain name")
    path = ROOT / "domains" / f"{name}.json"
    if not path.is_file():
        raise ValueError(f"unknown domain: {name}")
    d = json.loads(path.read_text())
    return Domain(d["name"], d["title"], d["status"], ROOT / d["references"], d["texture"],
                  tuple(d["subjects"]["train"]), tuple(d["subjects"]["heldout"]),
                  tuple(d["style_prompts"]), tuple(d["negative_prompts"]), d["style_hint"], d.get("shapes", "20 to 35"))


def list_domains() -> list[str]:
    return sorted(p.stem for p in (ROOT / "domains").glob("*.json"))
