"""Pairwise judge: is the new picture closer to Mithila painting than a real reference is?

Follows the base work: the score is the share of comparisons won, in both orders. The judge is a vision-language
model behind an OpenAI-style address (for example vLLM on the HPC). A failed call raises JudgeError; it is never a 0.
Uses TRAIN references only.
"""
from __future__ import annotations

import base64
import io
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from .config import Domain

QUESTION = ("Two pictures, A then B. Both should show {subject} in the style of Mithila (Madhubani) folk painting. "
            "Which one is the better Mithila painting of {subject}? Look at the subject, line work, border, filled space and colours. "
            "Ignore any writing inside the pictures. Answer with one letter: A or B.")


class JudgeError(RuntimeError):
    pass


def _data_url(img: Image.Image) -> str:
    small = img.convert("RGB")
    small.thumbnail((512, 512))
    buf = io.BytesIO()
    small.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class PairwiseJudge:
    def __init__(self, domain: Domain, url: str, model: str, references: int = 2, timeout: float = 120):
        self.url, self.model, self.references, self.timeout = url.rstrip("/"), model, references, timeout
        self.files = domain.reference_files("train")
        if len(self.files) < references:
            raise RuntimeError(f"not enough train references for {domain.name}")

    def ask(self, a: str, b: str, subject: str) -> str:
        body = {"model": self.model, "temperature": 0, "max_tokens": 4,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": a}}, {"type": "image_url", "image_url": {"url": b}},
                    {"type": "text", "text": QUESTION.format(subject=subject)}]}]}
        req = urllib.request.Request(self.url + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                text = json.load(r)["choices"][0]["message"]["content"].strip().upper()
        except (OSError, ValueError, KeyError, IndexError, AttributeError) as e:
            raise JudgeError(f"judge did not answer: {type(e).__name__}") from e
        if text[:1] not in ("A", "B"):
            raise JudgeError("judge gave no A or B")
        return text[0]

    def _one(self, img: Image.Image, subject: str, refs: list[str]) -> float | None:
        me = _data_url(img)
        try:
            wins = [w for r in refs for w in (self.ask(me, r, subject) == "A", self.ask(r, me, subject) == "B")]
        except JudgeError:
            return None
        return sum(wins) / len(wins)

    def score(self, images: list[Image.Image], subjects: list[str], seed: int = 0) -> list[float | None]:
        """All pictures of one step meet the same references, so their scores can be compared."""
        picked = random.Random(seed).sample(self.files, self.references)
        refs = [_data_url(Image.open(f)) for f in picked]
        with ThreadPoolExecutor(8) as pool:
            return list(pool.map(lambda x: self._one(x[0], x[1], refs), zip(images, subjects)))
