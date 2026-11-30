"""CLIP scorer used by the reward. Needs the 'score' extra.

Three signals, each in 0..1:
  style      real-painting prompts vs negative prompts
  subject    requested subject vs other subjects and negatives
  reference  similarity to TRAIN references (never heldout)

The numbers are a proxy. They are not a measure of art quality.
"""
from __future__ import annotations

import math

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .config import Domain

MODEL_ID = "openai/clip-vit-large-patch14"


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


class ClipScorer:
    def __init__(self, domain: Domain, device: str = "cpu"):
        self.domain, self.device = domain, device
        self.model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
        self.proc = CLIPProcessor.from_pretrained(MODEL_ID)
        files = domain.reference_files("train")
        if not files:
            raise RuntimeError(f"no train references for {domain.name}")
        self.refs = self.embed_images([Image.open(f).convert("RGB") for f in files])
        self.style = self.embed_texts(list(domain.style_prompts))
        self.negative = self.embed_texts(list(domain.negative_prompts))
        self.subject_text = {s: self.embed_texts([s, f"a painting of {s}"]).mean(0)
                             for s in domain.subjects}

    @torch.no_grad()
    def embed_images(self, images: list[Image.Image], batch: int = 16) -> torch.Tensor:
        out = []
        for i in range(0, len(images), batch):
            px = self.proc(images=images[i:i + batch], return_tensors="pt").to(self.device)
            out.append(self.model.visual_projection(self.model.vision_model(**px).pooler_output))
        x = torch.cat(out).float().cpu()
        return x / x.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def embed_texts(self, texts: list[str]) -> torch.Tensor:
        tk = self.proc(text=texts, return_tensors="pt", padding=True).to(self.device)
        x = self.model.text_projection(self.model.text_model(**tk).pooler_output).float().cpu()
        return x / x.norm(dim=-1, keepdim=True)

    def score_embedding(self, v: torch.Tensor, subject: str) -> dict[str, float]:
        if subject not in self.subject_text:
            raise ValueError(f"unknown subject: {subject}")
        neg = float((self.negative @ v).max())
        style = _sigmoid(40 * (float((self.style @ v).mean()) - neg))
        others = [float(t @ v) for s, t in self.subject_text.items() if s != subject]
        own = float(self.subject_text[subject] @ v)
        rivals = sorted(others)[len(others) // 2]  # median: related subjects must not zero it
        subj = _sigmoid(40 * (own - max(rivals, neg)))
        top = torch.topk(self.refs @ v, k=min(5, len(self.refs))).values.mean()
        reference = min(1.0, max(0.0, (float(top) - 0.5) / 0.35))
        return {"style": style, "subject": subj, "reference": reference}

    def score(self, images: list[Image.Image], subjects: list[str]) -> list[dict[str, float]]:
        if len(images) != len(subjects):
            raise ValueError("images and subjects differ in length")
        if not images:
            return []
        return [self.score_embedding(v, s)
                for v, s in zip(self.embed_images(images), subjects)]
