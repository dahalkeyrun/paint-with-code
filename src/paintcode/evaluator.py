"""Held-out evaluation with a model the reward never sees (DINOv2).

Never import this from training code. If the policy is trained on this score,
it stops being an independent check.
"""
from __future__ import annotations

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from .config import Domain
from .hub import load

MODEL_ID = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"


class HeldoutEvaluator:
    def __init__(self, domain: Domain, device: str = "cpu"):
        self.device = device
        self.model = load(AutoModel, MODEL_ID, REVISION).to(device).eval()
        self.proc = load(AutoImageProcessor, MODEL_ID, REVISION)
        files = domain.reference_files("heldout")
        if not files:
            raise RuntimeError(f"no heldout references for {domain.name}")
        self.refs = self._embed([Image.open(f).convert("RGB") for f in files])

    @torch.no_grad()
    def _embed(self, images: list[Image.Image]) -> torch.Tensor:
        px = self.proc(images=images, return_tensors="pt").to(self.device)
        x = self.model(**px).last_hidden_state[:, 0].float().cpu()
        return x / x.norm(dim=-1, keepdim=True)

    def score(self, images: list[Image.Image]) -> list[float]:
        """Mean cosine similarity to the 3 nearest held-out paintings."""
        if not images:
            return []
        sims = self._embed(images) @ self.refs.T
        return torch.topk(sims, k=min(3, sims.shape[1])).values.mean(1).tolist()
