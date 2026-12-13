"""Image features from a pretrained network (phase 2 of the roadmap).

Needs the optional deep-learning extras: ``pip install -e ".[dl]"``.
Status: written, not yet run on real BBBC021 images.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


class PretrainedExtractor:
    """Embeds (3, H, W) tiles in [0, 1] with a timm backbone (classifier head removed)."""

    def __init__(self, model_name: str = "resnet50", device: str | None = None, batch_size: int = 32):
        try:
            import timm
            import torch
        except ImportError as exc:  # pragma: no cover - depends on optional extras
            raise ImportError('Install the deep-learning extras: pip install -e ".[dl]"') from exc
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available()
                                 else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = timm.create_model(model_name, pretrained=True, num_classes=0).eval().to(self.device)
        self.batch_size = batch_size

    def embed(self, tiles: Iterable[np.ndarray]) -> np.ndarray:
        torch = self.torch
        batch, out = [], []

        def flush():
            x = torch.from_numpy(np.stack(batch)).to(self.device)
            with torch.no_grad():
                out.append(self.model(x).cpu().numpy())
            batch.clear()

        for t in tiles:
            batch.append(((t - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32))
            if len(batch) == self.batch_size:
                flush()
        if batch:
            flush()
        return np.concatenate(out) if out else np.empty((0, self.model.num_features), np.float32)
