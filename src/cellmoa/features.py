"""Image features from a pretrained network (phase 2 of the roadmap).

Needs the optional deep-learning extras: ``pip install -e ".[dl]"``.

A field (about 1024 x 1280 pixels) is cut into 224 x 224 tiles, tiles without cells are
dropped, every tile is embedded by an ImageNet-pretrained CNN with its classifier head
removed, and the tile embeddings are averaged into one vector per field. The three stains
(DAPI, tubulin, actin) are fed as if they were the R, G, B channels.

Weights: by default timm downloads them from the Hugging Face hub. Where that host is not
reachable, pass ``weights=`` a local checkpoint file (``.pth`` or ``.safetensors``) of the
same architecture, e.g. timm's ``resnet50_a1_0-14fe96d1.pth`` from the
pytorch-image-models GitHub releases, which is ``resnet50.a1_in1k``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from .images import informative_tiles, tiles

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


class PretrainedExtractor:
    """Embeds (3, H, W) tiles in [0, 1] with a timm backbone (classifier head removed).

    ``weights`` is an optional local checkpoint; ``pretrained=False`` gives random
    weights (for tests and as a "no pretraining" control).
    """

    def __init__(self, model_name: str = "resnet50", weights: str | Path | None = None,
                 pretrained: bool = True, device: str | None = None, batch_size: int = 32):
        try:
            import timm
            import torch
        except ImportError as exc:  # pragma: no cover - depends on optional extras
            raise ImportError('Install the deep-learning extras: pip install -e ".[dl]"') from exc
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available()
                                 else "mps" if torch.backends.mps.is_available() else "cpu")
        kwargs = {}
        if weights is not None:
            if not Path(weights).is_file():
                raise FileNotFoundError(f"weights file not found: {weights}")
            kwargs["pretrained_cfg_overlay"] = {"file": str(weights)}
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0, **kwargs)
        self.model = self.model.eval().to(self.device)
        self.batch_size = batch_size
        self.num_features = int(self.model.num_features)

    def embed(self, tiles: Iterable[np.ndarray]) -> np.ndarray:
        torch = self.torch
        batch, out = [], []

        def flush():
            x = torch.from_numpy(np.stack(batch)).to(self.device)
            with torch.inference_mode():
                out.append(self.model(x).float().cpu().numpy())
            batch.clear()

        for t in tiles:
            batch.append(((t - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32))
            if len(batch) == self.batch_size:
                flush()
        if batch:
            flush()
        return np.concatenate(out) if out else np.empty((0, self.num_features), np.float32)


def field_embedding(img: np.ndarray, extractor: PretrainedExtractor, size: int = 224,
                    stride: int | None = None, min_nuclei: float = 0.02) -> tuple[np.ndarray, int]:
    """Mean embedding of the informative tiles of one normalised (3, H, W) field.

    Returns the vector and the number of tiles used. A field with no tile above
    ``min_nuclei`` (very sparse cells) falls back to all of its tiles rather than
    being dropped, so every index row still gets a feature row.
    """
    chosen = informative_tiles(img, size, stride, min_nuclei)
    if not chosen:
        chosen = [t for _, _, t in tiles(img, size, stride)]
    if not chosen:
        raise ValueError(f"field of shape {img.shape} is smaller than one {size}px tile")
    return extractor.embed(chosen).mean(0), len(chosen)
