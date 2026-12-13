"""Read and prepare BBBC021 microscopy fields.

Each imaging field is three greyscale TIFFs (DAPI, tubulin, actin). We stack them as
a 3-channel image, so ImageNet-pretrained models can take it as if it were RGB.
Fluorescence intensities have long tails (a few very bright pixels), so every channel
is clipped at percentiles and rescaled to [0, 1] before use.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

import numpy as np


def load_field(paths: Sequence[str | Path]) -> np.ndarray:
    """Load the channel files of one field as a (C, H, W) float32 array."""
    import tifffile  # imported here so the rest of the package works without it

    return np.stack([tifffile.imread(str(p)).astype(np.float32) for p in paths])


def normalize(img: np.ndarray, low: float = 1.0, high: float = 99.9,
              illum: np.ndarray | None = None) -> np.ndarray:
    """Per-channel percentile clipping to [0, 1].

    ``illum`` is an optional (C, H, W) illumination (flat-field) image: dividing by it
    removes uneven lighting across the field of view.
    """
    img = np.asarray(img, dtype=np.float32)
    if illum is not None:
        img = img / np.maximum(illum, 1e-6)
    out = np.empty_like(img)
    for c in range(img.shape[0]):
        lo, hi = np.percentile(img[c], [low, high])
        out[c] = np.clip((img[c] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return out


def tiles(img: np.ndarray, size: int = 224, stride: int | None = None) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield (y, x, tile) crops of a (C, H, W) image; edge leftovers are dropped."""
    stride = stride or size
    _, h, w = img.shape
    for y in range(0, h - size + 1, stride):
        for x in range(0, w - size + 1, stride):
            yield y, x, img[:, y:y + size, x:x + size]


def nuclei_fraction(tile: np.ndarray, threshold: float = 0.2, dapi_channel: int = 0) -> float:
    """Share of pixels bright in DAPI: a cheap 'are there cells here?' check."""
    return float((tile[dapi_channel] > threshold).mean())


def informative_tiles(img: np.ndarray, size: int = 224, stride: int | None = None,
                      min_nuclei: float = 0.02) -> list[np.ndarray]:
    """Tiles that contain cells; empty background tiles only add noise."""
    return [t for _, _, t in tiles(img, size, stride) if nuclei_fraction(t) >= min_nuclei]
