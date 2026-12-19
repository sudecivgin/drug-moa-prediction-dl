"""Read and prepare BBBC021 microscopy fields.

Each imaging field is three greyscale TIFFs (DAPI, tubulin, actin). We stack them as
a 3-channel image, so ImageNet-pretrained models can take it as if it were RGB.
Fluorescence intensities have long tails (a few very bright pixels), so every channel
is clipped at percentiles and rescaled to [0, 1] before use.

Where the clipping bounds come from matters. Bounds taken from each field itself
(``normalize(img)``) stretch every field to the same range, which erases real
differences in brightness between treatments: more DNA stain, less actin. Bounds taken
from the DMSO controls of the same plate (``control_bounds``, then
``normalize(img, bounds=...)``) remove plate-to-plate staining differences but keep
those treatment effects.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np


def load_field(paths: Sequence[str | Path]) -> np.ndarray:
    """Load the channel files of one field as a (C, H, W) float32 array."""
    import tifffile  # imported here so the rest of the package works without it

    return np.stack([tifffile.imread(str(p)).astype(np.float32) for p in paths])


def channel_percentiles(img: np.ndarray, low: float = 1.0, high: float = 99.9) -> np.ndarray:
    """(C, 2) array of the low and high percentile of every channel."""
    img = np.asarray(img, dtype=np.float32)
    return np.stack([np.percentile(img[c], [low, high]) for c in range(img.shape[0])])


def control_bounds(fields: Iterable[np.ndarray], low: float = 1.0, high: float = 99.9) -> np.ndarray:
    """Clipping bounds for a plate: the median, over its DMSO fields, of each channel's percentiles."""
    per_field = [channel_percentiles(f, low, high) for f in fields]
    if not per_field:
        raise ValueError("control_bounds needs at least one control field")
    return np.median(np.stack(per_field), axis=0)


def normalize(img: np.ndarray, low: float = 1.0, high: float = 99.9,
              illum: np.ndarray | None = None, bounds: np.ndarray | None = None) -> np.ndarray:
    """Per-channel percentile clipping to [0, 1].

    ``bounds`` is an optional (C, 2) array of fixed (low, high) values per channel, e.g.
    from ``control_bounds``; without it, the bounds are the field's own percentiles.
    ``illum`` is an optional (C, H, W) illumination (flat-field) image: dividing by it
    removes uneven lighting across the field of view.
    """
    img = np.asarray(img, dtype=np.float32)
    if illum is not None:
        img = img / np.maximum(illum, 1e-6)
    if bounds is None:
        bounds = channel_percentiles(img, low, high)
    out = np.empty_like(img)
    for c in range(img.shape[0]):
        lo, hi = bounds[c]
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
