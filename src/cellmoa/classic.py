"""Hand-made image features: the no-deep-learning baseline (phase 1).

For each normalised (3, H, W) field we compute, per channel, intensity statistics and
simple texture measures, plus nucleus count and size from the DAPI channel and the
correlation between channels. Deep features have to beat this to be worth their cost.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .metadata import CHANNELS

PERCENTILES = (10, 50, 90, 99)


def _texture(ch: np.ndarray) -> dict[str, float]:
    gy, gx = np.gradient(ch)
    grad = np.hypot(gx, gy)
    lap = ndi.laplace(ch)
    return {"grad_mean": float(grad.mean()), "grad_p90": float(np.percentile(grad, 90)),
            "lap_var": float(lap.var())}


def _nuclei(dapi: np.ndarray, threshold: float | None = None) -> dict[str, float]:
    """Count and size of nuclei from a smoothed, thresholded DAPI channel."""
    smooth = ndi.gaussian_filter(dapi, 2)
    t = threshold if threshold is not None else max(float(smooth.mean() + 1.5 * smooth.std()), 0.15)
    labels, n = ndi.label(smooth > t)
    if n == 0:
        return {"nuc_count": 0.0, "nuc_area_mean": 0.0, "nuc_area_std": 0.0, "nuc_intensity": 0.0}
    idx = np.arange(1, n + 1)
    areas = ndi.sum(np.ones_like(dapi), labels, idx)
    areas = areas[areas >= 30]  # drop specks
    inten = ndi.mean(dapi, labels, idx)
    return {"nuc_count": float(len(areas)), "nuc_area_mean": float(areas.mean()) if len(areas) else 0.0,
            "nuc_area_std": float(areas.std()) if len(areas) else 0.0, "nuc_intensity": float(inten.mean())}


def field_features(img: np.ndarray) -> dict[str, float]:
    """Feature dict for one normalised field (channels in CHANNELS order)."""
    feats: dict[str, float] = {}
    for c, name in enumerate(CHANNELS):
        ch = img[c]
        feats[f"{name}_mean"] = float(ch.mean())
        feats[f"{name}_std"] = float(ch.std())
        for p, v in zip(PERCENTILES, np.percentile(ch, PERCENTILES)):
            feats[f"{name}_p{p}"] = float(v)
        feats[f"{name}_frac_bright"] = float((ch > 0.3).mean())
        for k, v in _texture(ch).items():
            feats[f"{name}_{k}"] = v
    for k, v in _nuclei(img[0]).items():
        feats[k] = v
    flat = img.reshape(img.shape[0], -1)
    corr = np.corrcoef(flat)
    for a in range(len(CHANNELS)):
        for b in range(a + 1, len(CHANNELS)):
            feats[f"corr_{CHANNELS[a]}_{CHANNELS[b]}"] = float(np.nan_to_num(corr[a, b]))
    # stain per nucleus: how much cytoskeleton there is relative to cell count
    n = max(feats["nuc_count"], 1.0)
    feats["Tubulin_per_nucleus"] = feats["Tubulin_mean"] / n
    feats["Actin_per_nucleus"] = feats["Actin_mean"] / n
    return feats
