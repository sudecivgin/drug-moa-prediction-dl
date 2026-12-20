"""Turn per-image (or per-cell) features into treatment profiles, with batch correction.

Typical pipeline::

    X = standardize_to_controls(index, X, by="plate")   # or tvn(...)
    prof = aggregate(index, X, by=("compound", "concentration"))

Both corrections are fitted on DMSO controls only, which carry no MoA signal, so they
use no label information and can be applied before any split.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass
class Profiles:
    meta: pd.DataFrame  # one row per profile: grouping keys + moa (+ batch when grouped by it)
    X: np.ndarray       # (n_profiles, n_features)


def standardize_to_controls(index: pd.DataFrame, X: np.ndarray, by: str = "plate", eps: float = 1e-6,
                            scale: str = "pooled") -> np.ndarray:
    """Centre every feature on the DMSO controls of the same plate (or batch), then scale it.

    Centring removes plate-level shifts in brightness, staining and cell density.
    ``scale="pooled"`` (default) divides by the standard deviation of all controls after
    centring, i.e. the typical within-plate control spread. ``scale="group"`` divides by
    each group's own control standard deviation; with few controls per plate (the
    subset has 4) that estimate is very noisy, and for many features (2048 CNN features)
    some of them come out near zero and blow those features up by orders of magnitude.
    Groups with fewer than two controls are centred on all controls.
    """
    if scale not in ("pooled", "group"):
        raise ValueError("scale must be 'pooled' or 'group'")
    X = np.asarray(X, dtype=np.float64)
    out = np.empty_like(X)
    ctrl = index["is_control"].to_numpy()
    groups = index[by].to_numpy()
    g_mu, g_sd = X[ctrl].mean(0), X[ctrl].std(0) + eps
    for g in np.unique(groups):
        rows = groups == g
        c = rows & ctrl
        enough = c.sum() >= 2
        mu = X[c].mean(0) if enough else g_mu
        out[rows] = X[rows] - mu
        if scale == "group":
            out[rows] /= X[c].std(0) + eps if enough else g_sd
    if scale == "pooled":
        sd = out[ctrl].std(0)
        out /= sd + max(eps, 1e-3 * float(sd.mean()))
    return out


def tvn(index: pd.DataFrame, X: np.ndarray, eps: float = 1e-6, n_components: int | None = None,
        variance: float | None = 0.95) -> np.ndarray:
    """Typical variation normalisation: whiten features with PCA fitted on controls.

    Directions in which control cells vary a lot (nuisance variation) are scaled down,
    rare directions scaled up. Follows the idea of Ando et al. (2017).

    Only the top principal components of the controls are kept: by default as many as
    explain ``variance`` (95%) of the control variance, or exactly ``n_components``;
    ``variance=None`` keeps all of them. Whitening every direction multiplies directions
    in which the controls barely vary by up to ``1/sqrt(eps)``, so noise there dominates
    the profile. With more features than control fields (2048 CNN features, a few
    hundred DMSO fields) the covariance is also rank-deficient. In any case at most
    ``n_controls - 1`` components are kept.
    """
    X = np.asarray(X, dtype=np.float64)
    C = X[index["is_control"].to_numpy()]
    if len(C) < 2:
        raise ValueError("tvn needs at least two control rows")
    mu = C.mean(0)
    cov = np.cov(C - mu, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)           # ascending
    vals, vecs = np.maximum(vals[::-1], 0), vecs[:, ::-1]
    k = min(X.shape[1], len(C) - 1)
    if n_components:
        k = min(k, n_components)
    elif variance is not None:
        k = min(k, int(np.searchsorted(np.cumsum(vals) / vals.sum(), variance)) + 1)
    vals, vecs = vals[:k], vecs[:, :k]
    W = vecs / np.sqrt(vals + eps)
    return (X - mu) @ W


def aggregate(index: pd.DataFrame, X: np.ndarray, by: Sequence[str] = ("compound", "concentration"),
              how: str = "median", drop_controls: bool = True) -> Profiles:
    """Collapse image rows into one profile per group (median is robust to bad fields)."""
    keep = ~index["is_control"].to_numpy() if drop_controls else np.ones(len(index), bool)
    df = index.loc[keep, list(by) + ["moa"]].reset_index(drop=True)
    Xk = np.asarray(X)[keep]
    reducer = np.median if how == "median" else np.mean
    metas, rows = [], []
    for key, part in df.groupby(list(by), sort=True):
        metas.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))), "moa": part["moa"].iloc[0]})
        rows.append(reducer(Xk[part.index.to_numpy()], axis=0))
    return Profiles(pd.DataFrame(metas), np.vstack(rows))
