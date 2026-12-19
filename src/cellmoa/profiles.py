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


def standardize_to_controls(index: pd.DataFrame, X: np.ndarray, by: str = "plate", eps: float = 1e-6) -> np.ndarray:
    """Z-score every feature against the DMSO controls of the same plate (or batch).

    Removes plate-level shifts in brightness, staining and cell density.
    Groups without controls are standardised against all controls.
    """
    X = np.asarray(X, dtype=np.float64)
    out = np.empty_like(X)
    ctrl = index["is_control"].to_numpy()
    groups = index[by].to_numpy()
    g_mu, g_sd = X[ctrl].mean(0), X[ctrl].std(0) + eps
    for g in np.unique(groups):
        rows = groups == g
        c = rows & ctrl
        mu, sd = (X[c].mean(0), X[c].std(0) + eps) if c.sum() >= 2 else (g_mu, g_sd)
        out[rows] = (X[rows] - mu) / sd
    return out


def tvn(index: pd.DataFrame, X: np.ndarray, eps: float = 1e-6, n_components: int | None = None) -> np.ndarray:
    """Typical variation normalisation: whiten features with PCA fitted on controls.

    Directions in which control cells vary a lot (nuisance variation) are scaled down,
    rare directions scaled up. Follows the idea of Ando et al. (2017).

    ``n_components`` keeps only the top principal components of the controls. With more
    features than control fields (e.g. 2048 CNN features, a few hundred DMSO fields) the
    control covariance is rank-deficient, and whitening every direction would multiply
    directions in which the controls do not vary at all by about ``1/sqrt(eps)``.
    The default keeps ``min(n_features, n_controls - 1)`` components.
    """
    X = np.asarray(X, dtype=np.float64)
    C = X[index["is_control"].to_numpy()]
    if len(C) < 2:
        raise ValueError("tvn needs at least two control rows")
    mu = C.mean(0)
    cov = np.cov(C - mu, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)           # ascending
    k = n_components or min(X.shape[1], len(C) - 1)
    vals, vecs = vals[::-1][:k], vecs[:, ::-1][:, :k]
    W = vecs / np.sqrt(np.maximum(vals, 0) + eps)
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
