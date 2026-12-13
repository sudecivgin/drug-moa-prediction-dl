"""Nearest-neighbour MoA evaluation, the standard protocol for BBBC021.

Each treatment profile is a query. It gets the MoA of its most similar reference
profile (cosine similarity). What counts as a valid reference decides how honest
the number is:

* ``leaky`` - every other profile, including other doses of the same compound.
* ``nsc``   - not same compound.
* ``nscb``  - not same compound and not same batch (profiles must carry a ``batch``).

Report all three side by side: the drop from leaky to NSC/NSCB is the amount of
"compound recognition" a model would otherwise get credit for.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .profiles import Profiles

MODES = ("leaky", "nsc", "nscb")


@dataclass
class Result:
    mode: str
    accuracy: float
    n_queries: int
    n_skipped: int
    predictions: pd.DataFrame = field(repr=False)

    def confusion(self) -> pd.DataFrame:
        return pd.crosstab(self.predictions["moa"], self.predictions["predicted"])


def _cosine(X: np.ndarray) -> np.ndarray:
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return Xn @ Xn.T


def nearest_neighbor_moa(profiles: Profiles, mode: str = "nsc") -> Result:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    meta = profiles.meta
    if mode == "nscb" and "batch" not in meta:
        raise ValueError("nscb needs profiles aggregated per batch: aggregate(..., by=('compound','concentration','batch'))")
    sim = _cosine(profiles.X)
    n = len(meta)
    compound = meta["compound"].to_numpy()
    batch = meta["batch"].to_numpy() if "batch" in meta else None
    moa = meta["moa"].to_numpy()

    rows, skipped = [], 0
    for i in range(n):
        valid = np.ones(n, bool)
        valid[i] = False
        if mode in ("nsc", "nscb"):
            valid &= compound != compound[i]
        if mode == "nscb":
            valid &= batch != batch[i]
        # a query whose MoA has no valid reference can never be right: skip it, as in the literature
        if not (valid & (moa == moa[i])).any():
            skipped += 1
            continue
        j = np.flatnonzero(valid)[np.argmax(sim[i, valid])]
        rows.append({**meta.iloc[i].to_dict(), "predicted": moa[j], "neighbor": compound[j],
                     "similarity": float(sim[i, j])})
    pred = pd.DataFrame(rows)
    acc = float((pred["moa"] == pred["predicted"]).mean()) if len(pred) else float("nan")
    return Result(mode, acc, len(pred), skipped, pred)


def report(results: list[Result]) -> str:
    lines = ["| protocol | accuracy | queries | skipped |", "|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r.mode.upper()} | {r.accuracy:.1%} | {r.n_queries} | {r.n_skipped} |")
    return "\n".join(lines)
