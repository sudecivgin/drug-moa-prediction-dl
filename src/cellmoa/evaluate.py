"""Nearest-neighbour MoA evaluation, the standard protocol for BBBC021.

Each treatment profile is a query. It gets the MoA of its most similar reference
profile (cosine similarity). What counts as a valid reference decides how honest
the number is:

* ``leaky`` - every other profile, including other doses of the same compound.
* ``nsc``   - not same compound.
* ``nscb``  - not same compound and not same batch (profiles must carry a ``batch``).

Report all three side by side: the drop from leaky to NSC/NSCB is the amount of
"compound recognition" a model would otherwise get credit for.

With about 100 queries, a single accuracy carries several points of noise, so every
result also gets a 95% bootstrap interval. The bootstrap resamples *compounds*, not
queries: the doses of one compound are not independent of each other. Classes are
unbalanced (12 MoAs, 5 to 14 treatments each), so the mean per-MoA accuracy
(balanced accuracy) is reported too.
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

    def per_moa(self) -> pd.DataFrame:
        """Accuracy and number of queries for every MoA."""
        p = self.predictions.assign(correct=self.predictions["moa"] == self.predictions["predicted"])
        return p.groupby("moa").agg(accuracy=("correct", "mean"), queries=("correct", "size"))

    @property
    def balanced_accuracy(self) -> float:
        """Mean of the per-MoA accuracies: every mechanism counts the same."""
        return float(self.per_moa()["accuracy"].mean()) if len(self.predictions) else float("nan")

    def bootstrap_ci(self, n_boot: int = 2000, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
        """Percentile interval of the accuracy, resampling compounds with replacement."""
        if not len(self.predictions):
            return float("nan"), float("nan")
        p = self.predictions.assign(correct=self.predictions["moa"] == self.predictions["predicted"])
        per = p.groupby("compound")["correct"].agg(["sum", "size"])
        hits, sizes = per["sum"].to_numpy(float), per["size"].to_numpy(float)
        idx = np.random.default_rng(seed).integers(0, len(per), size=(n_boot, len(per)))
        acc = hits[idx].sum(1) / sizes[idx].sum(1)
        tail = (1 - level) / 2 * 100
        lo, hi = np.percentile(acc, [tail, 100 - tail])
        return float(lo), float(hi)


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


def report(results: list[Result], per_moa: bool = False) -> str:
    lines = ["| protocol | accuracy | 95% CI | balanced | queries | skipped |", "|---|---|---|---|---|---|"]
    for r in results:
        lo, hi = r.bootstrap_ci()
        lines.append(f"| {r.mode.upper()} | {r.accuracy:.1%} | {lo:.1%} - {hi:.1%} | "
                     f"{r.balanced_accuracy:.1%} | {r.n_queries} | {r.n_skipped} |")
    if per_moa:
        tables = {r.mode.upper(): r.per_moa() for r in results}
        moas = sorted(set().union(*(t.index for t in tables.values())))
        lines += ["", "| MoA | " + " | ".join(tables) + " |", "|---|" + "---|" * len(tables)]
        for m in moas:
            cells = [f"{t.at[m, 'accuracy']:.0%} ({t.at[m, 'queries']})" if m in t.index else "skipped"
                     for t in tables.values()]
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paired_difference(a: Result, b: Result, n_boot: int = 5000, level: float = 0.95,
                      seed: int = 0) -> dict[str, float]:
    """How much better ``b`` is than ``a`` on the same queries, with a bootstrap interval.

    Both results must come from the same protocol on the same treatments (e.g. two
    feature sets). Compounds are resampled jointly for both, so the interval is tighter than
    what two separate intervals would suggest. ``p_not_better`` is the share of
    resamples in which ``b`` is not ahead of ``a``.
    """
    if a.mode != b.mode:
        raise ValueError(f"cannot compare {a.mode} with {b.mode}")
    key = [c for c in ("compound", "concentration", "batch") if c in a.predictions and c in b.predictions]
    m = a.predictions.merge(b.predictions, on=key, suffixes=("_a", "_b"))
    if len(m) != len(a.predictions) or len(m) != len(b.predictions):
        raise ValueError("the two results do not have the same queries")
    d = (m["moa_b"] == m["predicted_b"]).astype(float) - (m["moa_a"] == m["predicted_a"]).astype(float)
    per = d.groupby(m["compound"]).agg(["sum", "size"])
    s, n = per["sum"].to_numpy(), per["size"].to_numpy(float)
    idx = np.random.default_rng(seed).integers(0, len(per), size=(n_boot, len(per)))
    boot = s[idx].sum(1) / n[idx].sum(1)
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(boot, [tail, 100 - tail])
    return {"difference": float(s.sum() / n.sum()), "ci_low": float(lo), "ci_high": float(hi),
            "p_not_better": float((boot <= 0).mean())}
