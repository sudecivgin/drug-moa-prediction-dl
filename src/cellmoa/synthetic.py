"""A synthetic stand-in for BBBC021 features, for tests and for explaining the protocol.

Each image feature vector is the sum of four parts:

* a MoA signal shared by all compounds with the same mechanism (what we want to find),
* a compound "fingerprint" shared by all doses of one compound (a shortcut),
* a batch shift shared by everything imaged in the same week (another shortcut:
  compounds of one MoA tend to be imaged in the same weeks, as in real screens),
* noise.

With strong shortcuts, leaky evaluation looks great, NSC drops, NSCB drops further,
and control-based normalisation recovers part of the NSCB drop. The real data behaves
the same way qualitatively; the numbers here mean nothing about BBBC021 itself.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_dataset(n_moa: int = 6, compounds_per_moa: int = 3, doses: int = 2, n_batches: int = 3,
                 batches_per_compound: int = 2, images_per_cell: int = 6, n_controls: int = 24,
                 dim: int = 32, moa_strength: float = 1.0, compound_strength: float = 1.2,
                 batch_strength: float = 2.0, noise: float = 0.6, seed: int = 0):
    """Return (index, X) shaped like a real image index and its feature matrix."""
    rng = np.random.default_rng(seed)
    moa_centers = rng.normal(size=(n_moa, dim)) * moa_strength
    batch_shift = rng.normal(size=(n_batches, dim)) * batch_strength
    batches = [f"Week{b + 1}" for b in range(n_batches)]

    rows, feats = [], []
    for m in range(n_moa):
        for k in range(compounds_per_moa):
            name = f"cmpd_{m}_{k}"
            fingerprint = rng.normal(size=dim) * compound_strength
            home = m % n_batches  # compounds of one MoA share a "home" week
            others = [b for b in range(n_batches) if b != home]
            for b in [home, *rng.choice(others, size=batches_per_compound - 1, replace=False)]:
                for d in range(doses):
                    for _ in range(images_per_cell):
                        rows.append({"compound": name, "concentration": float(10 ** -d), "moa": f"moa_{m}",
                                     "batch": batches[b], "plate": f"{batches[b]}_p1", "is_control": False})
                        feats.append(moa_centers[m] + fingerprint + batch_shift[b] + rng.normal(size=dim) * noise)
    for b in range(n_batches):
        for _ in range(n_controls):
            rows.append({"compound": "DMSO", "concentration": 0.0, "moa": "DMSO",
                         "batch": batches[b], "plate": f"{batches[b]}_p1", "is_control": True})
            feats.append(batch_shift[b] + rng.normal(size=dim) * noise)

    index = pd.DataFrame(rows)
    index["treatment"] = index["compound"] + "@" + index["concentration"].map(lambda c: f"{c:g}")
    return index, np.asarray(feats)
