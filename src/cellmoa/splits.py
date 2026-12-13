"""Train/test splits that do and do not leak compound identity.

The central pitfall of BBBC021: images of the same compound look alike for reasons
that have nothing to do with the mechanism of action (dose, the compound's own side
effects, the plate it was on). A random image-level split puts the same compound in
train and test, so a model can score high by recognising compounds, not mechanisms.

* ``random_split``       - leaky baseline, kept on purpose so the gap can be reported.
* ``leave_one_compound_out`` - NSC ("not same compound"): the held-out compound is
  never seen in training.
* ``leave_one_compound_out`` with ``exclude_batches=True`` - NSCB ("not same compound
  or batch"): in addition, training drops every image from the held-out compound's
  batches, so batch effects cannot help either.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    name: str
    train: np.ndarray  # row positions into the index
    test: np.ndarray


def random_split(index: pd.DataFrame, test_frac: float = 0.2, seed: int = 0) -> Fold:
    labelled = np.flatnonzero(~index["is_control"].to_numpy())
    rng = np.random.default_rng(seed)
    rng.shuffle(labelled)
    n_test = int(round(len(labelled) * test_frac))
    return Fold("random", train=np.sort(labelled[n_test:]), test=np.sort(labelled[:n_test]))


def leave_one_compound_out(index: pd.DataFrame, exclude_batches: bool = False) -> Iterator[Fold]:
    labelled = ~index["is_control"].to_numpy()
    compounds = index["compound"].to_numpy()
    batches = index["batch"].to_numpy()
    for compound in sorted(set(compounds[labelled])):
        test_mask = labelled & (compounds == compound)
        train_mask = labelled & (compounds != compound)
        if exclude_batches:
            train_mask &= ~np.isin(batches, np.unique(batches[test_mask]))
        yield Fold(compound, train=np.flatnonzero(train_mask), test=np.flatnonzero(test_mask))


def assert_no_compound_leakage(index: pd.DataFrame, fold: Fold) -> None:
    shared = set(index["compound"].iloc[fold.train]) & set(index["compound"].iloc[fold.test])
    if shared:
        raise AssertionError(f"fold {fold.name}: compounds in both train and test: {sorted(shared)}")
