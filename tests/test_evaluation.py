import numpy as np
import pandas as pd
import pytest

from cellmoa.cli import run_protocols
from cellmoa.evaluate import nearest_neighbor_moa
from cellmoa.profiles import Profiles, aggregate, standardize_to_controls, tvn
from cellmoa.splits import assert_no_compound_leakage, leave_one_compound_out, random_split
from cellmoa.synthetic import make_dataset


@pytest.fixture(scope="module")
def data():
    return make_dataset(seed=0)


def test_nsc_folds_never_share_compounds(data):
    index, _ = data
    folds = list(leave_one_compound_out(index))
    assert len(folds) == index.loc[~index["is_control"], "compound"].nunique()
    for f in folds:
        assert_no_compound_leakage(index, f)
        assert not index["is_control"].iloc[f.train].any()


def test_nscb_folds_also_drop_batches(data):
    index, _ = data
    for f in leave_one_compound_out(index, exclude_batches=True):
        assert not set(index["batch"].iloc[f.train]) & set(index["batch"].iloc[f.test])


def test_random_split_leaks(data):
    index, _ = data
    with pytest.raises(AssertionError):
        assert_no_compound_leakage(index, random_split(index))


def test_leaky_beats_nsc_beats_nscb(data):
    index, X = data
    leaky, nsc, nscb = run_protocols(index, X, "none")
    assert leaky.accuracy > nsc.accuracy > nscb.accuracy


def test_control_normalization_helps_nscb(data):
    index, X = data
    raw = run_protocols(index, X, "none")[2].accuracy
    norm = run_protocols(index, X, "controls")[2].accuracy
    assert norm > raw


def test_nsc_excludes_same_compound():
    meta = pd.DataFrame({"compound": ["a", "a", "b"], "concentration": [1, 2, 1], "moa": ["m1", "m1", "m1"]})
    X = np.array([[1.0, 0], [1.0, 0], [0.6, 0.8]])
    res = nearest_neighbor_moa(Profiles(meta, X), "nsc")
    assert set(res.predictions["neighbor"]) <= {"a", "b"}
    assert (res.predictions.loc[res.predictions["compound"] == "a", "neighbor"] == "b").all()


def test_queries_without_valid_reference_are_skipped():
    meta = pd.DataFrame({"compound": ["a", "b"], "concentration": [1, 1], "moa": ["m1", "m2"]})
    res = nearest_neighbor_moa(Profiles(meta, np.eye(2)), "nsc")
    assert res.n_queries == 0 and res.n_skipped == 2


def test_standardize_removes_plate_shift():
    rng = np.random.default_rng(1)
    index = pd.DataFrame({"plate": ["p1"] * 50 + ["p2"] * 50, "is_control": [True] * 100})
    X = rng.normal(size=(100, 4))
    X[50:] += 10
    Z = standardize_to_controls(index, X)
    assert abs(Z[:50].mean() - Z[50:].mean()) < 0.5


def test_tvn_whitens_controls():
    rng = np.random.default_rng(2)
    index = pd.DataFrame({"is_control": [True] * 500})
    X = rng.normal(size=(500, 3)) @ np.array([[5, 0, 0], [1, 1, 0], [0, 0, 0.1]])
    Z = tvn(index, X)
    assert np.allclose(np.cov(Z, rowvar=False), np.eye(3), atol=0.1)


def test_aggregate_one_profile_per_treatment(data):
    index, X = data
    prof = aggregate(index, X)
    assert len(prof.meta) == index.loc[~index["is_control"], "treatment"].nunique()
    assert prof.X.shape == (len(prof.meta), X.shape[1])
