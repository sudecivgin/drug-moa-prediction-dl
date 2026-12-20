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
    Z = tvn(index, X, variance=None)
    assert np.allclose(np.cov(Z, rowvar=False), np.eye(3), atol=0.1)
    assert tvn(index, X).shape[1] < 3  # the default drops the 0.1-scale direction


def test_aggregate_one_profile_per_treatment(data):
    index, X = data
    prof = aggregate(index, X)
    assert len(prof.meta) == index.loc[~index["is_control"], "treatment"].nunique()
    assert prof.X.shape == (len(prof.meta), X.shape[1])


def _result(correct_by_compound):
    """A Result with one query per (compound, correct?) entry."""
    from cellmoa.evaluate import Result

    rows = [{"compound": c, "moa": m, "predicted": m if ok else "other"}
            for c, m, ok in correct_by_compound]
    pred = pd.DataFrame(rows)
    return Result("nsc", float((pred["moa"] == pred["predicted"]).mean()), len(pred), 0, pred)


def test_bootstrap_ci_brackets_accuracy_and_resamples_compounds():
    rows = [(f"c{i}", f"m{i % 3}", i % 2 == 0) for i in range(30) for _ in range(3)]
    r = _result(rows)
    lo, hi = r.bootstrap_ci()
    assert lo <= r.accuracy <= hi and hi - lo > 0.1
    # every compound is all right or all wrong: resampling compounds must not shrink the
    # interval as if the 90 queries were independent
    q_sd = np.sqrt(r.accuracy * (1 - r.accuracy) / len(rows))
    assert hi - lo > 1.5 * 2 * 1.96 * q_sd


def test_balanced_accuracy_weights_every_moa_equally():
    rows = [("a", "big", True)] * 9 + [("b", "small", False)]
    r = _result(rows)
    assert r.accuracy == 0.9 and r.balanced_accuracy == 0.5
    assert r.per_moa().loc["small", "queries"] == 1


def test_report_lists_per_moa(data):
    from cellmoa.evaluate import report

    index, X = data
    text = report(run_protocols(index, X, "controls"), per_moa=True)
    assert "95% CI" in text and "| MoA |" in text


def test_paired_difference(data):
    from cellmoa.evaluate import paired_difference

    index, X = data
    raw, norm = run_protocols(index, X, "none")[2], run_protocols(index, X, "controls")[2]
    d = paired_difference(raw, norm)
    assert d["difference"] == pytest.approx(norm.accuracy - raw.accuracy)
    assert 0 < d["ci_low"] <= d["difference"] <= d["ci_high"] and d["p_not_better"] < 0.05
    assert paired_difference(raw, raw)["difference"] == 0
    with pytest.raises(ValueError):
        paired_difference(raw, run_protocols(index, X, "none")[1])


def test_tvn_rank_deficient_controls_stay_finite():
    rng = np.random.default_rng(3)
    index = pd.DataFrame({"is_control": [True] * 20 + [False] * 5})
    X = rng.normal(size=(25, 100))  # more features than controls
    Z = tvn(index, X, variance=None)
    assert Z.shape == (25, 19) and np.isfinite(Z).all()
    assert np.abs(Z).max() < 100  # no direction blown up by 1/sqrt(eps)
    assert tvn(index, X, n_components=5).shape == (25, 5)


def test_pooled_scale_survives_few_controls_per_plate():
    rng = np.random.default_rng(4)
    plates = np.repeat([f"p{i}" for i in range(10)], 14)
    index = pd.DataFrame({"plate": plates, "is_control": np.tile([True] * 4 + [False] * 10, 10)})
    X = rng.normal(size=(140, 500))
    X[:, :20] = np.round(X[:, :20])  # coarse features: some plates' 4 controls are all equal
    pooled = standardize_to_controls(index, X)
    group = standardize_to_controls(index, X, scale="group")
    assert np.abs(pooled).max() < 20 < np.abs(group).max()
