import numpy as np

from cellmoa.classic import field_features


def _field(n_nuclei: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.normal(0.05, 0.01, size=(3, 256, 256)).clip(0, 1)
    yy, xx = np.mgrid[:256, :256]
    for i in range(n_nuclei):  # well-separated round "nuclei" on a grid
        cy, cx = 30 + (i // 5) * 45, 30 + (i % 5) * 45
        img[0][(yy - cy) ** 2 + (xx - cx) ** 2 < 10 ** 2] = 0.9
    return img


def test_counts_nuclei():
    assert field_features(_field(7))["nuc_count"] == 7
    assert field_features(_field(15))["nuc_count"] == 15


def test_feature_vector_is_stable_and_finite():
    a, b = field_features(_field(5)), field_features(_field(5))
    assert list(a) == list(b)
    assert all(np.isfinite(v) for v in a.values())
    assert len(a) > 30
