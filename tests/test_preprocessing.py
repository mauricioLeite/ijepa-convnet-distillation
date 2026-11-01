import numpy as np
from sklearn.svm import LinearSVC
from evaluation.preprocessing import l2_normalize, scaled, standardize

rng = np.random.default_rng(0)

def test_l2_unit_norm():
    x = rng.normal(size=(20, 8)).astype(np.float32)
    assert np.allclose(np.linalg.norm(l2_normalize(x), axis=1), 1.0, atol=1e-5)

def test_scaled_puts_scaler_first():
    assert [type(s).__name__ for _, s in scaled(LinearSVC()).steps] == ["StandardScaler", "LinearSVC"]

def test_standardize_fits_on_fit_set_only():
    xf, xq = rng.normal(size=(40, 6)), rng.normal(loc=3.0, size=(30, 6))
    sf, sq = standardize(xf, xq)
    assert np.allclose(sf.mean(0), 0, atol=1e-6) and not np.allclose(sq.mean(0), 0, atol=0.5)
