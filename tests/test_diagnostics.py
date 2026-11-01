import numpy as np

import evaluation.diagnostics as D


def _blobs(n, seed):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 10
    return (rng.normal(size=(n, 10)) * 0.1 + 3 * np.eye(10)[y]).astype(np.float32), y


def test_dim_std_collapse_vs_spread():
    collapsed = np.tile(np.array([1.0, 0, 0, 0], np.float32), (50, 1))
    spread = np.random.default_rng(0).normal(size=(50, 4)).astype(np.float32)
    assert D.dim_std(collapsed) < 1e-6 and D.dim_std(spread) > 0.2


def test_kmeans_scores_on_blobs():
    (xf, _), (xq, yq) = _blobs(300, 0), _blobs(300, 1)
    s = D.kmeans_scores(xf, xq, yq)
    assert s["nmi"] > 0.95 and s["ari"] > 0.95


def test_representation_diagnostics_fits_scaler_on_reference(monkeypatch):
    seen, real = {}, D.standardize

    def spy(x_fit, x_query):
        seen["fit"] = x_fit
        return real(x_fit, x_query)

    monkeypatch.setattr(D, "standardize", spy)
    (xf, yf), (xq, yq) = _blobs(300, 0), _blobs(200, 1)
    r = D.representation_diagnostics(xf, yf, xq, yq)
    assert set(r) == {"knn", "dim_std", "nmi", "ari"} and seen["fit"] is xf and r["knn"] > 0.9


def test_tsne_shape():
    (xf, _), (xq, _) = _blobs(200, 0), _blobs(120, 1)
    assert D.tsne_2d(xf, xq, seed=0).shape == (120, 2)
