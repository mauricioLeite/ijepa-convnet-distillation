import numpy as np, pandas as pd, pytest
from protocol import LINEAR_C_GRID
from evaluation.preprocessing import l2_normalize
from evaluation.probes import knn_k, make_knn, make_linear_svm, make_rbf_svm, fit_and_score, knn_accuracy, select_svm_params, svm_reference

rng = np.random.default_rng(0)
def blobs(n, d=8, k=4, sep=5.0):
    y = np.arange(n) % k
    return (rng.normal(size=(n, d)) + sep * np.eye(k, d)[y]).astype(np.float32), y

def test_knn_k_rule():
    assert knn_k(np.repeat(np.arange(10), 30)) == 20
    assert knn_k(np.array([0] * 7 + [1] * 50)) == 7

def test_pipelines_have_scaler_first():
    for p in (make_knn(3), make_linear_svm(1.0), make_rbf_svm(1.0, "scale")):
        assert type(p.steps[0][1]).__name__ == "StandardScaler" and len(p.steps) == 2

def test_scaler_fit_only_on_fit_set():
    xf, yf = blobs(40); xq, yq = blobs(40)
    p = make_linear_svm(1.0)
    fit_and_score(p, xf, yf, xq, yq)
    assert np.allclose(p.named_steps["standardscaler"].mean_, l2_normalize(xf).mean(0), atol=1e-5)

def test_separable_blobs_score_high():
    xf, yf = blobs(200); xq, yq = blobs(80)
    assert knn_accuracy(xf, yf, xq, yq) > 0.9
    assert fit_and_score(make_rbf_svm(10, "scale"), xf, yf, xq, yq) > 0.9

def test_select_svm_params_keys_and_grid():
    x, y = blobs(120)
    sp = select_svm_params(x, y, rbf_subset=np.arange(60))
    assert sp["linear_C"] in (0.01, 0.1, 1, 10) and sp["rbf_C"] in (1, 10) and sp["rbf_gamma"] in ("scale", 0.01)

def test_svm_reference_needs_exactly_one_row():
    rows = [dict(encoder_id="r1", kind="vicreg", size="small", seed=0, unlabeled_frac=1.0),
            dict(encoder_id="r2", kind="distill", size="small", seed=0, unlabeled_frac=1.0)]
    assert svm_reference(pd.DataFrame(rows)) == "r1"
    with pytest.raises(ValueError):
        svm_reference(pd.DataFrame(rows + [dict(rows[0], encoder_id="r3")]))
    with pytest.raises(ValueError):
        svm_reference(pd.DataFrame(rows[1:]))

def _teacher_features(tmp_path, monkeypatch):
    import evaluation.features as F
    from dataset.splits import load_splits
    monkeypatch.setattr(F, "FEATURES_ROOT", tmp_path / "f")
    s, _ = load_splits(); ident = F.expected_identity("teacher", teacher_norm="imagenet")
    for split in ("train", "val"):
        y = np.arange(len(s[split])) % 10
        F.save_features("teacher_imagenet", split, rng.normal(size=(len(y), 6)).astype(np.float32), y, s[split], ident)

def test_run_probes_rows_and_params(tmp_path, monkeypatch):
    import evaluation.probes as P
    _teacher_features(tmp_path, monkeypatch)
    sp = {"linear_C": 1.0, "rbf_C": 1, "rbf_gamma": "scale"}
    df = P.run_probes("teacher_imagenet", "val", sp, label_fracs=(0.01,), draws=(0, 1), probes=("knn", "linear"))
    assert len(df) == 4 and set(df.columns) >= {"encoder_id", "kind", "size", "seed", "unlabeled_frac", "label_frac", "draw",
                                                "probe", "split", "n_fit", "acc", "linear_C", "rbf_C", "rbf_gamma", "created_at"}
    assert (df.split == "val").all() and df.n_fit.between(170, 200).all() and (df.linear_C == 1.0).all()

def test_save_probes_refuses_overwrite(tmp_path, monkeypatch):
    import evaluation.probes as P
    monkeypatch.setattr(P, "PROBES_ROOT", tmp_path)
    df = pd.DataFrame({"acc": [0.5]})
    assert P.save_probes(df, "x", "val", suffix="_prelim") == tmp_path / "x_val_prelim.csv"
    with pytest.raises(FileExistsError):
        P.save_probes(df, "x", "val", suffix="_prelim")

def test_rbf_at_full_labels_uses_the_cap(tmp_path, monkeypatch):
    import evaluation.probes as P
    _teacher_features(tmp_path, monkeypatch)
    monkeypatch.setattr(P, "rbf_cap_indices", lambda: np.arange(0, 18360, 91))
    sp = {"linear_C": 1.0, "rbf_C": 1, "rbf_gamma": "scale"}
    df = P.run_probes("teacher_imagenet", "val", sp, label_fracs=(1.0,), draws=(0,), probes=("knn", "rbf"))
    assert df.set_index("probe").n_fit.to_dict() == {"knn": 18360, "rbf": 202}

@pytest.mark.data
@pytest.mark.slow
@pytest.mark.parametrize("frac,C", [(1.00, 1.0)] + [(0.01, C) for C in LINEAR_C_GRID])
def test_linear_svm_converges_on_student_features(frac, C):
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    import evaluation.features as F
    from dataset.splits import labeled_subset
    if not (F.features_dir("random_small_s0") / "train.npz").exists():
        pytest.skip("missing features/random_small_s0/train.npz")
    x, y, _ = F.load_features("random_small_s0", "train")
    rel = labeled_subset(frac, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        make_linear_svm(C).fit(l2_normalize(x[rel]), y[rel])
