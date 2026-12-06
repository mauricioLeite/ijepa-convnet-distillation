"""Probe frozen features with cosine k-NN, LinearSVC, and an RBF SVC.

Each probe receives raw features. evaluation.preprocessing provides L2
normalization and a pipeline scaler fit on the fitting set. Choose C and gamma
once with select_svm_params and keep them fixed.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC

from dataset.splits import labeled_subset, rbf_cap_indices
from evaluation import features as F
from evaluation.preprocessing import l2_normalize, scaled
from protocol import (CV_FOLDS, FRACS, KNN_MAX_K, LINEAR_C_GRID, N_DRAWS, PROBES, RBF_C_GRID,
                      RBF_GAMMA_GRID, SVM_REFERENCE)
from provenance import RESULTS_DIR, utc_stamp, write_new

PROBES_ROOT = RESULTS_DIR / "probes"


def knn_k(y_fit) -> int:
    """Return the smaller of KNN_MAX_K and the minimum fitting-set class count."""
    return int(min(KNN_MAX_K, np.bincount(y_fit).min()))


def make_knn(k):
    return scaled(KNeighborsClassifier(n_neighbors=k, metric="cosine"))


def make_linear_svm(C):
    # The default dual="auto" selects the dual when n < d (183 < 256 with 1% of labels).
    # For C >= 1 it fails to converge in 10,000 iterations. The primal solves the same problem and converges.
    return scaled(LinearSVC(C=C, dual=False, max_iter=10_000))


def make_rbf_svm(C, gamma):
    return scaled(SVC(kernel="rbf", C=C, gamma=gamma))


def fit_and_score(pipe, x_fit, y_fit, x_query, y_query) -> float:
    """L2-normalize both sets, fit pipe on x_fit, and return top-1 accuracy on x_query."""
    pipe.fit(l2_normalize(x_fit), y_fit)
    return float(accuracy_score(y_query, pipe.predict(l2_normalize(x_query))))


def knn_accuracy(x_fit, y_fit, x_query, y_query) -> float:
    return fit_and_score(make_knn(knn_k(y_fit)), x_fit, y_fit, x_query, y_query)


def select_svm_params(x_fit, y_fit, rbf_subset: np.ndarray | None = None) -> dict:
    """Select C for linear SVM and C and gamma for RBF SVM by CV. rbf_subset limits only the RBF grid."""
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=0)
    y_fit = np.asarray(y_fit)
    xl = l2_normalize(x_fit)
    linear = GridSearchCV(make_linear_svm(1.0), {"linearsvc__C": list(LINEAR_C_GRID)}, cv=cv).fit(xl, y_fit)
    idx = np.arange(len(xl)) if rbf_subset is None else np.asarray(rbf_subset)
    rbf = GridSearchCV(make_rbf_svm(1, "scale"),
                       {"svc__C": list(RBF_C_GRID), "svc__gamma": list(RBF_GAMMA_GRID)},
                       cv=cv).fit(xl[idx], y_fit[idx])
    return {"linear_C": linear.best_params_["linearsvc__C"],
            "rbf_C": rbf.best_params_["svc__C"],
            "rbf_gamma": rbf.best_params_["svc__gamma"]}


def svm_reference(campaign: pd.DataFrame) -> str:
    """Return encoder_id for the single campaign row matching SVM_REFERENCE."""
    mask = np.ones(len(campaign), dtype=bool)
    for key, value in SVM_REFERENCE.items():
        mask &= (campaign[key] == value).to_numpy()
    if mask.sum() != 1:
        raise ValueError(f"expected one row matching {SVM_REFERENCE}, found {int(mask.sum())}")
    return str(campaign.loc[mask, "encoder_id"].iloc[0])


def run_probes(encoder_id, query_split, svm_params, label_fracs=FRACS,
               draws=tuple(range(N_DRAWS)), probes=PROBES) -> pd.DataFrame:
    """Return one row per (label_frac, draw, probe). Fit on train and score on query_split."""
    x_train, y_train, _ = F.load_features(encoder_id, "train")
    x_query, y_query, _ = F.load_features(encoder_id, query_split)
    meta = json.loads((F.features_dir(encoder_id) / "train.json").read_text(encoding="utf-8"))
    created_at = utc_stamp()
    rows = []
    for frac in label_fracs:
        for draw in draws:
            for probe in probes:
                if frac == 1.0 and probe == "rbf":
                    rel = rbf_cap_indices()
                else:
                    rel = labeled_subset(frac, draw)
                x_fit, y_fit = x_train[rel], y_train[rel]
                if probe == "knn":
                    acc = knn_accuracy(x_fit, y_fit, x_query, y_query)
                elif probe == "linear":
                    acc = fit_and_score(make_linear_svm(svm_params["linear_C"]), x_fit, y_fit, x_query, y_query)
                elif probe == "rbf":
                    pipe = make_rbf_svm(svm_params["rbf_C"], svm_params["rbf_gamma"])
                    acc = fit_and_score(pipe, x_fit, y_fit, x_query, y_query)
                else:
                    raise ValueError(f"unknown probe: {probe!r}")
                rows.append(dict(encoder_id=encoder_id, kind=meta["kind"], size=meta["size"],
                                 seed=meta["seed"], unlabeled_frac=meta["unlabeled_frac"],
                                 label_frac=frac, draw=draw, probe=probe, split=query_split,
                                 n_fit=len(rel), acc=acc, linear_C=svm_params["linear_C"],
                                 rbf_C=svm_params["rbf_C"], rbf_gamma=svm_params["rbf_gamma"],
                                 created_at=created_at))
    return pd.DataFrame(rows)


def probes_path(encoder_id, split, suffix: str = ""):
    """Return the probe or diagnostics CSV path: PROBES_ROOT/<encoder_id>_<split><suffix>.csv."""
    return PROBES_ROOT / f"{encoder_id}_{split}{suffix}.csv"


def save_probes(df: pd.DataFrame, encoder_id, split, suffix: str = ""):
    """Write a new CSV at probes_path."""
    return write_new(probes_path(encoder_id, split, suffix), df.to_csv(index=False))
