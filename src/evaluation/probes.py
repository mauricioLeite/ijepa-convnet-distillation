"""Probes sobre features congeladas: k-NN cosseno, LinearSVC e SVC RBF.

Todo probe recebe features cruas; `l2_normalize` e o scaler (ajustado só no
conjunto de ajuste, dentro do pipeline) vêm de `evaluation.preprocessing`.
C e gamma são escolhidos uma única vez (`select_svm_params`) e congelados.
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
    """k = min(KNN_MAX_K, menor contagem por classe no conjunto de ajuste)."""
    return int(min(KNN_MAX_K, np.bincount(y_fit).min()))


def make_knn(k):
    return scaled(KNeighborsClassifier(n_neighbors=k, metric="cosine"))


def make_linear_svm(C):
    # dual=False: o padrão "auto" escolhe o dual quando n < d (1% dos rótulos: 183 < 256), e o dual
    # não converge em 10.000 iterações com C >= 1; o primal resolve o mesmo problema e converge.
    return scaled(LinearSVC(C=C, dual=False, max_iter=10_000))


def make_rbf_svm(C, gamma):
    return scaled(SVC(kernel="rbf", C=C, gamma=gamma))


def fit_and_score(pipe, x_fit, y_fit, x_query, y_query) -> float:
    """L2 nos dois conjuntos, ajusta `pipe` em `x_fit` e devolve a acurácia top-1 em `x_query`."""
    pipe.fit(l2_normalize(x_fit), y_fit)
    return float(accuracy_score(y_query, pipe.predict(l2_normalize(x_query))))


def knn_accuracy(x_fit, y_fit, x_query, y_query) -> float:
    return fit_and_score(make_knn(knn_k(y_fit)), x_fit, y_fit, x_query, y_query)


def select_svm_params(x_fit, y_fit, rbf_subset: np.ndarray | None = None) -> dict:
    """Escolhe C (linear) e C, gamma (RBF) por CV; `rbf_subset` restringe só a grade RBF."""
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
    """`encoder_id` da única linha de `campaign` que casa com SVM_REFERENCE."""
    mask = np.ones(len(campaign), dtype=bool)
    for key, value in SVM_REFERENCE.items():
        mask &= (campaign[key] == value).to_numpy()
    if mask.sum() != 1:
        raise ValueError(f"esperada 1 linha casando {SVM_REFERENCE}, achei {int(mask.sum())}")
    return str(campaign.loc[mask, "encoder_id"].iloc[0])


def run_probes(encoder_id, query_split, svm_params, label_fracs=FRACS,
               draws=tuple(range(N_DRAWS)), probes=PROBES) -> pd.DataFrame:
    """Uma linha por (label_frac, draw, probe); ajusta em `train`, avalia em `query_split`."""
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
                    raise ValueError(f"probe desconhecido: {probe!r}")
                rows.append(dict(encoder_id=encoder_id, kind=meta["kind"], size=meta["size"],
                                 seed=meta["seed"], unlabeled_frac=meta["unlabeled_frac"],
                                 label_frac=frac, draw=draw, probe=probe, split=query_split,
                                 n_fit=len(rel), acc=acc, linear_C=svm_params["linear_C"],
                                 rbf_C=svm_params["rbf_C"], rbf_gamma=svm_params["rbf_gamma"],
                                 created_at=created_at))
    return pd.DataFrame(rows)


def probes_path(encoder_id, split, suffix: str = ""):
    """Destino de um CSV de probes/diagnósticos: `PROBES_ROOT/<encoder_id>_<split><suffix>.csv`."""
    return PROBES_ROOT / f"{encoder_id}_{split}{suffix}.csv"


def save_probes(df: pd.DataFrame, encoder_id, split, suffix: str = ""):
    """Grava o CSV de `probes_path`; nunca sobrescreve."""
    return write_new(probes_path(encoder_id, split, suffix), df.to_csv(index=False))
