"""L2 normalization and standardization shared by probes and diagnostics.

The scaler is always fit on the fit set (the training features) and only
applied to the query set.
"""
import numpy as np
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Scale each row to unit L2 norm (zero rows stay near zero)."""
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def scaled(clf) -> Pipeline:
    """Pipeline `StandardScaler -> clf`; expects rows already L2-normalized."""
    return make_pipeline(StandardScaler(), clf)


def standardize(x_fit: np.ndarray, x_query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalize both sets, then standardize with a scaler fit on `x_fit` only."""
    f, q = l2_normalize(x_fit), l2_normalize(x_query)
    scaler = StandardScaler().fit(f)
    return scaler.transform(f), scaler.transform(q)
