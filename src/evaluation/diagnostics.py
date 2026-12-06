"""Representation diagnostics: k-NN, per-dimension standard deviation, k-means (NMI/ARI), and t-SNE.

representation_diagnostics is the project's entry point for encoder diagnostics.
Fit the scaler on x_fit and apply it to the query set.
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from evaluation.preprocessing import l2_normalize, standardize
from evaluation.probes import knn_accuracy
from protocol import KMEANS_K, KMEANS_N_INIT


def dim_std(feats) -> float:
    """Mean standard deviation across dimensions of the L2-normalized features."""
    return float(l2_normalize(feats).std(axis=0).mean())


def kmeans_scores(x_fit, x_query, y_query, k=KMEANS_K, n_init=KMEANS_N_INIT, seed=0) -> dict:
    """Compute k-means NMI and ARI on x_query standardized with a scaler fit on x_fit."""
    _, q = standardize(x_fit, x_query)
    pred = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(q)
    return {"nmi": float(normalized_mutual_info_score(y_query, pred)),
            "ari": float(adjusted_rand_score(y_query, pred))}


def representation_diagnostics(x_fit, y_fit, x_query, y_query) -> dict:
    """Return knn, dim_std (on the query), nmi, and ari. Fit on x_fit and evaluate on x_query."""
    return {"knn": knn_accuracy(x_fit, y_fit, x_query, y_query),
            "dim_std": dim_std(x_query),
            **kmeans_scores(x_fit, x_query, y_query)}


def tsne_2d(x_fit, x_query, seed=0) -> np.ndarray:
    """Project the query to two dimensions with standardization, PCA(min(50, d)), and TSNE(perplexity=30)."""
    _, q = standardize(x_fit, x_query)
    q = PCA(n_components=min(50, q.shape[1]), random_state=seed).fit_transform(q)
    return TSNE(n_components=2, perplexity=30, random_state=seed).fit_transform(q)
