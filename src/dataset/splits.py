import io
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from torchvision.datasets import EuroSAT

from protocol import FRACS, N_DRAWS
from provenance import write_new

UNLABELED50_PATH = Path("artifacts/unlabeled50.npz")
RBF_CAP_PATH = Path("artifacts/rbf_cap10k.npz")
N_TRAIN = 18360


def make_train_val_test_split(n_samples, targets, test_size: float = 0.2, val_size: float = 0.15,
                              seed: int = 42) -> dict:
    """Return absolute indices. Hold out the test set first, then take `val_size` of the remainder for validation."""
    train_idx, test_idx = train_test_split(
        np.arange(n_samples), test_size=test_size, stratify=targets, random_state=seed)
    train_idx, val_idx = train_test_split(
        train_idx, test_size=val_size, stratify=targets[train_idx], random_state=seed)
    return {"train": np.sort(train_idx), "val": np.sort(val_idx), "test": np.sort(test_idx)}


def make_stratified_subset(y_train: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Return `n` sorted indices relative to the training split, stratified by class."""
    idx, _ = train_test_split(np.arange(len(y_train)), train_size=n, stratify=y_train, random_state=seed)
    return np.sort(idx)


def make_label_subsets(y_train: np.ndarray, fracs=FRACS, n_draws=N_DRAWS) -> dict:
    """Return indices relative to the training split (0 through len(y_train) - 1)."""
    subsets = {}
    for frac in fracs:
        for draw in range(n_draws):
            key = f"frac{frac:.2f}_draw{draw}"
            if frac == 1.0:
                subsets[key] = np.arange(len(y_train))
            else:
                idx, _ = train_test_split(np.arange(len(y_train)), train_size=frac,
                                          stratify=y_train, random_state=draw)
                subsets[key] = np.sort(idx)
    return subsets


def build_splits(root="data", out="artifacts/splits.npz"):
    """Raise FileExistsError if `out` exists, before loading EuroSAT."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} already exists. Move it first with provenance.supersede.")

    targets = np.asarray(EuroSAT(root=root, download=True).targets)
    splits = make_train_val_test_split(len(targets), targets)
    y_train = targets[splits["train"]]  # Training labels in index order, with validation held out.
    subsets = make_label_subsets(y_train)

    buf = io.BytesIO()
    np.savez(buf, **splits, **subsets)
    write_new(out, buf.getvalue())


def load_splits(path="artifacts/splits.npz"):
    """
    Load the dataset splits.

    Returns:
        splits: Dictionary with absolute EuroSAT indices for the "train", "val", and "test" splits.
        subsets: Dictionary keyed by "frac{frac:.2f}_draw{draw}". Each value contains the subset indices for
                 that fraction and draw, relative to the training split (0 through len(y_train) - 1).
    """
    data = np.load(path)
    splits = {k: data[k] for k in ("train", "val", "test")}
    subsets = {k: data[k] for k in data.files if k.startswith("frac")}
    return splits, subsets


def labeled_subset(frac: float, draw: int) -> np.ndarray:
    """Return training-relative indices for the labeled subset drawn at (`frac`, `draw`)."""
    _, subsets = load_splits()
    return subsets[f"frac{frac:.2f}_draw{draw}"]


def unlabeled_indices(frac: float) -> np.ndarray:
    """Return training-relative indices to use without labels (1.0 for all, 0.5 for artifacts/unlabeled50.npz)."""
    if frac == 1.0:
        return np.arange(N_TRAIN)
    if frac == 0.5:
        return np.load(UNLABELED50_PATH)["train_rel"]
    raise ValueError(f"unlabeled_frac must be 0.5 or 1.0, got {frac}")


def rbf_cap_indices() -> np.ndarray:
    """Return training-relative indices for the 10,000-sample cap on the RBF SVM."""
    return np.load(RBF_CAP_PATH)["train_rel"]
