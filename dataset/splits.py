from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from torchvision.datasets import EuroSAT

FRACS = (0.01, 0.10, 0.50, 1.00)
N_DRAWS = 3


def make_train_val_test_split(n_samples, targets, test_size: float = 0.2, val_size: float = 0.15,
                              seed: int = 42) -> dict:
    """Índices ABSOLUTOS. O teste é cortado primeiro; a validação sai do treino (val_size é fração do treino)."""
    train_idx, test_idx = train_test_split(
        np.arange(n_samples), test_size=test_size, stratify=targets, random_state=seed)
    train_idx, val_idx = train_test_split(
        train_idx, test_size=val_size, stratify=targets[train_idx], random_state=seed)
    return {"train": np.sort(train_idx), "val": np.sort(val_idx), "test": np.sort(test_idx)}


def make_label_subsets(y_train: np.ndarray, fracs=FRACS, n_draws=N_DRAWS) -> dict:
    """Índices RELATIVOS ao split de treino (0 .. len(y_train)-1)."""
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


def build_splits(root="data", out="artifacts/splits.npz", overwrite=False):
    out = Path(out)
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} já existe; use overwrite=True conscientemente.")

    targets = np.asarray(EuroSAT(root=root, download=True).targets)
    splits = make_train_val_test_split(len(targets), targets)
    y_train = targets[splits["train"]]          # treino já sem a validação, na mesma ordem dos índices
    subsets = make_label_subsets(y_train)

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **splits, **subsets)


def load_splits(path="artifacts/splits.npz"):
    """
    Carrega os splits do dataset.

    Retorna:
        splits: dict com chaves "train", "val" e "test", com os índices absolutos (no EuroSAT) de cada split.
        subsets: dict com chaves do tipo "frac{frac:.2f}_draw{draw}", cada uma contendo os índices correspondentes ao subset de treino
                 para a fração e draw especificados. Os índices são relativos ao split de treino (0 .. len(y_train)-1).
    """
    data = np.load(path)
    splits = {k: data[k] for k in ("train", "val", "test")}
    subsets = {k: data[k] for k in data.files if k.startswith("frac")}
    return splits, subsets


if __name__ == "__main__":
    build_splits()