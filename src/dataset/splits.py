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
    """Índices ABSOLUTOS. O teste é cortado primeiro; a validação sai do treino (val_size é fração do treino)."""
    train_idx, test_idx = train_test_split(
        np.arange(n_samples), test_size=test_size, stratify=targets, random_state=seed)
    train_idx, val_idx = train_test_split(
        train_idx, test_size=val_size, stratify=targets[train_idx], random_state=seed)
    return {"train": np.sort(train_idx), "val": np.sort(val_idx), "test": np.sort(test_idx)}


def make_stratified_subset(y_train: np.ndarray, n: int, seed: int) -> np.ndarray:
    """n índices RELATIVOS ao treino, estratificados por classe, ordenados."""
    idx, _ = train_test_split(np.arange(len(y_train)), train_size=n, stratify=y_train, random_state=seed)
    return np.sort(idx)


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


def build_splits(root="data", out="artifacts/splits.npz"):
    """Nunca sobrescreve: FileExistsError se `out` existe (conferido antes de ler o EuroSAT)."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} já existe; mova-o antes com provenance.supersede.")

    targets = np.asarray(EuroSAT(root=root, download=True).targets)
    splits = make_train_val_test_split(len(targets), targets)
    y_train = targets[splits["train"]]          # treino já sem a validação, na mesma ordem dos índices
    subsets = make_label_subsets(y_train)

    buf = io.BytesIO()
    np.savez(buf, **splits, **subsets)
    write_new(out, buf.getvalue())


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


def labeled_subset(frac: float, draw: int) -> np.ndarray:
    """Índices RELATIVOS ao treino do sorteio rotulado (frac, draw)."""
    _, subsets = load_splits()
    return subsets[f"frac{frac:.2f}_draw{draw}"]


def unlabeled_indices(frac: float) -> np.ndarray:
    """Índices RELATIVOS ao treino usados sem rótulos: 1.0 = todos, 0.5 = artifacts/unlabeled50.npz."""
    if frac == 1.0:
        return np.arange(N_TRAIN)
    if frac == 0.5:
        return np.load(UNLABELED50_PATH)["train_rel"]
    raise ValueError(f"unlabeled_frac deve ser 0.5 ou 1.0, recebido {frac}")


def rbf_cap_indices() -> np.ndarray:
    """Índices RELATIVOS ao treino do teto de 10.000 amostras do SVM RBF."""
    return np.load(RBF_CAP_PATH)["train_rel"]
