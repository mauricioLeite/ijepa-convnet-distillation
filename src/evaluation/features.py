"""Cache de features com identidade validada.

Formato: `features/<encoder_id>/<split>.npz` (`feats`, `labels`, `indices`) e
`<split>.json` (identidade do encoder + `encoder_id`, `split`, `n`,
`feature_dim`, `created_at`, `torch`). Cada par é escrito uma única vez com
`write_new`. Toda leitura recalcula a identidade esperada a partir dos arquivos
atuais (inicialização, `final.pt`, revisão do professor) e recusa o cache se algo
mudou: features de encoders diferentes nunca se misturam.
"""
import io
import json
import os
from pathlib import Path

import numpy as np
import torch

from dataset.splits import load_splits
from models.student import init_path
from protocol import TEACHER_REVISION
from provenance import FEATURES_DIR, sha256_file, utc_stamp, write_new
from training.run_dir import load_config

FEATURES_ROOT = FEATURES_DIR
PREPROCESSING = "eval_transform 96px imagenet-norm"

SPLITS = ("train", "val", "test")


def features_dir(encoder_id: str) -> Path:
    return Path(FEATURES_ROOT) / encoder_id


def encoder_id(kind, size=None, seed=None, run_dir=None, teacher_norm=None) -> str:
    if kind == "random":
        return f"random_{size}_s{seed}"
    if kind == "teacher":
        return f"teacher_{teacher_norm}"
    if kind in ("vicreg", "distill"):
        return Path(run_dir).name
    raise ValueError(f"kind desconhecido: {kind!r}")


_encoder_id = encoder_id  # os parâmetros `encoder_id` abaixo escondem a função


def _id_of(ident: dict) -> str:
    """Nome de pasta que uma identidade determina."""
    return _encoder_id(ident["kind"], ident["size"], ident["seed"], ident["run_dir"], ident["teacher_norm"])


def expected_identity(kind, size=None, seed=None, run_dir=None, teacher_norm=None) -> dict:
    """Identidade que o encoder tem agora, lida dos arquivos atuais (sem carregar o modelo)."""
    ident = dict(kind=kind, size=None, seed=None, unlabeled_frac=None, run_dir=None,
                 teacher_norm=None, teacher_revision=None, checkpoint_sha256=None,
                 preprocessing=PREPROCESSING)
    if kind == "random":
        ident.update(size=size, seed=seed, checkpoint_sha256=sha256_file(init_path(size, seed)))
    elif kind == "teacher":
        ident.update(teacher_norm=teacher_norm, teacher_revision=TEACHER_REVISION)
    elif kind in ("vicreg", "distill"):
        run_dir = Path(os.path.relpath(run_dir))  # sempre relativo à raiz do repo (diretório de trabalho): uma grafia só
        cfg = load_config(run_dir)
        if cfg.method != kind:
            raise ValueError(f"{run_dir} é um run {cfg.method!r}, não {kind!r}")
        ident.update(size=cfg.size, seed=cfg.seed, unlabeled_frac=cfg.unlabeled_frac,
                     run_dir=str(run_dir), checkpoint_sha256=sha256_file(run_dir / "final.pt"))
    else:
        raise ValueError(f"kind desconhecido: {kind!r}")
    return ident


def check_meta(found: dict, expected: dict, what: str) -> None:
    """ValueError listando cada chave de `expected` cujo valor difere em `found`."""
    diffs = [f"{k}: gravado={found.get(k)!r}, esperado={v!r}" for k, v in expected.items()
             if found.get(k) != v]
    if diffs:
        raise ValueError(f"{what}: identidade incompatível; " + "; ".join(diffs))


def save_features(encoder_id, split, feats, labels, indices, identity: dict) -> Path:
    """Grava `<split>.npz` e `<split>.json` (nunca sobrescreve); devolve o caminho do .npz."""
    if split not in SPLITS:
        raise ValueError(f"split inválido: {split!r}")
    feats = np.asarray(feats, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    indices = np.asarray(indices)
    if feats.ndim != 2 or not (len(feats) == len(labels) == len(indices)):
        raise ValueError(f"formas incompatíveis: feats {feats.shape}, labels {labels.shape}, "
                         f"indices {indices.shape}")
    check_meta({"encoder_id": _id_of(identity)}, {"encoder_id": encoder_id}, "save_features")
    out = features_dir(encoder_id)
    npz_path, json_path = out / f"{split}.npz", out / f"{split}.json"
    for p in (npz_path, json_path):  # confere os dois antes de gravar qualquer um
        if p.exists():
            raise FileExistsError(p)
    meta = dict(identity, encoder_id=encoder_id, split=split, n=len(feats),
                feature_dim=int(feats.shape[1]), created_at=utc_stamp(), torch=torch.__version__)
    meta_text = json.dumps(meta, indent=2)  # antes de gravar: erro de serialização não deixa arquivo órfão
    buf = io.BytesIO()
    np.savez(buf, feats=feats, labels=labels, indices=indices)
    write_new(npz_path, buf.getvalue())
    write_new(json_path, meta_text)  # o .json por último: marca o par completo
    return npz_path


def load_features(encoder_id, split, expected: dict | None = None):
    """Devolve (feats, labels, indices) depois de validar a identidade e a ordem dos índices."""
    out = features_dir(encoder_id)
    meta = json.loads((out / f"{split}.json").read_text(encoding="utf-8"))
    what = f"{encoder_id}/{split}"
    check_meta(meta, {"encoder_id": encoder_id, "split": split}, what)
    # o nome da pasta tem de ser o que a identidade gravada determina
    check_meta({"encoder_id": _id_of(meta)}, {"encoder_id": encoder_id}, what)
    # identidade atual do encoder, recalculada dos arquivos de hoje
    current = expected_identity(meta["kind"], meta["size"], meta["seed"],
                                meta["run_dir"], meta["teacher_norm"])
    check_meta(meta, current, what)
    if expected is not None:
        check_meta(meta, expected, what)
    with np.load(out / f"{split}.npz") as z:
        feats, labels, indices = z["feats"], z["labels"], z["indices"]
    if not np.array_equal(indices, load_splits()[0][split]):
        raise ValueError(f"{what}: indices diferem de splits[{split!r}] (ordem ou conteúdo)")
    if feats.shape != (meta["n"], meta["feature_dim"]) or labels.shape != (meta["n"],):
        raise ValueError(f"{what}: formas {feats.shape}/{labels.shape} diferem do json "
                         f"(n={meta['n']}, feature_dim={meta['feature_dim']})")
    return feats, labels, indices
