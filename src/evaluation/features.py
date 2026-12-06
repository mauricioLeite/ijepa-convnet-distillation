"""Feature cache with validated encoder identity.

Each split stores features, labels, and indices in features/<encoder_id>/<split>.npz.
The paired <split>.json stores the encoder identity plus encoder_id, split, n,
feature_dim, created_at, and torch. write_new writes each file once. Reads
recompute the expected identity from the current initialization, final.pt, or
teacher revision and reject stale entries to keep different encoders separate.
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
    raise ValueError(f"unknown encoder kind: {kind!r}")


_encoder_id = encoder_id  # Keep the function accessible where an encoder_id parameter shadows it.


def _id_of(ident: dict) -> str:
    """Return the directory name determined by an encoder identity."""
    return _encoder_id(ident["kind"], ident["size"], ident["seed"], ident["run_dir"], ident["teacher_norm"])


def expected_identity(kind, size=None, seed=None, run_dir=None, teacher_norm=None) -> dict:
    """Read the encoder's current identity from disk without loading the model."""
    ident = dict(kind=kind, size=None, seed=None, unlabeled_frac=None, run_dir=None,
                 teacher_norm=None, teacher_revision=None, checkpoint_sha256=None,
                 preprocessing=PREPROCESSING)
    if kind == "random":
        ident.update(size=size, seed=seed, checkpoint_sha256=sha256_file(init_path(size, seed)))
    elif kind == "teacher":
        ident.update(teacher_norm=teacher_norm, teacher_revision=TEACHER_REVISION)
    elif kind in ("vicreg", "distill"):
        run_dir = Path(os.path.relpath(run_dir))  # Normalize paths relative to the working directory (the repo root).
        cfg = load_config(run_dir)
        if cfg.method != kind:
            raise ValueError(f"{run_dir} uses method {cfg.method!r}, expected {kind!r}")
        ident.update(size=cfg.size, seed=cfg.seed, unlabeled_frac=cfg.unlabeled_frac,
                     run_dir=str(run_dir), checkpoint_sha256=sha256_file(run_dir / "final.pt"))
    else:
        raise ValueError(f"unknown encoder kind: {kind!r}")
    return ident


def check_meta(found: dict, expected: dict, what: str) -> None:
    """Raise ValueError listing the expected keys whose stored values differ."""
    diffs = [f"{k}: stored={found.get(k)!r}, expected={v!r}" for k, v in expected.items()
             if found.get(k) != v]
    if diffs:
        raise ValueError(f"{what}: identity mismatch; " + "; ".join(diffs))


def save_features(encoder_id, split, feats, labels, indices, identity: dict) -> Path:
    """Write new <split>.npz and <split>.json files and return the NPZ path."""
    if split not in SPLITS:
        raise ValueError(f"invalid split: {split!r}")
    feats = np.asarray(feats, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    indices = np.asarray(indices)
    if feats.ndim != 2 or not (len(feats) == len(labels) == len(indices)):
        raise ValueError(f"incompatible shapes: feats {feats.shape}, labels {labels.shape}, "
                         f"indices {indices.shape}")
    check_meta({"encoder_id": _id_of(identity)}, {"encoder_id": encoder_id}, "save_features")
    out = features_dir(encoder_id)
    npz_path, json_path = out / f"{split}.npz", out / f"{split}.json"
    for p in (npz_path, json_path):  # Check both paths before writing either file.
        if p.exists():
            raise FileExistsError(p)
    meta = dict(identity, encoder_id=encoder_id, split=split, n=len(feats),
                feature_dim=int(feats.shape[1]), created_at=utc_stamp(), torch=torch.__version__)
    meta_text = json.dumps(meta, indent=2)  # Serialize before writing so a failure leaves no orphan file.
    buf = io.BytesIO()
    np.savez(buf, feats=feats, labels=labels, indices=indices)
    write_new(npz_path, buf.getvalue())
    write_new(json_path, meta_text)  # The JSON file completes the pair.
    return npz_path


def load_features(encoder_id, split, expected: dict | None = None):
    """Return features, labels, and indices after validating identity and index order."""
    out = features_dir(encoder_id)
    meta = json.loads((out / f"{split}.json").read_text(encoding="utf-8"))
    what = f"{encoder_id}/{split}"
    check_meta(meta, {"encoder_id": encoder_id, "split": split}, what)
    # Verify that the directory name matches the stored identity.
    check_meta({"encoder_id": _id_of(meta)}, {"encoder_id": encoder_id}, what)
    # Recompute the encoder identity from the current files.
    current = expected_identity(meta["kind"], meta["size"], meta["seed"],
                                meta["run_dir"], meta["teacher_norm"])
    check_meta(meta, current, what)
    if expected is not None:
        check_meta(meta, expected, what)
    with np.load(out / f"{split}.npz") as z:
        feats, labels, indices = z["feats"], z["labels"], z["indices"]
    if not np.array_equal(indices, load_splits()[0][split]):
        raise ValueError(f"{what}: indices differ from splits[{split!r}] in order or content")
    if feats.shape != (meta["n"], meta["feature_dim"]) or labels.shape != (meta["n"],):
        raise ValueError(f"{what}: shapes {feats.shape}/{labels.shape} differ from JSON metadata "
                         f"(n={meta['n']}, feature_dim={meta['feature_dim']})")
    return feats, labels, indices
