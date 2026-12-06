"""Feature extraction for the frozen encoders (random init, trained students, teacher).

`extract_splits` writes each missing split once to the feature cache and validates
the ones that already exist; it never recomputes a valid split.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dataset.loaders import supervised_loader
from dataset.splits import load_splits
from evaluation.features import (SPLITS, check_meta, encoder_id, expected_identity, features_dir,
                                 load_features, save_features)
from models.student import load_student_from_init, make_student
from models.teacher import IJepaTeacher
from protocol import NUM_WORKERS, TEACHER_NORM
from training.run_dir import load_config


def extract_features(encoder, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Features float32 [N, d] and labels int64 [N], in loader order (BN statistics frozen)."""
    device = torch.device(device)
    encoder.eval()
    feats, labels = [], []
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type != "cpu"):
        for x, y in loader:
            feats.append(encoder(x.to(device)).float().cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(feats).astype(np.float32), np.concatenate(labels).astype(np.int64)


def _check_run(kind, size, run_dir):
    """Config of a trained run; ValueError if the run is of another method or size."""
    cfg = load_config(Path(run_dir))
    if cfg.method != kind:
        raise ValueError(f"{run_dir} uses method {cfg.method!r}, expected {kind!r}")
    if size is not None and size != cfg.size:
        raise ValueError(f"{run_dir} uses student size {cfg.size!r}, expected {size!r}")
    return cfg


def load_encoder(kind, size=None, seed=None, run_dir=None, teacher_norm=TEACHER_NORM) -> nn.Module:
    if kind == "random":
        return load_student_from_init(size, seed)
    if kind in ("vicreg", "distill"):
        run_dir = Path(run_dir)
        model = make_student(_check_run(kind, size, run_dir).size)
        model.load_state_dict(torch.load(run_dir / "final.pt", map_location="cpu", weights_only=True)["backbone"])
        return model
    if kind == "teacher":
        return IJepaTeacher(norm=teacher_norm)
    raise ValueError(f"unknown encoder kind: {kind!r}")


def extract_splits(kind, splits, size=None, seed=None, run_dir=None, teacher_norm=TEACHER_NORM,
                   device="cuda", num_workers=NUM_WORKERS) -> dict[str, str]:
    """Extract and save the missing splits; validate the existing ones. Returns split -> "exists"|"written"."""
    bad = [s for s in splits if s not in SPLITS]
    if bad or len(set(splits)) != len(splits):
        raise ValueError(f"invalid or duplicate splits: {list(splits)!r} (allowed: {SPLITS})")
    if kind in ("vicreg", "distill"):
        _check_run(kind, size, run_dir)  # also when every split already exists and no encoder is loaded
    args = dict(size=size, seed=seed, run_dir=run_dir, teacher_norm=teacher_norm)
    enc_id = encoder_id(kind, **args)
    expected = expected_identity(kind, **args)
    status = {}
    for split in splits:
        if (features_dir(enc_id) / f"{split}.npz").exists():
            load_features(enc_id, split, expected)  # ValueError if the identity diverges
            status[split] = "exists"
    missing = [s for s in splits if s not in status]
    if missing:
        encoder = load_encoder(kind, **args).to(device)
        indices = load_splits()[0]
        for split in missing:
            feats, labels = extract_features(encoder, supervised_loader(split, num_workers=num_workers), device)
            # the files must be the ones the weights came from: re-read the identity before saving
            check_meta(expected_identity(kind, **args), expected, f"{enc_id}/{split}: encoder changed during extraction")
            save_features(enc_id, split, feats, labels, indices[split], expected)
            status[split] = "written"
    return {s: status[s] for s in splits}
