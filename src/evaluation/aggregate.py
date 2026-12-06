"""Campaign manifests and validated probe aggregation.

The artifacts/campaign.csv manifest lists the evaluated encoders. Aggregation
reads the manifest, each listed trained run's config.json, and the listed
<encoder_id>_<split>.csv files. This is where compatibility between runs is
checked. A mismatch raises ValueError with the relevant encoder or key.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import protocol as P
from evaluation.features import encoder_id
import evaluation.probes as probes_module
from provenance import RESULTS_DIR
from training.run_dir import load_config

RUNS_ROOT = RESULTS_DIR / "runs"  # Resolve at call time when runs_root is None so tests can override it.
CAMPAIGN_COLUMNS = ["encoder_id", "kind", "size", "seed", "unlabeled_frac"]

TRAINED = ("vicreg", "distill")
KINDS = (*TRAINED, "random", "teacher")
# Read kind, size, seed, and unlabeled_frac from the manifest. The teacher has missing values in the CSVs.
IDENTITY = ["kind", "size", "seed", "unlabeled_frac"]
# config.json fields that may differ between trained runs while keeping the comparison fair.
CONFIG_MAY_DIFFER = {"method", "size", "seed", "unlabeled_frac", "tag", "num_workers", "out_root"}
SVM_PARAMS = ["linear_C", "rbf_C", "rbf_gamma"]
PROBE_COLUMNS = ["label_frac", "draw", "probe", "split", "n_fit", "acc", *SVM_PARAMS, "created_at"]
GRID_KEYS = ["label_frac", "draw", "probe"]


# ---------------------------------------------------------------- manifest

def campaign_rows(runs_root=None) -> pd.DataFrame:
    """Manifest rows for completed untagged runs, random_* encoders, and the teacher."""
    runs_root = RUNS_ROOT if runs_root is None else runs_root
    trained = {}
    for d in sorted(Path(runs_root).iterdir()):
        if not (d / "config.json").is_file():  # Skip unrelated folders and runs archived inside _superseded/.
            continue
        cfg = load_config(d)
        if cfg.tag != "" or not (d / "final.pt").exists():
            continue
        key = (cfg.method, cfg.size, cfg.seed, cfg.unlabeled_frac)
        if key in trained:
            raise ValueError(f"more than one completed run for {key}: {trained[key].name} and {d.name}")
        trained[key] = d
    rows = []
    # Order by size, unlabeled_frac, and seed, with B (vicreg) before C (distill).
    def sort_key(item):
        (method, size, seed, frac), _ = item
        return (size, frac, seed, method != "vicreg")

    for (method, size, seed, frac), d in sorted(trained.items(), key=sort_key):
        rows.append(dict(encoder_id=encoder_id(method, run_dir=d), kind=method, size=size, seed=seed, unlabeled_frac=frac))
    for size in P.SIZES:
        for seed in P.SEEDS[size]:
            rows.append(dict(encoder_id=encoder_id("random", size, seed), kind="random", size=size, seed=seed, unlabeled_frac=np.nan))
    rows.append(dict(encoder_id=encoder_id("teacher", teacher_norm=P.TEACHER_NORM), kind="teacher",
                     size=None, seed=pd.NA, unlabeled_frac=np.nan))
    df = pd.DataFrame(rows, columns=CAMPAIGN_COLUMNS)
    df["seed"] = df["seed"].astype("Int64")
    return df


def read_manifest(campaign_csv) -> pd.DataFrame:
    camp = pd.read_csv(campaign_csv, dtype={"seed": "Int64"})
    if list(camp.columns) != CAMPAIGN_COLUMNS:
        raise ValueError(f"manifest columns {list(camp.columns)} differ from {CAMPAIGN_COLUMNS}")
    unknown = sorted(set(camp.kind) - set(KINDS))
    if unknown:
        raise ValueError(f"unknown kind in the manifest: {unknown}; use {list(KINDS)}")
    repeated = sorted(camp.loc[camp.encoder_id.duplicated(), "encoder_id"].unique())
    if repeated:
        raise ValueError(f"duplicate encoder_id in the manifest: {repeated}")
    repeated = camp[camp.duplicated(IDENTITY, keep=False)]
    if len(repeated):
        raise ValueError(f"duplicate key {IDENTITY} across encoders: {list(repeated.encoder_id)}")
    return camp


# ---------------------------------------------------------------- validation

def check_trained(camp: pd.DataFrame, runs_root) -> None:
    """Verify trained configurations against the manifest and one another, and check B/C pairing."""
    trained = camp[camp.kind.isin(TRAINED)]
    reference_id, reference = None, None
    for r in trained.itertuples():
        cfg = load_config(Path(runs_root) / r.encoder_id)
        for field, listed in (("method", r.kind), ("size", r.size), ("seed", r.seed), ("unlabeled_frac", r.unlabeled_frac)):
            if getattr(cfg, field) != listed:
                raise ValueError(f"{r.encoder_id}: config.json has {field}={getattr(cfg, field)!r}, manifest has {listed!r}")
        fixed = {k: v for k, v in vars(cfg).items() if k not in CONFIG_MAY_DIFFER}
        if reference is None:
            reference_id, reference = r.encoder_id, fixed
        elif fixed != reference:
            diffs = sorted(k for k in fixed if fixed[k] != reference[k])
            raise ValueError(f"{r.encoder_id}: config.json differs from {reference_id} in {diffs}")
    for key, group in trained.groupby(["size", "unlabeled_frac", "seed"]):
        if set(group.kind) != set(TRAINED):
            raise ValueError(f"incomplete B/C pair for (size, unlabeled_frac, seed) = {key}: found {sorted(group.kind)}")


def _same(a, b) -> bool:
    return (pd.isna(a) and pd.isna(b)) or (not pd.isna(a) and not pd.isna(b) and a == b)


def _read_probes(row, split: str, probes_root) -> pd.DataFrame:
    """Read an encoder's probe CSV, validating its identity, complete grid, and identical full-label draws."""
    encoder = row.encoder_id
    path = Path(probes_root) / f"{encoder}_{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{encoder}: missing probe CSV: {path}")
    df = pd.read_csv(path, dtype={"rbf_gamma": str})  # This column mixes "scale" and 0.01.
    expected_rows = len(P.PROBES) * len(P.FRACS) * P.N_DRAWS
    if len(df) != expected_rows:
        raise ValueError(f"{encoder}: {len(df)} rows in {path.name}, expected {expected_rows}")
    if set(df.encoder_id) != {encoder} or set(df.split) != {split}:
        raise ValueError(f"{encoder}: {path.name} contains encoder_id {sorted(set(df.encoder_id))} and split {sorted(set(df.split))}")
    for col in IDENTITY:
        in_csv = list(df[col].drop_duplicates())
        if len(in_csv) != 1 or not _same(in_csv[0], getattr(row, col)):
            raise ValueError(f"{encoder}: manifest {col} ({getattr(row, col)!r}) differs from the CSV ({in_csv})")
    grid = {(f, d, p) for f in P.FRACS for d in range(P.N_DRAWS) for p in P.PROBES}
    if set(map(tuple, df[GRID_KEYS].itertuples(index=False))) != grid:
        raise ValueError(f"{encoder}: {path.name} must cover each (label_frac, draw, probe) grid cell once")
    full = df[df.label_frac == 1.0]
    if (full.groupby("probe").acc.nunique() != 1).any():
        raise ValueError(f"{encoder}: draws at label_frac 1.0 must match in {path.name}")
    partial = df[df.label_frac < 1.0]
    return pd.concat([partial, full[full.draw == 0]], ignore_index=True)


def _check_svm_params(per_encoder: dict) -> None:
    """Check that each fixed SVM parameter has one value shared across all CSVs."""
    found = {}
    for encoder, df in per_encoder.items():
        for col in SVM_PARAMS:
            values = df[col].astype(str) if col == "rbf_gamma" else df[col].astype(float)
            if values.nunique() != 1:
                raise ValueError(f"{encoder}: {col} varies within the CSV: {sorted(values.unique())}")
            found[encoder, col] = values.iloc[0]
    for col in SVM_PARAMS:
        by_encoder = {e: found[e, col] for e in per_encoder}
        if len(set(by_encoder.values())) > 1:
            raise ValueError(f"{col} differs across encoders: {by_encoder}")


# ---------------------------------------------------------------- aggregation

def _seed_text(values) -> str:
    return ";".join(f"{v:.6g}" for v in values)


def _by_seed(per_run: pd.DataFrame) -> pd.DataFrame:
    keys = ["kind", "size", "unlabeled_frac", "seed", "label_frac", "probe"]
    g = per_run.groupby(keys, dropna=False).acc
    out = g.mean().rename("acc").to_frame()
    out["draw_std"] = g.std(ddof=1)  # NaN for a single draw.
    return out.reset_index()


def _main(by_seed: pd.DataFrame) -> pd.DataFrame:
    keys = ["kind", "size", "unlabeled_frac", "label_frac", "probe"]
    g = by_seed.sort_values("seed").groupby(keys, dropna=False)
    out = g.acc.agg(mean="mean", std=lambda s: s.std(ddof=1), n_seeds="count")
    out["values"] = g.acc.agg(_seed_text)
    out["draw_std_mean"] = g.draw_std.mean()
    return out.reset_index()


def _gap(per_run: pd.DataFrame) -> pd.DataFrame:
    """Pair C−B by seed and draw, average within each seed, then summarize across seeds."""
    keys = ["size", "unlabeled_frac", "seed", "draw", "label_frac", "probe"]
    b = per_run[per_run.kind == "vicreg"][keys + ["acc"]]
    c = per_run[per_run.kind == "distill"][keys + ["acc"]]
    paired = c.merge(b, on=keys, suffixes=("_c", "_b"))
    paired["gap"] = paired.acc_c - paired.acc_b
    seed_keys = ["size", "unlabeled_frac", "label_frac", "probe"]
    per_seed = paired.groupby(seed_keys + ["seed"]).gap.mean().reset_index().sort_values("seed")
    g = per_seed.groupby(seed_keys).gap
    out = g.agg(gap_mean="mean", gap_std=lambda s: s.std(ddof=1), n_seeds="count")
    out["values"] = g.agg(_seed_text)
    return out.reset_index()


def aggregate(campaign_csv, split="test", runs_root=None, probes_root=None) -> dict[str, pd.DataFrame]:
    """Return per_run, by_seed, main, and gap tables after validating the manifest."""
    runs_root = RUNS_ROOT if runs_root is None else runs_root
    probes_root = probes_module.PROBES_ROOT if probes_root is None else probes_root
    camp = read_manifest(campaign_csv)
    check_trained(camp, runs_root)
    per_encoder = {r.encoder_id: _read_probes(r, split, probes_root) for r in camp.itertuples()}
    _check_svm_params(per_encoder)
    frames = []
    for r in camp.itertuples():
        df = per_encoder[r.encoder_id].drop(columns=IDENTITY)
        frames.append(df.assign(**{c: getattr(r, c) for c in IDENTITY}))
    per_run = pd.concat(frames, ignore_index=True)[CAMPAIGN_COLUMNS + PROBE_COLUMNS]
    per_run["seed"] = per_run["seed"].astype("Int64")
    by_seed = _by_seed(per_run)
    return dict(per_run=per_run, by_seed=by_seed, main=_main(by_seed), gap=_gap(per_run))


def collect_diagnostics(campaign_csv, split="test", probes_root=None) -> pd.DataFrame:
    """Concatenate <encoder_id>_<split>_diagnostics.csv for the encoders in the manifest."""
    probes_root = probes_module.PROBES_ROOT if probes_root is None else probes_root
    camp = read_manifest(campaign_csv)
    frames = []
    for r in camp.itertuples():
        path = Path(probes_root) / f"{r.encoder_id}_{split}_diagnostics.csv"
        if not path.is_file():
            raise FileNotFoundError(f"{r.encoder_id}: missing diagnostics CSV: {path}")
        df = pd.read_csv(path)
        if len(df) != 1 or set(df.encoder_id) != {r.encoder_id} or set(df.split) != {split}:
            raise ValueError(f"{r.encoder_id}: {path.name} must have one row with this encoder_id and split {split!r}; "
                             f"found {len(df)} rows, encoder_id {sorted(set(df.encoder_id))}, split {sorted(set(df.split))}")
        frames.append(df.drop(columns=IDENTITY).assign(**{c: getattr(r, c) for c in IDENTITY}))
    out = pd.concat(frames, ignore_index=True)
    first = CAMPAIGN_COLUMNS + [c for c in out.columns if c not in CAMPAIGN_COLUMNS]
    out = out[first]
    out["seed"] = out["seed"].astype("Int64")
    return out
