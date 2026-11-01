"""Manifesto da campanha e agregação validada dos probes.

O manifesto (`artifacts/campaign.csv`) lista os encoders avaliados. A agregação
lê só ele, o `config.json` de cada run treinado listado e os CSVs
`<encoder_id>_<split>.csv` listados: nenhuma busca por padrão de nome, nenhum CSV
fora do manifesto. É o único lugar que confere a compatibilidade entre runs;
qualquer mistura vira `ValueError` com o encoder ou a chave na mensagem.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import protocol as P
from evaluation.features import encoder_id
import evaluation.probes as probes_module
from provenance import RESULTS_DIR
from training.run_dir import load_config

RUNS_ROOT = RESULTS_DIR / "runs"  # lido em tempo de chamada (runs_root=None), para os testes substituírem
CAMPAIGN_COLUMNS = ["encoder_id", "kind", "size", "seed", "unlabeled_frac"]

TRAINED = ("vicreg", "distill")
KINDS = (*TRAINED, "random", "teacher")
# kind/size/seed/unlabeled_frac vêm do manifesto, nunca dos CSVs (o professor tem NaN neles).
IDENTITY = ["kind", "size", "seed", "unlabeled_frac"]
# Campos do config.json que podem diferir entre runs treinados sem tornar a comparação injusta.
CONFIG_MAY_DIFFER = {"method", "size", "seed", "unlabeled_frac", "tag", "num_workers", "out_root"}
SVM_PARAMS = ["linear_C", "rbf_C", "rbf_gamma"]
PROBE_COLUMNS = ["label_frac", "draw", "probe", "split", "n_fit", "acc", *SVM_PARAMS, "created_at"]
GRID_KEYS = ["label_frac", "draw", "probe"]


# ---------------------------------------------------------------- manifesto

def campaign_rows(runs_root=None) -> pd.DataFrame:
    """Linhas do manifesto: runs concluídos sem tag, os `random_*` e o professor."""
    runs_root = RUNS_ROOT if runs_root is None else runs_root
    trained = {}
    for d in sorted(Path(runs_root).iterdir()):
        if not (d / "config.json").is_file():  # ignora _superseded/ (runs movidos ficam um nível abaixo) e pastas alheias
            continue
        cfg = load_config(d)
        if cfg.tag != "" or not (d / "final.pt").exists():
            continue
        key = (cfg.method, cfg.size, cfg.seed, cfg.unlabeled_frac)
        if key in trained:
            raise ValueError(f"mais de um run concluído para {key}: {trained[key].name} e {d.name}")
        trained[key] = d
    rows = []
    # ordem das linhas: size, unlabeled_frac, seed e, por último, B (vicreg) antes de C (distill)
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
        raise ValueError(f"colunas do manifesto {list(camp.columns)} diferem de {CAMPAIGN_COLUMNS}")
    unknown = sorted(set(camp.kind) - set(KINDS))
    if unknown:
        raise ValueError(f"kind desconhecido no manifesto: {unknown}; use {list(KINDS)}")
    repeated = sorted(camp.loc[camp.encoder_id.duplicated(), "encoder_id"].unique())
    if repeated:
        raise ValueError(f"encoder_id repetido no manifesto: {repeated}")
    repeated = camp[camp.duplicated(IDENTITY, keep=False)]
    if len(repeated):
        raise ValueError(f"mesma chave {IDENTITY} em mais de um encoder: {list(repeated.encoder_id)}")
    return camp


# ---------------------------------------------------------------- validações

def check_trained(camp: pd.DataFrame, runs_root) -> None:
    """config.json dos treinados bate com o manifesto e entre si; pares B/C completos."""
    trained = camp[camp.kind.isin(TRAINED)]
    reference_id, reference = None, None
    for r in trained.itertuples():
        cfg = load_config(Path(runs_root) / r.encoder_id)
        for field, listed in (("method", r.kind), ("size", r.size), ("seed", r.seed), ("unlabeled_frac", r.unlabeled_frac)):
            if getattr(cfg, field) != listed:
                raise ValueError(f"{r.encoder_id}: config.json tem {field}={getattr(cfg, field)!r}, manifesto tem {listed!r}")
        fixed = {k: v for k, v in vars(cfg).items() if k not in CONFIG_MAY_DIFFER}
        if reference is None:
            reference_id, reference = r.encoder_id, fixed
        elif fixed != reference:
            diffs = sorted(k for k in fixed if fixed[k] != reference[k])
            raise ValueError(f"{r.encoder_id}: config.json difere de {reference_id} em {diffs}")
    for key, group in trained.groupby(["size", "unlabeled_frac", "seed"]):
        if set(group.kind) != set(TRAINED):
            raise ValueError(f"par B/C incompleto para (size, unlabeled_frac, seed) = {key}: só {sorted(group.kind)}")


def _same(a, b) -> bool:
    return (pd.isna(a) and pd.isna(b)) or (not pd.isna(a) and not pd.isna(b) and a == b)


def _read_probes(row, split: str, probes_root) -> pd.DataFrame:
    """CSV de um encoder, conferido: identidade (contra o manifesto), grade completa e sorteios a 100% idênticos."""
    encoder = row.encoder_id
    path = Path(probes_root) / f"{encoder}_{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{encoder}: CSV de probes ausente: {path}")
    df = pd.read_csv(path, dtype={"rbf_gamma": str})  # a coluna mistura "scale" e 0.01
    expected_rows = len(P.PROBES) * len(P.FRACS) * P.N_DRAWS
    if len(df) != expected_rows:
        raise ValueError(f"{encoder}: {len(df)} linhas em {path.name}, esperado {expected_rows}")
    if set(df.encoder_id) != {encoder} or set(df.split) != {split}:
        raise ValueError(f"{encoder}: {path.name} contém encoder_id {sorted(set(df.encoder_id))} e split {sorted(set(df.split))}")
    for col in IDENTITY:
        in_csv = list(df[col].drop_duplicates())
        if len(in_csv) != 1 or not _same(in_csv[0], getattr(row, col)):
            raise ValueError(f"{encoder}: {col} do manifesto ({getattr(row, col)!r}) difere do CSV ({in_csv})")
    grid = {(f, d, p) for f in P.FRACS for d in range(P.N_DRAWS) for p in P.PROBES}
    if set(map(tuple, df[GRID_KEYS].itertuples(index=False))) != grid:
        raise ValueError(f"{encoder}: {path.name} não cobre a grade (label_frac, draw, probe) uma vez cada")
    full = df[df.label_frac == 1.0]
    if (full.groupby("probe").acc.nunique() != 1).any():
        raise ValueError(f"{encoder}: sorteios (draw) a label_frac 1.0 não são idênticos em {path.name}")
    partial = df[df.label_frac < 1.0]
    return pd.concat([partial, full[full.draw == 0]], ignore_index=True)


def _check_svm_params(per_encoder: dict) -> None:
    """linear_C, rbf_C e rbf_gamma congelados: um único valor por CSV e o mesmo em todos."""
    found = {}
    for encoder, df in per_encoder.items():
        for col in SVM_PARAMS:
            values = df[col].astype(str) if col == "rbf_gamma" else df[col].astype(float)
            if values.nunique() != 1:
                raise ValueError(f"{encoder}: {col} varia dentro do CSV: {sorted(values.unique())}")
            found[encoder, col] = values.iloc[0]
    for col in SVM_PARAMS:
        by_encoder = {e: found[e, col] for e in per_encoder}
        if len(set(by_encoder.values())) > 1:
            raise ValueError(f"{col} difere entre encoders: {by_encoder}")


# ---------------------------------------------------------------- agregação

def _seed_text(values) -> str:
    return ";".join(f"{v:.6g}" for v in values)


def _by_seed(per_run: pd.DataFrame) -> pd.DataFrame:
    keys = ["kind", "size", "unlabeled_frac", "seed", "label_frac", "probe"]
    g = per_run.groupby(keys, dropna=False).acc
    out = g.mean().rename("acc").to_frame()
    out["draw_std"] = g.std(ddof=1)  # NaN quando só há um sorteio
    return out.reset_index()


def _main(by_seed: pd.DataFrame) -> pd.DataFrame:
    keys = ["kind", "size", "unlabeled_frac", "label_frac", "probe"]
    g = by_seed.sort_values("seed").groupby(keys, dropna=False)
    out = g.acc.agg(mean="mean", std=lambda s: s.std(ddof=1), n_seeds="count")
    out["values"] = g.acc.agg(_seed_text)
    out["draw_std_mean"] = g.draw_std.mean()
    return out.reset_index()


def _gap(per_run: pd.DataFrame) -> pd.DataFrame:
    """C−B pareado por (seed, draw), média por seed, depois média e desvio entre seeds."""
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
    """Tabelas `per_run`, `by_seed`, `main` e `gap` a partir do manifesto, depois de validá-lo."""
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
    """Concatena `<encoder_id>_<split>_diagnostics.csv` dos encoders do manifesto."""
    probes_root = probes_module.PROBES_ROOT if probes_root is None else probes_root
    camp = read_manifest(campaign_csv)
    frames = []
    for r in camp.itertuples():
        path = Path(probes_root) / f"{r.encoder_id}_{split}_diagnostics.csv"
        if not path.is_file():
            raise FileNotFoundError(f"{r.encoder_id}: CSV de diagnósticos ausente: {path}")
        df = pd.read_csv(path)
        if len(df) != 1 or set(df.encoder_id) != {r.encoder_id} or set(df.split) != {split}:
            raise ValueError(f"{r.encoder_id}: {path.name} deve ter 1 linha com este encoder_id e split {split!r}; "
                             f"achei {len(df)} linhas, encoder_id {sorted(set(df.encoder_id))}, split {sorted(set(df.split))}")
        frames.append(df.drop(columns=IDENTITY).assign(**{c: getattr(r, c) for c in IDENTITY}))
    out = pd.concat(frames, ignore_index=True)
    first = CAMPAIGN_COLUMNS + [c for c in out.columns if c not in CAMPAIGN_COLUMNS]
    out = out[first]
    out["seed"] = out["seed"].astype("Int64")
    return out
