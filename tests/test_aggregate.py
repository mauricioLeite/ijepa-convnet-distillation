import io, json, numpy as np, pandas as pd, pytest
from dataclasses import asdict
import protocol as P
import evaluation.aggregate as A
from training.config import TrainArgs

def _run(root, method, seed, suffix="X", **kw):
    a = TrainArgs(method=method, size="small", seed=seed, out_root=str(root), **kw)
    rid = f"{method}_small_u100_s{seed}__{suffix}"
    d = root / rid; d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"run_id": rid, "config": asdict(a)}))
    (d / "final.pt").write_bytes(b"")
    return rid

def _probes(root, encoder_id, kind, seed, acc, linear_C=1.0, size="small", unlabeled_frac=1.0):
    rows = [dict(encoder_id=encoder_id, kind=kind, size=size, seed=seed, unlabeled_frac=unlabeled_frac, label_frac=f, draw=d,
                 probe=p, split="test", n_fit=100, acc=acc, linear_C=linear_C, rbf_C=10, rbf_gamma="scale", created_at="t")
            for f in P.FRACS for d in range(P.N_DRAWS) for p in P.PROBES]
    pd.DataFrame(rows).to_csv(root / f"{encoder_id}_test.csv", index=False)

@pytest.fixture
def campaign(tmp_path):
    runs, probes = tmp_path / "runs", tmp_path / "probes"; probes.mkdir()
    rows = []
    for seed, (b, c) in enumerate([(0.80, 0.85), (0.82, 0.84)]):
        for method, acc in (("vicreg", b), ("distill", c)):
            rid = _run(runs, method, seed); _probes(probes, rid, method, seed, acc)
            rows.append(dict(encoder_id=rid, kind=method, size="small", seed=seed, unlabeled_frac=1.0))
    path = tmp_path / "campaign.csv"; pd.DataFrame(rows).to_csv(path, index=False)
    return path, runs, probes

def _agg(path, runs, probes):
    return A.aggregate(path, "test", runs_root=runs, probes_root=probes)

def test_full_fraction_draws_count_once_and_gap_is_paired(campaign):
    t = _agg(*campaign)
    assert len(t["per_run"].query("label_frac == 1.0 and probe == 'linear'")) == 4
    m = t["main"].query("label_frac == 1.0 and probe == 'linear'").set_index("kind")
    assert np.isclose(m.loc["vicreg", "mean"], 0.81) and m.loc["vicreg", "n_seeds"] == 2
    g = t["gap"].query("label_frac == 1.0 and probe == 'linear'").iloc[0]
    assert np.isclose(g.gap_mean, 0.035) and np.isclose(g.gap_std, np.std([0.05, 0.02], ddof=1)) and g.n_seeds == 2

def test_draw_std_reported_below_full_fraction(campaign):
    path, runs, probes = campaign
    rid = pd.read_csv(path).encoder_id[0]
    df = pd.read_csv(probes / f"{rid}_test.csv")
    sel = df.label_frac == 0.10
    df.loc[sel, "acc"] = df.loc[sel, "draw"].map({0: 0.5, 1: 0.6, 2: 0.7})
    df.to_csv(probes / f"{rid}_test.csv", index=False)
    bs = _agg(path, runs, probes)["by_seed"].query("kind == 'vicreg' and seed == 0 and label_frac == 0.10 and probe == 'linear'")
    assert np.isclose(bs.draw_std.iloc[0], np.std([0.5, 0.6, 0.7], ddof=1))

def test_rejects_mixed_runs(campaign, tmp_path):
    path, runs, probes = campaign
    ref = _agg(path, runs, probes)["main"]
    # 1. A CSV from another run in the same directory has no effect.
    _probes(probes, "vicreg_small_u100_s0__extra", "vicreg", 0, 0.10)
    assert _agg(path, runs, probes)["main"].equals(ref)
    camp = pd.read_csv(path)
    def rejects(df):
        p = tmp_path / "bad.csv"; df.to_csv(p, index=False)
        with pytest.raises(ValueError):
            _agg(p, runs, probes)
    # 2. Duplicate encoder.
    rejects(pd.concat([camp, camp.iloc[[0]]]))
    # 3. Incomplete B/C pair.
    rejects(camp.drop(index=1))
    # 4. Incompatible configuration: seed 0 for C trained with a different learning rate.
    other = _run(runs, "distill", 0, suffix="lr", lr=5e-4); _probes(probes, other, "distill", 0, 0.85)
    rejects(camp.replace({camp.encoder_id[1]: other}))
    # 5. Different SVM parameters.
    svm = _run(runs, "distill", 0, suffix="svm"); _probes(probes, svm, "distill", 0, 0.85, linear_C=10.0)
    rejects(camp.replace({camp.encoder_id[1]: svm}))
    # 6. Unexpected row count.
    short = _run(runs, "distill", 0, suffix="short"); _probes(probes, short, "distill", 0, 0.85)
    pd.read_csv(probes / f"{short}_test.csv").iloc[:-1].to_csv(probes / f"{short}_test.csv", index=False)
    rejects(camp.replace({camp.encoder_id[1]: short}))

def test_campaign_rows_from_finished_untagged_runs(tmp_path):
    runs = tmp_path / "runs"
    keep = _run(runs, "vicreg", 0, suffix="a")
    _run(runs, "vicreg", 1, suffix="pilot", tag="pilot")
    unfinished = _run(runs, "distill", 0, suffix="b"); (runs / unfinished / "final.pt").unlink()
    rows = A.campaign_rows(runs)
    assert list(rows.columns) == A.CAMPAIGN_COLUMNS and keep in set(rows.encoder_id)
    assert not rows.encoder_id.str.contains("pilot|__b").any()
    assert {"random_small_s0", "random_large_s1", f"teacher_{P.TEACHER_NORM}"} <= set(rows.encoder_id) and len(rows) == 1 + 5 + 1
    txt = pd.read_csv(io.StringIO(rows.to_csv(index=False)), dtype=str, keep_default_na=False)
    assert rows.seed.dtype == "Int64" and set(txt.seed) <= {"0", "1", "2", ""}
    _run(runs, "vicreg", 0, suffix="c")
    with pytest.raises(ValueError):
        A.campaign_rows(runs)


def test_rejects_inconsistent_full_fraction_draws(campaign):
    path, runs, probes = campaign
    rid = pd.read_csv(path).encoder_id[0]
    df = pd.read_csv(probes / f"{rid}_test.csv")
    sel = (df.label_frac == 1.0) & (df.probe == "knn") & (df.draw == 2)
    df.loc[sel, "acc"] = 0.123
    df.to_csv(probes / f"{rid}_test.csv", index=False)
    with pytest.raises(ValueError, match="draw"):
        _agg(path, runs, probes)


def test_rejects_csv_of_another_encoder_and_wrong_grid(campaign):
    path, runs, probes = campaign
    rid = pd.read_csv(path).encoder_id[0]
    df = pd.read_csv(probes / f"{rid}_test.csv")
    df["encoder_id"] = "other"
    df.to_csv(probes / f"{rid}_test.csv", index=False)
    with pytest.raises(ValueError, match=rid):
        _agg(path, runs, probes)
    df["encoder_id"] = rid
    df.loc[df.index[0], "draw"] = 1  # 36 rows, with a repeated (frac, draw, probe) key.
    df.to_csv(probes / f"{rid}_test.csv", index=False)
    with pytest.raises(ValueError, match=rid):
        _agg(path, runs, probes)


def test_rejects_run_whose_config_disagrees_with_manifest(campaign, tmp_path):
    path, runs, probes = campaign
    camp = pd.read_csv(path)
    camp.loc[0, "unlabeled_frac"] = 0.5  # The run configuration specifies 1.0.
    camp.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match=r"config\.json has unlabeled_frac"):
        _agg(tmp_path / "bad.csv", runs, probes)


def test_random_and_teacher_rows_aggregate_without_trained_fields(campaign, tmp_path):
    path, runs, probes = campaign
    camp = pd.read_csv(path)
    extra = pd.DataFrame([
        dict(encoder_id="random_small_s0", kind="random", size="small", seed=0, unlabeled_frac=np.nan),
        dict(encoder_id="random_small_s1", kind="random", size="small", seed=1, unlabeled_frac=np.nan),
        dict(encoder_id="teacher_imagenet", kind="teacher", size=np.nan, seed=np.nan, unlabeled_frac=np.nan)])
    for r in extra.itertuples():
        _probes(probes, r.encoder_id, r.kind, r.seed, 0.5, size=r.size if isinstance(r.size, str) else np.nan, unlabeled_frac=np.nan)
    p = tmp_path / "all.csv"; pd.concat([camp, extra]).to_csv(p, index=False)
    t = _agg(p, runs, probes)
    m = t["main"].query("label_frac == 1.0 and probe == 'knn'").set_index("kind")
    assert m.loc["random", "n_seeds"] == 2
    teacher = m.loc["teacher"]
    assert teacher.n_seeds == 1 and np.isnan(teacher["std"]) and pd.isna(teacher.unlabeled_frac)
    assert set(t["gap"]["size"]) == {"small"}  # Only B and C contribute to the gap.


def test_campaign_rows_skips_superseded_and_folders_without_config(tmp_path):
    runs = tmp_path / "runs"
    keep = _run(runs, "vicreg", 0, suffix="a")
    old = _run(runs / "_superseded", "vicreg", 0, suffix="old")
    (runs / "lixo").mkdir()
    ids = set(A.campaign_rows(runs).encoder_id)
    assert keep in ids and old not in ids and len(ids) == 1 + 5 + 1


def test_collect_diagnostics_reads_only_listed_encoders(campaign):
    path, _, probes = campaign
    ids = list(pd.read_csv(path).encoder_id)
    for i, rid in enumerate(ids + ["vicreg_small_u100_s0__extra"]):
        pd.DataFrame([dict(encoder_id=rid, kind="x", size="small", seed=0, unlabeled_frac=1.0, split="test",
                           knn=0.5 + i / 100, dim_std=0.1, nmi=0.2, ari=0.3, created_at="t")]
                     ).to_csv(probes / f"{rid}_test_diagnostics.csv", index=False)
    d = A.collect_diagnostics(path, "test", probes_root=probes)
    assert list(d.encoder_id) == ids and set(d.kind) == {"vicreg", "distill"}


def test_rejects_second_b_run_for_same_key(campaign, tmp_path):
    """A second B encoder with the same configuration must not silently change the C−B gap."""
    path, runs, probes = campaign
    dup = _run(runs, "vicreg", 0, suffix="dup"); _probes(probes, dup, "vicreg", 0, 0.60)
    camp = pd.read_csv(path)
    camp = pd.concat([camp, pd.DataFrame([dict(encoder_id=dup, kind="vicreg", size="small", seed=0, unlabeled_frac=1.0)])])
    camp.to_csv(tmp_path / "dup.csv", index=False)
    with pytest.raises(ValueError, match="duplicate key"):
        _agg(tmp_path / "dup.csv", runs, probes)


def test_rejects_unknown_kind(campaign, tmp_path):
    path, runs, probes = campaign
    camp = pd.read_csv(path)
    camp.loc[0, "kind"] = "mae"
    camp.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="unknown kind"):
        _agg(tmp_path / "bad.csv", runs, probes)


def test_rejects_random_row_that_disagrees_with_its_csv(campaign, tmp_path):
    path, runs, probes = campaign
    camp = pd.read_csv(path)
    extra = pd.DataFrame([dict(encoder_id="random_small_s0", kind="random", size="small", seed=1, unlabeled_frac=np.nan)])
    _probes(probes, "random_small_s0", "random", 0, 0.5, unlabeled_frac=np.nan)  # The CSV is for seed 0.
    pd.concat([camp, extra]).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="random_small_s0"):
        _agg(tmp_path / "bad.csv", runs, probes)


def test_rejects_teacher_row_whose_csv_has_a_size(campaign, tmp_path):
    path, runs, probes = campaign
    camp = pd.read_csv(path)
    extra = pd.DataFrame([dict(encoder_id="teacher_imagenet", kind="teacher", size=np.nan, seed=np.nan, unlabeled_frac=np.nan)])
    _probes(probes, "teacher_imagenet", "teacher", np.nan, 0.5, size="small", unlabeled_frac=np.nan)
    pd.concat([camp, extra]).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="teacher_imagenet"):
        _agg(tmp_path / "bad.csv", runs, probes)


def _diagnostics(probes, ids, split="test"):
    for rid in ids:
        pd.DataFrame([dict(encoder_id=rid, kind="x", size="small", seed=0, unlabeled_frac=1.0, split=split,
                           knn=0.5, dim_std=0.1, nmi=0.2, ari=0.3, created_at="t")]
                     ).to_csv(probes / f"{rid}_test_diagnostics.csv", index=False)


def test_collect_diagnostics_rejects_wrong_split_and_extra_rows(campaign):
    path, _, probes = campaign
    ids = list(pd.read_csv(path).encoder_id)
    _diagnostics(probes, ids)
    A.collect_diagnostics(path, "test", probes_root=probes)  # Start with a valid row.
    _diagnostics(probes, ids[:1], split="val")
    with pytest.raises(ValueError, match="split"):
        A.collect_diagnostics(path, "test", probes_root=probes)
    _diagnostics(probes, ids[:1])
    f = probes / f"{ids[0]}_test_diagnostics.csv"
    pd.concat([pd.read_csv(f)] * 2).to_csv(f, index=False)
    with pytest.raises(ValueError, match=ids[0]):
        A.collect_diagnostics(path, "test", probes_root=probes)


def test_default_roots_are_read_at_call_time(campaign, monkeypatch):
    import evaluation.probes as probes_module
    path, runs, probes = campaign
    monkeypatch.setattr(A, "RUNS_ROOT", runs)
    monkeypatch.setattr(probes_module, "PROBES_ROOT", probes)
    assert len(A.aggregate(path)["per_run"]) > 0
    _diagnostics(probes, list(pd.read_csv(path).encoder_id))
    assert len(A.collect_diagnostics(path)) == 4
    assert len(A.campaign_rows()) == 4 + 5 + 1


def test_single_bc_pair_with_random_and_teacher_aggregates(tmp_path):
    """Reproduce the E12 rehearsal: five random_* encoders, the teacher, and one small B/C pair at seed 0 and 100%."""
    runs, probes = tmp_path / "runs", tmp_path / "probes"; probes.mkdir()
    rows = []
    for method, acc in (("vicreg", 0.80), ("distill", 0.85)):
        rid = _run(runs, method, 0); _probes(probes, rid, method, 0, acc)
        rows.append(dict(encoder_id=rid, kind=method, size="small", seed=0, unlabeled_frac=1.0))
    for size in P.SIZES:
        for seed in P.SEEDS[size]:
            rid = f"random_{size}_s{seed}"; _probes(probes, rid, "random", seed, 0.5, size=size, unlabeled_frac=np.nan)
            rows.append(dict(encoder_id=rid, kind="random", size=size, seed=seed, unlabeled_frac=np.nan))
    tid = f"teacher_{P.TEACHER_NORM}"; _probes(probes, tid, "teacher", np.nan, 0.9, size=np.nan, unlabeled_frac=np.nan)
    rows.append(dict(encoder_id=tid, kind="teacher", size=np.nan, seed=np.nan, unlabeled_frac=np.nan))
    path = tmp_path / "campaign.csv"; pd.DataFrame(rows).to_csv(path, index=False)
    t = _agg(path, runs, probes)
    g = t["gap"].query("label_frac == 1.0 and probe == 'linear'").iloc[0]
    assert np.isclose(g.gap_mean, 0.05) and g.n_seeds == 1 and np.isnan(g.gap_std)
    assert set(t["main"].kind) == {"vicreg", "distill", "random", "teacher"}
