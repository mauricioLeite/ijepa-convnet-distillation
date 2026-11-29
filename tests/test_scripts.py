import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import evaluation.features as F
from dataset.splits import load_splits
from provenance import sha256_file

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ["make_fixed_indices", "fetch_teacher", "save_inits", "extract", "probe", "diagnose", "compare_teacher_norm", "benchmark", "train", "resume", "make_campaign", "aggregate", "plot"]   # cada etapa acrescenta os seus


@pytest.mark.parametrize("name", SCRIPTS)
def test_help(name, run_script):
    r = run_script(name, "--help")
    assert r.returncode == 0, r.stderr


def test_run_script_never_touches_real_results(tmp_path, run_script):
    real = ROOT / "results" / "execucoes.jsonl"
    before = real.read_bytes() if real.exists() else None
    for name in ("unlabeled50.npz", "rbf_cap10k.npz"):
        (tmp_path / name).write_bytes(b"x")
    r = run_script("make_fixed_indices", "--out-dir", tmp_path)
    assert r.returncode == 3 and "supersede" in r.stdout
    assert (real.read_bytes() if real.exists() else None) == before
    last = (run_script.results_dir / "execucoes.jsonl").read_text().splitlines()[-1]
    assert json.loads(last)["command"] == "make_fixed_indices" and json.loads(last)["status"] == "skipped"


@pytest.mark.data
def test_make_fixed_indices_reproduces_and_refuses(tmp_path, run_script):
    r = run_script("make_fixed_indices", "--out-dir", tmp_path)
    assert r.returncode == 0, r.stderr
    for name in ("splits.npz", "unlabeled50.npz", "rbf_cap10k.npz"):
        new, ref = np.load(tmp_path / name), np.load(ROOT / "artifacts" / name)
        assert sorted(new.files) == sorted(ref.files) and all(np.array_equal(new[k], ref[k]) for k in ref.files)
    assert run_script("make_fixed_indices", "--out-dir", tmp_path).returncode == 3


def test_save_inits_matches_checksums_and_refuses(tmp_path, run_script):
    r = run_script("save_inits", "--out-dir", tmp_path)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "SHA256SUMS").read_text() == (ROOT / "artifacts" / "inits" / "SHA256SUMS").read_text()
    assert run_script("save_inits", "--out-dir", tmp_path).returncode == 3


def test_save_inits_refusal_hints(tmp_path, run_script):
    (tmp_path / "init_small_0.pt").write_bytes(b"x")     # sem SHA256SUMS e algum .pt presente
    r = run_script("save_inits", "--out-dir", tmp_path)
    assert r.returncode == 3 and "supersede" in r.stdout
    assert [p.name for p in tmp_path.iterdir()] == ["init_small_0.pt"]


REAL_SUMS = ROOT / "artifacts" / "inits" / "SHA256SUMS"


def _sums(path):
    return dict(reversed(line.split()) for line in path.read_text().splitlines())


def test_save_inits_restores_missing_from_checksums(tmp_path, run_script):
    (tmp_path / "SHA256SUMS").write_bytes(REAL_SUMS.read_bytes())   # clone novo: sums presente, .pt ausentes
    r = run_script("save_inits", "--out-dir", tmp_path)
    assert r.returncode == 0, r.stderr
    assert "restaurados" in r.stdout
    sums = _sums(REAL_SUMS)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([*sums, "SHA256SUMS"])
    for name, digest in sums.items():
        assert sha256_file(tmp_path / name) == digest
    assert (tmp_path / "SHA256SUMS").read_bytes() == REAL_SUMS.read_bytes()
    r = run_script("save_inits", "--out-dir", tmp_path)           # tudo presente e conferido
    assert r.returncode == 3 and "conferido" in r.stdout


def test_save_inits_restores_only_the_missing_ones(tmp_path, run_script):
    assert run_script("save_inits", "--out-dir", tmp_path).returncode == 0
    (tmp_path / "init_small_1.pt").unlink()
    (tmp_path / "init_large_0.pt").unlink()
    kept = {p.name: p.stat().st_ino for p in tmp_path.iterdir()}
    r = run_script("save_inits", "--out-dir", tmp_path)
    assert r.returncode == 0, r.stderr
    assert "init_small_1.pt" in r.stdout and "init_large_0.pt" in r.stdout and "init_small_0.pt" not in r.stdout
    assert all(tmp_path.joinpath(n).stat().st_ino == ino for n, ino in kept.items())   # existentes intocados
    for name, digest in _sums(REAL_SUMS).items():
        assert sha256_file(tmp_path / name) == digest


def test_save_inits_divergent_hash_copies_nothing(tmp_path, run_script):
    text = REAL_SUMS.read_text()
    digest = _sums(REAL_SUMS)["init_large_1.pt"]
    (tmp_path / "SHA256SUMS").write_text(text.replace(digest, "0" * 64))
    r = run_script("save_inits", "--out-dir", tmp_path)
    assert r.returncode not in (0, 3) and "init_large_1.pt" in r.stderr and "nada copiado" in r.stderr
    assert [p.name for p in tmp_path.iterdir()] == ["SHA256SUMS"]


def test_save_inits_corrupt_present_file_is_an_error(tmp_path, run_script):
    (tmp_path / "SHA256SUMS").write_bytes(REAL_SUMS.read_bytes())
    (tmp_path / "init_small_0.pt").write_bytes(b"x")
    r = run_script("save_inits", "--out-dir", tmp_path)
    assert r.returncode not in (0, 3) and "init_small_0.pt" in r.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["SHA256SUMS", "init_small_0.pt"]


def test_save_inits_malformed_checksums_is_an_error(tmp_path, run_script):
    (tmp_path / "SHA256SUMS").write_text("x\n")
    r = run_script("save_inits", "--out-dir", tmp_path)
    assert r.returncode not in (0, 3) and "SHA256SUMS" in r.stderr
    assert [p.name for p in tmp_path.iterdir()] == ["SHA256SUMS"]


def test_extract_argument_errors(run_script):
    assert run_script("extract", "--kind", "random", "--splits", "val").returncode == 2   # falta --size e --seed
    assert run_script("extract", "--kind", "teacher", "--run", "x", "--splits", "val").returncode == 2


def test_probe_test_split_requires_svm_params(run_script):
    r = run_script("probe", "run", "--encoder-id", "x", "--split", "test")
    assert r.returncode == 2 and "--svm-params" in r.stderr


def _existing_probes_csv(run_script, name):
    path = run_script.results_dir / "probes" / name
    path.parent.mkdir(parents=True)
    path.write_text("x\n")
    return path


@pytest.mark.parametrize("args, name", [
    (("probe", "run", "--encoder-id", "e", "--split", "val"), "e_val_prelim.csv"),
    (("diagnose", "--encoder-id", "e", "--split", "test"), "e_test_diagnostics.csv"),
])
def test_probe_and_diagnose_refuse_existing_output(args, name, run_script):
    path = _existing_probes_csv(run_script, name)
    r = run_script(*args)
    assert r.returncode == 3 and "supersede" in r.stdout
    assert path.read_text() == "x\n"
    assert json.loads((run_script.results_dir / "execucoes.jsonl").read_text().splitlines()[-1])["status"] == "skipped"


def test_probe_select_refuses_existing_output(tmp_path, run_script):
    out = tmp_path / "svm_params.json"
    out.write_text("{}")
    r = run_script("probe", "select", "--campaign", tmp_path / "campaign.csv", "--out", out)
    assert r.returncode == 3 and "supersede" in r.stdout and out.read_text() == "{}"


# --- scripts de avaliação sobre features sintéticas (cache temporário, CPU) ---

ENCODER = "random_small_s0"
N_CLASSES = 10


def _log_rows(run_script):
    return [json.loads(line) for line in (run_script.results_dir / "execucoes.jsonl").read_text().splitlines()]


@pytest.fixture
def cached(run_script, monkeypatch):
    """Features sintéticas (10 classes separáveis) dos três splits de `random_small_s0` no cache temporário do run_script."""
    root = run_script.results_dir.parent / "features"
    monkeypatch.setattr(F, "FEATURES_ROOT", root)
    rng = np.random.default_rng(0)
    identity = F.expected_identity("random", size="small", seed=0)
    for split, idx in load_splits()[0].items():
        labels = np.arange(len(idx)) % N_CLASSES
        feats = 3 * np.eye(N_CLASSES)[labels] + rng.normal(size=(len(idx), N_CLASSES))
        F.save_features(ENCODER, split, feats, labels, idx, identity)
    return root / ENCODER


def _extract_val(run_script):
    return run_script("extract", "--kind", "random", "--size", "small", "--seed", "0", "--splits", "val")


def test_extract_cached_split_is_validated_and_skipped(cached, run_script):
    before = sorted(p.name for p in cached.iterdir())
    r = _extract_val(run_script)                       # exit 3 sem carregar o encoder (nem CUDA)
    assert r.returncode == 3, r.stdout + r.stderr
    assert sorted(p.name for p in cached.iterdir()) == before
    assert _log_rows(run_script)[-1]["status"] == "skipped"


def test_extract_rejects_tampered_cache(cached, run_script):
    meta = json.loads((cached / "val.json").read_text())
    meta["checkpoint_sha256"] = "0" * 64
    (cached / "val.json").write_text(json.dumps(meta))
    before = {p.name: p.read_bytes() for p in cached.iterdir()}
    r = _extract_val(run_script)
    assert r.returncode == 1 and "supersede" in r.stdout and str(cached) in r.stdout
    assert {p.name: p.read_bytes() for p in cached.iterdir()} == before
    last = _log_rows(run_script)[-1]
    assert last["status"] == "failed" and "checkpoint_sha256" in last["error"]


def test_extract_rejects_duplicate_splits_and_negative_workers(run_script):
    for extra in (["--splits", "val", "val"], ["--splits", "val", "--num-workers", "-1"]):
        r = run_script("extract", "--kind", "random", "--size", "small", "--seed", "0", *extra)
        assert r.returncode == 2 and "supersede" not in r.stdout + r.stderr


def test_probe_run_val_without_svm_params_is_preliminary(cached, run_script):
    r = run_script("probe", "run", "--encoder-id", ENCODER, "--split", "val")
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(run_script.results_dir / "probes" / f"{ENCODER}_val_prelim.csv")
    assert set(df["probe"]) == {"knn", "linear"} and (df["linear_C"] == 1.0).all()
    assert set(df["label_frac"]) == {0.01, 0.1, 0.5, 1.0} and (df["split"] == "val").all()
    assert run_script("probe", "run", "--encoder-id", ENCODER, "--split", "val").returncode == 3


def test_diagnose_writes_one_row(cached, run_script):
    r = run_script("diagnose", "--encoder-id", ENCODER, "--split", "test")
    assert r.returncode == 0, r.stderr
    text = (run_script.results_dir / "probes" / f"{ENCODER}_test_diagnostics.csv").read_text().splitlines()
    assert text[0] == "encoder_id,kind,size,seed,unlabeled_frac,split,knn,dim_std,nmi,ari,created_at"
    assert len(text) == 2 and text[1].startswith(f"{ENCODER},random,small,0,,test,")
    assert run_script("diagnose", "--encoder-id", ENCODER, "--split", "test").returncode == 3


@pytest.mark.slow
def test_probe_select_then_run_test(cached, tmp_path, run_script):
    campaign = tmp_path / "campaign.csv"
    pd.DataFrame([dict(encoder_id=ENCODER, kind="vicreg", size="small", seed=0, unlabeled_frac=1.0)]).to_csv(campaign, index=False)
    out = tmp_path / "svm_params.json"
    r = run_script("probe", "select", "--campaign", campaign, "--out", out)
    assert r.returncode == 0, r.stderr
    params = json.loads(out.read_text())
    assert params["encoder_id"] == ENCODER and set(params) >= {"linear_C", "rbf_C", "rbf_gamma", "created_at"}
    assert run_script("probe", "select", "--campaign", campaign, "--out", out).returncode == 3
    r = run_script("probe", "run", "--encoder-id", ENCODER, "--split", "test", "--svm-params", out)
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(run_script.results_dir / "probes" / f"{ENCODER}_test.csv")
    assert set(df["probe"]) == {"knn", "linear", "rbf"} and (df["rbf_C"] == params["rbf_C"]).all()


def test_compare_teacher_norm_prints_table_from_cache(run_script, monkeypatch):
    root = run_script.results_dir.parent / "features"
    monkeypatch.setattr(F, "FEATURES_ROOT", root)
    rng = np.random.default_rng(0)
    for norm in ("imagenet", "half"):                  # todos os splits em cache: nenhum encoder é carregado
        for split in ("train", "val"):
            idx = load_splits()[0][split]
            labels = np.arange(len(idx)) % N_CLASSES
            feats = 3 * np.eye(N_CLASSES)[labels] + rng.normal(size=(len(idx), N_CLASSES))
            F.save_features(F.encoder_id("teacher", teacher_norm=norm), split, feats, labels, idx,
                            F.expected_identity("teacher", teacher_norm=norm))
    r = run_script("compare_teacher_norm")
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.splitlines()
    assert lines[0] == "| norm | knn | dim_std | nmi | ari |" and len(lines) == 4
    assert lines[2].startswith("| imagenet | ") and lines[3].startswith("| half | ")
    last = _log_rows(run_script)[-1]
    assert last["status"] == "ok" and last["outputs"] == []   # tudo em cache: nada foi escrito


def test_compare_teacher_norm_logs_written_splits(tmp_path, monkeypatch, capsys):
    """Em processo (o caminho "written" precisa de encoder): só os splits extraídos entram em `outputs`."""
    import importlib.util, sys, provenance
    monkeypatch.setattr(F, "FEATURES_ROOT", tmp_path / "features")
    monkeypatch.setattr(provenance, "EXECUTIONS_LOG", tmp_path / "results" / "execucoes.jsonl")
    spec = importlib.util.spec_from_file_location("compare_teacher_norm", ROOT / "scripts" / "compare_teacher_norm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "tracked", provenance.tracked)
    rng = np.random.default_rng(0)

    def fake_extract(kind, splits, teacher_norm, num_workers):
        for split in splits:
            if split == "val" and teacher_norm == "half":
                continue                                    # já em cache
            idx = load_splits()[0][split]
            labels = np.arange(len(idx)) % N_CLASSES
            feats = 3 * np.eye(N_CLASSES)[labels] + rng.normal(size=(len(idx), N_CLASSES))
            F.save_features(F.encoder_id(kind, teacher_norm=teacher_norm), split, feats, labels, idx,
                            F.expected_identity(kind, teacher_norm=teacher_norm))
        return {s: "exists" if (s == "val" and teacher_norm == "half") else "written" for s in splits}

    monkeypatch.setattr(mod, "extract_splits", fake_extract)
    for split in ("val",):                                   # pré-grava half/val para o fake achar em cache
        idx = load_splits()[0][split]
        labels = np.arange(len(idx)) % N_CLASSES
        F.save_features("teacher_half", split, 3 * np.eye(N_CLASSES)[labels] + rng.normal(size=(len(idx), N_CLASSES)),
                        labels, idx, F.expected_identity("teacher", teacher_norm="half"))
    monkeypatch.setattr(sys, "argv", ["compare_teacher_norm.py"])
    mod.main()
    last = json.loads((tmp_path / "results" / "execucoes.jsonl").read_text().splitlines()[-1])
    d = lambda n: str(tmp_path / "features" / n)
    assert last["outputs"] == [d("teacher_imagenet") + f"/{s}.{e}" for s in ("train", "val") for e in ("npz", "json")] + \
                              [d("teacher_half") + f"/train.{e}" for e in ("npz", "json")]


def test_benchmark_inference_smoke_cpu(tmp_path, run_script):
    r = run_script("benchmark", "--what", "inference", "--encoders", "random_small", "--batch", "2",
                   "--warmup", "0", "--iters", "1", "--device", "cpu", "--out-dir", tmp_path)
    assert r.returncode == 0, r.stderr
    (out,) = tmp_path.glob("inference_*.json")
    saved = json.loads(out.read_text())
    assert saved["args"] == {"encoders": ["random_small"], "batch": 2, "warmup": 0, "iters": 1}
    res = saved["random_small"]
    assert res["params"] == 1_226_400 and res["flops"] > 0 and res["num_features"] == 256
    assert _log_rows(run_script)[-1]["outputs"] == [str(out)]


def test_benchmark_reuses_the_training_step():
    src = (ROOT / "scripts" / "benchmark.py").read_text()
    assert "train_step" in src and ".backward(" not in src and ".step()" not in src


def test_benchmark_argument_errors(tmp_path, run_script):
    assert run_script("benchmark", "--what", "inference", "--out-dir", tmp_path).returncode == 2   # falta --encoders
    assert run_script("benchmark", "--what", "train", "--out-dir", tmp_path).returncode == 2       # falta --size
    assert list(tmp_path.iterdir()) == []


@pytest.mark.gpu
@pytest.mark.data
@pytest.mark.slow
def test_benchmark_train_costs_on_gpu(tmp_path, run_script):
    r = run_script("benchmark", "--what", "train", "--size", "small", "--steps", "2", "--out-dir", tmp_path)
    assert r.returncode == 0, r.stderr
    (out,) = tmp_path.glob("train_small_u100_*.json")
    res = json.loads(out.read_text())
    for key in ("loader_only_img_s", "vicreg_step_ms", "vicreg_peak_mb", "teacher_fwd_img_s", "teacher_peak_mb",
                "distill_step_ms", "distill_peak_mb", "extract_img_s", "probe_knn_s", "env", "steps_per_epoch"):
        assert key in res
    assert res["distill_step_ms"] > res["vicreg_step_ms"] > 0


# --- train.py e resume.py: caminhos de recusa (nenhum treino real) ---

def _train_args(tmp_path, *extra):
    return ("--method", "vicreg", "--size", "small", "--seed", "0", "--out-root", tmp_path, *extra)


def _make_run(tmp_path, finished):
    from training.config import TrainArgs
    from training.run_dir import create_run, save_final
    d = create_run(TrainArgs(method="vicreg", size="small", seed=0, out_root=str(tmp_path)))
    if finished:
        save_final(d, {"backbone": {}})
    return d


def _snapshot(path):
    return {p.name: p.read_bytes() for p in path.iterdir()}


def test_resume_accepts_only_the_run_dir(tmp_path, run_script):
    assert run_script("resume", tmp_path, "--lr", "1e-4").returncode == 2
    assert run_script("resume").returncode == 2


def test_resume_refuses_finished_run(tmp_path, run_script):
    d = _make_run(tmp_path, finished=True)
    before = _snapshot(d)
    r = run_script("resume", d)
    assert r.returncode == 3 and "final.pt" in r.stdout
    assert _snapshot(d) == before
    assert _log_rows(run_script)[-1]["command"] == "resume" and _log_rows(run_script)[-1]["status"] == "skipped"


def test_resume_refuses_folder_that_is_not_a_run(tmp_path, run_script):
    r = run_script("resume", tmp_path)
    assert r.returncode == 1 and "config.json" in r.stderr
    assert _log_rows(run_script)[-1]["status"] == "failed"


def test_train_exits_3_when_same_config_already_finished(tmp_path, run_script):
    d = _make_run(tmp_path, finished=True)
    before = _snapshot(d)
    r = run_script("train", *_train_args(tmp_path))
    assert r.returncode == 3 and f"já concluído: {d.name}" in r.stdout
    assert [p.name for p in tmp_path.iterdir()] == [d.name] and _snapshot(d) == before
    assert _log_rows(run_script)[-1]["command"] == "train" and _log_rows(run_script)[-1]["status"] == "skipped"


def test_train_exits_1_with_resume_command_when_unfinished_exists(tmp_path, run_script):
    d = _make_run(tmp_path, finished=False)
    r = run_script("train", *_train_args(tmp_path))
    assert r.returncode == 1 and f"python scripts/resume.py {d}" in r.stderr
    assert "final.pt" in r.stderr and "MO433_RESULTS_DIR" in r.stderr and "MO433_FEATURES_DIR" in r.stderr
    assert [p.name for p in tmp_path.iterdir()] == [d.name]
    last = _log_rows(run_script)[-1]
    assert last["status"] == "failed" and "resume.py" in last["error"]


def test_train_argument_errors(tmp_path, run_script):
    assert run_script("train", "--method", "vicreg", "--size", "small").returncode == 2        # falta --seed
    assert run_script("train", *_train_args(tmp_path, "--tag", "a_b")).returncode == 2        # tag inválida
    assert run_script("train", *_train_args(tmp_path, "--unlabeled-frac", "0.3")).returncode == 2
    assert list(tmp_path.iterdir()) == []


def test_train_rejects_invalid_numeric_values_before_creating_a_run(tmp_path, run_script):
    r = run_script("train", *_train_args(tmp_path, "--num-workers", "0"))
    assert r.returncode == 2 and "num_workers" in r.stderr
    assert list(tmp_path.iterdir()) == []


def test_train_and_resume_have_no_method_branch_or_extra_arguments():
    train, resume = (ROOT / "scripts" / f"{n}.py" for n in ("train", "resume"))
    assert "vicreg.build" not in train.read_text() and "distill.build" not in train.read_text()
    assert resume.read_text().count("add_argument") == 1


# --- make_campaign.py e aggregate.py: manifesto e tabelas sobre runs/CSVs sintéticos ---

def _finished_run(runs_root, method, seed, size="small", **overrides):
    from training.config import TrainArgs
    from training.run_dir import create_run, save_final
    d = create_run(TrainArgs(method=method, size=size, seed=seed, out_root=str(runs_root), **overrides))
    save_final(d, {"backbone": {}})
    return d


def test_make_campaign_writes_manifest_with_integer_seeds_and_refuses_overwrite(tmp_path, run_script):
    runs, out = tmp_path / "runs", tmp_path / "artifacts" / "campaign.csv"
    ids = [_finished_run(runs, m, 0).name for m in ("vicreg", "distill")]
    r = run_script("make_campaign", "--runs-root", runs, "--out", out, "--partial")
    assert r.returncode == 0, r.stderr
    lines = out.read_text().splitlines()
    assert lines[0] == "encoder_id,kind,size,seed,unlabeled_frac" and len(lines) == 1 + 2 + 5 + 1
    assert lines[1] == f"{ids[0]},vicreg,small,0,1.0" and lines[2] == f"{ids[1]},distill,small,0,1.0"
    assert "random_small_s0,random,small,0," in lines and lines[-1] == "teacher_imagenet,teacher,,,"
    assert all(not l.split(",")[3].endswith(".0") for l in lines[1:])                    # seed nunca "0.0"
    assert "vicreg" in r.stdout and "teacher" in r.stdout
    assert "total: 8 encoders (campanha completa: 26)" in r.stdout and "faltam (--partial)" in r.stdout
    assert _log_rows(run_script)[-1]["outputs"] == [str(out)]
    before = out.read_bytes()
    r = run_script("make_campaign", "--runs-root", runs, "--out", out, "--partial")
    assert r.returncode == 3 and "supersede" in r.stdout and out.read_bytes() == before
    assert _log_rows(run_script)[-1]["status"] == "skipped"


def test_make_campaign_incomplete_set_fails_without_partial(tmp_path, run_script):
    runs, out = tmp_path / "runs", tmp_path / "campaign.csv"
    for m in ("vicreg", "distill"):
        _finished_run(runs, m, 0)
    r = run_script("make_campaign", "--runs-root", runs, "--out", out)
    assert r.returncode == 1 and "erro: faltam runs" in r.stderr and "('vicreg', 'large', 0, 0.5)" in r.stderr
    assert not out.exists()
    assert _log_rows(run_script)[-1]["status"] == "failed"


def test_make_campaign_fails_early_on_runs_with_different_lr(tmp_path, run_script):
    runs, out = tmp_path / "runs", tmp_path / "campaign.csv"
    _finished_run(runs, "vicreg", 0, lr=1e-3)
    _finished_run(runs, "distill", 0, lr=2e-3)
    r = run_script("make_campaign", "--runs-root", runs, "--out", out, "--partial")
    assert r.returncode == 1 and "erro:" in r.stderr and "lr" in r.stderr and not out.exists()
    assert _log_rows(run_script)[-1]["status"] == "failed"


def test_make_campaign_off_grid_run_fails_even_with_partial(tmp_path, run_script):
    runs, out = tmp_path / "runs", tmp_path / "campaign.csv"
    _finished_run(runs, "vicreg", 0)
    _finished_run(runs, "vicreg", 2, size="large")          # large só tem seeds 0 e 1
    r = run_script("make_campaign", "--runs-root", runs, "--out", out, "--partial")
    assert r.returncode == 1 and "fora da grade" in r.stderr and "('vicreg', 'large', 2, 1.0)" in r.stderr
    assert not out.exists()
    assert _log_rows(run_script)[-1]["status"] == "failed"


def test_make_campaign_fails_without_writing_on_duplicate_runs(tmp_path, run_script):
    runs, out = tmp_path / "runs", tmp_path / "campaign.csv"
    _finished_run(runs, "vicreg", 0)
    from training.config import TrainArgs
    from training.run_dir import create_run, save_final
    save_final(create_run(TrainArgs(method="vicreg", size="small", seed=0, out_root=str(runs)), stamp="20261101T000000Z"), {"backbone": {}})
    r = run_script("make_campaign", "--runs-root", runs, "--out", out, "--partial")
    assert r.returncode == 1 and "erro:" in r.stderr and "mais de um run" in r.stderr and not out.exists()
    assert _log_rows(run_script)[-1]["status"] == "failed"


def _probes_csv(probes_dir, encoder_id, kind, size, seed, frac, acc):
    import protocol as P
    rows = [dict(encoder_id=encoder_id, kind=kind, size=size, seed=seed, unlabeled_frac=frac, label_frac=f, draw=d,
                 probe=p, split="test", n_fit=100, acc=acc, linear_C=1.0, rbf_C=10, rbf_gamma="scale", created_at="t")
            for f in P.FRACS for d in range(P.N_DRAWS) for p in P.PROBES]
    pd.DataFrame(rows).to_csv(probes_dir / f"{encoder_id}_test.csv", index=False)
    diag = dict(encoder_id=encoder_id, kind=kind, size=size, seed=seed, unlabeled_frac=frac, split="test",
                knn=acc, dim_std=0.1, nmi=0.5, ari=0.4, created_at="t")
    pd.DataFrame([diag]).to_csv(probes_dir / f"{encoder_id}_test_diagnostics.csv", index=False)


def _synthetic_campaign(run_script, tmp_path):
    """Par B/C (small, u100, seed 0) e o professor, com CSVs de probes em `results/probes` do run_script."""
    probes = run_script.results_dir / "probes"
    probes.mkdir(parents=True)
    ids = {m: _finished_run(run_script.results_dir / "runs", m, 0).name for m in ("vicreg", "distill")}
    rows = [dict(encoder_id=ids["vicreg"], kind="vicreg", size="small", seed=0, unlabeled_frac=1.0),
            dict(encoder_id=ids["distill"], kind="distill", size="small", seed=0, unlabeled_frac=1.0),
            dict(encoder_id="teacher_imagenet", kind="teacher", size=None, seed=pd.NA, unlabeled_frac=np.nan)]
    for row, acc in zip(rows, (0.80, 0.85, 0.90)):
        _probes_csv(probes, row["encoder_id"], row["kind"], row["size"], row["seed"], row["unlabeled_frac"], acc)
    campaign = tmp_path / "campaign.csv"
    pd.DataFrame(rows).astype({"seed": "Int64"}).to_csv(campaign, index=False)
    return campaign, probes


def test_aggregate_writes_stamped_tables_from_manifest_only(tmp_path, run_script):
    campaign, probes = _synthetic_campaign(run_script, tmp_path)
    _probes_csv(probes, "random_small_s0", "random", "small", 0, np.nan, 0.5)   # fora do manifesto: ignorado
    r = run_script("aggregate", "--campaign", campaign)
    assert r.returncode == 0, r.stderr
    (out,) = (run_script.results_dir / "tables").iterdir()
    assert str(out) in r.stdout
    names = ["per_run.csv", "by_seed.csv", "main.csv", "gap.csv", "diagnostics_test.csv"]
    assert sorted(p.name for p in out.iterdir()) == sorted(names)
    assert _log_rows(run_script)[-1]["outputs"] == [str(out / n) for n in names]
    per_run = pd.read_csv(out / "per_run.csv")
    assert set(per_run.kind) == {"vicreg", "distill", "teacher"} and len(per_run) == 3 * 3 * (3 * 3 + 1)
    gap = pd.read_csv(out / "gap.csv").query("label_frac == 1.0 and probe == 'linear'")
    assert np.isclose(gap.gap_mean.iloc[0], 0.05)
    diag = pd.read_csv(out / "diagnostics_test.csv")
    assert list(diag.encoder_id) == list(pd.read_csv(campaign).encoder_id)


def test_aggregate_fails_before_writing_when_a_probes_csv_is_missing(tmp_path, run_script):
    campaign, probes = _synthetic_campaign(run_script, tmp_path)
    (probes / "teacher_imagenet_test.csv").unlink()
    r = run_script("aggregate", "--campaign", campaign)
    assert r.returncode == 1 and "erro:" in r.stderr and "teacher_imagenet" in r.stderr
    assert not (run_script.results_dir / "tables").exists()
    assert _log_rows(run_script)[-1]["status"] == "failed"


def test_aggregate_split_val_writes_val_diagnostics(tmp_path, run_script):
    campaign, probes = _synthetic_campaign(run_script, tmp_path)
    for path in list(probes.glob("*_test*.csv")):
        df = pd.read_csv(path).assign(split="val")
        if path.name.endswith("_diagnostics.csv"):
            df["nmi"] = 0.123                                   # distingue dos diagnósticos de test (0.5)
        df.to_csv(probes / path.name.replace("_test", "_val"), index=False)
    r = run_script("aggregate", "--campaign", campaign, "--split", "val")
    assert r.returncode == 0, r.stderr
    (out,) = (run_script.results_dir / "tables").iterdir()
    assert not (out / "diagnostics_test.csv").exists()
    diag = pd.read_csv(out / "diagnostics_val.csv")
    assert set(diag.split) == {"val"} and (diag.nmi == 0.123).all()
    assert (pd.read_csv(out / "per_run.csv").split == "val").all()
