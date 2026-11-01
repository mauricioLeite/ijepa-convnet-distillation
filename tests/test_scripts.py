import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ["make_fixed_indices", "fetch_teacher", "save_inits"]   # cada etapa acrescenta os seus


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
    (tmp_path / "SHA256SUMS").write_text("x\n")          # clone novo: sums presente, .pt ausentes
    r = run_script("save_inits", "--out-dir", tmp_path)
    assert r.returncode == 3 and "sha256sum -c SHA256SUMS" in r.stdout and "supersede" in r.stdout
    assert [p.name for p in tmp_path.iterdir()] == ["SHA256SUMS"]
