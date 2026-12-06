import os
from pathlib import Path
import json, numpy as np, pytest, torch
import protocol as P
import evaluation.features as F
from dataset.splits import load_splits

@pytest.fixture
def roots(tmp_path, monkeypatch):
    import models.student as S
    monkeypatch.setattr(F, "FEATURES_ROOT", tmp_path / "features")
    monkeypatch.setattr(S, "INITS_DIR", tmp_path / "inits")
    return tmp_path

def _val():
    idx = load_splits()[0]["val"]
    return np.ones((len(idx), 4), np.float32), np.arange(len(idx)) % 10, idx

def test_encoder_ids(tmp_path):
    assert F.encoder_id("random", size="small", seed=0) == "random_small_s0"
    assert F.encoder_id("teacher", teacher_norm="half") == "teacher_half"
    run = tmp_path / "vicreg_small_u100_s0_lr1e-03_e50__20261101T120000Z"
    assert F.encoder_id("vicreg", run_dir=run) == run.name

def test_roundtrip_and_no_overwrite(roots):
    ident = F.expected_identity("teacher", teacher_norm="imagenet")
    f, y, idx = _val()
    F.save_features("teacher_imagenet", "val", f, y, idx, ident)
    f2, y2, idx2 = F.load_features("teacher_imagenet", "val")
    assert np.array_equal(f, f2) and np.array_equal(y, y2) and np.array_equal(idx, idx2)
    meta = json.loads((F.features_dir("teacher_imagenet") / "val.json").read_text())
    assert meta["feature_dim"] == 4 and meta["n"] == len(idx) and meta["teacher_revision"] == P.TEACHER_REVISION
    with pytest.raises(FileExistsError):
        F.save_features("teacher_imagenet", "val", f, y, idx, ident)

def test_rejects_incompatible_cache(roots, monkeypatch):
    import models.student as S
    f, y, idx = _val()
    # 1. Indices in a different order from splits["val"].
    F.save_features("teacher_half", "val", f, y, idx[::-1].copy(), F.expected_identity("teacher", teacher_norm="half"))
    with pytest.raises(ValueError):
        F.load_features("teacher_half", "val")
    # 2. Initialization replaced after extraction.
    S.INITS_DIR.mkdir()
    torch.save({"w": torch.zeros(1)}, S.init_path("small", 0))
    F.save_features("random_small_s0", "val", f, y, idx, F.expected_identity("random", size="small", seed=0))
    torch.save({"w": torch.ones(1)}, S.init_path("small", 0))
    with pytest.raises(ValueError):
        F.load_features("random_small_s0", "val")
    # 3. Normalization differs from expected in the Python call.
    F.save_features("teacher_imagenet", "val", f, y, idx, F.expected_identity("teacher", teacher_norm="imagenet"))
    with pytest.raises(ValueError):
        F.load_features("teacher_imagenet", "val", expected=F.expected_identity("teacher", teacher_norm="half"))
    # 4. Teacher revision differs from the fixed protocol revision.
    monkeypatch.setattr(F, "TEACHER_REVISION", "0" * 40)
    with pytest.raises(ValueError):
        F.load_features("teacher_imagenet", "val")

def test_trained_run_identity(roots):
    from training.config import TrainArgs
    from training.run_dir import create_run
    run = create_run(TrainArgs(method="vicreg", size="small", seed=1, out_root=str(roots / "runs")))
    torch.save({"w": torch.zeros(1)}, run / "final.pt")
    ident = F.expected_identity("vicreg", run_dir=run)
    assert (ident["size"], ident["seed"], ident["unlabeled_frac"]) == ("small", 1, 1.0)
    f, y, idx = _val()
    eid = F.encoder_id("vicreg", run_dir=run)
    F.save_features(eid, "val", f, y, idx, ident)
    F.load_features(eid, "val")
    with pytest.raises(ValueError):
        F.expected_identity("distill", run_dir=run)
    torch.save({"w": torch.ones(1)}, run / "final.pt")  # Replace the checkpoint after extraction.
    with pytest.raises(ValueError):
        F.load_features(eid, "val")

def test_save_refuses_mismatched_encoder_id(roots):
    import models.student as S
    S.INITS_DIR.mkdir()
    torch.save({"w": torch.zeros(1)}, S.init_path("small", 1))
    f, y, idx = _val()
    with pytest.raises(ValueError):  # Seed 1 identity under the seed 0 name.
        F.save_features("random_small_s0", "val", f, y, idx, F.expected_identity("random", size="small", seed=1))
    with pytest.raises(ValueError):  # Teacher identity under an untrained encoder's name.
        F.save_features("random_large_s0", "val", f, y, idx, F.expected_identity("teacher", teacher_norm="half"))
    assert not (roots / "features").exists()

def test_load_rejects_mismatched_encoder_id(roots):
    f, y, idx = _val()
    F.save_features("teacher_half", "val", f, y, idx, F.expected_identity("teacher", teacher_norm="half"))
    # Manually copy the teacher_half JSON and NPZ files under another name.
    src, dst = F.features_dir("teacher_half"), F.features_dir("random_large_s0")
    dst.mkdir(parents=True)
    for ext in ("npz", "json"):
        (dst / f"val.{ext}").write_bytes((src / f"val.{ext}").read_bytes())
    meta = json.loads((dst / "val.json").read_text())
    meta["encoder_id"] = "random_large_s0"  # Also change the encoder_id field.
    (dst / "val.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        F.load_features("random_large_s0", "val")

def test_unserializable_identity_leaves_no_files(roots):
    f, y, idx = _val()
    ident = F.expected_identity("teacher", teacher_norm="half")
    ident["extra"] = object()
    with pytest.raises(TypeError):
        F.save_features("teacher_half", "val", f, y, idx, ident)
    assert not F.features_dir("teacher_half").exists()

def test_run_dir_spelling_does_not_change_identity(roots, monkeypatch):
    from training.config import TrainArgs
    from training.run_dir import create_run
    run = create_run(TrainArgs(method="vicreg", size="small", seed=1, out_root=str(roots / "runs"))).resolve()
    torch.save({"w": torch.zeros(1)}, run / "final.pt")
    rel = Path(os.path.relpath(run))
    assert run.is_absolute() and not rel.is_absolute()
    ident_abs, ident_rel = F.expected_identity("vicreg", run_dir=run), F.expected_identity("vicreg", run_dir=rel)
    assert ident_abs == ident_rel and ident_abs["run_dir"] == str(rel)
    f, y, idx = _val()
    eid = F.encoder_id("vicreg", run_dir=run)
    assert eid == F.encoder_id("vicreg", run_dir=rel) == run.name
    F.save_features(eid, "val", f, y, idx, ident_abs)  # Save with an absolute path.
    F.load_features(eid, "val", expected=ident_rel)  # Read with the relative path.
