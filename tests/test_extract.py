import numpy as np, torch
import pytest
from torch.utils.data import DataLoader, TensorDataset
from evaluation.extract import extract_features, load_encoder, extract_splits

class Stub(torch.nn.Module):
    num_features = 4
    def __init__(self): super().__init__(); self.bn = torch.nn.BatchNorm2d(3)
    def forward(self, x): return self.bn(x).mean(dim=(2, 3)).repeat(1, 2)[:, :4]

def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))

def test_extract_preserves_order_and_freezes_bn(tiny_images, tiny_labels):
    dl = DataLoader(TensorDataset(tiny_images, tiny_labels), batch_size=3, shuffle=False)
    m = Stub(); m.train()
    before = m.bn.running_mean.clone()
    feats, labels = extract_features(m, dl, "cpu")
    assert feats.shape == (8, 4) and feats.dtype == np.float32
    assert np.array_equal(labels, tiny_labels.numpy())
    assert torch.equal(m.bn.running_mean, before) and not m.training

def test_load_encoder_random_and_trained(tmp_path, monkeypatch):
    import models.student as S
    from training.config import TrainArgs
    from training.run_dir import create_run, save_final
    monkeypatch.setattr(S, "INITS_DIR", tmp_path)
    m = S.build_initialized_student("small", 2)
    torch.save(m.state_dict(), S.init_path("small", 2))
    assert _same(load_encoder("random", size="small", seed=2), m)
    d = create_run(TrainArgs(method="distill", size="small", seed=0, out_root=str(tmp_path / "runs")))
    save_final(d, {"backbone": m.state_dict(), "projector": {}})
    assert _same(load_encoder("distill", run_dir=d), m)

def test_existing_valid_splits_are_not_recomputed(tmp_path, monkeypatch):
    import evaluation.features as F
    import evaluation.extract as E
    from dataset.splits import load_splits
    monkeypatch.setattr(F, "FEATURES_ROOT", tmp_path)
    monkeypatch.setattr(E, "load_encoder", lambda *a, **k: (_ for _ in ()).throw(AssertionError("loaded the encoder")))
    idx = load_splits()[0]["val"]
    F.save_features("teacher_imagenet", "val", np.zeros((len(idx), 2), np.float32), np.zeros(len(idx), int), idx,
                    F.expected_identity("teacher", teacher_norm="imagenet"))
    assert extract_splits("teacher", ["val"], teacher_norm="imagenet", device="cpu") == {"val": "exists"}

def _fake_data(monkeypatch, tmp_path):
    """Use a temporary random initialization, 12 split indices, and a fake loader."""
    import evaluation.extract as E
    import evaluation.features as F
    import models.student as S
    from dataset.splits import load_splits
    small = {k: v[:12] for k, v in load_splits()[0].items()}
    monkeypatch.setattr(E, "load_splits", lambda: (small, {}))
    monkeypatch.setattr(F, "load_splits", lambda: (small, {}))
    monkeypatch.setattr(S, "INITS_DIR", tmp_path / "inits")
    monkeypatch.setattr(F, "FEATURES_ROOT", tmp_path / "features")
    (tmp_path / "inits").mkdir()
    torch.save(S.build_initialized_student("small", 0).state_dict(), S.init_path("small", 0))
    splits = small
    def fake_loader(split, batch_size=256, num_workers=4):
        n = len(splits[split])
        ds = TensorDataset(torch.zeros(n, 3, 96, 96), torch.arange(n) % 10)
        return DataLoader(ds, batch_size=batch_size, shuffle=False)
    monkeypatch.setattr(E, "supervised_loader", fake_loader)
    return F

def test_extract_splits_writes_missing_then_reports_exists(tmp_path, monkeypatch):
    F = _fake_data(monkeypatch, tmp_path)
    kw = dict(size="small", seed=0, device="cpu", num_workers=1)
    assert extract_splits("random", ["val"], **kw) == {"val": "written"}
    assert extract_splits("random", ["val"], **kw) == {"val": "exists"}
    feats, labels, _ = F.load_features("random_small_s0", "val")
    assert feats.shape[1] == 256 and feats.dtype == np.float32 and labels.dtype == np.int64

def test_extract_splits_refuses_changed_checkpoint(tmp_path, monkeypatch):
    import models.student as S
    F = _fake_data(monkeypatch, tmp_path)
    kw = dict(size="small", seed=0, device="cpu", num_workers=1)
    extract_splits("random", ["val"], **kw)
    torch.save(S.build_initialized_student("small", 1).state_dict(), S.init_path("small", 0))
    with pytest.raises(ValueError):
        extract_splits("random", ["val"], **kw)
    with pytest.raises(ValueError):  # The identity changed, so no new data is written.
        extract_splits("random", ["val", "test"], **kw)
    assert not (F.features_dir("random_small_s0") / "test.npz").exists()

def test_extract_splits_refuses_checkpoint_changed_during_extraction(tmp_path, monkeypatch):
    import evaluation.extract as E
    import models.student as S
    F = _fake_data(monkeypatch, tmp_path)
    real = E.extract_features
    def swap_then_extract(*a, **k):
        torch.save(S.build_initialized_student("small", 1).state_dict(), S.init_path("small", 0))
        return real(*a, **k)
    monkeypatch.setattr(E, "extract_features", swap_then_extract)
    with pytest.raises(ValueError):
        extract_splits("random", ["val"], size="small", seed=0, device="cpu", num_workers=1)
    assert not (F.features_dir("random_small_s0") / "val.npz").exists()

def _trained_run(tmp_path, method="distill"):
    import models.student as S
    from training.config import TrainArgs
    from training.run_dir import create_run, save_final
    d = create_run(TrainArgs(method=method, size="small", seed=0, out_root=str(tmp_path / "runs")))
    save_final(d, {"backbone": S.build_initialized_student("small", 0).state_dict(), "projector": {}})
    return d

def test_trained_encoder_rejects_wrong_size_or_kind(tmp_path, monkeypatch):
    import evaluation.features as F
    monkeypatch.setattr(F, "FEATURES_ROOT", tmp_path / "features")
    d = _trained_run(tmp_path)
    with pytest.raises(ValueError):
        load_encoder("distill", size="large", run_dir=d)
    with pytest.raises(ValueError):
        load_encoder("vicreg", run_dir=d)
    assert load_encoder("distill", size="small", run_dir=d).num_features == 256
    for kw in (dict(kind="distill", size="large"), dict(kind="vicreg")):
        with pytest.raises(ValueError):
            extract_splits(run_dir=d, splits=["val"], device="cpu", num_workers=1, **kw)
    assert not (tmp_path / "features").exists()

def test_wrong_size_rejected_even_when_all_splits_exist(tmp_path, monkeypatch):
    F = _fake_data(monkeypatch, tmp_path)
    d = _trained_run(tmp_path)
    assert extract_splits("distill", ["val"], size="small", run_dir=d, device="cpu", num_workers=1) == {"val": "written"}
    with pytest.raises(ValueError):
        extract_splits("distill", ["val"], size="large", run_dir=d, device="cpu", num_workers=1)

def test_extract_splits_validates_split_names(tmp_path, monkeypatch):
    import evaluation.extract as E
    monkeypatch.setattr(E, "load_encoder", lambda *a, **k: (_ for _ in ()).throw(AssertionError("loaded the encoder")))
    for bad in (["valid"], ["val", "val"]):
        with pytest.raises(ValueError):
            extract_splits("teacher", bad, teacher_norm="imagenet", device="cpu")
