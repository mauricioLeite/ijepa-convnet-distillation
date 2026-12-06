import json
import math

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from training.config import TrainArgs
from training.loop import build_optimizer, build_scheduler, to_device, train_loop, train_step
from training.run_dir import create_run, read_metrics


def test_scheduler_warmup_then_cosine():
    p = torch.nn.Parameter(torch.zeros(1)); opt = build_optimizer([p], lr=1e-3, weight_decay=1e-5)
    assert isinstance(opt, torch.optim.AdamW) and opt.param_groups[0]["weight_decay"] == 1e-5
    total, warm = 100, 10
    sch = build_scheduler(opt, total_steps=total, warmup_steps=warm)
    lrs = []
    for _ in range(total):
        lrs.append(opt.param_groups[0]["lr"]); opt.step(); sch.step()
    assert lrs[0] < lrs[warm - 1] <= 1e-3 + 1e-12 and math.isclose(lrs[warm], 1e-3, rel_tol=1e-6)
    assert lrs[-1] < 1e-5 and all(x >= y for x, y in zip(lrs[warm:], lrs[warm + 1:]))


def test_to_device_recursive_channels_last():
    out = to_device([torch.zeros(2, 3, 4, 4), (torch.zeros(2, 3, 4, 4), torch.zeros(2))], "cpu")
    assert out[0].is_contiguous(memory_format=torch.channels_last) and out[1][1].shape == (2,)


def test_train_step_updates_and_returns_detached_float32_loss():
    bb, pj = torch.nn.Linear(4, 4), torch.nn.Linear(4, 2)
    opt = build_optimizer(list(bb.parameters()) + list(pj.parameters()), lr=1e-2, weight_decay=0.0)
    sch = build_scheduler(opt, total_steps=10, warmup_steps=1)
    before = bb.weight.detach().clone()
    loss = train_step(torch.randn(8, 4), bb, pj, lambda b, m, p: (p(m(b)) ** 2).mean(), opt, sch, "cpu")
    assert loss.dtype == torch.float32 and not loss.requires_grad and not torch.equal(before, bb.weight)


class BB(torch.nn.Module):
    num_features = 4

    def __init__(self):
        super().__init__(); self.c = torch.nn.Conv2d(3, 4, 3, padding=1); self.bn = torch.nn.BatchNorm2d(4)

    def forward(self, x): return self.bn(self.c(x)).mean(dim=(2, 3))


def loss_fn(batch, backbone, projector):
    return (projector(backbone(batch)).float() ** 2).mean()


def tiny_loader(images):
    return DataLoader(TensorDataset(images), batch_size=4, shuffle=True, drop_last=True,
                      generator=torch.Generator().manual_seed(0), collate_fn=lambda b: torch.stack([x[0] for x in b]))


def test_loop_writes_run_dir(tmp_path, tiny_images):
    a = TrainArgs(method="vicreg", size="small", seed=0, epochs=2, diag_every=1, warmup_epochs=1, out_root=str(tmp_path))
    d = create_run(a)
    diag = lambda bb, dev: {"knn_val": 0.1, "dim_std": 0.2, "nmi_val": 0.3, "ari_val": 0.4}
    train_loop(a, d, BB(), torch.nn.Linear(4, 4), tiny_loader(tiny_images), loss_fn, diagnostics_fn=diag, device="cpu")
    m = read_metrics(d)
    assert m.epoch.tolist() == [1, 2] and m.step.tolist() == [2, 4] and (m.knn_val == 0.1).all()
    assert {p.name for p in d.iterdir()} >= {"config.json", "run.json", "train.log", "metrics.csv", "last.pt", "final.pt", "tb"}
    final = torch.load(d / "final.pt")
    assert set(final) == {"backbone", "projector", "config", "run_id", "epoch"} and final["epoch"] == 2


def test_run_diagnostics_uses_train_as_reference(monkeypatch):
    import training.loop as L
    seen = {}
    monkeypatch.setattr(L, "supervised_loader", lambda split, **kw: split)
    monkeypatch.setattr(L, "extract_features", lambda enc, loader, dev: (np.full((10, 2), {"train": 0.0, "val": 1.0}[loader]), np.zeros(10)))
    def fake(x_fit, y_fit, x_query, y_query):
        seen["fit"], seen["query"] = x_fit[0, 0], x_query[0, 0]
        return {"knn": 0.5, "dim_std": 0.1, "nmi": 0.2, "ari": 0.3}
    monkeypatch.setattr(L, "representation_diagnostics", fake)
    out = L.run_diagnostics(torch.nn.Linear(2, 2), "cpu")
    assert seen == {"fit": 0.0, "query": 1.0} and out == {"knn_val": 0.5, "dim_std": 0.1, "nmi_val": 0.2, "ari_val": 0.3}


def test_run_diagnostics_leaves_backbone_in_train_mode(monkeypatch):
    import training.loop as L
    monkeypatch.setattr(L, "supervised_loader", lambda split, **kw: split)
    monkeypatch.setattr(L, "extract_features", lambda enc, loader, dev: (enc.eval() and np.zeros((10, 2)), np.zeros(10)))
    monkeypatch.setattr(L, "representation_diagnostics", lambda *a: {"knn": 0, "dim_std": 0, "nmi": 0, "ari": 0})
    bb = BB()
    L.run_diagnostics(bb, "cpu")
    assert bb.training and bb.bn.training


def _models():
    torch.manual_seed(1)
    return BB(), torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.5))  # Dropout uses the global RNG.


def _args(tmp_path, **kw):
    return TrainArgs(method="vicreg", size="small", seed=0, epochs=4, diag_every=2, warmup_epochs=1, out_root=str(tmp_path), **kw)


_DIAG = lambda bb, dev: {"knn_val": 0.1, "dim_std": 0.2, "nmi_val": 0.3, "ari_val": 0.4}


def test_diagnostics_only_every_n_epochs_and_last(tmp_path, tiny_images):
    a = TrainArgs(method="vicreg", size="small", seed=0, epochs=5, diag_every=2, warmup_epochs=1, out_root=str(tmp_path))
    d = create_run(a)
    bb, pj = _models()
    modes = []
    def diag(b, dev):
        modes.append(b.training); return _DIAG(b, dev)
    train_loop(a, d, bb, pj, tiny_loader(tiny_images), loss_fn, diagnostics_fn=diag, device="cpu")
    m = read_metrics(d)
    assert m.knn_val.notna().tolist() == [False, True, False, True, True] and bb.training
    assert modes == [False, False, False]  # Diagnostics run in evaluation mode.


def test_resume_after_failure_matches_continuous_run(tmp_path, tiny_images):
    cont_dir = create_run(_args(tmp_path / "cont"))
    bb, pj = _models()
    train_loop(_args(tmp_path / "cont"), cont_dir, bb, pj, tiny_loader(tiny_images), loss_fn, diagnostics_fn=_DIAG, device="cpu")

    a = _args(tmp_path / "res")
    d = create_run(a)
    calls = {"n": 0}
    def failing(batch, backbone, projector):
        calls["n"] += 1
        if calls["n"] == 6:  # Two steps per epoch, with a failure at the second step of epoch 3.
            raise RuntimeError("crash")
        return loss_fn(batch, backbone, projector)
    bb, pj = _models()
    with pytest.raises(RuntimeError, match="crash"):
        train_loop(a, d, bb, pj, tiny_loader(tiny_images), failing, diagnostics_fn=_DIAG, device="cpu")
    run = json.loads((d / "run.json").read_text())
    assert run["status"] == "failed" and run["attempts"][0]["status"] == "failed" and "crash" in run["attempts"][0]["error"]
    assert (d / "last.pt").exists() and not (d / "final.pt").exists()
    assert "crash" in (d / "train.log").read_text()

    torch.manual_seed(123)  # Change the global RNG state to check that resuming restores the saved state.
    bb2, pj2 = BB(), torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.5))
    train_loop(a, d, bb2, pj2, tiny_loader(tiny_images), loss_fn, diagnostics_fn=_DIAG, device="cpu")

    run = json.loads((d / "run.json").read_text())
    assert [t["status"] for t in run["attempts"]] == ["failed", "finished"] and run["attempts"][1]["start_epoch"] == 3
    f1, f2 = torch.load(cont_dir / "final.pt"), torch.load(d / "final.pt")
    for part in ("backbone", "projector"):
        assert all(torch.equal(f1[part][k], f2[part][k]) for k in f1[part])
    m1, m2 = read_metrics(cont_dir), read_metrics(d)
    assert m2.attempt.tolist() == [1, 1, 2, 2] and m1.loss.tolist() == m2.loss.tolist() and m1.lr.tolist() == m2.lr.tolist()


def test_non_finite_loss_raises_and_keeps_previous_checkpoint(tmp_path, tiny_images):
    a = _args(tmp_path)
    d = create_run(a)
    seen = {"n": 0}
    def nan_from_epoch_2(batch, backbone, projector):
        seen["n"] += 1
        loss = loss_fn(batch, backbone, projector)
        return loss * float("nan") if seen["n"] > 2 else loss
    bb, pj = _models()
    with pytest.raises(FloatingPointError):
        train_loop(a, d, bb, pj, tiny_loader(tiny_images), nan_from_epoch_2, diagnostics_fn=_DIAG, device="cpu")
    assert torch.load(d / "last.pt", weights_only=False)["epoch"] == 1 and not (d / "final.pt").exists()
    assert json.loads((d / "run.json").read_text())["status"] == "failed"
    assert read_metrics(d).epoch.tolist() == [1]


def test_finished_run_is_refused_without_touching_it(tmp_path, tiny_images):
    a = _args(tmp_path)
    d = create_run(a)
    bb, pj = _models()
    train_loop(a, d, bb, pj, tiny_loader(tiny_images), loss_fn, diagnostics_fn=_DIAG, device="cpu")
    before = (d / "final.pt").read_bytes(), (d / "run.json").read_text(), (d / "metrics.csv").read_text()
    with pytest.raises(RuntimeError, match="already finished"):
        train_loop(a, d, *_models(), tiny_loader(tiny_images), loss_fn, diagnostics_fn=_DIAG, device="cpu")
    assert before == ((d / "final.pt").read_bytes(), (d / "run.json").read_text(), (d / "metrics.csv").read_text())


def test_nan_weights_with_finite_loss_fail_before_saving_checkpoint(tmp_path, tiny_images):
    """Keep NaN weights out of last.pt when AdamW encounters NaN gradients despite a finite loss."""
    a = _args(tmp_path)
    d = create_run(a)
    seen = {"n": 0}
    def nan_grad_on_last_step_of_epoch_2(batch, backbone, projector):
        seen["n"] += 1
        loss = loss_fn(batch, backbone, projector)
        if seen["n"] == 4:  # Last step of epoch 2, with two steps per epoch.
            return loss + 0 * torch.sqrt((projector[0].weight * 0).sum())  # Finite loss and NaN gradients.
        return loss
    bb, pj = _models()
    with pytest.raises(FloatingPointError):
        train_loop(a, d, bb, pj, tiny_loader(tiny_images), nan_grad_on_last_step_of_epoch_2, diagnostics_fn=_DIAG, device="cpu")
    assert torch.load(d / "last.pt", weights_only=False)["epoch"] == 1 and not (d / "final.pt").exists()
    assert read_metrics(d).epoch.tolist() == [1]


def test_setup_failure_does_not_leave_a_running_attempt(tmp_path, tiny_images, monkeypatch):
    import training.loop as L
    def broken(*a, **kw): raise OSError("TensorBoard unavailable")
    monkeypatch.setattr(L, "SummaryWriter", broken)
    a = _args(tmp_path)
    d = create_run(a)
    with pytest.raises(OSError):
        train_loop(a, d, *_models(), tiny_loader(tiny_images), loss_fn, diagnostics_fn=_DIAG, device="cpu")
    run = json.loads((d / "run.json").read_text())
    assert run["attempts"] == [] and run["status"] == "created"
