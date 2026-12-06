"""Verify that interrupted and resumed training matches uninterrupted training bit for bit."""
import json
import random
from dataclasses import asdict

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

import training.loop as L
from training.config import TrainArgs
from training.loop import run_training, train_loop
from training.run_dir import check_resumable, create_run, load_config, read_metrics


class BB(torch.nn.Module):
    num_features = 4

    def __init__(self):
        super().__init__()
        self.c = torch.nn.Conv2d(3, 4, 3, padding=1)
        self.bn = torch.nn.BatchNorm2d(4)

    def forward(self, x):
        return self.bn(self.c(x)).mean(dim=(2, 3))


class Augmented(Dataset):
    """Apply random flips and noise in `__getitem__`, in the worker process when available."""

    def __init__(self, images):
        self.images = images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        x = self.images[i]
        if random.random() < 0.5:
            x = x.flip(-1)
        return x + 0.1 * torch.randn_like(x)


def fresh():
    torch.manual_seed(0)
    random.seed(0)  # With zero workers, augmentation uses the process-wide `random` generator.
    return BB(), torch.nn.Linear(4, 4)


def loader(images, num_workers):
    return DataLoader(Augmented(images[:, :, :16, :16]), batch_size=4, shuffle=True, drop_last=True,
                      num_workers=num_workers, persistent_workers=False,
                      generator=torch.Generator().manual_seed(0))


def make_loss(fail_after_steps=None):
    calls = {"n": 0}

    def f(batch, backbone, projector):
        calls["n"] += 1
        if fail_after_steps is not None and calls["n"] > fail_after_steps:
            raise RuntimeError("interrupted")
        return (projector(backbone(batch)).float() ** 2).mean()
    return f


def diag(bb, device):
    return {"knn_val": float(bb.c.weight.sum().detach())}  # Depends on the model weights.


@pytest.mark.parametrize("num_workers", [0, 2])
def test_resume_matches_continuous(tmp_path, tiny_images, num_workers):
    # num_workers is used only by the separately constructed loader.
    kw = dict(method="vicreg", size="small", seed=0, epochs=2, diag_every=1, warmup_epochs=1)
    a1 = TrainArgs(**kw, out_root=str(tmp_path / "continuous"))
    d1 = create_run(a1)
    train_loop(a1, d1, *fresh(), loader(tiny_images, num_workers), make_loss(), diagnostics_fn=diag, device="cpu")

    a2 = TrainArgs(**kw, out_root=str(tmp_path / "interrupted"))
    d2 = create_run(a2)
    with pytest.raises(RuntimeError):  # Two steps per epoch, with a failure at the first step of epoch 2.
        train_loop(a2, d2, *fresh(), loader(tiny_images, num_workers), make_loss(fail_after_steps=2),
                   diagnostics_fn=diag, device="cpu")
    check_resumable(d2)
    train_loop(load_config(d2), d2, *fresh(), loader(tiny_images, num_workers), make_loss(),
               diagnostics_fn=diag, device="cpu")

    f1, f2 = torch.load(d1 / "final.pt"), torch.load(d2 / "final.pt")
    for part in ("backbone", "projector"):
        assert all(torch.equal(f1[part][k], f2[part][k]) for k in f1[part])
    m1, m2 = read_metrics(d1), read_metrics(d2)
    for col in ("epoch", "step", "loss", "lr", "knn_val"):
        assert m1[col].tolist() == m2[col].tolist(), col
    assert m2.attempt.tolist() == [1, 2]
    run = json.loads((d2 / "run.json").read_text())
    assert [x["status"] for x in run["attempts"]] == ["failed", "finished"] and run["attempts"][1]["start_epoch"] == 2
    assert json.loads((d2 / "config.json").read_text())["config"] == asdict(a2)


@pytest.mark.parametrize("method", ["vicreg", "distill"])
def test_run_training_picks_the_builder_by_method(tmp_path, monkeypatch, tiny_images, method):
    """B and C share `run_training` and `train_loop` and use method-specific builders."""
    import training.distill as D
    import training.vicreg as V
    seen = {}

    def fake_build(name):
        def build(a, device):
            seen["build"], seen["device"] = name, device
            return (*fresh(), loader(tiny_images, 0), make_loss())
        return build

    monkeypatch.setattr(V, "build", fake_build("vicreg"))
    monkeypatch.setattr(D, "build", fake_build("distill"))
    monkeypatch.setattr(L, "run_diagnostics", diag)
    a = TrainArgs(method=method, size="small", seed=0, epochs=1, diag_every=1, warmup_epochs=1, out_root=str(tmp_path))
    d = create_run(a)
    assert run_training(a, d, device="cpu") == d
    assert seen == {"build": method, "device": torch.device("cpu")} and (d / "final.pt").exists()
    # The stand-in writes only knn_val. Empty dim_std confirms that the EuroSAT diagnostics did not run.
    m = read_metrics(d)
    assert m.knn_val.notna().all() and m.dim_std.isna().all()


def test_run_training_refuses_cpu_fallback_without_gpu(tmp_path, monkeypatch):
    import training.distill as D
    import training.vicreg as V
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(V, "build", lambda *a, **kw: pytest.fail("build requires a GPU for the default device"))
    monkeypatch.setattr(D, "build", lambda *a, **kw: pytest.fail("build requires a GPU for the default device"))
    a = TrainArgs(method="vicreg", size="small", seed=0, epochs=1, warmup_epochs=1, out_root=str(tmp_path))
    d = create_run(a)
    with pytest.raises(RuntimeError, match="No GPU available"):
        run_training(a, d, device=None)
    assert not (d / "last.pt").exists()


def test_run_training_refuses_second_process_on_same_run(tmp_path, monkeypatch):
    import fcntl
    import training.distill as D
    import training.vicreg as V
    monkeypatch.setattr(V, "build", lambda *a, **kw: pytest.fail("The second process reached build"))
    monkeypatch.setattr(D, "build", lambda *a, **kw: pytest.fail("The second process reached build"))
    a = TrainArgs(method="vicreg", size="small", seed=0, epochs=1, warmup_epochs=1, out_root=str(tmp_path))
    d = create_run(a)
    with open(d / "config.json") as holder:
        # flock is tied to the open file description, so this simulates another process.
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="Another process"):
            run_training(a, d, device="cpu")
    assert not (d / "last.pt").exists()
