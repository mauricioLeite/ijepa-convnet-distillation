import pytest
import torch

import training.vicreg as vicreg
from lightly.loss import VICRegLoss
from protocol import VICREG_LOSS
from models.projectors import vicreg_projector
from models.student import make_student
from training.config import TrainArgs
from training.vicreg import compute_loss


def test_loss_scalar_float32_two_views(tiny_images):
    bb, pj = make_student("small"), vicreg_projector(256)
    loss = compute_loss([tiny_images, tiny_images.flip(-1)], bb, pj)
    assert loss.ndim == 0 and loss.dtype == torch.float32 and torch.isfinite(loss)


def test_loss_float32_under_cpu_autocast(tiny_images):
    bb, pj = make_student("small"), vicreg_projector(256)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = compute_loss([tiny_images, tiny_images.flip(-1)], bb, pj)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)


def test_loss_value_matches_fp32_loss_under_autocast():
    """Check that the autocast loss matches the full float32 loss exactly.

    Under autocast, `L(z0.float(), z1.float())` returns float32 even when its bf16
    covariance einsum has changed the loss value.
    """
    g = torch.Generator().manual_seed(0)
    z0, z1 = torch.randn(64, 2048, generator=g), torch.randn(64, 2048, generator=g)
    ident = torch.nn.Identity()
    expected = VICRegLoss(**VICREG_LOSS)(z0, z1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = compute_loss([z0, z1], ident, ident)
    assert torch.equal(got, expected)


@pytest.mark.gpu
def test_loss_float32_under_autocast(device, tiny_images):
    bb, pj = make_student("small").to(device), vicreg_projector(256).to(device)
    x = tiny_images.to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = compute_loss([x, x.flip(-1)], bb, pj)
    assert loss.dtype == torch.float32


def test_build_uses_saved_init_seeded_projector_and_two_view_loader(monkeypatch):
    """Replace the initialization and loader functions to verify their calls without disk access."""
    a = TrainArgs(method="vicreg", size="small", seed=3, unlabeled_frac=0.5, batch_size=32, num_workers=2)
    calls = {}

    def fake_init(size, seed):
        calls["init"] = (size, seed)
        return make_student(size)

    def fake_loader(transform, batch_size, seed, num_workers, unlabeled_frac):
        calls["loader"] = (batch_size, seed, num_workers, unlabeled_frac)
        return "loader"

    monkeypatch.setattr(vicreg, "load_student_from_init", fake_init)
    monkeypatch.setattr(vicreg, "non_supervised_loader", fake_loader)

    backbone, projector, loader, fn = vicreg.build(a, "cpu")
    assert calls["init"] == ("small", 3)
    assert calls["loader"] == (32, 3, 2, 0.5)
    assert loader == "loader" and fn is compute_loss
    assert backbone.num_features == 256

    # Seeding immediately before construction must give the same projector as a direct call with that seed.
    torch.manual_seed(a.seed)
    expected = vicreg_projector(backbone.num_features)
    for p, q in zip(projector.state_dict().values(), expected.state_dict().values()):
        assert torch.equal(p, q)
