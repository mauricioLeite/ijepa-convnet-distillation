import torch
from torch import nn

import training.distill as distill
from training.config import TrainArgs
from training.distill import cosine_distill_loss, make_compute_loss
from models.student import make_student
from models.projectors import DistillProjector
from models.teacher import FrozenEvalModule
from lightly.transforms import VICRegViewTransform


class SpyTeacher(torch.nn.Module):
    num_features = 1280

    def __init__(self):
        super().__init__()
        self.seen = None
        self.grad_enabled = None

    def forward(self, x):
        self.seen = x
        self.grad_enabled = torch.is_grad_enabled()
        return torch.randn(x.shape[0], 1280)


def test_cosine_loss_bounds():
    z = torch.randn(4, 1280)
    assert torch.isclose(cosine_distill_loss(z, z), torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(cosine_distill_loss(z, -z), torch.tensor(2.0), atol=1e-6)
    assert cosine_distill_loss(z.bfloat16(), z.bfloat16()).dtype == torch.float32


def test_same_view_to_teacher_and_student(tiny_images):
    t = SpyTeacher()
    f = make_compute_loss(t)
    loss = f(tiny_images, make_student("small"), DistillProjector(256))
    assert torch.equal(t.seen, tiny_images) and loss.ndim == 0 and loss.dtype == torch.float32


def test_teacher_gets_no_grad(tiny_images):
    t = SpyTeacher()
    f = make_compute_loss(t)
    f(tiny_images, make_student("small"), DistillProjector(256))
    assert t.grad_enabled is False


class StandInTeacher(FrozenEvalModule):
    """Small substitute for ViT-H that stays frozen and in evaluation mode."""
    num_features = 1280

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(1, 1)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def forward(self, x):
        return torch.randn(x.shape[0], 1280, dtype=torch.float32)


def test_build_assembles_line_c(monkeypatch, tmp_path, tiny_images):
    seen = {}

    def fake_loader(transform, batch_size, seed, num_workers, unlabeled_frac):
        seen.update(transform=transform, batch_size=batch_size, seed=seed,
                    num_workers=num_workers, unlabeled_frac=unlabeled_frac)
        return "loader"

    student = make_student("small")
    monkeypatch.setattr(distill, "load_student_from_init", lambda size, seed: student)
    monkeypatch.setattr(distill, "IJepaTeacher", StandInTeacher)
    monkeypatch.setattr(distill, "non_supervised_loader", fake_loader)

    a = TrainArgs(method="distill", size="small", seed=1, unlabeled_frac=0.5, num_workers=2,
                  out_root=str(tmp_path))
    backbone, projector, loader, compute_loss = distill.build(a, "cpu")
    assert backbone is student and loader == "loader" and callable(compute_loss)
    assert isinstance(projector, DistillProjector)
    assert isinstance(seen["transform"], VICRegViewTransform)  # One view per image.
    assert seen["batch_size"] == 256 and seen["seed"] == 1
    assert seen["num_workers"] == 2 and seen["unlabeled_frac"] == 0.5

    # The same seed should initialize identical projectors.
    torch.manual_seed(1)
    expected = DistillProjector(student.num_features)
    for p, q in zip(projector.parameters(), expected.parameters()):
        assert torch.equal(p, q)

    loss = compute_loss(tiny_images, backbone, projector)
    assert loss.ndim == 0 and loss.dtype == torch.float32 and torch.isfinite(loss)
