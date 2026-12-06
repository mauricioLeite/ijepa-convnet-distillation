"""Condition C distills the I-JEPA teacher into the student with a cosine loss."""
from typing import Callable

import torch
import torch.nn.functional as F

from dataset.loaders import non_supervised_loader
from dataset.transforms import train_transform_for_distillation
from models.projectors import DistillProjector
from models.student import load_student_from_init
from models.teacher import IJepaTeacher
from training.config import TrainArgs


def cosine_distill_loss(z: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute one minus mean cosine similarity between projection and target in float32 with autocast disabled."""
    with torch.autocast(device_type=z.device.type, enabled=False):
        return 1 - F.cosine_similarity(z.float(), target.float(), dim=1).mean()


def make_compute_loss(teacher: torch.nn.Module) -> Callable:
    """Capture the teacher and pass the same view to both models, with gradients disabled for the teacher."""
    def compute_loss(view, backbone, projector):
        with torch.no_grad():
            target = teacher(view)
        return cosine_distill_loss(projector(backbone(view)), target)
    return compute_loss


def build(a: TrainArgs, device):
    """Build (backbone, projector, loader, compute_loss) for condition C.

    Move the teacher to `device` here. `train_loop` moves the student and projector
    and sets the student memory format to `channels_last`.
    """
    backbone = load_student_from_init(a.size, a.seed)
    torch.manual_seed(a.seed)
    projector = DistillProjector(backbone.num_features)
    loader = non_supervised_loader(
        train_transform_for_distillation(), batch_size=a.batch_size, seed=a.seed,
        num_workers=a.num_workers, unlabeled_frac=a.unlabeled_frac,
    )
    teacher = IJepaTeacher().to(device)
    return backbone, projector, loader, make_compute_loss(teacher)
