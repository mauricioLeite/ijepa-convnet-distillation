"""Linha C: distilação por cosseno do professor I-JEPA no estudante."""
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
    """1 - média do cosseno entre projeção e alvo, em float32 com autocast desligado."""
    with torch.autocast(device_type=z.device.type, enabled=False):
        return 1 - F.cosine_similarity(z.float(), target.float(), dim=1).mean()


def make_compute_loss(teacher: torch.nn.Module) -> Callable:
    """Fecha sobre o professor; a mesma view vai ao professor (sem gradiente) e ao estudante."""
    def compute_loss(view, backbone, projector):
        with torch.no_grad():
            target = teacher(view)
        return cosine_distill_loss(projector(backbone(view)), target)
    return compute_loss


def build(a: TrainArgs, device):
    """Monta (backbone, projetor, loader, compute_loss) da linha C. Só o professor vai ao device aqui; train_loop move
    estudante e projetor (e define channels_last)."""
    backbone = load_student_from_init(a.size, a.seed)
    torch.manual_seed(a.seed)
    projector = DistillProjector(backbone.num_features)
    loader = non_supervised_loader(
        train_transform_for_distillation(), batch_size=a.batch_size, seed=a.seed,
        num_workers=a.num_workers, unlabeled_frac=a.unlabeled_frac,
    )
    teacher = IJepaTeacher().to(device)
    return backbone, projector, loader, make_compute_loss(teacher)
