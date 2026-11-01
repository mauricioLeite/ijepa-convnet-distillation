"""Linha B: VICReg sobre duas views, mesmo caminho de treino da linha C."""
import torch
from lightly.loss import VICRegLoss

from dataset.loaders import non_supervised_loader
from dataset.transforms import train_transform_standalone_student
from models.projectors import vicreg_projector
from models.student import load_student_from_init
from protocol import VICREG_LOSS

_vicreg_loss = VICRegLoss(**VICREG_LOSS)


def compute_loss(batch, backbone, projector) -> torch.Tensor:
    """batch = [view0, view1]. A loss roda em float32 com autocast desligado:
    `.float()` sozinho deixa o einsum da covariância em bf16."""
    view0, view1 = batch
    z0 = projector(backbone(view0))
    z1 = projector(backbone(view1))
    with torch.autocast(device_type=z0.device.type, enabled=False):
        return _vicreg_loss(z0.float(), z1.float())


def build(a, device):
    """Devolve (backbone, projector, loader, compute_loss) para o run `a`. Não move nada para o device:
    train_loop move estudante e projetor (e define channels_last)."""
    backbone = load_student_from_init(a.size, a.seed)
    torch.manual_seed(a.seed)  # projetor reprodutível, imediatamente antes de criá-lo
    projector = vicreg_projector(backbone.num_features)
    loader = non_supervised_loader(
        train_transform_standalone_student(), a.batch_size, a.seed, a.num_workers, a.unlabeled_frac
    )
    return backbone, projector, loader, compute_loss
