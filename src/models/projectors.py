"""Projetores de B (VICReg) e C (destilação); descartados na avaliação."""
import torch
from torch import nn
from lightly.models.modules.heads import VICRegProjectionHead

from protocol import PROJ_DIM, TEACHER_DIM


def vicreg_projector(d_in: int) -> nn.Module:
    return VICRegProjectionHead(
        input_dim=d_in, hidden_dim=PROJ_DIM, output_dim=PROJ_DIM, num_layers=3
    )


class DistillProjector(nn.Module):
    def __init__(self, d_in: int, hidden: int = PROJ_DIM, d_out: int = TEACHER_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Linear(hidden, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
