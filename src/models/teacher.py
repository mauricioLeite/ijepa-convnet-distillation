import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import IJepaModel

from protocol import (
    IMAGENET_MEAN, IMAGENET_STD, TEACHER_NORM, TEACHER_REPO, TEACHER_REVISION, TEACHER_SIZE,
)

NORMS = ("imagenet", "half")


def imagenet_to_half(x: torch.Tensor) -> torch.Tensor:
    """Desfaz a normalização ImageNet e aplica (x01 - 0.5) / 0.5, a do `preprocessor_config.json` do checkpoint no
    Hugging Face (o I-JEPA original usa média/desvio ImageNet)."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return ((x * std + mean) - 0.5) / 0.5


class FrozenEvalModule(nn.Module):
    """Módulo que permanece em eval() mesmo quando um módulo pai chama train()."""

    def train(self, mode: bool = True):
        return super().train(False)


class IJepaTeacher(FrozenEvalModule):
    """Professor congelado para o modelo I-JEPA. O professor é usado para gerar representações de alta qualidade que serão usadas para treinar o aluno.

    A entrada é sempre normalizada com média/desvio do ImageNet. Com norm="half" o forward
    converte para (x - 0.5) / 0.5 antes de reamostrar.
    """

    def __init__(self, revision: str = TEACHER_REVISION, size: int = TEACHER_SIZE, norm: str = TEACHER_NORM):
        super().__init__()
        if norm not in NORMS:
            raise ValueError(f"norm deve ser um de {NORMS}, recebido {norm!r}")
        self.backbone = IJepaModel.from_pretrained(
            TEACHER_REPO, revision=revision, add_pooling_layer=False
        )
        self.size = size
        self.norm = norm
        self.num_features = self.backbone.config.hidden_size  # 1280 no ViT-H
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, tensor: torch.Tensor):
        """Retorna as representações do professor para as imagens de entrada.

        Args:
            tensor (torch.Tensor): Tensor de imagens de entrada com shape (B, 3, H, W).
        """
        x = imagenet_to_half(tensor) if self.norm == "half" else tensor
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        outputs = self.backbone(pixel_values=x)
        return torch.mean(outputs.last_hidden_state, dim=1).float()
