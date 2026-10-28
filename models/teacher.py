import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import IJepaModel

class IJepaTeacher(nn.Module):
    """Professor congelado para o modelo I-JEPA. O professor é usado para gerar representações de alta qualidade que serão usadas para treinar o aluno."""

    def __init__(self, ckpt="facebook/ijepa_vith14_1k", revision=None, size=224):
        super().__init__()
        self.backbone = IJepaModel.from_pretrained(
            ckpt, revision=revision, add_pooling_layer=False
        )
        self.size = size
        self.num_features = self.backbone.config.hidden_size  # 1280 no ViT-H
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    @torch.no_grad()
    def forward(self, tensor: torch.Tensor):
        """Retorna as representações do professor para as imagens de entrada.

        Args:
            tensor (torch.Tensor): Tensor de imagens de entrada com shape (B, 3, H, W).
        """
        x = F.interpolate(tensor, size=(self.size, self.size), mode="bilinear", align_corners=False)
        outputs = self.backbone(pixel_values=x)
        mean_pooling = torch.mean(outputs.last_hidden_state, dim=1)
        return mean_pooling
