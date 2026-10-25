import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import IJepaModel

class IJepaTeacher(nn.Module):
    """Professor congelado. Entrada: imagens em [0,1], sem normalização, qualquer resolução.
    Saída: média dos tokens de patch da última camada (I-JEPA não tem CLS)."""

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
