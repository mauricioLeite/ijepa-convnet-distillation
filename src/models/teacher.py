import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import IJepaModel

from protocol import (
    IMAGENET_MEAN, IMAGENET_STD, TEACHER_NORM, TEACHER_REPO, TEACHER_REVISION, TEACHER_SIZE,
)

NORMS = ("imagenet", "half")


def imagenet_to_half(x: torch.Tensor) -> torch.Tensor:
    """Undo ImageNet normalization and apply `(x01 - 0.5) / 0.5`.

    The Hugging Face checkpoint specifies this formula in `preprocessor_config.json`.
    The original I-JEPA uses the ImageNet mean and standard deviation.
    """
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return ((x * std + mean) - 0.5) / 0.5


class FrozenEvalModule(nn.Module):
    """Stay in evaluation mode even when a parent module calls `train()`."""

    def train(self, mode: bool = True):
        return super().train(False)


class IJepaTeacher(FrozenEvalModule):
    """Frozen I-JEPA teacher that generates high-quality representations for student training.

    Inputs are always normalized with ImageNet statistics. With `norm="half"`, the forward pass
    converts them to `(x - 0.5) / 0.5` before resizing.
    """

    def __init__(self, revision: str = TEACHER_REVISION, size: int = TEACHER_SIZE, norm: str = TEACHER_NORM):
        super().__init__()
        if norm not in NORMS:
            raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")
        self.backbone = IJepaModel.from_pretrained(
            TEACHER_REPO, revision=revision, add_pooling_layer=False
        )
        self.size = size
        self.norm = norm
        self.num_features = self.backbone.config.hidden_size  # 1280 for ViT-H.
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, tensor: torch.Tensor):
        """Return the teacher representations for the input images.

        Args:
            tensor (torch.Tensor): Input image tensor with shape (B, 3, H, W).
        """
        x = imagenet_to_half(tensor) if self.norm == "half" else tensor
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        outputs = self.backbone(pixel_values=x)
        return torch.mean(outputs.last_hidden_state, dim=1).float()
