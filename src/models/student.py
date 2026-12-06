from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from protocol import SIZES

INITS_DIR = Path("artifacts/inits")


def conv3x3(cin: int, cout: int, stride: int) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, kernel_size=3, stride=stride, padding=1, bias=False)


class ResidualBlock(nn.Module):
    """Apply conv3x3, BN, GELU, conv3x3, and BN, then add the shortcut and apply GELU."""

    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv1 = conv3x3(cin, cout, stride)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = conv3x3(cout, cout, 1)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.GELU()
        if stride == 1 and cin == cout:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(cout),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class StudentBackbone(nn.Module):
    """Convolutional student backbone with a stem, four single-block residual stages, and global average pooling."""

    def __init__(self, widths: tuple[int, int, int, int], strides=(1, 2, 2, 2)):
        super().__init__()
        self.stem = nn.Sequential(conv3x3(3, widths[0], 1), nn.BatchNorm2d(widths[0]), nn.GELU())
        blocks = []
        cin = widths[0]
        for cout, stride in zip(widths, strides):
            blocks.append(ResidualBlock(cin, cout, stride))
            cin = cout
        self.stages = nn.Sequential(*blocks)
        self.num_features = widths[-1]

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        return self.stages(self.stem(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.adaptive_avg_pool2d(self.feature_map(x), 1).flatten(1)


def make_student(size: str) -> StudentBackbone:
    return StudentBackbone(SIZES[size])


def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def init_path(size: str, seed: int) -> Path:
    return INITS_DIR / f"init_{size}_{seed}.pt"


def build_initialized_student(size: str, seed: int) -> StudentBackbone:
    torch.manual_seed(seed)
    return make_student(size)


def load_student_from_init(size: str, seed: int) -> StudentBackbone:
    path = init_path(size, seed)
    if not path.exists():
        raise FileNotFoundError(path)
    model = make_student(size)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model
