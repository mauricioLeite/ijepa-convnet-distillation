import torch, pytest
import protocol as P
import models.teacher as teacher_module
from models.teacher import imagenet_to_half, FrozenEvalModule, IJepaTeacher

def test_imagenet_to_half_roundtrip():
    x01 = torch.rand(2, 3, 8, 8)
    mean, std = torch.tensor(P.IMAGENET_MEAN).view(1, 3, 1, 1), torch.tensor(P.IMAGENET_STD).view(1, 3, 1, 1)
    assert torch.allclose(imagenet_to_half((x01 - mean) / std), (x01 - 0.5) / 0.5, atol=1e-6)

class Child(FrozenEvalModule):
    def __init__(self): super().__init__(); self.d = torch.nn.Dropout(0.5); self.bn = torch.nn.BatchNorm2d(3)

def test_frozen_eval_survives_parent_train():
    parent = torch.nn.ModuleDict({"t": Child(), "s": torch.nn.Linear(2, 2)})
    parent.train()
    assert parent["s"].training and not parent["t"].training and not parent["t"].d.training and not parent["t"].bn.training

def test_invalid_norm_fails_before_loading(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("The model was loaded despite invalid normalization")
    monkeypatch.setattr(teacher_module.IJepaModel, "from_pretrained", fail)
    with pytest.raises(ValueError):
        IJepaTeacher(norm="foo")

@pytest.mark.gpu
@pytest.mark.slow
def test_teacher_forward(device):
    t = IJepaTeacher(norm="half").to(device)
    x = torch.randn(2, 3, 96, 96, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = t(x)
    assert y.shape == (2, 1280) and y.dtype == torch.float32 and not t.training
