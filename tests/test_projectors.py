import torch
from models.projectors import vicreg_projector, DistillProjector

def test_vicreg_projector_shape():
    p = vicreg_projector(256)
    assert p(torch.randn(4, 256)).shape == (4, 2048)
    linears = [m for m in p.modules() if isinstance(m, torch.nn.Linear)]
    assert len(linears) == 3 and all(l.out_features == 2048 for l in linears)

def test_distill_projector_structure():
    p = DistillProjector(512)
    assert p(torch.randn(4, 512)).shape == (4, 1280)
    assert [type(m) for m in p.net] == [torch.nn.Linear, torch.nn.BatchNorm1d, torch.nn.GELU, torch.nn.Linear]
