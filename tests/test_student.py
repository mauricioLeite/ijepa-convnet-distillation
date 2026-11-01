import pytest
import torch

import models.student as S
from models.student import (ResidualBlock, StudentBackbone, build_initialized_student, count_parameters, init_path,
                            load_student_from_init, make_student)


@pytest.mark.parametrize("size,params,d", [("small", 1_226_400, 256), ("large", 4_898_112, 512)])
def test_shapes_and_params(size, params, d, tiny_images):
    m = make_student(size).eval()
    assert m.num_features == d and count_parameters(m) == params
    with torch.no_grad():
        fmap = m.feature_map(tiny_images)
        out = m(tiny_images)
    assert fmap.shape == (8, d, 12, 12) and out.shape == (8, d) and out.dtype == torch.float32

def test_block_shortcut_rules():
    assert isinstance(ResidualBlock(32, 32, 1).shortcut, torch.nn.Identity)
    assert not isinstance(ResidualBlock(32, 64, 2).shortcut, torch.nn.Identity)
    assert not isinstance(ResidualBlock(32, 64, 1).shortcut, torch.nn.Identity)

def test_no_conv_bias_and_gelu():
    m = make_student("small")
    assert all(c.bias is None for c in m.modules() if isinstance(c, torch.nn.Conv2d))
    assert any(isinstance(x, torch.nn.GELU) for x in m.modules())
    assert not any(isinstance(x, torch.nn.MaxPool2d) for x in m.modules())


def _same(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)

def test_deterministic_build():
    assert _same(build_initialized_student("small", 0), build_initialized_student("small", 0))
    assert not _same(build_initialized_student("small", 0), build_initialized_student("small", 1))

def test_saved_init_matches_build(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "INITS_DIR", tmp_path)
    m = build_initialized_student("small", 0)
    torch.save(m.state_dict(), init_path("small", 0))
    assert _same(load_student_from_init("small", 0), m)

def test_missing_init_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "INITS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        load_student_from_init("large", 7)

def test_fresh_bn_stats():
    for mod in build_initialized_student("small", 0).modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            assert torch.all(mod.running_mean == 0) and torch.all(mod.running_var == 1) and mod.num_batches_tracked == 0
