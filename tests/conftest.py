import pytest
import torch

from protocol import IMAGENET_MEAN, IMAGENET_STD

MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


@pytest.fixture
def tiny_images():
    """8 imagens 96x96 aleatorias (seed 0), normalizadas com media/desvio do ImageNet."""
    g = torch.Generator().manual_seed(0)
    x = torch.rand(8, 3, 96, 96, generator=g)
    return (x - MEAN) / STD


@pytest.fixture
def tiny_labels():
    """Rotulos int64 [8] com valores 0..3 repetidos."""
    return torch.arange(8) % 4


@pytest.fixture(scope="session")
def device():
    return "cuda"


def pytest_runtest_setup(item):
    if item.get_closest_marker("gpu") and not torch.cuda.is_available():
        pytest.skip("exige CUDA")
