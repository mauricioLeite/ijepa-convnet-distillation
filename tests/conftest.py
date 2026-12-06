import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from protocol import IMAGENET_MEAN, IMAGENET_STD

ROOT = Path(__file__).resolve().parents[1]

MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


@pytest.fixture
def tiny_images():
    """Eight random 96x96 images (seed 0) normalized with ImageNet statistics."""
    g = torch.Generator().manual_seed(0)
    x = torch.rand(8, 3, 96, 96, generator=g)
    return (x - MEAN) / STD


@pytest.fixture
def tiny_labels():
    """Eight int64 labels with values 0 through 3 repeated."""
    return torch.arange(8) % 4


@pytest.fixture(scope="session")
def device():
    return "cuda"


def pytest_runtest_setup(item):
    if item.get_closest_marker("gpu") and not torch.cuda.is_available():
        pytest.skip("Requires CUDA")


@pytest.fixture
def run_script(tmp_path_factory):
    """Run `scripts/<name>.py` in a subprocess with isolated temporary results/ and features/ directories."""
    out = tmp_path_factory.mktemp("outputs")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"),
           "MO433_RESULTS_DIR": str(out / "results"), "MO433_FEATURES_DIR": str(out / "features")}

    def run(name, *args):
        return subprocess.run([sys.executable, str(ROOT / "scripts" / f"{name}.py"), *map(str, args)],
                              cwd=ROOT, env=env, capture_output=True, text=True)

    run.results_dir = out / "results"
    return run
