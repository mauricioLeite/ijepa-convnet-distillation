import re
import protocol as P
from dataset import splits, transforms

def test_teacher_revision_is_pinned_sha():
    assert re.fullmatch(r"[0-9a-f]{40}", P.TEACHER_REVISION) and P.TEACHER_NORM in ("imagenet", "half")

def test_sizes_and_seeds():
    assert tuple(2 * w for w in P.SIZES["small"]) == P.SIZES["large"]
    assert set(P.SEEDS) == set(P.SIZES) and P.SEEDS["small"] == (0, 1, 2) and P.SEEDS["large"] == (0, 1)

def test_moved_code_uses_protocol():
    assert transforms.VICREG_KWARGS is P.VICREG_KWARGS and transforms.STUDENT_SIZE == P.STUDENT_SIZE == 96
    assert splits.FRACS is P.FRACS and splits.N_DRAWS == P.N_DRAWS == 3
    norm = transforms.eval_transform().transforms[-1]
    assert tuple(norm.mean) == P.IMAGENET_MEAN and tuple(norm.std) == P.IMAGENET_STD
