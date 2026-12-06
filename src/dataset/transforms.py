from lightly.transforms import VICRegTransform, VICRegViewTransform
from torchvision import transforms as T

from protocol import IMAGENET_MEAN, IMAGENET_STD, STUDENT_SIZE, VICREG_KWARGS


def train_transform_standalone_student():
    """Produce two views per image for the VICReg loss in condition B."""
    return VICRegTransform(**VICREG_KWARGS)


def train_transform_for_distillation():
    """Produce one view shared by student and teacher in condition C, using the augmentations from B."""
    return VICRegViewTransform(**VICREG_KWARGS)


def eval_transform():
    """Return the deterministic transform used for feature extraction from every encoder."""
    return T.Compose([
        T.Resize(STUDENT_SIZE),
        T.CenterCrop(STUDENT_SIZE),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
