from lightly.transforms import VICRegTransform, VICRegViewTransform
from torchvision import transforms as T

from protocol import IMAGENET_MEAN, IMAGENET_STD, STUDENT_SIZE, VICREG_KWARGS


def train_transform_standalone_student():
    """Linha B: duas views por imagem, para a loss do VICReg."""
    return VICRegTransform(**VICREG_KWARGS)


def train_transform_for_distillation():
    """Linha C: uma única view com a mesma augmentation de B, compartilhada entre aluno e professor."""
    return VICRegViewTransform(**VICREG_KWARGS)


def eval_transform():
    """Determinística, usada em toda extração de features, de todos os encoders."""
    return T.Compose([
        T.Resize(STUDENT_SIZE),
        T.CenterCrop(STUDENT_SIZE),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
