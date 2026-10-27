from lightly.transforms import VICRegTransform, VICRegViewTransform
from torchvision import transforms as T

STUDENT_SIZE = 96  # Upsampling da resolução nativa do EuroSAT (64x64)

# Uma única fonte de hiperparâmetros para B e C: o roteiro exige a mesma augmentation nas duas linhas.
# Defaults do VICReg, exceto:
#   - input_size=96 e min_scale=0.15: imagens pequenas, recortes de 8% ficariam sem conteúdo (Seção 4.3);
#   - flip vertical e rotações de 90°: imagens de satélite não têm orientação canônica.
VICREG_KWARGS = dict(
    input_size=STUDENT_SIZE,
    min_scale=0.15,
    sigmas=(0.1, 2.0),  # explícito: o default do ViewTransform (0.2) difere do do VICRegTransform (0.1)
    vf_prob=0.5,
    hf_prob=0.5,
    rr_prob=0.5,
)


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
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
