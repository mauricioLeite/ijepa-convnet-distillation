from dataset.transforms import train_transform_standalone_student, train_transform_for_distillation, eval_transform
from torchvision.datasets import EuroSAT
from dataset.splits import load_splits
from torch.utils.data import Dataset, DataLoader, Subset
import torch
from typing import Literal


SPLITS = Literal['train', 'val', 'test']

class Unlabeled(Dataset):
    """
    Classe para criar um conjunto de dados não supervisionado a partir do EuroSAT, i.e, descartando os rótulos.
    """
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        return self.base[idx][0]  # Retorna apenas a imagem, descartando o rótulo


def non_supervised_loader(transform, batch_size:int=256, seed:int=0, num_workers:int=4):
    """
    Cria um DataLoader para o conjunto de dados EuroSAT sem rótulos (não supervisionado).

    Args:
        transform: Transformações a serem aplicadas às imagens.
        batch_size (int): Tamanho do batch.
        seed (int): Semente para reprodutibilidade.
        num_workers (int): Número de workers para carregamento paralelo.

    Returns:
        DataLoader: Um DataLoader para o conjunto de dados EuroSAT sem rótulos.
    """
    splits, _ = load_splits() # Subsets não utilizados, apenas as definições de splits de treinamento e validação
    base = EuroSAT(root="data", download=True, transform=transform)
    dataset = Unlabeled(Subset(base, splits['train']))
    return DataLoader(
        dataset=dataset, batch_size=batch_size, shuffle=True, drop_last=True, # drop_last é útil pois VICReg calcula variância e covariância dentro do batch
        num_workers=num_workers, pin_memory=True, persistent_workers=num_workers>0,
        generator=torch.Generator().manual_seed(seed)
    )