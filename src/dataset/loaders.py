from dataset.transforms import eval_transform
from torchvision.datasets import EuroSAT
from dataset.splits import load_splits, unlabeled_indices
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


def non_supervised_loader(transform, batch_size:int=256, seed:int=0, num_workers:int=4, unlabeled_frac:float=1.0):
    """
    Cria um DataLoader para o conjunto de dados EuroSAT sem rótulos (não supervisionado).

    Args:
        transform: Transformações a serem aplicadas às imagens.
        batch_size (int): Tamanho do batch.
        seed (int): Semente para reprodutibilidade.
        num_workers (int): Número de workers para carregamento paralelo.
        unlabeled_frac (float): 1.0 usa todo o split de treino; 0.5 usa o subconjunto fixo unlabeled50.

    Returns:
        DataLoader: Um DataLoader para o conjunto de dados EuroSAT sem rótulos.
    """
    if num_workers == 0:
        raise ValueError("num_workers não pode ser 0 para que a seed funcione corretamente. Use num_workers=1 ou mais.")

    splits, _ = load_splits() # Subsets rotulados não são usados; só o split de treino
    base = EuroSAT(root="data", download=True, transform=transform)
    train_abs = splits['train'][unlabeled_indices(unlabeled_frac)] # índices relativos ao treino -> absolutos
    dataset = Unlabeled(Subset(base, train_abs))
    return DataLoader(
        dataset=dataset, batch_size=batch_size, shuffle=True, drop_last=True, # drop_last é útil pois VICReg calcula variância e covariância dentro do batch
        num_workers=num_workers, pin_memory=True,
        persistent_workers=False, # a retomada restaura o gerador e precisa de workers novos a cada época
        generator=torch.Generator().manual_seed(seed)
    )


def supervised_loader(split: SPLITS, batch_size:int=256, num_workers:int=4):
    """
    Cria um DataLoader para o conjunto de dados EuroSAT com rótulos (supervisionado).

    Args:
        split (SPLITS): O split do conjunto de dados a ser carregado ('train', 'val' ou 'test').
        batch_size (int): Tamanho do batch.
        num_workers (int): Número de workers para carregamento paralelo.

    Returns:
        DataLoader: Um DataLoader para o conjunto de dados EuroSAT com rótulos.
    """
    splits, _ = load_splits()
    if num_workers == 0:
        raise ValueError("num_workers não pode ser 0 para que a seed funcione corretamente. Use num_workers=1 ou mais.")

    base = EuroSAT(root="data", download=True, transform=eval_transform())
    dataset = Subset(base, splits[split])
    return DataLoader(
        dataset=dataset, batch_size=batch_size, shuffle=False, drop_last=False,
        num_workers=num_workers, pin_memory=True
    )