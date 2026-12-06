from dataset.transforms import eval_transform
from torchvision.datasets import EuroSAT
from dataset.splits import load_splits, unlabeled_indices
from torch.utils.data import Dataset, DataLoader, Subset
import torch
from typing import Literal


SPLITS = Literal['train', 'val', 'test']

class Unlabeled(Dataset):
    """Wrap the EuroSAT dataset to return images without their labels."""
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        return self.base[idx][0]


def non_supervised_loader(transform, batch_size:int=256, seed:int=0, num_workers:int=4, unlabeled_frac:float=1.0):
    """
    Create a DataLoader for unlabeled EuroSAT training images.

    Args:
        transform: Transformations to apply to the images.
        batch_size (int): Number of images per batch.
        seed (int): Random seed for reproducibility.
        num_workers (int): Number of workers for parallel loading.
        unlabeled_frac (float): 1.0 uses the full training split. 0.5 uses the fixed unlabeled50 subset.

    Returns:
        DataLoader: A data loader for unlabeled EuroSAT images.
    """
    if num_workers == 0:
        raise ValueError("Use num_workers=1 or higher for reproducible worker seeding.")

    splits, _ = load_splits()  # Use the training split and discard the labeled subsets.
    base = EuroSAT(root="data", download=True, transform=transform)
    train_abs = splits['train'][unlabeled_indices(unlabeled_frac)]  # Map training-relative indices to absolute indices.
    dataset = Unlabeled(Subset(base, train_abs))
    return DataLoader(
        # VICReg computes variance and covariance within each batch.
        dataset=dataset, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=False,  # Resuming restores the generator and requires fresh workers each epoch.
        generator=torch.Generator().manual_seed(seed)
    )


def supervised_loader(split: SPLITS, batch_size:int=256, num_workers:int=4):
    """
    Create a DataLoader for labeled EuroSAT images.

    Args:
        split (SPLITS): Dataset split to load ('train', 'val', or 'test').
        batch_size (int): Number of images per batch.
        num_workers (int): Number of workers for parallel loading.

    Returns:
        DataLoader: A data loader for labeled EuroSAT images.
    """
    splits, _ = load_splits()
    if num_workers == 0:
        raise ValueError("Use num_workers=1 or higher for reproducible worker seeding.")

    base = EuroSAT(root="data", download=True, transform=eval_transform())
    dataset = Subset(base, splits[split])
    return DataLoader(
        dataset=dataset, batch_size=batch_size, shuffle=False, drop_last=False,
        num_workers=num_workers, pin_memory=True
    )
