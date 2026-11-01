import pytest, torch
from dataset.loaders import non_supervised_loader
from dataset.transforms import train_transform_for_distillation

@pytest.mark.data
def test_unlabeled_loader_half_without_labels():
    dl = non_supervised_loader(train_transform_for_distillation(), batch_size=8, num_workers=1, unlabeled_frac=0.5)
    assert len(dl.dataset) == 9180 and not dl.persistent_workers
    batch = next(iter(dl))
    assert isinstance(batch, torch.Tensor) and batch.shape == (8, 3, 96, 96)

@pytest.mark.data
def test_steps_per_epoch():
    t = train_transform_for_distillation()
    assert len(non_supervised_loader(t, num_workers=1)) == 71
    assert len(non_supervised_loader(t, num_workers=1, unlabeled_frac=0.5)) == 35
