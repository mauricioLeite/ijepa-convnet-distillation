import inspect

import numpy as np
import pytest

from dataset.splits import (build_splits, labeled_subset, load_splits, make_stratified_subset,
                            rbf_cap_indices, unlabeled_indices)


def test_splits_disjoint_and_sized():
    s, _ = load_splits()
    assert len(s["train"]) == 18360 and len(s["val"]) == 3240 and len(s["test"]) == 5400
    assert not (set(s["train"]) & set(s["val"])) and not (set(s["train"]) & set(s["test"])) and not (set(s["val"]) & set(s["test"]))


def test_labeled_subsets_relative_and_sized():
    for frac, n in [(0.01, 183), (0.10, 1836), (0.50, 9180), (1.00, 18360)]:
        for draw in range(3):
            idx = labeled_subset(frac, draw)
            assert idx.min() >= 0 and idx.max() < 18360 and len(np.unique(idx)) == len(idx)
            assert abs(len(idx) - n) <= 10
    assert np.array_equal(labeled_subset(1.0, 0), labeled_subset(1.0, 2))

def test_stratified_subset_is_sorted_and_deterministic():
    y = np.arange(1000) % 10
    a, b = make_stratified_subset(y, 300, seed=0), make_stratified_subset(y, 300, seed=0)
    assert np.array_equal(a, b) and np.all(np.diff(a) > 0) and np.all(np.bincount(y[a]) == 30)

def test_unlabeled_indices():
    assert len(unlabeled_indices(1.0)) == 18360
    half = unlabeled_indices(0.5)
    assert len(half) == 9180 and len(np.unique(half)) == 9180 and half.max() < 18360
    with pytest.raises(ValueError):
        unlabeled_indices(0.3)

def test_rbf_cap():
    cap = rbf_cap_indices()
    assert len(cap) == 10000 and len(np.unique(cap)) == 10000 and cap.max() < 18360

def test_build_splits_never_overwrites(tmp_path):
    out = tmp_path / "splits.npz"; out.write_bytes(b"x")
    assert "overwrite" not in inspect.signature(build_splits).parameters
    with pytest.raises(FileExistsError):
        build_splits(out=out)
    assert out.read_bytes() == b"x"
