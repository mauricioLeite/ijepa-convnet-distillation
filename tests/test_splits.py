from dataset.splits import load_splits

def test_splits_disjoint_and_sized():
    s, _ = load_splits()
    assert len(s["train"]) == 18360 and len(s["val"]) == 3240 and len(s["test"]) == 5400
    assert not (set(s["train"]) & set(s["val"])) and not (set(s["train"]) & set(s["test"])) and not (set(s["val"]) & set(s["test"]))
