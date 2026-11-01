import pytest
import provenance
from dataclasses import asdict
import protocol as P
from training.config import TrainArgs, run_name, run_id

def test_defaults_come_from_protocol():
    a = TrainArgs(method="vicreg", size="small", seed=0)
    assert (a.epochs, a.batch_size, a.lr, a.weight_decay, a.warmup_epochs, a.diag_every, a.num_workers) == \
           (P.EPOCHS, P.BATCH_SIZE, P.LR, P.WEIGHT_DECAY, P.WARMUP_EPOCHS, P.DIAG_EVERY, P.NUM_WORKERS)
    assert set(asdict(a)) == {"method", "size", "seed", "unlabeled_frac", "lr", "epochs", "batch_size", "weight_decay",
                              "warmup_epochs", "diag_every", "tag", "num_workers", "out_root"}

def test_run_name_has_lr_and_epochs():
    assert run_name(TrainArgs(method="vicreg", size="small", seed=0)) == "vicreg_small_u100_s0_lr1e-03_e50"
    b = TrainArgs(method="distill", size="large", seed=1, unlabeled_frac=0.5, epochs=20, tag="pilot")
    assert run_name(b) == "distill_large_u50_s1_lr1e-03_e20_pilot"

def test_lr_or_epochs_change_run_id():
    base = dict(method="vicreg", size="small", seed=0)
    ids = {run_id(TrainArgs(**base), "S"), run_id(TrainArgs(**base, lr=5e-4), "S"), run_id(TrainArgs(**base, epochs=20), "S")}
    assert len(ids) == 3
    assert run_id(TrainArgs(**base), "20261101T120000Z") == "vicreg_small_u100_s0_lr1e-03_e50__20261101T120000Z"

def test_invalid_values_rejected():
    for kw in ({"method": "simclr"}, {"size": "medium"}, {"unlabeled_frac": 0.3}):
        with pytest.raises(ValueError):
            TrainArgs(**{"method": "vicreg", "size": "small", "seed": 0, **kw})

def test_tag_validated():
    base = dict(method="vicreg", size="small", seed=0)
    for bad in ("x[1]", "a/b", "a b", "a_b"):
        with pytest.raises(ValueError):
            TrainArgs(**base, tag=bad)
    for ok in ("", "pilot", "A-1"):
        assert TrainArgs(**base, tag=ok).tag == ok

def test_out_root_default_evaluated_at_instantiation(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "RESULTS_DIR", tmp_path)
    a = TrainArgs(method="vicreg", size="small", seed=0)
    assert a.out_root == str(tmp_path / "runs")


@pytest.mark.parametrize("kw", [
    {"epochs": 0}, {"batch_size": 0}, {"diag_every": 0}, {"num_workers": 0}, {"num_workers": -1},
    {"lr": 0.0}, {"lr": -1e-3}, {"weight_decay": -1.0},
    {"warmup_epochs": -1}, {"epochs": 3, "warmup_epochs": 4},
])
def test_numeric_fields_validated(kw):
    with pytest.raises(ValueError):
        TrainArgs(method="vicreg", size="small", seed=0, **kw)


def test_numeric_boundaries_accepted():
    a = TrainArgs(method="vicreg", size="small", seed=0, epochs=3, warmup_epochs=3, weight_decay=0.0, num_workers=1)
    b = TrainArgs(method="vicreg", size="small", seed=0, epochs=1, warmup_epochs=0, diag_every=1, batch_size=1)
    assert a.warmup_epochs == 3 and b.warmup_epochs == 0
