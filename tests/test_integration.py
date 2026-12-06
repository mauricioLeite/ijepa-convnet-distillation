import pytest, torch
from training.run_dir import read_metrics

pytestmark = [pytest.mark.gpu, pytest.mark.data, pytest.mark.slow]

@pytest.mark.parametrize("method", ["vicreg", "distill"])
def test_one_epoch_run_and_refusals(method, tmp_path, run_script):
    args = ["--method", method, "--size", "small", "--seed", "0", "--epochs", "1", "--diag-every", "1", "--warmup-epochs", "1",
            "--num-workers", "2", "--tag", "it", "--out-root", tmp_path]
    r = run_script("train", *args)
    assert r.returncode == 0, r.stderr
    (d,) = list(tmp_path.iterdir())
    assert {p.name for p in d.iterdir()} >= {"config.json", "run.json", "train.log", "metrics.csv", "last.pt", "final.pt", "tb"}
    m = read_metrics(d)
    assert len(m) == 1 and m.knn_val.notna().all() and m.ari_val.notna().all()
    final = torch.load(d / "final.pt", map_location="cpu")
    init = torch.load("artifacts/inits/init_small_0.pt", map_location="cpu")
    assert final["backbone"].keys() == init.keys() and not all(torch.equal(final["backbone"][k], init[k]) for k in init)
    assert run_script("train", *args).returncode == 3
    # The implementation uses exit code 3 for finished runs. The original plan specified 1.
    assert run_script("resume", d).returncode == 3
