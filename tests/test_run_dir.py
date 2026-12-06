import json, pytest
from training.config import TrainArgs
from training import run_dir as R

def _args(tmp_path, **kw):
    return TrainArgs(method="vicreg", size="small", seed=0, out_root=str(tmp_path), **kw)

def test_create_run_writes_immutable_config(tmp_path):
    a = _args(tmp_path)
    d = R.create_run(a, stamp="20261101T120000Z")
    assert d.name == "vicreg_small_u100_s0_lr1e-03_e50__20261101T120000Z"
    assert json.loads((d / "config.json").read_text())["run_id"] == d.name and R.load_config(d) == a
    assert json.loads((d / "run.json").read_text())["attempts"] == []
    with pytest.raises(FileExistsError):
        R.create_run(a, stamp="20261101T120000Z")

def test_metrics_append_only_and_last_attempt_wins(tmp_path):
    d = R.create_run(_args(tmp_path))
    R.append_metrics(d, dict(attempt=1, epoch=1, step=71, loss=1.0, lr=1e-3, time_s=2.0))
    R.append_metrics(d, dict(attempt=1, epoch=2, step=142, loss=0.9, lr=1e-3, time_s=2.0))
    R.append_metrics(d, dict(attempt=2, epoch=2, step=142, loss=0.8, lr=1e-3, time_s=2.0, knn_val=0.3))
    raw = (d / "metrics.csv").read_text().splitlines()
    assert raw[0].split(",") == R.METRICS_COLUMNS and len(raw) == 4
    m = R.read_metrics(d)
    assert m.epoch.tolist() == [1, 2] and m.loss.tolist() == [1.0, 0.8] and m.attempt.tolist() == [1, 2]

def test_attempts_recorded(tmp_path):
    d = R.create_run(_args(tmp_path))
    n = R.start_attempt(d, start_epoch=1); R.finish_attempt(d, n, "failed", "boom")
    m = R.start_attempt(d, start_epoch=2); R.finish_attempt(d, m, "finished")
    run = json.loads((d / "run.json").read_text())
    assert (n, m) == (1, 2) and [x["status"] for x in run["attempts"]] == ["failed", "finished"]
    assert run["status"] == "finished" and run["attempts"][1]["start_epoch"] == 2 and "git" in run["attempts"][0]

def test_final_written_once_and_resumable_checks(tmp_path):
    d = R.create_run(_args(tmp_path))
    R.check_resumable(d)  # A new run without last.pt can start from epoch 1.
    with pytest.raises(FileNotFoundError):
        R.check_resumable(tmp_path / "not_a_run")  # Missing config.json.
    R.save_last(d, {"epoch": 1}); R.save_last(d, {"epoch": 2})
    assert R.load_last(d)["epoch"] == 2
    R.check_resumable(d)
    R.save_final(d, {"backbone": {}})
    assert R.is_finished(d)
    with pytest.raises(FileExistsError):
        R.save_final(d, {"backbone": {}})
    with pytest.raises(RuntimeError):
        R.check_resumable(d)

def test_find_runs_matches_identical_config(tmp_path):
    a = _args(tmp_path)
    d1 = R.create_run(a, stamp="20261101T120000Z")
    R.create_run(_args(tmp_path, lr=5e-4), stamp="20261101T120000Z")
    R.create_run(_args(tmp_path, num_workers=2), stamp="20261101T130000Z")
    assert R.find_runs(a) == [d1]

def test_metrics_rejects_unknown_column_and_attempt_validation(tmp_path):
    d = R.create_run(_args(tmp_path))
    with pytest.raises(ValueError):
        R.append_metrics(d, dict(epoch=1, bogus=1))
    assert not (d / "metrics.csv").exists()
    n = R.start_attempt(d, start_epoch=1)
    with pytest.raises(ValueError):
        R.finish_attempt(d, n, "done")
    with pytest.raises(ValueError):
        R.finish_attempt(d, n + 1, "failed")

def test_append_metrics_refuses_header_drift_and_torn_line(tmp_path):
    d = R.create_run(_args(tmp_path))
    path = d / "metrics.csv"
    path.write_bytes(b"epoch,loss\n1,0.5\n")
    before = path.read_bytes()
    with pytest.raises(ValueError):
        R.append_metrics(d, dict(attempt=1, epoch=2))
    assert path.read_bytes() == before

    good = ",".join(R.METRICS_COLUMNS) + "\n" + "1,2026,1,71,1.0,0.001,2.0,,,,"
    path.write_bytes(good.encode())  # Omit the trailing newline to simulate an interrupted write.
    before = path.read_bytes()
    with pytest.raises(ValueError):
        R.append_metrics(d, dict(attempt=1, epoch=2))
    assert path.read_bytes() == before

def test_find_runs_ignores_out_root_spelling(tmp_path):
    a = _args(tmp_path)
    d = R.create_run(a, stamp="20261101T120000Z")
    same = _args(tmp_path)
    same.out_root = str(tmp_path) + "/"
    assert [p.name for p in R.find_runs(same)] == [d.name]

def test_failed_before_first_checkpoint_is_resumable(tmp_path):
    d = R.create_run(_args(tmp_path))
    n = R.start_attempt(d, start_epoch=1)
    R.finish_attempt(d, n, "failed", "boom")
    assert not (d / "last.pt").exists()
    R.check_resumable(d)

def test_start_attempt_refuses_finished_run(tmp_path):
    d = R.create_run(_args(tmp_path))
    n = R.start_attempt(d, start_epoch=1); R.finish_attempt(d, n, "finished")
    R.save_final(d, {"backbone": {}})
    before = (d / "run.json").read_bytes()
    with pytest.raises(RuntimeError):
        R.start_attempt(d, start_epoch=2)
    assert (d / "run.json").read_bytes() == before

def test_run_logger_does_not_mix_runs_with_same_name(tmp_path):
    dirs = [tmp_path / r / "same_run_id" for r in ("a", "b")]
    for d in dirs:
        d.mkdir(parents=True)
    for d, msg in zip(dirs, ("run-A-message", "run-B-message")):
        R.run_logger(d).info(msg)
    for h in R.run_logger(dirs[0]).handlers + R.run_logger(dirs[1]).handlers:
        h.flush()
    ta, tb = [(d / "train.log").read_text() for d in dirs]
    assert "run-A-message" in ta and "run-B-message" not in ta
    assert "run-B-message" in tb and "run-A-message" not in tb


def test_append_metrics_fsyncs_each_row(tmp_path, monkeypatch):
    d = R.create_run(TrainArgs(method="vicreg", size="small", seed=0, out_root=str(tmp_path)))
    synced = []
    monkeypatch.setattr(R.os, "fsync", lambda fd: synced.append(fd))
    R.append_metrics(d, dict(attempt=1, epoch=1, step=1, loss=1.0, lr=1e-3, time_s=1.0))
    assert len(synced) == 1
