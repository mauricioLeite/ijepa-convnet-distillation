import hashlib, json, logging, os, re, subprocess, sys, pytest
from pathlib import Path
import provenance as V

def test_write_new_refuses_existing(tmp_path):
    p = tmp_path / "a" / "x.txt"
    V.write_new(p, "um")
    with pytest.raises(FileExistsError):
        V.write_new(p, "dois")
    assert p.read_text() == "um" and [f.name for f in p.parent.iterdir()] == ["x.txt"]

def test_write_json_atomic_replaces(tmp_path):
    p = tmp_path / "run.json"
    V.write_json_atomic(p, {"a": 1}); V.write_json_atomic(p, {"a": 2})
    assert json.loads(p.read_text()) == {"a": 2} and len(list(tmp_path.iterdir())) == 1

def test_supersede_moves_and_keeps_content(tmp_path):
    d = tmp_path / "feat"; d.mkdir(); (d / "val.npz").write_bytes(b"x")
    new = V.supersede(d)
    assert not d.exists() and new.parent == tmp_path / "_superseded" and (new / "val.npz").read_bytes() == b"x"

def test_tracked_logs_ok_and_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "EXECUTIONS_LOG", tmp_path / "execucoes.jsonl")
    with V.tracked("t", ["--a"]) as rec:
        rec["outputs"].append("out.txt")
    with pytest.raises(RuntimeError):
        with V.tracked("t", []):
            raise RuntimeError("boom")
    lines = [json.loads(l) for l in (tmp_path / "execucoes.jsonl").read_text().splitlines()]
    assert [l["status"] for l in lines] == ["ok", "failed"] and lines[0]["outputs"] == ["out.txt"] and "boom" in lines[1]["error"]
    assert {"command", "argv", "started_at", "finished_at", "git"} <= set(lines[0])

def test_tracked_records_skipped_on_exit_3(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "EXECUTIONS_LOG", tmp_path / "execucoes.jsonl")
    for code in (3, 0, 2):
        with pytest.raises(SystemExit) as e:
            with V.tracked("t", []):
                raise SystemExit(code)
        assert e.value.code == code
    lines = [json.loads(l) for l in (tmp_path / "execucoes.jsonl").read_text().splitlines()]
    assert [l["status"] for l in lines] == ["skipped", "ok", "failed"] and lines[0]["error"] is None

def test_stamp_hash_and_git_never_fail(tmp_path, monkeypatch):
    assert re.fullmatch(r"\d{8}T\d{6}Z", V.utc_stamp())
    f = tmp_path / "b.bin"; f.write_bytes(b"abc")
    assert V.sha256_file(f) == hashlib.sha256(b"abc").hexdigest()
    monkeypatch.chdir(tmp_path)
    assert set(V.git_state()) == {"commit", "dirty"}

def _roots(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MO433_")}
    env.update(extra, PYTHONPATH=str(Path(V.__file__).parent))
    code = "import provenance as V; print(V.RESULTS_DIR, V.FEATURES_DIR, V.EXECUTIONS_LOG)"
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.split()

def test_output_roots_from_env(tmp_path):
    assert _roots() == ["results", "features", str(Path("results") / "execucoes.jsonl")]
    r, f = tmp_path / "r", tmp_path / "f"
    assert _roots(MO433_RESULTS_DIR=str(r), MO433_FEATURES_DIR=str(f)) == [str(r), str(f), str(r / "execucoes.jsonl")]

def test_logger_appends_to_file(tmp_path):
    log = V.get_logger("teste", tmp_path / "train.log")
    log.info("primeira"); log.info("segunda")
    for h in log.handlers: h.flush()
    text = (tmp_path / "train.log").read_text()
    assert "primeira" in text and "segunda" in text and log.level <= logging.INFO

def test_logger_does_not_propagate():
    assert V.get_logger("teste-propagate").propagate is False


def test_git_dirty_only_counts_code_paths(tmp_path, monkeypatch):
    env = dict(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.chdir(tmp_path)
    git = lambda *args: subprocess.run(["git", *args], check=True, capture_output=True)
    git("init", "-q"); (tmp_path / "src").mkdir(); (tmp_path / "src" / "a.py").write_text("x = 1\n")
    git("add", "."); git("commit", "-qm", "init")
    assert V.git_state()["dirty"] is False
    (tmp_path / "docs").mkdir(); (tmp_path / "docs" / "nota.md").write_text("edição durante a campanha\n")
    assert V.git_state()["dirty"] is False  # docs/ não marca o run como sujo
    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    assert V.git_state()["dirty"] is True
