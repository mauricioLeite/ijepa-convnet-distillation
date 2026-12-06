"""Check run_all.sh dry-run output and command exit codes using a Python stub."""
import fcntl
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_all.sh"
HEADER = "encoder_id,kind,size,seed,unlabeled_frac"
MANIFEST = [
    HEADER,
    "random_small_0,random,small,0,",
    "teacher_imagenet,teacher,,,",
    "vicreg_small_u100_s0_lr1e-03_e50__20261101T000000Z,vicreg,small,0,1.0",
    "distill_large_u50_s1_lr1e-03_e50__20261101T000000Z,distill,large,1,0.5",
]


def run_all(tmp_path, *args, python_stub=None):
    env = {**os.environ, "MO433_RESULTS_DIR": str(tmp_path / "results")}
    if python_stub is not None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        (bin_dir / "python").write_text(python_stub)
        (bin_dir / "python").chmod(0o755)
        env["PATH"] = f"{bin_dir}:{env['PATH']}"
    return subprocess.run(["bash", str(SCRIPT), *map(str, args)], cwd=ROOT, env=env, capture_output=True, text=True)


def write_manifest(tmp_path, lines=MANIFEST):
    path = tmp_path / "campaign.csv"
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.parametrize("stage, frac", [("u50", "0.5"), ("u100", "1.0")])
def test_dry_run_training_lists_ten_commands(tmp_path, stage, frac):
    r = run_all(tmp_path, "--stage", stage, "--lr", "1e-3", "--epochs", "50", "--dry-run")
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert len(lines) == 10
    assert len({*lines}) == 10
    for method in ("vicreg", "distill"):
        for size, seeds in (("small", (0, 1, 2)), ("large", (0, 1))):
            for seed in seeds:
                expected = (f"python scripts/train.py --method {method} --size {size} --seed {seed} "
                            f"--unlabeled-frac {frac} --lr 1e-3 --epochs 50")
                assert expected in lines
    assert not (tmp_path / "results").exists()  # Dry-run creates no outputs.


def test_training_stage_requires_lr_and_epochs(tmp_path):
    r = run_all(tmp_path, "--stage", "u50", "--dry-run")
    assert r.returncode == 2 and "--lr" in r.stderr


@pytest.mark.parametrize("stage", ["extract", "probes", "diagnose"])
def test_dry_run_manifest_stages(tmp_path, stage):
    campaign = write_manifest(tmp_path)
    r = run_all(tmp_path, "--stage", stage, "--campaign", campaign, "--dry-run")
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert len(lines) == 4
    if stage == "extract":
        assert lines[0] == "python scripts/extract.py --kind random --size small --seed 0 --splits train val test"
        assert lines[1] == "python scripts/extract.py --kind teacher --splits train val test"
        runs = tmp_path / "results" / "runs"
        for line, row in zip(lines[2:], MANIFEST[3:]):
            encoder_id = row.split(",")[0]
            assert line == f"python scripts/extract.py --run {runs}/{encoder_id} --splits train val test"
    elif stage == "probes":
        assert lines[1] == ("python scripts/probe.py run --encoder-id teacher_imagenet --split test "
                            "--svm-params artifacts/svm_params.json")
    else:
        assert lines[1] == "python scripts/diagnose.py --encoder-id teacher_imagenet --split test"


def test_dry_run_probes_uses_given_svm_params(tmp_path):
    campaign = write_manifest(tmp_path)
    svm = tmp_path / "repro" / "svm params.json"
    r = run_all(tmp_path, "--stage", "probes", "--campaign", campaign, "--svm-params", svm, "--dry-run")
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert len(lines) == 4 and all(line.endswith(f"--svm-params {svm}") for line in lines)
    assert "artifacts/svm_params.json" not in r.stdout


def test_non_integer_seed_stops_before_any_command(tmp_path):
    campaign = write_manifest(tmp_path, [HEADER, "random_small_0,random,small,0.0,"])
    r = run_all(tmp_path, "--stage", "extract", "--campaign", campaign, "--dry-run")
    assert r.returncode == 1 and "seed" in r.stderr and r.stdout == ""


@pytest.mark.parametrize("header", [HEADER + ",run_dir", "encoder_id,kind,size,seed"])
def test_unexpected_header_is_an_error(tmp_path, header):
    campaign = write_manifest(tmp_path, [header, "x,random,small,0,"])
    r = run_all(tmp_path, "--stage", "probes", "--campaign", campaign, "--dry-run")
    assert r.returncode == 1 and "header" in r.stderr and "expected:" in r.stderr and r.stdout == ""


# Stub Python: teacher extraction returns 3, and small distillation seed 2 returns 1.
STUB = """#!/usr/bin/env bash
echo "stub: $*"
case "$*" in
    *"--kind teacher"*) exit 3 ;;
    *"--method distill --size small --seed 2"*) exit 1 ;;
esac
"""


def test_exit_3_skips_and_other_codes_stop(tmp_path):
    campaign = write_manifest(tmp_path)
    r = run_all(tmp_path, "--stage", "extract", "--campaign", campaign, python_stub=STUB)
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("skipped (already exists)") == 1
    assert "(skipped: 1)" in r.stdout
    assert r.stdout.count("stub:") == 4
    log, = (tmp_path / "results").glob("run_all_*.log")
    assert "skipped (already exists)" in log.read_text()

    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    r = run_all(tmp2, "--stage", "u100", "--lr", "1e-3", "--epochs", "50", python_stub=STUB)
    assert r.returncode == 1
    assert r.stdout.count("stub:") == 8  # Five VICReg runs and small distillation seeds 0 through 2. Seed 2 fails.
    assert "interrupted" in r.stdout and "resume.py" in r.stdout  # Logging routes stderr into stdout.
    log, = (tmp2 / "results").glob("run_all_*.log")
    assert "--method distill --size small --seed 2" in log.read_text()


# Stub Python that returns 1 when extracting teacher features.
FAIL_STUB = """#!/usr/bin/env bash
echo "stub: $*"
case "$*" in
    *"--kind teacher"*|*"--method vicreg --size small --seed 1"*) exit 1 ;;
esac
"""


def test_manifest_stage_failure_names_command_and_stage_without_resume_hint(tmp_path):
    campaign = write_manifest(tmp_path)
    r = run_all(tmp_path, "--stage", "extract", "--campaign", campaign, python_stub=FAIL_STUB)
    assert r.returncode == 1
    assert ("error: 'python scripts/extract.py --kind teacher --splits train val test' exited with code 1; "
            "stage 'extract' interrupted.") in r.stdout
    assert "resume" not in r.stdout


def test_training_stage_failure_names_command_and_gives_resume_hint(tmp_path):
    r = run_all(tmp_path, "--stage", "u50", "--lr", "1e-3", "--epochs", "50", python_stub=FAIL_STUB)
    assert r.returncode == 1
    assert ("error: 'python scripts/train.py --method vicreg --size small --seed 1 --unlabeled-frac 0.5 "
            "--lr 1e-3 --epochs 50' exited with code 1; stage 'u50' interrupted.") in r.stdout
    assert "resume.py" in r.stdout and f"{tmp_path / 'results'}/runs" in r.stdout
    assert r.stdout.count("stub:") == 2


def test_last_row_without_trailing_newline_is_not_dropped(tmp_path):
    campaign = tmp_path / "campaign.csv"
    campaign.write_text("\n".join(MANIFEST))  # No trailing newline.
    r = run_all(tmp_path, "--stage", "probes", "--campaign", campaign, "--dry-run")
    assert r.returncode == 0, r.stderr
    assert len(r.stdout.splitlines()) == 4
    assert MANIFEST[-1].split(",")[0] in r.stdout.splitlines()[-1]


@pytest.mark.parametrize("bad_row", ["x,banana,small,0,", "", ",random,small,0,"])
def test_bad_row_stops_before_any_command(tmp_path, bad_row):
    campaign = write_manifest(tmp_path, [*MANIFEST, bad_row])
    r = run_all(tmp_path, "--stage", "extract", "--campaign", campaign, python_stub=STUB)
    assert r.returncode == 1 and "stub:" not in r.stdout
    assert "error" in r.stderr or "error" in r.stdout


def test_held_lock_refuses_second_run_but_not_dry_run(tmp_path):
    (tmp_path / "results").mkdir()
    with open(tmp_path / "results" / "run_all.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        r = run_all(tmp_path, "--stage", "u50", "--lr", "1e-3", "--epochs", "50", python_stub=STUB)
        assert r.returncode == 1 and "another run_all is in progress" in r.stderr
        assert "stub:" not in r.stdout
        r = run_all(tmp_path, "--stage", "u50", "--lr", "1e-3", "--epochs", "50", "--dry-run")
        assert r.returncode == 0 and len(r.stdout.splitlines()) == 10
