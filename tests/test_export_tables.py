import csv
import json
from pathlib import Path

import pytest

import evaluation.latex_tables as lt

ROOT = Path(__file__).resolve().parents[1]
KINDS = ("random", "vicreg", "distill")


# ----------------------------------------------------------------------------- synthetic inputs

def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _acc(kind, size, unl, seed, frac, probe, draw=0):
    base = {"random": 0.50, "vicreg": 0.70, "distill": 0.75, "teacher": 0.80}[kind]
    return (base + 0.02 * (size == "large") + 0.01 * (unl == "1.0") + 0.003 * int(seed or 0)
            + 0.03 * lt.FRACS.index(frac) + 0.01 * lt.PROBES.index(probe) + 0.002 * draw)


def _seeds(size):
    return ("0", "1", "2") if size == "small" else ("0", "1")


def _write_run(runs, run_id, method, size, seed, unl, lr, epochs_s, attempts, knn_last, tag=None, epochs=2):
    """attempts holds (started_at, finished_at or None, first epoch); one epoch per minute from the start."""
    d = runs / run_id
    d.mkdir(parents=True)
    cfg = dict(method=method, size=size, seed=seed, unlabeled_frac=unl, lr=lr, epochs=epochs, tag=tag)
    (d / "config.json").write_text(json.dumps({"run_id": run_id, "config": cfg}))
    (d / "run.json").write_text(json.dumps({"run_id": run_id, "status": "finished", "attempts": [
        {"attempt": i + 1, "started_at": s, "finished_at": f, "start_epoch": e} for i, (s, f, e) in enumerate(attempts)]}))
    rows = []
    for i, (start, _, first) in enumerate(attempts):
        last = attempts[i + 1][2] - 1 if i + 1 < len(attempts) else epochs
        for ep in range(first, last + 1):
            ts = start[:-3] + f"{int(start[-3:-1]) + ep - first + 1:02d}Z"  # One additional second per epoch.
            rows.append(dict(attempt=i + 1, timestamp=ts, epoch=ep, step=10 * ep, loss=0.1, lr=lr,
                             time_s=epochs_s / epochs, knn_val=knn_last if ep == epochs else ""))
    _write_csv(d / "metrics.csv", rows)
    return d


@pytest.fixture
def inputs(tmp_path):
    """Build minimal aggregation CSVs, benchmark, manifest, and runs with all fields used by the tables."""
    tables, runs = tmp_path / "tables", tmp_path / "runs"
    tables.mkdir()
    encs = [("random", s, "", sd) for s in ("small", "large") for sd in _seeds(s)]
    encs += [(k, s, u, sd) for k in ("vicreg", "distill") for s in ("small", "large") for u in ("0.5", "1.0")
             for sd in _seeds(s)]
    encs += [("teacher", "", "", "")]
    eid = lambda k, s, u, sd: f"{k}_{s}_{u}_{sd}"
    per_run, by_seed, diag, main, gap = [], [], [], [], []
    for i, (k, s, u, sd) in enumerate(encs):
        for f in lt.FRACS:
            for p in lt.PROBES:
                for dr in range(3):
                    per_run.append(dict(encoder_id=eid(k, s, u, sd), kind=k, size=s, seed=sd, unlabeled_frac=u,
                                        label_frac=f, draw=dr, probe=p, acc=_acc(k, s, u, sd, f, p, dr)))
                by_seed.append(dict(kind=k, size=s, unlabeled_frac=u, seed=sd, label_frac=f, probe=p,
                                    acc=_acc(k, s, u, sd, f, p, 1)))
        diag.append(dict(encoder_id=eid(k, s, u, sd), kind=k, size=s, seed=sd, unlabeled_frac=u,
                         knn=0.5 + 0.01 * i, dim_std=0.01 + 0.001 * i, nmi=0.3 + 0.007 * (i % 5), ari=0.2 + 0.01 * i))
    for k, s, u in lt.ENCODERS:
        for f in lt.FRACS:
            for p in lt.PROBES:
                vals = [_acc(k, s, u, sd, f, p, 1) for sd in (_seeds(s) if k != "teacher" else ("",))]
                main.append(dict(kind=k, size=s, unlabeled_frac=u, label_frac=f, probe=p,
                                 mean=sum(vals) / len(vals), std="" if k == "teacher" else 0.003,
                                 values=";".join(f"{v:.6f}" for v in vals),
                                 draw_std_mean="" if f == "1.0" else 0.002))
    for s in ("small", "large"):
        for u in ("0.5", "1.0"):
            for f in lt.FRACS:
                for p in lt.PROBES:
                    gap.append(dict(size=s, unlabeled_frac=u, label_frac=f, probe=p, gap_mean=0.05, gap_std=0.002,
                                    values="0.049;0.051"))
    for name, rows in (("main", main), ("gap", gap), ("by_seed", by_seed), ("per_run", per_run),
                       ("diagnostics_test", diag)):
        _write_csv(tables / f"{name}.csv", rows)

    bench = {"args": {}, "env": {}}
    for key, params in (("random_small", 1_226_400), ("random_large", 4_898_112), ("teacher", 630_762_240)):
        bench[key] = dict(params=params, num_features=256, flops=1.148e9, ms_per_batch=26.2, images_per_s=9788.0,
                          peak_mem_mb=755.0)
    bench_path = tmp_path / "bench.json"
    bench_path.write_text(json.dumps(bench))

    # Campaign: one seed per cell, 4 x 903.6 s = 1.004 h of epochs for C, and 60 s per B run.
    camp = []
    for k in ("vicreg", "distill"):
        for s in ("small", "large"):
            for u in (0.5, 1.0):
                rid = f"{k}_{s}_u{int(100 * u)}_s0__X"
                _write_run(runs, rid, k, s, 0, u, 2e-3, 903.6 if k == "distill" else 60.0,
                           [("20260101T000000Z", "20260101T001510Z" if k == "distill" else "20260101T000110Z", 1)],
                           knn_last=0.9)
                camp.append(dict(encoder_id=rid, kind=k, size=s, seed=0, unlabeled_frac=u))
    camp.append(dict(encoder_id="teacher", kind="teacher", size="", seed="", unlabeled_frac=""))
    campaign = tmp_path / "campaign.csv"
    _write_csv(campaign, camp)
    # The mean of B and C is higher at 1e-3 (0.85) than at 2e-3 (0.84).
    for k, lr, knn in (("vicreg", 1e-3, 0.80), ("vicreg", 2e-3, 0.82), ("distill", 1e-3, 0.90),
                       ("distill", 2e-3, 0.86)):
        _write_run(runs, f"{k}_grid_{lr:g}", k, "small", 0, 1.0, lr, 1807.2 if k == "distill" else 60.0,
                   [("20260102T000000Z", "20260102T003020Z" if k == "distill" else "20260102T000100Z", 1)],
                   knn_last=knn, tag="grid")
    _write_run(runs, "vicreg_repro", "vicreg", "small", 0, 1.0, 2e-3, 99999.0,
               [("20260103T000000Z", "20260103T010000Z", 1)], knn_last=0.5, tag="repro")
    return tables, bench_path, campaign, runs


def _build(tables, bench_path, campaign, runs):
    return lt.build(lt.load_tables(tables), json.loads(bench_path.read_text()), *lt.load_runs(campaign, runs))


def _body(text):
    lines = text.splitlines()
    return lines[lines.index(r"\midrule") + 1:lines.index(r"\bottomrule")]


# ----------------------------------------------------------------------------- run_cost

def test_run_cost_counts_interrupted_attempt_until_its_last_epoch(tmp_path):
    d = _write_run(tmp_path, "r", "distill", "small", 1, 1.0, 2e-3, 40.0,
                   [("20260101T000000Z", None, 1), ("20260101T000100Z", "20260101T000130Z", 3)],
                   knn_last=0.9, epochs=4)
    cost = lt.run_cost(d)
    # Attempt 1 saved epochs 1–2 at 00:00:01 and 00:00:02 (2 s). Attempt 2 took 30 s.
    assert cost["wall_s"] == 32.0 and cost["interrupted"] == [(1, 2, 2.0)]
    assert cost["epochs_s"] == pytest.approx(40.0)


def test_run_cost_rejects_unfinished_or_incomplete_runs(tmp_path):
    d = _write_run(tmp_path, "r", "vicreg", "small", 0, 1.0, 2e-3, 10.0,
                   [("20260101T000000Z", "20260101T000010Z", 1)], knn_last=0.9)
    rows = list(csv.DictReader(open(d / "metrics.csv")))
    _write_csv(d / "metrics.csv", rows[:1] * 2)  # Write epoch 1 twice and omit epoch 2.
    with pytest.raises(ValueError, match="epochs"):
        lt.run_cost(d)
    info = json.loads((d / "run.json").read_text())
    info["status"] = "running"
    (d / "run.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="status"):
        lt.run_cost(d)


def test_load_runs_checks_manifest_against_config_and_skips_other_tags(inputs):
    tables, bench, campaign, runs = inputs
    camp, tagged = lt.load_runs(campaign, runs)
    assert len(camp) == 8 and sorted(r["run_id"] for r in tagged) == sorted(
        f"{k}_grid_{lr:g}" for k in ("vicreg", "distill") for lr in (1e-3, 2e-3))
    rows = list(csv.DictReader(open(campaign)))
    rows[0]["size"] = "large" if rows[0]["size"] == "small" else "small"
    _write_csv(campaign, rows)
    with pytest.raises(ValueError, match="manifest"):
        lt.load_runs(campaign, runs)


# ----------------------------------------------------------------------------- tables

def test_build_writes_every_table_with_origin_header(inputs):
    texts, notes = _build(*inputs)
    assert set(texts) == set(lt.TABLE_NAMES)
    for text in texts.values():
        lines = text.splitlines()
        assert lines[0] == lt.HEADER and lines[1].startswith(r"\begin{tabular}") and lines[-1] == r"\end{tabular}"
    assert any(n.startswith("== training cost") for n in notes)


def test_traincost_total_is_sum_of_displayed_rows(inputs):
    texts, notes = _build(*inputs)
    body = _body(texts["traincost"])
    # C has two 1.004 h components, displayed as 1.00 each with a displayed total of 2.00 (2.008 in numbers.txt).
    assert body[:3] == [r"C: u50 and u100 runs & 4 & 1.01 & 1.00 \\", r"C: 20-epoch learning-rate grid & 2 & 1.01 & 1.00 \\",
                        r"C: total & 6 & 2.02 & 2.00 \\"]
    assert body[3] == r"\addlinespace[2pt]" and body[6].startswith(r"B: total & 6 & ")
    assert "C total (exact): 6 runs, wall clock 2.022 h, epochs only 2.008 h" in notes


def test_lrgrid_bolds_best_mean_and_reads_last_epoch(inputs):
    body = _body(_build(*inputs)[0]["lrgrid"])
    assert body == [r"{\boldmath$1\times10^{-3}$} & 80.00 & 90.00 & \textbf{85.00} \\",
                    r"$2\times10^{-3}$ & 82.00 & 86.00 & 84.00 \\"]


def test_lrgrid_rejects_incomplete_grid(inputs):
    tables, bench, campaign, runs = inputs
    (runs / "distill_grid_0.002" / "config.json").unlink()
    with pytest.raises(ValueError, match="learning-rate grid"):
        _build(tables, bench, campaign, runs)


def test_worth_uses_mean_epoch_time_of_campaign_runs(inputs):
    body = _body(_build(*inputs)[0]["worth"])
    dh = (903.6 - 60.0) / 3600
    assert body[1].startswith(f"small & {dh:.2f} & 1\\% & 5.00")


# ----------------------------------------------------------------------------- script

def test_script_writes_stamped_folder(inputs, run_script):
    tables, bench, campaign, runs = inputs
    assert run_script("export_tables", "--help").returncode == 0
    r = run_script("export_tables", "--tables", tables, "--benchmark", bench, "--campaign", campaign, "--runs", runs)
    assert r.returncode == 0, r.stderr
    out = Path(r.stdout.strip())
    assert out.parent == run_script.results_dir / "latex"
    assert sorted(p.name for p in out.iterdir()) == sorted([f"{n}.tex" for n in lt.TABLE_NAMES] + ["numbers.txt"])
    rec = json.loads((run_script.results_dir / "executions.jsonl").read_text().splitlines()[-1])
    assert rec["command"] == "export_tables" and rec["status"] == "ok" and len(rec["outputs"]) == len(lt.TABLE_NAMES) + 1


def test_script_fails_without_writing_on_missing_input(inputs, run_script):
    tables, bench, campaign, runs = inputs
    (tables / "gap.csv").unlink()
    r = run_script("export_tables", "--tables", tables, "--benchmark", bench, "--campaign", campaign, "--runs", runs)
    assert r.returncode == 1 and "gap.csv" in r.stderr
    assert not (run_script.results_dir / "latex").exists()


def test_script_error_names_missing_file(inputs, run_script, tmp_path):
    tables, bench, campaign, runs = inputs
    missing = tmp_path / "missing.json"
    r = run_script("export_tables", "--tables", tables, "--benchmark", missing, "--campaign", campaign, "--runs", runs)
    assert r.returncode == 1 and str(missing) in r.stderr
    assert "FileNotFoundError(" not in r.stderr
    assert not (run_script.results_dir / "latex").exists()


# ----------------------------------------------------------------------------- campaign inputs

# The report tables use the original campaign outputs from plan 09. The CSVs
# are tracked, and the benchmark, manifest, and runs are in the campaign's local checkout.
REF_TABLES = ROOT / "results" / "tables" / "20261122T200321Z"
REF_BENCH = ROOT / "results" / "benchmark" / "inference_20261101T183518Z.json"
REF_CAMPAIGN = ROOT / "artifacts" / "campaign.csv"
REF_RUNS = ROOT / "results" / "runs"


@pytest.mark.skipif(not (REF_TABLES.is_dir() and REF_BENCH.is_file() and REF_CAMPAIGN.is_file()
                         and REF_RUNS.is_dir()),
                    reason="requires the CSVs, benchmark, manifest, and runs from the original campaign")
def test_versioned_inputs_reproduce_report_cost_tables():
    texts, notes = _build(REF_TABLES, REF_BENCH, REF_CAMPAIGN, REF_RUNS)
    assert _body(texts["lrgrid"]) == [
        r"$5\times10^{-4}$ & 85.71 & 89.97 & 87.84 \\",
        r"$1\times10^{-3}$ & 87.28 & 90.93 & 89.10 \\",
        r"{\boldmath$2\times10^{-3}$} & 88.15 & 91.79 & \textbf{89.97} \\",
        r"$4\times10^{-3}$ & 84.78 & 92.31 & 88.55 \\"]
    assert _body(texts["traincost"]) == [
        r"C: u50 and u100 runs & 10 & 19.39 & 19.31 \\",
        r"C: 20-epoch learning-rate grid & 4 & 4.10 & 4.09 \\",
        r"C: total & 14 & 23.49 & 23.40 \\",
        r"\addlinespace[2pt]",
        r"B: u50 and u100 runs & 10 & 1.92 & 1.83 \\",
        r"B: 20-epoch learning-rate grid & 4 & 0.28 & 0.27 \\",
        r"B: total & 14 & 2.20 & 2.10 \\"]
    assert any("interrupted attempt 1 of distill_small_u100_s1" in n and "2213 s" in n for n in notes)
    worth = _body(texts["worth"])
    assert worth[1] == (r"small & 2.38 & 1\% & 2.10\,$\pm$\,0.13 & 0.88\,$\pm$\,0.05 & 1.75 & 196.0 & 13.9 & 29.4 \\")
