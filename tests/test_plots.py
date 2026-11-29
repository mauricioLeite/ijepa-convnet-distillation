import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

import protocol as P
from evaluation.plots import (ZOOM_YLIM, load_tsne_coords, plot_ablation_grid, plot_gap_vs_params,
                              plot_label_efficiency, plot_label_efficiency_grid, plot_tsne_panel, tsne_coords_bytes,
                              tsne_encoder_ids)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _main(kinds=("random", "vicreg", "distill", "teacher"), size="small"):
    rows = []
    for kind in kinds:
        for frac in P.FRACS:
            rows.append(dict(kind=kind, size=None if kind == "teacher" else size,
                             unlabeled_frac=1.0 if kind in ("vicreg", "distill") else np.nan,
                             label_frac=frac, probe="linear", mean=0.5 + frac / 4, std=0.01, n_seeds=3))
    return pd.DataFrame(rows)


def _gap(sizes=("small", "large"), fracs_u=(0.5, 1.0)):
    rows = [dict(size=s, unlabeled_frac=u, label_frac=f, probe="linear", gap_mean=0.02 * f + 0.01, gap_std=0.005, n_seeds=3)
            for s in sizes for u in fracs_u for f in P.FRACS]
    return pd.DataFrame(rows)


def test_label_efficiency_has_one_axes():
    fig = plot_label_efficiency(_main(), "small")
    assert isinstance(fig, Figure) and len(fig.axes) == 1


def test_label_efficiency_with_only_random_and_teacher():
    fig = plot_label_efficiency(_main(kinds=("random", "teacher")), "large")   # B/C ausentes, e random não tem size large
    assert isinstance(fig, Figure) and len(fig.axes) == 1


def test_gap_vs_params_has_one_axes():
    fig = plot_gap_vs_params(_gap())
    assert isinstance(fig, Figure) and len(fig.axes) == 1


def test_gap_vs_params_single_cell():
    fig = plot_gap_vs_params(_gap(("small",), (1.0,)).assign(gap_std=np.nan))
    assert isinstance(fig, Figure) and len(fig.axes) == 1


def test_ablation_grid_has_one_axes_and_annotations():
    fig = plot_ablation_grid(_gap())
    assert isinstance(fig, Figure) and len(fig.axes) == 1
    assert len(fig.axes[0].texts) == 4


def test_ablation_grid_single_cell_leaves_others_empty():
    fig = plot_ablation_grid(_gap(("small",), (1.0,)))
    assert isinstance(fig, Figure) and len(fig.axes[0].texts) == 1


def test_ablation_grid_omits_plus_minus_when_std_is_nan():
    fig = plot_ablation_grid(_gap(("small",), (1.0,)).assign(gap_std=np.nan))
    (text,) = fig.axes[0].texts
    assert "±" not in text.get_text() and text.get_text() == "+3.00"   # 0.02 * 1.0 + 0.01, em pp
    assert "±" in plot_ablation_grid(_gap(("small",), (1.0,))).axes[0].texts[0].get_text()


def test_label_efficiency_with_nan_std_has_no_error_bars():
    fig = plot_label_efficiency(_main().assign(std=np.nan), "small")
    assert isinstance(fig, Figure) and len(fig.axes[0].containers) == 4
    assert not any(c.has_yerr for c in fig.axes[0].containers)


# --- dados desenhados (sentinelas; o resto é isca) ---

def _plotted(ax):
    """{rótulo da legenda: y dos pontos} de cada linha desenhada com `errorbar`."""
    handles, names = ax.get_legend_handles_labels()
    return {n: list(h.lines[0].get_ydata()) for h, n in zip(handles, names)}


def test_label_efficiency_plots_linear_u100_per_size_and_teacher_in_both():
    target = {"small": 0.8, "large": 0.7}
    rows = []
    for kind, size, u in [("random", "small", np.nan), ("random", "large", np.nan),
                          *[(k, s, u) for k in ("vicreg", "distill") for s in target for u in (0.5, 1.0)],
                          ("teacher", None, np.nan)]:
        for f in P.FRACS:
            for p in P.PROBES:
                hit = p == "linear" and u != 0.5
                mean = (0.9 if kind == "teacher" else target[size]) if hit else 0.1
                rows.append(dict(kind=kind, size=size, unlabeled_frac=u, label_frac=f, probe=p,
                                 mean=mean, std=np.nan, n_seeds=1))
    main = pd.DataFrame(rows)
    for size, v in target.items():
        got = _plotted(plot_label_efficiency(main, size).axes[0])              # eixo em %, tabela em fração
        assert got == {"A (random init)": pytest.approx([100 * v] * 4), "B (VICReg)": pytest.approx([100 * v] * 4),
                       "C (distilled)": pytest.approx([100 * v] * 4), "D (teacher)": pytest.approx([90] * 4)}


def _decoy_gap(grid_value):
    """gap com todas as sondas, frações e condições; `grid_value(u, size)` vale só em linear, label_frac 1.0."""
    rows = []
    for s in ("small", "large"):
        for u in (0.5, 1.0):
            for f in P.FRACS:
                for p in P.PROBES:
                    hit = p == "linear" and f == 1.0
                    rows.append(dict(size=s, unlabeled_frac=u, label_frac=f, probe=p, n_seeds=3, gap_std=0.001,
                                     gap_mean=grid_value(u, s) if hit else -0.5))
    return pd.DataFrame(rows)


def test_gap_vs_params_plots_linear_u100_with_param_counts():
    gap = _decoy_gap(lambda u, s: 0.05)
    gap.loc[(gap.probe == "linear") & (gap.unlabeled_frac == 1.0), "gap_mean"] = 0.05   # todas as frações
    ax = plot_gap_vs_params(gap).axes[0]
    handles, names = ax.get_legend_handles_labels()
    assert len(names) == len(P.FRACS)
    for h in handles:
        assert list(h.lines[0].get_ydata()) == pytest.approx([5, 5])               # pontos percentuais
        assert list(h.lines[0].get_xdata()) == [1_226_400, 4_898_112]


def test_ablation_grid_places_each_condition_in_its_cell():
    value = {(0.5, "small"): .01, (1.0, "small"): .02, (0.5, "large"): .03, (1.0, "large"): .04}
    ax = plot_ablation_grid(_decoy_gap(lambda u, s: value[u, s])).axes[0]
    assert {t.get_position(): t.get_text()[:5] for t in ax.texts} == {
        (0, 0): "+1.00", (0, 1): "+2.00", (1, 0): "+3.00", (1, 1): "+4.00"}       # (x = size, y = u), em pp
    expected = [[100 * value[u, s] for s in ("small", "large")] for u in (0.5, 1.0)]  # linhas = u, colunas = size
    assert np.allclose(ax.images[0].get_array(), expected)                            # a cor bate com a anotação


def test_tsne_encoder_ids_ignores_decoys_and_fails_on_missing_kind():
    rows = [("random_small_s0", "random", "small", 0, np.nan), ("random_small_s1", "random", "small", 1, np.nan),
            ("random_large_s0", "random", "large", 0, np.nan), ("teacher_imagenet", "teacher", None, None, np.nan)]
    for kind in ("vicreg", "distill"):
        rows += [(f"{kind}_{s}_u{int(u * 100)}_s{seed}", kind, s, seed, u)
                 for s, seed, u in [("small", 0, 0.5), ("small", 1, 1.0), ("large", 0, 1.0), ("small", 0, 1.0)]]
    camp = pd.DataFrame(rows, columns=["encoder_id", "kind", "size", "seed", "unlabeled_frac"]).astype({"seed": "Int64"})
    assert tsne_encoder_ids(camp) == {"random": "random_small_s0", "vicreg": "vicreg_small_u100_s0",
                                      "distill": "distill_small_u100_s0", "teacher": "teacher_imagenet"}
    with pytest.raises(ValueError, match="distill"):
        tsne_encoder_ids(camp[camp.kind != "distill"])


def test_tsne_panel_has_four_axes():
    rng = np.random.default_rng(0)
    emb = {k: rng.normal(size=(30, 2)) for k in ("random", "vicreg", "distill", "teacher")}
    lab = {k: np.arange(30) % 10 for k in emb}
    fig = plot_tsne_panel(emb, lab)
    assert isinstance(fig, Figure) and len(fig.axes) == 4
    assert [t.get_text() for t in fig.legends[0].get_texts()] == [
        "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
        "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]   # índice -> classe, ordem do EuroSAT


def test_gap_and_error_bars_are_drawn_in_percentage_points():
    ax = plot_gap_vs_params(_gap(("small",), (1.0,))).axes[0]
    for container, frac in zip(ax.containers, P.FRACS):
        assert container.lines[0].get_ydata() == pytest.approx([100 * (0.02 * frac + 0.01)])
        (low, high), = (seg[:, 1] for seg in container.lines[2][0].get_segments())
        assert high - low == pytest.approx(2 * 100 * 0.005)             # ± gap_std, em pp


# --- scripts/plot.py por subprocesso, com tabelas e features sintéticas em pastas temporárias ---

def _snapshot(root):
    return sorted(str(p) for p in root.rglob("*")) if root.exists() else None


def test_plot_script_writes_six_pngs_only_under_temp_roots(tmp_path, run_script, monkeypatch):
    import evaluation.features as F
    from dataset.splits import load_splits
    from training.config import TrainArgs
    from training.run_dir import create_run, save_final

    real = Path(__file__).resolve().parents[1]
    before = {d: _snapshot(real / d) for d in ("results", "features", "artifacts")}
    monkeypatch.setattr(F, "FEATURES_ROOT", run_script.results_dir.parent / "features")

    # manifesto: A, B, C (pequeno, seed 0, 100%) e D; B e C são runs concluídos
    runs = run_script.results_dir / "runs"
    ids = {}
    for method in ("vicreg", "distill"):
        d = create_run(TrainArgs(method=method, size="small", seed=0, out_root=str(runs)))
        save_final(d, {"backbone": {}})
        ids[method] = d.name
    rows = [dict(encoder_id="random_small_s0", kind="random", size="small", seed=0, unlabeled_frac=np.nan),
            dict(encoder_id=ids["vicreg"], kind="vicreg", size="small", seed=0, unlabeled_frac=1.0),
            dict(encoder_id=ids["distill"], kind="distill", size="small", seed=0, unlabeled_frac=1.0),
            dict(encoder_id="teacher_imagenet", kind="teacher", size=None, seed=pd.NA, unlabeled_frac=np.nan)]
    campaign = tmp_path / "campaign.csv"
    pd.DataFrame(rows).astype({"seed": "Int64"}).to_csv(campaign, index=False)

    # features sintéticas (índices reais dos splits, exigidos por load_features)
    rng = np.random.default_rng(0)
    splits = load_splits()[0]
    identities = {"random_small_s0": F.expected_identity("random", size="small", seed=0),
                  "teacher_imagenet": F.expected_identity("teacher", teacher_norm="imagenet"),
                  ids["vicreg"]: F.expected_identity("vicreg", run_dir=runs / ids["vicreg"]),
                  ids["distill"]: F.expected_identity("distill", run_dir=runs / ids["distill"])}
    for encoder, identity in identities.items():
        for split in ("train", "test"):
            idx = splits[split]
            labels = np.arange(len(idx)) % 10
            feats = 3 * np.eye(10)[labels] + rng.normal(size=(len(idx), 10))
            F.save_features(encoder, split, feats, labels, idx, identity)

    tables = tmp_path / "tables"
    tables.mkdir()
    _main().to_csv(tables / "main.csv", index=False)
    _gap().to_csv(tables / "gap.csv", index=False)
    pd.DataFrame(rows)[["encoder_id"]].to_csv(tables / "diagnostics_test.csv", index=False)

    r = run_script("plot", "--tables", tables, "--campaign", campaign)
    assert r.returncode == 0, r.stderr
    (out,) = (run_script.results_dir / "figures").iterdir()
    names = CSV_PNGS + ["tsne_panel.png"]
    assert sorted(p.name for p in out.iterdir()) == sorted(names + ["tsne_coords.npz"])
    assert all((out / n).stat().st_size > 0 for n in names)
    emb, lab, enc, params = load_tsne_coords(out / "tsne_coords.npz")
    assert enc == {"random": "random_small_s0", "vicreg": ids["vicreg"], "distill": ids["distill"],
                   "teacher": "teacher_imagenet"}
    assert params["perplexity"] == 30 and params["random_state"] == 0 and params["pca_components"]["teacher"] == 10
    assert all(emb[k].shape == (len(splits["test"]), 2) and lab[k].shape == (len(splits["test"]),) for k in enc)

    # redesenhado das coordenadas gravadas: as 6 PNGs saem idênticas byte a byte
    r = run_script("plot", "--tables", tables, "--campaign", campaign, "--tsne-coords", out / "tsne_coords.npz")
    assert r.returncode == 0, r.stderr
    (again,) = set((run_script.results_dir / "figures").iterdir()) - {out}
    assert sorted(p.name for p in again.iterdir()) == sorted(names)
    assert all((again / n).read_bytes() == (out / n).read_bytes() for n in names)
    assert {d: _snapshot(real / d) for d in before} == before


CSV_PNGS = ["label_efficiency.png", "label_efficiency_small.png", "label_efficiency_large.png", "gap_vs_params.png",
            "ablation_grid.png"]
SMALL_IDS = {"random": "random_small_s0", "vicreg": "vicreg_small_u100_s0_x", "distill": "distill_small_u100_s0_x",
             "teacher": "teacher_imagenet"}


def _small_inputs(tmp_path):
    """Tabelas e manifesto dos quatro painéis, sem runs nem features."""
    rows = [dict(encoder_id=SMALL_IDS["random"], kind="random", size="small", seed=0, unlabeled_frac=np.nan),
            dict(encoder_id=SMALL_IDS["vicreg"], kind="vicreg", size="small", seed=0, unlabeled_frac=1.0),
            dict(encoder_id=SMALL_IDS["distill"], kind="distill", size="small", seed=0, unlabeled_frac=1.0),
            dict(encoder_id=SMALL_IDS["teacher"], kind="teacher", size=None, seed=pd.NA, unlabeled_frac=np.nan)]
    campaign = tmp_path / "campaign.csv"
    pd.DataFrame(rows).astype({"seed": "Int64"}).to_csv(campaign, index=False)
    tables = tmp_path / "tables"
    tables.mkdir()
    _main().to_csv(tables / "main.csv", index=False)
    _gap().to_csv(tables / "gap.csv", index=False)
    pd.DataFrame(rows)[["encoder_id"]].to_csv(tables / "diagnostics_test.csv", index=False)
    return tables, campaign


def _small_coords(path, ids=SMALL_IDS):
    emb, lab = _emb()
    emb = {k: v.astype(np.float32) for k, v in emb.items()}
    path.write_bytes(tsne_coords_bytes(emb, lab, ids, {"perplexity": 30, "random_state": 0}))
    return emb, lab


def test_tsne_coords_round_trip_keeps_values_dtypes_and_meta(tmp_path):
    emb, lab = _small_coords(tmp_path / "c.npz")
    got_emb, got_lab, ids, params = load_tsne_coords(tmp_path / "c.npz")
    assert ids == SMALL_IDS and params == {"perplexity": 30, "random_state": 0}
    for k in emb:
        assert got_emb[k].dtype == emb[k].dtype and np.array_equal(got_emb[k], emb[k])
        assert got_lab[k].dtype == lab[k].dtype and np.array_equal(got_lab[k], lab[k])


def test_load_tsne_coords_rejects_file_without_a_panel(tmp_path):
    np.savez(tmp_path / "c.npz", coords_random=np.zeros((3, 2)), labels_random=np.zeros(3))
    with pytest.raises(ValueError, match="coords_vicreg"):
        load_tsne_coords(tmp_path / "c.npz")


def test_plot_script_draws_tsne_from_coords_without_features(tmp_path, run_script):
    tables, campaign = _small_inputs(tmp_path)
    emb, lab = _small_coords(tmp_path / "tsne_coords.npz")
    r = run_script("plot", "--tables", tables, "--campaign", campaign, "--tsne-coords", tmp_path / "tsne_coords.npz")
    assert r.returncode == 0, r.stderr
    (out,) = (run_script.results_dir / "figures").iterdir()
    assert sorted(p.name for p in out.iterdir()) == sorted(CSV_PNGS + ["tsne_panel.png"])   # sem recálculo, sem npz
    expected = io.BytesIO()
    plot_tsne_panel(emb, lab).savefig(expected, format="png", dpi=300)                     # o mesmo desenho do script
    assert (out / "tsne_panel.png").read_bytes() == expected.getvalue()


def test_plot_script_without_features_writes_csv_figures_and_warns(tmp_path, run_script):
    tables, campaign = _small_inputs(tmp_path)
    r = run_script("plot", "--tables", tables, "--campaign", campaign)
    assert r.returncode == 0, r.stderr
    assert "t-SNE pulado" in r.stderr and "--tsne-coords" in r.stderr
    (out,) = (run_script.results_dir / "figures").iterdir()
    assert sorted(p.name for p in out.iterdir()) == sorted(CSV_PNGS)
    log = json.loads((run_script.results_dir / "execucoes.jsonl").read_text().splitlines()[-1])
    assert log["status"] == "ok" and sorted(Path(p).name for p in log["outputs"]) == sorted(CSV_PNGS)


def test_plot_script_refuses_coords_of_other_encoders(tmp_path, run_script):
    tables, campaign = _small_inputs(tmp_path)
    _small_coords(tmp_path / "tsne_coords.npz", ids={**SMALL_IDS, "distill": "distill_small_u100_s0_outro"})
    r = run_script("plot", "--tables", tables, "--campaign", campaign, "--tsne-coords", tmp_path / "tsne_coords.npz")
    assert r.returncode == 1 and "erro:" in r.stderr and "distill_small_u100_s0_outro" in r.stderr
    assert not (run_script.results_dir / "figures").exists()


def test_plot_script_fails_when_a_tsne_encoder_is_missing_from_manifest(tmp_path, run_script):
    campaign = tmp_path / "campaign.csv"
    pd.DataFrame([dict(encoder_id="teacher_imagenet", kind="teacher", size=None, seed=pd.NA, unlabeled_frac=np.nan)]
                 ).astype({"seed": "Int64"}).to_csv(campaign, index=False)
    tables = tmp_path / "tables"
    tables.mkdir()
    _main().to_csv(tables / "main.csv", index=False)
    _gap().to_csv(tables / "gap.csv", index=False)
    (tables / "diagnostics_test.csv").write_text("encoder_id\nteacher_imagenet\n")
    r = run_script("plot", "--tables", tables, "--campaign", campaign)
    assert r.returncode == 1 and "erro:" in r.stderr and "random" in r.stderr
    assert not (run_script.results_dir / "figures").exists()


def test_plot_script_refuses_tables_from_another_campaign(tmp_path, run_script):
    campaign = tmp_path / "campaign.csv"
    pd.DataFrame([dict(encoder_id="teacher_imagenet", kind="teacher", size=None, seed=pd.NA, unlabeled_frac=np.nan)]
                 ).astype({"seed": "Int64"}).to_csv(campaign, index=False)
    tables = tmp_path / "tables"
    tables.mkdir()
    _main().to_csv(tables / "main.csv", index=False)
    _gap().to_csv(tables / "gap.csv", index=False)
    (tables / "diagnostics_test.csv").write_text("encoder_id\nteacher_imagenet\nrandom_small_s0\n")  # encoder a mais
    r = run_script("plot", "--tables", tables, "--campaign", campaign)
    assert r.returncode == 1 and "erro:" in r.stderr and "random_small_s0" in r.stderr
    assert not (run_script.results_dir / "figures").exists()


def test_plot_script_refuses_tables_missing_a_campaign_encoder(tmp_path, run_script):
    campaign = tmp_path / "campaign.csv"
    pd.DataFrame([dict(encoder_id=e, kind=k, size=None, seed=pd.NA, unlabeled_frac=np.nan)
                  for e, k in [("teacher_imagenet", "teacher"), ("random_small_s0", "random")]]
                 ).astype({"seed": "Int64"}).to_csv(campaign, index=False)
    tables = tmp_path / "tables"
    tables.mkdir()
    _main().to_csv(tables / "main.csv", index=False)
    _gap().to_csv(tables / "gap.csv", index=False)
    (tables / "diagnostics_test.csv").write_text("encoder_id\nteacher_imagenet\n")  # falta random_small_s0
    r = run_script("plot", "--tables", tables, "--campaign", campaign)
    assert r.returncode == 1 and "erro:" in r.stderr and "random_small_s0" in r.stderr
    assert not (run_script.results_dir / "figures").exists()


def test_plot_script_refuses_tables_that_are_not_from_the_test_split(tmp_path, run_script):
    tables = tmp_path / "tables"
    tables.mkdir()
    _main().to_csv(tables / "main.csv", index=False)
    _gap().to_csv(tables / "gap.csv", index=False)
    (tables / "diagnostics_val.csv").write_text("encoder_id\n")
    r = run_script("plot", "--tables", tables, "--campaign", tmp_path / "campaign.csv")
    assert r.returncode == 1 and "erro:" in r.stderr and "diagnostics_test.csv" in r.stderr
    assert not (run_script.results_dir / "figures").exists()


# --- legibilidade (título, cor do rótulo, notação dos parâmetros, condição u100) ---

def test_ablation_grid_text_contrasts_with_cell():
    value = {(0.5, "small"): .04, (1.0, "small"): .002, (0.5, "large"): -.04, (1.0, "large"): .01}
    ax = plot_ablation_grid(_decoy_gap(lambda u, s: value[u, s])).axes[0]
    color = {t.get_position(): t.get_color() for t in ax.texts}
    assert color[(0, 0)] == "white"     # azul-escuro (extremo da escala)
    assert color[(1, 0)] == "white"     # vermelho-escuro
    assert color[(0, 1)] == "black"     # quase branco (perto de zero)


def test_ablation_grid_title_fits_in_figure():
    fig = plot_ablation_grid(_gap())
    fig.canvas.draw()
    box = fig.axes[0].title.get_window_extent()
    assert box.x0 >= 0 and box.x1 <= fig.bbox.width


def test_param_counts_use_megas_without_thousands_comma():
    grid = [t.get_text() for t in plot_ablation_grid(_gap()).axes[0].get_xticklabels()]
    gap = [t.get_text() for t in plot_gap_vs_params(_gap()).axes[0].get_xticklabels()]
    assert grid == ["small (1.23 M)", "large (4.90 M)"] and gap == ["1.23 M", "4.90 M"]


def test_label_efficiency_title_states_u100_condition():
    title = plot_label_efficiency(_main(), "small").axes[0].get_title()
    assert "100% unlabeled" in title


def test_visible_text_is_english():
    figs = [plot_label_efficiency(_main(), "small"), plot_gap_vs_params(_gap()), plot_ablation_grid(_gap())]
    for fig in figs:
        ax = fig.axes[0]
        text = " ".join([ax.get_title(), ax.get_xlabel(), ax.get_ylabel()])
        assert {c for c in text if not c.isascii()} <= {"−", "±"}, text       # sem acentos: nada em português
    assert figs[0].axes[0].get_ylabel() == "Linear SVM test accuracy (%)"
    assert "pp" in figs[1].axes[0].get_ylabel() and "(pp)" in figs[2].axes[0].get_title()


# --- legibilidade no artigo (largura de texto 6.5 pol.) ---

def _emb():
    rng = np.random.default_rng(0)
    emb = {k: rng.normal(size=(30, 2)) for k in ("random", "vicreg", "distill", "teacher")}
    return emb, {k: np.arange(30) % 10 for k in emb}


def _all_text(fig):
    fig.canvas.draw()
    return [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]


def _inside_figure(fig):
    """Nada desenhado fica fora da figura (a caixa justa conta só o que é desenhado, em polegadas)."""
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= width + 1e-6 and box.y1 <= height + 1e-6, box


def _min_print_pt(fig, print_width_in):
    """Menor fonte (pt) depois de a figura ser escalada para `print_width_in` polegadas de largura."""
    scale = print_width_in / fig.get_figwidth()
    return min(t.get_fontsize() for t in _all_text(fig)) * scale


def test_tsne_panel_is_2x2_without_ticks_and_legend_below():
    emb, lab = _emb()
    fig = plot_tsne_panel(emb, lab)
    axes = fig.axes
    assert [ax.get_title() for ax in axes] == ["A (random init)", "B (VICReg)", "C (distilled)", "D (teacher)"]
    (a, b, c, d) = (ax.get_position() for ax in axes)
    assert a.y0 == pytest.approx(b.y0) and c.y0 == pytest.approx(d.y0) and a.y0 > c.y0     # A, B em cima
    assert a.x0 == pytest.approx(c.x0) and b.x0 == pytest.approx(d.x0) and a.x0 < b.x0
    assert all(not ax.get_xticks().size and not ax.get_yticks().size for ax in axes)    # sem marcas nem rótulos
    fig.canvas.draw()
    legend = fig.legends[0].get_window_extent()
    assert legend.y1 <= min(ax.get_window_extent().y0 for ax in axes)                   # legenda embaixo da grade
    _inside_figure(fig)
    assert _min_print_pt(fig, 6.5) >= 8


def test_tsne_panel_draws_the_given_embedding_with_class_colors():
    emb, lab = _emb()
    fig = plot_tsne_panel(emb, lab)
    for ax, kind in zip(fig.axes, ("random", "vicreg", "distill", "teacher")):
        for c, coll in enumerate(ax.collections):
            assert np.array_equal(coll.get_offsets(), emb[kind][lab[kind] == c])
            assert matplotlib.colors.same_color(coll.get_facecolor()[0], plt.get_cmap("tab10")(c))


def _real_like_main():
    """Tabela com B, C, D dentro do zoom e A abaixo dele, para os dois tamanhos."""
    rows = []
    level = {"random": 0.6, "vicreg": 0.9, "distill": 0.92, "teacher": 0.94}
    for kind in level:
        for size in (("small", "large") if kind != "teacher" else (None,)):
            for frac in P.FRACS:
                rows.append(dict(kind=kind, size=size, unlabeled_frac=1.0 if kind in ("vicreg", "distill") else np.nan,
                                 label_frac=frac, probe="linear", mean=level[kind] + frac / 100,
                                 std=np.nan if kind == "teacher" else 0.002, n_seeds=3))
    return pd.DataFrame(rows)


def test_label_efficiency_grid_full_range_on_top_and_bcd_zoom_below():
    main = _real_like_main()
    fig = plot_label_efficiency_grid(main)
    top_small, top_large, zoom_small, zoom_large = fig.axes
    assert "Small" in top_small.get_title() and "Large" in top_large.get_title()
    assert "zoom" in zoom_small.get_title() and "zoom" in zoom_large.get_title()
    for ax in (top_small, top_large):
        assert list(_plotted(ax)) == ["A (random init)", "B (VICReg)", "C (distilled)", "D (teacher)"]
        assert ax.get_xscale() == "log"
    for ax in (zoom_small, zoom_large):
        assert list(_plotted(ax)) == ["B (VICReg)", "C (distilled)", "D (teacher)"]
        assert ax.get_ylim() == pytest.approx(ZOOM_YLIM) and ax.get_xscale() == "log"
    for size, top, zoom in (("small", top_small, zoom_small), ("large", top_large, zoom_large)):
        single = _plotted(plot_label_efficiency(main, size).axes[0])                     # mesmos dados das figuras avulsas
        assert _plotted(top) == single
        assert _plotted(zoom) == {k: v for k, v in single.items() if not k.startswith("A")}
    assert fig.legends and "100% unlabeled" in fig.legends[0].get_title().get_text()
    _inside_figure(fig)
    assert _min_print_pt(fig, 6.5) >= 8


def test_label_efficiency_grid_keeps_error_bars_as_std():
    fig = plot_label_efficiency_grid(_real_like_main())
    container = fig.axes[2].containers[0]                                                # B, pequeno, no zoom
    segs = np.array(container.lines[2][0].get_segments())                               # [ponto, (baixo, alto), (x, y)]
    assert segs[:, 1, 1] - segs[:, 0, 1] == pytest.approx([2 * 100 * 0.002] * 4)       # ± std, em pp


def test_label_efficiency_grid_without_bc():
    fig = plot_label_efficiency_grid(_main(kinds=("random", "teacher")))
    assert len(fig.axes) == 4


def test_ablation_grid_y_labels_name_the_condition():
    labels = [t.get_text() for t in plot_ablation_grid(_gap()).axes[0].get_yticklabels()]
    assert labels == ["u50 (50%)", "u100 (100%)"]
    assert plot_ablation_grid(_gap()).axes[0].get_ylabel() == "Unlabeled data fraction"


def test_gap_vs_params_has_no_title_and_reads_at_06_textwidth():
    fig = plot_gap_vs_params(_gap())
    assert fig.axes[0].get_title() == "" and not fig._suptitle
    _inside_figure(fig)
    assert _min_print_pt(fig, 0.6 * 6.5) >= 8
