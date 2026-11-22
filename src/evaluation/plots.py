"""Figuras do relatório a partir das tabelas agregadas (`main`, `gap`) e dos embeddings t-SNE.

Cada função devolve uma `Figure`; quem grava é o script. Célula sem dados
fica vazia, sem erro.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import protocol as P
from models.student import count_parameters, make_student

LETTERS = {"random": "A", "vicreg": "B", "distill": "C", "teacher": "D"}
# Okabe-Ito (seguro para daltônicos), uma cor e um marcador fixos por kind.
COLORS = {"random": "#999999", "vicreg": "#E69F00", "distill": "#0072B2", "teacher": "#009E73"}
MARKERS = {"random": "o", "vicreg": "s", "distill": "^", "teacher": "D"}
LINEAR = "linear"


def params_by_size():
    """Parâmetros de cada estudante, contados na arquitetura (`P.SIZES`)."""
    return {s: count_parameters(make_student(s)) for s in P.SIZES}


def _params_label(n):
    """Parâmetros em milhões com vírgula decimal ("1,23 M"): sem separador de milhar ambíguo."""
    return f"{n / 1e6:.2f} M".replace(".", ",")


def _text_color(rgba):
    """Preto ou branco, o de maior contraste (WCAG) com o fundo `rgba`."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    luminance = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "black" if (luminance + 0.05) / 0.05 >= 1.05 / (luminance + 0.05) else "white"


U100_NOTE = "B e C: 100% dos dados não rotulados"


def _yerr(std):
    """Barras de erro; sem barra onde o desvio é NaN (um único seed)."""
    return None if std.isna().all() else std.fillna(0)


def _kind_label(kind):
    return f"{LETTERS[kind]} ({kind})"


def _select(main, kind, size):
    """Linhas do SVM linear de um kind. B/C: condição 100% de dados; D não tem size."""
    rows = main[(main.kind == kind) & (main.probe == LINEAR)]
    if kind != "teacher":
        rows = rows[rows["size"] == size]
    if kind in ("vicreg", "distill"):
        rows = rows[rows.unlabeled_frac == 1.0]
    return rows.sort_values("label_frac")


def plot_label_efficiency(main, size):
    """Acurácia do SVM linear (teste) contra a fração rotulada, uma linha por kind."""
    fig, ax = plt.subplots(figsize=(5, 4))
    for kind in LETTERS:
        rows = _select(main, kind, size)
        if rows.empty:
            continue
        ax.errorbar(rows.label_frac, rows["mean"], yerr=_yerr(rows["std"]), color=COLORS[kind],
                    marker=MARKERS[kind], capsize=3, label=_kind_label(kind))
    ax.set_xscale("log")
    ax.set_xticks(P.FRACS, [f"{f:.0%}" for f in P.FRACS])
    ax.minorticks_off()
    ax.set_xlabel("fração rotulada (escala log)")
    ax.set_ylabel("acurácia no teste (SVM linear)")
    ax.set_title(f"Eficiência de rótulos, estudante {size}\n({U100_NOTE})")
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    fig.tight_layout()
    return fig


def _gap_linear(gap):
    return gap[gap.probe == LINEAR]


def plot_gap_vs_params(gap):
    """Ganho C−B contra o número de parâmetros, uma linha por fração rotulada (condição 100%)."""
    fig, ax = plt.subplots(figsize=(5, 4))
    rows = _gap_linear(gap)
    rows = rows[rows.unlabeled_frac == 1.0]
    params = params_by_size()
    for frac, cell in rows.groupby("label_frac"):
        cell = cell.assign(params=cell["size"].map(params)).sort_values("params")
        ax.errorbar(cell.params, cell.gap_mean, yerr=_yerr(cell.gap_std), marker="o", capsize=3,
                    label=f"{frac:.0%} dos rótulos")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks(list(params.values()), [_params_label(p) for p in params.values()])
    ax.minorticks_off()
    ax.set_xlabel("parâmetros do estudante (escala log)")
    ax.set_ylabel("ganho C − B (acurácia, SVM linear)")
    ax.set_title("Ganho da destilação sobre o VICReg\n(100% dos dados não rotulados)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    fig.tight_layout()
    return fig


def plot_ablation_grid(gap):
    """Grade 2×2 (fração de dados × tamanho) com `gap_mean ± gap_std` anotado; 100% dos rótulos, SVM linear."""
    fracs, sizes = P.UNLABELED_FRACS, tuple(P.SIZES)
    rows = _gap_linear(gap)
    rows = rows[rows.label_frac == 1.0]
    params = params_by_size()
    values = np.full((len(fracs), len(sizes)), np.nan)
    texts = {}
    for i, u in enumerate(fracs):
        for j, s in enumerate(sizes):
            cell = rows[(rows.unlabeled_frac == u) & (rows["size"] == s)]
            if len(cell):
                r = cell.iloc[0]
                values[i, j] = r.gap_mean
                texts[i, j] = f"{r.gap_mean:+.3f}" + ("" if np.isnan(r.gap_std) else f" ± {r.gap_std:.3f}")
    fig, ax = plt.subplots(figsize=(5, 4))
    limit = np.nanmax(np.abs(values)) if texts else 1.0
    image = ax.imshow(np.ma.masked_invalid(values), cmap="RdBu", vmin=-limit, vmax=limit)  # azul: C melhor que B
    for (i, j), text in texts.items():
        ax.text(j, i, text, ha="center", va="center", color=_text_color(image.to_rgba(values[i, j])))
    ax.set_xticks(range(len(sizes)), [f"{s} ({_params_label(params[s])})" for s in sizes])
    ax.set_yticks(range(len(fracs)), [f"{u:.0%}" for u in fracs])
    ax.set_xlabel("estudante (parâmetros)")
    ax.set_ylabel("fração de dados não rotulados")
    ax.set_title("Ganho C − B, 100% dos rótulos\n(média ± desvio entre seeds)")
    fig.tight_layout()
    return fig


def plot_tsne_panel(embeddings, labels):
    """Quatro painéis t-SNE (A, B, C, D), cor = classe. As chaves são os kinds."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    cmap = plt.get_cmap("tab10")
    classes = sorted({int(c) for y in labels.values() for c in np.unique(y)})
    for ax, kind in zip(axes, LETTERS):
        z, y = embeddings[kind], np.asarray(labels[kind])
        for c in classes:
            sel = y == c
            ax.scatter(z[sel, 0], z[sel, 1], s=4, color=cmap(c % 10), label=str(c))
        ax.set_title(_kind_label(kind))
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, title="classe", loc="center right", markerscale=3)
    fig.tight_layout(rect=(0, 0, 0.94, 1))
    return fig


# (size, seed, unlabeled_frac) dos quatro painéis t-SNE; None onde não se aplica.
TSNE_KEYS = {"random": ("small", 0, None), "vicreg": ("small", 0, 1.0),
             "distill": ("small", 0, 1.0), "teacher": (None, None, None)}


def tsne_encoder_ids(campaign):
    """`encoder_id` de cada painel, procurado nas linhas do manifesto (exatamente uma por painel)."""
    ids = {}
    for kind, (size, seed, frac) in TSNE_KEYS.items():
        rows = campaign[campaign.kind == kind]
        if size is not None:
            rows = rows[(rows["size"] == size) & (rows.seed == seed)]
        if frac is not None:
            rows = rows[rows.unlabeled_frac == frac]
        if len(rows) != 1:
            raise ValueError(f"manifesto sem exatamente um encoder para o painel t-SNE {kind} "
                             f"(size={size}, seed={seed}, unlabeled_frac={frac}): achei {len(rows)}")
        ids[kind] = rows.encoder_id.iloc[0]
    return ids
