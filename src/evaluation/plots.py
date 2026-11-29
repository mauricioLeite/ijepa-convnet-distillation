"""Figuras do relatório a partir das tabelas agregadas (`main`, `gap`) e dos embeddings t-SNE.

Cada função devolve uma `Figure`; quem grava é o script. Célula sem dados
fica vazia, sem erro. `tsne_coords_bytes`/`load_tsne_coords` serializam as
coordenadas do t-SNE, para redesenhar o painel sem features.
"""
import io
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import protocol as P
from models.student import count_parameters, make_student

LETTERS = {"random": "A", "vicreg": "B", "distill": "C", "teacher": "D"}
# Texto visível das figuras: em inglês (vão para o artigo), com ponto decimal.
KIND_NAMES = {"random": "Untrained", "vicreg": "VICReg", "distill": "Distilled", "teacher": "Teacher"}
# Índice -> classe do EuroSAT: ordem alfabética das pastas (`torchvision.datasets.EuroSAT.classes`).
EUROSAT_CLASSES = ("AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
                   "Pasture", "PermanentCrop", "Residential", "River", "SeaLake")
PERCENT = 100  # acurácias e ganhos viram % e pontos percentuais só na hora de desenhar
# Okabe-Ito (seguro para daltônicos), uma cor e um marcador fixos por kind.
COLORS = {"random": "#999999", "vicreg": "#E69F00", "distill": "#0072B2", "teacher": "#009E73"}
MARKERS = {"random": "o", "vicreg": "s", "distill": "^", "teacher": "D"}
LINEAR = "linear"
# Faixa do zoom (%) da figura combinada: contém todos os pontos e barras de B, C, D (85.3 a 97.1 nas tabelas finais).
ZOOM_YLIM = (84, 98)
# Figuras de largura total do artigo (6.5 pol.): desenhadas no tamanho de impressão, fontes em pt reais.
TEXT_WIDTH = 6.5
SMALL_FONT, FONT = 8, 9


def params_by_size():
    """Parâmetros de cada estudante, contados na arquitetura (`P.SIZES`)."""
    return {s: count_parameters(make_student(s)) for s in P.SIZES}


def _params_label(n):
    """Parâmetros em milhões com ponto decimal ("1.23 M"): sem separador de milhar ambíguo."""
    return f"{n / 1e6:.2f} M"


def _text_color(rgba):
    """Preto ou branco, o de maior contraste (WCAG) com o fundo `rgba`."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    luminance = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "black" if (luminance + 0.05) / 0.05 >= 1.05 / (luminance + 0.05) else "white"


U100_NOTE = "VICReg and distilled: u100"


def _yerr(std):
    """Barras de erro (em pontos percentuais); sem barra onde o desvio é NaN (um único seed)."""
    return None if std.isna().all() else std.fillna(0) * PERCENT


def _kind_label(kind):
    return KIND_NAMES[kind]


def _select(main, kind, size):
    """Linhas do SVM linear de um kind. B/C: condição 100% de dados; D não tem size."""
    rows = main[(main.kind == kind) & (main.probe == LINEAR)]
    if kind != "teacher":
        rows = rows[rows["size"] == size]
    if kind in ("vicreg", "distill"):
        rows = rows[rows.unlabeled_frac == 1.0]
    return rows.sort_values("label_frac")


def _draw_label_efficiency(ax, main, size, kinds=tuple(LETTERS), **style):
    """Uma linha por kind (SVM linear, teste) contra a fração rotulada, eixo x log; `style` vai para `errorbar`."""
    for kind in kinds:
        rows = _select(main, kind, size)
        if rows.empty:
            continue
        ax.errorbar(rows.label_frac, rows["mean"] * PERCENT, yerr=_yerr(rows["std"]), color=COLORS[kind],
                    marker=MARKERS[kind], capsize=3, label=_kind_label(kind), **style)
    ax.set_xscale("log")
    ax.set_xticks(P.FRACS, [f"{f:.0%}" for f in P.FRACS])
    ax.minorticks_off()


def plot_label_efficiency(main, size):
    """Acurácia do SVM linear (teste) contra a fração rotulada, uma linha por kind."""
    fig, ax = plt.subplots(figsize=(5, 4))
    _draw_label_efficiency(ax, main, size)
    ax.set_xlabel("Labeled fraction (log scale)")
    ax.set_ylabel("Linear SVM test accuracy (%)")
    ax.set_title(f"Label efficiency, {size} student\n({U100_NOTE})")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="center left")  # fixa: com "best" a caixa muda de lugar conforme a largura dos rótulos
    fig.tight_layout()
    return fig


def plot_label_efficiency_grid(main, zoom=ZOOM_YLIM):
    """Grade 2×2: colunas = estudante pequeno, grande; em cima A–D na faixa toda, embaixo B, C, D com zoom no eixo y."""
    sizes = tuple(P.SIZES)
    fig, axes = plt.subplots(2, len(sizes), figsize=(TEXT_WIDTH, 5.6), sharey="row")
    for j, size in enumerate(sizes):
        top, bottom = axes[0, j], axes[1, j]
        _draw_label_efficiency(top, main, size, markersize=5)       # marcadores menores: barras de erro visíveis
        _draw_label_efficiency(bottom, main, size, kinds=("vicreg", "distill", "teacher"), markersize=5)
        top.axhspan(*zoom, color="0.92", zorder=0)              # faixa ampliada embaixo
        bottom.set_ylim(*zoom)
        top.set_title(f"{size.capitalize()} student", fontsize=FONT)
        bottom.set_title(f"{size.capitalize()} student, zoom ({zoom[0]}–{zoom[1]}%)", fontsize=FONT)
        bottom.set_xlabel("Labeled fraction (log scale)", fontsize=FONT)
        for ax in (top, bottom):
            ax.tick_params(labelsize=SMALL_FONT)
            ax.grid(axis="y", color="0.85", linewidth=0.5)
    axes[0, 0].set_ylabel("Linear SVM test accuracy (%)", fontsize=FONT)
    axes[1, 0].set_ylabel("Linear SVM test accuracy (%)", fontsize=FONT)
    handles, names = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, names, loc="lower center", ncol=len(handles), fontsize=FONT,
                   title=U100_NOTE, title_fontsize=FONT, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig


def _gap_linear(gap):
    return gap[gap.probe == LINEAR]


def plot_gap_vs_params(gap):
    """Ganho C−B contra o número de parâmetros, uma linha por fração rotulada (condição 100%)."""
    fig, ax = plt.subplots(figsize=(0.6 * TEXT_WIDTH, 3.0))  # desenhada no tamanho em que entra no artigo
    rows = _gap_linear(gap)
    rows = rows[rows.unlabeled_frac == 1.0]
    params = params_by_size()
    for frac, cell in rows.groupby("label_frac"):
        cell = cell.assign(params=cell["size"].map(params)).sort_values("params")
        ax.errorbar(cell.params, cell.gap_mean * PERCENT, yerr=_yerr(cell.gap_std), marker="o", capsize=3,
                    label=f"{frac:.0%} of labels")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks(list(params.values()), [_params_label(p) for p in params.values()])
    ax.minorticks_off()
    ax.set_xlabel("Student parameters (log scale)", fontsize=FONT)
    ax.set_ylabel("Gap over VICReg (pp, linear SVM)", fontsize=FONT)
    ax.tick_params(labelsize=SMALL_FONT)
    if ax.get_legend_handles_labels()[0]:   # sem título: a legenda e a legenda do artigo dizem o que é
        ax.legend(fontsize=SMALL_FONT, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.08))  # acima do zero
    fig.tight_layout()
    return fig


def plot_ablation_grid(gap):
    """Grade 2×2 (fração de dados × tamanho) com `gap_mean ± gap_std` anotado em pp; 100% dos rótulos, SVM linear."""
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
                mean, std = r.gap_mean * PERCENT, r.gap_std * PERCENT
                values[i, j] = mean
                texts[i, j] = f"{mean:+.2f}" + ("" if np.isnan(std) else f" ± {std:.2f}")
    fig, ax = plt.subplots(figsize=(5, 4))
    limit = np.nanmax(np.abs(values)) if texts else 1.0
    image = ax.imshow(np.ma.masked_invalid(values), cmap="RdBu", vmin=-limit, vmax=limit)  # azul: C melhor que B
    for (i, j), text in texts.items():
        ax.text(j, i, text, ha="center", va="center", color=_text_color(image.to_rgba(values[i, j])))
    ax.set_xticks(range(len(sizes)), [f"{s} ({_params_label(params[s])})" for s in sizes])
    ax.set_yticks(range(len(fracs)), [f"u{u * 100:.0f} ({u:.0%})" for u in fracs])
    ax.set_xlabel("Student (parameters)")
    ax.set_ylabel("Unlabeled data fraction")
    ax.set_title("Gap over VICReg (pp), 100% of labels\n(mean ± std across seeds)")
    fig.tight_layout()
    return fig


def plot_tsne_panel(embeddings, labels):
    """Grade 2×2 de t-SNE (A, B em cima; C, D embaixo), cor = classe, legenda embaixo. As chaves são os kinds.

    Sem marcas nos eixos: as coordenadas do t-SNE não têm significado.
    """
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 7.0))
    cmap = plt.get_cmap("tab10")
    classes = sorted({int(c) for y in labels.values() for c in np.unique(y)})
    for ax, kind in zip(axes.flat, LETTERS):
        z, y = embeddings[kind], np.asarray(labels[kind])
        for c in classes:
            sel = y == c
            ax.scatter(z[sel, 0], z[sel, 1], s=3, color=cmap(c % 10), label=EUROSAT_CLASSES[c], linewidths=0)
        ax.set_title(_kind_label(kind), fontsize=FONT)
        ax.set_xticks([])
        ax.set_yticks([])
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=5, fontsize=SMALL_FONT, markerscale=3,
               frameon=False, columnspacing=1.2, handletextpad=0.2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def tsne_coords_bytes(embeddings, labels, encoder_ids, params) -> bytes:
    """Conteúdo de `tsne_coords.npz`: coordenadas 2-D e rótulos de cada painel, mais `meta` em JSON.

    `meta` = {"encoder_ids": {kind: encoder_id}, "params": params}. Os arrays guardam o dtype
    original, de modo que `load_tsne_coords` devolve exatamente o que `plot_tsne_panel` desenhou.
    """
    arrays = {}
    for kind in LETTERS:
        arrays[f"coords_{kind}"] = np.asarray(embeddings[kind])
        arrays[f"labels_{kind}"] = np.asarray(labels[kind])
    meta = json.dumps({"encoder_ids": {k: encoder_ids[k] for k in LETTERS}, "params": params}, sort_keys=True)
    buf = io.BytesIO()
    np.savez(buf, meta=np.array(meta), **arrays)
    return buf.getvalue()


def load_tsne_coords(path):
    """(embeddings, labels, encoder_ids, params) de um `tsne_coords.npz`; ValueError se faltar painel ou a forma não bater."""
    with np.load(path, allow_pickle=False) as z:
        missing = [k for kind in LETTERS for k in (f"coords_{kind}", f"labels_{kind}") if k not in z.files]
        if missing or "meta" not in z.files:
            raise ValueError(f"{path}: não é um tsne_coords.npz (faltam {missing or ['meta']})")
        meta = json.loads(str(z["meta"]))
        embeddings = {kind: z[f"coords_{kind}"] for kind in LETTERS}
        labels = {kind: z[f"labels_{kind}"] for kind in LETTERS}
    for kind in LETTERS:
        z2, y = embeddings[kind], labels[kind]
        if z2.ndim != 2 or z2.shape[1] != 2 or y.shape != (len(z2),):
            raise ValueError(f"{path}: painel {kind} com formas {z2.shape}/{y.shape} (esperado (n, 2)/(n,))")
    return embeddings, labels, meta["encoder_ids"], meta["params"]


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
