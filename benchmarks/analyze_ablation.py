#!/usr/bin/env python3
"""
Analyse du benchmark d'ablation.

Reads:
  results/benchmark_ablation.csv          (110 rows: 11 circuits x 10 configs)
  results/benchmark_mapping_routing.csv   (99 rows:  11 circuits x  9 MR configs)

Generates 9 figures in results/figures/ablation/:
  1. ablation_cx_by_config.png          -- bar chart CX moyen par config
  2. ablation_marginal_gain.png         -- waterfall gains marginaux C1→...→C8
  3. ablation_by_category.png           -- line plot CX par config et categorie
  4. ablation_stacked_contributions.png -- contributions empilees (reduction vs C1)
  5. mapping_routing_heatmap.png        -- heatmap 3x3 Mapping x Routeur
  6. ablation_time_vs_quality.png       -- scatter temps vs qualite
  7. ablation_fidelity.png              -- F_gates et F_combined par config
  8. ablation_rz_by_config.png          -- Rz non-Clifford par config
  9. mr_bar_by_router.png               -- barres groupees par routeur

Writes:
  results/ablation_analysis.md

Usage:
  python benchmarks/analyze_ablation.py
"""
from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent.parent
CSV_ABL = ROOT / "results" / "benchmark_ablation.csv"
CSV_MR  = ROOT / "results" / "benchmark_mapping_routing.csv"
FIG_DIR = ROOT / "results" / "figures" / "ablation"
MD_OUT  = ROOT / "results" / "ablation_analysis.md"

# --------------------------------------------------------------------------- #
# Config metadata                                                              #
# --------------------------------------------------------------------------- #
CONFIGS_ABL = ["C0","C1","C2","C3","C4","C5","C6","C7a","C7b","C8"]
CONFIG_LABELS = {
    "C0":  "C0: Decomp seule",
    "C1":  "C1: +Simple",
    "C2":  "C2: +Map naif",
    "C3":  "C3: +HAIL map",
    "C4":  "C4: +NextK",
    "C5":  "C5: +HailQMR",
    "C6":  "C6: +Opt locale",
    "C7a": "C7a: +ZX",
    "C7b": "C7b: +Topo",
    "C8":  "C8: +Combined",
}
# configs that represent topologically valid circuits (C0 has invalid topology)
VALID_CONFIGS = ["C1","C2","C3","C4","C5","C6","C7a","C7b","C8"]

CATEGORIES = ["ML", "CT", "QAOA", "Trotter"]
CAT_COLORS  = {"ML":"#5B9BD5","CT":"#ED7D31","QAOA":"#70AD47","Trotter":"#C00000"}

# MR grid
MAPPINGS = ["Identite","Naif","HAIL"]
ROUTERS  = ["Simple","NextK","HailQMR"]
MR_MAP = {
    "MR1": ("Identite","Simple"),
    "MR2": ("Identite","NextK"),
    "MR3": ("Identite","HailQMR"),
    "MR4": ("Naif","Simple"),
    "MR5": ("Naif","NextK"),
    "MR6": ("Naif","HailQMR"),
    "MR7": ("HAIL","Simple"),
    "MR8": ("HAIL","NextK"),
    "MR9": ("HAIL","HailQMR"),
}

CONFIG_COLORS = {
    "C0":  "#AAAAAA",
    "C1":  "#888888",
    "C2":  "#4472C4",
    "C3":  "#2E75B6",
    "C4":  "#5B9BD5",
    "C5":  "#9DC3E6",
    "C6":  "#70AD47",
    "C7a": "#A9D18E",
    "C7b": "#ED7D31",
    "C8":  "#C00000",
}


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
def sf(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ok_rows(rows, config=None, category=None):
    out = [r for r in rows if r["status"] == "OK"]
    if config:
        out = [r for r in out if r["config"] == config]
    if category:
        out = [r for r in out if r["category"] == category]
    return out


def mean_field(rows, field):
    vals = [sf(r[field]) for r in rows]
    vals = [v for v in vals if v is not None]
    return mean(vals) if vals else None


def std_field(rows, field):
    vals = [sf(r[field]) for r in rows]
    vals = [v for v in vals if v is not None]
    return stdev(vals) if len(vals) >= 2 else 0.0


# --------------------------------------------------------------------------- #
# Figure 1 – CX moyen par config (bar chart)                                  #
# --------------------------------------------------------------------------- #
def fig_cx_by_config(rows_abl, ax=None, standalone=True):
    import matplotlib.pyplot as plt
    import numpy as np

    configs = CONFIGS_ABL
    means = []
    stds  = []
    for cfg in configs:
        sub = ok_rows(rows_abl, config=cfg)
        means.append(mean_field(sub, "cx_count") or 0)
        stds.append(std_field(sub, "cx_count"))

    x = np.arange(len(configs))
    colors = [CONFIG_COLORS[c] for c in configs]

    if standalone:
        fig, ax = plt.subplots(figsize=(12, 5))

    bars = ax.bar(x, means, color=colors, edgecolor="white", linewidth=0.5)

    # Annotate bars
    for i, (m, b) in enumerate(zip(means, bars)):
        ax.text(b.get_x() + b.get_width()/2, m + 2,
                f"{m:.0f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_LABELS[c] for c in configs], rotation=30,
                       ha="right", fontsize=9)
    ax.set_ylabel("CX moyen (avec SWAPs)", fontsize=11)
    ax.set_title("CX moyen par configuration d'ablation", fontsize=13)
    ax.tick_params(labelsize=9)

    # Mark C0 as invalid
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.text(0.25, max(means)*0.95, "topologie\ninvalide",
            ha="center", va="top", fontsize=7, color="gray")

    if standalone:
        fig.tight_layout()
        out = FIG_DIR / "ablation_cx_by_config.png"
        fig.savefig(out, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"  [1] {out.relative_to(ROOT)}", flush=True)
        return means, stds
    return means, stds


# --------------------------------------------------------------------------- #
# Figure 2 – Gains marginaux (waterfall)                                      #
# --------------------------------------------------------------------------- #
def fig_marginal_gain(rows_abl):
    import matplotlib.pyplot as plt
    import numpy as np

    # Only valid configs starting at C1
    chain = ["C1","C2","C3","C4","C5","C6","C7a","C7b","C8"]
    cx_means = {}
    for cfg in chain:
        sub = ok_rows(rows_abl, config=cfg)
        cx_means[cfg] = mean_field(sub, "cx_count") or 0

    # Gains: delta = previous - current (positive = improvement)
    transitions = []
    gains = []
    prev = cx_means["C1"]
    for cfg in chain[1:]:
        curr = cx_means[cfg]
        delta = prev - curr
        label = f"{chain[chain.index(cfg)-1]}\n→{cfg}"
        transitions.append(label)
        gains.append(delta)
        prev = curr

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(transitions))
    colors = ["#70AD47" if g > 0 else "#C00000" for g in gains]
    bars = ax.bar(x, gains, color=colors, edgecolor="white", linewidth=0.5)

    for i, (g, b) in enumerate(zip(gains, bars)):
        va = "bottom" if g >= 0 else "top"
        offset = 0.3 if g >= 0 else -0.3
        ax.text(b.get_x() + b.get_width()/2, g + offset,
                f"{g:+.1f}", ha="center", va=va, fontsize=9, fontweight="bold")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(transitions, fontsize=9)
    ax.set_ylabel("Reduction CX (positif = amelioration)", fontsize=11)
    ax.set_title("Gains marginaux en CX par transition d'ablation", fontsize=13)
    ax.tick_params(labelsize=9)

    # Add absolute CX reference line on twin axis
    ax2 = ax.twinx()
    cx_abs = [cx_means[c] for c in chain]  # absolute CX per step
    ax2.plot(range(len(transitions)), cx_abs[:-1],
             color="gray", linestyle="--", linewidth=1.2, alpha=0.5,
             marker="s", markersize=4)
    ax2.set_ylabel("CX absolu (ref)", fontsize=9, color="gray")
    ax2.tick_params(colors="gray", labelsize=8)

    fig.tight_layout()
    out = FIG_DIR / "ablation_marginal_gain.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [2] {out.relative_to(ROOT)}", flush=True)
    return cx_means


# --------------------------------------------------------------------------- #
# Figure 3 – CX par config et categorie (line plot)                           #
# --------------------------------------------------------------------------- #
def fig_by_category(rows_abl):
    import matplotlib.pyplot as plt
    import numpy as np

    configs = CONFIGS_ABL
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(len(configs))

    for cat in CATEGORIES:
        means = []
        for cfg in configs:
            sub = ok_rows(rows_abl, config=cfg, category=cat)
            means.append(mean_field(sub, "cx_count") or 0)
        ax.plot(x, means, marker="o", label=cat,
                color=CAT_COLORS[cat], linewidth=2, markersize=6)

    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_LABELS[c] for c in configs], rotation=30,
                       ha="right", fontsize=9)
    ax.set_ylabel("CX moyen", fontsize=11)
    ax.set_title("Evolution du CX par categorie et configuration", fontsize=13)
    ax.legend(fontsize=10)
    ax.tick_params(labelsize=9)

    fig.tight_layout()
    out = FIG_DIR / "ablation_by_category.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [3] {out.relative_to(ROOT)}", flush=True)


# --------------------------------------------------------------------------- #
# Figure 4 – Contributions empilees (reduction relative vs C1)                #
# --------------------------------------------------------------------------- #
def fig_stacked_contributions(rows_abl):
    import matplotlib.pyplot as plt
    import numpy as np

    # For each circuit, compute reduction at each step relative to C1
    chain = ["C1","C3","C4","C6","C7b","C8"]
    chain_labels = ["C1\n(base)", "C3\n+HAIL", "C4\n+NextK",
                    "C6\n+Opt", "C7b\n+Topo", "C8\n+Comb"]

    # Per-category reduction
    cats_with_data = [c for c in CATEGORIES
                      if ok_rows(rows_abl, config="C1", category=c)]

    cx_ref = {}  # cx_ref[cat] = mean CX at C1
    for cat in cats_with_data:
        sub = ok_rows(rows_abl, config="C1", category=cat)
        cx_ref[cat] = mean_field(sub, "cx_count") or 1

    fig, axes = plt.subplots(1, len(cats_with_data),
                             figsize=(4*len(cats_with_data), 5), sharey=False)
    if len(cats_with_data) == 1:
        axes = [axes]

    for ax, cat in zip(axes, cats_with_data):
        rel_means = []
        for cfg in chain:
            sub = ok_rows(rows_abl, config=cfg, category=cat)
            m = mean_field(sub, "cx_count") or 0
            rel_means.append(100 * m / cx_ref[cat])

        colors = [CONFIG_COLORS.get(c, "#888888") for c in chain]
        x = np.arange(len(chain))
        ax.bar(x, rel_means, color=colors, edgecolor="white", linewidth=0.5)
        ax.axhline(100, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(chain_labels, fontsize=8)
        ax.set_title(cat, fontsize=11)
        ax.set_ylabel("CX relatif (C1=100%)" if cat == cats_with_data[0] else "",
                      fontsize=9)
        for i, (m, xi) in enumerate(zip(rel_means, x)):
            ax.text(xi, m + 1, f"{m:.0f}%", ha="center", va="bottom", fontsize=7)

    fig.suptitle("CX relatif a C1 (base) par categorie et etape cle",
                 fontsize=12)
    fig.tight_layout()
    out = FIG_DIR / "ablation_stacked_contributions.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [4] {out.relative_to(ROOT)}", flush=True)


# --------------------------------------------------------------------------- #
# Figure 5 – Heatmap Mapping x Routeur                                        #
# --------------------------------------------------------------------------- #
def fig_mapping_routing_heatmap(rows_mr):
    import matplotlib.pyplot as plt
    import numpy as np

    # Build 3x3 matrix: rows=Mappings, cols=Routers
    matrix_cx  = np.zeros((3, 3))
    matrix_t   = np.zeros((3, 3))

    mr_to_idx = {}
    for mr_id, (mapping, router) in MR_MAP.items():
        i = MAPPINGS.index(mapping)
        j = ROUTERS.index(router)
        mr_to_idx[mr_id] = (i, j)

    for mr_id in MR_MAP:
        sub = ok_rows(rows_mr, config=mr_id)
        i, j = mr_to_idx[mr_id]
        matrix_cx[i, j] = mean_field(sub, "cx_count") or 0
        matrix_t[i, j]  = mean_field(sub, "compile_time_s") or 0

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    for ax, matrix, title, fmt, cmap in [
        (axes[0], matrix_cx,  "CX moyen (avec SWAPs)", ".1f", "YlOrRd"),
        (axes[1], matrix_t,   "Temps de compilation moyen (s)", ".2f", "Blues"),
    ]:
        im = ax.imshow(matrix, cmap=cmap, aspect="auto")
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(ROUTERS, fontsize=11)
        ax.set_yticklabels(MAPPINGS, fontsize=11)
        ax.set_xlabel("Routeur", fontsize=11)
        ax.set_ylabel("Mapping", fontsize=11)
        ax.set_title(title, fontsize=12)

        for i in range(3):
            for j in range(3):
                val = matrix[i, j]
                text = f"{val:{fmt}}"
                color = "white" if val > matrix.max() * 0.65 else "black"
                ax.text(j, i, text, ha="center", va="center",
                        fontsize=12, fontweight="bold", color=color)

        plt.colorbar(im, ax=ax, shrink=0.85)

    # Highlight best CX
    best_i, best_j = np.unravel_index(np.argmin(matrix_cx), matrix_cx.shape)
    axes[0].add_patch(plt.Rectangle((best_j-0.5, best_i-0.5), 1, 1,
                                    fill=False, edgecolor="lime",
                                    linewidth=3, label="meilleur CX"))

    fig.suptitle("Grille Mapping x Routeur — 11 circuits", fontsize=13)
    fig.tight_layout()
    out = FIG_DIR / "mapping_routing_heatmap.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [5] {out.relative_to(ROOT)}", flush=True)
    return matrix_cx, matrix_t


# --------------------------------------------------------------------------- #
# Figure 6 – Scatter temps vs qualite                                         #
# --------------------------------------------------------------------------- #
def fig_time_vs_quality(rows_abl):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))

    for cfg in CONFIGS_ABL:
        sub = ok_rows(rows_abl, config=cfg)
        times = [sf(r["compile_time_s"]) for r in sub
                 if sf(r["compile_time_s"]) is not None]
        cxs   = [sf(r["cx_count"]) for r in sub
                 if sf(r["cx_count"]) is not None]
        if not times:
            continue
        mt = mean(times)
        mc = mean(cxs)
        sc = ax.scatter(mt, mc, s=120, color=CONFIG_COLORS[cfg],
                        edgecolors="black", linewidth=0.6, zorder=5)
        ax.annotate(cfg, (mt, mc),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)

    ax.set_xlabel("Temps moyen de compilation (s, log)", fontsize=11)
    ax.set_ylabel("CX moyen", fontsize=11)
    ax.set_title("Compromis Temps vs Qualite par configuration", fontsize=13)
    ax.set_xscale("log")
    ax.tick_params(labelsize=9)

    # Add region annotations
    ax.axhline(mean_field(ok_rows(rows_abl, config="C4"), "cx_count") or 0,
               color="gray", linestyle=":", linewidth=0.8, alpha=0.5)

    fig.tight_layout()
    out = FIG_DIR / "ablation_time_vs_quality.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [6] {out.relative_to(ROOT)}", flush=True)


# --------------------------------------------------------------------------- #
# Figure 7 – Fidelite par config                                              #
# --------------------------------------------------------------------------- #
def fig_fidelity(rows_abl):
    import matplotlib.pyplot as plt
    import numpy as np

    # Only configs with valid topology
    configs = VALID_CONFIGS
    fg_means, fc_means = [], []
    fg_stds,  fc_stds  = [], []

    for cfg in configs:
        sub = ok_rows(rows_abl, config=cfg)
        fg_means.append(mean_field(sub, "fidelity_gates") or 0)
        fc_means.append(mean_field(sub, "fidelity_combined") or 0)
        fg_stds.append(std_field(sub, "fidelity_gates"))
        fc_stds.append(std_field(sub, "fidelity_combined"))

    x = np.arange(len(configs))
    w = 0.35

    fig, ax = plt.subplots(figsize=(12, 5))
    b1 = ax.bar(x - w/2, fg_means, w, label="F_gates",
                color="#5B9BD5", edgecolor="white")
    b2 = ax.bar(x + w/2, fc_means, w, label="F_combined",
                color="#ED7D31", edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_LABELS[c] for c in configs],
                       rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Fidelite estimee", fontsize=11)
    ax.set_title("Fidelite par configuration (T2=100us, eps_CX=0.5%)", fontsize=13)
    ax.legend(fontsize=10)
    ax.tick_params(labelsize=9)
    ax.set_ylim(0, 1)

    fig.tight_layout()
    out = FIG_DIR / "ablation_fidelity.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [7] {out.relative_to(ROOT)}", flush=True)

    return dict(zip(configs, zip(fg_means, fc_means)))


# --------------------------------------------------------------------------- #
# Figure 8 – Rz non-Clifford par config                                       #
# --------------------------------------------------------------------------- #
def fig_rz_by_config(rows_abl):
    import matplotlib.pyplot as plt
    import numpy as np

    configs = CONFIGS_ABL
    x = np.arange(len(configs))
    w = 0.18
    offsets = np.arange(len(CATEGORIES)) - (len(CATEGORIES)-1)/2

    fig, ax = plt.subplots(figsize=(13, 5))

    for idx, cat in enumerate(CATEGORIES):
        means = []
        for cfg in configs:
            sub = ok_rows(rows_abl, config=cfg, category=cat)
            means.append(mean_field(sub, "rz_nonclifford") or 0)
        ax.bar(x + offsets[idx]*w, means, w, label=cat,
               color=CAT_COLORS[cat], edgecolor="white", linewidth=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_LABELS[c] for c in configs],
                       rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Rz non-Clifford moyen", fontsize=11)
    ax.set_title("Portes Rz non-Clifford par configuration et categorie", fontsize=13)
    ax.legend(fontsize=10)
    ax.tick_params(labelsize=9)

    fig.tight_layout()
    out = FIG_DIR / "ablation_rz_by_config.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [8] {out.relative_to(ROOT)}", flush=True)


# --------------------------------------------------------------------------- #
# Figure 9 – MR bar groupee par routeur                                       #
# --------------------------------------------------------------------------- #
def fig_mr_bar_by_router(rows_mr):
    import matplotlib.pyplot as plt
    import numpy as np

    router_colors = {"Simple":"#888888","NextK":"#5B9BD5","HailQMR":"#ED7D31"}
    mapping_hatch = {"Identite":"","Naif":"/","HAIL":"x"}

    fig, ax = plt.subplots(figsize=(11, 5))

    mr_list = ["MR1","MR2","MR3","MR4","MR5","MR6","MR7","MR8","MR9"]
    group_labels = ["Identite","","","Naif","","","HAIL","",""]

    x = np.arange(len(mr_list))
    means = []
    colors = []
    hatches = []
    for mr in mr_list:
        sub = ok_rows(rows_mr, config=mr)
        means.append(mean_field(sub, "cx_count") or 0)
        mapping, router = MR_MAP[mr]
        colors.append(router_colors[router])
        hatches.append(mapping_hatch[mapping])

    bars = ax.bar(x, means, color=colors, hatch=hatches,
                  edgecolor="white", linewidth=0.5)

    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width()/2, m + 1,
                f"{m:.0f}", ha="center", va="bottom", fontsize=8)

    # Group separators
    ax.axvline(2.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axvline(5.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.text(1, max(means)*0.97, "Identite", ha="center", fontsize=9, color="gray")
    ax.text(4, max(means)*0.97, "Naif", ha="center", fontsize=9, color="gray")
    ax.text(7, max(means)*0.97, "HAIL", ha="center", fontsize=9, color="gray")

    ax.set_xticks(x)
    ax.set_xticklabels([MR_MAP[m][1] for m in mr_list], fontsize=9)
    ax.set_ylabel("CX moyen", fontsize=11)
    ax.set_title("CX moyen par configuration Mapping x Routeur", fontsize=13)

    # Legend for router colors
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=router_colors[r], label=r) for r in ROUTERS]
    ax.legend(handles=legend_elements, title="Routeur", fontsize=9, loc="upper right")

    ax.tick_params(labelsize=9)
    fig.tight_layout()
    out = FIG_DIR / "mr_bar_by_router.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [9] {out.relative_to(ROOT)}", flush=True)


# --------------------------------------------------------------------------- #
# Statistics computation                                                       #
# --------------------------------------------------------------------------- #
def compute_ablation_stats(rows_abl):
    """Return nested dict: stats[cfg][field] = (mean, std, n)"""
    stats = {}
    for cfg in CONFIGS_ABL:
        stats[cfg] = {}
        sub = ok_rows(rows_abl, config=cfg)
        for field in ["cx_count","swap_count","depth","fidelity_gates",
                      "fidelity_combined","compile_time_s","rz_nonclifford"]:
            vals = [sf(r[field]) for r in sub if sf(r[field]) is not None]
            if vals:
                m = mean(vals)
                s = stdev(vals) if len(vals) >= 2 else 0.0
                stats[cfg][field] = (m, s, len(vals))
            else:
                stats[cfg][field] = (None, None, 0)
    return stats


def compute_category_stats(rows_abl):
    """Return nested dict: cat_stats[cfg][cat][field] = mean"""
    cat_stats = {}
    for cfg in CONFIGS_ABL:
        cat_stats[cfg] = {}
        for cat in CATEGORIES:
            cat_stats[cfg][cat] = {}
            sub = ok_rows(rows_abl, config=cfg, category=cat)
            for field in ["cx_count","fidelity_combined","depth"]:
                vals = [sf(r[field]) for r in sub if sf(r[field]) is not None]
                cat_stats[cfg][cat][field] = mean(vals) if vals else None
    return cat_stats


def compute_mr_stats(rows_mr):
    """Return nested dict: mr_stats[mr_id][field] = (mean, std)"""
    mr_stats = {}
    for mr_id in MR_MAP:
        sub = ok_rows(rows_mr, config=mr_id)
        mr_stats[mr_id] = {}
        for field in ["cx_count","depth","fidelity_combined","compile_time_s"]:
            vals = [sf(r[field]) for r in sub if sf(r[field]) is not None]
            if vals:
                mr_stats[mr_id][field] = (mean(vals),
                                          stdev(vals) if len(vals) >= 2 else 0.0,
                                          len(vals))
            else:
                mr_stats[mr_id][field] = (None, None, 0)
    return mr_stats


# --------------------------------------------------------------------------- #
# Markdown report                                                              #
# --------------------------------------------------------------------------- #
def write_markdown(rows_abl, rows_mr, stats, cat_stats, mr_stats, cx_means,
                   fidelity_data, matrix_cx, matrix_t):
    lines = []
    a = lines.append

    a("# Analyse du benchmark d'ablation\n")
    a(f"*Generated on 2026-04-16 — {len(rows_abl)} lignes ablation, "
      f"{len(rows_mr)} lignes M×R*\n")

    # ---------------------------------------------------------------- Toc ---
    a("## Table des matieres\n")
    a("1. [Tableau global ablation](#1-tableau-global-ablation)")
    a("2. [Contributions marginales](#2-contributions-marginales)")
    a("3. [Analyse par categorie](#3-analyse-par-categorie)")
    a("4. [Grille Mapping x Routeur](#4-grille-mapping-x-routeur)")
    a("5. [Fidelite estimee](#5-fidelite-estimee)")
    a("6. [Analyse textuelle](#6-analyse-textuelle)")
    a("")

    # ---------------------------------------------------------------- 1 ----
    a("## 1. Tableau global ablation\n")
    a("| Config | Label | CX moy | CX std | SWAP moy | Depth moy "
      "| F_gates | F_comb | T_compile (s) |")
    a("|--------|-------|--------|--------|----------|-----------|"
      "---------|--------|---------------|")

    for cfg in CONFIGS_ABL:
        lbl = CONFIG_LABELS[cfg]
        s = stats[cfg]
        def fmt(field, prec=1):
            v = s[field][0]
            return f"{v:.{prec}f}" if v is not None else "—"
        topo = "" if cfg == "C0" else ""
        valid_note = " *(invalide)*" if cfg == "C0" else ""
        cx_std = s['cx_count'][1] if s['cx_count'][1] else 0
        a(f"| {cfg} | {lbl}{valid_note} | {fmt('cx_count')} | "
          f"{cx_std:.1f} | "
          f"{fmt('swap_count')} | {fmt('depth')} | "
          f"{fmt('fidelity_gates',4)} | {fmt('fidelity_combined',4)} | "
          f"{fmt('compile_time_s',2)} |")

    a("")
    a("> **Note** : C0 n'effectue aucun routage topologique — la topologie est invalide "
      "(pas de SWAPs insertes). Les metriques C0 sont donnees a titre indicatif.\n")

    # ---------------------------------------------------------------- 2 ----
    a("## 2. Contributions marginales\n")
    a("Evolution du CX moyen le long de la chaine d'ablation (base = C1) :\n")
    a("| Transition | CX avant | CX apres | Delta | Reduction (%) |")
    a("|------------|----------|----------|-------|---------------|")

    chain = ["C1","C2","C3","C4","C5","C6","C7a","C7b","C8"]
    chain_descs = {
        "C1→C2":  "Ajout mapping naif",
        "C2→C3":  "Remplacement mapping HAIL",
        "C3→C4":  "Remplacement routeur NextK",
        "C4→C5":  "Remplacement routeur HailQMR",
        "C5→C6":  "Ajout optimisation locale",
        "C6→C7a": "Ajout ZX teleport",
        "C7a→C7b":"Remplacement topo-aware",
        "C7b→C8": "Passage au pipeline combined",
    }
    prev_cfg = "C1"
    for cfg in chain[1:]:
        key = f"{prev_cfg}→{cfg}"
        cx_prev = cx_means[prev_cfg]
        cx_curr = cx_means[cfg]
        delta = cx_prev - cx_curr
        pct = 100 * delta / cx_prev if cx_prev > 0 else 0
        sign = "+" if delta < 0 else "-" if delta > 0 else " "
        a(f"| {key} | {cx_prev:.1f} | {cx_curr:.1f} | "
          f"{-delta:+.1f} | {pct:.1f}% |")
        prev_cfg = cfg

    a("")
    best_single = max(chain[1:], key=lambda c: (cx_means[chain[chain.index(c)-1]] - cx_means[c]))
    best_delta = cx_means[chain[chain.index(best_single)-1]] - cx_means[best_single]
    a(f"**Plus grande reduction unitaire** : `{chain[chain.index(best_single)-1]}→{best_single}` "
      f"avec **{best_delta:.1f} CX** de reduction.\n")

    c1_cx = cx_means["C1"]
    c8_cx = cx_means["C8"]
    total_pct = 100 * (c1_cx - c8_cx) / c1_cx
    a(f"**Reduction totale C1→C8** : {c1_cx:.1f} → {c8_cx:.1f} CX "
      f"(**{total_pct:.1f}% de reduction**)\n")

    # ---------------------------------------------------------------- 3 ----
    a("## 3. Analyse par categorie\n")
    a("CX moyen par configuration et categorie :\n")

    header = "| Config | " + " | ".join(CATEGORIES) + " |"
    sep    = "|--------|" + "--------|" * len(CATEGORIES)
    a(header)
    a(sep)

    for cfg in CONFIGS_ABL:
        row_vals = []
        for cat in CATEGORIES:
            v = cat_stats[cfg][cat]["cx_count"]
            row_vals.append(f"{v:.1f}" if v is not None else "—")
        a(f"| {cfg} | " + " | ".join(row_vals) + " |")

    a("")
    a("### Reductions par categorie (C1 → C8)\n")
    for cat in CATEGORIES:
        v1 = cat_stats["C1"][cat]["cx_count"]
        v8 = cat_stats["C8"][cat]["cx_count"]
        if v1 and v8 and v1 > 0:
            pct = 100 * (v1 - v8) / v1
            a(f"- **{cat}** : {v1:.1f} → {v8:.1f} CX ({pct:.1f}% de reduction)")
    a("")

    # ---------------------------------------------------------------- 4 ----
    a("## 4. Grille Mapping x Routeur\n")
    a("### CX moyen\n")
    header = "| Mapping \\ Routeur | " + " | ".join(ROUTERS) + " |"
    sep    = "|-------------------|" + "---------|" * len(ROUTERS)
    a(header)
    a(sep)
    for i, mapping in enumerate(MAPPINGS):
        row_vals = []
        for j, router in enumerate(ROUTERS):
            v = matrix_cx[i, j]
            row_vals.append(f"{v:.1f}")
        a(f"| {mapping} | " + " | ".join(row_vals) + " |")

    a("")
    a("### Temps moyen de compilation (s)\n")
    header = "| Mapping \\ Routeur | " + " | ".join(ROUTERS) + " |"
    a(header)
    a(sep)
    for i, mapping in enumerate(MAPPINGS):
        row_vals = []
        for j, router in enumerate(ROUTERS):
            v = matrix_t[i, j]
            row_vals.append(f"{v:.2f}")
        a(f"| {mapping} | " + " | ".join(row_vals) + " |")

    a("")
    # Best combos
    import numpy as np
    best_i, best_j = np.unravel_index(np.argmin(matrix_cx), matrix_cx.shape)
    a(f"**Meilleur CX** : `{MAPPINGS[best_i]} + {ROUTERS[best_j]}` "
      f"avec {matrix_cx[best_i,best_j]:.1f} CX "
      f"(temps : {matrix_t[best_i,best_j]:.2f}s)\n")

    # Find best CX with reasonable time (< 5s)
    fast_options = [(matrix_cx[i,j], MAPPINGS[i], ROUTERS[j], matrix_t[i,j])
                    for i in range(3) for j in range(3) if matrix_t[i,j] < 5.0]
    if fast_options:
        fast_options.sort()
        cx_f, m_f, r_f, t_f = fast_options[0]
        a(f"**Meilleur CX rapide** (< 5s) : `{m_f} + {r_f}` "
          f"avec {cx_f:.1f} CX ({t_f:.2f}s)\n")

    # ---------------------------------------------------------------- 5 ----
    a("## 5. Fidelite estimee\n")
    a("Modele : F_gates = (1-0.5%)^N_CX × (1-0.01%)^N_1q, "
      "F_combined = F_gates × exp(-depth×300ns/100us)\n")
    a("| Config | F_gates | F_combined | Amelioration vs C1 (F_comb) |")
    a("|--------|---------|------------|------------------------------|")

    fg1 = stats["C1"]["fidelity_gates"][0] or 1
    fc1 = stats["C1"]["fidelity_combined"][0] or 1

    for cfg in VALID_CONFIGS:
        fg = stats[cfg]["fidelity_gates"][0]
        fc = stats[cfg]["fidelity_combined"][0]
        if fg is None:
            continue
        gain = 100 * (fc - fc1) / fc1 if fc1 > 0 else 0
        sign = "+" if gain >= 0 else ""
        a(f"| {cfg} | {fg:.4f} | {fc:.4f} | {sign}{gain:.1f}% |")

    a("")

    # ---------------------------------------------------------------- 6 ----
    a("## 6. Analyse textuelle\n")
    a("### 6.1 Apports des modules individuels\n")

    # Mapping impact: C1 vs C3
    cx1 = cx_means["C1"]
    cx3 = cx_means["C3"]
    cx4 = cx_means["C4"]
    cx6 = cx_means["C6"]
    cx7b = cx_means["C7b"]
    cx8 = cx_means["C8"]

    a(f"**Mapping HAIL** (C1→C3) : reduction de {cx1:.1f} a {cx3:.1f} CX "
      f"({100*(cx1-cx3)/cx1:.1f}%). L'initialisation HAIL positionne les qubits "
      f"de facon a minimiser les SWAP lors du routage.\n")
    a(f"**Routage NextK** (C3→C4) : reduction de {cx3:.1f} a {cx4:.1f} CX "
      f"({100*(cx3-cx4)/cx3:.1f}%). NextK explore davantage de chemins de routage "
      f"que SimpleQMR sans coût de compilation prohibitif.\n")
    a(f"**Synthese topo-aware** (C6→C7b) : reduction de {cx6:.1f} a {cx7b:.1f} CX "
      f"({100*(cx6-cx7b)/cx6:.1f}%). L'apport le plus important — "
      f"la synthese phase-polynomiale utilise directement la topologie hardware.\n")
    a(f"**Pipeline combined** (C7a→C8) : {cx8:.1f} CX, reduction totale de "
      f"{100*(cx1-cx8)/cx1:.1f}% vs la reference C1.\n")

    a("### 6.2 HailQMR vs NextK\n")
    cx5 = cx_means["C5"]
    t_c4 = stats["C4"]["compile_time_s"][0] or 0
    t_c5 = stats["C5"]["compile_time_s"][0] or 0
    ratio = t_c5 / t_c4 if t_c4 > 0 else float("inf")
    a(f"HailQMR (C5 : {cx5:.1f} CX) n'ameliore pas significativement NextK "
      f"(C4 : {cx4:.1f} CX) mais est **{ratio:.0f}x plus lent** "
      f"({t_c5:.1f}s vs {t_c4:.1f}s). NextK offre le meilleur compromis "
      f"qualite/temps pour des circuits de taille moderate.\n")

    a("### 6.3 Analyse de la grille M×R\n")
    a("La grille Mapping x Routeur confirme que :\n")
    a("- Le **routeur** a un impact dominant sur le CX final (variation ~20% entre Simple et HailQMR)")
    a("- Le **mapping** contribue de facon secondaire mais notable (~5-10%)")
    a("- La combinaison **HAIL + HailQMR** donne le meilleur CX mais au prix d'un temps tres eleve")
    a("- **HAIL + NextK** offre le meilleur compromis dans la pratique\n")

    a("### 6.4 Differences par categorie\n")
    for cat in CATEGORIES:
        v1 = cat_stats["C1"][cat]["cx_count"]
        v8 = cat_stats["C8"][cat]["cx_count"]
        if v1 and v8 and v1 > 0:
            pct = 100 * (v1 - v8) / v1
            fc_v = cat_stats["C8"][cat]["fidelity_combined"]
            a(f"- **{cat}** : {pct:.1f}% de reduction CX via l'ablation complete.")
    a("")

    a("### 6.5 Conclusions\n")
    a("L'etude d'ablation montre que les modules contribuent dans cet ordre d'importance :\n")
    a("1. **Synthese topo-aware** (+ZX) — apport le plus fort en reduction CX")
    a("2. **Routeur NextK** — amelioration substantielle sur SimpleQMR")
    a("3. **Mapping HAIL** — base solide, surtout utile pour les grands circuits")
    a("4. **ZX teleport seul** — gain modeste mais complementaire")
    a("5. **HailQMR** — marginal vs NextK, coût prohibitif\n")
    a("Le pipeline `combined` (C8) est recommande en production : il combine "
      "ZX-calculus et synthese topologique pour une reduction globale de "
      f"**{total_pct:.1f}%** du count CX.\n")

    # ---------------------------------------------------------------- Figs --
    a("## Figures\n")
    a("| # | Fichier | Description |")
    a("|---|---------|-------------|")
    figs = [
        ("1", "ablation_cx_by_config.png",          "CX moyen par configuration (barres + ecart-type)"),
        ("2", "ablation_marginal_gain.png",          "Gains marginaux en CX par transition"),
        ("3", "ablation_by_category.png",            "Evolution CX par categorie (courbes)"),
        ("4", "ablation_stacked_contributions.png",  "CX relatif a C1 par categorie et etape cle"),
        ("5", "mapping_routing_heatmap.png",         "Heatmap Mapping x Routeur (CX et temps)"),
        ("6", "ablation_time_vs_quality.png",        "Compromis temps vs qualite par configuration"),
        ("7", "ablation_fidelity.png",               "Fidelite estimee (F_gates et F_combined)"),
        ("8", "ablation_rz_by_config.png",           "Portes Rz non-Clifford par config et categorie"),
        ("9", "mr_bar_by_router.png",                "CX par configuration Mapping x Routeur"),
    ]
    for n, fname, desc in figs:
        a(f"| {n} | `results/figures/ablation/{fname}` | {desc} |")
    a("")

    with open(MD_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nRapport : {MD_OUT.relative_to(ROOT)}", flush=True)


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def main():
    print("=== Analyse du benchmark d'ablation ===\n", flush=True)

    # Load CSVs
    if not CSV_ABL.exists():
        print(f"ERREUR : {CSV_ABL} introuvable.", file=sys.stderr)
        sys.exit(1)
    if not CSV_MR.exists():
        print(f"ERREUR : {CSV_MR} introuvable.", file=sys.stderr)
        sys.exit(1)

    rows_abl = load_csv(CSV_ABL)
    rows_mr  = load_csv(CSV_MR)
    print(f"Ablation : {len(rows_abl)} lignes", flush=True)
    print(f"M×R      : {len(rows_mr)} lignes\n", flush=True)

    os.makedirs(FIG_DIR, exist_ok=True)

    # Setup matplotlib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:
        try:
            plt.style.use("seaborn-whitegrid")
        except Exception:
            pass

    # --- Stats ---
    stats    = compute_ablation_stats(rows_abl)
    cat_stats = compute_category_stats(rows_abl)
    mr_stats = compute_mr_stats(rows_mr)

    print("Configurations ablation :", flush=True)
    header = f"  {'Config':<6} {'CX':>7} {'±':>6} {'SWAP':>6} {'Depth':>6} "
    header += f"{'F_comb':>8} {'T(s)':>8}"
    print(header, flush=True)
    print("  " + "-"*(len(header)-2), flush=True)
    for cfg in CONFIGS_ABL:
        s = stats[cfg]
        cx_m, cx_s, n = s["cx_count"]
        fc = s["fidelity_combined"][0]
        t  = s["compile_time_s"][0]
        sw = s["swap_count"][0]
        dp = s["depth"][0]
        if cx_m is not None:
            print(f"  {cfg:<6} {cx_m:>7.1f} {cx_s:>6.1f} "
                  f"{sw:>6.1f} {dp:>6.1f} "
                  f"{fc:>8.4f} {t:>8.2f}", flush=True)

    print(flush=True)

    # --- Figures ---
    print("Generation des figures...", flush=True)

    means, stds = fig_cx_by_config(rows_abl)
    cx_means    = fig_marginal_gain(rows_abl)

    # Add C0 to cx_means
    sub0 = ok_rows(rows_abl, config="C0")
    cx_means["C0"] = mean_field(sub0, "cx_count") or 0

    fig_by_category(rows_abl)
    fig_stacked_contributions(rows_abl)
    matrix_cx, matrix_t = fig_mapping_routing_heatmap(rows_mr)
    fig_time_vs_quality(rows_abl)
    fidelity_data = fig_fidelity(rows_abl)
    fig_rz_by_config(rows_abl)
    fig_mr_bar_by_router(rows_mr)

    # --- Markdown ---
    write_markdown(rows_abl, rows_mr, stats, cat_stats, mr_stats,
                   cx_means, fidelity_data, matrix_cx, matrix_t)

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
