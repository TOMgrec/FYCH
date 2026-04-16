#!/usr/bin/env python
"""
Compute estimated fidelities on benchmark_final_v2.csv results.
Adds fidelity_gates and fidelity_combined columns.
Generates fidelity_by_category.png.

Usage:
    python benchmarks/compute_fidelity.py
"""
from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent.parent
CSV_IN = ROOT / "results" / "benchmark_final_v2.csv"
CSV_OUT = ROOT / "results" / "benchmark_final_v2_with_fidelity.csv"
FIG_DIR = ROOT / "results" / "figures"

# IBM typical error rates
EPS_2Q = 0.005       # 0.5% per CX
EPS_1Q = 0.0001      # 0.01% per 1-qubit gate
T_CX_NS = 300        # ~300 ns per depth layer
T2_NS = 100_000      # T2 ~ 100 us

PIPELINES = ["baseline", "zx_pre", "topo_aware", "combined", "auto", "qiskit_opt3"]
CATEGORIES = ["ML", "CT", "QAOA", "Trotter"]

PIPE_COLORS = {
    "baseline":    "#888888",
    "zx_pre":      "#5B9BD5",
    "topo_aware":  "#2E75B6",
    "combined":    "#70AD47",
    "auto":        "#ED7D31",
    "qiskit_opt3": "#C00000",
}
PIPE_LABELS = {
    "baseline":    "Baseline",
    "zx_pre":      "ZX pre",
    "topo_aware":  "Topo-aware",
    "combined":    "Combined",
    "auto":        "Auto",
    "qiskit_opt3": "Qiskit opt=3",
}


def sf(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def compute_fidelities(gate_count, cx_count, depth):
    n_2q = cx_count
    n_1q = max(0, gate_count - cx_count)
    f_gates = (1 - EPS_2Q) ** n_2q * (1 - EPS_1Q) ** n_1q
    t_exec_ns = depth * T_CX_NS
    decoherence = math.exp(-t_exec_ns / T2_NS)
    f_combined = f_gates * decoherence
    return round(f_gates, 6), round(f_combined, 6)


def main():
    print("=== Calcul de fidelite sur benchmark_final_v2 ===\n", flush=True)

    # Read
    rows = []
    with open(CSV_IN, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"Lignes lues : {len(rows)}", flush=True)

    # Compute fidelities
    out_fields = list(rows[0].keys()) + ["fidelity_gates", "fidelity_combined"]
    n_computed = 0
    for r in rows:
        if r.get("status") != "OK":
            r["fidelity_gates"] = ""
            r["fidelity_combined"] = ""
            continue
        gc = sf(r.get("gate_count"))
        cx = sf(r.get("cx_count"))
        dp = sf(r.get("depth"))
        if gc is not None and cx is not None and dp is not None:
            fg, fc = compute_fidelities(int(gc), int(cx), int(dp))
            r["fidelity_gates"] = fg
            r["fidelity_combined"] = fc
            n_computed += 1
        else:
            r["fidelity_gates"] = ""
            r["fidelity_combined"] = ""

    print(f"Fidelites calculees : {n_computed}", flush=True)

    # Write
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"Ecrit : {CSV_OUT.name}", flush=True)

    # --- Statistics ---
    print(f"\nFIDELITE PAR CATEGORIE (moyenne, lignes OK)\n", flush=True)
    header = (f"{'Categorie':<10} {'Pipeline':<14} {'N':>3} "
              f"{'F_gates':>10} {'F_combined':>12}")
    print(header, flush=True)
    print("-" * len(header), flush=True)

    best_per_cat = {}
    for cat in CATEGORIES:
        for p in PIPELINES:
            fgs = [sf(r["fidelity_gates"]) for r in rows
                   if r["category"] == cat and r["pipeline"] == p
                   and r["status"] == "OK" and r["fidelity_gates"] != ""]
            fcs = [sf(r["fidelity_combined"]) for r in rows
                   if r["category"] == cat and r["pipeline"] == p
                   and r["status"] == "OK" and r["fidelity_combined"] != ""]
            fgs = [v for v in fgs if v is not None]
            fcs = [v for v in fcs if v is not None]
            if not fcs:
                continue
            fg_m = mean(fgs)
            fc_m = mean(fcs)
            print(f"{cat:<10} {p:<14} {len(fcs):>3} "
                  f"{fg_m:>10.6f} {fc_m:>12.6f}", flush=True)
            if p != "qiskit_opt3":
                if cat not in best_per_cat or fc_m > best_per_cat[cat][2]:
                    best_per_cat[cat] = (p, fg_m, fc_m)

    print(f"\nMEILLEUR PIPELINE PAR CATEGORIE (F_combined)\n", flush=True)
    for cat in CATEGORIES:
        if cat in best_per_cat:
            p, fg, fc = best_per_cat[cat]
            print(f"  {cat:<8}: {p:<12} F_gates={fg:.6f}  "
                  f"F_combined={fc:.6f}", flush=True)

    # --- Figure ---
    print(f"\nGeneration du graphique...", flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:
        try:
            plt.style.use("seaborn-whitegrid")
        except Exception:
            pass

    os.makedirs(FIG_DIR, exist_ok=True)

    cats_with_data = []
    for cat in CATEGORIES:
        if any(r["category"] == cat and r["status"] == "OK"
               and r.get("fidelity_combined", "") != "" for r in rows):
            cats_with_data.append(cat)

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(cats_with_data))
    width = 0.12
    offsets = np.arange(len(PIPELINES)) - (len(PIPELINES) - 1) / 2

    for i, p in enumerate(PIPELINES):
        means = []
        for cat in cats_with_data:
            vals = [sf(r["fidelity_combined"]) for r in rows
                    if r["category"] == cat and r["pipeline"] == p
                    and r["status"] == "OK" and r["fidelity_combined"] != ""]
            vals = [v for v in vals if v is not None]
            means.append(mean(vals) if vals else 0)
        ax.bar(x + offsets[i] * width, means, width,
               label=PIPE_LABELS[p], color=PIPE_COLORS[p],
               edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Categorie", fontsize=12)
    ax.set_ylabel("F_combined moyen", fontsize=12)
    ax.set_title("Fidelite estimee (portes + decoherence) "
                 "\u2014 T2=100\u03bcs, \u03b5_CX=0.5%", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(cats_with_data, fontsize=11)
    ax.legend(fontsize=9, ncol=3)
    ax.tick_params(labelsize=10)
    fig.tight_layout()
    out_fig = FIG_DIR / "fidelity_by_category.png"
    fig.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out_fig.relative_to(ROOT)}", flush=True)
    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
