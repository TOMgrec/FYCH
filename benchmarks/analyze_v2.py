#!/usr/bin/env python
"""
Analyse du benchmark final v2 (avec QAOA).
Statistiques + graphiques a partir de benchmark_final_v2.csv.

Usage:
    python -m benchmarks.analyze_v2
"""
from __future__ import annotations

import csv
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent.parent
CSV_V2 = ROOT / "results" / "benchmark_final_v2.csv"
FIG_DIR = ROOT / "results" / "figures"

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


def load_csv(path: Path) -> list[dict]:
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sf(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def fmt_as(vals: list[float]) -> str:
    if not vals:
        return "N/A"
    m = mean(vals)
    s = stdev(vals) if len(vals) > 1 else 0
    return f"{m:.0f}\u00b1{s:.0f}"


def build_data(rows: list[dict]) -> dict:
    data: dict[str, dict[str, list[dict]]] = {
        cat: {p: [] for p in PIPELINES} for cat in CATEGORIES
    }
    for r in rows:
        cat, pip = r.get("category", ""), r.get("pipeline", "")
        if cat in data and pip in data[cat] and r.get("status") == "OK":
            data[cat][pip].append(r)
    return data


def get_vals(data, cat, pip, metric):
    return [v for r in data[cat][pip] if (v := sf(r.get(metric))) is not None]


def paired_delta(data, cat, pip, ref_pip):
    """Compute mean paired delta% of pip vs ref_pip on common circuits."""
    ref_cx = {}
    for r in data[cat][ref_pip]:
        v = sf(r["cx_count"])
        if v is not None:
            ref_cx[r["circuit_name"]] = v
    deltas = []
    for r in data[cat][pip]:
        cx = sf(r["cx_count"])
        rv = ref_cx.get(r["circuit_name"])
        if cx is not None and rv is not None and rv > 0:
            deltas.append((cx - rv) / rv * 100)
    return mean(deltas) if deltas else None


# ===================================================================
# Statistics
# ===================================================================

def print_category_table(data, rows, cat):
    n_circ = len({r["circuit_name"] for p in PIPELINES for r in data[cat][p]})
    if n_circ == 0:
        print(f"\n=== {cat} : aucun resultat OK ===", flush=True)
        return

    print(f"\n=== {cat} ({n_circ} circuits) ===", flush=True)
    header = (f"{'Pipeline':<14} {'N_OK':>4} {'Gates(avg+-std)':<16} "
              f"{'CX(avg+-std)':<16} {'Rz_nc(avg+-std)':<16} "
              f"{'Depth(avg+-std)':<16} {'Time(s)':>8} "
              f"{'dCX%base':>9} {'dCX%Qisk':>9}")
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for p in PIPELINES:
        recs = data[cat][p]
        n_ok = len(recs)
        if not recs:
            print(f"{p:<14} {0:>4} {'N/A':<16}", flush=True)
            continue

        cxs = get_vals(data, cat, p, "cx_count")
        gates = get_vals(data, cat, p, "gate_count")
        rzs = get_vals(data, cat, p, "rz_nonclifford")
        depths = get_vals(data, cat, p, "depth")
        times = get_vals(data, cat, p, "compile_time_s")

        t_m = mean(times) if times else 0

        db = "ref" if p == "baseline" else None
        if db is None:
            v = paired_delta(data, cat, p, "baseline")
            db = f"{v:+.1f}%" if v is not None else "N/A"

        dq = "ref" if p == "qiskit_opt3" else None
        if dq is None:
            v = paired_delta(data, cat, p, "qiskit_opt3")
            dq = f"{v:+.1f}%" if v is not None else "N/A"

        print(f"{p:<14} {n_ok:>4} {fmt_as(gates):<16} "
              f"{fmt_as(cxs):<16} {fmt_as(rzs):<16} "
              f"{fmt_as(depths):<16} {t_m:>8.1f} "
              f"{db:>9} {dq:>9}", flush=True)


def print_ml_fidelity(data, rows):
    print(f"\n{'='*100}", flush=True)
    print("  ML PAR NIVEAU DE FIDELITE", flush=True)
    print(f"{'='*100}", flush=True)

    for fid in ["f80", "f90", "f95"]:
        fid_ok = [r for r in rows if r["category"] == "ML"
                  and f"_{fid}/" in r["circuit_name"] and r["status"] == "OK"]
        n_circ = len({r["circuit_name"] for r in fid_ok})
        if n_circ == 0:
            continue

        print(f"\n--- ML {fid} ({n_circ} circuits) ---", flush=True)
        header = f"{'Pipeline':<14} {'N':>3} {'CX(avg+-std)':<16} {'Rz_nc(avg+-std)':<16} {'dCX%base':>9}"
        print(header, flush=True)
        print("-" * len(header), flush=True)

        base_cx: dict[str, float] = {}
        for r in fid_ok:
            if r["pipeline"] == "baseline":
                v = sf(r["cx_count"])
                if v is not None:
                    base_cx[r["circuit_name"]] = v

        for p in PIPELINES:
            precs = [r for r in fid_ok if r["pipeline"] == p]
            if not precs:
                continue
            cxs = [v for r in precs if (v := sf(r["cx_count"])) is not None]
            rzs = [v for r in precs if (v := sf(r.get("rz_nonclifford"))) is not None]

            if p == "baseline":
                dcx = "ref"
            else:
                deltas = []
                for r in precs:
                    cx = sf(r["cx_count"])
                    b = base_cx.get(r["circuit_name"])
                    if cx is not None and b is not None and b > 0:
                        deltas.append((cx - b) / b * 100)
                dcx = f"{mean(deltas):+.1f}%" if deltas else "N/A"

            print(f"{p:<14} {len(precs):>3} {fmt_as(cxs):<16} {fmt_as(rzs):<16} {dcx:>9}", flush=True)


def print_detail_table(rows, cat, prefix_filter=None):
    """Print per-circuit detail table for a category."""
    ok = [r for r in rows if r["category"] == cat and r["status"] == "OK"]
    if prefix_filter:
        ok = [r for r in ok if r["circuit_name"].startswith(prefix_filter)]

    all_cat = [r for r in rows if r["category"] == cat]
    if prefix_filter:
        all_cat = [r for r in all_cat if r["circuit_name"].startswith(prefix_filter)]

    names = sorted({r["circuit_name"] for r in all_cat},
                   key=lambda n: sf(next((r["n_cx_before"] for r in all_cat
                                          if r["circuit_name"] == n), "0")) or 0)

    show_pipes = ["baseline", "topo_aware", "combined", "auto", "qiskit_opt3"]
    header = (f"{'Circuit':<35} {'n_q':>3} {'CX_bef':>6} "
              + " ".join(f"{p[:5]:>6}" for p in show_pipes)
              + f" {'dtopo%b':>8} {'dtopo%q':>8} {'best':<10}")
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for cname in names:
        crecs_ok = {r["pipeline"]: r for r in ok if r["circuit_name"] == cname}
        crecs_all = {r["pipeline"]: r for r in all_cat if r["circuit_name"] == cname}
        any_rec = next(iter(crecs_all.values()))
        nq = any_rec["n_qubits"]
        cx_bef = any_rec["n_cx_before"]

        vals = {}
        for p in show_pipes:
            if p in crecs_ok:
                vals[p] = sf(crecs_ok[p]["cx_count"])
            else:
                # Check status for display
                if p in crecs_all:
                    s = crecs_all[p].get("status", "")
                    if "TIMEOUT" in s:
                        vals[p] = "TO"
                    else:
                        vals[p] = "ERR"
                else:
                    vals[p] = "-"

        b = vals.get("baseline")
        t_val = vals.get("topo_aware")
        q = vals.get("qiskit_opt3")

        if isinstance(t_val, (int, float)) and isinstance(b, (int, float)) and b > 0:
            dtb = f"{(t_val - b) / b * 100:+.0f}%"
        else:
            dtb = "N/A"

        if isinstance(t_val, (int, float)) and isinstance(q, (int, float)) and q > 0:
            dtq = f"{(t_val - q) / q * 100:+.0f}%"
        else:
            dtq = "N/A"

        # Best project pipeline
        proj = {p: vals[p] for p in ["baseline", "topo_aware", "combined", "auto"]
                if isinstance(vals.get(p), (int, float))}
        best = min(proj, key=proj.get) if proj else "N/A"

        def fv(v):
            if isinstance(v, (int, float)):
                return f"{v:.0f}"
            return str(v) if v else "-"

        short = cname
        for pref in ["CT/Fast/", "QAOA/", "Trotter/"]:
            short = short.replace(pref, "")
        short = short.replace("_before", "").replace(".qasm", "")

        print(f"{short:<35} {nq:>3} {cx_bef:>6} "
              + " ".join(f"{fv(vals.get(p)):>6}" for p in show_pipes)
              + f" {dtb:>8} {dtq:>8} {best:<10}", flush=True)


def print_best_per_cat(data):
    print(f"\n{'='*100}", flush=True)
    print("  MEILLEUR PIPELINE PAR CATEGORIE (metrique : CX moyen)", flush=True)
    print(f"{'='*100}", flush=True)

    header = f"{'Categorie':<10} {'Meilleur':<12} {'N':>3} {'CX moy':>7} {'dCX%base':>9} {'dCX%Qisk':>9} {'Rz_nc moy':>10}"
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for cat in CATEGORIES:
        best_p, best_cx = None, float("inf")
        for p in PIPELINES:
            if p == "qiskit_opt3":
                continue
            cxs = get_vals(data, cat, p, "cx_count")
            if cxs and mean(cxs) < best_cx:
                best_cx = mean(cxs)
                best_p = p

        if best_p is None:
            print(f"{cat:<10} {'N/A':<12}", flush=True)
            continue

        n_ok = len(data[cat][best_p])
        rzs = get_vals(data, cat, best_p, "rz_nonclifford")
        rz_m = mean(rzs) if rzs else 0

        db = paired_delta(data, cat, best_p, "baseline")
        dq = paired_delta(data, cat, best_p, "qiskit_opt3")
        db_s = f"{db:+.1f}%" if db is not None else "ref"
        dq_s = f"{dq:+.1f}%" if dq is not None else "N/A"

        print(f"{cat:<10} {best_p:<12} {n_ok:>3} {best_cx:>7.0f} {db_s:>9} {dq_s:>9} {rz_m:>10.0f}", flush=True)


# ===================================================================
# Figures
# ===================================================================

def make_figures(rows, data):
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

    # --- 3.1 CX by pipeline and category ---
    fig, ax = plt.subplots(figsize=(16, 6))
    cats = [c for c in CATEGORIES if any(data[c][p] for p in PIPELINES)]
    x = np.arange(len(cats))
    width = 0.12
    offsets = np.arange(len(PIPELINES)) - (len(PIPELINES) - 1) / 2

    for i, p in enumerate(PIPELINES):
        means = []
        for cat in cats:
            # For fair comparison: only circuits where topo_aware is OK
            topo_names = {r["circuit_name"] for r in data[cat]["topo_aware"]}
            vals = [sf(r["cx_count"]) for r in data[cat][p]
                    if r["circuit_name"] in topo_names and sf(r["cx_count"]) is not None]
            means.append(mean(vals) if vals else 0)
        ax.bar(x + offsets[i] * width, means, width,
               label=PIPE_LABELS[p], color=PIPE_COLORS[p],
               edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Categorie", fontsize=12)
    ax.set_ylabel("CX moyen (portes 2-qubits)", fontsize=12)
    ax.set_title("Nombre moyen de portes 2-qubits apres transpilation", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=11)
    ax.legend(fontsize=10, ncol=3, loc="upper left")
    ax.tick_params(labelsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cx_by_pipeline_category.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  [MAJ] cx_by_pipeline_category.png", flush=True)

    # --- 3.2 Delta CX% vs Qiskit ---
    fig, ax = plt.subplots(figsize=(16, 6))
    proj_pipes = [p for p in PIPELINES if p != "qiskit_opt3"]
    x = np.arange(len(cats))

    for i, p in enumerate(proj_pipes):
        deltas_by_cat = []
        for cat in cats:
            v = paired_delta(data, cat, p, "qiskit_opt3")
            deltas_by_cat.append(v if v is not None else 0)

        bars = ax.bar(x + (i - (len(proj_pipes) - 1) / 2) * 0.15,
                      deltas_by_cat, 0.14,
                      label=PIPE_LABELS[p], color=PIPE_COLORS[p],
                      edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, deltas_by_cat):
            color = "#006600" if val < 0 else "#CC0000"
            va = "bottom" if val >= 0 else "top"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{val:+.0f}%", ha="center", va=va,
                    fontsize=7, color=color, fontweight="bold")

    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.set_xlabel("Categorie", fontsize=12)
    ax.set_ylabel("Delta CX% vs Qiskit opt=3", fontsize=12)
    ax.set_title("Reduction CX par rapport a Qiskit opt=3", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=11)
    ax.legend(fontsize=9, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "delta_cx_vs_qiskit.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  [MAJ] delta_cx_vs_qiskit.png", flush=True)

    # --- 3.3 Rz reduction ML (unchanged logic) ---
    fig, ax = plt.subplots(figsize=(10, 5))
    rz_means = []
    for p in PIPELINES:
        vals = get_vals(data, "ML", p, "rz_nonclifford")
        rz_means.append(mean(vals) if vals else 0)
    bars = ax.bar(range(len(PIPELINES)), rz_means,
                  color=[PIPE_COLORS[p] for p in PIPELINES],
                  edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, rz_means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                f"{val:.0f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(PIPELINES)))
    ax.set_xticklabels([PIPE_LABELS[p] for p in PIPELINES], fontsize=10, rotation=15)
    ax.set_ylabel("Rz non-Clifford moyen", fontsize=12)
    ax.set_title("ML : Rz non-Clifford apres transpilation (24 circuits)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rz_reduction_ml.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  [=]   rz_reduction_ml.png", flush=True)

    # --- 3.4 CX vs fidelity ML (unchanged logic) ---
    fig, ax = plt.subplots(figsize=(10, 6))
    fids = ["f80", "f90", "f95"]
    for p in PIPELINES:
        ys = []
        for fid in fids:
            vals = [sf(r["cx_count"]) for r in data["ML"][p]
                    if f"_{fid}/" in r["circuit_name"] and sf(r["cx_count"]) is not None]
            ys.append(mean(vals) if vals else None)
        if any(y is not None for y in ys):
            ax.plot(fids, ys, "o-", label=PIPE_LABELS[p],
                    color=PIPE_COLORS[p], linewidth=2, markersize=6)
    ax.set_xlabel("Fidelite", fontsize=12)
    ax.set_ylabel("CX moyen (portes 2-qubits)", fontsize=12)
    ax.set_title("ML : CX moyen par niveau de fidelite", fontsize=13)
    ax.legend(fontsize=10)
    ax.tick_params(labelsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cx_vs_fidelity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  [=]   cx_vs_fidelity.png", flush=True)

    # --- 3.5 Compile time scatter (updated with QAOA) ---
    fig, ax = plt.subplots(figsize=(10, 8))
    cat_colors = {"ML": "#2E75B6", "CT": "#70AD47", "QAOA": "#ED7D31", "Trotter": "#C00000"}

    for cat in cats:
        qisk_times = {}
        for r in data[cat]["qiskit_opt3"]:
            v = sf(r["compile_time_s"])
            if v is not None:
                qisk_times[r["circuit_name"]] = v

        proj_pipes_ok = [p for p in PIPELINES if p != "qiskit_opt3"]
        xs, ys = [], []
        for cname, qt_val in qisk_times.items():
            best_t = None
            for p in proj_pipes_ok:
                for r in data[cat][p]:
                    if r["circuit_name"] == cname:
                        v = sf(r["compile_time_s"])
                        if v is not None and (best_t is None or v < best_t):
                            best_t = v
            if best_t is not None and qt_val > 0:
                xs.append(qt_val)
                ys.append(best_t)
        if xs:
            ax.scatter(xs, ys, label=cat, color=cat_colors.get(cat, "gray"),
                       alpha=0.7, s=40, edgecolors="white", linewidth=0.5)

    lims = [0.01, 1000]
    ax.plot(lims, lims, "--", color="gray", linewidth=0.8, label="y = x")
    ax.plot(lims, [v * 100 for v in lims], "--", color="#CCCCCC",
            linewidth=0.8, label="y = 100x")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Temps Qiskit opt=3 (s)", fontsize=12)
    ax.set_ylabel("Temps meilleur pipeline projet (s)", fontsize=12)
    ax.set_title("Temps de compilation : projet vs Qiskit", fontsize=13)
    ax.legend(fontsize=10)
    ax.tick_params(labelsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "compile_time_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  [MAJ] compile_time_comparison.png", flush=True)

    # --- 3.6 CT detail (unchanged logic) ---
    ct_ok = [r for r in rows if r["category"] == "CT" and r["status"] == "OK"
             and r["circuit_name"].startswith("CT/Fast/")]
    ct_names = sorted({r["circuit_name"] for r in ct_ok},
                      key=lambda n: sf(next((r["n_cx_before"] for r in ct_ok
                                             if r["circuit_name"] == n), "0")) or 0)
    if ct_names:
        fig, ax = plt.subplots(figsize=(12, max(6, len(ct_names) * 0.45)))
        y_pos = np.arange(len(ct_names))
        bar_h = 0.25
        show_pipes = ["baseline", "topo_aware", "qiskit_opt3"]
        for j, p in enumerate(show_pipes):
            vals = []
            for cname in ct_names:
                rec = next((r for r in ct_ok if r["circuit_name"] == cname
                            and r["pipeline"] == p), None)
                vals.append(sf(rec["cx_count"]) if rec else 0)
            ax.barh(y_pos + (j - 1) * bar_h, vals, bar_h,
                    label=PIPE_LABELS[p], color=PIPE_COLORS[p],
                    edgecolor="white", linewidth=0.5)
        labels = [n.replace("CT/Fast/", "").replace("_before", "") for n in ct_names]
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("CX (portes 2-qubits)", fontsize=12)
        ax.set_title("CT : CX par circuit (baseline vs topo-aware vs Qiskit)", fontsize=13)
        ax.legend(fontsize=10, loc="lower right")
        ax.invert_yaxis()
        fig.tight_layout()
        fig.savefig(FIG_DIR / "ct_detail_by_circuit.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  [=]   ct_detail_by_circuit.png", flush=True)

    # --- 3.7 QAOA detail (NEW) ---
    qaoa_all = [r for r in rows if r["category"] == "QAOA"]
    qaoa_ok = [r for r in qaoa_all if r["status"] == "OK"]
    qaoa_names = sorted({r["circuit_name"] for r in qaoa_all},
                        key=lambda n: sf(next((r["n_cx_before"] for r in qaoa_all
                                               if r["circuit_name"] == n), "0")) or 0)
    if qaoa_names:
        fig, ax = plt.subplots(figsize=(12, max(4, len(qaoa_names) * 0.55)))
        y_pos = np.arange(len(qaoa_names))
        bar_h = 0.25
        show_pipes = ["baseline", "topo_aware", "qiskit_opt3"]
        for j, p in enumerate(show_pipes):
            vals = []
            for cname in qaoa_names:
                rec = next((r for r in qaoa_ok if r["circuit_name"] == cname
                            and r["pipeline"] == p), None)
                vals.append(sf(rec["cx_count"]) if rec else 0)
            ax.barh(y_pos + (j - 1) * bar_h, vals, bar_h,
                    label=PIPE_LABELS[p], color=PIPE_COLORS[p],
                    edgecolor="white", linewidth=0.5)

        # Annotate TO/ERR
        for idx, cname in enumerate(qaoa_names):
            for j, p in enumerate(show_pipes):
                rec_ok = next((r for r in qaoa_ok if r["circuit_name"] == cname
                               and r["pipeline"] == p), None)
                if rec_ok is None:
                    rec_any = next((r for r in qaoa_all if r["circuit_name"] == cname
                                    and r["pipeline"] == p), None)
                    if rec_any:
                        s = rec_any.get("status", "")
                        label = "TO" if "TIMEOUT" in s else "ERR"
                        ax.text(2, idx + (j - 1) * bar_h, label,
                                fontsize=7, va="center", color="#CC0000", fontweight="bold")

        labels = [n.replace("QAOA/", "").replace(".qasm", "") for n in qaoa_names]
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("CX (portes 2-qubits)", fontsize=12)
        ax.set_title("QAOA : CX par circuit (baseline vs topo-aware vs Qiskit)", fontsize=13)
        ax.legend(fontsize=10, loc="lower right")
        ax.invert_yaxis()
        fig.tight_layout()
        fig.savefig(FIG_DIR / "qaoa_detail_by_circuit.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  [NEW] qaoa_detail_by_circuit.png", flush=True)

    # --- 3.8 QAOA delta vs Qiskit (NEW) ---
    qaoa_topo = {r["circuit_name"]: sf(r["cx_count"])
                 for r in data["QAOA"]["topo_aware"]}
    qaoa_qisk = {r["circuit_name"]: sf(r["cx_count"])
                 for r in data["QAOA"]["qiskit_opt3"]}
    common = sorted([n for n in qaoa_topo if n in qaoa_qisk
                     and qaoa_topo[n] is not None and qaoa_qisk[n] is not None],
                    key=lambda n: sf(next((r["n_cx_before"] for r in qaoa_all
                                           if r["circuit_name"] == n), "0")) or 0)
    if common:
        fig, ax = plt.subplots(figsize=(10, 5))
        deltas = [(qaoa_topo[n] - qaoa_qisk[n]) / qaoa_qisk[n] * 100
                  for n in common]
        labels = [n.replace("QAOA/", "").replace(".qasm", "") for n in common]
        colors = ["#70AD47" if d < 0 else "#C00000" for d in deltas]
        bars = ax.bar(range(len(common)), deltas, color=colors,
                      edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, deltas):
            va = "bottom" if val >= 0 else "top"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{val:+.1f}%", ha="center", va=va,
                    fontsize=9, fontweight="bold")
        ax.axhline(y=0, color="black", linewidth=0.8)
        ax.set_xticks(range(len(common)))
        ax.set_xticklabels(labels, fontsize=8, rotation=25, ha="right")
        ax.set_ylabel("Delta CX% vs Qiskit opt=3", fontsize=12)
        ax.set_title("QAOA : reduction CX de topo-aware vs Qiskit opt=3", fontsize=13)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "qaoa_delta_vs_qiskit.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  [NEW] qaoa_delta_vs_qiskit.png", flush=True)


# ===================================================================
# Main
# ===================================================================

def main():
    print(f"{'='*60}", flush=True)
    print("  ANALYSE BENCHMARK FINAL v2 (avec QAOA)", flush=True)
    print(f"{'='*60}\n", flush=True)

    rows = load_csv(CSV_V2)
    data = build_data(rows)

    # Step 0 — Summary
    n_ok = sum(1 for r in rows if r["status"] == "OK")
    n_to = sum(1 for r in rows if "TIMEOUT" in r.get("status", ""))
    n_err = len(rows) - n_ok - n_to
    print(f"Lignes : {len(rows)}", flush=True)
    print(f"  OK={n_ok}  TIMEOUT={n_to}  ERROR={n_err}", flush=True)
    for cat in CATEGORIES:
        cr = [r for r in rows if r["category"] == cat]
        nc = len({r["circuit_name"] for r in cr})
        print(f"  {cat:<8}: {nc} circuits, {len(cr)} lignes", flush=True)

    # Step 1 — Per-category tables
    print(f"\n{'='*100}", flush=True)
    print("  RESULTATS PAR CATEGORIE", flush=True)
    print(f"{'='*100}", flush=True)
    for cat in CATEGORIES:
        print_category_table(data, rows, cat)

    # Step 2 — Sub-analyses
    print_ml_fidelity(data, rows)

    print(f"\n{'='*100}", flush=True)
    print("  QAOA DETAIL PAR CIRCUIT", flush=True)
    print(f"{'='*100}", flush=True)
    print_detail_table(rows, "QAOA")

    print(f"\n{'='*100}", flush=True)
    print("  CT DETAIL PAR CIRCUIT", flush=True)
    print(f"{'='*100}", flush=True)
    print_detail_table(rows, "CT", prefix_filter="CT/Fast/")

    print_best_per_cat(data)

    # Step 3 — Figures
    print(f"\nGraphiques :", flush=True)
    make_figures(rows, data)

    # Step 4 — Key figures summary
    print(f"\n{'='*60}", flush=True)
    print("  CHIFFRES CLES (benchmark final v2)", flush=True)
    print(f"{'='*60}", flush=True)

    for cat in CATEGORIES:
        best_p, best_cx = None, float("inf")
        for p in PIPELINES:
            if p == "qiskit_opt3":
                continue
            cxs = get_vals(data, cat, p, "cx_count")
            if cxs and mean(cxs) < best_cx:
                best_cx = mean(cxs)
                best_p = p
        if best_p:
            db = paired_delta(data, cat, best_p, "baseline")
            dq = paired_delta(data, cat, best_p, "qiskit_opt3")
            db_s = f"{db:+.1f}%" if db is not None else "ref"
            dq_s = f"{dq:+.1f}%" if dq is not None else "N/A"
            print(f"  {cat:<8}: {best_p:<10} {db_s} CX vs baseline, {dq_s} vs Qiskit", flush=True)

    # ZX Rz reduction
    rz_base = get_vals(data, "ML", "baseline", "rz_nonclifford")
    rz_zx = get_vals(data, "ML", "zx_pre", "rz_nonclifford")
    if rz_base and rz_zx:
        pct = (mean(rz_zx) - mean(rz_base)) / mean(rz_base) * 100
        print(f"  ML ZX  : zx_pre {pct:+.1f}% Rz non-Clifford", flush=True)

    # Compile time ratio
    proj_t = [sf(r["compile_time_s"]) for r in rows
              if r["status"] == "OK" and r["pipeline"] != "qiskit_opt3"]
    qisk_t = [sf(r["compile_time_s"]) for r in rows
              if r["status"] == "OK" and r["pipeline"] == "qiskit_opt3"]
    proj_t = [v for v in proj_t if v is not None]
    qisk_t = [v for v in qisk_t if v is not None]
    if proj_t and qisk_t and mean(qisk_t) > 0:
        ratio = mean(proj_t) / mean(qisk_t)
        print(f"  Temps  : projet ~{ratio:.0f}x plus lent que Qiskit", flush=True)


if __name__ == "__main__":
    main()
