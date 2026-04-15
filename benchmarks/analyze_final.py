#!/usr/bin/env python
"""
Analyse du benchmark final : nettoyage CSV, statistiques, graphiques.

Usage:
    python -m benchmarks.analyze_final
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
CSV_RAW = ROOT / "results" / "benchmark_final.csv"
CSV_CLEAN = ROOT / "results" / "benchmark_final_clean.csv"
PW_ERR_FILE = ROOT / "results" / "circuits_pw_error.txt"
TIMEOUT_FILE = ROOT / "results" / "circuits_timeout.txt"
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


# ===================================================================
# Helpers
# ===================================================================

def load_csv(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def safe_float(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def fmt_avg_std(vals: list[float]) -> str:
    if not vals:
        return "N/A"
    m = mean(vals)
    s = stdev(vals) if len(vals) > 1 else 0
    return f"{m:.0f}\u00b1{s:.0f}"


def fmt_pct(v: float | None) -> str:
    if v is None:
        return "N/A"
    return f"{v:+.1f}%"


# ===================================================================
# STEP 1 — Save error / timeout circuit lists
# ===================================================================

def save_error_lists(rows: list[dict]):
    # Group pw errors
    pw_circuits: dict[str, dict] = {}
    timeout_circuits: dict[str, dict] = {}

    for r in rows:
        name = r["circuit_name"]
        pip = r["pipeline"]
        status = r.get("status", "")

        if "worker_eval" in status:
            if name not in pw_circuits:
                pw_circuits[name] = {
                    "category": r["category"],
                    "n_qubits": r["n_qubits"],
                    "n_cx_before": r["n_cx_before"],
                    "pipelines": [],
                }
            pw_circuits[name]["pipelines"].append(pip)

        if "TIMEOUT" in status:
            if name not in timeout_circuits:
                timeout_circuits[name] = {
                    "category": r["category"],
                    "n_qubits": r["n_qubits"],
                    "n_cx_before": r["n_cx_before"],
                    "pipelines": [],
                }
            timeout_circuits[name]["pipelines"].append(pip)

    # Write pw error file
    with open(PW_ERR_FILE, "w", encoding="utf-8") as f:
        f.write("Circuits avec erreur worker_eval() pw\n")
        f.write("Generes a partir de benchmark_final.csv\n")
        f.write("A cibler si on relance un benchmark\n\n")
        f.write(f"{'circuit_name':<60} | {'pipelines en erreur':<40} | {'cat':>5} | {'n_q':>3} | {'cx':>5}\n")
        f.write("-" * 125 + "\n")
        for name in sorted(pw_circuits):
            d = pw_circuits[name]
            pips = ",".join(d["pipelines"])
            f.write(f"{name:<60} | {pips:<40} | {d['category']:>5} | {d['n_qubits']:>3} | {d['n_cx_before']:>5}\n")
    print(f"  {PW_ERR_FILE.name} : {len(pw_circuits)} circuits", flush=True)

    # Write timeout file
    with open(TIMEOUT_FILE, "w", encoding="utf-8") as f:
        f.write("Circuits avec TIMEOUT (600s)\n")
        f.write("Generes a partir de benchmark_final.csv\n\n")
        f.write(f"{'circuit_name':<60} | {'pipelines en timeout':<40} | {'cat':>5} | {'n_q':>3} | {'cx':>5}\n")
        f.write("-" * 125 + "\n")
        for name in sorted(timeout_circuits):
            d = timeout_circuits[name]
            pips = ",".join(d["pipelines"])
            f.write(f"{name:<60} | {pips:<40} | {d['category']:>5} | {d['n_qubits']:>3} | {d['n_cx_before']:>5}\n")
    print(f"  {TIMEOUT_FILE.name} : {len(timeout_circuits)} circuits", flush=True)


# ===================================================================
# STEP 2 — Clean CSV
# ===================================================================

def clean_csv(rows: list[dict]) -> list[dict]:
    cleaned = []
    n_arith = 0
    n_qft = 0
    for r in rows:
        name = r["circuit_name"]
        if name.startswith("CT/Arithmetic_and_Toffoli/"):
            n_arith += 1
            continue
        if name.startswith("CT/QFT_and_Adders/"):
            n_qft += 1
            continue
        cleaned.append(r)

    # Write clean CSV
    with open(CSV_CLEAN, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in cleaned:
            writer.writerow(r)

    print(f"\nNETTOYAGE :", flush=True)
    print(f"  Lignes originales           : {len(rows)}", flush=True)
    print(f"  Supprimees (Arith_Toffoli)  : {n_arith}", flush=True)
    print(f"  Supprimees (QFT_Adders)     : {n_qft}", flush=True)
    print(f"  Lignes finales              : {len(cleaned)}", flush=True)

    # Per-category summary
    cat_circuits = defaultdict(set)
    cat_lines = defaultdict(int)
    cat_ok = defaultdict(int)
    cat_to = defaultdict(int)
    cat_err = defaultdict(int)
    for r in cleaned:
        cat = r["category"]
        cat_circuits[cat].add(r["circuit_name"])
        cat_lines[cat] += 1
        s = r.get("status", "")
        if s == "OK":
            cat_ok[cat] += 1
        elif "TIMEOUT" in s:
            cat_to[cat] += 1
        else:
            cat_err[cat] += 1

    print(f"\n  Par categorie apres nettoyage :", flush=True)
    for cat in CATEGORIES:
        nc = len(cat_circuits[cat])
        nl = cat_lines[cat]
        nok = cat_ok[cat]
        nto = cat_to[cat]
        nerr = cat_err[cat]
        detail = f"{nok} OK"
        if nto:
            detail += f", {nto} TIMEOUT"
        if nerr:
            detail += f", {nerr} ERROR"
        print(f"    {cat:<8}: {nc:>2} circuits, {nl:>3} lignes ({detail})", flush=True)

    return cleaned


# ===================================================================
# STEP 3 — Statistics
# ===================================================================

def compute_stats(rows: list[dict]):
    # Index: data[cat][pip] = list of OK rows
    data: dict[str, dict[str, list[dict]]] = {
        cat: {p: [] for p in PIPELINES} for cat in CATEGORIES
    }
    for r in rows:
        cat, pip = r.get("category", ""), r.get("pipeline", "")
        if cat in data and pip in data[cat] and r.get("status") == "OK":
            data[cat][pip].append(r)

    # ---------------------------------------------------------------
    # Table 1 — Per category
    # ---------------------------------------------------------------
    print(f"\n{'='*100}", flush=True)
    print("  RESULTATS PAR CATEGORIE (benchmark final, doublons CT exclus)", flush=True)
    print(f"{'='*100}", flush=True)

    best_per_cat = {}

    for cat in CATEGORIES:
        n_circuits = len({r["circuit_name"] for p in PIPELINES for r in data[cat][p]})
        if n_circuits == 0:
            print(f"\n=== {cat} : aucun resultat OK ===", flush=True)
            continue

        print(f"\n=== {cat} ({n_circuits} circuits) ===", flush=True)
        header = (f"{'Pipeline':<14} {'N':>3} {'Gates(avg+-std)':<16} "
                  f"{'CX_2q(avg+-std)':<16} {'Rz_nc(avg+-std)':<16} "
                  f"{'Depth(avg)':>10} {'Time(s)':>8} "
                  f"{'dCX%base':>9} {'dCX%Qisk':>9}")
        print(header, flush=True)
        print("-" * len(header), flush=True)

        # Baseline and Qiskit CX per circuit for delta computation
        base_cx: dict[str, float] = {}
        qisk_cx: dict[str, float] = {}
        for r in data[cat].get("baseline", []):
            v = safe_float(r["cx_count"])
            if v is not None:
                base_cx[r["circuit_name"]] = v
        for r in data[cat].get("qiskit_opt3", []):
            v = safe_float(r["cx_count"])
            if v is not None:
                qisk_cx[r["circuit_name"]] = v

        for p in PIPELINES:
            recs = data[cat][p]
            n_ok = len(recs)

            if not recs:
                print(f"{p:<14} {0:>3} {'N/A':<16}", flush=True)
                continue

            cxs = [v for r in recs if (v := safe_float(r["cx_count"])) is not None]
            gates = [v for r in recs if (v := safe_float(r["gate_count"])) is not None]
            rzs = [v for r in recs if (v := safe_float(r.get("rz_nonclifford"))) is not None]
            depths = [v for r in recs if (v := safe_float(r.get("depth"))) is not None]
            times = [v for r in recs if (v := safe_float(r.get("compile_time_s"))) is not None]

            d_m = mean(depths) if depths else 0
            t_m = mean(times) if times else 0

            # Delta vs baseline (paired, on common circuits)
            if p == "baseline":
                dcx_base = "ref"
            else:
                deltas_b = []
                for r in recs:
                    cx_val = safe_float(r["cx_count"])
                    b_val = base_cx.get(r["circuit_name"])
                    if cx_val is not None and b_val is not None and b_val > 0:
                        deltas_b.append((cx_val - b_val) / b_val * 100)
                dcx_base = f"{mean(deltas_b):+.1f}%" if deltas_b else "N/A"

            # Delta vs Qiskit (paired)
            if p == "qiskit_opt3":
                dcx_qisk = "ref"
            else:
                deltas_q = []
                for r in recs:
                    cx_val = safe_float(r["cx_count"])
                    q_val = qisk_cx.get(r["circuit_name"])
                    if cx_val is not None and q_val is not None and q_val > 0:
                        deltas_q.append((cx_val - q_val) / q_val * 100)
                dcx_qisk = f"{mean(deltas_q):+.1f}%" if deltas_q else "N/A"

            print(f"{p:<14} {n_ok:>3} {fmt_avg_std(gates):<16} "
                  f"{fmt_avg_std(cxs):<16} {fmt_avg_std(rzs):<16} "
                  f"{d_m:>10.0f} {t_m:>8.1f} "
                  f"{dcx_base:>9} {dcx_qisk:>9}", flush=True)

            # Track best
            if cxs and p != "qiskit_opt3":
                cx_m = mean(cxs)
                if cat not in best_per_cat or cx_m < best_per_cat[cat][1]:
                    best_per_cat[cat] = (p, cx_m, dcx_base, dcx_qisk)

    # ---------------------------------------------------------------
    # Table 2 — ML by fidelity
    # ---------------------------------------------------------------
    print(f"\n{'='*100}", flush=True)
    print("  ML PAR NIVEAU DE FIDELITE", flush=True)
    print(f"{'='*100}", flush=True)

    for fid in ["f80", "f90", "f95"]:
        fid_rows = [r for r in rows if r["category"] == "ML"
                    and f"_{fid}/" in r["circuit_name"] and r["status"] == "OK"]
        n_circ = len({r["circuit_name"] for r in fid_rows})
        if n_circ == 0:
            continue

        print(f"\n--- ML {fid} ({n_circ} circuits) ---", flush=True)
        header = f"{'Pipeline':<14} {'N':>3} {'CX_2q(avg+-std)':<16} {'Rz_nc(avg+-std)':<16} {'dCX%base':>9}"
        print(header, flush=True)
        print("-" * len(header), flush=True)

        base_cx_fid: dict[str, float] = {}
        for r in fid_rows:
            if r["pipeline"] == "baseline":
                v = safe_float(r["cx_count"])
                if v is not None:
                    base_cx_fid[r["circuit_name"]] = v

        for p in PIPELINES:
            precs = [r for r in fid_rows if r["pipeline"] == p]
            if not precs:
                continue
            cxs = [v for r in precs if (v := safe_float(r["cx_count"])) is not None]
            rzs = [v for r in precs if (v := safe_float(r.get("rz_nonclifford"))) is not None]

            if p == "baseline":
                dcx = "ref"
            else:
                deltas = []
                for r in precs:
                    cx_val = safe_float(r["cx_count"])
                    b_val = base_cx_fid.get(r["circuit_name"])
                    if cx_val is not None and b_val is not None and b_val > 0:
                        deltas.append((cx_val - b_val) / b_val * 100)
                dcx = f"{mean(deltas):+.1f}%" if deltas else "N/A"

            print(f"{p:<14} {len(precs):>3} {fmt_avg_std(cxs):<16} {fmt_avg_std(rzs):<16} {dcx:>9}", flush=True)

    # ---------------------------------------------------------------
    # Table 3 — CT detail per circuit
    # ---------------------------------------------------------------
    print(f"\n{'='*100}", flush=True)
    print("  CT DETAIL PAR CIRCUIT", flush=True)
    print(f"{'='*100}", flush=True)

    ct_ok = [r for r in rows if r["category"] == "CT" and r["status"] == "OK"
             and r["circuit_name"].startswith("CT/Fast/")]
    ct_circuits_names = sorted({r["circuit_name"] for r in ct_ok},
                               key=lambda n: safe_float(
                                   next((r["n_cx_before"] for r in ct_ok if r["circuit_name"] == n), "0")) or 0)

    header = (f"{'Circuit':<35} {'n_q':>3} {'CX_bef':>6} "
              f"{'base':>6} {'topo':>6} {'comb':>6} {'qisk':>6} "
              f"{'dtopo%b':>8} {'dtopo%q':>8} {'best':<10}")
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for cname in ct_circuits_names:
        crecs = {r["pipeline"]: r for r in ct_ok if r["circuit_name"] == cname}
        any_rec = next(iter(crecs.values()))
        nq = any_rec["n_qubits"]
        cx_bef = any_rec["n_cx_before"]

        vals = {}
        for p in ["baseline", "topo_aware", "combined", "qiskit_opt3"]:
            v = safe_float(crecs[p]["cx_count"]) if p in crecs else None
            vals[p] = v

        b = vals.get("baseline")
        t_val = vals.get("topo_aware")
        q = vals.get("qiskit_opt3")

        dtb = f"{(t_val - b) / b * 100:+.0f}%" if t_val is not None and b and b > 0 else "N/A"
        dtq = f"{(t_val - q) / q * 100:+.0f}%" if t_val is not None and q and q > 0 else "N/A"

        # Best project pipeline
        proj_vals = {p: safe_float(crecs[p]["cx_count"]) for p in ["baseline", "topo_aware", "combined", "zx_pre", "auto"] if p in crecs}
        proj_vals_clean = {p: v for p, v in proj_vals.items() if v is not None}
        best = min(proj_vals_clean, key=proj_vals_clean.get) if proj_vals_clean else "N/A"

        def fv(v):
            return f"{v:.0f}" if v is not None else "-"

        short = cname.replace("CT/Fast/", "").replace("_before", "")
        print(f"{short:<35} {nq:>3} {cx_bef:>6} "
              f"{fv(vals.get('baseline')):>6} {fv(t_val):>6} {fv(vals.get('combined')):>6} {fv(q):>6} "
              f"{dtb:>8} {dtq:>8} {best:<10}", flush=True)

    # ---------------------------------------------------------------
    # Table 4 — Best pipeline per category
    # ---------------------------------------------------------------
    print(f"\n{'='*100}", flush=True)
    print("  MEILLEUR PIPELINE PAR CATEGORIE (metrique : CX moyen)", flush=True)
    print(f"{'='*100}", flush=True)

    for cat in CATEGORIES:
        if cat in best_per_cat:
            p, cx_m, dcx_b, dcx_q = best_per_cat[cat]
            print(f"  {cat:<8}: {p} (CX moy={cx_m:.0f}, {dcx_b} vs baseline, {dcx_q} vs Qiskit)", flush=True)
        else:
            print(f"  {cat:<8}: donnees insuffisantes", flush=True)

    return data


# ===================================================================
# STEP 4 — Figures
# ===================================================================

def make_figures(rows: list[dict], data: dict):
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

    # Helper: get OK values for (cat, pip, metric)
    def get_vals(cat, pip, metric):
        return [v for r in data[cat][pip]
                if (v := safe_float(r.get(metric))) is not None]

    # ---------------------------------------------------------------
    # 4.1 — CX by pipeline and category
    # ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 6))
    cats_with_data = [c for c in ["ML", "CT", "Trotter"] if any(data[c][p] for p in PIPELINES)]
    x = np.arange(len(cats_with_data))
    width = 0.12
    offsets = np.arange(len(PIPELINES)) - (len(PIPELINES) - 1) / 2

    for i, p in enumerate(PIPELINES):
        means = []
        for cat in cats_with_data:
            vals = get_vals(cat, p, "cx_count")
            means.append(mean(vals) if vals else 0)
        ax.bar(x + offsets[i] * width, means, width,
               label=PIPE_LABELS[p], color=PIPE_COLORS[p],
               edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Categorie", fontsize=12)
    ax.set_ylabel("CX moyen (portes 2-qubits)", fontsize=12)
    ax.set_title("Nombre moyen de portes 2-qubits apres transpilation", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(cats_with_data, fontsize=11)
    ax.legend(fontsize=10, ncol=3, loc="upper left")
    ax.tick_params(labelsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cx_by_pipeline_category.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  cx_by_pipeline_category.png", flush=True)

    # ---------------------------------------------------------------
    # 4.2 — Delta CX% vs Qiskit
    # ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 6))
    proj_pipes = [p for p in PIPELINES if p != "qiskit_opt3"]

    for i, p in enumerate(proj_pipes):
        deltas_by_cat = []
        for cat in cats_with_data:
            qisk_cx = {}
            for r in data[cat]["qiskit_opt3"]:
                v = safe_float(r["cx_count"])
                if v is not None:
                    qisk_cx[r["circuit_name"]] = v
            ds = []
            for r in data[cat][p]:
                cx_val = safe_float(r["cx_count"])
                q_val = qisk_cx.get(r["circuit_name"])
                if cx_val is not None and q_val is not None and q_val > 0:
                    ds.append((cx_val - q_val) / q_val * 100)
            deltas_by_cat.append(mean(ds) if ds else 0)

        bars = ax.bar(x + (i - (len(proj_pipes) - 1) / 2) * 0.15,
                       deltas_by_cat, 0.14,
                       label=PIPE_LABELS[p], color=PIPE_COLORS[p],
                       edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, deltas_by_cat):
            color = "#006600" if val < 0 else "#CC0000"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{val:+.0f}%", ha="center", va="bottom" if val >= 0 else "top",
                    fontsize=7, color=color, fontweight="bold")

    ax.axhline(y=0, color="black", linewidth=0.8, linestyle="-")
    ax.set_xlabel("Categorie", fontsize=12)
    ax.set_ylabel("Delta CX% vs Qiskit opt=3", fontsize=12)
    ax.set_title("Reduction CX par rapport a Qiskit opt=3", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(cats_with_data, fontsize=11)
    ax.legend(fontsize=9, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "delta_cx_vs_qiskit.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  delta_cx_vs_qiskit.png", flush=True)

    # ---------------------------------------------------------------
    # 4.3 — Rz non-Clifford (ML only)
    # ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    rz_means = []
    for p in PIPELINES:
        vals = get_vals("ML", p, "rz_nonclifford")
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
    print(f"  rz_reduction_ml.png", flush=True)

    # ---------------------------------------------------------------
    # 4.4 — CX vs fidelity (ML)
    # ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    fids = ["f80", "f90", "f95"]
    for p in PIPELINES:
        ys = []
        for fid in fids:
            vals = [safe_float(r["cx_count"]) for r in data["ML"][p]
                    if f"_{fid}/" in r["circuit_name"]
                    and safe_float(r["cx_count"]) is not None]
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
    print(f"  cx_vs_fidelity.png", flush=True)

    # ---------------------------------------------------------------
    # 4.5 — Compile time scatter
    # ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 8))
    cat_colors_scatter = {"ML": "#2E75B6", "CT": "#70AD47", "Trotter": "#ED7D31", "QAOA": "#C00000"}

    for cat in cats_with_data:
        qisk_times = {}
        for r in data[cat]["qiskit_opt3"]:
            v = safe_float(r["compile_time_s"])
            if v is not None:
                qisk_times[r["circuit_name"]] = v

        proj_pipes_ok = [p for p in PIPELINES if p != "qiskit_opt3"]
        xs, ys = [], []
        for cname, qt in qisk_times.items():
            best_t = None
            for p in proj_pipes_ok:
                for r in data[cat][p]:
                    if r["circuit_name"] == cname:
                        v = safe_float(r["compile_time_s"])
                        if v is not None and (best_t is None or v < best_t):
                            best_t = v
            if best_t is not None and qt > 0:
                xs.append(qt)
                ys.append(best_t)

        if xs:
            ax.scatter(xs, ys, label=cat, color=cat_colors_scatter.get(cat, "gray"),
                       alpha=0.7, s=40, edgecolors="white", linewidth=0.5)

    # Reference lines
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
    print(f"  compile_time_comparison.png", flush=True)

    # ---------------------------------------------------------------
    # 4.6 — CT detail horizontal bar chart
    # ---------------------------------------------------------------
    ct_ok = [r for r in rows if r["category"] == "CT" and r["status"] == "OK"
             and r["circuit_name"].startswith("CT/Fast/")]
    ct_names = sorted({r["circuit_name"] for r in ct_ok},
                      key=lambda n: safe_float(
                          next((r["n_cx_before"] for r in ct_ok if r["circuit_name"] == n), "0")) or 0)

    if ct_names:
        fig, ax = plt.subplots(figsize=(12, max(6, len(ct_names) * 0.45)))
        y_pos = np.arange(len(ct_names))
        bar_h = 0.25
        show_pipes = ["baseline", "topo_aware", "qiskit_opt3"]

        for j, p in enumerate(show_pipes):
            vals = []
            for cname in ct_names:
                rec = next((r for r in ct_ok if r["circuit_name"] == cname and r["pipeline"] == p), None)
                vals.append(safe_float(rec["cx_count"]) if rec else 0)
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
        print(f"  ct_detail_by_circuit.png", flush=True)


# ===================================================================
# Main
# ===================================================================

def main():
    print(f"{'='*60}", flush=True)
    print(f"  ANALYSE DU BENCHMARK FINAL", flush=True)
    print(f"{'='*60}\n", flush=True)

    # Load raw CSV
    rows = load_csv(CSV_RAW)
    print(f"CSV charge : {len(rows)} lignes\n", flush=True)

    # Step 1 — Error lists
    print("ETAPE 1 — Sauvegarde des circuits en erreur", flush=True)
    save_error_lists(rows)

    # Step 2 — Clean CSV
    print("\nETAPE 2 — Nettoyage du CSV", flush=True)
    cleaned = clean_csv(rows)

    # Step 3 — Statistics
    print("\nETAPE 3 — Statistiques", flush=True)
    data_stats = compute_stats(cleaned)

    # Step 4 — Figures
    print(f"\nETAPE 4 — Graphiques (dans {FIG_DIR.relative_to(ROOT)})", flush=True)
    make_figures(cleaned, data_stats)

    # Step 5 — Summary
    print(f"\n{'='*60}", flush=True)
    print("  FICHIERS CREES :", flush=True)
    print(f"{'='*60}", flush=True)
    for f in [CSV_CLEAN, PW_ERR_FILE, TIMEOUT_FILE]:
        if f.exists():
            n = sum(1 for _ in open(f, encoding="utf-8"))
            print(f"  {f.relative_to(ROOT)} ({n} lignes)", flush=True)
    for f in sorted(FIG_DIR.glob("*.png")):
        sz = f.stat().st_size / 1024
        print(f"  {f.relative_to(ROOT)} ({sz:.0f} KB)", flush=True)


if __name__ == "__main__":
    main()
