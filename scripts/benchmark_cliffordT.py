"""Benchmark ZX pipelines on standard Clifford+T circuits (Nam et al.).

Circuits are loaded from data/benchmark_cliffordT/ (Fast/, Arithmetic_and_Toffoli/,
QFT_and_Adders/), which are the historical PyZX benchmark circuits in .qc format.

Three pipelines are compared, all operating WITHOUT routing (pure ZX optimization):
  1. pyzx_vanilla  : zx.full_reduce → extract_circuit → basic_optimization
  2. notre_zx      : our project's simplifyZX.full_reduce → extract_circuit
  3. pyzx_full_opt : zx.full_reduce → extract_circuit → full_optimize

Circuits exceeding --max-gates are skipped for optimization (before-metrics only).
This keeps the benchmark under ~5 minutes on a standard laptop.

Usage:
    python -m scripts.benchmark_cliffordT
    python -m scripts.benchmark_cliffordT --max-gates 1200
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pyzx as zx
from pyzx import optimize as pyzx_opt

import src.ZX.simplifyZX as project_simp

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CIRCUIT_ROOT = Path("data/benchmark_cliffordT")
SUBFOLDERS = ["Fast", "Arithmetic_and_Toffoli", "QFT_and_Adders"]
RESULTS_PATH = Path("results/benchmark_cliffordT_results.txt")
PIPELINES = ["pyzx_vanilla", "notre_zx", "pyzx_full_opt"]

# ---------------------------------------------------------------------------
# Circuit metrics
# ---------------------------------------------------------------------------

def _circuit_metrics(c: zx.Circuit) -> dict:
    """Count total gates, T-count, CNOT count from a pyzx Circuit.

    T-count is computed via zx.tcount(graph) which correctly handles both
    T-gate objects and ZPhase(1/4) gates (the form used after extract_circuit).
    """
    basic = c.to_basic_gates()
    total = len(basic.gates)
    # zx.tcount counts non-Clifford phase vertices in the ZX graph,
    # equivalent to T-count regardless of gate representation.
    t_strict = zx.tcount(basic.to_graph())
    cx_count = sum(1 for g in basic.gates if type(g).__name__ == "CNOT")
    h_count  = sum(1 for g in basic.gates if type(g).__name__ == "HAD")
    return {
        "total": total,
        "T": t_strict,
        "CX": cx_count,
        "H": h_count,
    }

# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------

def _run_pyzx_vanilla(c: zx.Circuit) -> tuple[dict, float]:
    g = c.to_graph()
    t0 = time.perf_counter()
    zx.full_reduce(g)
    c_opt = zx.extract_circuit(g).to_basic_gates()
    c_opt = pyzx_opt.basic_optimization(c_opt)
    elapsed = time.perf_counter() - t0
    return _circuit_metrics(c_opt), elapsed


def _run_notre_zx(c: zx.Circuit) -> tuple[dict, float]:
    """Our project's simplifyZX.full_reduce instead of pyzx.full_reduce."""
    g = c.to_graph()
    t0 = time.perf_counter()
    project_simp.full_reduce(g)
    c_opt = zx.extract_circuit(g).to_basic_gates()
    elapsed = time.perf_counter() - t0
    return _circuit_metrics(c_opt), elapsed


def _run_pyzx_full_opt(c: zx.Circuit) -> tuple[dict, float]:
    g = c.to_graph()
    t0 = time.perf_counter()
    zx.full_reduce(g)
    c_opt = zx.extract_circuit(g).to_basic_gates()
    c_opt = pyzx_opt.full_optimize(c_opt)
    elapsed = time.perf_counter() - t0
    return _circuit_metrics(c_opt), elapsed


_PIPELINE_RUNNERS = {
    "pyzx_vanilla":  _run_pyzx_vanilla,
    "notre_zx":      _run_notre_zx,
    "pyzx_full_opt": _run_pyzx_full_opt,
}

# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def _load_circuits(root: Path) -> list[tuple[str, str, zx.Circuit]]:
    """Return list of (subfolder, name, circuit) for all *_before files."""
    circuits = []
    for sub in SUBFOLDERS:
        folder = root / sub
        if not folder.exists():
            print(f"WARNING: {folder} not found, skipping.")
            continue
        for f in sorted(folder.iterdir()):
            if not f.name.endswith("_before"):
                continue
            try:
                c = zx.Circuit.load(str(f)).to_basic_gates()
                circuits.append((sub, f.name, c))
            except Exception as e:
                print(f"  LOAD ERROR {f.name}: {e}")
    return circuits


def run_benchmark(timeout: float = 60.0, max_gates: int = 700) -> list[dict]:
    """Run all three pipelines on all circuits. Returns list of result rows.

    Args:
        max_gates: circuits with more gates than this threshold are skipped for
                   optimization (before-metrics are still reported). This prevents
                   the benchmark from exceeding ~5 minutes on large circuits.
    """
    circuits = _load_circuits(CIRCUIT_ROOT)
    print(f"Loaded {len(circuits)} circuits from {CIRCUIT_ROOT}")
    n_skip = sum(1 for _, _, c in circuits if len(c.gates) > max_gates)
    print(f"Circuits to optimize: {len(circuits)-n_skip}/{len(circuits)}  (max_gates={max_gates}, {n_skip} skipped)\n")

    rows = []
    total = len(circuits)

    for i, (sub, name, circ) in enumerate(circuits):
        before = _circuit_metrics(circ)
        row = {
            "subfolder": sub,
            "name": name,
            "qubits": circ.qubits,
            "gates_before": before["total"],
            "T_before": before["T"],
            "CX_before": before["CX"],
            "H_before": before["H"],
            "skipped": before["total"] > max_gates,
        }

        skip_tag = " [SKIP]" if row["skipped"] else ""
        print(f"[{i+1}/{total}] {sub}/{name}  q={circ.qubits}  gates={before['total']}  T={before['T']}  CX={before['CX']}{skip_tag}")

        if row["skipped"]:
            for pname in PIPELINES:
                row[f"{pname}_gates"] = -1
                row[f"{pname}_T"]     = -1
                row[f"{pname}_CX"]    = -1
                row[f"{pname}_time"]  = -1.0
                row[f"{pname}_ok"]    = None  # None = skipped (distinct from False = error)
            rows.append(row)
            continue

        for pname in PIPELINES:
            runner = _PIPELINE_RUNNERS[pname]
            try:
                metrics, elapsed = runner(circ)
                row[f"{pname}_gates"] = metrics["total"]
                row[f"{pname}_T"]     = metrics["T"]
                row[f"{pname}_CX"]    = metrics["CX"]
                row[f"{pname}_time"]  = round(elapsed, 3)
                row[f"{pname}_ok"]    = True

                T_chg = 100 * (metrics["T"] / before["T"] - 1) if before["T"] > 0 else 0.0
                g_chg = 100 * (metrics["total"] / before["total"] - 1) if before["total"] > 0 else 0.0
                print(f"    {pname:<18} gates {before['total']:>4} -> {metrics['total']:>4} ({g_chg:+.0f}%)  T {before['T']:>3} -> {metrics['T']:>3} ({T_chg:+.0f}%)  t={elapsed:.2f}s")
            except Exception as e:
                print(f"    {pname:<18} ERROR: {e}")
                row[f"{pname}_gates"] = -1
                row[f"{pname}_T"]     = -1
                row[f"{pname}_CX"]    = -1
                row[f"{pname}_time"]  = -1.0
                row[f"{pname}_ok"]    = False

        rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _fmt_report(rows: list[dict]) -> str:
    lines = []
    lines.append("=" * 100)
    lines.append("BENCHMARK CLIFFORD+T — Résultats détaillés")
    lines.append("=" * 100)

    # --- Per-subfolder tables ---
    for sub in SUBFOLDERS:
        sub_rows = [r for r in rows if r["subfolder"] == sub]
        if not sub_rows:
            continue
        lines.append(f"\n{'─'*100}")
        lines.append(f"  Sous-dossier : {sub}  ({len(sub_rows)} circuits)")
        lines.append(f"{'─'*100}")

        # Header
        hdr = f"  {'Circuit':<32} {'q':>3} {'gates':>6} {'T':>4} {'CX':>4}"
        for p in PIPELINES:
            short = p.replace("pyzx_", "").replace("notre_", "")
            hdr += f"  | {short:>8}T {short:>6}g {short:>5}t"
        lines.append(hdr)
        lines.append("  " + "-" * 96)

        for r in sub_rows:
            line = f"  {r['name']:<32} {r['qubits']:>3} {r['gates_before']:>6} {r['T_before']:>4} {r['CX_before']:>4}"
            for p in PIPELINES:
                ok = r.get(f"{p}_ok")
                if ok is True:
                    T_after = r[f"{p}_T"]
                    g_after = r[f"{p}_gates"]
                    t = r[f"{p}_time"]
                    T_diff = T_after - r["T_before"]
                    diff_str = f"{T_diff:+d}"
                    line += f"  | {T_after:>5}({diff_str:>4}) {g_after:>6} {t:>5.2f}s"
                elif ok is None:
                    line += f"  |      SKIP            SKIP  SKIP"
                else:
                    line += f"  |    ERR         ERR   ERR"
            lines.append(line)

    # --- Global summary ---
    lines.append(f"\n{'='*100}")
    lines.append("  SYNTHÈSE GLOBALE")
    lines.append(f"{'='*100}")

    ok_rows = [r for r in rows if all(r.get(f"{p}_ok") is True for p in PIPELINES)]
    skipped_rows = [r for r in rows if r.get("skipped")]
    lines.append(f"  Circuits optimisés (tous pipelines) : {len(ok_rows)} / {len(rows)}  (dont {len(skipped_rows)} trop grands → SKIP)\n")

    for p in PIPELINES:
        ok = [r for r in rows if r.get(f"{p}_ok") is True]
        if not ok:
            continue
        avg_T_red = mean(
            100 * (1 - r[f"{p}_T"] / r["T_before"])
            for r in ok if r["T_before"] > 0
        )  # positive = reduction (T decreased)
        avg_g_red = mean(
            100 * (1 - r[f"{p}_gates"] / r["gates_before"])
            for r in ok if r["gates_before"] > 0
        )  # positive = reduction (gates decreased)
        avg_t = mean(r[f"{p}_time"] for r in ok)
        n_10pct = sum(
            1 for r in ok
            if r["T_before"] > 0 and (r["T_before"] - r[f"{p}_T"]) / r["T_before"] > 0.10
        )
        lines.append(f"  {p:<20}  avg T-reduc = {avg_T_red:+.1f}%  avg gate-reduc = {avg_g_red:+.1f}%  avg t = {avg_t:.3f}s  circuits_T>10% = {n_10pct}/{len(ok)}")

    # --- Diagnostic comparison ---
    lines.append(f"\n{'─'*100}")
    lines.append("  DIAGNOSTIC : notre_zx vs pyzx_vanilla")
    lines.append(f"{'─'*100}")

    compare_rows = [r for r in rows if r.get("notre_zx_ok") is True and r.get("pyzx_vanilla_ok") is True]
    worse  = [r for r in compare_rows if r["notre_zx_T"] > r["pyzx_vanilla_T"]]
    better = [r for r in compare_rows if r["notre_zx_T"] < r["pyzx_vanilla_T"]]
    equal  = [r for r in compare_rows if r["notre_zx_T"] == r["pyzx_vanilla_T"]]

    lines.append(f"  Circuits où notre_zx est MEILLEUR (T réduit davantage) : {len(better)}")
    for r in better:
        diff = r["pyzx_vanilla_T"] - r["notre_zx_T"]
        lines.append(f"    + {r['subfolder']}/{r['name']}  T: {r['T_before']} -> notre={r['notre_zx_T']} vs pyzx={r['pyzx_vanilla_T']} (gagne {diff} T-gates)")

    lines.append(f"  Circuits où notre_zx est ÉGAL                          : {len(equal)}")

    lines.append(f"  Circuits où notre_zx est MOINS BON                    : {len(worse)}")
    for r in worse:
        diff = r["notre_zx_T"] - r["pyzx_vanilla_T"]
        lines.append(f"    - {r['subfolder']}/{r['name']}  T: {r['T_before']} -> notre={r['notre_zx_T']} vs pyzx={r['pyzx_vanilla_T']} (perd {diff} T-gates)")

    lines.append(f"\n{'─'*100}")
    lines.append("  DIAGNOSTIC : circuits favorables au ZX (T-reduc > 10% avec pyzx_vanilla)")
    lines.append(f"{'─'*100}")
    favorable = [
        r for r in rows
        if r.get("pyzx_vanilla_ok") is True and r["T_before"] > 0
        and (r["T_before"] - r["pyzx_vanilla_T"]) / r["T_before"] > 0.10
    ]
    pct = 100 * len(favorable) / len(rows) if rows else 0
    lines.append(f"  {len(favorable)}/{len(rows)} circuits ({pct:.0f}%) ont une T-réduction > 10% avec pyzx_vanilla.")
    lines.append("  (Rappel : sur les circuits ML variationnels, full_reduce ne simplifie rien — 0%.)")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Benchmark ZX sur circuits Clifford+T")
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="Timeout par circuit en secondes (défaut: 60)")
    parser.add_argument("--max-gates", type=int, default=700,
                        help="Circuits avec plus de N gates sont skippe (défaut: 700)")
    args = parser.parse_args()

    rows = run_benchmark(timeout=args.timeout, max_gates=args.max_gates)
    report = _fmt_report(rows)

    print("\n" + report)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(report, encoding="utf-8")
    print(f"\nRapport sauvegardé -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
