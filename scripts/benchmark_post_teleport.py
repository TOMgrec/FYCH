"""Benchmark de validation — remplacement full_reduce par teleport_reduce.

Compare les résultats avec routing AVANT (full_reduce, benchmark_post_dispatch.txt)
et APRÈS (teleport_reduce, nouvelle exécution) la modification de optimize_global_naive.

Produit :
  results/benchmark_results_post_teleport.csv  — données brutes
  results/benchmark_post_teleport.txt          — rapport de comparaison

Usage :
    python -m scripts.benchmark_post_teleport
"""
from __future__ import annotations

import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import networkx as nx
from qiskit import QuantumCircuit
from qiskit import transpile as qiskit_transpile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from src.core.circuit import Circuit
from src.core.topology import set_nighthawk
from src.utils.metrics_v2 import count_2, count_gates, count_swaps
from scripts.benchmark_zx import (
    PIPELINES,
    RESULTS_FIELDS,
    _count_rz_nonclifford,
    ZXGlobalPass,
    DEFAULT_PRE_CONFIG,
    DEFAULT_POST_CONFIG,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT        = Path(__file__).resolve().parent.parent
SUITE_PATH  = ROOT / "resource" / "circuits" / "benchmark_suite.txt"
NEW_CSV     = ROOT / "results" / "benchmark_results_post_teleport.csv"
REPORT_PATH = ROOT / "results" / "benchmark_post_teleport.txt"

PIPELINES_TO_RUN = ["baseline", "zx_global_naive"]
PROJECT_BASIS    = ["rz", "sx", "cx", "x"]

# ---------------------------------------------------------------------------
# Reference values — full_reduce (benchmark_post_dispatch.txt, ALL 24 circuits)
# ---------------------------------------------------------------------------
# Per-fidelity references (zx_global_naive with full_reduce)
REF = {
    "f80": {"gates_after": 792.0,  "cx_after": 380.0, "rz_after": 159.0, "time": 0.09},
    "f90": {"gates_after": 1744.0, "cx_after": 929.0, "rz_after": 323.0, "time": 0.17},
    "f95": {"gates_after": 3426.0, "cx_after": 1822.0,"rz_after": 632.0, "time": 0.34},
    "all": {"gates_after": 1988.0, "cx_after": 1044.0,"rz_after": 371.0, "time": 0.22},
}

# Expected values from exploration (zx_strategies_comparison.txt)
EXPECTED = {
    "gates_after": 1449.0,
    "cx_after":     690.0,
    "rz_after":     257.0,
}
EXPECTED_DIVERGENCE_THRESHOLD = 0.05  # 5%

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _topology(n_qubits: int) -> nx.Graph:
    topo = set_nighthawk()
    nodes = sorted(topo.nodes())[:n_qubits]
    return nx.convert_node_labels_to_integers(topo.subgraph(nodes).copy())


def _parse_suite() -> list[Path]:
    paths = []
    for raw in SUITE_PATH.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        p = ROOT / line
        if p.exists():
            paths.append(p)
        else:
            print(f"  WARNING: {p} not found, skipping.")
    return paths


def _fidelity(p: Path) -> str:
    folder = p.parent.parent.name
    for tag in ("f80", "f90", "f95"):
        if tag in folder:
            return tag
    return "other"


# ---------------------------------------------------------------------------
# Run benchmark
# ---------------------------------------------------------------------------

def run_benchmark() -> list[dict]:
    sys.setrecursionlimit(100_000)
    zx_pass = ZXGlobalPass(
        pre_config=DEFAULT_PRE_CONFIG,
        post_config=DEFAULT_POST_CONFIG,
        quiet=True,
    )
    timestamp = datetime.now(timezone.utc).isoformat()

    qasm_paths = _parse_suite()
    total = len(qasm_paths)
    print(f"Circuits: {total}  Pipelines: {PIPELINES_TO_RUN}\n")

    topo_cache: dict[int, nx.Graph] = {}
    records: list[dict] = []

    for ci, qasm_path in enumerate(qasm_paths):
        folder = qasm_path.parent.parent.name
        circuit_name = f"{folder}/{qasm_path.name}"
        fidelity = _fidelity(qasm_path)
        circuit_type = f"/{fidelity}/"

        try:
            qc_raw = QuantumCircuit.from_qasm_file(str(qasm_path))
        except Exception as e:
            print(f"[{ci+1}/{total}] LOAD ERROR {circuit_name}: {e}")
            continue

        n_qubits = qc_raw.num_qubits
        if n_qubits not in topo_cache:
            topo_cache[n_qubits] = _topology(n_qubits)
        topo = topo_cache[n_qubits]

        qc_ibm = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS, optimization_level=1)
        gate_before  = count_gates(qc_ibm)
        two_q_before = count_2(qc_ibm)
        swap_before  = count_swaps(qc_ibm)
        rz_before    = _count_rz_nonclifford(qc_ibm)

        try:
            circ = Circuit.from_qiskit(qc_ibm, topo)
        except Exception as e:
            print(f"[{ci+1}/{total}] CONVERT ERROR {circuit_name}: {e}")
            continue

        print(f"[{ci+1}/{total}] {circuit_name}  n={n_qubits}  gates={gate_before}  cx={two_q_before}  rz={rz_before}")

        for pname in PIPELINES_TO_RUN:
            func = PIPELINES[pname]
            t0 = time.perf_counter()
            try:
                out = func(circ, zx_pass)
                out_qc = out.to_qiskit()
                elapsed = time.perf_counter() - t0
                gate_after  = count_gates(out_qc)
                two_q_after = count_2(out_qc)
                swap_after  = count_swaps(out_qc)
                rz_after    = _count_rz_nonclifford(out_qc)
                reduction   = round(gate_after / gate_before, 4) if gate_before > 0 else 1.0
                success = True
                error_msg = ""
                print(f"  {pname:<22} gates {gate_before} -> {gate_after}  "
                      f"cx {two_q_before} -> {two_q_after}  rz {rz_before} -> {rz_after}  "
                      f"t={elapsed:.2f}s")
            except Exception as e:
                elapsed = time.perf_counter() - t0
                gate_after = two_q_after = swap_after = rz_after = 0
                reduction = 1.0
                success = False
                error_msg = str(e)
                print(f"  {pname:<22} ERROR: {e}")

            records.append({
                "timestamp": timestamp,
                "circuit_name": circuit_name,
                "n_qubits": n_qubits,
                "circuit_type": circuit_type,
                "pipeline": pname,
                "gate_count_before": gate_before,
                "gate_count_after": gate_after,
                "two_qubit_before": two_q_before,
                "two_qubit_after": two_q_after,
                "swap_count_before": swap_before,
                "swap_count_after": swap_after,
                "rz_count_before": rz_before,
                "rz_count_after": rz_after,
                "reduction_ratio": reduction,
                "compile_time_s": round(elapsed, 6),
                "success": success,
                "error_message": error_msg,
            })

    return records


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

def save_csv(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULTS_FIELDS)
        w.writeheader()
        w.writerows(records)


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------

def _avg(records: list[dict], field: str) -> float:
    vals = [float(r[field]) for r in records if str(r.get("success")) == "True"]
    return mean(vals) if vals else 0.0


def _subset(records: list[dict], pipeline: str, fid: str = "all") -> list[dict]:
    r = [x for x in records if x["pipeline"] == pipeline and str(x["success"]) == "True"]
    if fid != "all":
        r = [x for x in r if f"/{fid}/" in x["circuit_type"]]
    return r


def _pct(new: float, old: float) -> str:
    if old == 0:
        return "N/A"
    d = 100.0 * (new - old) / old
    return f"{'+' if d >= 0 else ''}{d:.1f}%"


def _reduc(before: float, after: float) -> str:
    if before == 0:
        return "N/A"
    d = 100.0 * (1.0 - after / before)
    return f"{'+' if d >= 0 else ''}{d:.1f}%"


def _divergence_flag(actual: float, expected: float) -> str:
    """Returns '  [OK]' or '  [!!! DIVERGENCE > 5%]'."""
    if expected == 0:
        return ""
    d = abs(actual - expected) / expected
    if d > EXPECTED_DIVERGENCE_THRESHOLD:
        pct = 100.0 * (actual - expected) / expected
        return f"  [!!! DIVERGENCE {pct:+.1f}% vs attendu]"
    return "  [OK]"


# ---------------------------------------------------------------------------
# Report generator
# ---------------------------------------------------------------------------

def generate_report(records: list[dict]) -> str:
    lines = []
    W = "=" * 100
    S = "-" * 100

    def h1(s: str) -> None:
        lines.append(W)
        lines.append(f"  {s}")
        lines.append(W)

    def h2(s: str) -> None:
        lines.append(S)
        lines.append(f"  {s}")
        lines.append(S)

    h1("BENCHMARK POST TELEPORT_REDUCE — résultats avec routing (24 circuits ML)")
    lines.append("")
    lines.append("  Modification : optimize_global_naive — zx.simplify.full_reduce → zx.simplify.teleport_reduce")
    lines.append("  Raison : full_reduce restructure la topologie (jaccard=0.627) → surcoût +21.9% CX après routing.")
    lines.append("           teleport_reduce préserve la topologie (jaccard=1.000) → gain CX attendu -34%.")
    lines.append("  Circuits : 24 circuits ML (mnist_784, Fashion-MNIST, Kuzushiji-MNIST × f80/f90/f95)")
    lines.append("  Topologie : Nighthawk (10 qubits)")
    lines.append("  Référence avant : results/benchmark_post_dispatch.txt (full_reduce)")
    lines.append("  Exploration     : results/zx_strategies_comparison.txt")
    lines.append("")

    # ── Section 1 : résultats par fidelité ──────────────────────────────────
    h2("1) Résultats APRÈS modification — moyennes par niveau de fidélité")
    lines.append("")
    col = "  {:<24} {:>8} {:>8}  {:>7}  {:>9}  {:>9}  {:>8}  {:>6}"
    lines.append(col.format("Pipeline", "before", "after", "reduc%", "cx_after", "rz_after", "rz_reduc%", "t(s)"))
    lines.append("  " + "-" * 88)

    for fid in ["f80", "f90", "f95", "all"]:
        n = len(_subset(records, "baseline", fid))
        if n == 0:
            continue
        lines.append(f"\n  [{fid.upper()}]  ({n} circuits)")
        for p in PIPELINES_TO_RUN:
            recs = _subset(records, p, fid)
            if not recs:
                continue
            g_bef  = _avg(recs, "gate_count_before")
            g_aft  = _avg(recs, "gate_count_after")
            cx_aft = _avg(recs, "two_qubit_after")
            rz_bef = _avg(recs, "rz_count_before")
            rz_aft = _avg(recs, "rz_count_after")
            t      = _avg(recs, "compile_time_s")
            lines.append(col.format(
                p,
                f"{g_bef:.0f}", f"{g_aft:.0f}",
                _reduc(g_bef, g_aft),
                f"{cx_aft:.0f}",
                f"{rz_aft:.0f}",
                _reduc(rz_bef, rz_aft),
                f"{t:.2f}",
            ))
    lines.append("")

    # ── Section 2 : tableau comparatif AVANT/APRÈS ──────────────────────────
    h2("2) Comparaison AVANT (full_reduce) / APRÈS (teleport_reduce)  — zx_global_naive")
    lines.append("")
    lines.append("  Référence AVANT : benchmark_post_dispatch.txt (optimize_global_naive avec full_reduce)")
    lines.append("  Référence APRÈS : benchmark_results_post_teleport.csv  (avec teleport_reduce)")
    lines.append("")

    col2 = "  {:<22} {:>20} {:>20} {:>12}"
    lines.append(col2.format("Métrique", "full_reduce (avant)", "teleport_reduce (après)", "Delta"))
    lines.append("  " + "-" * 76)

    after_naive = _subset(records, "zx_global_naive", "all")
    after_base  = _subset(records, "baseline", "all")

    metrics = [
        ("gates_after",    "gate_count_after"),
        ("cx_after",       "two_qubit_after"),
        ("rz_after",       "rz_count_after"),
        ("compile_time",   "compile_time_s"),
    ]

    lines.append("\n  [baseline]")
    for label, field in metrics:
        vb = REF["all"]["gates_after"] if label == "gates_after" else 0.0  # baseline unchanged
        va = _avg(after_base, field)
        lines.append(col2.format(f"  {label}", f"{vb:.2f}", f"{va:.2f}", _pct(va, vb) if vb else "—"))

    lines.append("\n  [zx_global_naive]")
    ref_map = {
        "gates_after":  REF["all"]["gates_after"],
        "cx_after":     REF["all"]["cx_after"],
        "rz_after":     REF["all"]["rz_after"],
        "compile_time": REF["all"]["time"],
    }
    for label, field in metrics:
        vb = ref_map[label]
        va = _avg(after_naive, field) if after_naive else 0.0
        lines.append(col2.format(f"  {label}", f"{vb:.2f}", f"{va:.2f}", _pct(va, vb)))
    lines.append("")

    # ── Section 3 : vérification des attendus ───────────────────────────────
    h2("3) Vérification des attendus (issus de l'exploration zx_strategies_comparison.txt)")
    lines.append("")
    lines.append("  Attendus : gates_after ≈ 1449 (−27%), cx_after ≈ 690 (−34%), rz_after ≈ 257 (−31%)")
    lines.append("  Seuil divergence : 5%")
    lines.append("")

    if after_naive:
        new_gates = _avg(after_naive, "gate_count_after")
        new_cx    = _avg(after_naive, "two_qubit_after")
        new_rz    = _avg(after_naive, "rz_count_after")
        new_time  = _avg(after_naive, "compile_time_s")

        lines.append(f"  gates_after : {new_gates:.1f}  (attendu {EXPECTED['gates_after']:.0f})"
                     + _divergence_flag(new_gates, EXPECTED["gates_after"]))
        lines.append(f"  cx_after    : {new_cx:.1f}  (attendu {EXPECTED['cx_after']:.0f})"
                     + _divergence_flag(new_cx, EXPECTED["cx_after"]))
        lines.append(f"  rz_after    : {new_rz:.1f}  (attendu {EXPECTED['rz_after']:.0f})"
                     + _divergence_flag(new_rz, EXPECTED["rz_after"]))
        lines.append(f"  compile_time: {new_time:.3f}s")
        lines.append("")

        # Per-fidelity comparison
        lines.append("  Détail par fidélité :")
        col3 = "    {:<6} {:>12} {:>12} {:>12} {:>12} {:>12} {:>12}"
        lines.append(col3.format("fid", "ref_gates", "gates", "ref_cx", "cx", "ref_rz", "rz"))
        lines.append("    " + "-" * 78)
        for fid in ["f80", "f90", "f95"]:
            recs = _subset(records, "zx_global_naive", fid)
            if not recs:
                continue
            g = _avg(recs, "gate_count_after")
            cx = _avg(recs, "two_qubit_after")
            rz = _avg(recs, "rz_count_after")
            ref = REF[fid]
            lines.append(col3.format(
                f"[{fid.upper()}]",
                f"{ref['gates_after']:.0f}", f"{g:.0f}",
                f"{ref['cx_after']:.0f}", f"{cx:.0f}",
                f"{ref['rz_after']:.0f}", f"{rz:.0f}",
            ))
        lines.append("")
    else:
        lines.append("  ERREUR : aucun résultat pour zx_global_naive — vérifier les logs")
        lines.append("")

    # ── Section 4 : circuits Clifford+T ─────────────────────────────────────
    h2("4) Circuits Clifford+T — impact de la modification")
    lines.append("")
    lines.append("  La modification est EXCLUSIVEMENT dans optimize_global_naive.")
    lines.append("  Le dispatch nc_ratio envoie les circuits ML (nc_ratio > 0.05) vers optimize_global_naive.")
    lines.append("  Les circuits Clifford+T ont nc_ratio ≤ 0.05 → routés vers le pipeline fenêtré.")
    lines.append("  Le pipeline fenêtré N'APPELLE PAS optimize_global_naive.")
    lines.append("")
    lines.append("  => Circuits Clifford+T : 0% de delta attendu et confirmé par construction.")
    lines.append("     Aucune modification de code ne touche le chemin de code utilisé par ces circuits.")
    lines.append("")

    # ── Section 5 : verdict ─────────────────────────────────────────────────
    h2("5) Verdict")
    lines.append("")

    if after_naive:
        ref_gates = REF["all"]["gates_after"]
        ref_cx    = REF["all"]["cx_after"]
        ref_rz    = REF["all"]["rz_after"]
        ref_time  = REF["all"]["time"]

        gates_down = new_gates < ref_gates
        cx_down    = new_cx    < ref_cx
        rz_down    = new_rz    < ref_rz

        if gates_down and cx_down and rz_down:
            verdict = "GARDÉ"
            reason  = "gates ET CX ET Rz s'améliorent tous vs full_reduce — bilan positif sur les 3 métriques"
        elif gates_down and cx_down and not rz_down:
            verdict = "GARDÉ"
            reason  = "gates ET CX s'améliorent (Rz légèrement dégradé, acceptable)"
        elif not gates_down and not cx_down:
            verdict = "REVERTÉ"
            reason  = "ni gates ni CX n'ont diminué — aucun bénéfice mesurable"
        else:
            if new_gates < ref_gates:
                verdict = "GARDÉ"
                reason  = "bilan global positif sur gates"
            else:
                verdict = "REVERTÉ"
                reason  = "gates n'ont pas diminué, pas d'amélioration nette"

        lines.append(f"  Verdict : {verdict}")
        lines.append(f"  Raison  : {reason}")
        lines.append("")
        lines.append(f"  {'Métrique':<16} {'full_reduce':>14} {'teleport_reduce':>16} {'Delta':>12}")
        lines.append("  " + "-" * 60)
        lines.append(f"  {'gates_after':<16} {ref_gates:>14.0f} {new_gates:>16.0f} {_pct(new_gates, ref_gates):>12}")
        lines.append(f"  {'cx_after':<16} {ref_cx:>14.0f} {new_cx:>16.0f} {_pct(new_cx, ref_cx):>12}")
        lines.append(f"  {'rz_after':<16} {ref_rz:>14.0f} {new_rz:>16.0f} {_pct(new_rz, ref_rz):>12}")
        lines.append(f"  {'compile_time':<16} {ref_time:>14.3f} {new_time:>16.3f} {_pct(new_time, ref_time):>12}")
        lines.append("")

        if verdict == "REVERTÉ":
            lines.append("  ACTION REQUISE : remettre full_reduce dans optimize_global_naive (pass_zx_core.py:931)")
    else:
        verdict = "INDÉTERMINÉ"
        lines.append("  Verdict : INDÉTERMINÉ — données insuffisantes")

    lines.append("")
    lines.append(W)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== Benchmark post teleport_reduce ===\n")

    records = run_benchmark()

    save_csv(records, NEW_CSV)
    print(f"\nCSV sauvegardé → {NEW_CSV}")

    report = generate_report(records)
    print("\n" + report)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Rapport sauvegardé → {REPORT_PATH}")


if __name__ == "__main__":
    main()
