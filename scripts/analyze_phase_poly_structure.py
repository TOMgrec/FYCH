"""Analyse la structure en blocs phase-polynomial des 24 circuits ML du benchmark.

Usage:
    python -m scripts.analyze_phase_poly_structure
    python scripts/analyze_phase_poly_structure.py

Sortie :
    results/phase_poly_structure.csv
    results/phase_poly_structure.txt
"""
from __future__ import annotations

import csv
import sys
import threading
import time
from pathlib import Path
from statistics import mean, median

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from qiskit import QuantumCircuit
from qiskit import transpile as qiskit_transpile

from src.core.circuit import Circuit
from src.core.topology import set_nighthawk
from src.core.transpiler import Transpiler
from src.core.gate import CX, RZ, IBM_GATESET

import networkx as nx

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUITE_PATH = ROOT / "resource" / "circuits" / "benchmark_suite.txt"
PROJECT_BASIS = ["rz", "sx", "cx", "x"]
TIMEOUT_S = 60

RESULTS_DIR = ROOT / "results"
CSV_PATH = RESULTS_DIR / "phase_poly_structure.csv"
TXT_PATH = RESULTS_DIR / "phase_poly_structure.txt"

CSV_FIELDS = [
    "circuit_name",
    "total_gates",
    "total_cx",
    "n_blocks",
    "avg_block_size",
    "max_block_size",
    "avg_block_cx",
    "avg_block_rz",
    "avg_block_parities",
    "total_cx_lower_bound",
    "pct_gates_in_blocks",
]

# ---------------------------------------------------------------------------
# Topology helper
# ---------------------------------------------------------------------------

_topo_cache: dict[int, nx.Graph] = {}

def _topology(n_qubits: int) -> nx.Graph:
    if n_qubits not in _topo_cache:
        topo = set_nighthawk()
        nodes = sorted(topo.nodes())[:n_qubits]
        _topo_cache[n_qubits] = nx.convert_node_labels_to_integers(
            topo.subgraph(nodes).copy()
        )
    return _topo_cache[n_qubits]


# ---------------------------------------------------------------------------
# Phase-polynomial block analysis
# ---------------------------------------------------------------------------

def _analyze_blocks(ops_list) -> dict:
    """
    Découpe la liste d'opérations en blocs phase-polynomial (CX + Rz seulement).
    Calcule les métriques demandées.
    """
    ops = list(ops_list)
    total_gates = len(ops)

    # Collect all qubit indices to determine n_qubits
    all_qubits: set[int] = set()
    for op in ops:
        for q in op.get_qubits():
            all_qubits.add(q)
    n_qubits = max(all_qubits) + 1 if all_qubits else 0

    blocks: list[list] = []  # list of (gate, qubits) sequences
    current_block: list = []

    for op in ops:
        gate = op.get_gate()
        is_pp = isinstance(gate, (CX, RZ))
        if is_pp:
            current_block.append(op)
        else:
            if current_block:
                blocks.append(current_block)
                current_block = []
    if current_block:
        blocks.append(current_block)

    # Compute per-block metrics
    block_sizes = []
    block_cx_counts = []
    block_rz_counts = []
    block_parities_counts = []
    cx_lower_bound_total = 0
    gates_in_blocks_ge2 = 0

    for block in blocks:
        block_qubits: set[int] = set()
        for op in block:
            for q in op.get_qubits():
                block_qubits.add(q)
        bq_list = sorted(block_qubits)
        bq_idx = {q: i for i, q in enumerate(bq_list)}
        nb = len(bq_list)

        # Parity matrix (GF(2)), identity init
        P: list[list[int]] = [
            [1 if i == j else 0 for j in range(nb)] for i in range(nb)
        ]

        n_cx = 0
        n_rz = 0
        parities: set[tuple] = set()

        for op in block:
            gate = op.get_gate()
            qs = op.get_qubits()
            if isinstance(gate, CX):
                c, t = qs[0], qs[1]
                if c in bq_idx and t in bq_idx:
                    ci, ti = bq_idx[c], bq_idx[t]
                    # P[t] ^= P[c]
                    P[ti] = [P[ti][j] ^ P[ci][j] for j in range(nb)]
                n_cx += 1
            elif isinstance(gate, RZ):
                q = qs[0]
                if q in bq_idx:
                    qi = bq_idx[q]
                    parities.add(tuple(P[qi]))
                n_rz += 1

        n_parities = len(parities)

        # Steiner lower bound: sum over distinct parities of (|support(t_i)| - 1)
        parity_rows = [list(p) for p in parities]
        steiner_lb = sum(sum(row) - 1 for row in parity_rows if sum(row) > 0)
        cx_lower_bound_total += steiner_lb

        size = len(block)
        block_sizes.append(size)
        block_cx_counts.append(n_cx)
        block_rz_counts.append(n_rz)
        block_parities_counts.append(n_parities)

        if size >= 2:
            gates_in_blocks_ge2 += size

    total_cx = sum(1 for op in ops if isinstance(op.get_gate(), CX))
    n_blocks = len(blocks)

    avg_block_size     = mean(block_sizes)      if block_sizes else 0.0
    max_block_size     = max(block_sizes)       if block_sizes else 0
    avg_block_cx       = mean(block_cx_counts)  if block_cx_counts else 0.0
    avg_block_rz       = mean(block_rz_counts)  if block_rz_counts else 0.0
    avg_block_parities = mean(block_parities_counts) if block_parities_counts else 0.0
    pct_in_blocks      = 100.0 * gates_in_blocks_ge2 / total_gates if total_gates else 0.0

    return {
        "total_gates": total_gates,
        "total_cx": total_cx,
        "n_blocks": n_blocks,
        "avg_block_size": round(avg_block_size, 2),
        "max_block_size": max_block_size,
        "avg_block_cx": round(avg_block_cx, 2),
        "avg_block_rz": round(avg_block_rz, 2),
        "avg_block_parities": round(avg_block_parities, 2),
        "total_cx_lower_bound": cx_lower_bound_total,
        "pct_gates_in_blocks": round(pct_in_blocks, 1),
    }


# ---------------------------------------------------------------------------
# Timeout wrapper
# ---------------------------------------------------------------------------

def _run_with_timeout(func, *args, timeout: int = TIMEOUT_S):
    result = [None]
    exc = [None]

    def target():
        try:
            result[0] = func(*args)
        except Exception as e:
            exc[0] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError(f"timeout after {timeout}s")
    if exc[0] is not None:
        raise exc[0]
    return result[0]


# ---------------------------------------------------------------------------
# Pipeline: pré-routing (fusion + decompose + commute_and_cancel)
# ---------------------------------------------------------------------------

class _NoCopyTranspiler(Transpiler):
    """Transpiler sans deepcopy — sûr en lecture seule pour l'analyse."""
    def __init__(self, circuit: Circuit):
        self.circuit = circuit   # pas de copy.deepcopy
        self.base = IBM_GATESET


def _apply_pre_routing(qc: QuantumCircuit) -> Circuit:
    n = qc.num_qubits
    topo = _topology(n)
    circ = Circuit.from_qiskit(qc, topo)
    out = (
        _NoCopyTranspiler(circ)
        .fusion()
        .decompose()
        .commute_and_cancel()
        .get_circuit()
    )
    return out


# ---------------------------------------------------------------------------
# Load ML circuits
# ---------------------------------------------------------------------------

def _load_ml_circuits() -> list[dict]:
    circuits = []
    if not SUITE_PATH.exists():
        print(f"ERROR: {SUITE_PATH} not found.")
        return circuits

    for raw in SUITE_PATH.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        qasm_path = ROOT / line
        if not qasm_path.exists():
            print(f"  WARNING: {qasm_path} not found, skipping.")
            continue
        try:
            qc_raw = QuantumCircuit.from_qasm_file(str(qasm_path))
            qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS, optimization_level=1)
            folder = qasm_path.parent.parent.name
            name = f"{folder}/{qasm_path.name}"
            circuits.append({"name": name, "qc": qc})
        except Exception as e:
            print(f"  LOAD ERROR {qasm_path.name}: {e}")

    return circuits


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    sys.setrecursionlimit(100_000)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    circuits = _load_ml_circuits()
    print(f"Circuits ML chargés : {len(circuits)}\n")

    records: list[dict] = []

    for i, entry in enumerate(circuits):
        name = entry["name"]
        qc = entry["qc"]
        print(f"[{i+1:2d}/{len(circuits)}] {name}  (n={qc.num_qubits}, gates={qc.size()})")

        try:
            t0 = time.perf_counter()
            circ_out = _run_with_timeout(_apply_pre_routing, qc, timeout=TIMEOUT_S)
            elapsed = round(time.perf_counter() - t0, 3)

            metrics = _analyze_blocks(circ_out.ops)
            metrics["circuit_name"] = name
            records.append(metrics)

            print(
                f"         gates={metrics['total_gates']}  cx={metrics['total_cx']}"
                f"  blocks={metrics['n_blocks']}  avg_cx/block={metrics['avg_block_cx']}"
                f"  pct_in_blocks={metrics['pct_gates_in_blocks']}%  ({elapsed:.2f}s)"
            )
        except Exception as e:
            import traceback as _tb
            print(f"         ERROR: {e}")
            _tb.print_exc()

    # ---------------------------------------------------------------------------
    # CSV
    # ---------------------------------------------------------------------------
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(records)
    print(f"\nCSV -> {CSV_PATH}")

    # ---------------------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------------------
    if not records:
        print("Aucun résultat.")
        return

    def col(key):
        return [r[key] for r in records]

    avg_block_cx_all      = mean(col("avg_block_cx"))
    avg_pct_in_blocks_all = mean(col("pct_gates_in_blocks"))
    avg_block_size_all    = mean(col("avg_block_size"))
    avg_n_blocks_all      = mean(col("n_blocks"))
    avg_max_block         = mean(col("max_block_size"))
    avg_total_cx          = mean(col("total_cx"))
    avg_block_parities    = mean(col("avg_block_parities"))
    avg_cx_lb             = mean(col("total_cx_lower_bound"))

    lines = []
    W = "=" * 72
    lines.append(W)
    lines.append("  ANALYSE STRUCTURE PHASE-POLYNOMIAL — 24 circuits ML")
    lines.append(W)
    lines.append("")
    lines.append(f"  Circuits analysés         : {len(records)}")
    lines.append(f"  Total CX moyen            : {avg_total_cx:.1f}")
    lines.append(f"  Nb blocs moyen            : {avg_n_blocks_all:.1f}")
    lines.append(f"  Taille bloc moyenne       : {avg_block_size_all:.2f} portes")
    lines.append(f"  Taille bloc maximale moy. : {avg_max_block:.1f} portes")
    lines.append(f"  CX moyen par bloc         : {avg_block_cx_all:.2f}")
    lines.append(f"  Parités distinctes / bloc : {avg_block_parities:.2f}")
    lines.append(f"  Borne inf. Steiner moy.   : {avg_cx_lb:.1f} CX")
    lines.append(f"  % portes dans blocs ≥2    : {avg_pct_in_blocks_all:.1f}%")
    lines.append("")

    # Per-circuit table
    lines.append(f"  {'Circuit':<50} {'blocs':>6} {'avg_cx':>7} {'pct':>7}")
    lines.append("  " + "-" * 72)
    for r in records:
        lines.append(
            f"  {r['circuit_name']:<50} {r['n_blocks']:>6} "
            f"{r['avg_block_cx']:>7.2f} {r['pct_gates_in_blocks']:>6.1f}%"
        )

    lines.append("")
    lines.append(W)

    # Verdict
    VIABLE_CX_THRESHOLD  = 3.0
    VIABLE_PCT_THRESHOLD = 50.0

    if avg_block_cx_all >= VIABLE_CX_THRESHOLD and avg_pct_in_blocks_all >= VIABLE_PCT_THRESHOLD:
        verdict = (
            "VIABLE : la synthèse topology-aware a du matériau\n"
            f"  (avg_block_cx={avg_block_cx_all:.2f} ≥ {VIABLE_CX_THRESHOLD},"
            f" pct_gates_in_blocks={avg_pct_in_blocks_all:.1f}% ≥ {VIABLE_PCT_THRESHOLD}%)"
        )
    else:
        reasons = []
        if avg_block_cx_all < VIABLE_CX_THRESHOLD:
            reasons.append(f"avg_block_cx={avg_block_cx_all:.2f} < {VIABLE_CX_THRESHOLD}")
        if avg_pct_in_blocks_all < VIABLE_PCT_THRESHOLD:
            reasons.append(f"pct_gates_in_blocks={avg_pct_in_blocks_all:.1f}% < {VIABLE_PCT_THRESHOLD}%")
        verdict = "NON VIABLE : blocs trop petits, la synthèse n'aura pas assez de CX à ré-optimiser\n  (" + "; ".join(reasons) + ")"

    lines.append("")
    lines.append("  VERDICT : " + verdict)
    lines.append("")
    lines.append(W)

    report = "\n".join(lines)
    print("\n" + report)

    TXT_PATH.write_text(report, encoding="utf-8")
    print(f"\nRapport -> {TXT_PATH}")


if __name__ == "__main__":
    main()
