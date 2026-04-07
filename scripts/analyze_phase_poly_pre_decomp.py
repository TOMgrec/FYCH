"""Analyse phase-polynomial PRÉ-décomposition IBM (Phase 0bis).

Compare avec Phase 0 (post-decompose, avg_block_cx=0.25, pct_in_blocks=29.7%).

Hypothèse : avant decompose(), les circuits ML ont de plus grands blocs
{CX, Rz} car les SX n'existent pas encore.

ML circuits : chargés depuis QASM brut (SANS qiskit_transpile vers IBM),
              puis fusion() uniquement.
CT circuits : chargés depuis pyzx → basic_gates → transpile Clifford+T
              (h/t/tdg/s/sdg/cx, PAS de SX), puis fusion() uniquement.

Deux analyses :
  A (stricte)  : blocs = sous-séquences maximales de {CX, Rz}
  B (étendue)  : blocs = sous-séquences maximales de
                 {CX, Rz, Rx, Ry, X, Y, Z, S, T, Sdg, Tdg}

Usage :
    python scripts/analyze_phase_poly_pre_decomp.py
    python -m scripts.analyze_phase_poly_pre_decomp
"""
from __future__ import annotations

import csv
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import networkx as nx
import pyzx as zx
from qiskit import QuantumCircuit
from qiskit import transpile as qiskit_transpile

from src.core.circuit import Circuit
from src.core.gate import (
    CX, RZ, RX, RY, X, Y, Z, S, T, Sdg, Tdg, H, SX, U,
    IBM_GATESET,
)
from src.core.topology import set_nighthawk
from src.core.transpiler import Transpiler

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUITE_PATH = ROOT / "resource" / "circuits" / "benchmark_suite.txt"
CLIFFORDT_ROOT = ROOT / "data" / "benchmark_cliffordT"
CLIFFORDT_SUBS = ["Fast", "Arithmetic_and_Toffoli", "QFT_and_Adders"]

# CT transpile basis : T/Tdg/S/Sdg → Rz(π/4) etc. pour éviter les noms
# non reconnus par Circuit.from_qiskit (tdg → "TDG" ≠ classe "Tdg").
# H reste présent comme barrière ; pas de SX introduit.
CT_BASIS = ["h", "rz", "cx", "x"]
MAX_CT_GATES = 800
TIMEOUT_S = 60

RESULTS_DIR = ROOT / "results"
CSV_PATH = RESULTS_DIR / "phase_poly_pre_decomp.csv"
TXT_PATH = RESULTS_DIR / "phase_poly_pre_decomp.txt"

# Résultats Phase 0 (post-decompose) pour table de comparaison
PHASE0 = {
    "avg_block_cx":    0.25,
    "avg_block_size":  1.40,
    "max_block_size":  3.70,
    "pct_in_blocks":  29.7,
}

CSV_FIELDS = [
    "analysis", "circuit_name", "circuit_type",
    "total_gates", "total_cx",
    "n_blocks_A", "avg_block_size_A", "max_block_size_A",
    "avg_block_cx_A", "avg_block_parities_A", "pct_in_blocks_A",
    "n_blocks_B", "avg_block_size_B", "max_block_size_B",
    "avg_block_cx_B", "pct_in_blocks_B",
]

# Viabilité
VIABLE_CX_THRESHOLD  = 3.0
VIABLE_PCT_THRESHOLD = 50.0

# ---------------------------------------------------------------------------
# Gate sets for block analysis
# ---------------------------------------------------------------------------

BLOCK_GATES_A: tuple = (CX, RZ)
BLOCK_GATES_B: tuple = (CX, RZ, RX, RY, X, Y, Z, S, T, Sdg, Tdg)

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
# NoCopy transpiler (évite le bug deepcopy de Python 3.13 avec NetworkX)
# ---------------------------------------------------------------------------

class _NoCopyTranspiler(Transpiler):
    def __init__(self, circuit: Circuit):
        self.circuit = circuit
        self.base = IBM_GATESET


# ---------------------------------------------------------------------------
# Block analysis
# ---------------------------------------------------------------------------

def _analyze_blocks(ops_list, block_types: tuple) -> dict:
    """
    Découpe en blocs maximaux consécutifs dont les portes appartiennent
    toutes à block_types. Pour chaque bloc, calcule les métriques demandées.

    La matrice de parité GF(2) est mise à jour UNIQUEMENT pour CX et RZ
    (même dans la version étendue B) — seules les rotations Z-phase
    contribuent à la structure phase-polynomial.
    """
    ops = list(ops_list)
    total_gates = len(ops)
    total_cx = sum(1 for op in ops if isinstance(op.get_gate(), CX))

    blocks: list[list] = []
    current: list = []
    for op in ops:
        if isinstance(op.get_gate(), block_types):
            current.append(op)
        else:
            if current:
                blocks.append(current)
                current = []
    if current:
        blocks.append(current)

    block_sizes, block_cx_counts, block_parities_counts = [], [], []
    gates_in_blocks_ge2 = 0

    for block in blocks:
        # Collect qubits involved in CX + RZ for parity matrix
        parity_qubits: set[int] = set()
        for op in block:
            if isinstance(op.get_gate(), (CX, RZ)):
                for q in op.get_qubits():
                    parity_qubits.add(q)
        bq_list = sorted(parity_qubits)
        bq_idx = {q: i for i, q in enumerate(bq_list)}
        nb = len(bq_list)

        P: list[list[int]] = [
            [1 if i == j else 0 for j in range(nb)] for i in range(nb)
        ]

        n_cx = 0
        parities: set[tuple] = set()

        for op in block:
            gate = op.get_gate()
            qs = op.get_qubits()
            if isinstance(gate, CX):
                c, t = qs[0], qs[1]
                if c in bq_idx and t in bq_idx:
                    ci, ti = bq_idx[c], bq_idx[t]
                    P[ti] = [P[ti][j] ^ P[ci][j] for j in range(nb)]
                n_cx += 1
            elif isinstance(gate, RZ) and qs[0] in bq_idx:
                qi = bq_idx[qs[0]]
                parities.add(tuple(P[qi]))

        size = len(block)
        block_sizes.append(size)
        block_cx_counts.append(n_cx)
        block_parities_counts.append(len(parities))
        if size >= 2:
            gates_in_blocks_ge2 += size

    n_blocks = len(blocks)
    return {
        "total_gates":        total_gates,
        "total_cx":           total_cx,
        "n_blocks":           n_blocks,
        "avg_block_size":     round(mean(block_sizes)          if block_sizes else 0.0, 2),
        "max_block_size":     max(block_sizes)                 if block_sizes else 0,
        "avg_block_cx":       round(mean(block_cx_counts)      if block_cx_counts else 0.0, 2),
        "avg_block_parities": round(mean(block_parities_counts) if block_parities_counts else 0.0, 2),
        "pct_in_blocks":      round(100.0 * gates_in_blocks_ge2 / total_gates if total_gates else 0.0, 1),
    }


# ---------------------------------------------------------------------------
# Gate histogram
# ---------------------------------------------------------------------------

def _gate_histogram(circ: Circuit) -> Counter:
    c: Counter = Counter()
    for op in circ.ops:
        c[type(op.get_gate()).__name__] += 1
    return c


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
# Pipeline : fusion() seul
# ---------------------------------------------------------------------------

def _apply_fusion_only(circuit: Circuit) -> Circuit:
    return _NoCopyTranspiler(circuit).fusion().get_circuit()


# ---------------------------------------------------------------------------
# Circuit loaders
# ---------------------------------------------------------------------------

def _load_ml_circuits() -> list[dict]:
    """Charge les 24 circuits ML depuis QASM brut (sans transpile IBM)."""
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
            qc = QuantumCircuit.from_qasm_file(str(qasm_path))   # brut, pas de transpile IBM
            n = qc.num_qubits
            topo = _topology(n)
            circ = Circuit.from_qiskit(qc, topo)
            folder = qasm_path.parent.parent.name
            name = f"ML/{folder}/{qasm_path.name}"
            circuits.append({"name": name, "circuit_type": "ML", "circ_raw": circ})
        except Exception as e:
            print(f"  LOAD ERROR {qasm_path.name}: {e}")

    return circuits


def _load_ct_circuits(max_gates: int = MAX_CT_GATES) -> list[dict]:
    """Charge les circuits Clifford+T via pyzx, puis transpile vers {H,T,...,CX} (sans SX)."""
    circuits = []
    if not CLIFFORDT_ROOT.exists():
        print(f"WARNING: {CLIFFORDT_ROOT} not found, skipping CT circuits.")
        return circuits

    for sub in CLIFFORDT_SUBS:
        folder = CLIFFORDT_ROOT / sub
        if not folder.exists():
            continue
        for f in sorted(folder.iterdir()):
            if not f.name.endswith("_before"):
                continue
            try:
                zx_circ = zx.Circuit.load(str(f))
                basic = zx_circ.to_basic_gates()
                if len(basic.gates) > max_gates:
                    continue
                qasm_str = basic.to_qasm()
                try:
                    from qiskit import qasm2
                    qc_raw = qasm2.loads(qasm_str)
                except Exception:
                    qc_raw = QuantumCircuit.from_qasm_str(qasm_str)

                # Transpile vers Clifford+T sans SX
                qc = qiskit_transpile(
                    qc_raw, basis_gates=CT_BASIS, optimization_level=0
                )
                n = qc.num_qubits
                topo = _topology(n)
                circ = Circuit.from_qiskit(qc, topo)
                name = f"CT/{sub}/{f.name}"
                circuits.append({"name": name, "circuit_type": "clifford_t", "circ_raw": circ})
            except Exception as e:
                print(f"  LOAD ERROR {f.name}: {e}")

    return circuits


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    sys.setrecursionlimit(100_000)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load ---
    print("=" * 72)
    print("  Chargement des circuits")
    print("=" * 72)
    ml_circuits = _load_ml_circuits()
    ct_circuits = _load_ct_circuits()
    all_circuits = ml_circuits + ct_circuits
    print(f"  ML: {len(ml_circuits)}  CT: {len(ct_circuits)}  Total: {len(all_circuits)}\n")

    # --- Gate histogram for first 5 circuits of each type ---
    print("=" * 72)
    print("  HISTOGRAMME DES TYPES DE PORTES (après fusion, 5 premiers par type)")
    print("=" * 72)

    for ctype_label, ctype_list in [("ML", ml_circuits), ("CT", ct_circuits)]:
        if not ctype_list:
            continue
        print(f"\n  -- {ctype_label} --")
        for entry in ctype_list[:5]:
            try:
                t0 = time.perf_counter()
                circ_fused = _run_with_timeout(_apply_fusion_only, entry["circ_raw"], timeout=TIMEOUT_S)
                elapsed = round(time.perf_counter() - t0, 3)
                hist = _gate_histogram(circ_fused)
                total = sum(hist.values())
                hstr = "  ".join(f"{k}={v}" for k, v in sorted(hist.items(), key=lambda x: -x[1]))
                print(f"  {entry['name'][-45:]:<45}  total={total}  [{hstr}]  ({elapsed:.2f}s)")
            except Exception as e:
                print(f"  {entry['name'][-45:]:<45}  ERROR: {e}")

    # --- Process all circuits ---
    print(f"\n{'='*72}")
    print("  ANALYSE A ({CX, Rz}) ET B ({CX,Rz,Rx,Ry,X,Y,Z,S,T,Sdg,Tdg})")
    print("=" * 72)

    records: list[dict] = []

    for i, entry in enumerate(all_circuits):
        name    = entry["name"]
        ctype   = entry["circuit_type"]
        circ_in = entry["circ_raw"]

        try:
            t0 = time.perf_counter()
            circ_fused = _run_with_timeout(_apply_fusion_only, circ_in, timeout=TIMEOUT_S)
            elapsed = round(time.perf_counter() - t0, 3)

            mA = _analyze_blocks(circ_fused.ops, BLOCK_GATES_A)
            mB = _analyze_blocks(circ_fused.ops, BLOCK_GATES_B)

            rec = {
                "analysis":          "pre_decomp",
                "circuit_name":      name,
                "circuit_type":      ctype,
                "total_gates":       mA["total_gates"],
                "total_cx":          mA["total_cx"],
                "n_blocks_A":        mA["n_blocks"],
                "avg_block_size_A":  mA["avg_block_size"],
                "max_block_size_A":  mA["max_block_size"],
                "avg_block_cx_A":    mA["avg_block_cx"],
                "avg_block_parities_A": mA["avg_block_parities"],
                "pct_in_blocks_A":   mA["pct_in_blocks"],
                "n_blocks_B":        mB["n_blocks"],
                "avg_block_size_B":  mB["avg_block_size"],
                "max_block_size_B":  mB["max_block_size"],
                "avg_block_cx_B":    mB["avg_block_cx"],
                "pct_in_blocks_B":   mB["pct_in_blocks"],
            }
            records.append(rec)

            print(
                f"[{i+1:3d}/{len(all_circuits)}] {name[-50:]:<50}"
                f"  A: blocs={mA['n_blocks']} avg_cx={mA['avg_block_cx']:.2f}"
                f" pct={mA['pct_in_blocks']:.1f}%"
                f"  B: blocs={mB['n_blocks']} avg_cx={mB['avg_block_cx']:.2f}"
                f" pct={mB['pct_in_blocks']:.1f}%  ({elapsed:.2f}s)"
            )
        except Exception as e:
            import traceback as _tb
            print(f"[{i+1:3d}] ERROR {name}: {e}")
            _tb.print_exc()

    # --- CSV ---
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(records)
    print(f"\nCSV -> {CSV_PATH}")

    if not records:
        print("Aucun résultat.")
        return

    # --- Analysis ---
    def col(key, subset=None):
        s = subset if subset is not None else records
        return [r[key] for r in s]

    ml_recs = [r for r in records if r["circuit_type"] == "ML"]
    ct_recs = [r for r in records if r["circuit_type"] == "clifford_t"]

    lines = []
    W = "=" * 80

    lines.append(W)
    lines.append("  ANALYSE PHASE-POLYNOMIAL PRÉ-DÉCOMPOSE IBM (Phase 0bis)")
    lines.append(W)
    lines.append("")

    # --- Table de comparaison ML ---
    def _stats(recs, key):
        return mean(col(key, recs)) if recs else float("nan")

    lines.append("  === CIRCUITS ML ===")
    lines.append("")
    lines.append(f"  {'Métrique':<32} {'Phase 0':>10} {'0bis-A':>10} {'0bis-B':>10}")
    lines.append("  " + "-" * 64)
    comparisons_ml = [
        ("avg_block_cx",   "avg_block_cx_A",   "avg_block_cx_B"),
        ("avg_block_size", "avg_block_size_A",  "avg_block_size_B"),
        ("max_block_size", "max_block_size_A",  "max_block_size_B"),
        ("pct_in_blocks",  "pct_in_blocks_A",   "pct_in_blocks_B"),
    ]
    labels = {
        "avg_block_cx":   "avg_block_cx",
        "avg_block_size": "avg_block_size",
        "max_block_size": "avg(max_block_size)",
        "pct_in_blocks":  "pct_gates_in_blocks",
    }
    for ph0_key, ka, kb in comparisons_ml:
        v0  = PHASE0.get(ph0_key, float("nan"))
        vA  = _stats(ml_recs, ka)
        vB  = _stats(ml_recs, kb)
        lines.append(f"  {labels[ph0_key]:<32} {v0:>10.2f} {vA:>10.2f} {vB:>10.2f}")
    lines.append("")

    # Verdict ML
    vA_cx  = _stats(ml_recs, "avg_block_cx_A")
    vA_pct = _stats(ml_recs, "pct_in_blocks_A")
    vB_cx  = _stats(ml_recs, "avg_block_cx_B")
    vB_pct = _stats(ml_recs, "pct_in_blocks_B")

    viable_A = vA_cx >= VIABLE_CX_THRESHOLD and vA_pct >= VIABLE_PCT_THRESHOLD
    viable_B = vB_cx >= VIABLE_CX_THRESHOLD and vB_pct >= VIABLE_PCT_THRESHOLD

    if viable_A or viable_B:
        vers = "A" if viable_A else "B"
        lines.append(f"  VERDICT ML : VIABLE (version {vers})")
        lines.append("  → Extraire les blocs AVANT decompose() est profitable.")
    else:
        lines.append("  VERDICT ML : NON VIABLE même pré-decompose.")
        lines.append("  → Les circuits ML variationnels n'ont pas de structure")
        lines.append("    phase-polynomial exploitable (U3/SX fragmentent tout).")
        lines.append("    Recommandation : Option B (rotations de Pauli) ou abandon")
        lines.append("    de la synthèse topology-aware pour les circuits ML.")
    lines.append("")

    # --- Table CT ---
    if ct_recs:
        lines.append("  === CIRCUITS CLIFFORD+T ===")
        lines.append("")
        lines.append(f"  {'Métrique':<32} {'0bis-A':>10} {'0bis-B':>10}")
        lines.append("  " + "-" * 54)
        for ph0_key, ka, kb in comparisons_ml:
            vA = _stats(ct_recs, ka)
            vB = _stats(ct_recs, kb)
            lines.append(f"  {labels[ph0_key]:<32} {vA:>10.2f} {vB:>10.2f}")
        lines.append("")

        ctA_cx  = _stats(ct_recs, "avg_block_cx_A")
        ctA_pct = _stats(ct_recs, "pct_in_blocks_A")
        ctB_cx  = _stats(ct_recs, "avg_block_cx_B")
        ctB_pct = _stats(ct_recs, "pct_in_blocks_B")

        viable_ct_A = ctA_cx >= VIABLE_CX_THRESHOLD and ctA_pct >= VIABLE_PCT_THRESHOLD
        viable_ct_B = ctB_cx >= VIABLE_CX_THRESHOLD and ctB_pct >= VIABLE_PCT_THRESHOLD

        if viable_ct_A or viable_ct_B:
            vers = "A+B" if viable_ct_A and viable_ct_B else ("A" if viable_ct_A else "B")
            lines.append(f"  VERDICT CT : VIABLE (version {vers})")
            lines.append("  → Gray-Synth pertinent pour les circuits Clifford+T.")
            lines.append("    Recommandation : dispatcher sur type de circuit.")
        else:
            lines.append("  VERDICT CT : NON VIABLE.")
            lines.append("  → Résultat inattendu — inspecter les circuits CT.")
        lines.append("")
    else:
        lines.append("  (Aucun circuit CT chargé.)")
        lines.append("")

    # --- Per-circuit table ---
    lines.append(f"  {'Circuit':<55} {'A:cx':>6} {'A:pct':>7} {'B:cx':>6} {'B:pct':>7}")
    lines.append("  " + "-" * 84)
    for r in records:
        marker = "[ML]" if r["circuit_type"] == "ML" else "[CT]"
        lines.append(
            f"  {marker} {r['circuit_name'][-50:]:<50}"
            f" {r['avg_block_cx_A']:>6.2f} {r['pct_in_blocks_A']:>6.1f}%"
            f" {r['avg_block_cx_B']:>6.2f} {r['pct_in_blocks_B']:>6.1f}%"
        )
    lines.append("")
    lines.append(W)

    report = "\n".join(lines)
    print("\n" + report)

    TXT_PATH.write_text(report, encoding="utf-8")
    print(f"\nRapport -> {TXT_PATH}")


if __name__ == "__main__":
    main()
