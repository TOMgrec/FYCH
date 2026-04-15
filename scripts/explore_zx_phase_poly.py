"""Explore: what does full_reduce / teleport_reduce produce in terms of
phase-polynomial blocks compared to the original circuit?

6 representative circuits: 2 ML, 2 CT, 2 QAOA.
Output → results/explore_zx_phase_poly.txt
"""
from __future__ import annotations

import copy
import io
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import logging
logging.basicConfig(level=logging.WARNING)

sys.setrecursionlimit(10000)

import networkx as nx
import numpy as np
import pyzx as zx
from pyzx.utils import VertexType
from qiskit import QuantumCircuit, qasm2
from qiskit import transpile as qiskit_transpile

from src.core.circuit import Circuit
from src.core.topology import set_nighthawk
from src.synthesis.phase_poly_synth import extract_blocks, PhasePolynomial

PROJECT_BASIS = ["cx", "rz", "sx", "x"]
PYZX_BASIS = ["cx", "rz", "h", "x", "z", "s", "t", "sdg", "tdg"]
TOPO = set_nighthawk()
TIMEOUT = 60

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_with_timeout(fn, timeout_s=TIMEOUT):
    """Run fn() in a thread with timeout. Returns (result, error_str)."""
    result = [None]
    error = [None]

    def _go():
        try:
            result[0] = fn()
        except Exception as e:
            error[0] = f"{type(e).__name__}: {e}"

    t = threading.Thread(target=_go, daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    if t.is_alive():
        return None, "TIMEOUT"
    if error[0]:
        return None, error[0]
    return result[0], None


def _block_stats(circuit: Circuit):
    """Extract phase-polynomial block statistics from a Circuit object."""
    blocks = extract_blocks(circuit)
    phase_blocks = [b for b in blocks if b[0] == "phase_block"]
    n_blocks = len(phase_blocks)
    if n_blocks == 0:
        return {
            "n_blocks": 0,
            "n_parities_total": 0,
            "avg_parities_per_block": 0.0,
            "avg_cx_per_block": 0.0,
        }

    from src.core.gate import CX as CXGate, RZ as RZGate

    total_parities = 0
    total_cx = 0
    for _, gate_list, qubit_set in phase_blocks:
        # Count CX in this block
        cx_count = sum(1 for op in gate_list if isinstance(op.get_gate(), CXGate))
        total_cx += cx_count

        # Build PhasePolynomial to count parities
        qubit_list = sorted(qubit_set)
        qubit_map = {i: q for i, q in enumerate(qubit_list)}
        reverse_map = {q: i for i, q in enumerate(qubit_list)}

        gate_seq = []
        for op in gate_list:
            g = op.get_gate()
            qubits = op.get_qubits()
            if isinstance(g, CXGate):
                gate_seq.append(("cx", [reverse_map[qubits[0]], reverse_map[qubits[1]]], []))
            elif isinstance(g, RZGate):
                gate_seq.append(("rz", [reverse_map[qubits[0]]], [g.theta]))

        try:
            pp = PhasePolynomial.from_gate_sequence(gate_seq, qubit_map)
            total_parities += len(pp.parities)
        except Exception:
            # Fallback: count RZ gates as proxy for parities
            total_parities += sum(1 for op in gate_list if isinstance(op.get_gate(), RZGate))

    return {
        "n_blocks": n_blocks,
        "n_parities_total": total_parities,
        "avg_parities_per_block": total_parities / n_blocks,
        "avg_cx_per_block": total_cx / n_blocks,
    }


def _block_stats_from_qiskit(qc: QuantumCircuit, topo: nx.Graph):
    """Convert Qiskit circuit to project Circuit, then extract block stats.
    Skip fusion to avoid deepcopy recursion on large linked-list circuits."""
    sub_topo = nx.subgraph(topo, range(min(qc.num_qubits, topo.number_of_nodes()))).copy()
    circ = Circuit.from_qiskit(qc, sub_topo)
    return _block_stats(circ), circ


def _count_cx_total(qc: QuantumCircuit) -> int:
    """Count total CX gates in a Qiskit circuit."""
    return sum(1 for inst in qc.data if inst.operation.name == "cx")


def _zx_graph_stats(g):
    """Stats about a PyZX graph."""
    n_vertices = g.num_vertices()
    n_edges = g.num_edges()

    # Count non-Clifford phases
    n_nc = 0
    for v in g.vertices():
        phase = g.phase(v)
        if phase != 0:
            # Clifford: multiples of 1/2 (i.e., k*pi/2)
            frac = phase % 2  # pyzx stores as Fraction of pi
            if hasattr(frac, 'denominator'):
                if frac.denominator > 2:
                    n_nc += 1
            else:
                # float
                val = float(frac)
                if abs(val * 2 - round(val * 2)) > 1e-6:
                    n_nc += 1

    # Count phase gadgets (degree-1 Z-spiders with non-zero phase, not I/O)
    inputs = set(g.inputs())
    outputs = set(g.outputs())
    gadgets = {}
    for v in g.vertices():
        if v in inputs or v in outputs:
            continue
        if g.type(v) == VertexType.Z and g.vertex_degree(v) == 1:
            phase = g.phase(v)
            if phase != 0:
                neighbors = list(g.neighbors(v))
                if neighbors:
                    hub = neighbors[0]
                    gadgets[v] = (hub, float(phase))

    return {
        "n_vertices": n_vertices,
        "n_edges": n_edges,
        "n_non_clifford": n_nc,
        "n_gadgets": len(gadgets),
        "gadgets": gadgets,
    }


def _qc_to_zx_graph(qc: QuantumCircuit):
    """Convert Qiskit circuit → PyZX graph."""
    # Transpile to a basis PyZX understands
    qc_base = qiskit_transpile(qc, basis_gates=PYZX_BASIS, optimization_level=0)
    qasm_str = qasm2.dumps(qc_base)
    zx_circ = zx.Circuit.from_qasm(qasm_str)
    g = zx_circ.to_graph()
    return g, zx_circ


def _extract_and_reload(g_reduced, n_qubits, topo):
    """Extract circuit from reduced ZX graph, reload as project Circuit,
    return block stats and CX count."""
    g_copy = g_reduced.copy()
    zx.to_graph_like(g_copy)
    c_extracted = zx.extract_circuit(g_copy)
    c_basic = c_extracted.to_basic_gates()
    qasm_str = c_basic.to_qasm()

    qc = qasm2.loads(qasm_str)
    qc = qiskit_transpile(qc, basis_gates=PROJECT_BASIS, optimization_level=1)

    cx_total = _count_cx_total(qc)
    sub_topo = nx.subgraph(topo, range(min(n_qubits, topo.number_of_nodes()))).copy()
    circ = Circuit.from_qiskit(qc, sub_topo)
    stats = _block_stats(circ)
    return stats, cx_total


def _teleport_and_reload(g_original, n_qubits, topo):
    """Apply teleport_reduce on copy, extract circuit, return block stats."""
    g_tel = g_original.copy()
    zx.teleport_reduce(g_tel)
    c_tel = zx.Circuit.from_graph(g_tel)
    c_basic = c_tel.to_basic_gates()
    qasm_str = c_basic.to_qasm()

    qc = qasm2.loads(qasm_str)
    qc = qiskit_transpile(qc, basis_gates=PROJECT_BASIS, optimization_level=1)

    cx_total = _count_cx_total(qc)
    sub_topo = nx.subgraph(topo, range(min(n_qubits, topo.number_of_nodes()))).copy()
    circ = Circuit.from_qiskit(qc, sub_topo)
    stats = _block_stats(circ)
    return stats, cx_total


# ---------------------------------------------------------------------------
# Circuit loaders
# ---------------------------------------------------------------------------

def load_ml(count=2):
    """Load first `count` ML circuits from benchmark suite."""
    suite = ROOT / "resource" / "circuits" / "benchmark_suite.txt"
    out = []
    for raw in suite.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        qasm_path = ROOT / line
        if not qasm_path.exists():
            continue
        try:
            qc_raw = QuantumCircuit.from_qasm_file(str(qasm_path))
            qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS, optimization_level=1)
            folder = qasm_path.parent.parent.name
            out.append({"name": f"ML/{folder}/{qasm_path.name}", "qc": qc, "cat": "ML"})
            if len(out) >= count:
                break
        except Exception:
            pass
    return out


def load_ct(count=2):
    """Load `count` Clifford+T circuits."""
    ct_root = ROOT / "data" / "benchmark_cliffordT" / "Fast"
    targets = ["barenco_tof_3_before", "barenco_tof_5_before"]
    out = []
    for fname in targets:
        f = ct_root / fname
        if not f.exists():
            continue
        try:
            zx_circ = zx.Circuit.load(str(f))
            basic = zx_circ.to_basic_gates()
            qc = qasm2.loads(basic.to_qasm())
            qc = qiskit_transpile(qc, basis_gates=PROJECT_BASIS, optimization_level=1)
            out.append({"name": f"CT/{fname}", "qc": qc, "cat": "CT"})
        except Exception:
            pass
        if len(out) >= count:
            break
    return out


def load_qaoa(count=2):
    """Load `count` QAOA circuits."""
    d = ROOT / "resource" / "circuits" / "qaoa"
    targets = ["qaoa_maxcut_6q_p1.qasm", "qaoa_maxcut_10q_p1.qasm"]
    out = []
    for fname in targets:
        f = d / fname
        if not f.exists():
            continue
        try:
            qc = qasm2.load(str(f))
            qc = qiskit_transpile(qc, basis_gates=PROJECT_BASIS, optimization_level=1)
            out.append({"name": f"QAOA/{fname}", "qc": qc, "cat": "QAOA"})
        except Exception:
            pass
        if len(out) >= count:
            break
    return out


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def analyze_circuit(entry, out):
    """Full analysis pipeline for one circuit."""
    name = entry["name"]
    qc = entry["qc"]
    n = qc.num_qubits
    cat = entry["cat"]

    out.write(f"\n{'='*80}\n")
    out.write(f"CIRCUIT: {name} ({cat}, {n} qubits)\n")
    out.write(f"{'='*80}\n")

    # --- Original ---
    orig_cx = _count_cx_total(qc)
    orig_stats, orig_circ = _block_stats_from_qiskit(qc, TOPO)

    out.write(f"\n--- Original circuit ---\n")
    out.write(f"  Total CX: {orig_cx}\n")
    out.write(f"  n_blocks:           {orig_stats['n_blocks']}\n")
    out.write(f"  n_parities_total:   {orig_stats['n_parities_total']}\n")
    out.write(f"  avg_parities/block: {orig_stats['avg_parities_per_block']:.2f}\n")
    out.write(f"  avg_cx/block:       {orig_stats['avg_cx_per_block']:.2f}\n")

    # --- Convert to ZX graph ---
    try:
        g, zx_circ = _qc_to_zx_graph(qc)
    except Exception as e:
        out.write(f"\n  ZX CONVERSION FAILED: {e}\n")
        return None

    g_stats = _zx_graph_stats(g)
    out.write(f"\n--- ZX graph (original) ---\n")
    out.write(f"  Vertices: {g_stats['n_vertices']}\n")
    out.write(f"  Edges:    {g_stats['n_edges']}\n")
    out.write(f"  Non-Clifford phases: {g_stats['n_non_clifford']}\n")
    out.write(f"  Phase gadgets (deg-1): {g_stats['n_gadgets']}\n")

    # --- full_reduce ---
    out.write(f"\n--- full_reduce ---\n")

    def _do_full_reduce():
        g_full = g.copy()
        zx.full_reduce(g_full)
        return g_full

    g_full, err = _run_with_timeout(_do_full_reduce)
    fr_stats = None
    fr_cx = None
    fr_block_stats = None
    if err:
        out.write(f"  full_reduce: {err}\n")
    else:
        fr_stats = _zx_graph_stats(g_full)
        out.write(f"  Vertices: {fr_stats['n_vertices']} (was {g_stats['n_vertices']})\n")
        out.write(f"  Edges:    {fr_stats['n_edges']} (was {g_stats['n_edges']})\n")
        out.write(f"  Non-Clifford phases: {fr_stats['n_non_clifford']} (was {g_stats['n_non_clifford']})\n")
        out.write(f"  Phase gadgets (deg-1): {fr_stats['n_gadgets']}\n")

        # Extract circuit
        def _do_extract_full():
            return _extract_and_reload(g_full, n, TOPO)

        result, err2 = _run_with_timeout(_do_extract_full)
        if err2:
            out.write(f"  EXTRACT_FAILED: {err2}\n")
        else:
            fr_block_stats, fr_cx = result
            out.write(f"  Extracted circuit CX: {fr_cx}\n")
            out.write(f"  n_blocks:           {fr_block_stats['n_blocks']}\n")
            out.write(f"  n_parities_total:   {fr_block_stats['n_parities_total']}\n")
            out.write(f"  avg_parities/block: {fr_block_stats['avg_parities_per_block']:.2f}\n")
            out.write(f"  avg_cx/block:       {fr_block_stats['avg_cx_per_block']:.2f}\n")

    # --- teleport_reduce ---
    out.write(f"\n--- teleport_reduce ---\n")

    def _do_teleport():
        return _teleport_and_reload(g, n, TOPO)

    tr_result, err3 = _run_with_timeout(_do_teleport)
    tr_block_stats = None
    tr_cx = None
    if err3:
        out.write(f"  teleport_reduce: {err3}\n")
    else:
        tr_block_stats, tr_cx = tr_result
        out.write(f"  Extracted circuit CX: {tr_cx}\n")
        out.write(f"  n_blocks:           {tr_block_stats['n_blocks']}\n")
        out.write(f"  n_parities_total:   {tr_block_stats['n_parities_total']}\n")
        out.write(f"  avg_parities/block: {tr_block_stats['avg_parities_per_block']:.2f}\n")
        out.write(f"  avg_cx/block:       {tr_block_stats['avg_cx_per_block']:.2f}\n")

    # --- Summary table ---
    out.write(f"\n--- Comparison table ---\n")
    out.write(f"{'':>25} {'Original':>12} {'full_reduce':>12} {'teleport_reduce':>16}\n")
    out.write(f"{'-'*70}\n")

    def _v(stats, key, fallback="N/A"):
        if stats is None:
            return fallback
        val = stats[key]
        if isinstance(val, float):
            return f"{val:.2f}"
        return str(val)

    out.write(f"{'Vertices ZX':>25} {g_stats['n_vertices']:>12} "
              f"{_v(fr_stats, 'n_vertices'):>12} {'--':>16}\n")
    out.write(f"{'Non-Clifford phases':>25} {g_stats['n_non_clifford']:>12} "
              f"{_v(fr_stats, 'n_non_clifford'):>12} {'--':>16}\n")
    out.write(f"{'Phase gadgets (deg-1)':>25} {g_stats['n_gadgets']:>12} "
              f"{_v(fr_stats, 'n_gadgets'):>12} {'--':>16}\n")
    out.write(f"{'n_blocks {{CX,Rz}}':>25} {orig_stats['n_blocks']:>12} "
              f"{_v(fr_block_stats, 'n_blocks'):>12} {_v(tr_block_stats, 'n_blocks'):>16}\n")
    out.write(f"{'n_parities total':>25} {orig_stats['n_parities_total']:>12} "
              f"{_v(fr_block_stats, 'n_parities_total'):>12} {_v(tr_block_stats, 'n_parities_total'):>16}\n")
    out.write(f"{'avg_cx_per_block':>25} {orig_stats['avg_cx_per_block']:>12.2f} "
              f"{_v(fr_block_stats, 'avg_cx_per_block'):>12} {_v(tr_block_stats, 'avg_cx_per_block'):>16}\n")
    out.write(f"{'Total CX (circuit)':>25} {orig_cx:>12} "
              f"{str(fr_cx) if fr_cx is not None else 'N/A':>12} "
              f"{str(tr_cx) if tr_cx is not None else 'N/A':>16}\n")

    # --- Verdict ---
    out.write(f"\n--- Verdict ---\n")

    if fr_block_stats is not None and orig_stats['n_parities_total'] > 0:
        delta_parity = (fr_block_stats['n_parities_total'] - orig_stats['n_parities_total'])
        delta_pct = delta_parity / orig_stats['n_parities_total'] * 100
        out.write(f"  full_reduce parities vs original: {delta_parity:+d} ({delta_pct:+.1f}%)\n")
        if delta_pct < -10:
            out.write(f"  -> full_reduce REDUCES parities significantly\n")
        elif delta_pct < 0:
            out.write(f"  -> full_reduce reduces parities modestly\n")
        else:
            out.write(f"  -> full_reduce does NOT reduce parities\n")

        if fr_block_stats['n_blocks'] > 0 and orig_stats['n_blocks'] > 0:
            if fr_block_stats['avg_cx_per_block'] < orig_stats['avg_cx_per_block']:
                out.write(f"  -> Blocks are SMALLER after extract_circuit "
                          f"(avg_cx {fr_block_stats['avg_cx_per_block']:.1f} vs {orig_stats['avg_cx_per_block']:.1f})\n")
            else:
                out.write(f"  -> Blocks are LARGER or same after extract_circuit "
                          f"(avg_cx {fr_block_stats['avg_cx_per_block']:.1f} vs {orig_stats['avg_cx_per_block']:.1f})\n")

        if fr_block_stats['n_blocks'] > orig_stats['n_blocks']:
            out.write(f"  -> H gates from extract_circuit FRAGMENT blocks "
                      f"({orig_stats['n_blocks']} -> {fr_block_stats['n_blocks']} blocks)\n")
        else:
            out.write(f"  -> No significant fragmentation "
                      f"({orig_stats['n_blocks']} -> {fr_block_stats['n_blocks']} blocks)\n")
    else:
        out.write(f"  full_reduce: insufficient data for verdict\n")

    if tr_block_stats is not None and orig_stats['n_parities_total'] > 0:
        delta_tr = (tr_block_stats['n_parities_total'] - orig_stats['n_parities_total'])
        delta_tr_pct = delta_tr / orig_stats['n_parities_total'] * 100
        out.write(f"  teleport_reduce parities vs original: {delta_tr:+d} ({delta_tr_pct:+.1f}%)\n")
        if abs(delta_tr_pct) < 5:
            out.write(f"  -> teleport_reduce is roughly NEUTRAL on parities\n")
        elif delta_tr_pct < 0:
            out.write(f"  -> teleport_reduce REDUCES parities\n")
        else:
            out.write(f"  -> teleport_reduce INCREASES parities\n")

    out.write("\n")

    return {
        "name": name,
        "cat": cat,
        "n_qubits": n,
        "orig_cx": orig_cx,
        "orig_parities": orig_stats["n_parities_total"],
        "fr_parities": fr_block_stats["n_parities_total"] if fr_block_stats else None,
        "fr_cx": fr_cx,
        "tr_parities": tr_block_stats["n_parities_total"] if tr_block_stats else None,
        "tr_cx": tr_cx,
    }


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    all_circuits = load_ml(2) + load_ct(2) + load_qaoa(2)
    print(f"Loaded {len(all_circuits)} circuits for exploration")

    buf = io.StringIO()
    buf.write("=" * 80 + "\n")
    buf.write("EXPLORATION: ZX full_reduce / teleport_reduce vs Phase-Polynomial Blocks\n")
    buf.write(f"Date: {time.strftime('%Y-%m-%d %H:%M')}\n")
    buf.write(f"Circuits: {len(all_circuits)} (2 ML + 2 CT + 2 QAOA)\n")
    buf.write("=" * 80 + "\n")

    summaries = []
    for i, entry in enumerate(all_circuits):
        print(f"[{i+1}/{len(all_circuits)}] Analyzing {entry['name']}...")
        t0 = time.time()
        try:
            s = analyze_circuit(entry, buf)
            elapsed = time.time() - t0
            print(f"  Done in {elapsed:.1f}s")
            if s:
                summaries.append(s)
        except Exception as e:
            elapsed = time.time() - t0
            print(f"  FAILED in {elapsed:.1f}s: {e}")
            buf.write(f"\n  ANALYSIS FAILED: {e}\n\n")

    # --- Global verdict ---
    buf.write("\n" + "=" * 80 + "\n")
    buf.write("GLOBAL VERDICT\n")
    buf.write("=" * 80 + "\n\n")

    # Compute average parity delta for full_reduce
    fr_deltas = []
    for s in summaries:
        if s["fr_parities"] is not None and s["orig_parities"] > 0:
            delta = (s["fr_parities"] - s["orig_parities"]) / s["orig_parities"] * 100
            fr_deltas.append(delta)
            buf.write(f"  {s['name']}: parities {s['orig_parities']} -> {s['fr_parities']} "
                      f"({delta:+.1f}%)\n")

    if fr_deltas:
        avg_delta = sum(fr_deltas) / len(fr_deltas)
        buf.write(f"\n  Average parity change with full_reduce: {avg_delta:+.1f}%\n\n")

        if avg_delta < -10:
            buf.write("  VERDICT: VIABLE\n")
            buf.write("  full_reduce reduit les parites de > 10% en moyenne.\n")
            buf.write("  Le pipeline unifie (ZX full_reduce -> extract -> phase-poly synth) a du potentiel.\n")
        elif avg_delta < -1:
            buf.write("  VERDICT: MODESTE\n")
            buf.write("  full_reduce reduit les parites de 1-10% en moyenne.\n")
            buf.write("  Gain marginal, implementer seulement si simple.\n")
        else:
            buf.write("  VERDICT: NON VIABLE\n")
            buf.write("  full_reduce ne reduit pas les parites (ou les augmente).\n")
            buf.write("  Le pipeline actuel est optimal pour les parites.\n")
            buf.write("  NOTE: full_reduce peut quand meme reduire les CX totaux via d'autres mecanismes\n")
            buf.write("  (simplification Clifford, fusion de spiders), mais pas via les parites.\n")
    else:
        buf.write("  VERDICT: INDETERMINE (pas assez de donnees)\n")

    # CX total comparison
    buf.write(f"\n--- CX total comparison ---\n")
    buf.write(f"{'Circuit':<40} {'Orig':>6} {'full_r':>8} {'telep':>8}\n")
    buf.write("-" * 65 + "\n")
    for s in summaries:
        fr = str(s['fr_cx']) if s['fr_cx'] is not None else "N/A"
        tr = str(s['tr_cx']) if s['tr_cx'] is not None else "N/A"
        buf.write(f"{s['name']:<40} {s['orig_cx']:>6} {fr:>8} {tr:>8}\n")

    text = buf.getvalue()
    print("\n" + text)

    outpath = ROOT / "results" / "explore_zx_phase_poly.txt"
    outpath.write_text(text, encoding="utf-8")
    print(f"\nSaved to {outpath}")
