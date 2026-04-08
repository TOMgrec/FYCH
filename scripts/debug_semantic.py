"""Debug semantic bugs in topo_synth phase-polynomial synthesis.

Reproduces the sem=False bugs on CT and QAOA circuits by analyzing
block-by-block equivalence and tracing the Gray-Synth algorithm.

Output: results/debug_semantic.txt
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

os.chdir(r"c:\Users\leoyo\OneDrive\Bureau\Ecole\X24\2A\PSC\psc")
sys.path.insert(0, ".")

import networkx as nx
import numpy as np
import pyzx

from qiskit import QuantumCircuit
from qiskit import transpile as qk_transpile
from qiskit.quantum_info import Operator

from src.core.circuit import Circuit
from src.core.gate import CX, RZ
from src.core.operation import Op
from src.core.topology import set_nighthawk
from src.core.transpiler import Transpiler
from src.synthesis.phase_poly_synth import (
    PhasePolynomial,
    extract_blocks,
    topo_synth_pass,
    _find_best_gray_cx,
    _gray_synth_fallback,
    _greedy_final_parity,
)

_BASIS = ["rz", "sx", "cx", "x"]
ROOT = Path(".")
OUT = io.StringIO()


def log(msg: str = ""):
    print(msg)
    OUT.write(msg + "\n")


# -----------------------------------------------------------------------
# Topology
# -----------------------------------------------------------------------

def _topo(n: int) -> nx.Graph:
    nighthawk = set_nighthawk()
    nodes = sorted(nighthawk.nodes())[:n]
    return nx.convert_node_labels_to_integers(nighthawk.subgraph(nodes).copy())


# -----------------------------------------------------------------------
# Circuit loaders (same as benchmark)
# -----------------------------------------------------------------------

def _load_ct(path: str) -> QuantumCircuit | None:
    try:
        pzx_circ = pyzx.Circuit.load(path)
        basic = pzx_circ.to_basic_gates()
        qasm_str = basic.to_qasm()
        qc = QuantumCircuit.from_qasm_str(qasm_str)
        return qk_transpile(qc, basis_gates=_BASIS, optimization_level=1)
    except Exception as e:
        log(f"  LOAD ERROR: {e}")
        return None


def _load_qasm(path: str) -> QuantumCircuit | None:
    try:
        qc = QuantumCircuit.from_qasm_file(path)
        return qk_transpile(qc, basis_gates=_BASIS, optimization_level=1)
    except Exception as e:
        log(f"  LOAD ERROR: {e}")
        return None


# -----------------------------------------------------------------------
# Verbose Gray-Synth tracer
# -----------------------------------------------------------------------

def _trace_synthesize(pp: PhasePolynomial, coupling_graph: nx.Graph) -> dict:
    """Run Gray-Synth with verbose tracing, return diagnostic info."""
    n = pp.n_qubits
    qmap = pp.qubit_map
    inv_map = {g: l for l, g in qmap.items()}

    P = np.eye(n, dtype=int)
    remaining = set(range(len(pp.parities)))

    local_edges = []
    for u_g, v_g in coupling_graph.edges():
        if u_g in inv_map and v_g in inv_map:
            u_l, v_l = inv_map[u_g], inv_map[v_g]
            local_edges.append((u_l, v_l))
            local_edges.append((v_l, u_l))

    trace = {
        "n_parities": len(pp.parities),
        "n_local_edges": len(local_edges) // 2,
        "parities_satisfied": [],
        "parities_unsatisfied": [],
        "cx_emitted": 0,
        "fallback_used": 0,
        "fallback_failed": 0,
        "broke_early": False,
        "final_P": None,
        "final_parity_match": False,
        "output_gates": [],
    }

    output = []
    max_iterations = n * n * len(pp.parities) + n * n * 10
    iteration = 0

    while remaining and iteration < max_iterations:
        iteration += 1

        emitted = True
        while emitted:
            emitted = False
            for idx in list(remaining):
                target_p, theta = pp.parities[idx]
                for q in range(n):
                    if np.array_equal(P[q], target_p):
                        output.append(("rz", [qmap[q]], [theta]))
                        remaining.discard(idx)
                        trace["parities_satisfied"].append(idx)
                        emitted = True
                        break

        if not remaining:
            break

        best_cx = _find_best_gray_cx(P, remaining, pp.parities, local_edges, n)

        if best_cx is not None:
            ctrl_l, tgt_l = best_cx
            output.append(("cx", [qmap[ctrl_l], qmap[tgt_l]], []))
            P[tgt_l] = (P[tgt_l] + P[ctrl_l]) % 2
            trace["cx_emitted"] += 1
        else:
            fb = _gray_synth_fallback(
                P, remaining, pp.parities, coupling_graph, qmap, inv_map, n
            )
            if fb is not None:
                ctrl_l, tgt_l = fb
                output.append(("cx", [qmap[ctrl_l], qmap[tgt_l]], []))
                P[tgt_l] = (P[tgt_l] + P[ctrl_l]) % 2
                trace["cx_emitted"] += 1
                trace["fallback_used"] += 1
            else:
                trace["fallback_failed"] += 1
                trace["broke_early"] = True
                break

    if iteration >= max_iterations and remaining:
        trace["broke_early"] = True

    trace["parities_unsatisfied"] = sorted(remaining)
    trace["final_P"] = P.copy()

    # Final parity
    fp_gates = _greedy_final_parity(
        P, pp.final_parity, coupling_graph, qmap, inv_map, local_edges, n
    )
    output.extend(fp_gates)
    trace["cx_final_parity"] = sum(1 for g in fp_gates if g[0] == "cx")

    # Check if P reached final_parity (simulate fp_gates)
    P_after = P.copy()
    for gtype, qs, _ in fp_gates:
        if gtype == "cx":
            ctrl_g, tgt_g = qs
            if ctrl_g in inv_map and tgt_g in inv_map:
                c_l, t_l = inv_map[ctrl_g], inv_map[tgt_g]
                P_after[t_l] = (P_after[t_l] + P_after[c_l]) % 2
    trace["final_parity_match"] = bool(np.array_equal(P_after, pp.final_parity))

    trace["output_gates"] = output
    return trace


# -----------------------------------------------------------------------
# Block-by-block analysis
# -----------------------------------------------------------------------

def _build_qc_from_gates(gates, n_qubits):
    """Build a Qiskit QuantumCircuit from gate tuples."""
    qc = QuantumCircuit(n_qubits)
    for gtype, qs, params in gates:
        if gtype == "cx":
            qc.cx(qs[0], qs[1])
        elif gtype == "rz":
            qc.rz(params[0], qs[0])
        elif gtype == "sx":
            qc.sx(qs[0])
        elif gtype == "x":
            qc.x(qs[0])
    return qc


def _analyze_circuit(name: str, qc: QuantumCircuit):
    """Full block-by-block analysis of a circuit."""
    log(f"\n{'='*72}")
    log(f"CIRCUIT: {name}")
    log(f"  n_qubits = {qc.num_qubits}")
    log(f"  total gates = {len(qc.data)}")

    n = qc.num_qubits
    topo = _topo(n)

    # Build our Circuit
    circ = Circuit.from_qiskit(qc, topo)

    # Apply fusion (same as transpile_topo_aware pipeline step 1)
    t = Transpiler(circ)
    t.fusion()
    circ_fused = t.circuit

    # Extract blocks
    blocks = extract_blocks(circ_fused)
    phase_blocks = [(i, b) for i, b in enumerate(blocks) if b[0] == "phase_block"]
    log(f"  blocks after fusion: {len(blocks)} total, {len(phase_blocks)} phase_blocks")

    any_block_failed = False

    for block_idx, (orig_idx, (btype, gate_list, qubit_set)) in enumerate(phase_blocks):
        sorted_qubits = sorted(qubit_set)
        qubit_map = {i: q for i, q in enumerate(sorted_qubits)}
        inv_map = {g: l for l, g in qubit_map.items()}
        block_n = len(qubit_map)

        # Count original CX
        orig_cx = sum(1 for op in gate_list if isinstance(op.get_gate(), CX))
        orig_rz = sum(1 for op in gate_list if isinstance(op.get_gate(), RZ))

        log(f"\n  Bloc {block_idx+1}/{len(phase_blocks)} "
            f"(qubits {sorted_qubits}, {orig_cx} CX, {orig_rz} Rz)")

        # Check connectivity of block qubits in coupling graph
        block_subgraph = topo.subgraph(sorted_qubits)
        is_connected = nx.is_connected(block_subgraph)
        n_components = nx.number_connected_components(block_subgraph)
        local_edge_count = block_subgraph.number_of_edges()
        log(f"    Subgraph: {local_edge_count} edges, "
            f"connected={is_connected}, components={n_components}")

        if not is_connected:
            components = list(nx.connected_components(block_subgraph))
            log(f"    DISCONNECTED components: {[sorted(c) for c in components]}")

        # Build phase polynomial
        gate_tuples = []
        for op in gate_list:
            gate = op.get_gate()
            qs = op.get_qubits()
            if isinstance(gate, CX):
                gate_tuples.append(("cx", list(qs), []))
            elif isinstance(gate, RZ):
                gate_tuples.append(("rz", list(qs), [gate.theta]))

        pp = PhasePolynomial.from_gate_sequence(gate_tuples, qubit_map)

        # Show parities
        log(f"    Parities ({len(pp.parities)}):")
        for pidx, (pvec, theta) in enumerate(pp.parities):
            support = [qubit_map[i] for i in range(block_n) if pvec[i]]
            log(f"      [{pidx}] support={support} theta={theta:.4f}")

        log(f"    Final parity (identity={bool(np.array_equal(pp.final_parity, np.eye(block_n, dtype=int)))}):")
        if not np.array_equal(pp.final_parity, np.eye(block_n, dtype=int)):
            log(f"      {pp.final_parity.tolist()}")

        # Trace synthesis
        trace = _trace_synthesize(pp, topo)
        log(f"    Gray-Synth trace:")
        log(f"      Parities satisfied: {len(trace['parities_satisfied'])}/{trace['n_parities']}")
        log(f"      CX emitted (parities): {trace['cx_emitted']}")
        log(f"      CX emitted (final parity): {trace['cx_final_parity']}")
        log(f"      Fallback used: {trace['fallback_used']}")
        log(f"      Fallback failed: {trace['fallback_failed']}")
        log(f"      BROKE EARLY: {trace['broke_early']}")
        log(f"      Final P == target: {trace['final_parity_match']}")

        if trace["parities_unsatisfied"]:
            log(f"      UNSATISFIED parities: {trace['parities_unsatisfied']}")
            for pidx in trace["parities_unsatisfied"]:
                pvec, theta = pp.parities[pidx]
                support = [qubit_map[i] for i in range(block_n) if pvec[i]]
                log(f"        [{pidx}] support={support} theta={theta:.4f}")

        # Block-level semantic check (only if block_n <= 6 for tractable Operator)
        if block_n <= 6:
            # Original block as Qiskit circuit (on block_n qubits, local indices)
            qc_orig_block = QuantumCircuit(block_n)
            for gtype, qs, params in gate_tuples:
                if gtype == "cx":
                    c_l, t_l = inv_map[qs[0]], inv_map[qs[1]]
                    qc_orig_block.cx(c_l, t_l)
                elif gtype == "rz":
                    q_l = inv_map[qs[0]]
                    qc_orig_block.rz(params[0], q_l)

            # Synthesized block
            qc_synth_block = QuantumCircuit(block_n)
            for gtype, qs, params in trace["output_gates"]:
                if gtype == "cx":
                    if qs[0] in inv_map and qs[1] in inv_map:
                        c_l, t_l = inv_map[qs[0]], inv_map[qs[1]]
                        qc_synth_block.cx(c_l, t_l)
                    else:
                        log(f"    WARNING: CX({qs[0]},{qs[1]}) involves non-block qubit!")
                elif gtype == "rz":
                    if qs[0] in inv_map:
                        q_l = inv_map[qs[0]]
                        qc_synth_block.rz(params[0], q_l)

            try:
                equiv = Operator(qc_orig_block).equiv(Operator(qc_synth_block))
            except Exception as e:
                equiv = f"ERROR: {e}"

            log(f"    Block equiv: {equiv}")

            if equiv is False:
                any_block_failed = True
                log(f"    *** SEMANTIC BUG IN THIS BLOCK ***")

                # Diagnose cause
                if trace["broke_early"]:
                    log(f"    CAUSE: Gray-Synth broke early with "
                        f"{len(trace['parities_unsatisfied'])} unsatisfied parities")
                    log(f"           -> RZ gates were DROPPED silently")
                elif not trace["final_parity_match"]:
                    log(f"    CAUSE: Final parity synthesis failed "
                        f"(P != target after greedy + fallback)")
                else:
                    log(f"    CAUSE: Unknown (all parities satisfied, final parity OK)")

                # Show matrices if small enough
                if block_n <= 4:
                    log(f"    Original unitary:")
                    log(f"      {np.array(Operator(qc_orig_block)).round(3).tolist()}")
                    log(f"    Synthesized unitary:")
                    log(f"      {np.array(Operator(qc_synth_block)).round(3).tolist()}")
        else:
            log(f"    Block equiv: SKIP (block_n={block_n} > 6)")

    # Full circuit check
    log(f"\n  --- Full circuit semantic check ---")
    circ_orig = Circuit.from_qiskit(qc, topo)
    try:
        new_circ, _ = topo_synth_pass(circ_fused, topo)
        # We need to compare circ_fused (after fusion, before topo_synth)
        # with new_circ (after topo_synth)
        # But equiv() adds in_map/out_map swaps, so let's use the raw Operator
        qc_before = circ_fused.to_qiskit()
        qc_after = new_circ.to_qiskit()
        if n <= 8:
            full_equiv = Operator(qc_before).equiv(Operator(qc_after))
            log(f"  Full circuit equiv (fused vs topo_synth): {full_equiv}")
        else:
            log(f"  Full circuit equiv: SKIP (n={n} > 8)")
    except Exception as e:
        log(f"  Full circuit equiv: ERROR: {e}")

    return any_block_failed


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    log("=" * 72)
    log("DEBUG SEMANTIC BUGS IN TOPO_SYNTH")
    log("=" * 72)

    circuits_to_test = []

    # CT circuits (sem=False in benchmark)
    ct_affected = [
        ("CT/Fast/tof_3", "data/benchmark_cliffordT/Fast/tof_3_before", "ct"),
        ("CT/Fast/tof_4", "data/benchmark_cliffordT/Fast/tof_4_before", "ct"),
        ("CT/AT/barenco_tof_3", "data/benchmark_cliffordT/Arithmetic_and_Toffoli/barenco_tof_3_before", "ct"),
        ("CT/AT/barenco_tof_4", "data/benchmark_cliffordT/Arithmetic_and_Toffoli/barenco_tof_4_before", "ct"),
        ("CT/AT/mod5_4", "data/benchmark_cliffordT/Arithmetic_and_Toffoli/mod5_4_before", "ct"),
    ]

    # CT circuits that are OK (control group)
    ct_ok = [
        ("CT/Fast/QFT8 (OK)", "data/benchmark_cliffordT/Fast/QFT8_before", "ct"),
    ]

    # QAOA circuits (sem=False in benchmark)
    qaoa_affected = [
        ("QAOA/6q_p1", "resource/circuits/qaoa/qaoa_maxcut_6q_p1.qasm", "qasm"),
        ("QAOA/8q_p1", "resource/circuits/qaoa/qaoa_maxcut_8q_p1.qasm", "qasm"),
        ("QAOA/8q_p2", "resource/circuits/qaoa/qaoa_maxcut_8q_p2.qasm", "qasm"),
    ]

    for name, path, loader in ct_affected + ct_ok + qaoa_affected:
        if loader == "ct":
            qc = _load_ct(path)
        else:
            qc = _load_qasm(path)
        if qc is not None:
            circuits_to_test.append((name, qc))

    bug_count = 0
    for name, qc in circuits_to_test:
        has_bug = _analyze_circuit(name, qc)
        if has_bug:
            bug_count += 1

    log(f"\n{'='*72}")
    log(f"SUMMARY: {bug_count}/{len(circuits_to_test)} circuits have semantic bugs")
    log(f"{'='*72}")

    # Save
    outpath = ROOT / "results" / "debug_semantic.txt"
    outpath.write_text(OUT.getvalue(), encoding="utf-8")
    print(f"\nSaved to {outpath}")


if __name__ == "__main__":
    main()
