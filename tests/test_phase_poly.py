"""Tests for src.synthesis.phase_poly_synth."""
from __future__ import annotations

import numpy as np
import networkx as nx
import pytest

from src.synthesis.phase_poly_synth import (
    steiner_tree_approx,
    PhasePolynomial,
    extract_blocks,
    topo_synth_pass,
)
from src.core.circuit import Circuit
from src.core.gate import CX, RZ, H
from src.core.operation import Op


# ======================================================================
# A. steiner_tree_approx
# ======================================================================

class TestSteinerTree:

    def test_single_terminal(self):
        G = nx.path_graph(5)
        tree = steiner_tree_approx(G, {2})
        assert 2 in tree.nodes

    def test_two_terminals_path(self):
        G = nx.path_graph(5)  # 0-1-2-3-4
        tree = steiner_tree_approx(G, {0, 4})
        assert set(tree.nodes) >= {0, 4}
        assert all(G.has_edge(u, v) for u, v in tree.edges())

    def test_three_terminals_grid(self):
        G = nx.grid_2d_graph(3, 3)
        G = nx.convert_node_labels_to_integers(G)
        tree = steiner_tree_approx(G, {0, 4, 8})
        assert set(tree.nodes) >= {0, 4, 8}
        assert nx.is_tree(tree)
        assert all(G.has_edge(u, v) for u, v in tree.edges())

    def test_adjacent_terminals(self):
        G = nx.path_graph(3)
        tree = steiner_tree_approx(G, {0, 1})
        assert G.has_edge(0, 1)
        assert set(tree.nodes) >= {0, 1}

    def test_all_nodes_as_terminals(self):
        G = nx.cycle_graph(4)
        tree = steiner_tree_approx(G, {0, 1, 2, 3})
        assert set(tree.nodes) == {0, 1, 2, 3}
        assert nx.is_tree(tree)


# ======================================================================
# B. PhasePolynomial.from_gate_sequence
# ======================================================================

class TestPhasePolynomialConstruction:

    def test_single_rz(self):
        gates = [("rz", [0], [0.5])]
        qmap = {0: 0}
        pp = PhasePolynomial.from_gate_sequence(gates, qmap)
        assert len(pp.parities) == 1
        assert pp.parities[0][1] == 0.5
        np.testing.assert_array_equal(pp.parities[0][0], [1])

    def test_cx_then_rz(self):
        gates = [("cx", [0, 1], []), ("rz", [1], [0.3])]
        qmap = {0: 0, 1: 1}
        pp = PhasePolynomial.from_gate_sequence(gates, qmap)
        assert len(pp.parities) == 1
        np.testing.assert_array_equal(pp.parities[0][0], [1, 1])

    def test_final_parity_cx(self):
        gates = [("cx", [0, 1], [])]
        qmap = {0: 0, 1: 1}
        pp = PhasePolynomial.from_gate_sequence(gates, qmap)
        assert len(pp.parities) == 0
        expected = np.array([[1, 0], [1, 1]])
        np.testing.assert_array_equal(pp.final_parity, expected)

    def test_two_cx_chain(self):
        # CX(0,1) then CX(1,2): row1 = row1^row0 = [1,1,0], then row2 = row2^row1 = [1,1,1]
        gates = [("cx", [0, 1], []), ("cx", [1, 2], []), ("rz", [2], [0.9])]
        qmap = {0: 0, 1: 1, 2: 2}
        pp = PhasePolynomial.from_gate_sequence(gates, qmap)
        assert len(pp.parities) == 1
        np.testing.assert_array_equal(pp.parities[0][0], [1, 1, 1])

    def test_multiple_rz(self):
        gates = [
            ("cx", [0, 1], []),
            ("rz", [1], [0.3]),
            ("rz", [0], [0.7]),
        ]
        qmap = {0: 0, 1: 1}
        pp = PhasePolynomial.from_gate_sequence(gates, qmap)
        assert len(pp.parities) == 2
        np.testing.assert_array_equal(pp.parities[0][0], [1, 1])  # q1 after CX(0,1)
        np.testing.assert_array_equal(pp.parities[1][0], [1, 0])  # q0 unchanged


# ======================================================================
# C. Synthesis roundtrip tests
# ======================================================================

class TestSynthesisRoundtrip:

    def test_roundtrip_3q_linear(self):
        """3-qubit circuit on linear topology, semantic equivalence via Qiskit."""
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Operator

        qc_orig = QuantumCircuit(3)
        qc_orig.cx(0, 1)
        qc_orig.rz(0.7, 1)
        qc_orig.cx(1, 2)
        qc_orig.rz(1.2, 2)
        qc_orig.cx(0, 1)

        gates = [
            ("cx", [0, 1], []),
            ("rz", [1], [0.7]),
            ("cx", [1, 2], []),
            ("rz", [2], [1.2]),
            ("cx", [0, 1], []),
        ]
        qmap = {0: 0, 1: 1, 2: 2}
        pp = PhasePolynomial.from_gate_sequence(gates, qmap)

        topo = nx.path_graph(3)
        synth_gates = pp.synthesize(topo)

        qc_synth = QuantumCircuit(3)
        for gtype, qubits, params in synth_gates:
            if gtype == "cx":
                qc_synth.cx(qubits[0], qubits[1])
            elif gtype == "rz":
                qc_synth.rz(params[0], qubits[0])

        assert Operator(qc_orig).equiv(Operator(qc_synth))

    def test_roundtrip_2q_simple(self):
        """Simplest non-trivial case: CX-RZ-CX on 2 qubits."""
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Operator

        qc_orig = QuantumCircuit(2)
        qc_orig.cx(0, 1)
        qc_orig.rz(1.5, 1)
        qc_orig.cx(0, 1)

        gates = [
            ("cx", [0, 1], []),
            ("rz", [1], [1.5]),
            ("cx", [0, 1], []),
        ]
        qmap = {0: 0, 1: 1}
        pp = PhasePolynomial.from_gate_sequence(gates, qmap)

        topo = nx.path_graph(2)
        synth_gates = pp.synthesize(topo)

        qc_synth = QuantumCircuit(2)
        for gtype, qubits, params in synth_gates:
            if gtype == "cx":
                qc_synth.cx(qubits[0], qubits[1])
            elif gtype == "rz":
                qc_synth.rz(params[0], qubits[0])

        assert Operator(qc_orig).equiv(Operator(qc_synth))


# ======================================================================
# D. Topology constraint tests
# ======================================================================

class TestTopologyConstraint:

    def test_all_cx_on_edges(self):
        """All CX in synthesized output must be on coupling graph edges."""
        topo = nx.path_graph(5)
        gates = [
            ("cx", [0, 1], []),
            ("rz", [1], [0.5]),
            ("cx", [1, 2], []),
            ("cx", [2, 3], []),
            ("rz", [3], [0.8]),
        ]
        qmap = {0: 0, 1: 1, 2: 2, 3: 3}
        pp = PhasePolynomial.from_gate_sequence(gates, qmap)
        synth_gates = pp.synthesize(topo)

        for gtype, qubits, params in synth_gates:
            if gtype == "cx":
                assert topo.has_edge(qubits[0], qubits[1]), (
                    f"CX({qubits[0]},{qubits[1]}) not on topology edge"
                )

    def test_cx_on_grid_topology(self):
        """CX on 2x2 grid topology."""
        topo = nx.grid_2d_graph(2, 2)
        topo = nx.convert_node_labels_to_integers(topo)  # nodes: 0,1,2,3
        gates = [
            ("cx", [0, 1], []),
            ("cx", [1, 3], []),
            ("rz", [3], [0.4]),
            ("cx", [0, 2], []),
            ("rz", [2], [0.6]),
        ]
        qmap = {0: 0, 1: 1, 2: 2, 3: 3}
        pp = PhasePolynomial.from_gate_sequence(gates, qmap)
        synth_gates = pp.synthesize(topo)

        for gtype, qubits, params in synth_gates:
            if gtype == "cx":
                assert topo.has_edge(qubits[0], qubits[1]), (
                    f"CX({qubits[0]},{qubits[1]}) not on grid edge"
                )


# ======================================================================
# E. extract_blocks
# ======================================================================

class TestExtractBlocks:

    def _make_circuit(self, ops_data, n_qubits):
        topo = nx.path_graph(n_qubits)
        circ = Circuit(n_qubits, topo)
        for gate, qubits in ops_data:
            circ.add_op(gate, *qubits)
        return circ

    def test_single_block(self):
        circ = self._make_circuit([
            (CX(), [0, 1]),
            (RZ(0.5), [1]),
            (CX(), [1, 2]),
            (RZ(0.3), [2]),
            (CX(), [0, 1]),
        ], 3)
        blocks = extract_blocks(circ)
        assert len(blocks) == 1
        assert blocks[0][0] == "phase_block"

    def test_barrier_splits(self):
        circ = self._make_circuit([
            (CX(), [0, 1]),
            (RZ(0.5), [1]),
            (CX(), [0, 1]),
            (H(), [0]),          # barrier
            (CX(), [1, 2]),
            (RZ(0.3), [2]),
            (CX(), [1, 2]),
        ], 3)
        blocks = extract_blocks(circ)
        phase_blocks = [b for b in blocks if b[0] == "phase_block"]
        assert len(phase_blocks) == 2

    def test_small_block_passthrough(self):
        """Blocks with < 2 CX become passthrough."""
        circ = self._make_circuit([
            (CX(), [0, 1]),
            (RZ(0.5), [1]),
            (H(), [0]),
        ], 2)
        blocks = extract_blocks(circ)
        # The CX+RZ block has only 1 CX → passthrough
        phase_blocks = [b for b in blocks if b[0] == "phase_block"]
        assert len(phase_blocks) == 0


# ======================================================================
# F. topo_synth_pass (integration)
# ======================================================================

class TestTopoSynthPass:

    def test_guard_no_inflation(self):
        """The guard rejects synthesis if it increases CX count."""
        topo = nx.path_graph(3)
        circ = Circuit(3, topo)
        # Simple block already on topology edges
        circ.add_op(CX(), 0, 1)
        circ.add_op(RZ(0.5), 1)
        circ.add_op(CX(), 0, 1)

        new_circ, _ = topo_synth_pass(circ, topo)
        orig_cx = sum(1 for op in circ.ops if isinstance(op.get_gate(), CX))
        new_cx = sum(1 for op in new_circ.ops if isinstance(op.get_gate(), CX))
        assert new_cx <= orig_cx

    def test_passthrough_preserved(self):
        """Non phase-poly gates pass through unchanged."""
        topo = nx.path_graph(3)
        circ = Circuit(3, topo)
        circ.add_op(H(), 0)
        circ.add_op(H(), 1)

        new_circ, _ = topo_synth_pass(circ, topo)
        ops = list(new_circ.ops)
        assert len(ops) == 2
        assert all(isinstance(op.get_gate(), H) for op in ops)
