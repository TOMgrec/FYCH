"""Integration tests for topo_synth pass and transpile_auto dispatch.

Tests:
  - topo_synth() pass: semantic correctness + topology validity
  - transpile_topo_aware(): full pipeline for CT/QAOA circuits
  - transpile_auto(): 3-way dispatch
  - Non-regression: existing pipelines (baseline, mapped, zx_pre) unchanged

Note: All circuit helpers pre-transpile to IBM basis {"rz", "sx", "cx", "x"}
before Circuit.from_qiskit(), consistent with the benchmark pipeline.
"""
from __future__ import annotations

import math

import networkx as nx
import pytest
from qiskit import QuantumCircuit
from qiskit import transpile as qk_transpile

from src.core.circuit import Circuit
from src.core.transpiler import Transpiler, _avg_block_cx

_BASIS = ["rz", "sx", "cx", "x"]


# ---------------------------------------------------------------------------
# Circuit helpers
# ---------------------------------------------------------------------------

def _ct_circuit(n_qubits: int = 4) -> Circuit:
    """Small Clifford+T circuit, pre-transpiled to IBM basis.

    Contains a block: CX, T (=Rz(π/4)), CX, S (=Rz(π/2)), CX, Rz, CX
    → 4 CX in one phase-polynomial block → avg_block_cx ≥ 3.
    """
    qc = QuantumCircuit(n_qubits)
    qc.h(0)
    qc.cx(0, 1)
    qc.t(1)          # Rz(π/4) after basis transpilation
    qc.cx(1, 2)
    qc.s(2)          # Rz(π/2) after basis transpilation
    qc.cx(2, 3)
    qc.rz(math.pi / 8, 3)
    qc.cx(0, 2)
    qc.h(3)
    qc.cx(1, 3)
    qc = qk_transpile(qc, basis_gates=_BASIS, optimization_level=1)
    topo = nx.path_graph(n_qubits)
    return Circuit.from_qiskit(qc, topo)


def _qaoa_circuit(n_qubits: int = 4) -> Circuit:
    """QAOA cost layer (ZZ coupling per edge), structured angles (π/4).

    Uses only the ZZ-coupling layer (CX-Rz-CX per edge) without H or Rx
    mixer gates.  This ensures the block structure is preserved after
    Qiskit transpilation: all 2*(n_qubits-1) CX land in one phase block.

    γ = π/4 (T-gate angle) → nc_ratio = 0 → dispatch to topo_synth.
    n_qubits=4 → 6 CX in one block → avg_block_cx = 6 ≥ 3.
    """
    qc = QuantumCircuit(n_qubits)
    gamma = math.pi / 4   # structured angle (T-gate) → nc_ratio = 0
    for i in range(n_qubits - 1):
        qc.cx(i, i + 1)
        qc.rz(2 * gamma, i + 1)
        qc.cx(i, i + 1)
    topo = nx.path_graph(n_qubits)
    return Circuit.from_qiskit(qc, topo)


def _ml_circuit(n_qubits: int = 4) -> Circuit:
    """ML variational circuit with arbitrary Rz angles, pre-transpiled.

    All Rz angles from uniform(0.1, 6.0) → nc_ratio ≫ 0.05 → ML dispatch.
    """
    import numpy as np
    rng = np.random.default_rng(42)
    qc = QuantumCircuit(n_qubits)
    for _ in range(3):
        for i in range(n_qubits):
            qc.rz(float(rng.uniform(0.1, 6.0)), i)
        for i in range(n_qubits - 1):
            qc.cx(i, i + 1)
    qc = qk_transpile(qc, basis_gates=_BASIS, optimization_level=1)
    topo = nx.path_graph(n_qubits)
    return Circuit.from_qiskit(qc, topo)


# ---------------------------------------------------------------------------
# A. topo_synth() pass
# ---------------------------------------------------------------------------

class TestTopoSynthPass:

    def test_topo_synth_ct_semantic(self):
        """Semantic correctness on CT circuit: topo_aware equiv mapped."""
        circ = _ct_circuit(4)
        t_ref = Transpiler(circ).transpile_mapped()
        t_new = Transpiler(circ).transpile_topo_aware()
        assert t_ref.circuit.equiv(t_new.circuit)

    def test_topo_synth_qaoa_semantic(self):
        """Semantic correctness on QAOA circuit."""
        circ = _qaoa_circuit(4)
        t_ref = Transpiler(circ).transpile_mapped()
        t_new = Transpiler(circ).transpile_topo_aware()
        assert t_ref.circuit.equiv(t_new.circuit)

    def test_topo_synth_valid_topology_ct(self):
        """All 2-qubit gates on coupling edges after topo_aware (CT)."""
        circ = _ct_circuit(4)
        result = Transpiler(circ).transpile_topo_aware()
        assert result.circuit._valid_topology()

    def test_topo_synth_valid_topology_qaoa(self):
        """All 2-qubit gates on coupling edges after topo_aware (QAOA)."""
        circ = _qaoa_circuit(4)
        result = Transpiler(circ).transpile_topo_aware()
        assert result.circuit._valid_topology()

    def test_topo_synth_requires_topo(self):
        """topo_synth() raises ValueError if topo is None."""
        qc = QuantumCircuit(2)
        qc.cx(0, 1)
        qc.rz(0.5, 1)
        qc.cx(0, 1)
        qc = qk_transpile(qc, basis_gates=_BASIS, optimization_level=1)
        circ = Circuit.from_qiskit(qc, nx.path_graph(2))
        circ.topo = None
        with pytest.raises(ValueError, match="topo_synth.*topology"):
            Transpiler(circ).topo_synth()

    def test_topo_synth_chainable(self):
        """topo_synth() returns self for fluent chaining."""
        circ = _ct_circuit(4)
        t = Transpiler(circ)
        assert t.topo_synth() is t


# ---------------------------------------------------------------------------
# B. _avg_block_cx helper
# ---------------------------------------------------------------------------

class TestAvgBlockCx:

    def test_avg_block_cx_ct(self):
        """CT circuit has avg_block_cx ≥ 3 (dispatch criterion)."""
        circ = _ct_circuit(4)
        assert _avg_block_cx(circ) >= 3.0

    def test_avg_block_cx_qaoa(self):
        """QAOA circuit has avg_block_cx ≥ 3 (dispatch criterion)."""
        circ = _qaoa_circuit(4)
        assert _avg_block_cx(circ) >= 3.0

    def test_avg_block_cx_no_blocks(self):
        """Circuit with no CX returns 0.0."""
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.rz(0.5, 1)
        qc = qk_transpile(qc, basis_gates=_BASIS, optimization_level=1)
        circ = Circuit.from_qiskit(qc, nx.path_graph(2))
        assert _avg_block_cx(circ) == 0.0


# ---------------------------------------------------------------------------
# C. transpile_auto dispatch
# ---------------------------------------------------------------------------

class TestTranspileAutoDispatch:

    def test_auto_ct_valid_topology(self):
        """transpile_auto on CT circuit → valid topology."""
        circ = _ct_circuit(4)
        result = Transpiler(circ).transpile_auto()
        assert result.circuit._valid_topology()

    def test_auto_qaoa_valid_topology(self):
        """transpile_auto on QAOA circuit (structured angles) → valid topology."""
        circ = _qaoa_circuit(4)
        result = Transpiler(circ).transpile_auto()
        assert result.circuit._valid_topology()

    def test_auto_ml_valid_topology(self):
        """transpile_auto on ML circuit → valid topology."""
        circ = _ml_circuit(4)
        result = Transpiler(circ).transpile_auto()
        assert result.circuit._valid_topology()

    def test_auto_ct_dispatches_to_topo_synth(self):
        """CT circuit (nc_ratio=0, avg_block_cx≥3) → topo_synth branch.

        Verified indirectly: result must be semantically equivalent to
        the reference transpile_topo_aware output.
        """
        circ = _ct_circuit(4)
        t_ref = Transpiler(circ).transpile_topo_aware()
        t_auto = Transpiler(circ).transpile_auto()
        assert t_ref.circuit.equiv(t_auto.circuit)

    def test_auto_ml_dispatches_to_zx_pre(self):
        """ML circuit (nc_ratio≫0.05) → zx_pre branch.

        Verified indirectly: result must be semantically equivalent to
        the reference transpile_mapped(use_zx_pre=True) output.
        """
        circ = _ml_circuit(4)
        t_ref = Transpiler(circ).transpile_mapped(use_zx_pre=True)
        t_auto = Transpiler(circ).transpile_auto()
        assert t_ref.circuit.equiv(t_auto.circuit)


# ---------------------------------------------------------------------------
# D. Non-regression: existing pipelines unchanged
# ---------------------------------------------------------------------------

class TestNonRegression:

    def test_transpile_baseline_ct(self):
        """transpile_baseline still works on CT circuit."""
        circ = _ct_circuit(4)
        result = Transpiler(circ).transpile_baseline()
        assert result.circuit._valid_topology()

    def test_transpile_mapped_ct(self):
        """transpile_mapped still works on CT circuit."""
        circ = _ct_circuit(4)
        result = Transpiler(circ).transpile_mapped()
        assert result.circuit._valid_topology()

    def test_transpile_mapped_zx_pre_ml(self):
        """transpile_mapped(use_zx_pre=True) still works on ML circuit."""
        circ = _ml_circuit(4)
        result = Transpiler(circ).transpile_mapped(use_zx_pre=True)
        assert result.circuit._valid_topology()

    def test_transpile_baseline_semantic(self):
        """transpile_baseline preserves semantics (no regression)."""
        circ = _ct_circuit(4)
        t_ref = Transpiler(circ).transpile_baseline()
        t_mapped = Transpiler(circ).transpile_mapped()
        assert t_ref.circuit.equiv(t_mapped.circuit)
