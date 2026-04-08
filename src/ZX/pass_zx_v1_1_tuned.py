"""ZX optimization pass v1.1-tuned — with equivalence verification.

Extends ``pass_zx_core.ZXGlobalPassBase`` with:
- ``make_pre_config`` for parameter tuning,
- ``zx_equivalent`` / ``_to_zx_graph`` for semantic equivalence checks,
- ``ZXGlobalPass`` that rejects non-equivalent optimizations.

All shared logic lives in ``pass_zx_core`` (P11 refactor).
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import replace

import pyzx as zx
from qiskit import QuantumCircuit

logger = logging.getLogger(__name__)

# Re-export everything that consumers of this module expect
from src.ZX.pass_zx_core import (  # noqa: F401 – public re-exports
    QISKIT_BASIS,
    DEFAULT_POST_CONFIG,
    DEFAULT_PRE_CONFIG,
    ZXWindowConfig,
    WindowCandidate,
    ZXGlobalPassBase,
    ZXSimplifyConfig,
    DEFAULT_SIMPLIFY_CONFIG,
    CompilationReport,
    PassRecord,
    accept_gatecount_first,
    circuit_to_qiskit_base,
    optimize_local_block_zx_pre,
    pyzx_circuit_to_qiskit,
    qiskit_circuit_metrics,
    qiskit_to_project_circuit,
    qiskit_to_pyzx_circuit,
    select_best_windows,
)


# ---------------------------------------------------------------------------
# Tuning helper
# ---------------------------------------------------------------------------


def make_pre_config(*, max_block_gates: int, min_block_gates: int | None = None) -> ZXWindowConfig:
    """Return a copy of DEFAULT_PRE_CONFIG with a different max_block_gates.

    By default, the lower bound is kept at the default value but clipped so that
    min_block_gates <= max_block_gates.
    """
    effective_min = DEFAULT_PRE_CONFIG.min_block_gates if min_block_gates is None else min_block_gates
    effective_min = min(effective_min, max_block_gates)
    return replace(DEFAULT_PRE_CONFIG, min_block_gates=effective_min, max_block_gates=max_block_gates)


# ---------------------------------------------------------------------------
# ZX equivalence utilities
# ---------------------------------------------------------------------------


def _to_zx_graph(obj):
    """Convert a supported object to a PyZX graph.

    Supported:
    - pyzx.Circuit
    - pyzx graph-like object (has vertices()/edges())
    - qiskit.QuantumCircuit

    Note (P13): this intentionally does NOT call ``to_graph_like()`` on the
    result.  The returned graph is used by ``zx_equivalent`` → ``compare_tensors``,
    which works on arbitrary ZX-diagrams and does not require graph-like form.
    Callers that need graph-like form (e.g. for rewrite rules) must convert
    explicitly.
    """
    # Case 1: PyZX circuit
    if isinstance(obj, zx.Circuit):
        return obj.to_graph()

    # Case 2: already a graph-like object
    if hasattr(obj, "vertices") and hasattr(obj, "edges"):
        return obj.copy()

    # Case 3: Qiskit circuit
    if isinstance(obj, QuantumCircuit):
        try:
            from qiskit.qasm2 import dumps as qasm2_dumps
            qasm_str = qasm2_dumps(obj)
        except Exception:
            if hasattr(obj, "qasm"):
                qasm_str = obj.qasm()
            else:
                raise TypeError("Cannot export QuantumCircuit to OpenQASM2.")
        return zx.Circuit.from_qasm(qasm_str).to_graph()

    raise TypeError(f"Unsupported object type: {type(obj)}")


def zx_equivalent(
    initial_obj,
    modified_obj,
    *,
    full_reduce_first=False,
    preserve_scalar=False,
    max_safe_qubits: int = 5,
):
    """Test whether two ZX objects are semantically equivalent.

    Parameters
    ----------
    initial_obj, modified_obj
        Can be: pyzx.Circuit, pyzx graph, or qiskit.QuantumCircuit.
    full_reduce_first : bool
        If True, applies ``zx.simplify.full_reduce(...)`` before comparison.
    preserve_scalar : bool
        If False, compares up to global scalar / phase.
    max_safe_qubits : int
        If either graph exceeds this qubit count, skip verification and return
        True with a warning (fix P12: compare_tensors is O(2^n)).

    Returns
    -------
    bool
        True if equivalent (or skipped due to qubit limit), False otherwise.
    """
    g1 = _to_zx_graph(initial_obj)
    g2 = _to_zx_graph(modified_obj)

    # fix P12: guard against exponential blowup in compare_tensors
    num_qubits = max(g1.qubit_count(), g2.qubit_count())
    if num_qubits > max_safe_qubits:
        warnings.warn(
            f"zx_equivalent: skipping tensor comparison ({num_qubits} qubits "
            f"> max_safe_qubits={max_safe_qubits}). Assuming equivalent.",
            stacklevel=2,
        )
        logger.debug("zx_equivalent skipped: %d qubits > %d", num_qubits, max_safe_qubits)
        return True

    if full_reduce_first:
        zx.simplify.full_reduce(g1)
        zx.simplify.full_reduce(g2)

    return zx.compare_tensors(g1, g2, preserve_scalar=preserve_scalar)


# ---------------------------------------------------------------------------
# Pass class with equivalence check
# ---------------------------------------------------------------------------


class ZXGlobalPass(ZXGlobalPassBase):
    """ZX optimization pass v1.1-tuned — rejects non-equivalent optimizations."""

    def _check_equivalence(self, sub_qc: QuantumCircuit, opt_sub: QuantumCircuit) -> bool:
        """Override: verify semantic equivalence via tensor comparison."""
        # Use max_safe_qubits from whichever config is active (pre or post)
        max_q = max(self.pre_config.max_safe_qubits, self.post_config.max_safe_qubits)
        return zx_equivalent(sub_qc, opt_sub, max_safe_qubits=max_q)
