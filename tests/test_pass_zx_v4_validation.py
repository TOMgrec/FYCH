from __future__ import annotations

from pathlib import Path
import sys

# --- Fix PYTHONPATH for pytest ---
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from typing import Callable

import networkx as nx
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from src.ZX.pass_zx_v4 import ZXGlobalPass
from src.core.circuit import Circuit
from src.core.transpiler_avec_zx import Transpiler
from tests.tests_zx_global_benchmark import make_random_phase_rich_qiskit_circuit


# =========================
# Utilities
# =========================

def _small_topology(n_qubits: int) -> nx.Graph:
    return nx.path_graph(n_qubits)


def _to_project_circuit(qc: QuantumCircuit, topo: nx.Graph) -> Circuit:
    return Circuit.from_qiskit(qc, topo)


def _equivalent(qc1: QuantumCircuit, qc2: QuantumCircuit) -> bool:
    return Operator(qc1).equiv(Operator(qc2))


def _is_2q(inst) -> bool:
    try:
        return len(inst.qubits) == 2
    except Exception:
        return False


def _respects_topology(qc: QuantumCircuit, topo: nx.Graph) -> bool:
    allowed = {tuple(sorted(e)) for e in topo.edges()}
    for inst in qc.data:
        if _is_2q(inst):
            q0 = inst.qubits[0]._index
            q1 = inst.qubits[1]._index
            if tuple(sorted((q0, q1))) not in allowed:
                return False
    return True


def _run_pipeline(
    qc: QuantumCircuit,
    topo: nx.Graph,
    runner: Callable[[Transpiler, ZXGlobalPass], Transpiler],
):
    circ = _to_project_circuit(qc, topo)
    zx = ZXGlobalPass(quiet=True, pre_rounds=1, post_rounds=1)
    tr = Transpiler(circ)
    out = runner(tr, zx).get_circuit()
    return out.to_qiskit(), out


# =========================
# Tests
# =========================

def test_zx_pre_preserves_semantics():
    topo = _small_topology(4)

    for seed in range(3):
        qc = make_random_phase_rich_qiskit_circuit(4, 12, seed)
        out, _ = _run_pipeline(qc, topo, lambda tr, zx: tr.transpile_zx_pre(zx))
        assert _equivalent(qc, out)


def test_zx_pre_post_preserves_semantics():
    topo = _small_topology(4)

    for seed in range(3):
        qc = make_random_phase_rich_qiskit_circuit(4, 12, 100 + seed)
        out, _ = _run_pipeline(qc, topo, lambda tr, zx: tr.transpile_zx_pre_post(zx))
        assert _equivalent(qc, out)


def test_topology_respected():
    topo = _small_topology(6)
    qc = make_random_phase_rich_qiskit_circuit(6, 18, 7)

    runners = {
        "baseline": lambda tr, zx: tr.transpile_baseline(),
        "zx_pre": lambda tr, zx: tr.transpile_zx_pre(zx),
        "zx_pre_post": lambda tr, zx: tr.transpile_zx_pre_post(zx),
        "zx_global_naive": lambda tr, zx: tr.transpile_zx_global_naive(zx),
    }

    for name, runner in runners.items():
        out, _ = _run_pipeline(qc, topo, runner)
        assert _respects_topology(out, topo), f"{name} violates topology"


def test_rebuild_identity_blocks():
    topo = _small_topology(5)
    qc = make_random_phase_rich_qiskit_circuit(5, 16, 123)

    zx = ZXGlobalPass(quiet=True, pre_rounds=1, post_rounds=0)
    circ = _to_project_circuit(qc, topo)

    # Try to access internal helpers safely
    if hasattr(zx, "_select_blocks"):
        blocks = zx._select_blocks(circ)
    elif hasattr(zx, "_select_candidate_blocks"):
        blocks = zx._select_candidate_blocks(circ)
    else:
        pytest.skip("No block selector found in v4")

    if hasattr(zx, "_rebuild_with_replacements"):
        rebuild = zx._rebuild_with_replacements
    elif hasattr(zx, "_rebuild_circuit_with_replacements"):
        rebuild = zx._rebuild_circuit_with_replacements
    else:
        pytest.skip("No rebuild function found in v4")

    replacements = []
    for b in blocks:
        if isinstance(b, dict):
            replacements.append((b, b["subcircuit"]))
        else:
            sub = getattr(b, "subcircuit", None)
            if sub is None:
                pytest.skip("Unknown block structure")
            replacements.append((b, sub))

    rebuilt = rebuild(circ, replacements)
    rebuilt_qc = rebuilt.to_qiskit()

    assert _equivalent(qc, rebuilt_qc)