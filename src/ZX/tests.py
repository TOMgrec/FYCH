"""
Quick end-to-end test script for the iterative ZX transpiler.

It:
1) builds a random `src.core.circuit.Circuit`,
2) converts it to Qiskit,
3) runs three simplification routes:
   - pure PyZX full_reduce (global),
   - project iterative_zx_transpile (global + local),
4) prints basic gate counts.

Run:
    python -m src.ZX.tests
"""

from __future__ import annotations

import random as rd
import numpy as np
import networkx as nx
import pyzx as zx
from qiskit import QuantumCircuit
from qiskit.qasm2 import dumps


from src.ZX.travail import iterative_zx_transpile
from src.core.circuit import Circuit
from src.core.gate import CCX, CX, H, SX, SWAP, T, X, Y, Z


def build_random_linear_topology_circuit(
    *,
    n_qubits: int,
    depth: int,
    seed: int | None = None,
) -> QuantumCircuit:
    """Create a random circuit on a line topology and return it as Qiskit."""
    if seed is not None:
        rd.seed(seed)

    topo = nx.Graph()
    topo.add_edges_from([(i, i + 1) for i in range(n_qubits - 1)])
    c = Circuit(n_qubits, topo)

    gates = [H, X, SX, Y, Z, T, CX, SWAP, CCX]
    for _ in range(depth):
        gate = rd.choice(gates)
        qubits = tuple(rd.sample(range(n_qubits), gate.NQUBITS))
        c.add_op(gate, *qubits)

    return c.to_qiskit()


def pyzx_full_reduce_qiskit(qc: QuantumCircuit) -> QuantumCircuit:
    """Baseline: Qiskit -> QASM2 -> PyZX -> full_reduce -> extract -> Qiskit."""
    qasm = dumps(qc)
    circ = zx.Circuit.from_qasm(qasm)
    g = circ.to_graph()
    zx.simplify.full_reduce(g)
    circ2 = zx.extract.extract_circuit(g)
    return QuantumCircuit.from_qasm_str(circ2.to_qasm())


def count_ops(qc: QuantumCircuit) -> int:
    return sum(dict(qc.count_ops()).values())

def _to_zx_circuit(circ):
    if isinstance(circ, zx.Circuit):
        return circ

    if isinstance(circ, QuantumCircuit):
        # Qiskit < 1.0 (ancien) : qc.qasm() existe
        if hasattr(circ, "qasm"):
            return zx.Circuit.from_qasm(circ.qasm())

        # Qiskit 1.0+ : utiliser l'exporteur OpenQASM2
        try:
            from qiskit.qasm2 import dumps as qasm2_dumps
        except Exception as e:
            raise ImportError(
                "Qiskit 1.0+ détecté (pas de QuantumCircuit.qasm()). "
                "Mais qiskit.qasm2 n'est pas disponible. "
                "Installe/active le support OpenQASM2 (module qiskit.qasm2)."
            ) from e

        return zx.Circuit.from_qasm(qasm2_dumps(circ))



# def zx_circuits_equal(circ1, circ2, tol: float = 1e-8) -> bool:
#     """
#     Teste l'équivalence ZX (égalité sémantique) de deux circuits,
#     Qiskit ou PyZX, à une phase globale près.
#     """

#     # Conversion sûre vers zx.Circuit
#     zx1 = _to_zx_circuit(circ1)
#     zx2 = _to_zx_circuit(circ2)

#     # Graphes ZX
#     g1 = zx1.to_graph()
#     g2 = zx2.to_graph()

#     # Réduction complète ZX
#     zx.simplify.full_reduce(g1)
#     zx.simplify.full_reduce(g2)

#     # Matrices unitaires
#     U1 = zx.tensor.to_matrix(g1)
#     U2 = zx.tensor.to_matrix(g2)

#     if U1.shape != U2.shape:
#         return False

#     # Normalisation à une phase globale près
#     def normalize(U):
#         for x in U.flatten():
#             if abs(x) > tol:
#                 return U / x
#         return U

#     U1n = normalize(U1)
#     U2n = normalize(U2)

#     return np.allclose(U1n, U2n, atol=tol)

# def zx_graphs_equal_fast(g1, g2) -> bool:
#     """Rapide, structurelle après réduction."""
#     g1 = g1.copy()
#     g2 = g2.copy()
#     zx.simplify.full_reduce(g1)
#     zx.simplify.full_reduce(g2)
#     return compare_graphs(g1, g2)

def zx_graphs_equal_exact(g1, g2) -> bool:
    """Exacte (tensorielle), lente."""
    t1 = g1.to_tensor() if hasattr(g1, "to_tensor") else zx.tensor.tensorfy(g1)
    t2 = g2.to_tensor() if hasattr(g2, "to_tensor") else zx.tensor.tensorfy(g2)
    return zx.compare_tensors(t1, t2, preserve_scalar=False)
###

# def zx_equal_fast(c1, c2) -> bool:
#     """Heuristique rapide (graphique)."""
#     g1 = _to_zx_circuit(c1).to_graph()
#     g2 = _to_zx_circuit(c2).to_graph()
#     return zx_graphs_equal_fast(g1, g2)


def zx_equal_exact(c1, c2) -> bool:
    """Exacte (tensorielle, officielle PyZX)."""
    g1 = _to_zx_circuit(c1).to_graph()
    g2 = _to_zx_circuit(c2).to_graph()
    zx.simplify.full_reduce(g1)
    zx.simplify.full_reduce(g2)
    t1 = g1.to_tensor() if hasattr(g1, "to_tensor") else zx.tensor.tensorfy(g1)
    t2 = g2.to_tensor() if hasattr(g2, "to_tensor") else zx.tensor.tensorfy(g2)
    return zx.compare_tensors(t1, t2, preserve_scalar=False)

if __name__ == "__main__":
    qc = build_random_linear_topology_circuit(n_qubits=5, depth=10, seed=None)

    qc_pyzx = pyzx_full_reduce_qiskit(qc)
    qc_iter = iterative_zx_transpile(qc)

    print(qc.draw())
    print("\n" + "#" * 100 + "\n")
    print(qc_iter.draw())

    n0 = count_ops(qc)
    n_pyzx = count_ops(qc_pyzx)
    n_iter = count_ops(qc_iter)

    # equalfast = zx_equal_fast(qc, qc_iter)
    # print(f"ZX equivalent  fast: {equalfast}")
    equaltrue = zx_equal_exact(qc, qc_iter)
    print(f"ZX equivalent  true: {equaltrue}")
    print("\nGate count:")
    print(f"- initial        : {n0}")
    print(f"- PyZX full_reduce: {n_pyzx} (Δ={n_pyzx - n0:+d})")
    print(f"- iterative (proj): {n_iter} (Δ={n_iter - n0:+d})")
