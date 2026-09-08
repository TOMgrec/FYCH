"""Fixtures partagees par la suite de tests.

La racine du depot est mise sur `sys.path` par l'option `pythonpath` de
pytest.ini, pas par un `sys.path.insert` ici : c'est ce qui permet a ce fichier
de vivre dans tests/ avec les tests qu'il sert.
"""
from __future__ import annotations

import random

import networkx as nx
import pytest
from qiskit import QuantumCircuit, transpile

_QISKIT_BASIS = ["cx", "rz", "sx", "x"]


# ---------------------------------------------------------------------------
# Catalogue de circuits — remplace la matrice tests x circuits de run_all.py
# ---------------------------------------------------------------------------

def _circuit_cases():
    from tests.circuits import CIRCUIT_CASES
    return CIRCUIT_CASES


@pytest.fixture(params=_circuit_cases(), ids=lambda case: case.code)
def circuit(request):
    """Un circuit du catalogue, reconstruit a neuf pour chaque test.

    Tout test prenant `circuit` en argument est automatiquement rejoue sur les
    7 circuits du catalogue. Selection comme avec l'ancien `--circuits` :

        pytest -k cx              # un circuit, tous les tests
        pytest -k fusion          # un test, tous les circuits
        pytest -k "fusion and cx" # une case de la matrice
    """
    return request.param.build()


def _nighthawk_subgraph(n_qubits: int) -> nx.Graph:
    from src.core.topology import set_nighthawk
    topo = set_nighthawk()
    nodes = sorted(topo.nodes())[:n_qubits]
    return nx.convert_node_labels_to_integers(topo.subgraph(nodes).copy())


# ---------------------------------------------------------------------------
# Coupling graph
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def nighthawk_coupling():
    """Full Nighthawk 10-qubit linear-chain coupling graph."""
    from src.core.topology import set_nighthawk
    return set_nighthawk()


# ---------------------------------------------------------------------------
# ML variational circuit (small, arbitrary Rz angles + CX)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def ml_test_circuit():
    """3-qubit ML-like variational circuit as a Project Circuit (seed=0)."""
    from src.core.circuit import Circuit

    rng = random.Random(0)
    qc = QuantumCircuit(3)
    for _ in range(15):
        r = rng.random()
        if r < 0.4:
            qc.rz(rng.uniform(0.1, 6.0), rng.randrange(3))
        elif r < 0.6:
            qc.h(rng.randrange(3))
        else:
            q1, q2 = rng.sample(range(3), 2)
            qc.cx(q1, q2)
    qc = transpile(qc, basis_gates=_QISKIT_BASIS, optimization_level=1)
    topo = _nighthawk_subgraph(3)
    return Circuit.from_qiskit(qc, topo)


# ---------------------------------------------------------------------------
# Clifford+T circuit (H, S, T, CX only)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def ct_test_circuit():
    """3-qubit Clifford+T circuit as a Project Circuit (seed=0)."""
    from src.core.circuit import Circuit

    rng = random.Random(0)
    qc = QuantumCircuit(3)
    for _ in range(15):
        r = rng.random()
        if r < 0.3:
            qc.t(rng.randrange(3))
        elif r < 0.6:
            qc.h(rng.randrange(3))
        elif r < 0.8:
            qc.s(rng.randrange(3))
        else:
            q1, q2 = rng.sample(range(3), 2)
            qc.cx(q1, q2)
    qc = transpile(qc, basis_gates=_QISKIT_BASIS, optimization_level=1)
    topo = _nighthawk_subgraph(3)
    return Circuit.from_qiskit(qc, topo)
