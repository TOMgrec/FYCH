# Contient une liste de circuits de tests
from src.core.circuit import Circuit
from src.core.gate import *
from src.core.operation import Op
import networkx as nx
import numpy as np
import random as rd


CIRCUITS:list[dict["name":str, "circuit":Circuit, "code": str]] = []

# Circuit de test 1 : simple circuit avec SWAP et CX

topo_graph1 = nx.Graph()
topo_graph1.add_edges_from([(0,1), (1,2), (2,3), (3,4), (4,0)])

circuit1 = Circuit(5, topo_graph1)
circuit1.add_op(SWAP, 3, 0)
circuit1.add_op(Y, 3)
circuit1.add_op(H, 2)
circuit1.add_op(CX, 0, 2)

CIRCUITS.append({"name": "Test Circuit 1", "circuit": circuit1, "code": "1"})


# Circuit de test 2 : circuit avec Toffoli et plusieurs opérations

topo_graph2 = nx.Graph()
topo_graph2.add_edges_from([(0,1), (1,2), (2,3), (3,4), (4,0), (1,3)])
circuit2 = Circuit(5, topo_graph2)
circuit2.add_op(CCX, 0, 1, 2)
circuit2.add_op(H, 3)
circuit2.add_op(CX, 2, 4)
circuit2.add_op(SWAP, 1, 4)
circuit2.add_op(RZ(np.pi/2), 1)

CIRCUITS.append({"name": "Test Circuit 2", "circuit": circuit2, "code": "2"})


# Circuit de test 3 : circuit avec porte U et d'autres opérations, et des portes à fusionner

topo_graph3 = nx.Graph()
topo_graph3.add_edges_from([(0,1), (1,2), (2,3), (3,4)])
circuit3 = Circuit(5, topo_graph3)
circuit3.add_op(U(1.0, 2.0, 3.0), 4)
circuit3.add_op(H, 3)
circuit3.add_op(H, 3)
circuit3.add_op(CX, 2, 0)
circuit3.add_op(CX, 3, 0)
circuit3.add_op(SWAP, 1, 4)
circuit3.add_op(SWAP, 4, 1)

CIRCUITS.append({"name": "Test Circuit 3", "circuit": circuit3, "code": "3"})


# Circuit de test 4 : circuit de grande taille avec toutes les opérations vues jusqu'ici

gates = [H, X, SX, Y, Z, T, CX, SWAP, CCX]

rd.seed(42)
n = rd.choice(range(4, 10))    # entre 5 et 10 qubits
topo_graph4 = nx.Graph()
topo_graph4.add_edges_from([(i, i+1) for i in range(n-1)])   # topologie linéaire

circuit4 = Circuit(n, topo_graph4)

for _ in range(20):
    gate = rd.choice(gates)
    k = gate.NQUBITS
    qubits = tuple(rd.sample(range(n), k))
    circuit4.add_op(gate, *qubits)

CIRCUITS.append({"name": "Test Circuit 4", "circuit": circuit4, "code": "4"})

# Circuit de test 5 : circuit avec de nombreuses portes à 2 qubits

n = 8
topo_graph5 = nx.Graph()
topo_graph5.add_edges_from([(i, (i+1)%n) for i in range(n)])   # topologie circulaire
# topo_graph5.add_edges_from([(i, (i+3)%n) for i in range(0, n, 3)])   # avec raccourcis

circuit5 = Circuit(n, topo_graph5)

for _ in range(20):
    qubits = tuple(rd.sample(range(n), 2))
    circuit5.add_op(CX, *qubits)

CIRCUITS.append({"name": "Test Circuit CX", "circuit": circuit5, "code": "cx"})

n=4

topo_graph_qmr = nx.Graph()
topo_graph_qmr.add_edges_from([(i, (i+1)%n) for i in range(n-1)])   # topologie linéaire
circuit_qmr = Circuit(n, topo_graph_qmr)
circuit_qmr.add_op(CX, 0, 1)
circuit_qmr.add_op(CX, 1, 2)
circuit_qmr.add_op(CX, 2, 3)
circuit_qmr.add_op(CX, 0, 3)


CIRCUITS.append({"name": "Test Circuit QMR", "circuit": circuit_qmr, "code": "qmr"})

# ---------------------------------------------------------------------------
# Circuit dédié : la passe ``synth_1q_runs_pennylane`` (runs 1q sur chaque fil,
# coupés par des CNOT). Code ``s1q3``. Tests : ``s1q``, ``pcs1q``, ``ts1q``.
# Affichage manuel avant / après : voir ``brouillon.py`` à la racine du dépôt.
# ---------------------------------------------------------------------------

topo_synth_1q_demo = nx.Graph()
topo_synth_1q_demo.add_edges_from([(0, 1), (1, 2), (0, 2)])

circuit_synth_1q_demo_3q = Circuit(3, topo_synth_1q_demo)

# Run sur q0 puis CNOT
circuit_synth_1q_demo_3q.add_op(H, 0)
circuit_synth_1q_demo_3q.add_op(RZ(np.pi / 5), 0)
circuit_synth_1q_demo_3q.add_op(SX, 0)
circuit_synth_1q_demo_3q.add_op(CX, 0, 1)

# Run sur q1 puis CNOT
circuit_synth_1q_demo_3q.add_op(T, 1)
circuit_synth_1q_demo_3q.add_op(Y, 1)
circuit_synth_1q_demo_3q.add_op(RZ(np.pi / 3), 1)
circuit_synth_1q_demo_3q.add_op(CX, 1, 2)

# Court run sur q2 puis CNOT
circuit_synth_1q_demo_3q.add_op(H, 2)
circuit_synth_1q_demo_3q.add_op(S, 2)
circuit_synth_1q_demo_3q.add_op(CX, 0, 2)

# Run sur q0
circuit_synth_1q_demo_3q.add_op(RY(0.4), 0)
circuit_synth_1q_demo_3q.add_op(RZ(-0.7), 0)
circuit_synth_1q_demo_3q.add_op(CX, 0, 1)

# Run sur q1
circuit_synth_1q_demo_3q.add_op(RX(0.15), 1)
circuit_synth_1q_demo_3q.add_op(T, 1)

CIRCUITS.append({
    "name": "Synthèse 1q Pennylane — 3 qubits (runs + CNOT)",
    "circuit": circuit_synth_1q_demo_3q,
    "code": "s1q3",
})

# d'autres circuits de tests peuvent être ajoutés ici