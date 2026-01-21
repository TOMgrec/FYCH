from src.ZX.travail import *
from tests.circuit_list import CIRCUITS
from src.core.circuit import Circuit
from src.core.gate import *
import random as rd
import networkx as nx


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


qc = circuit4.to_qiskit()

qc_simpl = iterative_zx_transpile(qc)

print(qc.draw())
print(qc_simpl.draw())
print("qc",dict(qc.count_ops()))
print("qc_simpl",dict(qc_simpl.count_ops()))