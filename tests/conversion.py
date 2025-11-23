from src.core.Circuit import Circuit
from src.core.Gate import *
from src.core.Transpiler import Transpiler
import networkx as nx
from qiskit.quantum_info import Operator


topo_graph = nx.Graph()
topo_graph.add_edges_from([(0,1), (1,2), (2,3), (3,4), (4,0)])

c = Circuit(5, topo_graph)

c.add_op(SWAP, 3, 0)
c.add_op(Y, 3)
c.add_op(H, 2)
c.add_op(CX, 0, 2)


print("\nCircuit initial : ")
c.print_ops()


print("\nTopologie utilisée :")
print(topo_graph)

t = Transpiler(c)
t.set_topology(topo_graph)
t.swap1()
t.decompose()
c2 = t.get_circuit()
print("Résultat final")
c2.print_ops()
print()


cq1 = c.toQiskit()
print("Circuit Qiskit initial :")
print(cq1)
cq2 = c2.toQiskit()
print("Circuit Qiskit final :")
print(cq2)

print("\nVérification de l'égalité des circuits Qiskit (initial et final) :")

op1 = Operator(cq1)
op2 = Operator(cq2)

if op1.equiv(op2):
    print("Les deux circuits sont équivalents.")
else:
    print("Les deux circuits ne sont pas équivalents.")