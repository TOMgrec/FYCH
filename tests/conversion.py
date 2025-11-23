from src.core.Circuit import Circuit
from src.core.Gate import *
from src.core.Transpiler import Transpiler
import networkx as nx

topo = {
    0: [1, 7],
    1: [0, 2],
    2: [1, 3],
    3: [2, 4],
    4: [3, 5],
    5: [4, 6],
    6: [5, 7],
    7: [6, 0]
}

c = Circuit(8, topo)

c.add_op(SWAP, 6, 0) 
c.add_op(CX, 0, 6)   
c.add_op(Y, 3)      
c.add_op(SWAP, 0, 3) 
c.add_op(H, 2)      
c.add_op(CX, 0, 4)   


print("\nCircuit initial : ")
c.print_ops()

topo_graph = nx.Graph()
topo_graph.add_edges_from([(0,1), (1,2), (2,3), (3,4), (4,0), (3,2), (2,5), (5,6), (6,7), (7,0), (6,1), (5,4)])

print("\nTopologie utilisée :")
print(topo_graph)

t = Transpiler(c)
t.set_topology(topo_graph)
t.swap1()
c2 = t.get_circuit()
print("Résultat final")
c2.print_ops()
print()