# Contient une liste de circuits de tests
from src.core.circuit import Circuit
from src.core.gate import *
import networkx as nx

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

CIRCUITS.append({"name": "Test Circuit 2", "circuit": circuit2, "code": "2"})


# Circuit de test 3 : circuit avec porte U et d'autres opérations

topo_graph3 = nx.Graph()
topo_graph3.add_edges_from([(0,1), (1,2), (2,3), (3,4), (4,0), (1,3)])
circuit3 = Circuit(5, topo_graph3)
circuit3.add_op(U(1.0, 2.0, 3.0), 0)
circuit3.add_op(H, 3)
circuit3.add_op(CX, 2, 0)
circuit3.add_op(SWAP, 1, 4)

CIRCUITS.append({"name": "Test Circuit 3", "circuit": circuit3, "code": "3"})

# ... d'autres circuits de tests peuvent être ajoutés ici