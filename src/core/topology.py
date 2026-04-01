import networkx as nx
import matplotlib.pyplot as plt

    

# Topologies génériques utilisées par les benchmarks/stats
def gen_topo_lin(nbqubits: int) -> nx.Graph:
    """Generate a linear topology graph."""
    topo_lin = nx.Graph()
    topo_lin.add_edges_from([(i, i + 1) for i in range(nbqubits - 1)])
    return topo_lin


def gen_topo_ring(nbqubits: int) -> nx.Graph:
    """Generate a ring topology graph."""
    topo_ring = nx.Graph()
    topo_ring.add_edges_from([(i, (i + 1) % nbqubits) for i in range(nbqubits)])
    return topo_ring


def gen_topo_ring_and3s(nbqubits: int) -> nx.Graph:
    """Generate a ring topology graph with extra +3 links."""
    topo_ring = gen_topo_ring(nbqubits)
    topo_ring.add_edges_from([(i, (i + 3) % nbqubits) for i in range(0, nbqubits, 3)])
    return topo_ring


# fonction qui construit la topologie de la puce la plus récente d'IBM : grille 2D de 120 qubits, 218 arêtes

def set_nighthawk():
    graph = nx.Graph()
    rows = 10
    cols = 12

    pos = {}
    for i in range(rows):
        for j in range(cols):
            q = i * cols + j
            graph.add_node(q)
            pos[q] = (j, -i)

    for i in range(rows):
        for j in range(cols):
            q = i * cols + j
            if j + 1 < cols:
                graph.add_edge(q, i * cols + (j + 1))
            if i + 1 < rows:
                graph.add_edge(q, (i + 1) * cols + j)

    return graph

if __name__ == '__main__':
    graph = set_nighthawk()