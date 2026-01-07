import networkx as nx
import matplotlib.pyplot as plt

class Topology():

    def __init__(self,topo : nx.Graph):
        self.topo = topo
        self.edges = self.topo.edges()
    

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