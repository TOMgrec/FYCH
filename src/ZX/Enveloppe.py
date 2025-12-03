import pyzx
from pyzx import qiskit as zx_qiskit
from src.core.Circuit import Circuit

class Enveloppe():

    def __init__(self, circuit : Circuit):
        self.circuit = circuit
        self.topo = circuit.topo
        self.circuitzx = zx_qiskit.circuit_to_pyzx(Circuit.toQiskit(circuit))
        self.graphzx = self.circuitzx.to_graph()

    def lePlusCentral(self):

        """
        retourne l'ID de la spider avec le plus de voisins
        """

        spiders = list(self.graphzx.vertices())
        nombreVoisins = [[len(list(self.graphzx.neighbors(sp))),sp] for sp in spiders]
        nombreVoisins.sort(reverse=True)

        return nombreVoisins[0][1]
    
    # def decompose(self):
    #     """
    #     Décompose la spider ayant le plus de voisins
    #     """

    #     spiderID = self.lePlusCentral()

    def get_interface(g, sub_vs):
        """
        Returns a list of 'ports':
        (sub_vertex, external_vertex, edge_type)
        """
        ports = []
        sub_vs = set(sub_vs)

        for v in sub_vs:
            for u in g.neighbors(v):
                if u not in sub_vs:
                    ports.append((v, u, g.edge_type(v, u)))
                    
        return ports











    

    


    

