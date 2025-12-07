import pyzx as zx
from qiskit.qasm2 import dumps
from pyzx import Circuit as ZXCircuit
from pyzx import simplify as sp
from src.core.Circuit import Circuit

class Enveloppe():

    def __init__(self, circuit : Circuit):
        self.circuit = circuit
        self.topo = circuit.topo
        self.graphzx = ZXCircuit.from_qasm(dumps(Circuit.toQiskit(circuit))).to_graph()

    def toStr(self):
        return zx.draw(self.graphzx)
        
    def isEqual_cicuit(self,graph):
        """retourne true si les deux circuits ZX associés aux graphs
        sont égaux sémantiquement ie avec une unitaire identique"""
        crt = zx.extract_circuit(self.graphzx)
        circGraph = zx.extract_circuit(graph)
        return crt.verify_equality(circGraph)

    def lePlusCentral(self, n : int):

        """
        retourne l'ID des n spiders avec le plus de voisins
        """

        spiders = list(self.graphzx.vertices())
        nombreVoisins = [[len(list(self.graphzx.neighbors(sp))),sp] for sp in spiders]
        nombreVoisins.sort(reverse=True)

        return [id[1] for id in nombreVoisins[0:n]]
    
    # def complement_subgraph(self, sub_vs):
        
    #     H = copy.deepcopy(self.graphzx)

    #     # 2) Remove all vertices of the subgraph
    #     for v in sub_vs:
    #         if v in H.vertices():
    #             H.remove_vertex(v)

    #     return H


    def extract_subgraph(self, sub_vs):
        """
        Extracts a subgraph induced by sub_vs into a new graph h.
        ne modifie pas self.graphzx et self.circuit
        Returns:
        h:          new zx.Graph containing the subgraph
        bmap:       dict mapping boundary vertex in h
                    -> (external_vertex_in_g, edge_type)
        old2new:    dict mapping old vertex in g (in sub_vs) -> vertex in h
        """
        sub_vs = set(sub_vs)
        h = zx.Graph()
        old2new = {}

        # 1) Copy internal vertices (spiders) into h
        for v in sub_vs:
            t = self.graphzx.type(v)
            nv = h.add_vertex(t)
            h.set_phase(nv, self.graphzx.phase(v))
            # (optional: copy qubit/row if you care)
            old2new[v] = nv

        # 2) Copy internal edges (between vertices in sub_vs)
        for v in sub_vs:
            for u in self.graphzx.neighbors(v):
                if u in sub_vs and v < u:  # avoid double counting
                    et = self.graphzx.edge_type(v, u)
                    h.add_edge((old2new[v], old2new[u]), et)

        # 3) Create boundary vertices in h for edges going outside sub_vs
        #    and remember where they connect in the original graph.
        bmap = {}  # h_boundary_vertex -> (external_vertex_in_g, edge_type)

        for v in sub_vs:
            for u in self.graphzx.neighbors(v):
                if u not in sub_vs:
                    et = self.graphzx.edge_type((v, u))
                    # boundary vertex in h
                    b = h.add_vertex(zx.VertexType.BOUNDARY)
                    h.add_edge((old2new[v], b), et)
                    # map this boundary to the external vertex in g
                    bmap[b] = (u, et)

        return h, bmap, old2new
    

    def reinsert_subgraph(self, sub_vs, h, bmap):
        """
        Removes vertices in sub_vs from g and inserts the graph h instead,
        reconnecting boundaries using bmap.

        bmap: dict h_boundary_vertex -> (external_vertex_in_g, edge_type)
        """
        sub_vs = set(sub_vs)

        # 1) Remove old vertices (and all their edges) from g
        for v in list(sub_vs):
            self.graphzx.remove_vertex(v)

        # 2) Create new non-boundary vertices from h in g
        h2g = {}  # map: vertex in h (non-boundary) -> new vertex in g

        for v in h.vertices():
            if h.type(v) != zx.VertexType.BOUNDARY:
                nv = self.graphzx.add_vertex(h.type(v))
                self.graphzx.set_phase(nv, h.phase(v))
                h2g[v] = nv

        # 3) Recreate edges
        for (u, v) in h.edges():
            et = h.edge_type((u, v))
            tu = h.type(u)
            tv = h.type(v)

            # case 1: both internal vertices → internal edge in g
            if tu != zx.VertexType.BOUNDARY and tv != zx.VertexType.BOUNDARY:
                self.graphzx.add_edge((h2g[u], h2g[v]), et)

            # case 2: u boundary, v internal
            elif tu == zx.VertexType.BOUNDARY and tv != zx.VertexType.BOUNDARY:
                ext_v, _ = bmap[u]
                self.graphzx.add_edge((ext_v, h2g[v]), et)

            # case 3: v boundary, u internal
            elif tv == zx.VertexType.BOUNDARY and tu != zx.VertexType.BOUNDARY:
                ext_v, _ = bmap[v]
                self.graphzx.add_edge((ext_v, h2g[u]), et)

            # case 4: boundary–boundary edges (unusual in ZX)
            else:
                # often can be ignored or handled specially if you ever create such a thing
                pass

        return h2g
    
    def toCircuit_n_central_spiders(self, n : int):
        # bmap sera surement à modifier quand on implémentera le mapping (on associe alors un des bords à un qbit)

        return zx.extract.from_graph(zx.normalise.to_graph_like(self.extract_subgraph(self.lePlusCentral(n))))
    
    
    def ZX_aware_local_opti(self, n : int):
        #avant de faire les optis locales, faire 
        # zx.simplify.simplify(g)
        # zx.simplify.clifford_simp(g)
        # zx.simplify.phase_teleport(g)
        #on prend les méthodes ne modifiant pas trop le graph initial pour préparer un remap pas trop chiant
        graphTravailZX, bmap, old2new = self.extract_subgraph(self.lePlusCentral(n))
        internal = lambda v: graphTravailZX.type(v) != zx.VertexType.BOUNDARY
        sp.id_simp(graphTravailZX, matchf=internal)
        sp.spider_simp(graphTravailZX, matchf=internal)
        sp.lcomp_simp(graphTravailZX, matchf=internal)
        sp.pivot_simp(graphTravailZX, matchf=internal)
        zx.optimize.phase_block_optimize(graphTravailZX)















    

    


    

