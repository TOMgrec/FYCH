# Implémentation de HAIL (cf article)

"""
### PRINCIPE ###

# A. Mapping initial #

1. Assignation de priorité aux arêtes (en fonction de leur rang d'exécution)
2. Création d'un graphe WIG (weighted interaction graph) sur les qubits dont les arêtes ont pour poids la somme des poids des portes agissant sur l'arête.
3. On cherche itérativement le plus grand sous-graphe de WIG isomorphe à un sous graphe de AG (architecture graph)
   - Pour ce faire, on ajoute les arêtes de WIG par ordre décroissant de poids à un nouveau graphe SG tant que SG est isomorphe à un sous graphe de AG.
4. La bijection utilisé pour faire correspondre SG dans AG est alors le remapping initial utilisé.


# B. 


### IMPLÉMENTATION ###

# A. Mappings #

Les mappings sont des listes de taille n qui donnent la transformation : [qubits logique] -> [qubits physique].
"""

from src.core.circuit import Circuit, Op
import networkx as nx
from networkx.algorithms.isomorphism import GraphMatcher
from src.utils.mapping import Mapping
from src.remapping.swap import IterQMR

from itertools import permutations



def _prio_2_gates(circuit: Circuit) -> tuple[ list[list[tuple[int,int]]], dict[tuple[int,int],float] ]:
    """Calcule la priorité des portes et les groupent ainsi. Les trie ensuite par la somme des priorités.

    Args:
        circuit (Circuit): circuit de travail

    Returns:
        list[list[tuple[int,int]]]: les couples de qubits groupés par priorité
        dict[tuple[int,int],float]: le poids des arêtes de WIG
    """
    l2gates = []
    for op in circuit.get_ops():
        if len(op.qubits) == 2:
            squb = sorted(op.qubits)
            l2gates.append((squb[0], squb[1]))
    unseen = [True for _ in range(circuit.nbqubits)]
    prioLayers = [[]]
    for a,b in l2gates:
        if unseen[a] and unseen[b]:
            prioLayers[-1].append((a,b))
            unseen[a] = False
            unseen[b] = False
        else:
            prioLayers.append([(a,b)])
            unseen = [True for _ in range(circuit.nbqubits)]
            unseen[a] = False
            unseen[b] = False
    edgeWeights = {}
    N = len(prioLayers)
    for i,layer in enumerate(prioLayers):
        for a,b in layer:
            if (a,b) not in edgeWeights:
                edgeWeights[(a,b)] = 0
            edgeWeights[(a,b)] += N - i - 1
    res = []
    for i,layer in enumerate(prioLayers):
        layer.sort(key=lambda x : edgeWeights[x])
    return prioLayers, edgeWeights




def hail_mapping(circuit: Circuit):
    prio2Gates, weigths = _prio_2_gates(circuit)
    topo_graph = circuit.topo
    fit_graph = nx.Graph()
    sedges = sorted(weigths.keys(), key=lambda x : -weigths[x])
    gm = GraphMatcher(topo_graph, fit_graph)

    for a,b in sedges:
        c_fit_graph = fit_graph.copy()
        c_fit_graph.add_edge(a, b)
        gm = GraphMatcher(topo_graph, c_fit_graph)
        if gm.subgraph_is_isomorphic():
            fit_graph.add_edge(a, b)
    
    gm = GraphMatcher(topo_graph, fit_graph)
    assert( gm.subgraph_is_isomorphic() )
    mapping = next(gm.subgraph_isomorphisms_iter())

    # Complète le mapping
    unmapped_logical_qubits = list(set(range(circuit.nbqubits)) - set(mapping.values()))
    unmapped_physical_qubits = list(set(range(circuit.nbqubits)) - set(mapping.keys()))
    full_mapping = [i for i in range(circuit.nbqubits)]
    for l,p in zip(unmapped_logical_qubits, unmapped_physical_qubits):
        full_mapping[l] = p
    for p,l in mapping.items():
        full_mapping[l] = p
    
    return Mapping(full_mapping)


def verify_hail(circuit: Circuit):
    mapping = hail_mapping(circuit)
    return mapping._is_valid()

def swaps_to_perm(circuit: Circuit, li: list[tuple[int, int]]):
    permu = [i for i in range(circuit.nbqubits)]
    for j in li:
        permu[j[0]] = j[1]
        permu[j[1]] = j[0]
    return permu



class HailQMR(IterQMR):
    def __init__(self, circuit, layer_orderer):
        super().__init__(circuit, layer_orderer)
        self.counter = 0

    def get_executable2q(self, permu: Mapping) -> list[tuple[int, int]]:
        layers = self.iter_parallel.get_all_layers()
        realisables = [True for i in range(self.nbqubits)]
        li_exe2q = []
        for e in layers :
            for g in e :
                if ((permu[g.qubits[0]], permu[g.qubits[1]]) in self.topo.edges()) and (realisables[permu[g.qubits[0]]]) and (realisables[permu[g.qubits[1]]]) :
                    li_exe2q.append((permu[g.qubits[0]], permu[g.qubits[1]]))
                    #print("gate executable : ", g.qubits[0], g.qubits[1], "permute : ", permu[g.qubits[0]], permu[g.qubits[1]])
                else :
                    realisables[permu[g.qubits[0]]] = False
                    realisables[permu[g.qubits[1]]] = False
        #print("executable 2q gates : ", li_exe2q)
        return li_exe2q
    
    def get_bests_sw(self) -> tuple[list[tuple[list, list]], float]:
        """"détermine les listes de swaps les plus efficaces"""
        #allisw = swaps_li(self.ref_circuit)
        allisw = swaps_li2(pre_calc_edges(self.iter_parallel.get_all_layers()))
        avg = 0
        res = []
        for e in allisw :
            #print("swap list : ",e)
            permu = Mapping(n = self.nbqubits)
            nb = len(e)
            for g in e:
                #print("gates : ", g)
                permu.add_swap(g[0], g[1])
            li_ex = self.get_executable2q(permu.inv())
            if len(li_ex)/nb > avg :
                avg = len(li_ex)/nb
                res = [(e, li_ex)]
            elif len(li_ex)/nb == avg :
                res.append((e, li_ex))
        #print("meilleure moyenne :",avg,"res:", res)
        #print("meilleur swaps list (pre-process) : ", res)
        return res, avg
    
    def post_processing(self, li):
        """choisit parmi les listes de swaps les plus efficaces la meilleure heuristiquement"""
        val = 0
        d = nx.diameter(self.topo)
        layers = self.iter_parallel.get_all_layers()
        res = ([], [])
        for e in li:
            tv = 0
            #print("val :", val)
            permu = Mapping(n = self.nbqubits)
            for g in e[0]:
                permu.add_swap(g[0], g[1])
            for i in range(len(layers)):
                #print("longeur layer :", len(layers))
                for o in layers[i]:
                    #print("gate : ", o.qubits[0], o.qubits[1], "permute : ", permu[o.qubits[0]], permu[o.qubits[1]])
                    tv += (len(layers) - i) * (d + 1 - nx.shortest_path_length(self.topo, source=o.qubits[0], target=o.qubits[1]))
                    #print("tv :", tv)
            if tv > val :
                tv = val
                res = e
        #print("meilleur swap list (post-process) : ", res)
        return res


    def calc_swaps(self, iter_parallel):
        li_gatex =  self.get_executable2q(Mapping(n = self.nbqubits))
        if len(li_gatex) > 0 :
            #print("there is gatex")
            #print("executable 2q gates : ", li_gatex)
            return ([], li_gatex)
        else :
            li_cand, avg = self.get_bests_sw()
            if len(li_cand) > 0  and avg > 0:
                return self.post_processing(li_cand)
            else :
                self.counter += 1
                layers = iter_parallel.get_all_layers()
                min = nx.diameter(self.topo) + 1
                prov = []
                for o in layers[0]:
                    d = nx.shortest_path_length(self.topo, source=o.qubits[0], target=o.qubits[1])
                    if d < min :
                        min = d
                        prov = [o.qubits[0], o.qubits[1]]
                path = nx.shortest_path(self.topo, source=prov[0], target=prov[1])
                return ([(path[0], path[1])], [])
            


def swaps_li(circuit: Circuit)->list[list[tuple[int, int]]]:
    """Calcule toutes les listes de au plus 3 swaps possibles et renvoie une liste de liste de tuples"""
    li_swaps = []
    for (i,j) in circuit.topo.edges():
        li_swaps.append([(i, j)])
    n1 = len(li_swaps)
    for i in range(n1):
        for j in range(n1):
            li_swaps.append([li_swaps[i][0], li_swaps[j][0]])
    n2 = len(li_swaps)
    for i in range(n1):
        for j in range(n1, n2):
            li_swaps.append([li_swaps[i][0], li_swaps[j][0], li_swaps[j][1]])
    return li_swaps

def swaps_li2(edges: list[tuple[int, int]])->list[list[tuple[int, int]]]:
    """Calcule toutes les listes de au plus 3 swaps possibles et renvoie une liste de liste de tuples"""
    li_swaps = []
    for (i,j) in edges:
        li_swaps.append([(i, j)])
    n1 = len(li_swaps)
    for i in range(n1):
        for j in range(n1):
            li_swaps.append([li_swaps[i][0], li_swaps[j][0]])
    n2 = len(li_swaps)
    for i in range(n1):
        for j in range(n1, n2):
            li_swaps.append([li_swaps[i][0], li_swaps[j][0], li_swaps[j][1]])
    return li_swaps

def pre_calc_edges(layers: list[list[Op]])->list[tuple[int, int]]:
    """Calcule la liste des arêtes impliquées dans les portes 2q du circuit"""
    edges = []
    if len(layers) == 0:
        return edges
    if len(layers) == 1:
        for op in layers[0]:
            if len(op.qubits) == 2:
                edges.append((op.qubits[0], op.qubits[1]))
        return edges
    if len(layers) == 2:
        for op in layers[0] + layers[1]:
            if len(op.qubits) == 2:
                edges.append((op.qubits[0], op.qubits[1]))
        return edges
    for op in layers[0] + layers[1] + layers[2]:
        if len(op.qubits) == 2:
            edges.append((op.qubits[0], op.qubits[1]))
    return edges