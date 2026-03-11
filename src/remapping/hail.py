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

from src.core.circuit import Circuit
import networkx as nx
from networkx.algorithms.isomorphism import GraphMatcher
from src.utils.mapping import Mapping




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


