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

from typing import Callable

from src.core.parallel_circuit import IterParallel, NaifLayerOrderer, ParallelCircuit
from src.core.circuit import Circuit, Op
import networkx as nx
from networkx.algorithms.isomorphism import GraphMatcher
from src.utils.mapping import Mapping
from src.remapping.swap import IterQMR, TimeOrderer

from itertools import permutations
import itertools




def hail_mapping(circuit: Circuit):
    pcirc = ParallelCircuit.from_oplist(circuit.get_ops())
    it = IterParallel(pcirc, NaifLayerOrderer)
    layers = it.get_all_layers()
    weights = {}
    N = len(layers)
    for i,layer in enumerate(layers):
        for op in layer:
            a,b = op.qubits
            if (a,b) not in weights:
                weights[(a,b)] = 0
            weights[(a,b)] += N - i - 1
    topo_graph = circuit.topo
    fit_graph = nx.Graph()
    sedges = sorted(weights.keys(), key=lambda x : -weights[x])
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
    try:
        mapping = hail_mapping(circuit)
    except ValueError as e:
        if "Gate" in e.args[0]:
            print(e.args[0])
            print("Ignore : porte à 3 qubits")
            return True
        else:
            raise e
    return mapping._is_valid()

def swaps_to_perm(circuit: Circuit, li: list[tuple[int, int]]):
    permu = [i for i in range(circuit.nbqubits)]
    for j in li:
        permu[j[0]] = j[1]
        permu[j[1]] = j[0]
    return permu



class HailQMR(IterQMR):
    def __init__(self, circuit, layer_orderer, depth=3, long=3, weight_func: Callable[[int], float] = None, pw=0.45):
        super().__init__(circuit, layer_orderer)
        self.counter = 0
        self.depth = depth
        self.long = long
        self.dist_matrix = dict(nx.all_pairs_shortest_path_length(self.topo))
        self.topo_diameter = nx.diameter(self.topo)
        if weight_func is None:
            self.weight_func = lambda i:  i**pw
        else:
            self.weight_func = weight_func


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
    

    def get_bests_sw(self):
        # --- PRÉ-CALCULS (pour la performance) ---
        raw_edges = self.pre_calc_edges(self.iter_parallel.get_all_layers())
        layers = self.iter_parallel.get_all_layers()
        
        # --- VARIABLES DE SUIVI (Online Algorithm) ---
        best_avg = 0.0
        best_heuristic = 0.0
        final_res = ([], []) # Garde uniquement la meilleure (swap_list, executable_gates)

        # Utilisation du générateur pour ne pas charger les combinaisons en RAM
        for e in self.swaps_li_gen(raw_edges):
            nb = len(e)
            if nb == 0: continue

            # 1. Calcul du Mapping et de l'Exécutabilité
            permu = Mapping(n=self.nbqubits)
            for g in e:
                permu.add_swap(g[0], g[1])
            
            permu_inv = permu.inv()
            li_ex = self.get_executable2q(permu_inv)
            current_avg = len(li_ex) / nb

            # --- LOGIQUE DE SÉLECTION ---
            # Si le score moyen est inférieur au meilleur, on ignore direct
            if current_avg < best_avg:
                continue
            
            # Calcul de l'heuristique (uniquement si on a un candidat sérieux)
            current_h = 0
            for i, layer in enumerate(layers):
                weight = self.weight_func(len(layers) - i)  # Poids quadratique décroissant pour les layers plus tôt
                for gate in layer:
                    u, v = gate.qubits
                    # Utilisation du pré-calcul des distances
                    d = self.dist_matrix[permu_inv[u]][permu_inv[v]]
                    current_h += weight * (self.topo_diameter + 1 - d)

            # Mise à jour si :
            # A) Meilleur average trouvé
            # B) Même average mais meilleure heuristique
            if current_avg > best_avg:
                best_avg = current_avg
                best_heuristic = current_h
                final_res = (e, li_ex)
                
            elif current_avg == best_avg:
                if current_h > best_heuristic:
                    best_heuristic = current_h
                    final_res = (e, li_ex)

        return final_res, best_avg


    def calc_swaps(self, iter_parallel):
        li_gatex =  self.get_executable2q(Mapping(n = self.nbqubits))
        if len(li_gatex) > 0 :
            #print("there is gatex")
            #print("executable 2q gates : ", li_gatex)
            return ([], li_gatex)
        else :
            li_cand, avg = self.get_bests_sw()
            if len(li_cand) > 0  and avg > 0:
                # print("there is candidate swaps, average : ", avg, "list : ", li_cand)
                return li_cand
            else :
                self.counter += 1
                layers = iter_parallel.get_all_layers()
                min = self.topo_diameter + 1
                prov = []
                for o in layers[0]:
                    d = self.dist_matrix[o.qubits[0]][o.qubits[1]]
                    if d < min :
                        min = d
                        prov = [o.qubits[0], o.qubits[1]]
                path = nx.shortest_path(self.topo, source=prov[0], target=prov[1])
                return ([(path[0], path[1])], [])
            
    
    def pre_calc_edges(self, layers: list[list[Op]])->list[tuple[int, int]]:
        """Calcule la liste des arêtes impliquées dans les portes 2q du circuit sur les depth premières layers"""
        edges = []
        for i in range(min(self.depth, len(layers))):
            for op in layers[i]:
                if len(op.qubits) == 2:
                    for e in self.topo.neighbors(op.qubits[0]) :
                        edges.append((op.qubits[0], e))
                    for e in self.topo.neighbors(op.qubits[1]) :
                        edges.append((op.qubits[1], e))
        return edges
    
#TODO: rendre swaps_li modulable pour fine-tuning (longueur des listes de swaps, etc). Aussi, éviter les doublons.
    def swaps_li_gen(self, edges: list[tuple[int, int]]):
        """
        Générateur modulable de séquences de swaps.
        - Normalise (i, j) et (j, i) pour éviter les doublons.
        - Utilise yield pour économiser la RAM.
        - Filtre les répétitions inutiles successives.
        """
        # 1. Normalisation et suppression des doublons d'arêtes
        # On trie chaque tuple interne et on utilise un set
        unique_edges = sorted(list({tuple(sorted(e)) for e in edges}))

        for r in range(1, self.long + 1):
            # product gère l'ordre et les répétitions (ex: A, B, A)
            for seq in itertools.product(unique_edges, repeat=r):
                # OPTIMISATION : On ignore si deux swaps identiques se suivent
                # car Swap(i,j) suivi de Swap(i,j) = Identité (ne sert à rien)
                if any(seq[i] == seq[i+1] for i in range(len(seq) - 1)):
                    continue
                
                yield list(seq)


