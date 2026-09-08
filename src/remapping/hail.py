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

import networkx as nx
from networkx.algorithms.isomorphism import GraphMatcher
from src.core.parallel_circuit import IterParallel, NaifLayerOrderer, ParallelCircuit
from src.core.circuit import Circuit, Op
from src.utils.mapping import Mapping
from src.remapping.swap import IterQMR, NextKQMR

import itertools
from concurrent.futures import ProcessPoolExecutor

import logging
import time, random, math
from dataclasses import dataclass

logger = logging.getLogger(__name__)

def default_weight_func(i, L, pw=1):
    """Fonction de poids par défaut : décroissante quadratique"""
    return (L - i) ** pw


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

@dataclass
class DistWeightData:
    nb: int = 0
    wnb: int = 0
    score: int = 0

    def add_elem(self, weight: int, score: int):
        self.nb += 1
        self.wnb += weight
        self.score += weight * score





def dist_mapping(
    circuit: Circuit,
    start_map: Mapping = None,
    *,
    rng: random.Random | None = None,
    timeout: float = 30.0,
) -> Mapping:
    """Mapping initial par recuit simule sur le graphe d'interaction.

    :param rng: source d'alea. Passer ``random.Random(seed)`` pour un resultat
        reproductible ; par defaut une instance dediee est creee (l'etat global
        du module ``random`` n'est jamais touche).
    :param timeout: garde-fou en secondes. S'il se declenche, le resultat depend
        de la charge machine : un WARNING est emis pour le signaler.
    """
    if start_map is None:
        start_map = Mapping(n=circuit.nbqubits)
    if rng is None:
        rng = random.Random()

    topo_distances = dict(nx.all_pairs_shortest_path_length(circuit.topo))

    pcirc = ParallelCircuit.from_oplist(circuit.get_ops())
    it = IterParallel(pcirc, NaifLayerOrderer)
    layers = it.get_all_layers()
    weights: dict[tuple[int, int], DistWeightData] = {}
    N = len(layers)
    for i, layer in enumerate(layers):
        for op in layer:
            a, b = op.qubits
            if (a, b) not in weights:
                weights[(a, b)] = DistWeightData()
                weights[(b, a)] = weights[(a, b)]
            weights[(a, b)].add_elem(N - i - 1, topo_distances[a][b])
    interaction_graph = nx.Graph()
    edges_with_weights = [(u, v, poids.wnb) for (u, v), poids in weights.items()]
    interaction_graph.add_weighted_edges_from(edges_with_weights)

    topo_graph = circuit.topo

    def calculate_swap_delta(mapping: Mapping, u, v):
        """
        Calcule la variation de coût (delta) si on permute les positions de u et v.
        Si delta < 0, cela signifie que la permutation améliore (réduit) le coût.
        """
        delta = 0
        pos_u = mapping[u]
        pos_v = mapping[v]

        # Variation de coût pour les arêtes connectées à 'u'
        for n_u in interaction_graph.neighbors(u):
            if n_u == v:
                continue  # L'arête u-v ne change pas de coût lors d'une permutation u<->v
            pos_n_u = mapping[n_u]
            delta += weights[(u,n_u)].wnb * (topo_distances[pos_v][pos_n_u] - topo_distances[pos_u][pos_n_u])

        # Variation de coût pour les arêtes connectées à 'v'
        for n_v in interaction_graph.neighbors(v):
            if n_v == u:
                continue
            pos_n_v = mapping[n_v]
            delta += weights[(v,n_v)].wnb * (topo_distances[pos_u][pos_n_v] - topo_distances[pos_v][pos_n_v])

        return delta

    def simulated_annealing(mapping: Mapping, temp_init=100.0, cooling_rate=0.995):
        start_time = time.time()
        current_mapping = mapping.copy()
        current_cost = 0

        best_mapping = current_mapping.copy()
        best_cost = current_cost

        T = temp_init
        nodes = sorted(interaction_graph.nodes)  # ordre stable -> tirage reproductible

        while T > 0.01:
            if time.time() - start_time >= timeout:
                logger.warning(
                    "dist_mapping: timeout de %.1fs atteint (T=%.3f) — "
                    "ce resultat n'est PAS reproductible.", timeout, T,
                )
                break
            # Choisir deux qubits au hasard pour un swap
            u, v = rng.sample(nodes, 2)

            delta = calculate_swap_delta(current_mapping, u, v)

            # Acceptation si delta < 0 OU avec une probabilité dépendante de T
            if delta < 0 or rng.random() < math.exp(-delta / T):
                current_mapping.prepend_swap(u, v)
                current_cost += delta

                # Garder trace du meilleur résultat absolu
                if current_cost < best_cost:
                    best_cost = current_cost
                    best_mapping = current_mapping.copy()

            T *= cooling_rate  # Refroidissement

        return best_mapping

    return simulated_annealing(start_map)

def id_mapping(c: Circuit, nm: Mapping):
    return nm




def swaps_to_perm(circuit: Circuit, li: list[tuple[int, int]]):
    permu = [i for i in range(circuit.nbqubits)]
    for j in li:
        permu[j[0]] = j[1]
        permu[j[1]] = j[0]
    return permu



class HailQMR(IterQMR):
    def __init__(self, circuit, layer_orderer, depth=3, long=3, pw=1, weight_func: Callable[[int], float] = None, k = 3, activate_nextk=True):
        super().__init__(circuit, layer_orderer)
        self.counter = 0
        self.depth = depth
        self.long = long
        self.dist_matrix = dict(nx.all_pairs_shortest_path_length(self.topo))
        self.pw = pw
        self.topo_diameter = nx.diameter(self.topo)
        if weight_func is None:
            self.weight_func = default_weight_func
        else:
            self.weight_func = weight_func
        self.nextk = NextKQMR(circuit, layer_orderer)
        self.nextk.K = k
        self.nextk.topo = self.topo
        self.activate_nextk = activate_nextk

    def set_long(self, l):
        self.long = l
    
    def set_depth(self, d):
        self.depth = d
    
    def set_pw(self, pw):
        self.pw = pw
    
    def set_activate_nextk(self, b):
        self.activate_nextk = b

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
                permu.append_swap(g[0], g[1])

            li_ex = self.get_executable2q(permu)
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
                    d = self.dist_matrix[permu[u]][permu[v]]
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
            li_cand, avg = self.get_bests_sw_parallel(n_workers=8)
            if self.activate_nextk :
                if len(li_cand) > 0 and avg > 0.31 :
                    #print("HAIL found good candidate with average : ", avg, "list : ", li_cand)
                    return li_cand
                #layers = iter_parallel.get_all_layers(max_nb_layer=1)
                #self.nextk.K = len(layers[0])
                #print("nextk")
                return self.nextk.calc_swaps(iter_parallel)

            elif len(li_cand) > 0  and avg > 0:
                #print("there is candidate swaps, average : ", avg, "list : ", li_cand)
                return li_cand
            else :
                self.counter += 1
                layers = iter_parallel.get_all_layers()
                min_d = self.topo_diameter + 1
                prov = []
                for o in layers[0]:
                    d = self.dist_matrix[o.qubits[0]][o.qubits[1]]
                    if d < min_d:
                        min_d = d
                        prov = [o.qubits[0], o.qubits[1]]
                path = nx.shortest_path(self.topo, source=prov[0], target=prov[1])
                best_h = 0
                k = 0
                """
                for i in range(len(path)-1) :
                    curr_h = 0
                    permu = Mapping(n=self.nbqubits)
                    permu.add_swap(path[i], path[i+1])
                    permu_inv = permu.inv()
                    for j in range(min(len(layers), 3)):
                            weight = self.weight_func(j, len(layers))
                            for gate in layers[j]:
                                u, v = gate.qubits
                                d = self.dist_matrix[permu_inv[u]][permu_inv[v]]
                                curr_h += weight * (self.topo_diameter + 1 - d)
                    if curr_h > best_h :
                        best_h = curr_h
                        k = i"""
                return ([(path[k], path[k + 1])], [])
            
    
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


    def get_bests_sw_parallel(self, max_long: int = 5, n_workers: int = None):
        """
        Version parallélisée avec factorisation préalable des données lourdes.

        Fallback séquentiel automatique quand le ProcessPoolExecutor ne
        peut pas démarrer (ex. contexte daemon d'un benchmark parallèle).
        """
        # 1. FACTORISATION PRÉALABLE (Effectuée 1 seule fois dans le main process)
        # On récupère toutes les couches et on peut même limiter à la profondeur 'depth'
        all_layers = self.iter_parallel.get_all_layers()
        target_layers = all_layers[:self.depth] # On ne traite que ce qui est utile

        # Pré-calcul des constantes pour éviter les accès aux attributs 'self' dans les workers
        raw_edges = self.pre_calc_edges(target_layers)
        dist_mat = self.dist_matrix
        diameter = self.topo_diameter
        nb_q = self.nbqubits
        w_func = self.weight_func # La fonction de poids (ex: lambda i, L: (L-i)**1.7)
        pw = self.pw

        # 2. GÉNÉRATEUR ET CHUNKING
        # On génère les séquences à tester
        sequence_gen = self.swaps_li_gen(raw_edges)

        def chunk_generator(iterable, size):
            it = iter(iterable)
            while True:
                chunk = list(itertools.islice(it, size))
                if not chunk:
                    break
                yield chunk

        chunks = list(chunk_generator(sequence_gen, 2000))

        # 3. EXÉCUTION (parallèle avec fallback séquentiel)
        best_overall_avg = 0.0
        best_overall_h = 0.0
        final_res = ([], [])

        try:
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futures = [
                    executor.submit(
                        worker_eval,
                        chunk,
                        nb_q,
                        target_layers,
                        dist_mat,
                        diameter,
                        w_func,
                        pw
                    )
                    for chunk in chunks
                ]

                for future in futures:
                    res, avg, h = future.result()
                    if res is None: continue

                    if avg > best_overall_avg:
                        best_overall_avg = avg
                        best_overall_h = h
                        final_res = res
                    elif avg == best_overall_avg and h > best_overall_h:
                        best_overall_h = h
                        final_res = res

        except (RuntimeError, AssertionError, OSError):
            # Fallback séquentiel — nécessaire quand on est dans un
            # worker daemon (ex. ProcessPoolExecutor du benchmark).
            for chunk in chunks:
                res, avg, h = worker_eval(
                    chunk, nb_q, target_layers,
                    dist_mat, diameter, w_func, pw
                )
                if res is None:
                    continue

                if avg > best_overall_avg:
                    best_overall_avg = avg
                    best_overall_h = h
                    final_res = res
                elif avg == best_overall_avg and h > best_overall_h:
                    best_overall_h = h
                    final_res = res

        return final_res, best_overall_avg

def worker_eval( chunk, nb_q, layers, dist_matrix, topo_diameter, weight_func, pw):
        """
        Fonction exécutée par chaque cœur CPU sur un bloc de séquences.
        """
        best_local_avg = 0.0
        best_local_h = 0.0
        best_local_res = None

        for e in chunk:
            # --- (Le même code de calcul que précédemment) ---
            permu = Mapping(n=nb_q)
            for g in e:
                permu.append_swap(g[0], g[1])
            
            
            li_ex = get_executable2q_standalone(permu, layers, dist_matrix, nb_q) # Fonction pure/statique
            
            avg = len(li_ex) / len(e)
            
            if avg < best_local_avg: continue
            
            # Calcul heuristique
            h = 0
            L = len(layers)
            counter = 0
            i = 0
            while  counter < 31 and i < L :
                counter += len(layers[i])
                w = weight_func(i, L, pw)
                for gate in layers[i]:
                    u, v = gate.qubits
                    d = dist_matrix[permu[u]][permu[v]]
                    h += w * (topo_diameter + 1 - d)
                i += 1
            
            if avg > best_local_avg or (avg == best_local_avg and h > best_local_h):
                best_local_avg = avg
                best_local_h = h
                best_local_res = (e, li_ex)
                
        return best_local_res, best_local_avg, best_local_h


def get_executable2q_standalone(permu: Mapping, layers: list, dist_matrix, nb_q) -> list[tuple[int, int]]:
            realisables = [True for i in range(nb_q)]
            li_exe2q = []
            for e in layers :
                for g in e :
                    if (dist_matrix[permu[g.qubits[0]]][permu[g.qubits[1]]] <= 1) and (realisables[permu[g.qubits[0]]]) and (realisables[permu[g.qubits[1]]]) :
                        li_exe2q.append((permu[g.qubits[0]], permu[g.qubits[1]]))
                        #print("gate executable : ", g.qubits[0], g.qubits[1], "permute : ", permu[g.qubits[0]], permu[g.qubits[1]])
                    else :
                        realisables[permu[g.qubits[0]]] = False
                        realisables[permu[g.qubits[1]]] = False
            #print("executable 2q gates : ", li_exe2q)
            return li_exe2q


