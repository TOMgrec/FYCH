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


class HailQMR(IterQMR):
    def __init__(
        self,
        circuit,
        layer_orderer,
        depth: int = 3,
        long: int = 3,
        pw: float = 1,
        weight_func: Callable[[int, int, float], float] | None = None,
        k: int = 3,
        activate_nextk: bool = True,
    ):
        """
        :param depth: nombre de couches examinees pour proposer des SWAP.
        :param long: longueur maximale d'une sequence de SWAP candidate.
            Attention, le nombre de sequences testees croit en |aretes|^long.
        :param pw: exposant de la fonction de poids par defaut.
        :param weight_func: ponderation des couches, signature ``(i, L, pw)``.
        :param k: profondeur de recherche du NextKQMR de secours.
        :param activate_nextk: utiliser NextKQMR quand HAIL ne trouve pas de
            bon candidat. Le routeur de secours n'est construit que si besoin.
        """
        super().__init__(circuit, layer_orderer)
        self.depth = depth
        self.long = long
        self.dist_matrix = dict(nx.all_pairs_shortest_path_length(self.topo))
        self.pw = pw
        self.topo_diameter = nx.diameter(self.topo)
        self.weight_func = weight_func or default_weight_func
        self.activate_nextk = activate_nextk
        if activate_nextk:
            self.nextk = NextKQMR(circuit, layer_orderer)
            self.nextk.K = k
            self.nextk.topo = self.topo
        else:
            self.nextk = None

    def get_executable2q(self, permu: Mapping) -> list[tuple[int, int]]:
        """Portes 2q directement executables sous le placement `permu`."""
        return get_executable2q_standalone(
            permu, self.iter_parallel.get_all_layers(), self.dist_matrix, self.nbqubits
        )


    # Au-dela de ce score moyen (portes debloquees par SWAP insere), on retient
    # le candidat de HAIL plutot que de passer la main a NextKQMR. Valeur reglee
    # empiriquement, jamais re-justifiee depuis.
    NEXTK_FALLBACK_THRESHOLD = 0.31

    def calc_swaps(self, iter_parallel):
        executable = self.get_executable2q(Mapping(n=self.nbqubits))
        if executable:
            return ([], executable)

        candidates, avg = self.get_bests_sw_parallel()

        if self.activate_nextk:
            if candidates and avg > self.NEXTK_FALLBACK_THRESHOLD:
                return candidates
            return self.nextk.calc_swaps(iter_parallel)

        if candidates and avg > 0:
            return candidates

        # Dernier recours : rapprocher la paire 2q la plus proche, d'un cran.
        layers = iter_parallel.get_all_layers()
        if not layers or not layers[0]:
            return ([], [])
        closest = min(
            layers[0], key=lambda op: self.dist_matrix[op.qubits[0]][op.qubits[1]]
        )
        path = nx.shortest_path(self.topo, *closest.qubits[:2])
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


    def get_bests_sw_parallel(self, n_workers: int | None = None):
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


def get_executable2q_standalone(
    permu: Mapping, layers: list, dist_matrix, nb_q: int
) -> list[tuple[int, int]]:
    """Portes 2q executables telles quelles sous le placement `permu`.

    Une porte est retenue si ses deux qubits sont adjacents apres placement et
    qu'aucune porte anterieure ne les a deja bloques. Fonction libre (et non
    methode) pour rester picklable : elle est appelee dans les workers.
    """
    available = [True] * nb_q
    executable = []
    for layer in layers:
        for gate in layer:
            a, b = permu[gate.qubits[0]], permu[gate.qubits[1]]
            if dist_matrix[a][b] <= 1 and available[a] and available[b]:
                executable.append((a, b))
            else:
                available[a] = False
                available[b] = False
    return executable
