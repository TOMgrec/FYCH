"""Topologie materielle : graphe de couplage + donnees derivees mises en cache.

`Topology` derive de `nx.Graph`, donc elle s'utilise partout ou un graphe
networkx est attendu (`nx.shortest_path(topo, ...)`, `topo.neighbors(q)`,
`topo.subgraph(...)`, ...). Elle ajoute des donnees derivees **calculees a la
demande, une seule fois** :

    topo.distances          matrice des distances (toutes paires)
    topo.diameter           diametre
    topo.shortest_path(a,b) plus court chemin, memoise
    topo.all_shortest_paths(a, b)

Motivation. Ces calculs etaient refaits a chaque fois :

- `HailQMR.__init__` appelait `nx.all_pairs_shortest_path_length` **et**
  `nx.diameter` (qui recalcule lui aussi toutes les distances) a chaque
  construction de routeur — soit deux parcours complets du graphe par circuit
  route, alors que la topologie ne change jamais ;
- `PathSwapSave.__init__` appelait `nx.shortest_path` deux fois, et il est
  instancie O(n^2 x nb_chemins) fois depuis `NextKQMR.__init__` ;
- `Op.swap1_oplist` recalculait un plus court chemin **par porte** ;
- `dist_mapping` recalculait la matrice des distances a chaque appel.

Rien n'est calcule tant qu'on n'y touche pas : construire une `Topology` reste
aussi bon marche que construire un `nx.Graph`.

Le cache suppose un graphe **immuable** apres construction, ce qui est le cas
dans ce projet. Les mutateurs usuels l'invalident quand meme, pour eviter des
resultats silencieusement perimes.
"""
from functools import cached_property

import networkx as nx

_CACHED_PROPERTIES = ("distances", "diameter")


class Topology(nx.Graph):
    """Graphe de couplage, avec ses donnees derivees en cache paresseux."""

    # -- donnees derivees ---------------------------------------------------

    @cached_property
    def distances(self) -> dict[int, dict[int, int]]:
        """`distances[a][b]` = distance de a a b. O(n*(n+m)), calcule une fois."""
        return dict(nx.all_pairs_shortest_path_length(self))

    @cached_property
    def diameter(self) -> int:
        """Diametre. Reutilise `distances` au lieu de re-parcourir le graphe.

        `nx.diameter` recalculerait l'excentricite de chaque sommet from scratch.
        """
        return max(max(d.values()) for d in self.distances.values())

    def distance(self, a: int, b: int) -> int:
        return self.distances[a][b]

    def shortest_path(self, a: int, b: int) -> list[int]:
        """Un plus court chemin de a a b. Memoise."""
        key = (a, b)
        cached = self._path_cache.get(key)
        if cached is None:
            cached = tuple(nx.shortest_path(self, a, b))
            self._path_cache[key] = cached
            self._path_cache[(b, a)] = cached[::-1]
        return list(cached)

    def all_shortest_paths(self, a: int, b: int) -> list[list[int]]:
        """Tous les plus courts chemins de a a b. Memoise."""
        key = (a, b)
        cached = self._all_paths_cache.get(key)
        if cached is None:
            cached = tuple(tuple(p) for p in nx.all_shortest_paths(self, a, b))
            self._all_paths_cache[key] = cached
        return [list(p) for p in cached]

    @property
    def _path_cache(self) -> dict:
        # Cree a la demande : pas d'__init__ surcharge, donc `Topology` garde la
        # signature de nx.Graph (networkx instancie `G.__class__()` en interne).
        cache = self.__dict__.get("_path_cache_store")
        if cache is None:
            cache = self.__dict__["_path_cache_store"] = {}
        return cache

    @property
    def _all_paths_cache(self) -> dict:
        cache = self.__dict__.get("_all_paths_cache_store")
        if cache is None:
            cache = self.__dict__["_all_paths_cache_store"] = {}
        return cache

    # -- construction / invalidation ---------------------------------------

    @classmethod
    def wrap(cls, graph) -> "Topology":
        """Retourne `graph` tel quel s'il est deja une `Topology`, sinon l'enveloppe.

        Sans copie des donnees : `nx.Graph.__init__` partage la structure
        d'adjacence lorsqu'on lui passe un graphe.
        """
        if isinstance(graph, cls):
            return graph
        return cls(graph)

    def invalidate_cache(self) -> None:
        """Oublie les donnees derivees. Appele par les mutateurs."""
        for name in _CACHED_PROPERTIES:
            self.__dict__.pop(name, None)
        self.__dict__.pop("_path_cache_store", None)
        self.__dict__.pop("_all_paths_cache_store", None)

    def add_edge(self, *a, **k):
        self.invalidate_cache()
        return super().add_edge(*a, **k)

    def add_edges_from(self, *a, **k):
        self.invalidate_cache()
        return super().add_edges_from(*a, **k)

    def add_weighted_edges_from(self, *a, **k):
        self.invalidate_cache()
        return super().add_weighted_edges_from(*a, **k)

    def remove_edge(self, *a, **k):
        self.invalidate_cache()
        return super().remove_edge(*a, **k)

    def remove_edges_from(self, *a, **k):
        self.invalidate_cache()
        return super().remove_edges_from(*a, **k)

    def add_node(self, *a, **k):
        self.invalidate_cache()
        return super().add_node(*a, **k)

    def add_nodes_from(self, *a, **k):
        self.invalidate_cache()
        return super().add_nodes_from(*a, **k)

    def remove_node(self, *a, **k):
        self.invalidate_cache()
        return super().remove_node(*a, **k)

    def remove_nodes_from(self, *a, **k):
        self.invalidate_cache()
        return super().remove_nodes_from(*a, **k)


# ---------------------------------------------------------------------------
# Topologies usuelles
# ---------------------------------------------------------------------------

def gen_topo_lin(nbqubits: int) -> Topology:
    """Chaine lineaire 0-1-...-(n-1)."""
    topo = Topology()
    topo.add_nodes_from(range(nbqubits))
    topo.add_edges_from((i, i + 1) for i in range(nbqubits - 1))
    return topo


def gen_topo_ring(nbqubits: int) -> Topology:
    """Anneau."""
    topo = Topology()
    topo.add_nodes_from(range(nbqubits))
    topo.add_edges_from((i, (i + 1) % nbqubits) for i in range(nbqubits))
    return topo


def gen_topo_ring_and3s(nbqubits: int) -> Topology:
    """Anneau avec des raccourcis +3."""
    topo = gen_topo_ring(nbqubits)
    topo.add_edges_from((i, (i + 3) % nbqubits) for i in range(0, nbqubits, 3))
    return topo


def set_nighthawk() -> Topology:
    """Grille 2D 10x12 (120 qubits, 218 aretes) — puce IBM Nighthawk."""
    rows, cols = 10, 12
    topo = Topology()
    topo.add_nodes_from(range(rows * cols))
    edges = []
    for i in range(rows):
        for j in range(cols):
            q = i * cols + j
            if j + 1 < cols:
                edges.append((q, i * cols + (j + 1)))
            if i + 1 < rows:
                edges.append((q, (i + 1) * cols + j))
    topo.add_edges_from(edges)
    return topo
