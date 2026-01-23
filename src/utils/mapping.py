class Mapping:
    def __init__(self, perm: list|None = None, n: int = 0):
        if perm is None:
            self._perm = list(range(n))
            self._inv  = list(range(n))
        else:
            self._perm = perm.copy()
            self._inv  = self._compute_inverse(perm)
            assert self._is_valid(), "Instanciation invalide"

    def _compute_inverse(self, perm):
        inv = [0] * len(perm)
        for i, p in enumerate(perm):
            inv[p] = i
        return inv
    
    def _is_valid(self):
        return set(self._perm) == set(range(len(self._perm))) and len(self._perm) == len(set(self._perm))


    def __str__(self):
        # Au format i->perm(i)
        return "{ " + " | ".join(f"{i}->{self._perm[i]}" for i in range(len(self._perm))) + " }"

    def add_swap(self, a, b):
        self._perm[a], self._perm[b] = self._perm[b], self._perm[a]
        self._inv[self._perm[a]], self._inv[self._perm[b]] = self._inv[self._perm[b]], self._inv[self._perm[a]]

    def transform(self, a, direct=True):
        return self._perm[a] if direct else self._inv[a]
    
    def inv(self) -> 'Mapping':
        return Mapping(self._inv)

    def copy(self) -> 'Mapping':
        return Mapping(self._perm)
    
    def cycles(self):
        """Find disjoint cycles from permutation list."""
        n = len(self._perm)
        visited = [False] * n
        cycles_list = []
        for i in range(n):
            if not visited[i]:
                cycle = []
                j = i
                while not visited[j]:
                    visited[j] = True
                    cycle.append(j)
                    j = self._perm[j]
                if len(cycle) > 1:  # Ignore fixed points
                    cycles_list.append(cycle)
        return cycles_list

    def decomposition_transpositions(self):
        """Decompose cycles into transpositions."""
        cycles = self.cycles()
        transpositions = []
        for cycle in cycles:
            for i in range(1, len(cycle)):
                transpositions.append((cycle[0], cycle[i]))
        return transpositions

