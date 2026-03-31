class Mapping:
    def __init__(self, perm: list|None = None, n: int = 0):
        if perm is None:
            self.m_perm = list(range(n))
            self.m_inv  = list(range(n))
        else:
            self.m_perm = perm.copy()
            self.m_inv  = self._compute_inverse(perm)
            assert self._is_valid(), "Instanciation invalide"

    def _compute_inverse(self, perm):
        inv = [0] * len(perm)
        for i, p in enumerate(perm):
            inv[p] = i
        return inv
    
    def _is_valid(self):
        return set(self.m_perm) == set(range(len(self.m_perm))) and len(self.m_perm) == len(set(self.m_perm))


    def __str__(self):
        # Au format i->perm(i)
        return "{ " + " | ".join(f"{i}->{self.m_perm[i]}" for i in range(len(self.m_perm))) + " }"

    def add_swap(self, a, b):
        """
        Multiplie par la droite la permutation par la transposition (a b).
        Concrètement, la transpostion (a b) sera exécuté en 1er !!
        """
        self.m_perm[a], self.m_perm[b] = self.m_perm[b], self.m_perm[a]
        self.m_inv[self.m_perm[a]], self.m_inv[self.m_perm[b]] = self.m_inv[self.m_perm[b]], self.m_inv[self.m_perm[a]]

    def transform(self, a, direct=True):
        return self.m_perm[a] if direct else self.m_inv[a]
    
    def __getitem__(self, i):
        return self.m_perm[i]
    
    def inv(self) -> 'Mapping':
        return Mapping(self.m_inv)

    def copy(self) -> 'Mapping':
        return Mapping(self.m_perm)
    
    def cycles(self):
        """Find disjoint cycles from permutation list."""
        n = len(self.m_perm)
        visited = [False] * n
        cycles_list = []
        for i in range(n):
            if not visited[i]:
                cycle = []
                j = i
                while not visited[j]:
                    visited[j] = True
                    cycle.append(j)
                    j = self.m_perm[j]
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

