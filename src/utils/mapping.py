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
        return f"Mapping(perm={self._perm}, inv={self._inv})"

    def add_swap(self, a, b):
        self._perm[a], self._perm[b] = self._perm[b], self._perm[a]
        self._inv[self._perm[a]], self._inv[self._perm[b]] = self._inv[self._perm[b]], self._inv[self._perm[a]]

    def transform(self, a, direct=True):
        return self._perm[a] if direct else self._inv[a]
    
    def inv(self) -> 'Mapping':
        return Mapping(self._inv)

    def copy(self) -> 'Mapping':
        return Mapping(self._perm)
    
    def decomposition_transpositions(self) -> list[tuple[int,int]]:
        """
        Décompose une permutation en transpositions minimales.
        perm: liste où perm[i] = image de i (0-indexé)
        Retourne: liste de paires (i,j) pour les transpositions (i j)
        """
        n = len(self._perm)
        perm = self._perm[:]  # Copie
        transpositions = []
        
        for k in range(n):
            if perm[k] != k:  # k mal placé
                j = perm[k]  # Trouve où k devrait être
                transpositions.append((k, j))
                # Applique la transposition (k j)
                perm[k], perm[j] = perm[j], perm[k]
        
        return transpositions

