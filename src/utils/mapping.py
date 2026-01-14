class Mapping:
    def __init__(self, perm):
        self._perm = perm
        self._inv  = self._compute_inverse(perm)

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
