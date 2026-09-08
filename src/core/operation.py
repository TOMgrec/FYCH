from src.core.gate import Gate, SWAP
import networkx as nx
from src.utils.error import GateError
from typing import Iterable, Iterator, Self

class Op:

    def __init__(self, gate: Gate, *qubits:int):

        if isinstance(gate, type) and issubclass(gate, Gate):
            gate = gate()  # transforme la classe en instance automatiquement
        elif not isinstance(gate, Gate):
            raise TypeError("gate doit être une instance ou une sous-classe de Gate")
        self.gate = gate

        if not all(isinstance(q, int) for q in qubits):
            raise TypeError("Chaque qubit doit être un entier")

        self.qubits = list(qubits)
        if len(self.qubits) != self.gate.NQUBITS:
            raise GateError(f"Gate {self.gate.NAME} expected {self.gate.NQUBITS}, got {len(self.qubits)}")

    # méthode qui invoque la décomposition, qui se passe essentiellement dans Gate
    def decompose(self, base):
        return self.gate.decompose(base, self.qubits)


    def copy(self) -> 'Op':
        """Copie peu profonde : la porte est immuable, seule la liste de qubits
        doit etre clonee. Remplace un `copy.deepcopy` par element."""
        new = object.__new__(Op)
        new.gate = self.gate
        new.qubits = list(self.qubits)
        return new

    # la swap1 se déroule ici
    def swap1_oplist(self, op, qubits:tuple[int, int], topo:nx.Graph) -> 'OpList':
        a, b = qubits
        path = topo.shortest_path(a, b)
        op_list = OpList(topo.number_of_nodes())
        for i in range(len(path) - 2):
            op_list.append(Op(SWAP, path[i], path[i + 1]))
        op_list.append(Op(op.get_gate(), path[-2], b))
        for i in range(len(path) - 2, 0, -1):
            op_list.append(Op(SWAP, path[i - 1], path[i]))
        return op_list


    def get_qubits(self):
        return self.qubits

    def get_gate(self):
        return self.gate
    
    def __str__(self):
        return(f"Op({self.gate}, {self.qubits})")



class OpList:
    """Suite ordonnee d'operations d'un circuit.
    """

    def __init__(self, nbqubits: int, *ops: Op):
        self.nbqubits = nbqubits
        self._ops: list[Op] = []
        for op in ops:
            self.append(op)

    # -- invariants ---------------------------------------------------------

    def _check_qubits(self, op: Op) -> None:
        for q in op.get_qubits():
            if q >= self.nbqubits or q < 0:
                raise GateError(f"Qubit value from {op} is out of range : {q}")

    # -- construction -------------------------------------------------------

    def append(self, op: Op) -> None:
        self._check_qubits(op)
        self._ops.append(op)

    def prepend(self, op: Op) -> None:
        self._check_qubits(op)
        self._ops.insert(0, op)

    def extend(self, ops: Iterable[Op]) -> None:
        for op in ops:
            self.append(op)

    def copy(self) -> Self:
        new = type(self)(self.nbqubits)
        new._ops = [op.copy() for op in self._ops]
        return new

    def reverse(self) -> None:
        """Inverse l'ordre des portes, en place."""
        self._ops.reverse()

    # -- lecture ------------------------------------------------------------

    def __iter__(self) -> Iterator[Op]:
        return iter(self._ops)

    def __len__(self) -> int:
        return len(self._ops)

    def __getitem__(self, i):
        return self._ops[i]

    @property
    def length(self) -> int:
        """Alias historique de `len(oplist)`."""
        return len(self._ops)

    def display(self) -> str:
        return " ; ".join(str(op) for op in self._ops)

    def __str__(self) -> str:
        return self.display()

    def __repr__(self) -> str:
        return self.display()
