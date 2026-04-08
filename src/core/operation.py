from src.core.gate import Gate, SWAP
from src.utils.linked_list import LinkedList, Node
import networkx as nx
from src.utils.error import GateError
from typing import Self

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


    # la swap1 se déroule ici
    def swap1_oplist(self, op, qubits:tuple[int, int], topo:nx.Graph) -> 'OpList':
        a, b = qubits
        path = nx.shortest_path(topo, source=a, target=b)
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



class OpList(LinkedList[Op]):
    """ 
    List chaînée d'opérations de la forme (Gate, qubit1, (qubit2), (qubit3))
    """
    def __init__(self, nbqubits, *ops: Op):
        super().__init__()
        self.nbqubits = nbqubits
        for op in ops:
            self.append(op)
    
    def _check_qubits(self, op):
        """Vérifie que l'opération utilise les bons qubits."""
        for q in op.get_qubits():
            if q >= self.nbqubits or q < 0:
                raise GateError(f"Qubit value from {op} is out of range : {q}")
    
    def append(self, op: Op):
        self._check_qubits(op)
        super().append(op)
    
    def prepend(self, op: Op):
        self._check_qubits(op)
        super().prepend(op)

    def insert(self, node: Node[Op], op: Op) -> Node[Op]:
        self._check_qubits(op)
        return super().insert(node, op)

    def insert_sublist(self, node: Node[Op], sublist: 'OpList') -> Node[Op]:
        assert sublist.nbqubits <= self.nbqubits, "Le nombre de qubits des sous-listes doit être inférieur ou égal"
        return super().insert_sublist(node, sublist)

    def copy(self) -> Self:
        import copy
        new_list = type(self)(self.nbqubits)
        for elem in self:
            new_list.append(copy.deepcopy(elem))
        return new_list

    def __str__(self):
        return super().display()