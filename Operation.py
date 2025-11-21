from Gate import Gate, SWAP
from LinkedList import LinkedList
from decorator import enforce_type
from shortest_path import shortest_path


class Op:

    def __init__(self, gate: Gate, *qubits):

        if isinstance(gate, type) and issubclass(gate, Gate):
            gate = gate()  # transforme la classe en instance automatiquement
        elif not isinstance(gate, Gate):
            raise TypeError("gate doit être une instance ou une sous-classe de Gate")
        self.gate = gate

        if not all(isinstance(q, int) for q in qubits):
            raise TypeError("Chaque qubit doit être un entier")

        self.qubits = list(qubits)
        if len(self.qubits) != self.gate.NQUBITS:
            raise ValueError(f"Gate {self.gate.NAME} expected {self.gate.NQUBITS}, got {len(self.qubits)}") 

    # méthode qui invoque la décomposition, qui se passe essentiellement dans Gate
    def decompose(self, base):
        return self.gate.decompose(base, self.qubits)


    # la swap1 se déroule ici
    def swap1_oplist(self, op, qubits, topo):
        a, b = sorted(qubits)
        path = shortest_path(topo, a, b)
        op_list = OpList(len(topo))
        for i in range(len(path) - 1):
            op_list.append(Op(SWAP, path[i], path[i + 1]))
        op_list.append(Op(op.get_gate(), path[-1], b))
        for i in range(len(path) - 1, 0, -1):
            op_list.append(Op(SWAP, path[i - 1], path[i]))
        return op_list


    def get_qubits(self):
        return self.qubits

    def get_gate(self):
        return self.gate
    
    def __str__(self):
        return(f"Op({self.gate}, {self.qubits})")



class OpList(LinkedList):
    """ 
    List chaînée d'opérations de la forme (Gate, qubit1, (qubit2), (qubit3))
    """
    def __init__(self, nbqubits):
        super().__init__()
        self.nbqubits = nbqubits
    
    def _check_qubits(self, op):
        """Vérifie que l'opération utilise les bons qubits."""
        for q in op.get_qubits():
            if q >= self.nbqubits or q < 0:
                raise ValueError(f"Qubit value from {op} is out of range : {q}")
    
    @enforce_type(Op)
    def append(self, op):
        self._check_qubits(op)
        super().append(op)

    @enforce_type(Op)
    def prepend(self, op):
        self._check_qubits(op)
        super().prepend(op)

    @enforce_type(Op, arg_position=2)
    def insert(self, pos, op):
        self._check_qubits(op)
        super().insert(pos, op)

    def __str__(self):
        return super().display()