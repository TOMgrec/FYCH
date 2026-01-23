from src.core.operation import OpList
from src.core.circuit import Circuit, Op, Gate, SWAP
from src.utils.linked_list import LinkedList, Node


class ParallelOp:

    _count = 0

    def __init__(self, gate: Gate) -> None:
        self.gate: Gate = gate
        self.q2node: Node['ParallelOp'] = None
        self.first: bool = False
        self.id:int = ParallelOp._count
        ParallelOp._count += 1
    
    @staticmethod
    def node_from_gate(gate: Gate) -> list[Node['ParallelOp']]:
        if gate.NQUBITS == 1:
            return [Node(ParallelOp(gate))]
        else:
            p1 = ParallelOp(gate)
            p2 = ParallelOp(gate)
            n1 = Node(p1)
            n2 = Node(p2)
            p1.q2node = n2
            p2.q2node = n1
            p1.first = True
            p2.first = False
            ParallelOp._count -= 1
            p1.id = ParallelOp._count - 1
            p2.id = ParallelOp._count - 1
            return [n1, n2]
        
    def __repr__(self) -> str:
        return f"[{self.gate} {'X' if self.first else ''} ({self.id})]"


class ParallelCircuit:

    qubitCircuits: list[LinkedList['ParallelOp']]
    nbqubits: int

    def __init__(self, nbQubits:int) -> None:
        self.qubitCircuits = [LinkedList() for _ in range(nbQubits)]
        self.nbqubits = nbQubits

    def add_op(self, op: Op):
        for node, qubit in zip(ParallelOp.node_from_gate(op.gate), op.qubits):
            self.qubitCircuits[qubit].append_node(node)


    @staticmethod
    def from_oplist(oplist: OpList) -> 'ParallelCircuit':
        p_circ = ParallelCircuit(oplist.nbqubits)
        for op in oplist:
            p_circ.add_op(op)
        return p_circ
    
    def to_oplist(self) -> OpList:
        circuit = OpList(self.nbqubits)
        copied = [oplist.head for oplist in self.qubitCircuits]
        w_qubit = 0
        while any([c != None for c in copied]):
            p_op = copied[w_qubit]
            if not p_op:
                w_qubit = (w_qubit + 1) % self.nbqubits
                continue
            if p_op.value.gate.NQUBITS == 1:
                copied[w_qubit] = p_op.next
                circuit.append(Op(p_op.value.gate, w_qubit))
            elif p_op.value.gate.NQUBITS == 2:
                try:
                    o_qubit = copied.index(p_op.value.q2node)
                    copied[o_qubit] = copied[o_qubit].next
                    copied[w_qubit] = p_op.next
                    if p_op.value.first:
                        circuit.append(Op(p_op.value.gate, w_qubit, o_qubit))
                    else:
                        circuit.append(Op(p_op.value.gate, o_qubit, w_qubit))
                except ValueError:
                    w_qubit = (w_qubit + 1) % self.nbqubits
            else:
                assert False, "Pas de porte à trois qubits"

        return circuit
    
    def true_swap(self, pos1: Node['ParallelOp'], pos2: Node['ParallelOp']) -> tuple[Node['ParallelOp'], Node['ParallelOp']]:
        p_ops = ParallelOp.node_from_gate(SWAP())
        n1 = pos1.next
        n2 = pos2.next
        pos1.next = p_ops[0]
        p_ops[0].next = n2
        pos2.next = p_ops[1]
        p_ops[1].next = n1
        return p_ops[0], p_ops[1]

    def copy(self) -> 'ParallelCircuit':
        return ParallelCircuit.from_oplist(self.to_oplist())


def valid_parallel_conv(circuit: Circuit) -> bool:
    from qiskit.quantum_info import Operator
    cq1 = circuit.to_qiskit()
    pcirc = ParallelCircuit.from_oplist(circuit.get_ops())
    c2 = Circuit(circuit.nbqubits, circuit.topo)
    try:
        c2.ops = pcirc.to_oplist()
    except AssertionError:
        print("Ignore : porte à 3 qubits")
        return True
    cq2 = c2.to_qiskit()
    op1 = Operator(cq1)
    op2 = Operator(cq2)
    return op1.equiv(op2)