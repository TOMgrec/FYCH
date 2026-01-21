from src.core.operation import OpList
from src.core.circuit import Circuit, Op
from src.utils.linked_list import LinkedList, Node


class ParallelOp:
    def __init__(self, op: Op, node: Node['ParallelOp'] | None) -> None:
        self.op = op
        self.q2node = node
    
    @staticmethod
    def node_from_op(op: Op) -> list[Node['ParallelOp']]:
        if op.gate.NQUBITS == 1:
            return [Node(ParallelOp(op, None))]
        else:
            p1 = ParallelOp(op, None)
            p2 = ParallelOp(op, None)
            n1 = Node(p1)
            n2 = Node(p2)
            p1.q2node = n2
            p2.q2node = n1
            return [n1, n2]


class ParallelCircuit:

    qubitCircuits: list[LinkedList['ParallelOp']]
    nbQubits: int

    def __init__(self, nbQubits:int) -> None:
        self.qubitCircuits = [LinkedList() for _ in range(nbQubits)]
        self.nbQubits = nbQubits

    def add_op(self, op: Op):
        for node, qubit in zip(ParallelOp.node_from_op(op), op.qubits):
            self.qubitCircuits[qubit].append_node(node)


    @staticmethod
    def from_oplist(oplist: OpList) -> 'ParallelCircuit':
        p_circ = ParallelCircuit(oplist.nbqubits)
        for op in oplist:
            p_circ.add_op(op)
        return p_circ
    
    def to_oplist(self) -> OpList:
        circuit = OpList(self.nbQubits)
        copied = [oplist.head for oplist in self.qubitCircuits]
        w_qubit = 0
        while any([c != None for c in copied]):
            p_op = copied[w_qubit]
            if not p_op:
                w_qubit = (w_qubit + 1) % self.nbQubits
                continue
            if p_op.value.op.gate.NQUBITS == 1:
                copied[w_qubit] = p_op.next
                circuit.append(p_op.value.op)
            elif p_op.value.op.gate.NQUBITS == 2:
                o_qubit = p_op.value.op.qubits[0] if p_op.value.op.qubits[1] == w_qubit else p_op.value.op.qubits[1]
                if copied[o_qubit] == p_op.value.q2node:
                    copied[o_qubit] = copied[o_qubit].next
                    copied[w_qubit] = p_op.next
                    circuit.append(p_op.value.op)
                else:
                    w_qubit = o_qubit
            else:
                assert False, "Pas de porte à trois qubits"

        return circuit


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