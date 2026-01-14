from src.core.gate import *
from src.core.operation import *
import qiskit as qk
from src.core.topology import Topology
import sys

class Circuit:
    """ 
    Le circuit possède un nombre de qubits n numérotés de 0 à n-1
    La liste des opérations est une liste chaînée d'opérations de la forme (Gate, qubit1, (qubit2), (qubit3))
    """
    def __init__(self, nbqubits, topo : Topology):
        self.ops = OpList(nbqubits)
        self.nbqubits = nbqubits
        self.topo = topo


    def add_op(self, gate: Gate, *qubits):
        self.ops.append(Op(gate, *qubits))
    
    def get_ops(self):
        return self.ops

    def print_ops(self):
        print(self.ops)

    def toQiskit(self) -> qk.QuantumCircuit:
        circuit = qk.QuantumCircuit(self.nbqubits)
        for op in self.ops:
            op.get_gate().to_qiskit(op.get_qubits(), circuit)
        return circuit
    
    @staticmethod
    def fromQiskit(circuit: qk.QuantumCircuit, topo: Topology) -> 'Circuit':
        data = circuit.data
        res = Circuit(circuit.num_qubits, topo)
        for instruction in data:
            ngate = instruction.name
            try:
                cls = getattr(sys.modules[__name__], ngate.upper())
            except AttributeError as e:
                raise NotImplementedError(f"Gate {ngate} not implemented")
            gate = cls(*instruction.params)
            qubits = [qubit._index for qubit in instruction.qubits]
            res.add_op(gate, *qubits)
        return res


    def __eq__(self, other):
        if not isinstance(other, Circuit):
            return False
        if self.nbqubits != other.nbqubits:
            return False
        return str(self.ops) == str(other.ops)


    def __str__(self):
        return str(self.to_qiskit())


    def gate_count(self) -> int:
        return self.ops.length