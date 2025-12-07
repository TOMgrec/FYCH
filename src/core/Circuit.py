from src.core.Gate import *
from src.core.Operation import *
import qiskit as qk
from src.core import Topology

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

    def toQiskit(self):
        circuit = qk.QuantumCircuit(self.nbqubits)
        for op in self.ops:
            op.get_gate().toQiskit(op.get_qubits(), circuit)
        return circuit

    def __str__(self):
        return str(self.toQiskit())


