from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from src.core.gate import *
from src.core.operation import *
from src.utils.mapping import Mapping
import logging
import networkx as nx
import qiskit as qk
import sys

logger = logging.getLogger(__name__)

class Circuit:
    """ 
    Le circuit possède un nombre de qubits n numérotés de 0 à n-1
    La liste des opérations est une liste chaînée d'opérations de la forme (Gate, qubit1, (qubit2), (qubit3))
    """

    ops:OpList              # Liste des opérations du circuit
    nbqubits: int           # Nombre de qubits du circuit
    topo : nx.Graph         # Topologie du circuit (graphe)
    in_map : Mapping        # Permuation des qubits d'entrée (qubits logiques -> qubits physiques)
    out_map : Mapping       # Permuation des qubits de sortie (qubits physiques -> qubits logiques)

    def __init__(self, nbqubits, topo : nx.Graph):
        self.ops = OpList(nbqubits)
        self.nbqubits = nbqubits
        self.topo = topo
        self.in_map = Mapping(n=nbqubits)    
        self.out_map = Mapping(n=nbqubits)


    def add_op(self, gate: Gate, *qubits):
        self.ops.append(Op(gate, *qubits))
    
    def get_ops(self):
        return self.ops

    def print_ops(self):
        logger.debug(str(self.ops))

    def to_qiskit(self) -> qk.QuantumCircuit:
        circuit = qk.QuantumCircuit(self.nbqubits)
        for op in self.ops:
            op.get_gate().to_qiskit(op.get_qubits(), circuit)
        return circuit
    
    @staticmethod
    def from_qiskit(circuit: qk.QuantumCircuit, topo: nx.Graph) -> 'Circuit':
        data = circuit.data
        res = Circuit(circuit.num_qubits, topo)
        measured_qubits: set[int] = set()

        for instruction in data:
            ngate = instruction.name
            qubits = [qubit._index for qubit in instruction.qubits]
            
            if ngate == "measure":
                measured_qubits.update(qubits)
                continue
            if ngate == "barrier":
                continue
                # Politique choisie: on refuse les circuits avec mesure au milieu.
            if any(q in measured_qubits for q in qubits):
                raise ValueError(
                    "Mid-circuit measure detected: une porte quantique apparaît "
                    "après une mesure sur un qubit déjà mesuré."
                )
            try:
                cls = getattr(sys.modules[__name__], ngate.upper())
                gate = cls(*instruction.params)
            except AttributeError as e:
                if ngate.lower().startswith('c'):
                    try:
                        cls = getattr(sys.modules[__name__], ngate.upper())
                        gate = Conditional(cls(*instruction.params))
                    except AttributeError as e:
                        raise NotImplementedError(f"Gate {ngate} not implemented")
                else:
                    raise NotImplementedError(f"Gate {ngate} not implemented")
            
            res.add_op(gate, *qubits)
        return res

    def _added_swap_qiskit(self) -> QuantumCircuit:
        qc_prefix = QuantumCircuit(self.nbqubits)
        for transpo in self.in_map.decomposition_transpositions():
            qc_prefix.swap(transpo[0], transpo[1])
        qc_suffix = self.to_qiskit()
        for transpo in self.out_map.decomposition_transpositions():
            qc_suffix.swap(transpo[0], transpo[1])
        return qc_prefix.compose(qc_suffix)

    def equiv(self, other: 'Circuit') -> bool:
        """
        Check whether two circuits are equivalent.
        :param other: Circuit to check with
        :return: `True` iff the two circuits are equivalent
        """
        cq1 = self._added_swap_qiskit()
        cq2 = other._added_swap_qiskit()
        op1 = Operator(cq1)
        op2 = Operator(cq2)
        return op1.equiv(op2)

    def _valid_topology(self) -> bool:
        """
        Check if topology is respected by the circuit.
        :return: `True` iff the 2 qubits gates respect the topology
        """
        for op in self.ops:
            qubits = op.get_qubits()
            if op.get_gate().NQUBITS == 2:
                if not self.topo.has_edge(qubits[0], qubits[1]):
                    return False
        return True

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