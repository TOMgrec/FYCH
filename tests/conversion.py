from src.core.circuit import Circuit
from src.core.gate import *
from src.core.transpiler import Transpiler
import networkx as nx
from qiskit.quantum_info import Operator


def ensure_topology(topo: nx.Graph, circuit: Circuit) -> bool:
    """ Vérifie que toutes les opérations du circuit respectent la topologie """
    for op in circuit.get_ops():
        qubits = op.get_qubits()
        if op.get_gate().NQUBITS == 2:
            if not topo.has_edge(qubits[0], qubits[1]):
                return False
    return True


def decompose_test(circuit: Circuit) -> bool:
    """ Teste si la conversion vers Qiskit et retour préserve le circuit """
    cq1 = circuit.to_qiskit()
    t = Transpiler(circuit)
    t.decompose()
    c2 = t.get_circuit()
    cq2 = c2.to_qiskit()
    op1 = Operator(cq1)
    op2 = Operator(cq2)
    return op1.equiv(op2)

def swap1_test(circuit: Circuit) -> bool:
    """ Teste si la méthode swap1 préserve l'opération """
    cq1 = circuit.to_qiskit()
    t = Transpiler(circuit)
    t.swap1()
    c2 = t.get_circuit()
    if not ensure_topology(circuit.topo, c2):
        return False
    cq2 = c2.to_qiskit()
    op1 = Operator(cq1)
    op2 = Operator(cq2)
    return op1.equiv(op2)

def decompose_swap1_test(circuit: Circuit) -> bool:
    """ Teste si la combinaison décomposition + swap1 préserve le circuit """
    cq1 = circuit.to_qiskit()
    t = Transpiler(circuit)
    t.decompose()
    t.swap1()
    c2 = t.get_circuit()
    if not ensure_topology(circuit.topo, c2):
        return False
    cq2 = c2.to_qiskit()
    op1 = Operator(cq1)
    op2 = Operator(cq2)
    return op1.equiv(op2)

def fusion_test(circuit: Circuit) -> bool:
    cq1 = circuit.to_qiskit()
    t = Transpiler(circuit)
    t.fusion()
    c2 = t.get_circuit()
    cq2 = c2.to_qiskit()
    op1 = Operator(cq1)
    op2 = Operator(cq2)
    return op1.equiv(op2)