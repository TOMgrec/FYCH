from src.core.circuit import Circuit
from src.core.parallel_circuit import ParallelCircuit, IterParallel
from src.remapping.hail import HailQMR, hail_mapping
from src.remapping.swap import NextKQMR, TimeOrderer, IterQMR, SimpleQMR, RandomQMR, PathSwapSave
from src.core.transpiler import Transpiler
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from tests.conversion import ensure_topology
from src.utils.mapping import Mapping
import networkx as nx
import random as rd


def path_swap_save_test(circuit: Circuit):
    for op in circuit.ops:
        if op.gate.NQUBITS == 2:
            a,b = op.qubits
            sp = nx.shortest_path(circuit.topo, a, b)
            if len(sp) <= 2:
                continue
            i = rd.randint(0, len(sp) - 2)
            f,g = sp[i],sp[i+1]
            pss = PathSwapSave(circuit.topo, (a,b),(f,g))
            for ipss in [pss, pss.reverse()]:
                if not all((sw in circuit.topo.edges() for sw in ipss.swaps)):
                    print("Invalid Path")
                    return False
                m = Mapping(n=circuit.nbqubits)
                pss.apply_swaps(m)
                if not(m[a] == f and m[b] == g):
                    print("Swap failed")
                    return False
    return True

def test_hail(circuit: Circuit):
    mapping = hail_mapping(circuit)
    print(mapping)
    return mapping._is_valid()

def test_iter_parallel(circuit: Circuit):
    t = Transpiler(circuit)
    t.decompose()
    circuit = t.get_circuit()
    pcirc = ParallelCircuit.from_oplist(circuit.ops)
    iterator = IterParallel(pcirc, TimeOrderer, only2q=False)
    try:
        while iterator.get_next():
            pass
        return True
    except Exception as e:
        print(e)
        return False

def added_swap_qiskit(circuit: Circuit) -> QuantumCircuit:
    qc_prefix = QuantumCircuit(circuit.nbqubits)
    for transpo in circuit.in_map.decomposition_transpositions():
        qc_prefix.swap(transpo[0], transpo[1])
    qc_suffix = circuit.to_qiskit()
    for transpo in circuit.out_map.decomposition_transpositions():
        qc_suffix.swap(transpo[0], transpo[1])
    return qc_prefix.compose(qc_suffix)

def circuit_equivalence(c1: Circuit, c2: Circuit):
    cq1 = added_swap_qiskit(c1)
    cq2 = added_swap_qiskit(c2)
    op1 = Operator(cq1)
    op2 = Operator(cq2)
    return op1.equiv(op2)

def test_iter_qmr(circuit: Circuit):
    t = Transpiler(circuit)
    t.decompose()
    print("\n\n\nCircuit initial : ")
    print(t.get_circuit())
    t.qubit_mapping_routing(hail_mapping, SimpleQMR, TimeOrderer)
    print("\nCircuit final : ")
    print(t.get_circuit())
    print("Mapping :\n\tEntree :", t.get_circuit().in_map, "\n\tSortie :", t.get_circuit().out_map)
    if not ensure_topology(circuit.topo, t.get_circuit()):
        print("\n\tCircuit non compatible avec la topologie")
        return False
    return circuit_equivalence(t.get_circuit(), circuit)

def test_hail_remap(circuit: Circuit):
    t = Transpiler(circuit)
    t.decompose()
    print("\n\n\nCircuit initial : ")
    print(t.get_circuit())
    t.qubit_mapping_routing(hail_mapping, HailQMR, TimeOrderer)
    print("\nCircuit final : ")
    print(t.get_circuit())
    print("Mapping :\n\tEntree :", t.get_circuit().in_map, "\n\tSortie :", t.get_circuit().out_map)
    if not ensure_topology(circuit.topo, t.get_circuit()):
        print("\n\tCircuit non compatible avec la topologie")
        return False
    return circuit_equivalence(t.get_circuit(), circuit)

def test_kqmr(circuit: Circuit):
    t = Transpiler(circuit)
    t.decompose()
    print("\n\n\nCircuit initial : ")
    print(t.get_circuit())
    t.qubit_mapping_routing(hail_mapping, NextKQMR, TimeOrderer)
    print("\nCircuit final : ")
    print(t.get_circuit())
    print("Mapping :\n\tEntree :", t.get_circuit().in_map, "\n\tSortie :", t.get_circuit().out_map)
    if not ensure_topology(circuit.topo, t.get_circuit()):
        print("\n\tCircuit non compatible avec la topologie")
        return False
    return circuit_equivalence(t.get_circuit(), circuit)


def test_rdqmr(circuit: Circuit):
    t = Transpiler(circuit)
    t.decompose()
    print("\n\n\nCircuit initial : ")
    print(t.get_circuit())
    t.qubit_mapping_routing(hail_mapping, RandomQMR, TimeOrderer)
    print("\nCircuit final : ")
    print(t.get_circuit())
    print("Mapping :\n\tEntree :", t.get_circuit().in_map, "\n\tSortie :", t.get_circuit().out_map)
    if not ensure_topology(circuit.topo, t.get_circuit()):
        print("\n\tCircuit non compatible avec la topologie")
        return False
    return circuit_equivalence(t.get_circuit(), circuit)