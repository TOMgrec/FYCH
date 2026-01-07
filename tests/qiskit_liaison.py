from src.core.circuit import Circuit

def verify_qiskit_to_circuit_conversion(circuit: Circuit) -> bool:
    print(circuit)
    qcq = circuit.toQiskit()
    circ = Circuit.from_qiskit(qcq, circuit.topo)
    print(circ)
    return circuit == circ
    