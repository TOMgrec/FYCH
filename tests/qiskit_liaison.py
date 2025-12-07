from src.core.Circuit import Circuit

def verify_qiskit_to_circuit_conversion(circuit: Circuit) -> bool:
    print(circuit)
    qcq = circuit.toQiskit()
    circ = Circuit.fromQiskit(qcq, circuit.topo)
    print(circ)
    return circuit == circ
    