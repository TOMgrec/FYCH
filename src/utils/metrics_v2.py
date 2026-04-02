import qiskit as qk


# These metrics apply to a circuit already converted with ``to_qiskit()``.


def count_2(circ: qk.QuantumCircuit) -> int:
    return sum(1 for _, qargs, _ in circ.data if len(qargs) == 2)



def depth(circ: qk.QuantumCircuit) -> int:
    return int(circ.depth())



def count_gates(circ: qk.QuantumCircuit) -> int:
    return int(sum(circ.count_ops().values()))



def count_swaps(circ: qk.QuantumCircuit) -> int:
    return int(circ.count_ops().get("swap", 0))


# For runtime, transition times are neglected.
def runtime(circ: qk.QuantumCircuit, gate_time):
    return sum(gate_time[gate] * count for gate, count in circ.count_ops().items())



def evaluate_all(circ: qk.QuantumCircuit) -> dict[str, int]:
    return {
        "2q": count_2(circ),
        "d": depth(circ),
        "c": count_gates(circ),
        "sw": count_swaps(circ),
    }


METRICS = [
    {"name": "number of 2-qubit gates", "metric": count_2, "code": "2q"},
    {"name": "circuit depth", "metric": depth, "code": "d"},
    {"name": "total number of gates", "metric": count_gates, "code": "c"},
    {"name": "number of SWAP gates", "metric": count_swaps, "code": "sw"},
    {"name": "total runtime", "metric": runtime, "code": "r"},
]
