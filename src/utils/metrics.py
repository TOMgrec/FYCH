import qiskit as qk


# ces métriques ne s'appliquent qu'à un circuit passé par to_qiskit().


def count_2(circ):
    return sum(1 for _, qargs, _ in circ.data if len(qargs) == 2)

def depth(circ):
    return circ.depth()

def count_gates(circ):
    return sum(circ.count_ops().values())

# pour le runtime, on néglige les temps de transition (qu'on pourrait ajouter par ailleurs, je ne sais pas combien de temps ça prend)
def runtime(circ, gate_time):
    return sum(gate_time[gate] * count for gate, count in circ.count_ops().items())


METRICS = [
    {"name" : "number of 2-qubit gates", "metric" : count_2, "code" : "2q"},
    {"name" : "circuit depth", "metric" : depth, "code" : "d"},
    {"name" : "total number of gates", "metric" : count_gates, "code" : "c"},
    {"name" : "total runtime", "metric" : runtime, "code" : "r"}
]