"""Metriques de circuit.

Ces metriques s'appliquent a un circuit **Qiskit**, c'est-a-dire au resultat de
``Circuit.to_qiskit()``.

Preferer l'acces par code (``METRICS_BY_CODE["2q"]``) a l'acces par indice
(``METRICS[0]``) : indexer une liste par entier casse silencieusement des que
l'ordre change.
"""
import qiskit as qk


def count_2(circ: qk.QuantumCircuit) -> int:
    """Nombre de portes a 2 qubits."""
    return sum(1 for inst in circ.data if len(inst.qubits) == 2)


def depth(circ: qk.QuantumCircuit) -> int:
    return int(circ.depth())


def count_gates(circ: qk.QuantumCircuit) -> int:
    return int(sum(circ.count_ops().values()))


def count_swaps(circ: qk.QuantumCircuit) -> int:
    return int(circ.count_ops().get("swap", 0))


def runtime(circ: qk.QuantumCircuit, gate_time):
    """Duree totale, temps de transition negliges.

    Signature differente des autres metriques (argument `gate_time`) : c'est
    pourquoi les appelants utilisent `METRICS[:-1]` pour l'exclure.
    """
    return sum(gate_time[gate] * count for gate, count in circ.count_ops().items())


def evaluate_all(circ: qk.QuantumCircuit) -> dict[str, int]:
    return {
        "2q": count_2(circ),
        "d": depth(circ),
        "c": count_gates(circ),
        "sw": count_swaps(circ),
    }


# `runtime` reste en dernier : plusieurs appelants font `METRICS[:-1]`.
METRICS = [
    {"name": "number of 2-qubit gates", "metric": count_2, "code": "2q"},
    {"name": "circuit depth", "metric": depth, "code": "d"},
    {"name": "total number of gates", "metric": count_gates, "code": "c"},
    {"name": "number of SWAP gates", "metric": count_swaps, "code": "sw"},
    {"name": "total runtime", "metric": runtime, "code": "r"},
]

METRICS_BY_CODE = {m["code"]: m for m in METRICS}
