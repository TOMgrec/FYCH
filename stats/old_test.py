from curses.ascii import SI
from datetime import date
from typing import Callable
from src.core.parallel_circuit import NaifLayerOrderer
from src.remapping.swap import NextKQMR, SimpleQMR, TimeOrderer
from src.core.circuit import Circuit
from src.core.transpiler import Transpiler
from src.remapping.hail import HailQMR, hail_mapping, Mapping

from src.utils.metrics import METRICS

import networkx as nx

from src.core.gate import *

import random as rd


def gen_topo_lin(nbqubits: int) -> nx.Graph:
    """Generate a linear topology graph"""
    topo_lin = nx.Graph()
    topo_lin.add_edges_from([(i, i+1) for i in range(nbqubits-1)])   # topologie linéaire
    return topo_lin

def gen_topo_ring(nbqubits: int) -> nx.Graph:
    """Generate a ring topology graph"""
    topo_circ = nx.Graph()
    topo_circ.add_edges_from([(i, (i+1) % nbqubits) for i in range(nbqubits-1)])   # topologie circulaire
    return topo_circ

def gen_topo_ring_and3s(nbqubits: int) -> nx.Graph:
    """Generate a ring topology graph"""
    topo_ring = nx.Graph()
    topo_ring.add_edges_from([(i, (i+1) % nbqubits) for i in range(nbqubits-1)])   # topologie circulaire
    topo_ring.add_edges_from([(i, (i+3) % nbqubits) for i in range(0, nbqubits-1, 3)])   # topologie circulaire avec 3 qubit en plus pour les 3s
    return topo_ring


def generate_circuit(nbqubits: int, ngates: int, gates = [H, Z, SX, CX], topo_gen: Callable[[int], nx.Graph] = gen_topo_lin, seed = None):
    if seed:
        rd.seed(seed)
    nbqubits = nbqubits

    circuit = Circuit(nbqubits, topo_gen(nbqubits))

    for _ in range(ngates):
        gate = rd.choice(gates)
        k = gate.NQUBITS
        qubits = tuple(rd.sample(range(nbqubits), k))
        circuit.add_op(gate, *qubits)

    return circuit

rd.seed(42)

### PARAMETRES ###

N = 100

NAME = "simple"

nq = 10
ng = 50

topo = "lin"

CIRCUITS = [
    {
        "code": f"{i}",
        "circuit": generate_circuit(nq, ng, gates=[CX], topo_gen=gen_topo_lin),
        "name": f"Test circuit {i}"
    }
    for i in range(N)
]

##################


N = len(CIRCUITS)


# Crée un fichier de log
with open(f"stats/FYCH/{NAME}_q{nq}_g{ng}_N{N}_{topo}({date.today().strftime('%Y-%m-%d_%H-%M')}).log", "w") as log_file:

    before = {}
    after = {}

    for i,circuit in enumerate(CIRCUITS):

        c_code = circuit["code"]
        c_circuit: Circuit = circuit["circuit"]

        print(f"### {i}. Transpilation de {circuit["name"]} : ###\n")


        ### Transpilation ###
        transpile = Transpiler(c_circuit)
        transpile.qubit_mapping_routing(hail_mapping, NextKQMR, NaifLayerOrderer)
        #####################


        before[c_code] = {}
        after[c_code] = {}
        for m in METRICS[:-1]:
            before[c_code][m["name"]] = m["metric"](c_circuit.to_qiskit())
            after[c_code][m["name"]] = m["metric"](transpile.circuit.to_qiskit())

        # Enregistre le résultat dans le fichier de log
        log_file.write(f"### {i}. Transpilation de {circuit['name']} : ###\n")

        log_file.write("\n\nCircuit initial : \n\n")
        log_file.write(str(circuit["circuit"]))

        log_file.write("\n\nMétriques avant la transpilation : \n\n")
        for metric_name, res in before[c_code].items():
            log_file.write(f"- {metric_name} : {res}\n")

        log_file.write("\n\nCircuit après transpilation : \n\n")
        log_file.write(str(transpile.circuit))

        log_file.write("\n\nMétriques après la transpilation : \n\n")
        for metric_name, res in after[c_code].items():
            log_file.write(f"- {metric_name} : {res}\n")

        log_file.write("\n\n\n")

    mean_before = {m['name']:0 for m in METRICS[:-1]}
    mean_after = {m['name']:0 for m in METRICS[:-1]}

    for circuit in CIRCUITS:
        c_code = circuit["code"]
        for m in METRICS[:-1]:
            mean_before[m["name"]] += before[c_code][m["name"]] / N
            mean_after[m["name"]] += after[c_code][m["name"]] / N
    
    log_file.write("\n\n\n### BILAN FINAL ###\n\n")

    log_file.write("\n\nMétriques moyennes avant la transpilation : \n\n")
    for metric_name, res in mean_before.items():
        log_file.write(f"- {metric_name} : {res}\n")

    log_file.write("\n\nMétriques moyennes après la transpilation : \n\n")
    for metric_name, res in mean_after.items():
        log_file.write(f"- {metric_name} : {res}\n")
