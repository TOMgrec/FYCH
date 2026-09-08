"""Catalogue des circuits de test, partage par toute la suite.

Remplace l'ancien `tests/circuit_list.py`. Deux differences :

1. **Fabriques et non objets partages.** Chaque entree expose un `build()` qui
   construit un circuit neuf. Un `Circuit` partage entre tests est une source de
   pollution inter-tests (une passe qui mute `op.qubits` en place contaminerait
   tous les tests suivants).
2. **Alea reproductible.** Les circuits aleatoires utilisent un `random.Random`
   local ; l'ancien code seedait le RNG global, donc le contenu des circuits
   dependait de l'ordre d'execution.

Le `code` est l'identifiant pytest du circuit : `pytest -k cx` ne lance que le
circuit "cx", exactement comme `--circuits cx` sur l'ancien runner.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

import networkx as nx
import numpy as np

from src.core.circuit import Circuit
from src.core.gate import CCX, CX, RX, RY, RZ, SWAP, SX, H, S, T, U, X, Y, Z


@dataclass(frozen=True)
class CircuitCase:
    code: str
    name: str
    build: Callable[[], Circuit]

    def __str__(self) -> str:
        return self.code


def _topo(edges) -> nx.Graph:
    g = nx.Graph()
    g.add_edges_from(edges)
    return g


# --- 1 : petit circuit SWAP + CX -------------------------------------------
def _circuit1() -> Circuit:
    c = Circuit(5, _topo([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]))
    c.add_op(SWAP, 3, 0)
    c.add_op(Y, 3)
    c.add_op(H, 2)
    c.add_op(CX, 0, 2)
    return c


# --- 2 : Toffoli + operations diverses --------------------------------------
def _circuit2() -> Circuit:
    c = Circuit(5, _topo([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (1, 3)]))
    c.add_op(CCX, 0, 1, 2)
    c.add_op(H, 3)
    c.add_op(CX, 2, 4)
    c.add_op(SWAP, 1, 4)
    c.add_op(RZ(np.pi / 2), 1)
    return c


# --- 3 : porte U + paires a fusionner ---------------------------------------
def _circuit3() -> Circuit:
    c = Circuit(5, _topo([(0, 1), (1, 2), (2, 3), (3, 4)]))
    c.add_op(U(1.0, 2.0, 3.0), 4)
    c.add_op(H, 3)
    c.add_op(H, 3)
    c.add_op(CX, 2, 0)
    c.add_op(CX, 3, 0)
    c.add_op(SWAP, 1, 4)
    c.add_op(SWAP, 4, 1)
    return c


# --- 4 : circuit large, toutes les portes -----------------------------------
def _circuit4() -> Circuit:
    rng = random.Random(42)
    gates = [H, X, SX, Y, Z, T, CX, SWAP, CCX]
    n = rng.choice(range(4, 10))
    c = Circuit(n, _topo([(i, i + 1) for i in range(n - 1)]))
    for _ in range(20):
        gate = rng.choice(gates)
        c.add_op(gate, *rng.sample(range(n), gate.NQUBITS))
    return c


# --- cx : beaucoup de portes 2 qubits sur un anneau -------------------------
def _circuit_cx() -> Circuit:
    rng = random.Random(43)
    n = 8
    c = Circuit(n, _topo([(i, (i + 1) % n) for i in range(n)]))
    for _ in range(20):
        c.add_op(CX, *rng.sample(range(n), 2))
    return c


# --- qmr : chaine lineaire, cible du mapping/routing ------------------------
def _circuit_qmr() -> Circuit:
    n = 4
    c = Circuit(n, _topo([(i, i + 1) for i in range(n - 1)]))
    c.add_op(CX, 0, 1)
    c.add_op(CX, 1, 2)
    c.add_op(CX, 2, 3)
    c.add_op(CX, 0, 3)
    return c


# --- s1q3 : runs 1 qubit coupes par des CNOT (synthese Pennylane) -----------
def _circuit_synth_1q() -> Circuit:
    c = Circuit(3, _topo([(0, 1), (1, 2), (0, 2)]))
    c.add_op(H, 0)
    c.add_op(RZ(np.pi / 5), 0)
    c.add_op(SX, 0)
    c.add_op(CX, 0, 1)
    c.add_op(T, 1)
    c.add_op(Y, 1)
    c.add_op(RZ(np.pi / 3), 1)
    c.add_op(CX, 1, 2)
    c.add_op(H, 2)
    c.add_op(S, 2)
    c.add_op(CX, 0, 2)
    c.add_op(RY(0.4), 0)
    c.add_op(RZ(-0.7), 0)
    c.add_op(CX, 0, 1)
    c.add_op(RX(0.15), 1)
    c.add_op(T, 1)
    return c


CIRCUIT_CASES: list[CircuitCase] = [
    CircuitCase("c1", "SWAP + CX simple", _circuit1),
    CircuitCase("c2", "Toffoli + operations variees", _circuit2),
    CircuitCase("c3", "Porte U + paires a fusionner", _circuit3),
    CircuitCase("c4", "Circuit large, toutes les portes", _circuit4),
    CircuitCase("cx", "Dense en portes 2 qubits (anneau)", _circuit_cx),
    CircuitCase("qmr", "Chaine lineaire pour mapping/routing", _circuit_qmr),
    CircuitCase("s1q3", "Runs 1q coupes par des CNOT", _circuit_synth_1q),
]

CASES_BY_CODE = {case.code: case for case in CIRCUIT_CASES}


def has_3q_gate(circuit: Circuit) -> bool:
    """Vrai si le circuit contient une porte a 3+ qubits (CCX).

    `ParallelCircuit` ne gere que 1 et 2 qubits : les passes qui passent par la
    representation parallele doivent skipper ces circuits tant qu'ils ne sont pas
    decomposes.
    """
    return any(op.get_gate().NQUBITS > 2 for op in circuit.get_ops())
