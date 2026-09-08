#!/usr/bin/env python
"""Benchmark mapping x routing — la matrice que l'equipe relançait a la main.

Croise les 3 strategies de placement initial avec les 3 routeurs :

    mapping  : identite | HAIL (isomorphisme de sous-graphe) | dist (recuit simule)
    routeur  : SimpleQMR (plus court chemin) | HailQMR | NextKQMR (recherche a K coups)

C'est le chiffre central de la contribution "remapping" du projet : combien de
SWAP chaque combinaison insere, et a quel cout en temps.

Le code de lancement de ces campagnes n'avait jamais ete versionne (seules les
sorties subsistent dans `results/NextKQMR*`, `results/Recurse_*`). Il l'est ici,
avec des graines fixes : deux executions donnent le meme corpus.

Usage:
    python -m benchmarks.bench_mapping_routing            # campagne complete
    python -m benchmarks.bench_mapping_routing --test     # version courte
    python -m benchmarks.bench_mapping_routing --workers 8
"""
from __future__ import annotations

import argparse

from benchmarks.framework import BenchmarkSuite, random_circuits
from src.core.circuit import Circuit
from src.core.transpiler import Transpiler
from src.remapping.hail import HailQMR, dist_mapping, hail_mapping
from src.remapping.swap import NextKQMR, SimpleQMR, TimeOrderer
from src.utils.mapping import Mapping

# --- axe 1 : placement initial ---------------------------------------------
MAPPERS = {
    "identity": lambda circ: Mapping(n=circ.nbqubits),
    "hail": hail_mapping,
    # graine fixe : `dist_mapping` fait du recuit simule, sans rng explicite
    # deux runs du meme benchmark ne seraient pas comparables.
    "dist": lambda circ: dist_mapping(circ, rng=__import__("random").Random(0)),
}

# --- axe 2 : routeur --------------------------------------------------------
ROUTERS = {
    "simple": SimpleQMR,
    "hail": HailQMR,
    "nextk": NextKQMR,
}


def make_method(mapper_name: str, router_name: str):
    mapper, router = MAPPERS[mapper_name], ROUTERS[router_name]

    def method(circuit: Circuit) -> Circuit:
        t = Transpiler(circuit).decompose()
        t.qubit_mapping_routing(mapper, router, TimeOrderer)
        return t.get_circuit()

    return method


def build_suite(test: bool = False, verify: bool = False) -> BenchmarkSuite:
    suite = BenchmarkSuite("mapping_routing", verify=verify)

    for mapper in MAPPERS:
        for router in ROUTERS:
            suite.add_method(f"{mapper}+{router}", make_method(mapper, router))

    if test:
        suite.add_circuits("6q_lin", random_circuits(n=2, nbqubits=6, ngates=20, topo="lin", seed=1))
        return suite

    # Trois regimes : la topologie lineaire est le pire cas pour le routing,
    # l'anneau et l'anneau+raccourcis relachent progressivement la contrainte.
    suite.add_circuits("8q_lin", random_circuits(n=15, nbqubits=8, ngates=40, topo="lin", seed=1))
    suite.add_circuits("8q_ring", random_circuits(n=15, nbqubits=8, ngates=40, topo="ring", seed=2))
    suite.add_circuits("12q_lin", random_circuits(n=15, nbqubits=12, ngates=80, topo="lin", seed=3))
    suite.add_circuits("12q_ring3", random_circuits(n=15, nbqubits=12, ngates=80, topo="ring3", seed=4))
    return suite


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test", action="store_true", help="campagne courte (2 circuits)")
    p.add_argument("--workers", type=int, default=1, help="processus en parallele")
    p.add_argument("--timeout", type=float, default=300.0, help="secondes par tache")
    p.add_argument("--verify", action="store_true",
                   help="verifie topologie + equivalence (couteux : operateur 2^n)")
    args = p.parse_args()

    build_suite(test=args.test, verify=args.verify).run(
        n_workers=args.workers, timeout=args.timeout
    )


if __name__ == "__main__":
    main()
