#!/usr/bin/env python
"""Benchmark des pipelines de transpilation de bout en bout.

Deux campagnes, sur le meme framework :

  --mode pipelines (defaut)
      Compare les pipelines complets entre eux et a Qiskit opt=3, qui sert de
      reference externe. C'est le chiffre de tete du projet.

  --mode ablation
      Contribution marginale de chaque module : on part du pipeline nu et on
      rajoute une brique a la fois. Repond a "qu'apporte reellement le module X".

Remplace `benchmark_final.py`, `benchmark_topo_aware.py`,
`benchmark_qiskit_comparison.py`, `benchmark_ablation.py` et
`benchmark_zx_global.py` (~5000 lignes qui reimplementaient chacune leur propre
boucle d'execution, leur timeout et leur chargement de circuits).

Usage:
    python -m benchmarks.bench_pipelines                      # pipelines
    python -m benchmarks.bench_pipelines --mode ablation
    python -m benchmarks.bench_pipelines --test --verify
    python -m benchmarks.bench_pipelines --qasm resource/QASMBench/small
"""
from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx

from benchmarks.framework import BenchmarkSuite, qasm_circuits, random_circuits
from src.core.circuit import Circuit
from src.core.gate import CX, RZ, SX, H, T
from src.core.transpiler import Transpiler
from src.utils.mapping import Mapping

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Reference externe
# ---------------------------------------------------------------------------


def qiskit_opt3(circuit: Circuit) -> Circuit:
    """Qiskit `optimization_level=3` sous la meme contrainte de topologie.

    Reference honnete : meme coupling map, meme base de portes que nos pipelines.

    Le `layout` renvoye par Qiskit est reporte dans `in_map` / `out_map`. Sans
    cela le circuit resultant est correct mais `Circuit.equiv` le declare
    NON EQUIVALENT, parce que Qiskit a permute les qubits et que la permutation
    n'est ecrite nulle part dans notre IR. Un benchmark `--verify` signalerait
    alors systematiquement une fausse alerte sur la reference.
    """
    from qiskit import transpile

    coupling = [[u, v] for u, v in circuit.topo.edges()]
    coupling += [[v, u] for u, v in coupling]
    out = transpile(
        circuit.to_qiskit(),
        coupling_map=coupling,
        basis_gates=["cx", "rz", "sx", "x"],
        optimization_level=3,
        seed_transpiler=0,  # sans graine, Qiskit opt=3 n'est pas deterministe
    )
    res = Circuit.from_qiskit(out, circuit.topo)

    layout = getattr(out, "layout", None)
    if layout is not None:
        n = res.nbqubits
        initial = list(layout.initial_index_layout())
        final = list(layout.final_index_layout())
        if len(initial) == n and len(final) == n:
            res.in_map = Mapping(initial)
            res.out_map = Mapping(final).inv()
    return res


# ---------------------------------------------------------------------------
# Campagnes
# ---------------------------------------------------------------------------


def _pipeline(name: str):
    return lambda c: getattr(Transpiler(c), name)().get_circuit()


PIPELINES = {
    "baseline": _pipeline("transpile_baseline"),
    "mapped": lambda c: Transpiler(c).transpile_mapped().get_circuit(),
    "zx_pre": lambda c: Transpiler(c).transpile_mapped(use_zx_pre=True).get_circuit(),
    "topo_aware": _pipeline("transpile_topo_aware"),
    "combined": _pipeline("transpile_combined"),
    "auto": _pipeline("transpile_auto"),
    "qiskit_opt3": qiskit_opt3,
}

# Ablation additive : chaque config ajoute une brique a la precedente.
ABLATION = {
    "A0_decompose": lambda c: Transpiler(c).decompose().swap1().get_circuit(),
    "A1_+fusion": lambda c: Transpiler(c).fusion().decompose().swap1().fusion().get_circuit(),
    "A2_+commute": lambda c: (
        Transpiler(c).fusion().decompose().commute_and_cancel().swap1().fusion().get_circuit()
    ),
    "A3_+routing": lambda c: Transpiler(c).transpile_mapped().get_circuit(),
    "A4_+zx_pre": lambda c: Transpiler(c).transpile_mapped(use_zx_pre=True).get_circuit(),
    "A5_+topo_synth": lambda c: Transpiler(c).transpile_topo_aware().get_circuit(),
    "A6_+teleport": lambda c: Transpiler(c).transpile_combined().get_circuit(),
}


def _add_corpus(suite: BenchmarkSuite, test: bool, qasm_dir: str | None):
    if test:
        suite.add_circuits("6q_lin", random_circuits(n=2, nbqubits=6, ngates=20, seed=1))
        return

    # Trois familles synthetiques, choisies pour couvrir les branches du
    # dispatch de `transpile_auto` (cf. seuils avg_block_cx / nc_ratio).
    suite.add_circuits(
        "clifford_t", random_circuits(n=10, nbqubits=8, ngates=60, topo="lin",
                                      gates=(H, T, CX), seed=11))
    suite.add_circuits(
        "variational", random_circuits(n=10, nbqubits=8, ngates=60, topo="ring",
                                       gates=(H, SX, CX), seed=12))
    suite.add_circuits(
        "cx_dense", random_circuits(n=10, nbqubits=10, ngates=80, topo="lin",
                                    gates=(CX,), seed=13))

    if qasm_dir:
        cases = qasm_circuits(qasm_dir, max_qubits=10, max_gates=300, limit=40)
        if cases:
            suite.add_circuits("qasm", cases)
            print(f"corpus QASM : {len(cases)} circuits retenus depuis {qasm_dir}")
        else:
            print(f"corpus QASM : aucun circuit exploitable dans {qasm_dir}")


def build_suite(mode: str, test: bool, verify: bool, qasm_dir: str | None) -> BenchmarkSuite:
    methods = PIPELINES if mode == "pipelines" else ABLATION
    suite = BenchmarkSuite(f"pipelines_{mode}", verify=verify)
    for name, fn in methods.items():
        suite.add_method(name, fn)
    _add_corpus(suite, test, qasm_dir)
    return suite


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["pipelines", "ablation"], default="pipelines")
    p.add_argument("--test", action="store_true", help="campagne courte (2 circuits)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--verify", action="store_true",
                   help="verifie topologie + equivalence (couteux : operateur 2^n)")
    p.add_argument("--qasm", default=None,
                   help="dossier de circuits .qasm a ajouter au corpus "
                        "(ex: resource/QASMBench/small)")
    args = p.parse_args()

    build_suite(args.mode, args.test, args.verify, args.qasm).run(
        n_workers=args.workers, timeout=args.timeout
    )


if __name__ == "__main__":
    main()
