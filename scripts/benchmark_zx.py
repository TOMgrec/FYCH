"""Benchmark for ZX optimization passes.

Generates random circuits of varying profiles (Clifford-heavy, T-gate-dense,
variational) and measures gate_count, two_qubit_count, and compilation time
for each pipeline variant.

Usage:
    python -m scripts.benchmark_zx              # default config
    python -m scripts.benchmark_zx --n-circuits 20 --n-qubits 10
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, pstdev
from typing import Callable, Dict, List, Tuple

import networkx as nx
from qiskit import QuantumCircuit

# ---- project imports ----
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qiskit import transpile as qiskit_transpile
from src.core.circuit import Circuit
from src.core.topology import set_nighthawk
from src.core.transpiler_avec_zx import Transpiler
from src.ZX.pass_zx_core import QISKIT_BASIS
from src.ZX.pass_zx_v1_1 import ZXGlobalPass, DEFAULT_PRE_CONFIG, DEFAULT_POST_CONFIG
from src.utils.metrics_v2 import count_2, count_gates, count_swaps, depth

# IBM_GATESET as understood by Circuit.from_qiskit
_PROJECT_BASIS = ["rz", "sx", "cx", "x"]


# ---------------------------------------------------------------------------
# Circuit generators
# ---------------------------------------------------------------------------

def _make_clifford_circuit(n_qubits: int, n_ops: int, seed: int) -> QuantumCircuit:
    """Clifford-heavy circuit: H, S, CX only."""
    rng = random.Random(seed)
    qc = QuantumCircuit(n_qubits)
    for _ in range(n_ops):
        r = rng.random()
        if r < 0.3:
            qc.h(rng.randrange(n_qubits))
        elif r < 0.5:
            qc.s(rng.randrange(n_qubits))
        elif r < 0.7:
            qc.x(rng.randrange(n_qubits))
        else:
            q1, q2 = rng.sample(range(n_qubits), 2)
            qc.cx(q1, q2)
    return qc


def _make_t_dense_circuit(n_qubits: int, n_ops: int, seed: int) -> QuantumCircuit:
    """T-gate-dense circuit: lots of T, Tdg, Rz(pi/4), plus CX."""
    rng = random.Random(seed)
    qc = QuantumCircuit(n_qubits)
    for _ in range(n_ops):
        r = rng.random()
        if r < 0.25:
            qc.t(rng.randrange(n_qubits))
        elif r < 0.40:
            qc.tdg(rng.randrange(n_qubits))
        elif r < 0.55:
            qc.rz(rng.choice([math.pi / 4, 3 * math.pi / 4, math.pi / 8]), rng.randrange(n_qubits))
        elif r < 0.70:
            qc.h(rng.randrange(n_qubits))
        else:
            q1, q2 = rng.sample(range(n_qubits), 2)
            qc.cx(q1, q2)
    return qc


def _make_variational_circuit(n_qubits: int, n_layers: int, seed: int) -> QuantumCircuit:
    """QAOA-like variational circuit: alternating Rz + H layers and CX entanglement.

    Uses only {rz, h, cx} to stay within the project's supported gate set
    (Circuit.from_qiskit does not support rx/ry).
    """
    rng = random.Random(seed)
    qc = QuantumCircuit(n_qubits)
    for _ in range(n_layers):
        for q in range(n_qubits):
            qc.rz(rng.uniform(0, 2 * math.pi), q)
        for q in range(n_qubits - 1):
            qc.cx(q, q + 1)
        for q in range(n_qubits):
            qc.h(q)
            qc.rz(rng.uniform(0, 2 * math.pi), q)
            qc.h(q)
    return qc


def _make_variational_circuit_scaled(n_qubits: int, n_ops: int, seed: int) -> QuantumCircuit:
    """Wrapper that converts n_ops to a reasonable layer count for variational circuits."""
    # Each layer has ~3*n_qubits gates; scale down to avoid hitting Python's recursion limit
    n_layers = max(2, n_ops // (3 * max(n_qubits, 1)))
    return _make_variational_circuit(n_qubits, n_layers, seed)


CIRCUIT_PROFILES: Dict[str, Callable[[int, int, int], QuantumCircuit]] = {
    "clifford": _make_clifford_circuit,
    "t_dense": _make_t_dense_circuit,
    "variational": _make_variational_circuit_scaled,
}


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------

PipelineFunc = Callable[[Circuit, ZXGlobalPass], Circuit]

def _pipeline_baseline(circ: Circuit, zx_pass: ZXGlobalPass) -> Circuit:
    return Transpiler(circ).transpile_baseline().get_circuit()

def _pipeline_zx_pre(circ: Circuit, zx_pass: ZXGlobalPass) -> Circuit:
    return Transpiler(circ).transpile_zx_pre(zx_pass).get_circuit()

def _pipeline_zx_global_naive(circ: Circuit, zx_pass: ZXGlobalPass) -> Circuit:
    return Transpiler(circ).transpile_zx_global_naive(zx_pass).get_circuit()

def _pipeline_zx_pre_teleport(circ: Circuit, zx_pass: ZXGlobalPass) -> Circuit:
    return Transpiler(circ).transpile_zx_pre(zx_pass, use_teleport=True).get_circuit()

def _pipeline_baseline_teleport(circ: Circuit, zx_pass: ZXGlobalPass) -> Circuit:
    # A2: teleport as systematic post-routing pass
    return Transpiler(circ).transpile_baseline_teleport(zx_pass).get_circuit()

def _pipeline_zx_pre_teleport_a2(circ: Circuit, zx_pass: ZXGlobalPass) -> Circuit:
    # A2: always-on teleport pipeline
    return Transpiler(circ).transpile_zx_pre_teleport(zx_pass).get_circuit()

def _pipeline_zx_global_iterative(circ: Circuit, zx_pass: ZXGlobalPass) -> Circuit:
    # A3: iterative full_reduce → extract → full_reduce
    return Transpiler(circ).zx_optimize_global_iterative(zx_pass).decompose().swap1().fusion().get_circuit()

def _pipeline_zx_pre_adaptive(circ: Circuit, zx_pass: ZXGlobalPass) -> Circuit:
    # A1: adaptive simplification via use_adaptive=True config
    from dataclasses import replace
    from src.ZX.pass_zx_v1_1 import DEFAULT_PRE_CONFIG, ZXGlobalPass as _Pass
    adaptive_config = replace(DEFAULT_PRE_CONFIG, use_adaptive=True)
    adaptive_pass = _Pass(pre_config=adaptive_config, post_config=zx_pass.post_config, quiet=True)
    return Transpiler(circ).transpile_zx_pre(adaptive_pass).get_circuit()

def _pipeline_zx_pre_pbo(circ: Circuit, zx_pass: ZXGlobalPass) -> Circuit:
    # A10: ZX pre-routing + phase_block_optimize on Clifford+T windows
    from dataclasses import replace
    from src.ZX.pass_zx_v1_1 import DEFAULT_PRE_CONFIG, ZXGlobalPass as _Pass
    pbo_config = replace(DEFAULT_PRE_CONFIG, use_phase_block=True)
    pbo_pass = _Pass(pre_config=pbo_config, post_config=zx_pass.post_config, quiet=True)
    return Transpiler(circ).transpile_zx_pre(pbo_pass).get_circuit()


PIPELINES: Dict[str, PipelineFunc] = {
    "baseline": _pipeline_baseline,
    "baseline+teleport": _pipeline_baseline_teleport,
    "zx_pre": _pipeline_zx_pre,
    "zx_pre_adaptive": _pipeline_zx_pre_adaptive,
    "zx_pre+teleport": _pipeline_zx_pre_teleport_a2,
    "zx_pre_pbo": _pipeline_zx_pre_pbo,
    "zx_global_naive": _pipeline_zx_global_naive,
    "zx_global_iterative": _pipeline_zx_global_iterative,
}


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

@dataclass
class BenchResult:
    pipeline: str
    profile: str
    gate_count: List[float] = field(default_factory=list)
    two_q_count: List[float] = field(default_factory=list)
    time_s: List[float] = field(default_factory=list)


def _topology(n_qubits: int) -> nx.Graph:
    topo = set_nighthawk()
    nodes = sorted(topo.nodes())[:n_qubits]
    return nx.convert_node_labels_to_integers(topo.subgraph(nodes).copy())


def run_benchmark(
    *,
    n_circuits: int = 6,
    n_qubits: int = 6,
    n_ops: int = 40,
    profiles: List[str] | None = None,
    pipelines: List[str] | None = None,
) -> Dict[Tuple[str, str], BenchResult]:
    """Run benchmark, return {(pipeline, profile): BenchResult}."""
    profiles = profiles or list(CIRCUIT_PROFILES.keys())
    pipelines = pipelines or list(PIPELINES.keys())
    topo = _topology(n_qubits)
    zx_pass = ZXGlobalPass(pre_config=DEFAULT_PRE_CONFIG, post_config=DEFAULT_POST_CONFIG, quiet=True)

    results: Dict[Tuple[str, str], BenchResult] = {}
    for p in pipelines:
        for prof in profiles:
            results[(p, prof)] = BenchResult(pipeline=p, profile=prof)

    total = n_circuits * len(profiles)
    done = 0

    for prof in profiles:
        gen = CIRCUIT_PROFILES[prof]
        for i in range(n_circuits):
            qc = gen(n_qubits, n_ops, seed=42 + i)
            # Transpile to the project's supported gate set before conversion
            qc = qiskit_transpile(qc, basis_gates=_PROJECT_BASIS, optimization_level=1)
            circ = Circuit.from_qiskit(qc, topo)

            for pname in pipelines:
                func = PIPELINES[pname]
                t0 = time.perf_counter()
                try:
                    out = func(circ, zx_pass)
                    out_qc = out.to_qiskit()
                    elapsed = time.perf_counter() - t0
                    results[(pname, prof)].gate_count.append(count_gates(out_qc))
                    results[(pname, prof)].two_q_count.append(count_2(out_qc))
                    results[(pname, prof)].time_s.append(elapsed)
                except Exception as e:
                    elapsed = time.perf_counter() - t0
                    print(f"  ERROR [{pname}/{prof}/seed={42+i}]: {e}")
                    results[(pname, prof)].time_s.append(elapsed)

            done += 1
            print(f"[{done}/{total}] {prof} seed={42+i} done")

    return results


def print_results(results: Dict[Tuple[str, str], BenchResult]) -> None:
    profiles = sorted({k[1] for k in results})
    pipelines = sorted({k[0] for k in results})

    for prof in profiles:
        print(f"\n{'='*60}")
        print(f"  Profile: {prof}")
        print(f"{'='*60}")
        print(f"{'Pipeline':<22} {'gates':>10} {'2q':>10} {'time(s)':>10}")
        print("-" * 54)
        for pname in pipelines:
            r = results.get((pname, prof))
            if not r or not r.gate_count:
                print(f"{pname:<22} {'N/A':>10} {'N/A':>10} {'N/A':>10}")
                continue
            g_mean = mean(r.gate_count)
            q_mean = mean(r.two_q_count)
            t_mean = mean(r.time_s)
            g_std = pstdev(r.gate_count) if len(r.gate_count) > 1 else 0
            q_std = pstdev(r.two_q_count) if len(r.two_q_count) > 1 else 0
            print(f"{pname:<22} {g_mean:>7.1f}+/-{g_std:<4.1f} {q_mean:>5.1f}+/-{q_std:<4.1f} {t_mean:>8.3f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ZX benchmark")
    parser.add_argument("--n-circuits", type=int, default=6)
    parser.add_argument("--n-qubits", type=int, default=6)
    parser.add_argument("--n-ops", type=int, default=40)
    parser.add_argument("--profiles", nargs="*", default=None)
    parser.add_argument("--pipelines", nargs="*", default=None)
    args = parser.parse_args()

    results = run_benchmark(
        n_circuits=args.n_circuits,
        n_qubits=args.n_qubits,
        n_ops=args.n_ops,
        profiles=args.profiles,
        pipelines=args.pipelines,
    )
    print_results(results)


if __name__ == "__main__":
    main()
