"""Benchmark for ZX optimization passes.

Generates random circuits of varying profiles (Clifford-heavy, T-gate-dense,
variational) and measures gate_count, two_qubit_count, and compilation time
for each pipeline variant.

Usage:
    python -m scripts.benchmark_zx              # default config
    python -m scripts.benchmark_zx --n-circuits 20 --n-qubits 10
    python -m scripts.benchmark_zx --fraction 0.5   # run 50% of circuits
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median, pstdev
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
# CSV paths and field definitions
# ---------------------------------------------------------------------------

CSV_RESULTS_PATH = Path("results") / "benchmark_results.csv"
CSV_SUMMARY_PATH = Path("results") / "benchmark_summary.csv"

RESULTS_FIELDS = [
    "timestamp", "circuit_name", "n_qubits", "circuit_type", "pipeline",
    "gate_count_before", "gate_count_after",
    "two_qubit_before", "two_qubit_after",
    "swap_count_before", "swap_count_after",
    "rz_count_before", "rz_count_after",
    "reduction_ratio", "compile_time_s",
    "success", "error_message",
]

SUMMARY_FIELDS = [
    "timestamp", "pipeline", "group", "n_circuits",
    "avg_gate_count_before", "avg_gate_count_after",
    "avg_two_qubit_before", "avg_two_qubit_after",
    "avg_swap_count_before", "avg_swap_count_after",
    "avg_rz_count_before", "avg_rz_count_after",
    "avg_reduction_ratio", "avg_compile_time_s",
    "success_rate",
]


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
# Metrics helpers
# ---------------------------------------------------------------------------

def _count_rz_nonclifford(qc: QuantumCircuit) -> int:
    """Count Rz gates with non-Clifford angle (θ not a multiple of π/2)."""
    half_pi = math.pi / 2
    eps = 1e-9
    count = 0
    for inst in qc.data:
        if inst.operation.name == "rz":
            theta = inst.operation.params[0] % (2 * math.pi)
            # Clifford angles: 0, π/2, π, 3π/2 (and their 2π equivalents)
            remainder = theta % half_pi
            if remainder > eps and half_pi - remainder > eps:
                count += 1
    return count


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

def _ensure_csv(path: Path, fields: list[str]) -> None:
    """Create the CSV with header if file doesn't exist or is empty."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()


def _append_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        for row in rows:
            w.writerow(row)


def save_results_csv(records: list[dict], path: Path = CSV_RESULTS_PATH) -> None:
    """Append per-circuit benchmark records to the results CSV (append mode)."""
    _ensure_csv(path, RESULTS_FIELDS)
    _append_rows(path, RESULTS_FIELDS, records)


def save_summary_csv(records: list[dict], path: Path = CSV_SUMMARY_PATH) -> None:
    """Compute summary groups from records and append to the summary CSV (append mode)."""
    if not records:
        return
    timestamp = records[0]["timestamp"]
    summary_rows = _compute_summary_rows(records, timestamp)
    _ensure_csv(path, SUMMARY_FIELDS)
    _append_rows(path, SUMMARY_FIELDS, summary_rows)


def load_results(path: Path = CSV_RESULTS_PATH) -> list[dict]:
    """Load benchmark results from CSV. Returns list of row dicts."""
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _group_stats(
    group_records: list[dict],
    timestamp: str,
    pipeline: str,
    group_name: str,
) -> dict | None:
    """Compute summary stats for one (group × pipeline) pair."""
    pipe_recs = [r for r in group_records if r["pipeline"] == pipeline]
    n = len(pipe_recs)
    if n == 0:
        return None

    successes = [r for r in pipe_recs if str(r["success"]) == "True"]

    def _avg(key: str, recs: list[dict] = successes) -> float:
        vals = [float(r[key]) for r in recs if r.get(key) not in (None, "")]
        return round(mean(vals), 4) if vals else 0.0

    return {
        "timestamp": timestamp,
        "pipeline": pipeline,
        "group": group_name,
        "n_circuits": n,
        "avg_gate_count_before": _avg("gate_count_before"),
        "avg_gate_count_after": _avg("gate_count_after"),
        "avg_two_qubit_before": _avg("two_qubit_before"),
        "avg_two_qubit_after": _avg("two_qubit_after"),
        "avg_swap_count_before": _avg("swap_count_before"),
        "avg_swap_count_after": _avg("swap_count_after"),
        "avg_rz_count_before": _avg("rz_count_before"),
        "avg_rz_count_after": _avg("rz_count_after"),
        "avg_reduction_ratio": _avg("reduction_ratio"),
        "avg_compile_time_s": _avg("compile_time_s", pipe_recs),
        "success_rate": round(len(successes) / n, 4),
    }


def _compute_summary_rows(records: list[dict], timestamp: str) -> list[dict]:
    """Compute all group × pipeline summary rows from a list of record dicts."""
    pipelines = sorted({r["pipeline"] for r in records})
    successful = [r for r in records if str(r["success"]) == "True"]

    def _med(key: str) -> float:
        vals = [float(r[key]) for r in successful if r.get(key) not in (None, "")]
        return median(vals) if vals else 0.0

    med_rz = _med("rz_count_before")
    med_2q = _med("two_qubit_before")
    med_qubits = _med("n_qubits")

    # Fixed groups + one group per circuit_type present in this run
    groups: list[tuple[str, Callable[[dict], bool]]] = [
        ("all",            lambda r: True),
        ("phase_rich",     lambda r: float(r.get("rz_count_before") or 0) > med_rz),
        ("two_qubit_rich", lambda r: float(r.get("two_qubit_before") or 0) > med_2q),
        ("large",          lambda r: float(r.get("n_qubits") or 0) > med_qubits),
        ("small",          lambda r: float(r.get("n_qubits") or 0) <= med_qubits),
    ]
    for ct in sorted({r["circuit_type"] for r in records}):
        groups.append((f"type:{ct}", lambda r, _ct=ct: r["circuit_type"] == _ct))

    rows = []
    for group_name, fn in groups:
        group_recs = [r for r in records if fn(r)]
        for pname in pipelines:
            row = _group_stats(group_recs, timestamp, pname, group_name)
            if row:
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Benchmark runners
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
    fraction: float = 1.0,
) -> Dict[Tuple[str, str], BenchResult]:
    """Run benchmark, return {(pipeline, profile): BenchResult}.

    Args:
        fraction: fraction of n_circuits to actually run (0 < fraction <= 1).
                  E.g. fraction=0.1 with n_circuits=100 runs 10 circuits.
    """
    profiles = profiles or list(CIRCUIT_PROFILES.keys())
    pipelines = pipelines or list(PIPELINES.keys())
    actual_n = max(1, round(n_circuits * fraction))
    topo = _topology(n_qubits)
    zx_pass = ZXGlobalPass(pre_config=DEFAULT_PRE_CONFIG, post_config=DEFAULT_POST_CONFIG, quiet=True)

    results: Dict[Tuple[str, str], BenchResult] = {}
    for p in pipelines:
        for prof in profiles:
            results[(p, prof)] = BenchResult(pipeline=p, profile=prof)

    total = actual_n * len(profiles)
    done = 0

    for prof in profiles:
        gen = CIRCUIT_PROFILES[prof]
        for i in range(actual_n):
            qc = gen(n_qubits, n_ops, seed=42 + i)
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


def run_benchmark_csv(
    *,
    n_circuits: int = 6,
    n_qubits: int = 6,
    n_ops: int = 40,
    profiles: List[str] | None = None,
    pipelines: List[str] | None = None,
    fraction: float = 1.0,
    results_path: Path = CSV_RESULTS_PATH,
    summary_path: Path = CSV_SUMMARY_PATH,
) -> Dict[Tuple[str, str], BenchResult]:
    """Run benchmark, save per-circuit records + summary to CSV, return BenchResult dict.

    Saves two CSV files:
      - results_path (default: results/benchmark_results.csv): one row per circuit × pipeline
      - summary_path (default: results/benchmark_summary.csv): aggregated stats per group × pipeline

    Args:
        fraction: fraction of n_circuits to run (0 < fraction <= 1).
    """
    profiles = profiles or list(CIRCUIT_PROFILES.keys())
    pipelines = pipelines or list(PIPELINES.keys())
    actual_n = max(1, round(n_circuits * fraction))
    topo = _topology(n_qubits)
    zx_pass = ZXGlobalPass(pre_config=DEFAULT_PRE_CONFIG, post_config=DEFAULT_POST_CONFIG, quiet=True)
    timestamp = datetime.now(timezone.utc).isoformat()

    # Large circuits (from data_folder) need more recursion depth for deepcopy in Transpiler.__init__
    sys.setrecursionlimit(100_000)

    agg: Dict[Tuple[str, str], BenchResult] = {}
    for p in pipelines:
        for prof in profiles:
            agg[(p, prof)] = BenchResult(pipeline=p, profile=prof)

    all_records: list[dict] = []
    total = actual_n * len(profiles)
    done = 0

    for prof in profiles:
        gen = CIRCUIT_PROFILES[prof]
        for i in range(actual_n):
            seed = 42 + i
            # Generate original circuit to capture T-gate count before IBM decomposition
            qc_orig = gen(n_qubits, n_ops, seed=seed)
            rz_before = _count_rz_nonclifford(qc_orig)

            # Transpile to project basis and build internal Circuit
            qc = qiskit_transpile(qc_orig, basis_gates=_PROJECT_BASIS, optimization_level=1)
            gate_before = count_gates(qc)
            two_q_before = count_2(qc)
            swap_before = count_swaps(qc)
            circ = Circuit.from_qiskit(qc, topo)
            circuit_name = f"{prof}_seed{seed}"

            for pname in pipelines:
                func = PIPELINES[pname]
                t0 = time.perf_counter()
                try:
                    out = func(circ, zx_pass)
                    out_qc = out.to_qiskit()
                    elapsed = time.perf_counter() - t0
                    gate_after = count_gates(out_qc)
                    two_q_after = count_2(out_qc)
                    swap_after = count_swaps(out_qc)
                    rz_after = _count_rz_nonclifford(out_qc)
                    reduction = round(gate_after / gate_before, 4) if gate_before > 0 else 1.0

                    agg[(pname, prof)].gate_count.append(gate_after)
                    agg[(pname, prof)].two_q_count.append(two_q_after)
                    agg[(pname, prof)].time_s.append(elapsed)

                    all_records.append({
                        "timestamp": timestamp,
                        "circuit_name": circuit_name,
                        "n_qubits": n_qubits,
                        "circuit_type": prof,
                        "pipeline": pname,
                        "gate_count_before": gate_before,
                        "gate_count_after": gate_after,
                        "two_qubit_before": two_q_before,
                        "two_qubit_after": two_q_after,
                        "swap_count_before": swap_before,
                        "swap_count_after": swap_after,
                        "rz_count_before": rz_before,
                        "rz_count_after": rz_after,
                        "reduction_ratio": reduction,
                        "compile_time_s": round(elapsed, 6),
                        "success": True,
                        "error_message": "",
                    })

                except Exception as e:
                    elapsed = time.perf_counter() - t0
                    print(f"  ERROR [{pname}/{prof}/seed={seed}]: {e}")
                    agg[(pname, prof)].time_s.append(elapsed)

                    all_records.append({
                        "timestamp": timestamp,
                        "circuit_name": circuit_name,
                        "n_qubits": n_qubits,
                        "circuit_type": prof,
                        "pipeline": pname,
                        "gate_count_before": gate_before,
                        "gate_count_after": 0,
                        "two_qubit_before": two_q_before,
                        "two_qubit_after": 0,
                        "swap_count_before": swap_before,
                        "swap_count_after": 0,
                        "rz_count_before": rz_before,
                        "rz_count_after": 0,
                        "reduction_ratio": 1.0,
                        "compile_time_s": round(elapsed, 6),
                        "success": False,
                        "error_message": str(e),
                    })

            done += 1
            print(f"[{done}/{total}] {prof} seed={seed} done")

    save_results_csv(all_records, results_path)
    save_summary_csv(all_records, summary_path)
    print(f"\nResults  -> {results_path}")
    print(f"Summary  -> {summary_path}")

    return agg


# ---------------------------------------------------------------------------
# Print helper
# ---------------------------------------------------------------------------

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
    parser.add_argument(
        "--fraction", type=float, default=1.0,
        help="Fraction of circuits to run (0 < fraction <= 1). E.g. 0.1 runs 10%% of n-circuits.",
    )
    parser.add_argument(
        "--results-path", type=Path, default=CSV_RESULTS_PATH,
        help="Path for the per-circuit CSV output.",
    )
    parser.add_argument(
        "--summary-path", type=Path, default=CSV_SUMMARY_PATH,
        help="Path for the summary CSV output.",
    )
    args = parser.parse_args()

    results = run_benchmark_csv(
        n_circuits=args.n_circuits,
        n_qubits=args.n_qubits,
        n_ops=args.n_ops,
        profiles=args.profiles,
        pipelines=args.pipelines,
        fraction=args.fraction,
        results_path=args.results_path,
        summary_path=args.summary_path,
    )
    print_results(results)


if __name__ == "__main__":
    main()
