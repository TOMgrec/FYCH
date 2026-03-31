"""Benchmark on circuits listed in resource/circuits/benchmark_suite.txt.

Each line of the suite file is a relative path to a QASM file (no extension).
Comment lines (starting with #) and blank lines are skipped.

Usage:
    python -m scripts.benchmark_suite
    python -m scripts.benchmark_suite --suite resource/circuits/benchmark_suite.txt
    python -m scripts.benchmark_suite --pipelines baseline zx_pre zx_global_naive
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, List, Tuple

import networkx as nx
from qiskit import QuantumCircuit
from qiskit import transpile as qiskit_transpile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.circuit import Circuit
from src.core.topology import set_nighthawk
from src.utils.metrics_v2 import count_2, count_gates, count_swaps

from scripts.benchmark_zx import (
    PIPELINES,
    RESULTS_FIELDS,
    CSV_RESULTS_PATH,
    CSV_SUMMARY_PATH,
    _count_rz_nonclifford,
    _topology,
    save_results_csv,
    save_summary_csv,
    ZXGlobalPass,
    DEFAULT_PRE_CONFIG,
    DEFAULT_POST_CONFIG,
)

_PROJECT_BASIS = ["rz", "sx", "cx", "x"]

# Regex to parse folder name: base_{split}_{dataset}_{fidelity}
_FOLDER_RE = re.compile(
    r"base_(test|train_orig)_(.+?)_(f\d+)$"
)


def _parse_suite(suite_path: Path) -> list[Path]:
    """Return list of QASM file paths from a benchmark_suite.txt."""
    paths = []
    for raw in suite_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        paths.append(Path(line))
    return paths


def _parse_circuit_meta(qasm_path: Path) -> dict:
    """Extract dataset, fidelity, split from folder name."""
    folder = qasm_path.parent.parent.name  # e.g. base_test_mnist_784_f95
    m = _FOLDER_RE.match(folder)
    if m:
        split, dataset, fidelity = m.group(1), m.group(2), m.group(3)
    else:
        split, dataset, fidelity = "unknown", folder, "unknown"
    circuit_type = f"{dataset}/{fidelity}/{split}"
    circuit_name = f"{folder}/{qasm_path.name}"
    return {"circuit_type": circuit_type, "circuit_name": circuit_name, "fidelity": fidelity}


def run_suite_benchmark(
    *,
    suite_path: Path = Path("resource/circuits/benchmark_suite.txt"),
    pipelines: List[str] | None = None,
    results_path: Path = CSV_RESULTS_PATH,
    summary_path: Path = CSV_SUMMARY_PATH,
) -> None:
    sys.setrecursionlimit(100_000)

    pipeline_names = pipelines or ["baseline", "zx_pre", "zx_global_naive"]
    zx_pass = ZXGlobalPass(pre_config=DEFAULT_PRE_CONFIG, post_config=DEFAULT_POST_CONFIG, quiet=True)
    timestamp = datetime.now(timezone.utc).isoformat()

    qasm_paths = _parse_suite(suite_path)
    total_circuits = len(qasm_paths)
    total_tasks = total_circuits * len(pipeline_names)
    print(f"Suite: {total_circuits} circuits x {len(pipeline_names)} pipelines = {total_tasks} runs")
    print(f"Pipelines: {pipeline_names}\n")

    topo_cache: dict[int, nx.Graph] = {}
    all_records: list[dict] = []
    done = 0

    for ci, qasm_path in enumerate(qasm_paths):
        meta = _parse_circuit_meta(qasm_path)
        circuit_name = meta["circuit_name"]
        circuit_type = meta["circuit_type"]
        fidelity = meta["fidelity"]

        # Load and transpile to IBM basis
        try:
            qc_raw = QuantumCircuit.from_qasm_file(str(qasm_path))
        except Exception as e:
            print(f"[{ci+1}/{total_circuits}] LOAD ERROR {circuit_name}: {e}")
            continue

        n_qubits = qc_raw.num_qubits

        if n_qubits not in topo_cache:
            topo = set_nighthawk()
            nodes = sorted(topo.nodes())[:n_qubits]
            topo_cache[n_qubits] = nx.convert_node_labels_to_integers(topo.subgraph(nodes).copy())
        topo = topo_cache[n_qubits]

        qc_ibm = qiskit_transpile(qc_raw, basis_gates=_PROJECT_BASIS, optimization_level=1)
        gate_before = count_gates(qc_ibm)
        two_q_before = count_2(qc_ibm)
        swap_before = count_swaps(qc_ibm)
        rz_before = _count_rz_nonclifford(qc_ibm)

        try:
            circ = Circuit.from_qiskit(qc_ibm, topo)
        except Exception as e:
            print(f"[{ci+1}/{total_circuits}] CONVERT ERROR {circuit_name}: {e}")
            continue

        print(f"[{ci+1}/{total_circuits}] {circuit_name}  n={n_qubits}  gates={gate_before}  cx={two_q_before}  rz={rz_before}")

        for pname in pipeline_names:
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
                success = True
                error_msg = ""
                print(f"  {pname:<22} gates {gate_before} -> {gate_after}  cx {two_q_before} -> {two_q_after}  rz {rz_before} -> {rz_after}  ratio={reduction:.3f}  t={elapsed:.2f}s")
            except Exception as e:
                elapsed = time.perf_counter() - t0
                gate_after = two_q_after = swap_after = rz_after = 0
                reduction = 1.0
                success = False
                error_msg = str(e)
                print(f"  {pname:<22} ERROR: {e}")

            all_records.append({
                "timestamp": timestamp,
                "circuit_name": circuit_name,
                "n_qubits": n_qubits,
                "circuit_type": circuit_type,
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
                "success": success,
                "error_message": error_msg,
            })
            done += 1

    save_results_csv(all_records, results_path)
    save_summary_csv(all_records, summary_path)
    print(f"\nResults  -> {results_path}")
    print(f"Summary  -> {summary_path}")
    _print_summary(all_records, pipeline_names)


def _print_summary(records: list[dict], pipeline_names: list[str]) -> None:
    """Print a compact per-pipeline summary table to stdout."""
    fidelities = ["f80", "f90", "f95", "all"]
    print("\n" + "=" * 80)
    print("SUMMARY — avg gate_count_after  (gates_before | % reduction)")
    print("=" * 80)

    for fid in fidelities:
        if fid == "all":
            subset = [r for r in records if str(r["success"]) == "True"]
        else:
            subset = [
                r for r in records
                if str(r["success"]) == "True" and f"/{fid}/" in r["circuit_type"]
            ]
        if not subset:
            continue
        n_circuits = len({r["circuit_name"] for r in subset})
        print(f"\n  [{fid.upper()}]  ({n_circuits} circuits)")
        print(f"  {'Pipeline':<24} {'before':>8} {'after':>8}  {'reduc%':>7}  {'cx_after':>9}  {'rz_after':>8}  {'t(s)':>6}")
        print("  " + "-" * 72)
        for pname in pipeline_names:
            precs = [r for r in subset if r["pipeline"] == pname]
            if not precs:
                continue
            g_before = mean(float(r["gate_count_before"]) for r in precs)
            g_after  = mean(float(r["gate_count_after"])  for r in precs)
            cx_after = mean(float(r["two_qubit_after"])   for r in precs)
            rz_after = mean(float(r["rz_count_after"])    for r in precs)
            t_mean   = mean(float(r["compile_time_s"])    for r in precs)
            reduc_pct = 100 * (1 - g_after / g_before) if g_before > 0 else 0.0
            print(f"  {pname:<24} {g_before:>8.1f} {g_after:>8.1f}  {reduc_pct:>6.1f}%  {cx_after:>9.1f}  {rz_after:>8.1f}  {t_mean:>6.2f}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark on benchmark_suite.txt circuits")
    parser.add_argument("--suite", type=Path, default=Path("resource/circuits/benchmark_suite.txt"))
    parser.add_argument("--pipelines", nargs="*", default=None,
                        help="Pipelines to run. Default: baseline zx_pre zx_global_naive")
    parser.add_argument("--results-path", type=Path, default=CSV_RESULTS_PATH)
    parser.add_argument("--summary-path", type=Path, default=CSV_SUMMARY_PATH)
    args = parser.parse_args()

    run_suite_benchmark(
        suite_path=args.suite,
        pipelines=args.pipelines,
        results_path=args.results_path,
        summary_path=args.summary_path,
    )


if __name__ == "__main__":
    main()
