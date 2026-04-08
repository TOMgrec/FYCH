"""Benchmark post-merge : 3 pipelines x (24 ML + ~50 Clifford+T) circuits.

Pipelines:
  1. baseline         — transpile_baseline()
  2. zx_pre           — transpile_zx_pre()
  3. zx_global_naive  — transpile_zx_global_naive()

CSV output: results/benchmark_post_merge_YYYYMMDD.csv

Usage:
    python -m scripts.benchmark_post_merge
    python -m scripts.benchmark_post_merge --timeout 60 --max-ct-gates 800
"""
from __future__ import annotations

import csv
import math
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import networkx as nx
import pyzx as zx
from qiskit import QuantumCircuit
from qiskit import transpile as qiskit_transpile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from src.core.circuit import Circuit
from src.core.topology import set_nighthawk
from src.core.transpiler import Transpiler
from src.ZX.pass_zx_v1_1 import ZXGlobalPass, DEFAULT_PRE_CONFIG, DEFAULT_POST_CONFIG
from src.utils.metrics_v2 import count_2, count_gates

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
SUITE_PATH = ROOT / "resource" / "circuits" / "benchmark_suite.txt"
CLIFFORDT_ROOT = ROOT / "data" / "benchmark_cliffordT"
CLIFFORDT_SUBS = ["Fast", "Arithmetic_and_Toffoli", "QFT_and_Adders"]
PROJECT_BASIS = ["rz", "sx", "cx", "x"]
MAX_CT_GATES = 800
TIMEOUT_S = 60

today = datetime.now().strftime("%Y%m%d")
CSV_PATH = ROOT / "results" / f"benchmark_post_merge_{today}.csv"

CSV_FIELDS = [
    "pipeline", "circuit_name", "circuit_type", "qubits",
    "gates_before", "gates_after", "two_qubit_before", "two_qubit_after",
    "rz_before", "rz_after", "compile_time", "success", "error_msg",
]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _count_rz_nonclifford(qc: QuantumCircuit) -> int:
    half_pi = math.pi / 2
    eps = 1e-9
    count = 0
    for inst in qc.data:
        if inst.operation.name == "rz":
            theta = inst.operation.params[0] % (2 * math.pi)
            remainder = theta % half_pi
            if remainder > eps and half_pi - remainder > eps:
                count += 1
    return count


def _topology(n_qubits: int, cache: dict = {}) -> nx.Graph:
    if n_qubits not in cache:
        topo = set_nighthawk()
        nodes = sorted(topo.nodes())[:n_qubits]
        cache[n_qubits] = nx.convert_node_labels_to_integers(topo.subgraph(nodes).copy())
    return cache[n_qubits]


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------

def _run_baseline(circ: Circuit, zx_pass: ZXGlobalPass) -> Circuit:
    return Transpiler(circ).transpile_baseline().get_circuit()

def _run_zx_pre(circ: Circuit, zx_pass: ZXGlobalPass) -> Circuit:
    return Transpiler(circ).transpile_zx_pre(zx_pass).get_circuit()

def _run_zx_global_naive(circ: Circuit, zx_pass: ZXGlobalPass) -> Circuit:
    return Transpiler(circ).transpile_zx_global_naive(zx_pass).get_circuit()


PIPELINES = {
    "baseline":           _run_baseline,
    "zx_pre":             _run_zx_pre,
    "zx_global_naive":    _run_zx_global_naive,
}


# ---------------------------------------------------------------------------
# Timeout wrapper
# ---------------------------------------------------------------------------

def _run_with_timeout(func, *args, timeout: int = TIMEOUT_S):
    result = [None]
    exc = [None]

    def target():
        try:
            result[0] = func(*args)
        except Exception as e:
            exc[0] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError(f"timeout after {timeout}s")
    if exc[0] is not None:
        raise exc[0]
    return result[0]


# ---------------------------------------------------------------------------
# Circuit loaders
# ---------------------------------------------------------------------------

def _load_ml_circuits() -> list[dict]:
    circuits = []
    if not SUITE_PATH.exists():
        print(f"WARNING: {SUITE_PATH} not found, skipping ML circuits.")
        return circuits
    for raw in SUITE_PATH.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        qasm_path = ROOT / line
        if not qasm_path.exists():
            print(f"  WARNING: {qasm_path} not found, skipping.")
            continue
        try:
            qc_raw = QuantumCircuit.from_qasm_file(str(qasm_path))
            qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS, optimization_level=1)
            folder = qasm_path.parent.parent.name
            name = f"ML/{folder}/{qasm_path.name}"
            circuits.append({"name": name, "qc": qc, "circuit_type": "ML"})
        except Exception as e:
            print(f"  LOAD ERROR {qasm_path}: {e}")
    return circuits


def _load_ct_circuits(max_gates: int = MAX_CT_GATES) -> list[dict]:
    circuits = []
    if not CLIFFORDT_ROOT.exists():
        print(f"WARNING: {CLIFFORDT_ROOT} not found, skipping CT circuits.")
        return circuits
    for sub in CLIFFORDT_SUBS:
        folder = CLIFFORDT_ROOT / sub
        if not folder.exists():
            continue
        for f in sorted(folder.iterdir()):
            if not f.name.endswith("_before"):
                continue
            try:
                zx_circ = zx.Circuit.load(str(f))
                basic = zx_circ.to_basic_gates()
                if len(basic.gates) > max_gates:
                    continue
                qasm = basic.to_qasm()
                try:
                    from qiskit import qasm2
                    qc = qasm2.loads(qasm)
                except Exception:
                    qc = QuantumCircuit.from_qasm_str(qasm)
                qc = qiskit_transpile(qc, basis_gates=PROJECT_BASIS, optimization_level=1)
                name = f"CT/{sub}/{f.name}"
                circuits.append({"name": name, "qc": qc, "circuit_type": "clifford_t"})
            except Exception as e:
                print(f"  LOAD ERROR {f.name}: {e}")
    return circuits


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------

def run_benchmark(timeout: int = TIMEOUT_S, max_ct_gates: int = MAX_CT_GATES) -> list[dict]:
    sys.setrecursionlimit(100_000)

    zx_pass = ZXGlobalPass(
        pre_config=DEFAULT_PRE_CONFIG,
        post_config=DEFAULT_POST_CONFIG,
        quiet=True,
    )

    all_circuits = _load_ml_circuits() + _load_ct_circuits(max_ct_gates)
    pipeline_names = list(PIPELINES.keys())
    total = len(all_circuits)
    total_tasks = total * len(pipeline_names)

    print(f"Circuits: {total}  ({sum(1 for c in all_circuits if c['circuit_type']=='ML')} ML + "
          f"{sum(1 for c in all_circuits if c['circuit_type']=='clifford_t')} CT)")
    print(f"Pipelines: {pipeline_names}")
    print(f"Total tasks: {total_tasks}  (timeout={timeout}s per task)\n")

    records = []

    for ci, entry in enumerate(all_circuits):
        name = entry["name"]
        qc = entry["qc"]
        ctype = entry["circuit_type"]
        n = qc.num_qubits
        topo = _topology(n)

        gates_before = count_gates(qc)
        two_q_before = count_2(qc)
        rz_before = _count_rz_nonclifford(qc)

        try:
            circ = Circuit.from_qiskit(qc, topo)
        except Exception as e:
            print(f"[{ci+1}/{total}] CONVERT ERROR {name}: {e}")
            for pname in pipeline_names:
                records.append({
                    "pipeline": pname, "circuit_name": name, "circuit_type": ctype,
                    "qubits": n, "gates_before": gates_before, "gates_after": -1,
                    "two_qubit_before": two_q_before, "two_qubit_after": -1,
                    "rz_before": rz_before, "rz_after": -1,
                    "compile_time": -1, "success": False, "error_msg": f"CONVERT: {e}",
                })
            continue

        print(f"[{ci+1}/{total}] {name}  n={n}  gates={gates_before}  cx={two_q_before}  rz={rz_before}")

        for pname in pipeline_names:
            func = PIPELINES[pname]
            t0 = time.perf_counter()
            try:
                out = _run_with_timeout(func, circ, zx_pass, timeout=timeout)
                out_qc = out.to_qiskit()
                elapsed = round(time.perf_counter() - t0, 4)
                gates_after = count_gates(out_qc)
                two_q_after = count_2(out_qc)
                rz_after = _count_rz_nonclifford(out_qc)
                success = True
                error_msg = ""
                delta = 100 * (1 - gates_after / gates_before) if gates_before > 0 else 0
                print(f"  {pname:<20} gates {gates_before}->{gates_after} ({delta:+.1f}%)  "
                      f"cx {two_q_before}->{two_q_after}  rz {rz_before}->{rz_after}  t={elapsed:.2f}s")
            except Exception as e:
                elapsed = round(time.perf_counter() - t0, 4)
                gates_after = two_q_after = rz_after = -1
                success = False
                error_msg = str(e)[:200]
                print(f"  {pname:<20} ERROR: {error_msg}")

            records.append({
                "pipeline": pname, "circuit_name": name, "circuit_type": ctype,
                "qubits": n, "gates_before": gates_before, "gates_after": gates_after,
                "two_qubit_before": two_q_before, "two_qubit_after": two_q_after,
                "rz_before": rz_before, "rz_after": rz_after,
                "compile_time": elapsed, "success": success, "error_msg": error_msg,
            })

    return records


# ---------------------------------------------------------------------------
# CSV save
# ---------------------------------------------------------------------------

def save_csv(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(records)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyze(records: list[dict]) -> str:
    lines = []
    W = "=" * 100
    S = "-" * 100

    ok = [r for r in records if r["success"]]
    pipeline_names = list(PIPELINES.keys())

    # --- Summary by pipeline (all circuits) ---
    lines.append(W)
    lines.append("  RESUME PAR PIPELINE (tous circuits)")
    lines.append(W)
    col = "  {:<22} {:>10} {:>12} {:>10} {:>10} {:>10}"
    lines.append(col.format("pipeline", "gates_red%", "two_q_red%", "rz_red%", "time_avg", "success%"))
    lines.append("  " + "-" * 76)

    for p in pipeline_names:
        pr = [r for r in ok if r["pipeline"] == p]
        if not pr:
            lines.append(col.format(p, "N/A", "N/A", "N/A", "N/A", "0%"))
            continue
        total_p = len([r for r in records if r["pipeline"] == p])
        g_red = mean(100 * (1 - r["gates_after"] / r["gates_before"]) for r in pr if r["gates_before"] > 0)
        tq_red = mean(100 * (1 - r["two_qubit_after"] / r["two_qubit_before"]) for r in pr if r["two_qubit_before"] > 0)
        rz_red = mean(100 * (1 - r["rz_after"] / r["rz_before"]) for r in pr if r["rz_before"] > 0)
        t_avg = mean(r["compile_time"] for r in pr)
        succ = 100 * len(pr) / total_p if total_p else 0
        lines.append(col.format(p, f"{g_red:+.1f}%", f"{tq_red:+.1f}%", f"{rz_red:+.1f}%", f"{t_avg:.2f}s", f"{succ:.0f}%"))

    # --- Summary by circuit_type ---
    for ctype_label, ctype_val in [("ML", "ML"), ("Clifford+T", "clifford_t")]:
        subset = [r for r in ok if r["circuit_type"] == ctype_val]
        if not subset:
            continue
        lines.append(f"\n{W}")
        lines.append(f"  RESUME PAR PIPELINE — {ctype_label}")
        lines.append(W)
        lines.append(col.format("pipeline", "gates_red%", "two_q_red%", "rz_red%", "time_avg", "success%"))
        lines.append("  " + "-" * 76)

        for p in pipeline_names:
            pr = [r for r in subset if r["pipeline"] == p]
            if not pr:
                lines.append(col.format(p, "N/A", "N/A", "N/A", "N/A", "0%"))
                continue
            total_p = len([r for r in records if r["pipeline"] == p and r["circuit_type"] == ctype_val])
            g_red = mean(100 * (1 - r["gates_after"] / r["gates_before"]) for r in pr if r["gates_before"] > 0)
            tq_vals = [r for r in pr if r["two_qubit_before"] > 0]
            tq_red = mean(100 * (1 - r["two_qubit_after"] / r["two_qubit_before"]) for r in tq_vals) if tq_vals else 0
            rz_vals = [r for r in pr if r["rz_before"] > 0]
            rz_red = mean(100 * (1 - r["rz_after"] / r["rz_before"]) for r in rz_vals) if rz_vals else 0
            t_avg = mean(r["compile_time"] for r in pr)
            succ = 100 * len(pr) / total_p if total_p else 0
            lines.append(col.format(p, f"{g_red:+.1f}%", f"{tq_red:+.1f}%", f"{rz_red:+.1f}%", f"{t_avg:.2f}s", f"{succ:.0f}%"))

    # --- Failures ---
    fails = [r for r in records if not r["success"]]
    if fails:
        lines.append(f"\n{S}")
        lines.append(f"  ECHECS ({len(fails)})")
        lines.append(S)
        for r in fails:
            lines.append(f"  {r['pipeline']:<20} {r['circuit_name']:<45} {r['error_msg'][:60]}")

    lines.append(f"\n{W}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Benchmark post-merge")
    parser.add_argument("--timeout", type=int, default=TIMEOUT_S)
    parser.add_argument("--max-ct-gates", type=int, default=MAX_CT_GATES)
    args = parser.parse_args()

    records = run_benchmark(timeout=args.timeout, max_ct_gates=args.max_ct_gates)

    save_csv(records, CSV_PATH)
    print(f"\nCSV saved -> {CSV_PATH}")

    report = analyze(records)
    print("\n" + report)


if __name__ == "__main__":
    main()
