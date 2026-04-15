#!/usr/bin/env python
"""
Benchmark final du projet PSC — 87 circuits × 6 pipelines.
Parallélisation par ProcessPoolExecutor, inspirée de stats/stats.py.

Usage:
    python -m benchmarks.benchmark_final          # benchmark complet
    python -m benchmarks.benchmark_final --test   # test rapide (3 circuits)
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import io
import math
import os
import sys
import threading
import time
import warnings
import logging
import concurrent.futures
import multiprocessing as mp
from datetime import datetime
from pathlib import Path
from statistics import mean, median, stdev

# === PATH SETUP ===
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# === LOGGING SETUP (suppress noisy modules) ===
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("src").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore", module="src")

# === CONFIGURATION ===
CSV_PATH = ROOT / "results" / "benchmark_final.csv"
MAX_QUBITS = 40
MAX_CX = 600
TIMEOUT_S = 600       # 10 minutes per pipeline
QISKIT_SEED = 42

# Workers: prudent — ne pas saturer la machine.
N_WORKERS = min(4, max(1, mp.cpu_count() - 2))

PIPELINES = [
    "baseline", "zx_pre", "topo_aware",
    "combined", "auto", "qiskit_opt3",
]

COLUMNS = [
    "circuit_name", "category", "n_qubits", "n_gates_before",
    "n_cx_before", "pipeline", "gate_count", "cx_count",
    "rz_nonclifford", "depth", "compile_time_s",
    "valid_topology", "semantic_correct", "status",
]

PROJECT_BASIS = ["rz", "sx", "cx", "x"]

# Source directories
SUITE_PATH = ROOT / "resource" / "circuits" / "benchmark_suite.txt"
CLIFFORDT_ROOT = ROOT / "data" / "benchmark_cliffordT"
CLIFFORDT_SUBS = ["Fast", "Arithmetic_and_Toffoli", "QFT_and_Adders"]
QAOA_DIR = ROOT / "resource" / "circuits" / "qaoa"
TROTTER_DIR = ROOT / "resource" / "circuits" / "trotter"
MAX_CT_GATES = 800


# ===================================================================
# Helpers
# ===================================================================

def _count_2q(qc) -> int:
    """Count ALL 2-qubit gates (CX + SWAP + any other).

    The project's routing inserts SWAP gates (not decomposed into CX).
    Using ops.get('cx', 0) would miss them, under-reporting the true
    2-qubit cost.  This matches the old benchmark's count_2() metric.
    """
    return sum(1 for inst in qc.data
               if len(list(inst.qubits
                           if hasattr(inst, "qubits") else inst[1])) == 2)


def _count_rz_nonclifford(qc) -> int:
    """Count Rz gates with non-Clifford angles."""
    eps = 1e-6
    scale = 1_048_576  # 2^20
    count = 0
    for inst in qc.data:
        op = inst.operation if hasattr(inst, "operation") else inst[0]
        if op.name == "rz":
            try:
                theta = float(op.params[0])
                frac = (theta / math.pi) * scale
                if abs(frac - round(frac)) > eps:
                    count += 1
            except Exception:
                count += 1
    return count


def _nighthawk_subgraph(n_qubits: int):
    """Induced subgraph of the first *n_qubits* nodes of Nighthawk.

    Identical to ``_topology_subgraph`` in benchmark_qiskit_comparison.py.
    For n <= 12 this is a path graph (first row of the 10×12 grid);
    for n > 12 it gains vertical edges from subsequent rows.

    topo_aware / combined / auto override this topology internally
    (HAIL placement on the full 120-node Nighthawk), so the initial
    topology only constrains baseline and zx_pre routing.
    """
    import networkx as nx
    from src.core.topology import set_nighthawk

    topo = set_nighthawk()
    nodes = sorted(topo.nodes())[:n_qubits]
    return nx.convert_node_labels_to_integers(topo.subgraph(nodes).copy())


def _safe_float(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ===================================================================
# Circuit loading (main process only)
# ===================================================================

def load_all_circuit_paths() -> list[dict]:
    """Load all circuits and return serializable info dicts.

    Returns a list of dicts:
      {'name', 'category', 'source_type', 'source_path',
       'n_qubits', 'n_gates_before', 'n_cx_before'}

    Circuits are loaded temporarily for metric computation, then discarded.
    Workers will reload from source_path.
    """
    from qiskit import QuantumCircuit
    from qiskit import transpile as qiskit_transpile

    all_circuits: list[dict] = []

    # --- ML circuits ---
    if SUITE_PATH.exists():
        for raw in SUITE_PATH.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            qasm_path = ROOT / line
            if not qasm_path.exists():
                print(f"  SKIP (not found): {qasm_path}", flush=True)
                continue
            try:
                try:
                    from qiskit import qasm2
                    qc_raw = qasm2.load(str(qasm_path))
                except Exception:
                    qc_raw = QuantumCircuit.from_qasm_file(str(qasm_path))
                qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS,
                                      optimization_level=1)
                folder = qasm_path.parent.parent.name
                name = f"ML/{folder}/{qasm_path.name}"
                ops = qc.count_ops()
                all_circuits.append({
                    "name": name, "category": "ML",
                    "source_type": "qasm",
                    "source_path": str(qasm_path),
                    "n_qubits": qc.num_qubits,
                    "n_gates_before": sum(ops.values()),
                    "n_cx_before": ops.get("cx", 0),
                })
            except Exception as e:
                print(f"  LOAD_ERROR {qasm_path.name}: {e}", flush=True)
    else:
        print(f"  WARNING: {SUITE_PATH} not found", flush=True)

    # --- Clifford+T circuits ---
    if CLIFFORDT_ROOT.exists():
        import pyzx as zx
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
                    if len(basic.gates) > MAX_CT_GATES:
                        continue
                    qasm_str = basic.to_qasm()
                    try:
                        from qiskit import qasm2
                        qc_raw = qasm2.loads(qasm_str)
                    except Exception:
                        qc_raw = QuantumCircuit.from_qasm_str(qasm_str)
                    qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS,
                                          optimization_level=1)
                    name = f"CT/{sub}/{f.name}"
                    ops = qc.count_ops()
                    all_circuits.append({
                        "name": name, "category": "CT",
                        "source_type": "pyzx_qc",
                        "source_path": str(f),
                        "n_qubits": qc.num_qubits,
                        "n_gates_before": sum(ops.values()),
                        "n_cx_before": ops.get("cx", 0),
                    })
                except Exception as e:
                    print(f"  LOAD_ERROR {f.name}: {e}", flush=True)
    else:
        print(f"  WARNING: {CLIFFORDT_ROOT} not found", flush=True)

    # --- QAOA + Trotter circuits ---
    for cat, directory in [("QAOA", QAOA_DIR), ("Trotter", TROTTER_DIR)]:
        if not directory.exists():
            print(f"  WARNING: {directory} not found", flush=True)
            continue
        for f in sorted(directory.glob("*.qasm")):
            try:
                try:
                    from qiskit import qasm2
                    qc_raw = qasm2.load(str(f))
                except Exception:
                    qc_raw = QuantumCircuit.from_qasm_file(str(f))
                qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS,
                                      optimization_level=1)
                name = f"{cat}/{f.name}"
                ops = qc.count_ops()
                all_circuits.append({
                    "name": name, "category": cat,
                    "source_type": "qasm",
                    "source_path": str(f),
                    "n_qubits": qc.num_qubits,
                    "n_gates_before": sum(ops.values()),
                    "n_cx_before": ops.get("cx", 0),
                })
            except Exception as e:
                print(f"  LOAD_ERROR {f.name}: {e}", flush=True)

    return all_circuits


# ===================================================================
# Circuit reloading (in worker process)
# ===================================================================

def _reload_qc(info: dict):
    """Reload a QuantumCircuit from source info dict.

    Returns a QuantumCircuit in the project basis, or None on failure.
    """
    from qiskit import QuantumCircuit
    from qiskit import transpile as qiskit_transpile

    source_type = info["source_type"]
    source_path = info["source_path"]

    try:
        if source_type == "qasm":
            try:
                from qiskit import qasm2
                qc_raw = qasm2.load(source_path)
            except Exception:
                qc_raw = QuantumCircuit.from_qasm_file(source_path)

        elif source_type == "pyzx_qc":
            import pyzx as zx
            zx_circ = zx.Circuit.load(source_path)
            basic = zx_circ.to_basic_gates()
            qasm_str = basic.to_qasm()
            try:
                from qiskit import qasm2
                qc_raw = qasm2.loads(qasm_str)
            except Exception:
                qc_raw = QuantumCircuit.from_qasm_str(qasm_str)
        else:
            return None

        return qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS,
                                optimization_level=1)
    except Exception:
        return None


# ===================================================================
# Pipeline execution (in worker threads)
# ===================================================================

def _run_pipeline_core(qc, info: dict, pipeline: str) -> dict:
    """Execute a single pipeline and return metrics dict.

    Suppresses HAIL debug prints and warnings.
    """
    with contextlib.redirect_stdout(io.StringIO()), \
         contextlib.redirect_stderr(io.StringIO()):
        warnings.filterwarnings("ignore")
        logging.getLogger("src").setLevel(logging.CRITICAL)

        if pipeline == "qiskit_opt3":
            return _run_qiskit_opt3(qc, info)
        else:
            return _run_project_pipeline(qc, info, pipeline)


def _run_project_pipeline(qc, info: dict, pipeline: str) -> dict:
    """Execute one of the 5 project pipelines."""
    from src.core.circuit import Circuit
    from src.core.transpiler import Transpiler

    n = info["n_qubits"]
    topo = _nighthawk_subgraph(n)

    # Fresh Circuit for this pipeline (Transpiler copies internally,
    # but _apply_mapping_only mutates Op.qubits in-place, so we
    # rebuild from the immutable QuantumCircuit each time).
    circ = Circuit.from_qiskit(qc, topo)

    # Keep an unmodified reference for semantic check
    circ_ref = Circuit.from_qiskit(qc, topo)

    t = Transpiler(circ)

    if pipeline == "baseline":
        t.transpile_mapped(use_zx_pre=False)
    elif pipeline == "zx_pre":
        t.transpile_mapped(use_zx_pre=True)
    elif pipeline == "topo_aware":
        t.transpile_topo_aware()
    elif pipeline == "combined":
        t.transpile_combined()
    elif pipeline == "auto":
        t.transpile_auto()
    else:
        raise ValueError(f"Unknown pipeline: {pipeline}")

    out_circ = t.get_circuit()
    out_qc = out_circ.to_qiskit()
    ops = out_qc.count_ops()
    cx_2q = _count_2q(out_qc)
    rz_nc = _count_rz_nonclifford(out_qc)
    valid_topo = out_circ._valid_topology()

    # Semantic check (only for small circuits — unitary comparison)
    # Semantic check: same threshold as old benchmark (skip if > 8 qubits)
    if n <= 8:
        try:
            sem = circ_ref.equiv(out_circ)
            sem_str = str(sem)
        except Exception as e:
            sem_str = f"ERROR: {str(e)[:100]}"
    else:
        sem_str = "SKIP"

    return {
        "circuit_name": info["name"],
        "category": info["category"],
        "n_qubits": info["n_qubits"],
        "n_gates_before": info["n_gates_before"],
        "n_cx_before": info["n_cx_before"],
        "pipeline": pipeline,
        "gate_count": sum(ops.values()),
        "cx_count": cx_2q,
        "rz_nonclifford": rz_nc,
        "depth": out_qc.depth(),
        "valid_topology": valid_topo,
        "semantic_correct": sem_str,
        "status": "OK",
    }


def _run_qiskit_opt3(qc, info: dict) -> dict:
    """Execute Qiskit opt=3 on full Nighthawk topology as reference."""
    from qiskit import transpile as qiskit_transpile
    from qiskit.transpiler import CouplingMap
    from src.core.topology import set_nighthawk

    nighthawk = set_nighthawk()
    edges = list(nighthawk.edges())
    coupling_map = CouplingMap(couplinglist=edges)

    qc_out = qiskit_transpile(
        qc,
        basis_gates=PROJECT_BASIS,
        coupling_map=coupling_map,
        optimization_level=3,
        seed_transpiler=QISKIT_SEED,
    )

    ops = qc_out.count_ops()
    cx_2q = _count_2q(qc_out)
    rz_nc = _count_rz_nonclifford(qc_out)

    return {
        "circuit_name": info["name"],
        "category": info["category"],
        "n_qubits": info["n_qubits"],
        "n_gates_before": info["n_gates_before"],
        "n_cx_before": info["n_cx_before"],
        "pipeline": "qiskit_opt3",
        "gate_count": sum(ops.values()),
        "cx_count": cx_2q,
        "rz_nonclifford": rz_nc,
        "depth": qc_out.depth(),
        "valid_topology": True,
        "semantic_correct": "SKIP",
        "status": "OK",
    }


# ===================================================================
# Timeout wrapper (threading — safe inside daemon workers)
# ===================================================================

def _run_single_pipeline_with_timeout(qc, info: dict, pipeline: str,
                                      timeout: int) -> dict:
    """Execute a pipeline with timeout via threading.Thread.

    Uses threads (not subprocesses) — compatible with daemon workers
    from ProcessPoolExecutor.
    """
    result_container = [None]
    exception_container = [None]

    def target():
        try:
            result_container[0] = _run_pipeline_core(qc, info, pipeline)
        except Exception as e:
            exception_container[0] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout=timeout)

    if t.is_alive():
        return {
            "circuit_name": info["name"],
            "category": info["category"],
            "n_qubits": info["n_qubits"],
            "n_gates_before": info["n_gates_before"],
            "n_cx_before": info["n_cx_before"],
            "pipeline": pipeline,
            "gate_count": "", "cx_count": "",
            "rz_nonclifford": "", "depth": "",
            "compile_time_s": timeout,
            "valid_topology": "", "semantic_correct": "",
            "status": f"TIMEOUT after {timeout}s",
        }

    if exception_container[0]:
        return {
            "circuit_name": info["name"],
            "category": info["category"],
            "n_qubits": info["n_qubits"],
            "n_gates_before": info["n_gates_before"],
            "n_cx_before": info["n_cx_before"],
            "pipeline": pipeline,
            "gate_count": "", "cx_count": "",
            "rz_nonclifford": "", "depth": "",
            "compile_time_s": "",
            "valid_topology": "", "semantic_correct": "",
            "status": f"ERROR: {str(exception_container[0])[:200]}",
        }

    return result_container[0]


# ===================================================================
# Worker function (one circuit, all its pipelines)
# ===================================================================

def process_one_circuit(circuit_info: dict,
                        only_pipelines: list[str] | None = None,
                        ) -> list[dict]:
    """Process one circuit with selected pipelines.

    Called inside a ProcessPoolExecutor worker.
    Reloads the circuit from file. Returns a list of result dicts.

    Parameters
    ----------
    only_pipelines : list[str] | None
        If given, run only these pipelines (for --retry-errors).
        If None, run all PIPELINES.
    """
    # Worker-level init
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("src").setLevel(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    sys.setrecursionlimit(100_000)

    pipelines_to_run = only_pipelines if only_pipelines else PIPELINES
    results: list[dict] = []

    # Reload circuit from file
    qc = _reload_qc(circuit_info)
    if qc is None:
        for pipeline in pipelines_to_run:
            results.append({
                "circuit_name": circuit_info["name"],
                "category": circuit_info["category"],
                "n_qubits": circuit_info["n_qubits"],
                "n_gates_before": circuit_info["n_gates_before"],
                "n_cx_before": circuit_info["n_cx_before"],
                "pipeline": pipeline,
                "gate_count": "", "cx_count": "",
                "rz_nonclifford": "", "depth": "",
                "compile_time_s": "",
                "valid_topology": "", "semantic_correct": "",
                "status": "LOAD_ERROR",
            })
        return results

    # Run each pipeline
    for pipeline in pipelines_to_run:
        t0 = time.perf_counter()
        result = _run_single_pipeline_with_timeout(
            qc, circuit_info, pipeline, TIMEOUT_S
        )
        elapsed = round(time.perf_counter() - t0, 3)

        # Always use wall-clock elapsed time
        result["compile_time_s"] = elapsed

        results.append(result)

        # Progress print
        cx_after = result.get("cx_count", "?")
        print(f"  [{circuit_info['name']}] {pipeline:<14} "
              f"CX: {circuit_info['n_cx_before']}->{cx_after!s:<6} "
              f"status={result['status']}", flush=True)

    return results


# ===================================================================
# CSV saving (main process only)
# ===================================================================

def save_results_batch(csv_path: Path, results_list: list[dict]):
    """Append a batch of results to the CSV file."""
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if not file_exists:
            writer.writeheader()
        for r in results_list:
            writer.writerow(r)
        f.flush()
        os.fsync(f.fileno())


# ===================================================================
# Test circuit selection
# ===================================================================

def select_test_circuits(all_circuits: list[dict], n: int = 3) -> list[dict]:
    """Select n small circuits for quick testing.

    Picks one per category if possible, smallest first.
    Max 10 qubits, max 100 CX.
    """
    by_cat: dict[str, list[dict]] = {}
    for c in all_circuits:
        if c["n_qubits"] <= 10 and c["n_cx_before"] <= 100:
            by_cat.setdefault(c["category"], []).append(c)

    for cat in by_cat:
        by_cat[cat].sort(key=lambda c: c["n_qubits"] * c["n_cx_before"])

    selected: list[dict] = []
    for cat in sorted(by_cat.keys()):
        if by_cat[cat] and len(selected) < n:
            selected.append(by_cat[cat][0])

    # Fill remaining slots from any category
    remaining = [c for cat in sorted(by_cat.keys())
                 for c in by_cat.get(cat, []) if c not in selected]
    while len(selected) < n and remaining:
        selected.append(remaining.pop(0))

    return selected


# ===================================================================
# Statistics
# ===================================================================

def _pearsonr(x: list[float], y: list[float]) -> float:
    n = len(x)
    if n < 3:
        return 0.0
    mx, my = sum(x) / n, sum(y) / n
    cov = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / (n - 1)
    sx = (sum((xi - mx) ** 2 for xi in x) / (n - 1)) ** 0.5
    sy = (sum((yi - my) ** 2 for yi in y) / (n - 1)) ** 0.5
    if sx == 0 or sy == 0:
        return 0.0
    return cov / (sx * sy)


def compute_and_print_statistics(csv_path: Path):
    """Compute and display per-category, per-pipeline statistics."""
    all_records: list[dict] = []
    if csv_path.exists():
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                all_records.append(row)

    if not all_records:
        print("  Aucun resultat dans le CSV.", flush=True)
        return

    categories = ["ML", "CT", "QAOA", "Trotter"]

    # Build per-category, per-pipeline OK records
    data: dict[str, dict[str, list[dict]]] = {
        cat: {p: [] for p in PIPELINES} for cat in categories
    }
    for r in all_records:
        cat, pip = r.get("category", ""), r.get("pipeline", "")
        if cat in data and pip in data[cat] and r.get("status") == "OK":
            data[cat][pip].append(r)

    # Per-circuit CX by pipeline (for win-rate and notable circuits)
    circuit_cxs: dict[str, dict[str, float]] = {}
    circuit_meta: dict[str, dict] = {}
    for r in all_records:
        if r.get("status") != "OK":
            continue
        name, pip = r["circuit_name"], r["pipeline"]
        cx = _safe_float(r.get("cx_count"))
        if cx is None:
            continue
        circuit_cxs.setdefault(name, {})[pip] = cx
        if name not in circuit_meta:
            circuit_meta[name] = {
                "category": r["category"],
                "n_qubits": r.get("n_qubits", ""),
                "n_cx_before": r.get("n_cx_before", ""),
            }

    # ---------------------------------------------------------------
    # Per-category tables
    # ---------------------------------------------------------------
    print(f"\n{'='*72}", flush=True)
    print("  RESULTATS PAR CATEGORIE", flush=True)
    print(f"{'='*72}", flush=True)

    best_per_cat: dict[str, tuple] = {}

    for cat in categories:
        n_circuits = len({r["circuit_name"]
                          for p in PIPELINES for r in data[cat][p]})
        if n_circuits == 0:
            continue

        print(f"\n=== {cat} ({n_circuits} circuits) ===", flush=True)

        header = (f"{'Pipeline':<14} {'Gates(avg+-std)':<18} "
                  f"{'CX(avg+-std)':<18} {'Rz_nc(avg+-std)':<18} "
                  f"{'Depth':>8} {'Time(s)':>8} "
                  f"{'OK/TO/ERR':<10} {'dCX%':>8}")
        print(header, flush=True)
        print("-" * len(header), flush=True)

        # Baseline CX mean for delta computation
        baseline_cx_mean = None
        baseline_recs = data[cat].get("baseline", [])
        if baseline_recs:
            cxs = [v for r in baseline_recs
                   if (v := _safe_float(r["cx_count"])) is not None]
            if cxs:
                baseline_cx_mean = mean(cxs)

        for p in PIPELINES:
            recs = data[cat][p]

            # Count statuses across ALL records (not just OK)
            all_cat_pip = [r for r in all_records
                           if r.get("category") == cat
                           and r.get("pipeline") == p]
            n_ok = sum(1 for r in all_cat_pip if r.get("status") == "OK")
            n_to = sum(1 for r in all_cat_pip
                       if "TIMEOUT" in r.get("status", ""))
            n_err = len(all_cat_pip) - n_ok - n_to

            if not recs:
                print(f"{p:<14} {'N/A':<18}", flush=True)
                continue

            cxs_v = [v for r in recs
                     if (v := _safe_float(r["cx_count"])) is not None]
            gates_v = [v for r in recs
                       if (v := _safe_float(r["gate_count"])) is not None]
            rz_v = [v for r in recs
                    if (v := _safe_float(r.get("rz_nonclifford")))
                    is not None]
            depth_v = [v for r in recs
                       if (v := _safe_float(r.get("depth"))) is not None]
            time_v = [v for r in recs
                      if (v := _safe_float(r.get("compile_time_s")))
                      is not None]

            g_m = mean(gates_v) if gates_v else 0
            g_s = stdev(gates_v) if len(gates_v) > 1 else 0
            cx_m = mean(cxs_v) if cxs_v else 0
            cx_s = stdev(cxs_v) if len(cxs_v) > 1 else 0
            rz_m = mean(rz_v) if rz_v else 0
            rz_s = stdev(rz_v) if len(rz_v) > 1 else 0
            d_m = mean(depth_v) if depth_v else 0
            t_m = mean(time_v) if time_v else 0

            if p == "baseline":
                dcx = "ref"
            elif baseline_cx_mean and baseline_cx_mean > 0 and cxs_v:
                dcx = f"{(cx_m - baseline_cx_mean) / baseline_cx_mean * 100:+.1f}%"
            else:
                dcx = "N/A"

            print(f"{p:<14} {g_m:>6.0f}+-{g_s:<8.0f} "
                  f"{cx_m:>6.0f}+-{cx_s:<8.0f} "
                  f"{rz_m:>6.0f}+-{rz_s:<8.0f} "
                  f"{d_m:>8.0f} {t_m:>8.1f} "
                  f"{n_ok}/{n_to}/{n_err:<6} {dcx:>8}",
                  flush=True)

            # Track best pipeline per category (lowest CX mean)
            if cxs_v:
                if cat not in best_per_cat or cx_m < best_per_cat[cat][1]:
                    best_per_cat[cat] = (p, cx_m, dcx)

    # ---------------------------------------------------------------
    # Best pipeline summary
    # ---------------------------------------------------------------
    print(f"\n{'='*72}", flush=True)
    print("  MEILLEUR PIPELINE PAR CATEGORIE (CX)", flush=True)
    print(f"{'='*72}", flush=True)
    for cat in categories:
        if cat in best_per_cat:
            p, cx_m, dcx = best_per_cat[cat]
            print(f"  {cat:<8}: {p} (CX moy = {cx_m:.0f}, "
                  f"delta = {dcx} vs baseline)", flush=True)

    # ---------------------------------------------------------------
    # Notable circuits
    # ---------------------------------------------------------------
    best_gain_name, best_gain_pip, best_gain_pct = None, None, float("inf")
    worst_loss_name, worst_loss_pip, worst_loss_pct = None, None, float("-inf")
    for cname, pips in circuit_cxs.items():
        q_cx = pips.get("qiskit_opt3")
        if not q_cx or q_cx == 0:
            continue
        for p, p_cx in pips.items():
            if p == "qiskit_opt3":
                continue
            delta = (p_cx - q_cx) / q_cx * 100
            if delta < best_gain_pct:
                best_gain_pct = delta
                best_gain_name, best_gain_pip = cname, p
            if delta > worst_loss_pct:
                worst_loss_pct = delta
                worst_loss_name, worst_loss_pip = cname, p

    print(f"\n  Circuits notables :", flush=True)
    if best_gain_name:
        print(f"    Plus gros gain vs Qiskit  : {best_gain_name} "
              f"({best_gain_pip}, {best_gain_pct:+.1f}% CX)", flush=True)
    if worst_loss_name:
        print(f"    Plus grosse perte vs Qiskit : {worst_loss_name} "
              f"({worst_loss_pip}, {worst_loss_pct:+.1f}% CX)", flush=True)

    # ---------------------------------------------------------------
    # Compile time summary
    # ---------------------------------------------------------------
    proj_t = [_safe_float(r.get("compile_time_s")) for r in all_records
              if r.get("status") == "OK" and r["pipeline"] != "qiskit_opt3"]
    qisk_t = [_safe_float(r.get("compile_time_s")) for r in all_records
              if r.get("status") == "OK" and r["pipeline"] == "qiskit_opt3"]
    proj_t = [v for v in proj_t if v is not None]
    qisk_t = [v for v in qisk_t if v is not None]

    print(f"\n  Temps de compilation moyen :", flush=True)
    if proj_t:
        print(f"    Projet (tous pipelines) : {mean(proj_t):.2f}s", flush=True)
    if qisk_t:
        print(f"    Qiskit opt=3            : {mean(qisk_t):.2f}s", flush=True)
    if proj_t and qisk_t and mean(qisk_t) > 0:
        print(f"    Ratio                   : "
              f"{mean(proj_t) / mean(qisk_t):.1f}x", flush=True)


# ===================================================================
# Retry-errors mode
# ===================================================================

CSV_CLEAN = ROOT / "results" / "benchmark_final_clean.csv"
CSV_RETRY = ROOT / "results" / "benchmark_retry_pw.csv"
CSV_V2 = ROOT / "results" / "benchmark_final_v2.csv"


def load_csv(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def retry_errors():
    """Re-run only the (circuit, pipeline) pairs that had ERROR status."""
    if not CSV_CLEAN.exists():
        print(f"ERREUR: {CSV_CLEAN} introuvable. "
              f"Lancer d'abord benchmarks/analyze_final.py", flush=True)
        return

    clean_rows = load_csv(CSV_CLEAN)

    # Identify error pairs
    error_pairs: set[tuple[str, str]] = set()
    circuit_info_map: dict[str, dict] = {}
    for row in clean_rows:
        name = row["circuit_name"]
        if "ERROR" in row.get("status", ""):
            error_pairs.add((name, row["pipeline"]))
        # Keep circuit metadata
        if name not in circuit_info_map:
            circuit_info_map[name] = {
                "name": name,
                "category": row["category"],
                "n_qubits": int(row["n_qubits"]),
                "n_gates_before": int(row["n_gates_before"]),
                "n_cx_before": int(row["n_cx_before"]),
            }

    if not error_pairs:
        print("Aucune paire en ERROR trouvee.", flush=True)
        return

    # Group by circuit → list of pipelines to retry
    circuits_to_retry: dict[str, list[str]] = {}
    for name, pip in error_pairs:
        circuits_to_retry.setdefault(name, []).append(pip)

    n_circuits = len(circuits_to_retry)
    n_pairs = len(error_pairs)
    print(f"=== RETRY ERRORS ===", flush=True)
    print(f"Source : {CSV_CLEAN.name}", flush=True)
    print(f"Circuits en erreur : {n_circuits}", flush=True)
    print(f"Paires (circuit, pipeline) : {n_pairs}", flush=True)
    print(f"Workers : {N_WORKERS}", flush=True)
    print(f"Timeout : {TIMEOUT_S}s", flush=True)
    print(flush=True)

    for name in sorted(circuits_to_retry):
        pips = ",".join(sorted(circuits_to_retry[name]))
        info = circuit_info_map[name]
        print(f"  {name:<50} [{pips}]", flush=True)
    print(flush=True)

    # We need source_path info to reload circuits → reload via
    # load_all_circuit_paths and match by name
    print("Chargement des circuits...", flush=True)
    all_circuits = load_all_circuit_paths()
    all_by_name = {c["name"]: c for c in all_circuits}

    # Build retry tasks: each task = (circuit_info_with_path, [pipelines])
    retry_tasks = []
    for name, pips in circuits_to_retry.items():
        if name in all_by_name:
            retry_tasks.append((all_by_name[name], sorted(pips)))
        else:
            print(f"  WARNING: {name} introuvable dans les sources",
                  flush=True)

    if not retry_tasks:
        print("Aucun circuit a retester.", flush=True)
        return

    # Init retry CSV
    os.makedirs(CSV_RETRY.parent, exist_ok=True)
    with open(CSV_RETRY, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()

    # Run
    completed = 0
    total = len(retry_tasks)
    n_ok_total = 0
    n_err_total = 0

    with concurrent.futures.ProcessPoolExecutor(
            max_workers=N_WORKERS) as executor:
        futures = {
            executor.submit(process_one_circuit, ci, pips): (ci, pips)
            for ci, pips in retry_tasks
        }
        for future in concurrent.futures.as_completed(futures):
            ci, pips = futures[future]
            completed += 1
            try:
                results = future.result()
                save_results_batch(CSV_RETRY, results)
                ok = sum(1 for r in results if r["status"] == "OK")
                err = len(results) - ok
                n_ok_total += ok
                n_err_total += err
                print(f"\n[{completed}/{total}] {ci['name']} : "
                      f"{ok} OK, {err} ERR/TO", flush=True)
            except Exception as e:
                print(f"\n[{completed}/{total}] {ci['name']} : "
                      f"CRASH {e}", flush=True)
                n_err_total += len(pips)

    print(f"\n{'='*60}", flush=True)
    print(f"Retry termine : {n_ok_total} OK, {n_err_total} erreurs",
          flush=True)
    print(f"Resultats retry : {CSV_RETRY}", flush=True)

    # Merge: clean + retry → v2
    retry_rows = load_csv(CSV_RETRY)
    retry_keys = {(r["circuit_name"], r["pipeline"]) for r in retry_rows}

    merged = []
    replaced = 0
    for row in clean_rows:
        key = (row["circuit_name"], row["pipeline"])
        if key in retry_keys:
            replaced += 1
            continue  # skip — will be replaced by retry row
        merged.append(row)
    merged.extend(retry_rows)

    with open(CSV_V2, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in merged:
            writer.writerow(r)

    print(f"Merge : {replaced} lignes remplacees", flush=True)
    print(f"Fichier final : {CSV_V2} ({len(merged)} lignes)", flush=True)
    print(f"{'='*60}", flush=True)


# ===================================================================
# Main
# ===================================================================

def main():
    parser = argparse.ArgumentParser(description="Benchmark final PSC")
    parser.add_argument("--test", action="store_true",
                        help="Test rapide sur 3 circuits")
    parser.add_argument("--retry-errors", action="store_true",
                        help="Relancer uniquement les circuits en ERROR")
    args = parser.parse_args()

    if args.retry_errors:
        sys.setrecursionlimit(100_000)
        retry_errors()
        return

    sys.setrecursionlimit(100_000)

    print(f"=== BENCHMARK FINAL PSC ===", flush=True)
    print(f"Date : {datetime.now().strftime('%Y-%m-%d %H:%M')}", flush=True)
    print(f"Workers : {N_WORKERS}", flush=True)
    print(f"Timeout : {TIMEOUT_S}s", flush=True)
    print(f"Seuils : n_qubits <= {MAX_QUBITS}, n_cx <= {MAX_CX}", flush=True)
    print(flush=True)

    # ------------------------------------------------------------------
    # Load circuits
    # ------------------------------------------------------------------
    print("Chargement des circuits...", flush=True)
    all_circuits = load_all_circuit_paths()

    # Filter by size
    skipped: list[dict] = []
    testable: list[dict] = []
    for entry in all_circuits:
        if entry["n_qubits"] > MAX_QUBITS:
            entry["skip_reason"] = (f"n_qubits={entry['n_qubits']} "
                                    f"> {MAX_QUBITS}")
            skipped.append(entry)
        elif entry["n_cx_before"] > MAX_CX:
            entry["skip_reason"] = (f"n_cx={entry['n_cx_before']} "
                                    f"> {MAX_CX}")
            skipped.append(entry)
        else:
            testable.append(entry)

    if skipped:
        print(f"\nCircuits skippes ({len(skipped)}) :", flush=True)
        for e in skipped:
            print(f"  {e['name']:<45} n={e['n_qubits']:<3} "
                  f"cx={e['n_cx_before']:<5} "
                  f"RAISON: {e['skip_reason']}", flush=True)

    # Inventory
    cat_counts: dict[str, dict[str, int]] = {}
    for e in all_circuits:
        cat_counts.setdefault(e["category"], {"total": 0, "skip": 0, "test": 0})
        cat_counts[e["category"]]["total"] += 1
    for e in skipped:
        cat_counts[e["category"]]["skip"] += 1
    for e in testable:
        cat_counts[e["category"]]["test"] += 1

    if not args.test:
        print(f"\n{'Categorie':<12} | {'Total':>5} | {'Skip':>4} | {'Test':>4}",
              flush=True)
        print(f"{'-'*12}-+-{'-'*5}-+-{'-'*4}-+-{'-'*4}", flush=True)
        for cat in ["ML", "CT", "QAOA", "Trotter"]:
            c = cat_counts.get(cat, {"total": 0, "skip": 0, "test": 0})
            print(f"{cat:<12} | {c['total']:>5} | {c['skip']:>4} | "
                  f"{c['test']:>4}", flush=True)

    # Test mode: select 3 small circuits
    if args.test:
        testable = select_test_circuits(testable, n=3)
        print(f"\nMODE TEST : {len(testable)} circuits", flush=True)

    print(f"\nCircuits a benchmarker : {len(testable)}", flush=True)
    print(f"Pipelines : {PIPELINES}", flush=True)
    total_runs = len(testable) * len(PIPELINES)
    print(f"Total : {total_runs} runs", flush=True)
    if not args.test and total_runs > 0:
        # Rough estimate: ~60s average per run, divided by workers
        est_time = total_runs * 60 / N_WORKERS
        print(f"Temps estime : ~{est_time / 3600:.1f}h", flush=True)
    print(flush=True)

    if not testable:
        print("Aucun circuit a tester.", flush=True)
        return

    # ------------------------------------------------------------------
    # Init CSV (fresh file with header)
    # ------------------------------------------------------------------
    os.makedirs(CSV_PATH.parent, exist_ok=True)
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()

    # ------------------------------------------------------------------
    # Run benchmark
    # ------------------------------------------------------------------
    completed = 0
    total = len(testable)
    n_ok_total = 0
    n_err_total = 0

    with concurrent.futures.ProcessPoolExecutor(
            max_workers=N_WORKERS) as executor:

        futures = {
            executor.submit(process_one_circuit, ci): ci
            for ci in testable
        }

        for future in concurrent.futures.as_completed(futures):
            ci = futures[future]
            completed += 1
            try:
                results = future.result()
                save_results_batch(CSV_PATH, results)
                ok = sum(1 for r in results if r["status"] == "OK")
                to = sum(1 for r in results
                         if "TIMEOUT" in r.get("status", ""))
                err = len(results) - ok - to
                n_ok_total += ok
                n_err_total += to + err
                print(f"\n[{completed}/{total}] {ci['name']} : "
                      f"{ok} OK, {to} TIMEOUT, {err} ERR", flush=True)
            except Exception as e:
                print(f"\n[{completed}/{total}] {ci['name']} : "
                      f"CRASH {e}", flush=True)
                n_err_total += len(PIPELINES)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n{'='*60}", flush=True)
    print(f"Benchmark termine : {completed} circuits traites", flush=True)
    print(f"Runs OK: {n_ok_total}  |  Erreurs/Timeouts: {n_err_total}",
          flush=True)
    print(f"Resultats dans : {CSV_PATH}", flush=True)
    print(f"{'='*60}", flush=True)

    if args.test:
        total_expected = len(testable) * len(PIPELINES)
        if n_ok_total == total_expected:
            print(f"\nTEST RAPIDE : {n_ok_total}/{total_expected} OK "
                  f"-- benchmark fonctionnel", flush=True)
            print(f"\nPour lancer le benchmark complet :", flush=True)
            print(f"  python -m benchmarks.benchmark_final", flush=True)
        else:
            print(f"\nTEST RAPIDE : {n_ok_total}/{total_expected} OK "
                  f"-- {total_expected - n_ok_total} echecs, "
                  f"diagnostiquer avant le benchmark complet", flush=True)
        return

    # Full statistics
    print(f"\n{'='*72}", flush=True)
    print("  STATISTIQUES AGREGEES", flush=True)
    print(f"{'='*72}", flush=True)
    compute_and_print_statistics(CSV_PATH)


if __name__ == "__main__":
    mp.freeze_support()
    main()
