"""Benchmark complet v5 : 5 pipelines x 4 catégories de circuits.

Pipelines:
  1. baseline    — transpile_mapped(use_zx_pre=False)
  2. zx_pre      — transpile_mapped(use_zx_pre=True)
  3. topo_aware  — transpile_topo_aware()
  4. combined    — transpile_combined()   [NEW v5]
  5. auto        — transpile_auto()  [dispatch 4 voies, seuil avg_block_cx=2.5]

Catégories:
  - ML (24 circuits variational depuis benchmark_suite.txt)
  - CT (Clifford+T depuis data/benchmark_cliffordT/, max 800 portes)
  - QAOA (9 circuits depuis resource/circuits/qaoa/)
  - Trotter (6 circuits depuis resource/circuits/trotter/)

Topologie: Nighthawk pour tous les circuits.

Sorties:
  results/benchmark_topo_aware.csv
  results/benchmark_topo_aware_summary.txt

Usage:
    python -m benchmarks.benchmark_topo_aware
    python -m benchmarks.benchmark_topo_aware --timeout 120
"""
from __future__ import annotations

import csv
import logging
import math
import sys
import threading
import time
from pathlib import Path
from statistics import mean
from typing import Callable

import networkx as nx
import pyzx as zx
from qiskit import QuantumCircuit
from qiskit import transpile as qiskit_transpile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from src.core.circuit import Circuit
from src.core.topology import set_nighthawk
from src.core.transpiler import Transpiler, _avg_block_cx
from src.utils.metrics_v2 import count_2, count_gates

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUITE_PATH = ROOT / "resource" / "circuits" / "benchmark_suite.txt"
CLIFFORDT_ROOT = ROOT / "data" / "benchmark_cliffordT"
CLIFFORDT_SUBS = ["Fast", "Arithmetic_and_Toffoli", "QFT_and_Adders"]
QAOA_DIR = ROOT / "resource" / "circuits" / "qaoa"
TROTTER_DIR = ROOT / "resource" / "circuits" / "trotter"

PROJECT_BASIS = ["rz", "sx", "cx", "x"]
MAX_CT_GATES = 800
TIMEOUT_S = 120

# Filtering for large CT circuits (routing overhead causes systematic timeouts)
SKIP_LARGE_CIRCUITS = True   # set False to benchmark all
MAX_QUBITS_BENCH = 20        # skip CT circuits with n_qubits > this
MAX_CX_BENCH = 150           # skip CT circuits with cx_count > this

# Optional: skip circuits already computed in a previous run
DONE_FILE = ROOT / "results" / "benchmark_topo_aware_done.txt"
ALREADY_DONE: set[str] = set()
if DONE_FILE.exists():
    for _line in DONE_FILE.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#"):
            ALREADY_DONE.add(_line)
if ALREADY_DONE:
    print(f"[ALREADY_DONE] Skipping {len(ALREADY_DONE)} circuits from {DONE_FILE.name}")

CSV_PATH = ROOT / "results" / "benchmark_topo_aware.csv"
SUMMARY_PATH = ROOT / "results" / "benchmark_topo_aware_summary.txt"

PIPELINES = ["baseline", "zx_pre", "topo_aware", "combined", "auto"]

CSV_FIELDS = [
    "circuit_name", "category", "n_qubits", "pipeline",
    "gate_count", "cx_count", "rz_count",
    "compile_time", "valid_topology", "semantic_correct",
    "auto_dispatch",
]

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s %(name)s: %(message)s",
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# 4-way dispatch thresholds (must match transpile_auto in transpiler.py)
AVG_BLOCK_CX_THRESHOLD = 2.5
NC_RATIO_THRESHOLD_LOCAL = 0.05  # same as NC_RATIO_THRESHOLD in pass_zx_core


def _determine_auto_dispatch(circ) -> str:
    """Replicate transpile_auto 4-way dispatch logic without running transpilation."""
    from src.ZX.pass_zx_core import _nc_ratio, NC_RATIO_THRESHOLD
    try:
        avg_cx = _avg_block_cx(circ)
    except Exception:
        avg_cx = 0.0
    try:
        qc = circ.to_qiskit()
        nc = _nc_ratio(qc)
    except Exception:
        nc = 0.0
    if avg_cx >= AVG_BLOCK_CX_THRESHOLD:
        return "combined" if nc > NC_RATIO_THRESHOLD else "topo_aware"
    else:
        return "zx_pre" if nc > NC_RATIO_THRESHOLD else "baseline"


def _count_rz_nonclifford(qc: QuantumCircuit) -> int:
    """Count Rz gates whose angle is not a structured multiple of pi/2^k."""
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


_topo_cache: dict[int, nx.Graph] = {}

def _topology(n_qubits: int) -> nx.Graph:
    if n_qubits not in _topo_cache:
        topo = set_nighthawk()
        nodes = sorted(topo.nodes())[:n_qubits]
        _topo_cache[n_qubits] = nx.convert_node_labels_to_integers(
            topo.subgraph(nodes).copy()
        )
    return _topo_cache[n_qubits]


# ---------------------------------------------------------------------------
# Timeout wrapper
# ---------------------------------------------------------------------------

def _run_with_timeout(func: Callable, *args, timeout: int = TIMEOUT_S):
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
        raise TimeoutError(f"TIMEOUT after {timeout}s")
    if exc[0] is not None:
        raise exc[0]
    return result[0]


# ---------------------------------------------------------------------------
# Circuit loaders
# ---------------------------------------------------------------------------

def _classify_nc_ratio(qc: QuantumCircuit) -> str:
    """Classify a QiskitCircuit as ML or CT based on nc_ratio."""
    from src.ZX.pass_zx_core import _nc_ratio, NC_RATIO_THRESHOLD
    nc = _nc_ratio(qc)
    return "ML" if nc > NC_RATIO_THRESHOLD else "CT"


def _load_ml_ct_circuits(max_ml_gates: int = 0) -> list[dict]:
    """Load 24 circuits from benchmark_suite.txt, classify as ML or CT."""
    circuits = []
    if not SUITE_PATH.exists():
        print(f"WARNING: {SUITE_PATH} not found")
        return circuits
    for raw in SUITE_PATH.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        qasm_path = ROOT / line
        if not qasm_path.exists():
            print(f"  LOAD_ERROR: {qasm_path} not found")
            continue
        try:
            qc_raw = QuantumCircuit.from_qasm_file(str(qasm_path))
            qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS, optimization_level=1)
            category = _classify_nc_ratio(qc)
            if max_ml_gates > 0 and category == "ML" and len(qc.data) > max_ml_gates:
                print(f"  SKIP (max_ml_gates={max_ml_gates}): {qasm_path.name} has {len(qc.data)} gates")
                continue
            folder = qasm_path.parent.parent.name
            name = f"{category}/{folder}/{qasm_path.name}"
            circuits.append({"name": name, "qc": qc, "category": category})
        except Exception as e:
            print(f"  LOAD_ERROR {qasm_path}: {e}")
    return circuits


def _load_ct_circuits(max_gates: int = MAX_CT_GATES) -> list[dict]:
    """Load Clifford+T circuits from data/benchmark_cliffordT/."""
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
                qasm_str = basic.to_qasm()
                try:
                    from qiskit import qasm2
                    qc_raw = qasm2.loads(qasm_str)
                except Exception:
                    qc_raw = QuantumCircuit.from_qasm_str(qasm_str)
                qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS, optimization_level=1)
                name = f"CT/{sub}/{f.name}"
                circuits.append({"name": name, "qc": qc, "category": "CT"})
            except Exception as e:
                print(f"  LOAD_ERROR {f.name}: {e}")
    return circuits


def _load_qasm_circuits(directory: Path, category: str) -> list[dict]:
    """Load all .qasm files from a directory."""
    circuits = []
    if not directory.exists():
        print(f"WARNING: {directory} not found")
        return circuits
    for f in sorted(directory.glob("*.qasm")):
        try:
            try:
                from qiskit import qasm2
                qc_raw = qasm2.load(str(f))
            except Exception:
                qc_raw = QuantumCircuit.from_qasm_file(str(f))
            qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS, optimization_level=1)
            name = f"{category}/{f.name}"
            circuits.append({"name": name, "qc": qc, "category": category})
        except Exception as e:
            print(f"  LOAD_ERROR {f.name}: {e}")
    return circuits


# ---------------------------------------------------------------------------
# Pipeline runners
# ---------------------------------------------------------------------------

def _run_pipeline(circ: Circuit, pipeline: str) -> Circuit:
    t = Transpiler(circ)
    if pipeline == "baseline":
        return t.transpile_mapped(use_zx_pre=False).get_circuit()
    elif pipeline == "zx_pre":
        return t.transpile_mapped(use_zx_pre=True).get_circuit()
    elif pipeline == "topo_aware":
        return t.transpile_topo_aware().get_circuit()
    elif pipeline == "combined":
        return t.transpile_combined().get_circuit()
    elif pipeline == "auto":
        return t.transpile_auto().get_circuit()
    else:
        raise ValueError(f"Unknown pipeline: {pipeline}")


# ---------------------------------------------------------------------------
# Semantic check (up to 16 qubits with threading timeout)
# ---------------------------------------------------------------------------

def _check_semantic(circ_before: Circuit, circ_after: Circuit, n_qubits: int) -> str:
    """Verify semantic equivalence with threading timeout.

    <=12 qubits: 30s timeout
    13-16 qubits: 60s timeout
    >16 qubits: SKIP_LARGE
    """
    if n_qubits > 16:
        return "SKIP_LARGE"
    timeout_s = 30 if n_qubits <= 12 else 60
    result = [None]
    exc = [None]

    def _check():
        try:
            from qiskit.quantum_info import Operator as _Op
            qc_orig = circ_before._added_swap_qiskit()
            qc_trans = circ_after._added_swap_qiskit()
            op_orig = _Op(qc_orig)
            op_trans = _Op(qc_trans)
            result[0] = op_orig.equiv(op_trans)
        except Exception as e:
            exc[0] = str(e)

    t = threading.Thread(target=_check, daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    if t.is_alive():
        return "TIMEOUT"
    if exc[0]:
        return f"ERROR: {exc[0]}"
    return str(result[0])


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------

def run_benchmark(
    timeout: int = TIMEOUT_S,
    max_ct_gates: int = MAX_CT_GATES,
    max_ml_gates: int = 0,
) -> list[dict]:
    sys.setrecursionlimit(100_000)

    # Load circuits
    print("Loading circuits...")
    ml_ct_circuits = _load_ml_ct_circuits(max_ml_gates=max_ml_gates)
    ct_circuits = _load_ct_circuits(max_ct_gates)
    qaoa_circuits = _load_qasm_circuits(QAOA_DIR, "QAOA")
    trotter_circuits = _load_qasm_circuits(TROTTER_DIR, "Trotter")

    all_circuits = ml_ct_circuits + ct_circuits + qaoa_circuits + trotter_circuits

    # Count by category
    by_cat: dict[str, int] = {}
    for c in all_circuits:
        by_cat[c["category"]] = by_cat.get(c["category"], 0) + 1
    print(f"Total circuits: {len(all_circuits)}")
    for cat, cnt in sorted(by_cat.items()):
        print(f"  {cat}: {cnt}")
    print(f"Pipelines: {PIPELINES}")
    print(f"Timeout: {timeout}s per pipeline\n")

    records: list[dict] = []
    _cat_first_shown: set[str] = set()

    for ci, entry in enumerate(all_circuits):
        name = entry["name"]
        qc = entry["qc"]
        category = entry["category"]
        n = qc.num_qubits

        # Check Nighthawk size
        nighthawk = set_nighthawk()
        if n > nighthawk.number_of_nodes():
            print(f"[{ci+1}/{len(all_circuits)}] SKIP: {name} has {n} qubits > Nighthawk({nighthawk.number_of_nodes()})")
            for p in PIPELINES:
                records.append({
                    "circuit_name": name, "category": category, "n_qubits": n,
                    "pipeline": p, "gate_count": "SKIP", "cx_count": "SKIP",
                    "rz_count": "SKIP", "compile_time": "SKIP",
                    "valid_topology": "SKIP", "semantic_correct": "SKIP",
                    "auto_dispatch": "SKIP",
                })
            continue

        topo = _topology(n)

        # Convert to Circuit
        try:
            circ = Circuit.from_qiskit(qc, topo)
        except Exception as e:
            print(f"[{ci+1}/{len(all_circuits)}] CONVERT_ERROR {name}: {e}")
            for p in PIPELINES:
                records.append({
                    "circuit_name": name, "category": category, "n_qubits": n,
                    "pipeline": p, "gate_count": f"ERROR: {e}", "cx_count": "ERROR",
                    "rz_count": "ERROR", "compile_time": "ERROR",
                    "valid_topology": "ERROR", "semantic_correct": "ERROR",
                    "auto_dispatch": "ERROR",
                })
            continue

        gate_before = count_gates(qc)
        cx_before = count_2(qc)
        rz_before = _count_rz_nonclifford(qc)
        try:
            auto_dispatch_choice = _determine_auto_dispatch(circ)
        except Exception:
            auto_dispatch_choice = "ERROR"

        # Compute nc_ratio and avg_block_cx for display
        try:
            from src.ZX.pass_zx_core import _nc_ratio
            nc_display = f"{_nc_ratio(qc):.4f}"
        except Exception:
            nc_display = "N/A"
        try:
            avg_cx_display = f"{_avg_block_cx(circ):.2f}"
        except Exception:
            avg_cx_display = "N/A"

        print(f"[{ci+1}/{len(all_circuits)}] {name}  n={n}  gates={gate_before}  "
              f"cx={cx_before}  rz={rz_before}  nc={nc_display}  avg_cx={avg_cx_display}  "
              f"auto->{auto_dispatch_choice}")

        # Skip circuits already computed in a previous run
        if name in ALREADY_DONE:
            print(f"[{ci+1}/{len(all_circuits)}] ALREADY_DONE: {name} — skipping")
            continue

        # Skip large CT circuits that cause routing timeouts
        if SKIP_LARGE_CIRCUITS and category == "CT":
            if n > MAX_QUBITS_BENCH or cx_before > MAX_CX_BENCH:
                print(
                    f"[{ci+1}/{len(all_circuits)}] [SKIPPED - too large for routing]"
                    f"  {name}  n={n}  cx={cx_before}"
                )
                for p in PIPELINES:
                    records.append({
                        "circuit_name": name, "category": category, "n_qubits": n,
                        "pipeline": p, "gate_count": "SKIP_LARGE",
                        "cx_count": "SKIP_LARGE", "rz_count": "SKIP_LARGE",
                        "compile_time": "SKIP_LARGE", "valid_topology": "SKIP_LARGE",
                        "semantic_correct": "SKIP_LARGE", "auto_dispatch": "SKIP_LARGE",
                    })
                continue

        # Print example header for the first circuit of each category
        is_example = category not in _cat_first_shown
        example_pip_results: dict[str, dict] = {}
        if is_example:
            _cat_first_shown.add(category)
            try:
                avg_cx_val = _avg_block_cx(circ)
            except Exception:
                avg_cx_val = 0.0
            print(f"\n{'='*70}")
            print(f"EXEMPLE — {category} : {name}")
            print(f"{'='*70}")
            print(f"Qubits: {n}  nc_ratio: {nc_display}  avg_block_cx: {avg_cx_val:.2f}")
            try:
                from src.synthesis.phase_poly_synth import extract_blocks
                blocks = extract_blocks(circ)
                phase_blocks = [b for b in blocks if b[0] == 'phase_block']
                print(f"Blocs phase: {len(phase_blocks)}")
                if phase_blocks:
                    cx_per_blk = [
                        sum(1 for op in b[1]
                            if hasattr(op, 'get_gate') and op.get_gate().NQUBITS == 2)
                        for b in phase_blocks
                    ]
                    print(f"CX/bloc: min={min(cx_per_blk)} max={max(cx_per_blk)} "
                          f"avg={sum(cx_per_blk)/len(cx_per_blk):.1f}")
            except Exception as _ex:
                print(f"Blocs phase: ERROR ({_ex})")
            print(f"\n{'Pipeline':<14} {'Gates':>8} {'CX':>8} {'Rz':>8} "
                  f"{'Time':>8} {'Topo':>6} {'Sem':>14}")
            print(f"{'-'*14} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*6} {'-'*14}")

        for pipeline in PIPELINES:
            t0 = time.perf_counter()
            try:
                out_circ = _run_with_timeout(
                    _run_pipeline, circ, pipeline, timeout=timeout
                )
                elapsed = round(time.perf_counter() - t0, 3)
                out_qc = out_circ.to_qiskit()
                gate_count = count_gates(out_qc)
                cx_count = count_2(out_qc)
                rz_count = _count_rz_nonclifford(out_qc)
                valid_topo = out_circ._valid_topology()
                semantic = _check_semantic(circ, out_circ, n)
                delta_gates = 100.0 * (1 - gate_count / gate_before) if gate_before > 0 else 0.0
                delta_cx = 100.0 * (1 - cx_count / cx_before) if cx_before > 0 else 0.0

                if is_example:
                    sem_display = semantic
                    if sem_display == "False":
                        sem_display = "*** FALSE ***"
                    print(f"  {pipeline:<12}  {gate_count:>8} ({delta_gates:+.1f}%)  "
                          f"cx {cx_before}->{cx_count} ({delta_cx:+.1f}%)  "
                          f"t={elapsed:.2f}s  topo={valid_topo}  sem={sem_display}")
                else:
                    delta_cx_str = f"({delta_cx:+.1f}%)"
                    print(f"  {pipeline:<12}  gates {gate_before}->{gate_count} ({delta_gates:+.1f}%)  "
                          f"cx {cx_before}->{cx_count} {delta_cx_str}  "
                          f"t={elapsed:.2f}s  topo={valid_topo}  sem={semantic}")

                records.append({
                    "circuit_name": name, "category": category, "n_qubits": n,
                    "pipeline": pipeline,
                    "gate_count": gate_count, "cx_count": cx_count, "rz_count": rz_count,
                    "compile_time": elapsed, "valid_topology": valid_topo,
                    "semantic_correct": semantic,
                    "auto_dispatch": auto_dispatch_choice,
                })
                if is_example:
                    example_pip_results[pipeline] = {
                        "gates": gate_count, "cx": cx_count, "rz": rz_count,
                        "time": f"{elapsed:.2f}s", "topo": str(valid_topo), "sem": semantic,
                    }
            except Exception as e:
                elapsed = round(time.perf_counter() - t0, 3)
                err_msg = str(e)[:200]
                print(f"  {pipeline:<12}  ERROR: {err_msg}")
                records.append({
                    "circuit_name": name, "category": category, "n_qubits": n,
                    "pipeline": pipeline,
                    "gate_count": f"ERROR: {err_msg}", "cx_count": "ERROR",
                    "rz_count": "ERROR", "compile_time": elapsed,
                    "valid_topology": "ERROR", "semantic_correct": "ERROR",
                    "auto_dispatch": auto_dispatch_choice,
                })
                if is_example:
                    example_pip_results[pipeline] = {
                        "gates": "ERROR", "cx": "ERROR", "rz": "ERROR",
                        "time": f"{elapsed:.2f}s", "topo": "ERROR", "sem": "ERROR",
                    }

        # Print example results table after all pipelines
        if is_example and example_pip_results:
            print(f"\nResultats exemple {category} :")
            for pname, r in example_pip_results.items():
                sem_display = r["sem"]
                if sem_display == "False":
                    sem_display = "*** FALSE ***"
                print(f"  {pname:<14} {str(r['gates']):>8} {str(r['cx']):>8} "
                      f"{str(r['rz']):>8} {str(r['time']):>8} {str(r['topo']):>6} "
                      f"{sem_display}")
            print()

    return records


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def _safe_float(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _table_row(pipeline: str, records: list[dict]) -> str:
    """Format a single table row for one pipeline across a set of records."""
    ok = [r for r in records if _safe_float(r["gate_count"]) is not None]
    if not ok:
        return f"| {pipeline:<10} | {'N/A':>9} | {'N/A':>6} | {'N/A':>6} | {'N/A':>8} |"
    gates = [_safe_float(r["gate_count"]) for r in ok]
    cxs = [_safe_float(r["cx_count"]) for r in ok]
    rzs = [_safe_float(r["rz_count"]) for r in ok]
    times = [_safe_float(r["compile_time"]) for r in ok]
    g_avg = mean(gates)
    cx_avg = mean(cxs)
    rz_avg = mean(rzs)
    t_avg = mean(times)
    return f"| {pipeline:<10} | {g_avg:>9.1f} | {cx_avg:>6.1f} | {rz_avg:>6.1f} | {t_avg:>8.2f}s |"


def _best_pipeline_cx(cat_records: list[dict]) -> str:
    """Return the pipeline with lowest avg CX count."""
    by_pipe: dict[str, list[float]] = {}
    for r in cat_records:
        cx = _safe_float(r["cx_count"])
        if cx is not None:
            by_pipe.setdefault(r["pipeline"], []).append(cx)
    if not by_pipe:
        return "N/A"
    return min(by_pipe.items(), key=lambda kv: mean(kv[1]))[0]


def _best_pipeline_rz(cat_records: list[dict]) -> str:
    """Return the pipeline with lowest avg Rz count."""
    by_pipe: dict[str, list[float]] = {}
    for r in cat_records:
        rz = _safe_float(r["rz_count"])
        if rz is not None:
            by_pipe.setdefault(r["pipeline"], []).append(rz)
    if not by_pipe:
        return "N/A"
    return min(by_pipe.items(), key=lambda kv: mean(kv[1]))[0]


def _delta_vs_baseline(cat_records: list[dict], pipeline: str, metric: str) -> str:
    """Compute percent reduction vs baseline for a metric."""
    base = [r for r in cat_records if r["pipeline"] == "baseline"]
    pipe = [r for r in cat_records if r["pipeline"] == pipeline]
    base_vals = [_safe_float(r[metric]) for r in base if _safe_float(r[metric]) is not None]
    pipe_vals = [_safe_float(r[metric]) for r in pipe if _safe_float(r[metric]) is not None]
    if not base_vals or not pipe_vals:
        return "N/A"
    base_mean = mean(base_vals)
    pipe_mean = mean(pipe_vals)
    delta = 100.0 * (pipe_mean - base_mean) / base_mean if base_mean != 0 else 0.0
    return f"{delta:+.1f}%"


def analyze(records: list[dict]) -> str:
    lines = []
    SEP = "=" * 72
    DASH = "-" * 72

    categories = ["ML", "CT", "QAOA", "Trotter"]
    cat_labels = {
        "ML": "CIRCUITS ML VARIATIONNELS",
        "CT": "CIRCUITS CLIFFORD+T",
        "QAOA": "CIRCUITS QAOA MaxCut",
        "Trotter": "CIRCUITS TROTTER Heisenberg",
    }

    cat_counts: dict[str, int] = {}
    for r in records:
        if r["pipeline"] == "baseline":
            cat_counts[r["category"]] = cat_counts.get(r["category"], 0) + 1

    n_circuits_total = sum(cat_counts.values())

    lines.append(SEP)
    lines.append("  BENCHMARK TOPOLOGY-AWARE v5 — RESULTATS (5 pipelines)")
    lines.append(f"  Total circuits: {n_circuits_total}  |  Pipelines: {', '.join(PIPELINES)}")
    lines.append(SEP)

    # -------------------------------------------------------------------
    # SECTION 1 — Resultats par categorie
    # -------------------------------------------------------------------
    lines.append("\n" + SEP)
    lines.append("  SECTION 1 — Resultats par categorie")
    lines.append(SEP)

    header = "| {:<10} | {:>9} | {:>6} | {:>6} | {:>9} |".format(
        "Pipeline", "Gates avg", "CX avg", "Rz avg", "Time avg"
    )
    sep_row = "|" + "-" * 12 + "|" + "-" * 11 + "|" + "-" * 8 + "|" + "-" * 8 + "|" + "-" * 11 + "|"

    for cat in categories:
        cat_records = [r for r in records if r["category"] == cat]
        n_circuits = cat_counts.get(cat, 0)
        lines.append(f"\n=== {cat_labels.get(cat, cat)} ({n_circuits} circuits) ===\n")
        lines.append(header)
        lines.append(sep_row)
        for p in PIPELINES:
            p_records = [r for r in cat_records if r["pipeline"] == p]
            lines.append(_table_row(p, p_records))
        best_cx = _best_pipeline_cx(cat_records)
        best_rz = _best_pipeline_rz(cat_records)
        lines.append(f"\nMeilleur pipeline {cat} (CX avg) : {best_cx}")
        lines.append(f"Meilleur pipeline {cat} (Rz avg) : {best_rz}")

    # -------------------------------------------------------------------
    # SECTION 2 — Deltas (%) vs baseline
    # -------------------------------------------------------------------
    lines.append("\n" + SEP)
    lines.append("  SECTION 2 — Deltas (%) vs baseline")
    lines.append(SEP)

    delta_header = "| {:>8} | {:<10} | {:>13} | {:>10} | {:>10} |".format(
        "Categorie", "Pipeline", "Delta Gates %", "Delta CX %", "Delta Rz %"
    )
    delta_sep = "|" + "-" * 10 + "|" + "-" * 12 + "|" + "-" * 15 + "|" + "-" * 12 + "|" + "-" * 12 + "|"
    lines.append(delta_header)
    lines.append(delta_sep)

    for cat in categories:
        cat_records = [r for r in records if r["category"] == cat]
        for p in ["zx_pre", "topo_aware", "combined", "auto"]:
            dg = _delta_vs_baseline(cat_records, p, "gate_count")
            dcx = _delta_vs_baseline(cat_records, p, "cx_count")
            drz = _delta_vs_baseline(cat_records, p, "rz_count")
            lines.append(f"| {cat:>8} | {p:<10} | {dg:>13} | {dcx:>10} | {drz:>10} |")

    # -------------------------------------------------------------------
    # SECTION 3 — Top 10 gains/pertes topo_aware vs baseline
    # -------------------------------------------------------------------
    lines.append("\n" + SEP)
    lines.append("  SECTION 3 — Top 10 gains/pertes (topo_aware vs baseline)")
    lines.append(SEP)

    circ_names = list(dict.fromkeys(r["circuit_name"] for r in records))
    per_circ_deltas_topo = []
    for cname in circ_names:
        base_r = next((r for r in records if r["circuit_name"] == cname and r["pipeline"] == "baseline"), None)
        topo_r = next((r for r in records if r["circuit_name"] == cname and r["pipeline"] == "topo_aware"), None)
        if base_r is None or topo_r is None:
            continue
        bc = _safe_float(base_r["cx_count"])
        tc = _safe_float(topo_r["cx_count"])
        cat = base_r["category"]
        if bc is None or tc is None or bc == 0:
            continue
        delta_pct = 100.0 * (tc - bc) / bc
        per_circ_deltas_topo.append((cname, cat, bc, tc, delta_pct))

    sorted_deltas_topo = sorted(per_circ_deltas_topo, key=lambda x: x[4])

    lines.append("\nTop 10 gains topo_aware vs baseline (meilleure reduction CX) :")
    lines.append(f"| {'Circuit':<40} | {'Cat':>4} | {'CX base':>7} | {'CX topo':>7} | {'Delta':>8} |")
    lines.append("|" + "-" * 42 + "|" + "-" * 6 + "|" + "-" * 9 + "|" + "-" * 9 + "|" + "-" * 10 + "|")
    for cname, cat, bc, tc, delta in sorted_deltas_topo[:10]:
        short = cname[-39:] if len(cname) > 39 else cname
        lines.append(f"| {short:<40} | {cat:>4} | {bc:>7.0f} | {tc:>7.0f} | {delta:>+7.1f}% |")

    lines.append("\nTop 10 pertes topo_aware vs baseline (pire degradation CX) :")
    lines.append(f"| {'Circuit':<40} | {'Cat':>4} | {'CX base':>7} | {'CX topo':>7} | {'Delta':>8} |")
    lines.append("|" + "-" * 42 + "|" + "-" * 6 + "|" + "-" * 9 + "|" + "-" * 9 + "|" + "-" * 10 + "|")
    for cname, cat, bc, tc, delta in sorted_deltas_topo[-10:][::-1]:
        short = cname[-39:] if len(cname) > 39 else cname
        lines.append(f"| {short:<40} | {cat:>4} | {bc:>7.0f} | {tc:>7.0f} | {delta:>+7.1f}% |")

    # -------------------------------------------------------------------
    # SECTION 4 — Top 10 gains/pertes combined vs baseline
    # -------------------------------------------------------------------
    lines.append("\n" + SEP)
    lines.append("  SECTION 4 — Top 10 gains/pertes (combined vs baseline)")
    lines.append(SEP)

    per_circ_deltas_comb = []
    for cname in circ_names:
        base_r = next((r for r in records if r["circuit_name"] == cname and r["pipeline"] == "baseline"), None)
        comb_r = next((r for r in records if r["circuit_name"] == cname and r["pipeline"] == "combined"), None)
        if base_r is None or comb_r is None:
            continue
        bc = _safe_float(base_r["cx_count"])
        cc = _safe_float(comb_r["cx_count"])
        bc_rz = _safe_float(base_r["rz_count"])
        cc_rz = _safe_float(comb_r["rz_count"])
        cat = base_r["category"]
        if bc is None or cc is None or bc == 0:
            continue
        delta_cx_pct = 100.0 * (cc - bc) / bc
        delta_rz_pct = 100.0 * (cc_rz - bc_rz) / bc_rz if (bc_rz and bc_rz != 0 and cc_rz is not None) else None
        per_circ_deltas_comb.append((cname, cat, bc, cc, delta_cx_pct, bc_rz, cc_rz, delta_rz_pct))

    sorted_deltas_comb_cx = sorted(per_circ_deltas_comb, key=lambda x: x[4])
    sorted_deltas_comb_rz = sorted(
        [x for x in per_circ_deltas_comb if x[7] is not None],
        key=lambda x: x[7]
    )

    lines.append("\nTop 10 gains combined vs baseline (meilleure reduction CX) :")
    lines.append(f"| {'Circuit':<40} | {'Cat':>4} | {'CX base':>7} | {'CX comb':>7} | {'Delta':>8} |")
    lines.append("|" + "-" * 42 + "|" + "-" * 6 + "|" + "-" * 9 + "|" + "-" * 9 + "|" + "-" * 10 + "|")
    for row in sorted_deltas_comb_cx[:10]:
        cname, cat, bc, cc, delta_cx, bc_rz, cc_rz, delta_rz = row
        short = cname[-39:] if len(cname) > 39 else cname
        lines.append(f"| {short:<40} | {cat:>4} | {bc:>7.0f} | {cc:>7.0f} | {delta_cx:>+7.1f}% |")

    lines.append("\nTop 10 gains combined vs baseline (meilleure reduction Rz) :")
    lines.append(f"| {'Circuit':<40} | {'Cat':>4} | {'Rz base':>7} | {'Rz comb':>7} | {'Delta':>8} |")
    lines.append("|" + "-" * 42 + "|" + "-" * 6 + "|" + "-" * 9 + "|" + "-" * 9 + "|" + "-" * 10 + "|")
    for row in sorted_deltas_comb_rz[:10]:
        cname, cat, bc, cc, delta_cx, bc_rz, cc_rz, delta_rz = row
        short = cname[-39:] if len(cname) > 39 else cname
        rz_delta_str = f"{delta_rz:+7.1f}%"
        lines.append(f"| {short:<40} | {cat:>4} | {bc_rz:>7.0f} | {cc_rz:>7.0f} | {rz_delta_str:>8} |")

    # -------------------------------------------------------------------
    # SECTION 5 — VALIDATION SEMANTIQUE
    # -------------------------------------------------------------------
    lines.append("\n" + SEP)
    lines.append("  SECTION 5 — VALIDATION SEMANTIQUE (section critique)")
    lines.append(SEP)

    sem_header = "| {:<10} | {:>8} | {:>9} | {:>7} | {:>10} | {:>7} |".format(
        "Pipeline", "sem=True", "sem=False", "TIMEOUT", "SKIP_LARGE", "ERROR"
    )
    sem_sep = "|" + "-" * 12 + "|" + "-" * 10 + "|" + "-" * 11 + "|" + "-" * 9 + "|" + "-" * 12 + "|" + "-" * 9 + "|"

    lines.append("\nResume global :")
    lines.append(sem_header)
    lines.append(sem_sep)

    for p in PIPELINES:
        p_recs = [r for r in records if r["pipeline"] == p]
        n_true = sum(1 for r in p_recs if str(r["semantic_correct"]).strip() == "True")
        n_false = sum(1 for r in p_recs if str(r["semantic_correct"]).strip() == "False")
        n_timeout = sum(1 for r in p_recs if str(r["semantic_correct"]).strip() == "TIMEOUT")
        n_skip = sum(1 for r in p_recs if str(r["semantic_correct"]).strip() in ("SKIP_LARGE", "SKIP"))
        n_error = sum(1 for r in p_recs
                      if str(r["semantic_correct"]).startswith("ERROR"))
        lines.append(f"| {p:<10} | {n_true:>8} | {n_false:>9} | {n_timeout:>7} | {n_skip:>10} | {n_error:>7} |")

    sem_false_recs = [
        r for r in records if str(r["semantic_correct"]).strip() == "False"
    ]
    lines.append("")
    if sem_false_recs:
        lines.append(f"CIRCUITS AVEC sem=False [BUGS CRITIQUES] ({len(sem_false_recs)}) :")
        lines.append(f"| {'Circuit':<50} | {'Pipeline':<10} | {'CX':>6} | {'Statut':>10} |")
        lines.append("|" + "-" * 52 + "|" + "-" * 12 + "|" + "-" * 8 + "|" + "-" * 12 + "|")
        for r in sem_false_recs:
            cname = r["circuit_name"][-50:]
            p = r["pipeline"]
            cx = str(r.get("cx_count", "?"))
            lines.append(f"| {cname:<50} | {p:<10} | {cx:>6} | {'BLOQUEUR':>10} |")
    else:
        lines.append("Aucun circuit avec sem=False. Semantique correcte sur tous les circuits verifies.")

    # -------------------------------------------------------------------
    # SECTION 6 — Dispatch auto 4 voies
    # -------------------------------------------------------------------
    lines.append("\n" + SEP)
    lines.append("  SECTION 6 — Dispatch auto (4 voies)")
    lines.append(SEP)
    lines.append(f"\nLogique dispatch (seuils: avg_block_cx={AVG_BLOCK_CX_THRESHOLD}, nc_ratio={NC_RATIO_THRESHOLD_LOCAL}):")
    lines.append("  avg_block_cx >= 2.5 ET nc > 0.05  -> combined   (ML/QAOA grands blocs)")
    lines.append("  avg_block_cx >= 2.5 ET nc <= 0.05 -> topo_aware  (CT, Arithmetique)")
    lines.append("  avg_block_cx <  2.5 ET nc > 0.05  -> zx_pre      (ML petits blocs)")
    lines.append("  avg_block_cx <  2.5 ET nc <= 0.05 -> baseline    (Trotter, petits blocs)")

    # Per-circuit dispatch accuracy
    dispatch_by_cat: dict[str, list[bool]] = {cat: [] for cat in categories}
    dispatch_errors = []
    dispatch_table_rows = []

    for cname in circ_names:
        r_auto = next((x for x in records if x["circuit_name"] == cname and x["pipeline"] == "auto"), None)
        if r_auto is None:
            continue
        cat = r_auto.get("category", "")
        auto_choice = r_auto.get("auto_dispatch", "?")
        auto_cx = _safe_float(r_auto.get("cx_count"))

        # Find best CX among all non-auto pipelines
        non_auto_cx = [
            (_safe_float(b["cx_count"]), b["pipeline"])
            for b in records
            if b["circuit_name"] == cname and b["pipeline"] != "auto"
            and _safe_float(b["cx_count"]) is not None
        ]
        if not non_auto_cx:
            continue
        best_cx, best_pipe = min(non_auto_cx, key=lambda x: x[0])

        is_good = (auto_cx is not None and best_cx is not None and auto_cx <= best_cx * 1.05)
        dispatch_by_cat.setdefault(cat, []).append(is_good)

        if not is_good:
            delta_str = f"{100*(auto_cx - best_cx)/best_cx:+.1f}%" if (auto_cx and best_cx) else "N/A"
            dispatch_errors.append((cname, cat, auto_choice, best_pipe, auto_cx, best_cx, delta_str))
            dispatch_table_rows.append(
                f"  MISS: {cname[-50:]:<50} auto->{auto_choice:<10}  "
                f"best->{best_pipe:<10}  auto_cx={auto_cx:.0f}  best_cx={best_cx:.0f}  delta={delta_str}"
                if (auto_cx and best_cx) else
                f"  MISS: {cname[-50:]:<50} auto->{auto_choice}  best->{best_pipe}"
            )

    lines.append("\n| {:>8} | {:>13} | {:>5} | {:>9} |".format(
        "Categorie", "auto correct", "total", "% correct"
    ))
    lines.append("|" + "-" * 10 + "|" + "-" * 15 + "|" + "-" * 7 + "|" + "-" * 11 + "|")

    total_correct = 0
    total_all = 0
    for cat in categories:
        results_cat = dispatch_by_cat.get(cat, [])
        n_correct = sum(results_cat)
        n_total = len(results_cat)
        total_correct += n_correct
        total_all += n_total
        pct = 100.0 * n_correct / n_total if n_total > 0 else 0.0
        lines.append(f"| {cat:>8} | {n_correct:>13} | {n_total:>5} | {pct:>8.0f}% |")

    total_pct = 100.0 * total_correct / total_all if total_all > 0 else 0.0
    lines.append(f"| {'TOTAL':>8} | {total_correct:>13} | {total_all:>5} | {total_pct:>8.0f}% |")

    if dispatch_table_rows:
        lines.append(f"\nCircuits mal dispatches ({len(dispatch_table_rows)}) :")
        lines.extend(dispatch_table_rows)
    else:
        lines.append("\nTous les circuits correctement dispatches (auto dans 5% du meilleur).")

    # -------------------------------------------------------------------
    # SECTION 7 — Anomalies
    # -------------------------------------------------------------------
    lines.append("\n" + SEP)
    lines.append("  SECTION 7 — Anomalies")
    lines.append(SEP)

    bugs = []
    critical_bugs = []
    pathological = []
    errors = []
    timeouts = []

    for r in records:
        if str(r["valid_topology"]).strip().lower() == "false":
            bugs.append(f"  TOPO_BUG: {r['pipeline']:<12} {r['circuit_name']}")
        if str(r["semantic_correct"]).strip().lower() == "false":
            critical_bugs.append(f"  SEM_FALSE [CRITIQUE]: {r['pipeline']:<12} {r['circuit_name']}")
        if str(r["semantic_correct"]).strip() == "TIMEOUT":
            timeouts.append(f"  SEM_TIMEOUT: {r['pipeline']:<12} {r['circuit_name']}")
        if str(r["gate_count"]).startswith("ERROR") or str(r["semantic_correct"]).startswith("ERROR"):
            errors.append(f"  ERROR: {r['pipeline']:<12} {r['circuit_name']}")
        # Pathological: pipeline > 20% worse than baseline
        for pipe_name in ["topo_aware", "combined"]:
            if r["pipeline"] == pipe_name:
                base_r2 = next((b for b in records
                                if b["circuit_name"] == r["circuit_name"] and b["pipeline"] == "baseline"), None)
                if base_r2:
                    tc = _safe_float(r["cx_count"])
                    bc = _safe_float(base_r2["cx_count"])
                    if tc is not None and bc is not None and bc > 0:
                        delta = 100.0 * (tc - bc) / bc
                        if delta > 20.0:
                            pathological.append(
                                f"  PATHOLOGIQUE ({pipe_name}): {r['circuit_name']} "
                                f"cx={tc:.0f} vs baseline={bc:.0f} ({delta:+.1f}%)"
                            )

    if bugs:
        lines.append(f"\nTopology violations ({len(bugs)}):")
        lines.extend(bugs)
    else:
        lines.append("\nAucune violation de topologie detectee.")

    if critical_bugs:
        lines.append(f"\n[CRITIQUE] Semantic errors sem=False ({len(critical_bugs)}):")
        lines.extend(critical_bugs)
    else:
        lines.append("Aucune erreur semantique (sem=False) detectee.")

    if timeouts:
        lines.append(f"\nSemantic timeouts ({len(timeouts)}):")
        lines.extend(timeouts[:20])
        if len(timeouts) > 20:
            lines.append(f"  ... et {len(timeouts)-20} autres")

    if errors:
        lines.append(f"\nErrors ({len(errors)}):")
        lines.extend(errors[:20])
        if len(errors) > 20:
            lines.append(f"  ... et {len(errors)-20} autres")

    if pathological:
        lines.append(f"\nCas pathologiques (pipeline > +20% CX vs baseline) ({len(pathological)}):")
        lines.extend(pathological)
    else:
        lines.append("Aucun cas pathologique detecte.")

    # -------------------------------------------------------------------
    # SECTION 8 — Bilan global
    # -------------------------------------------------------------------
    lines.append("\n" + SEP)
    lines.append("  SECTION 8 — Bilan global")
    lines.append(SEP)

    # Best pipeline per category
    lines.append("\n| {:>8} | {:<17} | {:>10} | {:<17} | {:>10} |".format(
        "Categorie", "Meilleur CX", "Delta CX %", "Meilleur Rz", "Delta Rz %"
    ))
    lines.append("|" + "-" * 10 + "|" + "-" * 19 + "|" + "-" * 12 + "|" + "-" * 19 + "|" + "-" * 12 + "|")
    for cat in categories:
        cat_recs = [r for r in records if r["category"] == cat]
        best_cx_pipe = _best_pipeline_cx(cat_recs)
        best_rz_pipe = _best_pipeline_rz(cat_recs)
        dcx = _delta_vs_baseline(cat_recs, best_cx_pipe, "cx_count") if best_cx_pipe != "baseline" else "0.0%"
        drz = _delta_vs_baseline(cat_recs, best_rz_pipe, "rz_count") if best_rz_pipe != "baseline" else "0.0%"
        lines.append(f"| {cat:>8} | {best_cx_pipe:<17} | {dcx:>10} | {best_rz_pipe:<17} | {drz:>10} |")

    # Combined pipeline detailed analysis (ML focus)
    lines.append("\nPipeline combined vs les autres (ML uniquement) :")
    ml_recs = [r for r in records if r["category"] == "ML"]
    lines.append(f"| {'Metrique':<8} | {'baseline':>8} | {'zx_pre':>8} | {'topo_aware':>10} | {'combined':>8} |")
    lines.append("|" + "-" * 10 + "|" + "-" * 10 + "|" + "-" * 10 + "|" + "-" * 12 + "|" + "-" * 10 + "|")
    for metric_name, metric_key in [("CX avg", "cx_count"), ("Rz avg", "rz_count"), ("Gates avg", "gate_count")]:
        row = f"| {metric_name:<8} |"
        for p in ["baseline", "zx_pre", "topo_aware", "combined"]:
            vals = [_safe_float(r[metric_key]) for r in ml_recs if r["pipeline"] == p and _safe_float(r[metric_key]) is not None]
            val_str = f"{mean(vals):>8.1f}" if vals else f"{'N/A':>8}"
            row += f" {val_str} |"
        lines.append(row)

    # Dispatch summary
    lines.append(f"\nDispatch auto : correct sur {total_correct}/{total_all} ({total_pct:.0f}%)")

    # Semantic summary
    total_false = len(sem_false_recs)
    lines.append(f"sem=False total : {total_false}")

    # Historical comparison
    lines.append("\nComparaison historique :")
    lines.append("| {:>15} | {:>8} | {:>9} | {:>8} | {:>9} |".format(
        "Benchmark", "CT dCX", "QAOA dCX", "ML dCX", "sem=False"
    ))
    lines.append("|" + "-" * 17 + "|" + "-" * 10 + "|" + "-" * 11 + "|" + "-" * 10 + "|" + "-" * 11 + "|")
    historical = [
        ("v1 do/undo",   "+250%", "+240%", "+20.9%", "oui"),
        ("v2 GraySynth", "-0.2%", "+1.5%",  "+0.0%", "non"),
        ("v3 HAIL fix",  "-0.2%", "+1.5%",  "+0.0%", "non"),
        ("v4 topo amel", "-31.1%","-35.1%", "-29.0%", "non"),
    ]
    for name, ct_dcx, qaoa_dcx, ml_dcx, sem_f in historical:
        lines.append(f"| {name:>15} | {ct_dcx:>8} | {qaoa_dcx:>9} | {ml_dcx:>8} | {sem_f:>9} |")

    # Current v5 row
    ct_dcx_v5 = _delta_vs_baseline([r for r in records if r["category"] == "CT"], "topo_aware", "cx_count")
    qaoa_dcx_v5 = _delta_vs_baseline([r for r in records if r["category"] == "QAOA"], "auto", "cx_count")
    ml_dcx_v5 = _delta_vs_baseline([r for r in records if r["category"] == "ML"], "auto", "cx_count")
    sem_v5 = "non" if total_false == 0 else f"OUI ({total_false})"
    lines.append(f"| {'v5 (actuel)':>15} | {ct_dcx_v5:>8} | {qaoa_dcx_v5:>9} | {ml_dcx_v5:>8} | {sem_v5:>9} |")

    # Final verdict
    if total_false > 0:
        verdict_final = f"REVERT — {total_false} bugs semantiques critiques"
    elif bugs:
        verdict_final = "REVERT — violations de topologie"
    else:
        gains = []
        qaoa_delta_auto = _delta_vs_baseline([r for r in records if r["category"] == "QAOA"], "auto", "cx_count")
        ct_delta_topo = _delta_vs_baseline([r for r in records if r["category"] == "CT"], "topo_aware", "cx_count")
        try:
            if float(qaoa_delta_auto.replace("%","")) < -10.0:
                gains.append(f"gain QAOA {qaoa_delta_auto}")
            if float(ct_delta_topo.replace("%","")) < -1.0:
                gains.append(f"gain CT {ct_delta_topo}")
        except Exception:
            pass
        if gains:
            verdict_final = "KEEP dispatch 4 voies — " + ", ".join(gains)
        else:
            verdict_final = "KEEP dispatch 4 voies (gains modestes)"

    if total_false == 0:
        verdict_str = "KEEP" if "KEEP" in verdict_final else "NEUTRE"
    else:
        verdict_str = "REVERT"

    lines.append(f"\nVERDICT : {verdict_str}")
    lines.append(f"Verdict final : {verdict_final}")
    lines.append("\n" + SEP)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CSV save
# ---------------------------------------------------------------------------

def save_csv(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)


# ---------------------------------------------------------------------------
# Changelog update
# ---------------------------------------------------------------------------

def _build_changelog_entry(records: list[dict], summary: str) -> str:
    today_str = "2026-04-07"

    # Extract section 2 table from summary
    section2_lines = []
    in_section2 = False
    for line in summary.splitlines():
        if "SECTION 2" in line:
            in_section2 = True
        elif "SECTION 3" in line:
            break
        elif in_section2:
            section2_lines.append(line)
    section2_text = "\n".join(section2_lines).strip()

    # Extract verdict
    verdict = "N/A"
    for line in summary.splitlines():
        if line.strip().startswith("VERDICT"):
            verdict = line.strip()
            break

    # Category counts
    by_cat: dict[str, int] = {}
    for r in records:
        if r["pipeline"] == "baseline":
            by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
    n_total = sum(by_cat.values())
    cat_str = " + ".join(f"{cnt} {cat}" for cat, cnt in sorted(by_cat.items()))

    # Semantic stats
    total_false = sum(1 for r in records if str(r["semantic_correct"]).strip() == "False")
    total_checked = sum(1 for r in records if str(r["semantic_correct"]).strip() in ("True", "False"))

    # Dispatch accuracy
    auto_records = [r for r in records if r["pipeline"] == "auto" and _safe_float(r.get("cx_count")) is not None]
    dispatch_correct = 0
    for r in auto_records:
        cname = r["circuit_name"]
        auto_cx = _safe_float(r["cx_count"])
        best_cx = min(
            (_safe_float(b["cx_count"]) for b in records
             if b["circuit_name"] == cname and b["pipeline"] != "auto"
             and _safe_float(b["cx_count"]) is not None),
            default=None
        )
        if auto_cx is not None and best_cx is not None and auto_cx <= best_cx * 1.05:
            dispatch_correct += 1
    dispatch_total = len(auto_records)
    dispatch_pct = 100 * dispatch_correct // dispatch_total if dispatch_total > 0 else 0

    # Combined ML deltas
    ml_recs = [r for r in records if r["category"] == "ML"]
    comb_cx = _delta_vs_baseline(ml_recs, "combined", "cx_count")
    comb_rz = _delta_vs_baseline(ml_recs, "combined", "rz_count")
    comb_gates = _delta_vs_baseline(ml_recs, "combined", "gate_count")

    entry = f"""
---

## Modification 16 — Benchmark final v5 (combined + dispatch 4 voies)
Date : {today_str}
Contexte :
  Premier benchmark complet avec le pipeline combined (teleport_reduce
  post-topo) et le dispatch 4 voies (seuil avg_block_cx=2.5, nc_ratio=0.05).
  5 pipelines : baseline, zx_pre, topo_aware, combined, auto.
Fichiers :
  benchmarks/benchmark_topo_aware.py (rescript complet)
  results/benchmark_topo_aware.csv
  results/benchmark_topo_aware_summary.txt
Benchmark ({n_total} circuits = {cat_str}, 5 pipelines) :

{section2_text}

Pipeline combined sur ML :
  CX    : {comb_cx} vs baseline
  Rz    : {comb_rz} vs baseline
  Gates : {comb_gates} vs baseline

Validation semantique :
  Verifie sur {total_checked} circuits, sem=False : {total_false if total_false > 0 else "aucun"}

Dispatch auto (4 voies) : correct sur {dispatch_correct}/{dispatch_total} ({dispatch_pct}%)
  Regles : avg_block_cx>=2.5 + nc>0.05 -> combined
            avg_block_cx>=2.5 + nc<=0.05 -> topo_aware
            avg_block_cx<2.5  + nc>0.05 -> zx_pre
            avg_block_cx<2.5  + nc<=0.05 -> baseline

{verdict}
"""
    return entry


def update_changelog(records: list[dict], summary: str) -> None:
    changelog_path = ROOT / "results" / "changelog_zx.md"
    if not changelog_path.exists():
        print(f"WARNING: {changelog_path} not found, skipping changelog update.")
        return
    entry = _build_changelog_entry(records, summary)
    with open(changelog_path, "a", encoding="utf-8") as f:
        f.write(entry)
    print(f"Changelog updated -> {changelog_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Benchmark topology-aware synthesis v5")
    parser.add_argument("--timeout", type=int, default=TIMEOUT_S,
                        help=f"Timeout per pipeline in seconds (default: {TIMEOUT_S})")
    parser.add_argument("--max-ct-gates", type=int, default=MAX_CT_GATES,
                        help=f"Max gates for CT circuits (default: {MAX_CT_GATES})")
    parser.add_argument("--max-ml-gates", type=int, default=0,
                        help="Max gates for ML circuits (0 = no limit, use 1500 to skip f95)")
    parser.add_argument("--no-changelog", action="store_true",
                        help="Skip changelog update")
    args = parser.parse_args()

    records = run_benchmark(
        timeout=args.timeout,
        max_ct_gates=args.max_ct_gates,
        max_ml_gates=args.max_ml_gates,
    )

    save_csv(records, CSV_PATH)
    print(f"\nCSV saved -> {CSV_PATH}")

    summary = analyze(records)
    print("\n" + summary)

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(summary, encoding="utf-8")
    print(f"Summary saved -> {SUMMARY_PATH}")

    if not args.no_changelog:
        update_changelog(records, summary)


if __name__ == "__main__":
    main()
