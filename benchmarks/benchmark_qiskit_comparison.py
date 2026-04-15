#!/usr/bin/env python
"""Benchmark comparatif : pipelines projet vs Qiskit opt=3.

Mode SEQUENTIEL — un circuit a la fois, sauvegarde apres chaque pipeline.
Pas de multiprocessing au niveau du benchmark (HAIL peut en utiliser en interne).

Reprise automatique : le CSV est append-only, les paires (circuit, pipeline)
deja presentes sont skippees au relancement.

Usage:
    python -m benchmarks.benchmark_qiskit_comparison          # benchmark complet
    python -m benchmarks.benchmark_qiskit_comparison --test   # test rapide (3 circuits)
"""
from __future__ import annotations

import contextlib
import copy
import csv
import io
import math
import os
import queue
import sys
import threading
import time
import warnings
from pathlib import Path
from statistics import mean, median, stdev

import logging
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("src").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore", module="src")

import networkx as nx
import pyzx as zx
from qiskit import QuantumCircuit
from qiskit import transpile as qiskit_transpile
from qiskit.transpiler import CouplingMap

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from src.core.circuit import Circuit
from src.core.topology import set_nighthawk
from src.core.transpiler import Transpiler
from src.utils.metrics_v2 import count_2, count_gates

# ===================================================================
# CONFIGURATION
# ===================================================================

SUITE_PATH = ROOT / "resource" / "circuits" / "benchmark_suite.txt"
CLIFFORDT_ROOT = ROOT / "data" / "benchmark_cliffordT"
CLIFFORDT_SUBS = ["Fast", "Arithmetic_and_Toffoli", "QFT_and_Adders"]
QAOA_DIR = ROOT / "resource" / "circuits" / "qaoa"
TROTTER_DIR = ROOT / "resource" / "circuits" / "trotter"

PROJECT_BASIS = ["rz", "sx", "cx", "x"]
MAX_CT_GATES = 800

CSV_PATH = ROOT / "results" / "benchmark_qiskit_comparison.csv"
TIMEOUT_S = 600          # 10 minutes per pipeline
MAX_QUBITS_BENCH = 30
MAX_CX_BENCH = 400
QISKIT_SEED = 42

PIPELINES = ["baseline", "zx_pre", "topo_aware", "auto", "qiskit_opt3"]

COLUMNS = [
    "circuit_name", "category", "n_qubits", "n_gates_before",
    "n_cx_before", "pipeline", "gate_count", "cx_count",
    "rz_nonclifford", "depth", "compile_time_s",
    "valid_topology", "semantic_correct", "status",
]

# Test circuits for --test mode
TEST_CIRCUITS = [
    "CT/Fast/tof_3_before",
    "CT/Fast/mod5_4_before",
    "CT/Fast/vbe_adder_3_before",
]

# ===================================================================
# Nighthawk topology (cached)
# ===================================================================

_nighthawk_graph: nx.Graph | None = None
_nighthawk_coupling: CouplingMap | None = None


def _get_nighthawk():
    global _nighthawk_graph, _nighthawk_coupling
    if _nighthawk_graph is None:
        _nighthawk_graph = set_nighthawk()
        edges = list(_nighthawk_graph.edges())
        _nighthawk_coupling = CouplingMap(couplinglist=edges)
    return _nighthawk_graph, _nighthawk_coupling


def _topology_subgraph(n_qubits: int) -> nx.Graph:
    topo = set_nighthawk()
    nodes = sorted(topo.nodes())[:n_qubits]
    return nx.convert_node_labels_to_integers(topo.subgraph(nodes).copy())


# ===================================================================
# Helpers
# ===================================================================

def _count_rz_nonclifford(qc: QuantumCircuit) -> int:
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


def _safe_float(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ===================================================================
# CSV persistence (append one row at a time)
# ===================================================================

def load_already_done(csv_path: Path) -> set[tuple[str, str]]:
    done = set()
    if csv_path.exists() and csv_path.stat().st_size > 0:
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                done.add((row["circuit_name"], row["pipeline"]))
    return done


def save_one_result(csv_path: Path, result_dict: dict):
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(result_dict)
        f.flush()
        os.fsync(f.fileno())


# ===================================================================
# Timeout wrapper (thread-based, no subprocess)
# ===================================================================

def run_with_timeout(func, timeout_s):
    """Run func() with a timeout. Returns (result, 'OK') or (None, 'TIMEOUT'/'ERROR: ...')."""
    result_q = queue.Queue()

    def wrapper():
        try:
            r = func()
            result_q.put(("OK", r))
        except Exception as e:
            result_q.put(("ERROR", str(e)[:300]))

    t = threading.Thread(target=wrapper, daemon=True)
    t.start()
    t.join(timeout=timeout_s)

    if t.is_alive():
        return None, "TIMEOUT"
    if result_q.empty():
        return None, "ERROR: thread produced no result"
    status, val = result_q.get()
    if status == "OK":
        return val, "OK"
    return None, f"ERROR: {val}"


# ===================================================================
# Circuit loaders
# ===================================================================

def _load_ml_circuits() -> list[dict]:
    circuits = []
    if not SUITE_PATH.exists():
        print(f"WARNING: {SUITE_PATH} not found", flush=True)
        return circuits
    for raw in SUITE_PATH.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        qasm_path = ROOT / line
        if not qasm_path.exists():
            print(f"  LOAD_ERROR: {qasm_path} not found", flush=True)
            continue
        try:
            qc_raw = QuantumCircuit.from_qasm_file(str(qasm_path))
            qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS, optimization_level=1)
            folder = qasm_path.parent.parent.name
            name = f"ML/{folder}/{qasm_path.name}"
            circuits.append({"name": name, "qc": qc, "category": "ML"})
        except Exception as e:
            print(f"  LOAD_ERROR {qasm_path}: {e}", flush=True)
    return circuits


def _load_ct_circuits(max_gates: int = MAX_CT_GATES) -> list[dict]:
    circuits = []
    if not CLIFFORDT_ROOT.exists():
        print(f"WARNING: {CLIFFORDT_ROOT} not found", flush=True)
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
                print(f"  LOAD_ERROR {f.name}: {e}", flush=True)
    return circuits


def _load_qasm_circuits(directory: Path, category: str) -> list[dict]:
    circuits = []
    if not directory.exists():
        print(f"WARNING: {directory} not found", flush=True)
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
            print(f"  LOAD_ERROR {f.name}: {e}", flush=True)
    return circuits


# ===================================================================
# Pipeline execution
# ===================================================================

def _run_project_pipeline(circ: Circuit, pipeline_name: str) -> dict:
    """Run a project pipeline, capture stdout/stderr from HAIL, return metrics dict."""
    circ_copy = copy.deepcopy(circ)

    with contextlib.redirect_stdout(io.StringIO()), \
         contextlib.redirect_stderr(io.StringIO()):
        t = Transpiler(circ_copy)
        if pipeline_name == "baseline":
            t.transpile_mapped(use_zx_pre=False)
        elif pipeline_name == "zx_pre":
            t.transpile_mapped(use_zx_pre=True)
        elif pipeline_name == "topo_aware":
            t.transpile_topo_aware()
        elif pipeline_name == "auto":
            t.transpile_auto()
        else:
            raise ValueError(f"Unknown pipeline: {pipeline_name}")
        out_circ = t.get_circuit()

    out_qc = out_circ.to_qiskit()
    return {
        "gate_count": count_gates(out_qc),
        "cx_count": count_2(out_qc),
        "rz_nonclifford": _count_rz_nonclifford(out_qc),
        "depth": out_qc.depth(),
        "valid_topology": out_circ._valid_topology(),
        "semantic_correct": _check_semantic(circ, out_circ, out_qc.num_qubits),
    }


def _run_qiskit_opt3(qc_input: QuantumCircuit) -> dict:
    _, coupling_map = _get_nighthawk()
    qc_out = qiskit_transpile(
        qc_input,
        basis_gates=PROJECT_BASIS,
        coupling_map=coupling_map,
        optimization_level=3,
        seed_transpiler=QISKIT_SEED,
    )
    ops = qc_out.count_ops()
    return {
        "gate_count": sum(ops.values()),
        "cx_count": ops.get("cx", 0),
        "rz_nonclifford": _count_rz_nonclifford(qc_out),
        "depth": qc_out.depth(),
        "valid_topology": True,
        "semantic_correct": "SKIP",
    }


def _check_semantic(circ_before: Circuit, circ_after: Circuit, n_qubits: int) -> str:
    if n_qubits > 8:
        return "SKIP"
    try:
        from qiskit.quantum_info import Operator as _Op
        qc_orig = circ_before._added_swap_qiskit()
        qc_trans = circ_after._added_swap_qiskit()
        return str(_Op(qc_orig).equiv(_Op(qc_trans)))
    except Exception as e:
        return f"ERROR: {str(e)[:100]}"


# ===================================================================
# Pearson correlation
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


# ===================================================================
# Statistics (from CSV)
# ===================================================================

def compute_and_print_statistics(csv_path: Path, skipped_list: list[dict] | None = None):
    all_records = []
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

    # Per-circuit CX by pipeline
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

    # Per-category tables
    for cat in categories:
        cat_circuits = {
            name for name in circuit_meta if circuit_meta[name]["category"] == cat
        }
        n_tested = len(cat_circuits)
        n_skipped = 0
        if skipped_list:
            n_skipped = sum(1 for e in skipped_list if e["category"] == cat)

        print(f"\n--- {cat} ({n_tested} testes / {n_skipped} skippes) ---", flush=True)

        if skipped_list:
            cat_skp = [e for e in skipped_list if e["category"] == cat]
            if cat_skp:
                print(f"  Circuits skippes : {', '.join(e['name'] for e in cat_skp)}", flush=True)

        # Win rate
        win_counts = {p: 0 for p in PIPELINES}
        n_comparable = 0
        for cname in cat_circuits:
            cxs = circuit_cxs.get(cname, {})
            if len(cxs) < 2:
                continue
            n_comparable += 1
            best = min(cxs.values())
            for p, v in cxs.items():
                if v == best:
                    win_counts[p] += 1

        # vs_qiskit_cx
        vs_qiskit_cx: dict[str, list[float]] = {p: [] for p in PIPELINES if p != "qiskit_opt3"}
        for cname in cat_circuits:
            cxs = circuit_cxs.get(cname, {})
            q_cx = cxs.get("qiskit_opt3")
            if q_cx is None or q_cx == 0:
                continue
            for p in PIPELINES:
                if p == "qiskit_opt3":
                    continue
                if p in cxs:
                    vs_qiskit_cx[p].append((cxs[p] - q_cx) / q_cx * 100)

        header = (f"{'Pipeline':<14} | {'CX mean+-std':<16} | {'CX med':>6} | "
                  f"{'Gates mean+-std':<16} | {'Rz_nc':>5} | "
                  f"{'Depth mean+-std':<16} | {'Time':>8} | "
                  f"{'win%':>5} | {'vs_qiskit_cx':>12}")
        print(f"  {header}", flush=True)
        print(f"  {'-' * len(header)}", flush=True)

        for p in PIPELINES:
            recs = data[cat][p]
            if not recs:
                print(f"  {p:<14} | {'N/A':<16} |", flush=True)
                continue

            cxs_v = [v for r in recs if (v := _safe_float(r["cx_count"])) is not None]
            gates_v = [v for r in recs if (v := _safe_float(r["gate_count"])) is not None]
            rz_v = [v for r in recs if (v := _safe_float(r.get("rz_nonclifford"))) is not None]
            depth_v = [v for r in recs if (v := _safe_float(r.get("depth"))) is not None]
            time_v = [v for r in recs if (v := _safe_float(r.get("compile_time_s"))) is not None]

            cx_m = mean(cxs_v) if cxs_v else 0
            cx_s = stdev(cxs_v) if len(cxs_v) > 1 else 0
            cx_med = median(cxs_v) if cxs_v else 0
            g_m = mean(gates_v) if gates_v else 0
            g_s = stdev(gates_v) if len(gates_v) > 1 else 0
            rz_m = mean(rz_v) if rz_v else 0
            d_m = mean(depth_v) if depth_v else 0
            d_s = stdev(depth_v) if len(depth_v) > 1 else 0
            t_m = mean(time_v) if time_v else 0

            win_pct = (win_counts[p] / n_comparable * 100) if n_comparable > 0 else 0
            if p == "qiskit_opt3":
                vs_str = "ref"
            else:
                vs_vals = vs_qiskit_cx.get(p, [])
                vs_str = f"{mean(vs_vals):+.1f}%" if vs_vals else "N/A"

            print(f"  {p:<14} | {cx_m:>6.1f} +- {cx_s:<6.1f} | {cx_med:>6.0f} | "
                  f"{g_m:>6.1f} +- {g_s:<6.1f} | {rz_m:>5.1f} | "
                  f"{d_m:>6.1f} +- {d_s:<6.1f} | {t_m:>7.2f}s | "
                  f"{win_pct:>4.0f}% | {vs_str:>12}", flush=True)

    # Skipped recap
    if skipped_list:
        print(f"\n{'=' * 72}", flush=True)
        print("  CIRCUITS SKIPPES", flush=True)
        print(f"{'=' * 72}", flush=True)
        print(f"  | {'#':>2} | {'Circuit':<40} | {'Cat':>5} | {'n':>3} | {'CX':>5} | {'Raison':<25}", flush=True)
        print(f"  |{'-' * 4}|{'-' * 42}|{'-' * 7}|{'-' * 5}|{'-' * 7}|{'-' * 25}", flush=True)
        for i, e in enumerate(skipped_list, 1):
            print(f"  | {i:>2} | {e['name']:<40} | {e['category']:>5} | "
                  f"{e['n_qubits']:>3} | {e['n_cx_before']:>5} | {e['skip_reason']:<25}", flush=True)

    # Global summary
    print(f"\n{'=' * 72}", flush=True)
    print("  RESUME GLOBAL", flush=True)
    print(f"{'=' * 72}", flush=True)

    # Best pipeline per category (CX median)
    print("\n  Meilleur pipeline par categorie (CX median) :", flush=True)
    for cat in categories:
        best_p, best_med, qiskit_med = None, float("inf"), None
        for p in PIPELINES:
            recs = data[cat][p]
            cxs_v = [v for r in recs if (v := _safe_float(r["cx_count"])) is not None]
            if not cxs_v:
                continue
            med = median(cxs_v)
            if p == "qiskit_opt3":
                qiskit_med = med
            if med < best_med:
                best_med, best_p = med, p
        if best_p and qiskit_med and qiskit_med > 0:
            delta = (best_med - qiskit_med) / qiskit_med * 100
            print(f"    {cat:<8}: {best_p} ({best_med:.0f} CX med vs {qiskit_med:.0f} Qiskit, delta={delta:+.1f}%)", flush=True)
        elif best_p:
            print(f"    {cat:<8}: {best_p} ({best_med:.0f} CX med)", flush=True)

    # Notable circuits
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
                best_gain_pct, best_gain_name, best_gain_pip = delta, cname, p
            if delta > worst_loss_pct:
                worst_loss_pct, worst_loss_name, worst_loss_pip = delta, cname, p

    print("\n  Circuits notables :", flush=True)
    if best_gain_name:
        print(f"    Plus gros gain vs Qiskit  : {best_gain_name} ({best_gain_pip}, {best_gain_pct:+.1f}% CX)", flush=True)
    if worst_loss_name:
        print(f"    Plus grosse perte vs Qiskit : {worst_loss_name} ({worst_loss_pip}, {worst_loss_pct:+.1f}% CX)", flush=True)

    # Compile time
    proj_t = [_safe_float(r.get("compile_time_s")) for r in all_records
              if r.get("status") == "OK" and r["pipeline"] != "qiskit_opt3"]
    qisk_t = [_safe_float(r.get("compile_time_s")) for r in all_records
              if r.get("status") == "OK" and r["pipeline"] == "qiskit_opt3"]
    proj_t = [v for v in proj_t if v is not None]
    qisk_t = [v for v in qisk_t if v is not None]
    print("\n  Temps de compilation moyen :", flush=True)
    if proj_t:
        print(f"    Projet (tous pipelines) : {mean(proj_t):.2f}s", flush=True)
    if qisk_t:
        print(f"    Qiskit opt=3            : {mean(qisk_t):.2f}s", flush=True)
    if proj_t and qisk_t and mean(qisk_t) > 0:
        print(f"    Ratio                   : {mean(proj_t) / mean(qisk_t):.1f}x", flush=True)

    # Variance analysis
    print(f"\n{'=' * 72}", flush=True)
    print("  ANALYSE DE LA VARIANCE", flush=True)
    print(f"{'=' * 72}", flush=True)

    for cat in categories:
        cat_circuits_names = {n for n in circuit_meta if circuit_meta[n]["category"] == cat}
        print(f"\n  --- {cat} ---", flush=True)

        # CV
        print("  a) CV du CX count :", flush=True)
        for p in PIPELINES:
            recs = data[cat][p]
            cxs_v = [v for r in recs if (v := _safe_float(r["cx_count"])) is not None]
            if len(cxs_v) > 1 and mean(cxs_v) > 0:
                cv = stdev(cxs_v) / mean(cxs_v)
                tag = " INSTABLE" if cv > 0.5 else ""
                print(f"     {p:<14} CV={cv:.3f}{tag}", flush=True)

        # Correlations
        sizes, deltas, cx_befs = [], [], []
        for cname in cat_circuits_names:
            cxs = circuit_cxs.get(cname, {})
            q_cx = cxs.get("qiskit_opt3")
            if not q_cx or q_cx == 0:
                continue
            best_proj = min((v for p, v in cxs.items() if p != "qiskit_opt3"), default=None)
            if best_proj is None:
                continue
            delta = (best_proj - q_cx) / q_cx * 100
            nq = _safe_float(circuit_meta[cname]["n_qubits"])
            cx_b = _safe_float(circuit_meta[cname]["n_cx_before"])
            if nq is not None:
                sizes.append(nq)
                deltas.append(delta)
            if cx_b is not None:
                cx_befs.append(cx_b)

        if len(sizes) >= 3:
            r_size = _pearsonr(sizes, deltas)
            direction = "projet perd en avantage" if r_size > 0 else "projet gagne en avantage"
            print(f"  b) Corr n_qubits vs delta_cx : r={r_size:.3f} ({direction} quand n grandit)", flush=True)
        if len(cx_befs) >= 3 and len(cx_befs) == len(deltas):
            r_cx = _pearsonr(cx_befs, deltas)
            print(f"  c) Corr n_cx_before vs delta_cx : r={r_cx:.3f}", flush=True)


# ===================================================================
# Main
# ===================================================================

def main():
    sys.setrecursionlimit(100_000)
    test_mode = "--test" in sys.argv

    print("=" * 72, flush=True)
    if test_mode:
        print("  MODE TEST — 3 circuits seulement", flush=True)
    else:
        print("  BENCHMARK COMPLET — pipelines projet vs Qiskit opt=3", flush=True)
    print("=" * 72, flush=True)

    # Init topology
    nighthawk, _ = _get_nighthawk()
    print(f"  Nighthawk: {nighthawk.number_of_nodes()} qubits, "
          f"{nighthawk.number_of_edges()} aretes", flush=True)

    # ---------------------------------------------------------------
    # Load circuits
    # ---------------------------------------------------------------
    print("\nChargement des circuits...", flush=True)
    ml_circuits = _load_ml_circuits()
    ct_circuits = _load_ct_circuits()
    qaoa_circuits = _load_qasm_circuits(QAOA_DIR, "QAOA")
    trotter_circuits = _load_qasm_circuits(TROTTER_DIR, "Trotter")
    all_circuits = ml_circuits + ct_circuits + qaoa_circuits + trotter_circuits

    # Enrich with metrics + skip classification
    skipped = []
    testable = []
    for entry in all_circuits:
        qc = entry["qc"]
        n = qc.num_qubits
        cx = count_2(qc)
        entry["n_qubits"] = n
        entry["n_cx_before"] = cx
        entry["n_gates_before"] = count_gates(qc)

        if n > MAX_QUBITS_BENCH:
            entry["skip_reason"] = f"n_qubits={n} > {MAX_QUBITS_BENCH}"
            skipped.append(entry)
        elif cx > MAX_CX_BENCH:
            entry["skip_reason"] = f"n_cx={cx} > {MAX_CX_BENCH}"
            skipped.append(entry)
        else:
            testable.append(entry)

    # Filter for test mode
    if test_mode:
        testable = [e for e in testable if e["name"] in TEST_CIRCUITS]
        skipped = []  # irrelevant in test mode

    # Inventory table
    cat_total, cat_skip, cat_test = {}, {}, {}
    for e in all_circuits:
        cat_total[e["category"]] = cat_total.get(e["category"], 0) + 1
    for e in skipped:
        cat_skip[e["category"]] = cat_skip.get(e["category"], 0) + 1
    for e in testable:
        cat_test[e["category"]] = cat_test.get(e["category"], 0) + 1

    if not test_mode:
        print(f"\n{'Categorie':<12} | {'Total':>5} | {'Skip':>4} | {'Test':>4}", flush=True)
        print(f"{'-' * 12}-+-{'-' * 5}-+-{'-' * 4}-+-{'-' * 4}", flush=True)
        for cat in ["ML", "CT", "QAOA", "Trotter"]:
            print(f"{cat:<12} | {cat_total.get(cat, 0):>5} | {cat_skip.get(cat, 0):>4} | "
                  f"{cat_test.get(cat, 0):>4}", flush=True)
        total = len(all_circuits)
        print(f"{'-' * 12}-+-{'-' * 5}-+-{'-' * 4}-+-{'-' * 4}", flush=True)
        print(f"{'TOTAL':<12} | {total:>5} | {len(skipped):>4} | {len(testable):>4}", flush=True)

        if skipped:
            notable = ["QFT16", "QFT32", "Adder16", "Adder32", "Adder64",
                        "qcla_adder_10", "gf2^10", "gf2^16", "mod_adder_1024"]
            print(f"\nCIRCUITS SKIPPES ({len(skipped)}) :", flush=True)
            for e in skipped:
                warn = ""
                for nn in notable:
                    if nn.lower() in e["name"].lower():
                        warn = " WARNING"
                        break
                print(f"  {e['name']:<45} n={e['n_qubits']:<3} cx={e['n_cx_before']:<5} "
                      f"RAISON: {e['skip_reason']}{warn}", flush=True)

    print(f"\nCircuits a tester : {len(testable)}", flush=True)

    # ---------------------------------------------------------------
    # Already done
    # ---------------------------------------------------------------
    already_done = load_already_done(CSV_PATH)
    if already_done:
        print(f"[ALREADY_DONE] {len(already_done)} paires (circuit, pipeline) dans {CSV_PATH.name}", flush=True)

    remaining = sum(
        1 for e in testable for p in PIPELINES if (e["name"], p) not in already_done
    )
    print(f"Pipelines restants : {remaining}", flush=True)
    print(f"Timeout : {TIMEOUT_S}s par pipeline", flush=True)

    if remaining == 0:
        print("\nTout est deja calcule. Passage aux statistiques.", flush=True)

    # ---------------------------------------------------------------
    # Benchmark loop (SEQUENTIAL)
    # ---------------------------------------------------------------
    total_test = len(testable)
    n_ok = 0
    n_err = 0

    for ci, entry in enumerate(testable):
        name = entry["name"]
        qc = entry["qc"]
        category = entry["category"]
        n = entry["n_qubits"]
        gates_before = entry["n_gates_before"]
        cx_before = entry["n_cx_before"]

        # Check if all pipelines done
        pipelines_todo = [p for p in PIPELINES if (name, p) not in already_done]
        if not pipelines_todo:
            continue

        print(f"\n[{ci + 1}/{total_test}] {name}  n={n}  gates={gates_before}  cx={cx_before}", flush=True)

        # Convert to Circuit once
        topo = _topology_subgraph(n)
        try:
            circ = Circuit.from_qiskit(qc, topo)
        except Exception as e:
            print(f"  CONVERT_ERROR: {e}", flush=True)
            for pipeline in pipelines_todo:
                row = {
                    "circuit_name": name, "category": category, "n_qubits": n,
                    "n_gates_before": gates_before, "n_cx_before": cx_before,
                    "pipeline": pipeline, "gate_count": "", "cx_count": "",
                    "rz_nonclifford": "", "depth": "", "compile_time_s": "",
                    "valid_topology": "", "semantic_correct": "",
                    "status": f"ERROR: convert {e}",
                }
                save_one_result(CSV_PATH, row)
                n_err += 1
            continue

        for pipeline in PIPELINES:
            if (name, pipeline) in already_done:
                print(f"  {pipeline:<14} ALREADY_DONE", flush=True)
                continue

            t0 = time.perf_counter()

            if pipeline == "qiskit_opt3":
                # Qiskit — run with timeout
                def _do_qiskit():
                    return _run_qiskit_opt3(qc)
                res, status = run_with_timeout(_do_qiskit, TIMEOUT_S)
                elapsed = round(time.perf_counter() - t0, 3)
            else:
                # Project pipeline — run with timeout
                _pip = pipeline  # capture for closure
                def _do_project(_p=_pip, _c=circ):
                    return _run_project_pipeline(_c, _p)
                res, status = run_with_timeout(_do_project, TIMEOUT_S)
                elapsed = round(time.perf_counter() - t0, 3)

            if status == "OK" and res is not None:
                row = {
                    "circuit_name": name, "category": category, "n_qubits": n,
                    "n_gates_before": gates_before, "n_cx_before": cx_before,
                    "pipeline": pipeline,
                    "gate_count": res["gate_count"], "cx_count": res["cx_count"],
                    "rz_nonclifford": res["rz_nonclifford"],
                    "depth": res["depth"],
                    "compile_time_s": elapsed,
                    "valid_topology": res["valid_topology"],
                    "semantic_correct": res.get("semantic_correct", "SKIP"),
                    "status": "OK",
                }
                n_ok += 1
                print(f"  {pipeline:<14} CX: {cx_before}->{res['cx_count']}  "
                      f"gates: {gates_before}->{res['gate_count']}  "
                      f"depth: {res['depth']}  "
                      f"t={elapsed:.1f}s  OK", flush=True)
            else:
                row = {
                    "circuit_name": name, "category": category, "n_qubits": n,
                    "n_gates_before": gates_before, "n_cx_before": cx_before,
                    "pipeline": pipeline,
                    "gate_count": "", "cx_count": "", "rz_nonclifford": "",
                    "depth": "", "compile_time_s": elapsed,
                    "valid_topology": "", "semantic_correct": "",
                    "status": status if status != "OK" else "ERROR: unknown",
                }
                n_err += 1
                print(f"  {pipeline:<14} {status}  t={elapsed:.1f}s", flush=True)

            save_one_result(CSV_PATH, row)

    # ---------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------
    print(f"\n{'=' * 72}", flush=True)
    print(f"  Runs OK: {n_ok}  |  Erreurs/Timeouts: {n_err}", flush=True)

    if test_mode:
        total_expected = len(testable) * len(PIPELINES)
        print(f"\n  TEST RAPIDE : {n_ok}/{total_expected} OK", flush=True)
        if n_ok == total_expected:
            print("  Resultat : benchmark fonctionnel", flush=True)
            print(f"\n  Pour lancer le benchmark complet :", flush=True)
            print(f"  python -m benchmarks.benchmark_qiskit_comparison", flush=True)
        else:
            print(f"  Resultat : {total_expected - n_ok} echecs — diagnostiquer avant le benchmark complet", flush=True)
        return

    # Full statistics
    print(f"\n{'=' * 72}", flush=True)
    print("  STATISTIQUES AGREGEES", flush=True)
    print(f"{'=' * 72}", flush=True)
    compute_and_print_statistics(CSV_PATH, skipped_list=skipped)

    print(f"\n{'=' * 72}", flush=True)
    print(f"  BENCHMARK TERMINE — CSV: {CSV_PATH}", flush=True)
    print(f"{'=' * 72}", flush=True)


if __name__ == "__main__":
    main()
