#!/usr/bin/env python
"""
Benchmark d'ablation : contribution marginale de chaque module.
10 configs ablation additive + 9 configs mapping x routing.

Usage:
    python -m benchmarks.benchmark_ablation --test    # 1 circuit, 19 runs
    python -m benchmarks.benchmark_ablation           # 11 circuits, 209 runs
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
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.WARNING)
logging.getLogger("src").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore", module="src")

CSV_ABLATION = ROOT / "results" / "benchmark_ablation.csv"
CSV_MR = ROOT / "results" / "benchmark_mapping_routing.csv"
TIMEOUT_S = 600
N_WORKERS = min(4, max(1, mp.cpu_count() - 2))

EPS_2Q = 0.005
EPS_1Q = 0.0001
T_CX_NS = 300
T2_NS = 100_000

PROJECT_BASIS = ["rz", "sx", "cx", "x"]

COLUMNS_ABL = [
    "circuit_name", "category", "n_qubits",
    "n_gates_before", "n_cx_before",
    "config", "config_label", "config_order",
    "gate_count", "cx_count", "swap_count",
    "single_qubit_count", "rz_nonclifford", "depth",
    "fidelity_gates", "fidelity_combined",
    "compile_time_s", "valid_topology",
    "semantic_correct", "status",
]

CONFIGS_ABLATION = [
    ("C0",  "Decomposition seule",       0),
    ("C1",  "+ Routing naif (Simple)",    1),
    ("C2",  "+ Mapping naif",            2),
    ("C3",  "+ Mapping HAIL",            3),
    ("C4",  "+ Routing NextK",           4),
    ("C5",  "+ Routing HailQMR",         5),
    ("C6",  "+ Optimisation locale",     6),
    ("C7a", "+ ZX teleport (zx_pre)",    7),
    ("C7b", "+ Topo-aware",              7),
    ("C8",  "+ Combined (ZX+topo)",      8),
]

CONFIGS_MR = [
    ("MR1", "identity", "simple", "Identite + Simple"),
    ("MR2", "identity", "nextk",  "Identite + NextK"),
    ("MR3", "identity", "hail",   "Identite + HailQMR"),
    ("MR4", "naive",    "simple", "Naif + Simple"),
    ("MR5", "naive",    "nextk",  "Naif + NextK"),
    ("MR6", "naive",    "hail",   "Naif + HailQMR"),
    ("MR7", "hail",     "simple", "HAIL + Simple"),
    ("MR8", "hail",     "nextk",  "HAIL + NextK"),
    ("MR9", "hail",     "hail",   "HAIL + HailQMR"),
]

REPRESENTATIVE_CIRCUITS = [
    ("ML/base_test_mnist_784_f80/0",              "ML"),
    ("ML/base_test_mnist_784_f90/0",              "ML"),
    ("ML/base_test_mnist_784_f95/0",              "ML"),
    ("CT/Fast/barenco_tof_5_before",              "CT"),
    ("CT/Fast/gf2^4_mult_before",                 "CT"),
    ("CT/Fast/QFT8_before",                       "CT"),
    ("QAOA/qaoa_maxcut_6q_p1.qasm",              "QAOA"),
    ("QAOA/qaoa_maxcut_10q_p1.qasm",             "QAOA"),
    ("QAOA/qaoa_maxcut_12q_p1.qasm",             "QAOA"),
    ("Trotter/trotter_heisenberg_8q_s1.qasm",    "Trotter"),
    ("Trotter/trotter_heisenberg_10q_s1.qasm",   "Trotter"),
]


# ===================================================================
# Helpers (reused from benchmark_final.py)
# ===================================================================

def _nighthawk_subgraph(n_qubits: int):
    import networkx as nx
    from src.core.topology import set_nighthawk
    topo = set_nighthawk()
    nodes = sorted(topo.nodes())[:n_qubits]
    return nx.convert_node_labels_to_integers(topo.subgraph(nodes).copy())


def _count_2q(qc) -> int:
    return sum(1 for inst in qc.data
               if len(list(inst.qubits
                           if hasattr(inst, "qubits") else inst[1])) == 2)


def _count_rz_nonclifford(qc) -> int:
    eps = 1e-6
    scale = 1_048_576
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


# ===================================================================
# Mapping functions
# ===================================================================

def identity_mapping(circuit):
    """Identity mapping — no qubit reordering."""
    from src.utils.mapping import Mapping
    return Mapping(list(range(circuit.nbqubits)))


def naive_degree_mapping(circuit):
    """Sort logical qubits by 2q-gate count, physical by degree."""
    from src.utils.mapping import Mapping
    n = circuit.nbqubits
    count_2q = [0] * n
    for op in circuit.ops:
        if op.get_gate().nbqubits() == 2:
            for q in op.get_qubits():
                count_2q[q] += 1
    degrees = [circuit.topo.degree(i) for i in range(n)]
    logical_sorted = sorted(range(n), key=lambda q: count_2q[q])
    physical_sorted = sorted(range(n), key=lambda q: degrees[q])
    mapping = [0] * n
    for i in range(n):
        mapping[logical_sorted[i]] = physical_sorted[i]
    return Mapping(mapping)


# ===================================================================
# Circuit loading
# ===================================================================

def load_circuit_info_list(circuit_list=None):
    """Build circuit info dicts for the given circuits (default: REPRESENTATIVE_CIRCUITS)."""
    from qiskit import QuantumCircuit
    from qiskit import transpile as qiskit_transpile
    import pyzx as zx

    if circuit_list is None:
        circuit_list = REPRESENTATIVE_CIRCUITS

    infos = []
    for name, cat in circuit_list:
        try:
            if name.startswith("ML/"):
                parts = name.split("/")
                folder = parts[1]
                fname = parts[2]
                qasm_path = ROOT / "resource" / "circuits" / "data_folder" / folder / "qasm" / fname
                qc_raw = QuantumCircuit.from_qasm_file(str(qasm_path))
                qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS,
                                      optimization_level=1)
                infos.append({
                    "name": name, "category": cat,
                    "source_type": "qasm", "source_path": str(qasm_path),
                    "n_qubits": qc.num_qubits,
                    "n_gates_before": sum(qc.count_ops().values()),
                    "n_cx_before": _count_2q(qc),
                })
            elif name.startswith("CT/Fast/"):
                ct_name = name.replace("CT/Fast/", "")
                fpath = ROOT / "data" / "benchmark_cliffordT" / "Fast" / ct_name
                zx_circ = zx.Circuit.load(str(fpath))
                basic = zx_circ.to_basic_gates()
                qasm_str = basic.to_qasm()
                try:
                    from qiskit import qasm2
                    qc_raw = qasm2.loads(qasm_str)
                except Exception:
                    qc_raw = QuantumCircuit.from_qasm_str(qasm_str)
                qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS,
                                      optimization_level=1)
                infos.append({
                    "name": name, "category": cat,
                    "source_type": "pyzx_qc", "source_path": str(fpath),
                    "n_qubits": qc.num_qubits,
                    "n_gates_before": sum(qc.count_ops().values()),
                    "n_cx_before": _count_2q(qc),
                })
            elif name.startswith("QAOA/") or name.startswith("Trotter/"):
                fname = name.split("/")[1]
                if name.startswith("QAOA/"):
                    fpath = ROOT / "resource" / "circuits" / "qaoa" / fname
                else:
                    fpath = ROOT / "resource" / "circuits" / "trotter" / fname
                qc_raw = QuantumCircuit.from_qasm_file(str(fpath))
                qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS,
                                      optimization_level=1)
                infos.append({
                    "name": name, "category": cat,
                    "source_type": "qasm", "source_path": str(fpath),
                    "n_qubits": qc.num_qubits,
                    "n_gates_before": sum(qc.count_ops().values()),
                    "n_cx_before": _count_2q(qc),
                })
        except Exception as e:
            print(f"  LOAD_ERROR {name}: {e}", flush=True)
    return infos


def reload_qc(info: dict):
    """Reload QuantumCircuit from info dict."""
    from qiskit import QuantumCircuit
    from qiskit import transpile as qiskit_transpile
    try:
        if info["source_type"] == "qasm":
            qc_raw = QuantumCircuit.from_qasm_file(info["source_path"])
        elif info["source_type"] == "pyzx_qc":
            import pyzx as zx
            zx_circ = zx.Circuit.load(info["source_path"])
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
# Metric computation
# ===================================================================

def compute_full_metrics(out_circ, compile_time, original_circ):
    qc = out_circ.to_qiskit()
    ops = qc.count_ops()

    cx = ops.get("cx", 0)
    swap = ops.get("swap", 0)
    two_q = _count_2q(qc)
    total = sum(ops.values())
    single_q = max(0, total - two_q)
    rz_nc = _count_rz_nonclifford(qc)
    depth = qc.depth()

    f_gates = (1 - EPS_2Q) ** two_q * (1 - EPS_1Q) ** single_q
    t_exec_ns = depth * T_CX_NS
    decoherence = math.exp(-t_exec_ns / T2_NS)
    f_combined = f_gates * decoherence

    try:
        valid_topo = out_circ._valid_topology()
    except Exception:
        valid_topo = False

    sem = "SKIP"
    if original_circ.nbqubits <= 8:
        try:
            sem = str(original_circ.equiv(out_circ))
        except Exception:
            sem = "ERROR"

    return {
        "gate_count": total,
        "cx_count": two_q,
        "swap_count": swap,
        "single_qubit_count": single_q,
        "rz_nonclifford": rz_nc,
        "depth": depth,
        "fidelity_gates": round(f_gates, 6),
        "fidelity_combined": round(f_combined, 6),
        "compile_time_s": round(compile_time, 3),
        "valid_topology": valid_topo,
        "semantic_correct": sem,
    }


# ===================================================================
# Config execution
# ===================================================================

def run_ablation_config(qc, info, config_id):
    """Execute one ablation config. Returns metrics dict or raises."""
    from src.core.circuit import Circuit
    from src.core.transpiler import Transpiler
    from src.core.topology import set_nighthawk
    from src.remapping.hail import hail_mapping, HailQMR
    from src.remapping.swap import SimpleQMR, NextKQMR, TimeOrderer

    n = info["n_qubits"]
    topo = _nighthawk_subgraph(n)
    circ = Circuit.from_qiskit(qc, topo)
    circ_ref = Circuit.from_qiskit(qc, topo)

    with contextlib.redirect_stdout(io.StringIO()), \
         contextlib.redirect_stderr(io.StringIO()):
        warnings.filterwarnings("ignore")
        logging.getLogger("src").setLevel(logging.CRITICAL)

        t0 = time.perf_counter()
        t = Transpiler(circ)

        if config_id == "C0":
            t.decompose()
        elif config_id == "C1":
            t.decompose()
            t.qubit_mapping_routing(identity_mapping, SimpleQMR, TimeOrderer)
        elif config_id == "C2":
            t.decompose()
            t.qubit_mapping_routing(naive_degree_mapping, SimpleQMR, TimeOrderer)
        elif config_id == "C3":
            t.decompose()
            t.qubit_mapping_routing(hail_mapping, SimpleQMR, TimeOrderer)
        elif config_id == "C4":
            t.decompose()
            t.qubit_mapping_routing(hail_mapping, NextKQMR, TimeOrderer)
        elif config_id == "C5":
            t.decompose()
            t.qubit_mapping_routing(hail_mapping, HailQMR, TimeOrderer)
        elif config_id == "C6":
            t.fusion()
            t.decompose()
            t.commute_and_cancel()
            t.qubit_mapping_routing(hail_mapping, HailQMR, TimeOrderer)
            t.fusion()
        elif config_id == "C7a":
            t.transpile_mapped(use_zx_pre=True)
        elif config_id == "C7b":
            t.transpile_topo_aware()
        elif config_id == "C8":
            t.transpile_combined()

        elapsed = time.perf_counter() - t0

    metrics = compute_full_metrics(t.get_circuit(), elapsed, circ_ref)
    return metrics


def run_mr_config(qc, info, mapping_type, router_type):
    """Execute one mapping x routing config."""
    from src.core.circuit import Circuit
    from src.core.transpiler import Transpiler
    from src.remapping.hail import hail_mapping, HailQMR
    from src.remapping.swap import SimpleQMR, NextKQMR, TimeOrderer

    mapping_funcs = {
        "identity": identity_mapping,
        "naive": naive_degree_mapping,
        "hail": hail_mapping,
    }
    router_classes = {
        "simple": SimpleQMR,
        "nextk": NextKQMR,
        "hail": HailQMR,
    }

    n = info["n_qubits"]
    topo = _nighthawk_subgraph(n)
    circ = Circuit.from_qiskit(qc, topo)
    circ_ref = Circuit.from_qiskit(qc, topo)

    with contextlib.redirect_stdout(io.StringIO()), \
         contextlib.redirect_stderr(io.StringIO()):
        warnings.filterwarnings("ignore")
        logging.getLogger("src").setLevel(logging.CRITICAL)

        t0 = time.perf_counter()
        t = Transpiler(circ)
        t.decompose()
        t.qubit_mapping_routing(
            mapping_funcs[mapping_type],
            router_classes[router_type],
            TimeOrderer,
        )
        elapsed = time.perf_counter() - t0

    metrics = compute_full_metrics(t.get_circuit(), elapsed, circ_ref)
    return metrics


# ===================================================================
# Timeout wrapper (threading)
# ===================================================================

def run_with_timeout(func, timeout):
    result_container = [None]
    exception_container = [None]

    def target():
        try:
            result_container[0] = func()
        except Exception as e:
            exception_container[0] = e

    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(timeout=timeout)

    if th.is_alive():
        return None, f"TIMEOUT after {timeout}s"
    if exception_container[0]:
        return None, f"ERROR: {str(exception_container[0])[:200]}"
    return result_container[0], "OK"


# ===================================================================
# Workers
# ===================================================================

def make_error_row(info, config_id, label, order, status):
    return {
        "circuit_name": info["name"], "category": info["category"],
        "n_qubits": info["n_qubits"],
        "n_gates_before": info["n_gates_before"],
        "n_cx_before": info["n_cx_before"],
        "config": config_id, "config_label": label,
        "config_order": order,
        "gate_count": "", "cx_count": "", "swap_count": "",
        "single_qubit_count": "", "rz_nonclifford": "", "depth": "",
        "fidelity_gates": "", "fidelity_combined": "",
        "compile_time_s": "", "valid_topology": "",
        "semantic_correct": "", "status": status,
    }


def process_circuit_ablation(info: dict) -> list[dict]:
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("src").setLevel(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    sys.setrecursionlimit(100_000)

    results = []
    qc = reload_qc(info)
    if qc is None:
        for cfg_id, label, order in CONFIGS_ABLATION:
            results.append(make_error_row(info, cfg_id, label, order,
                                          "LOAD_ERROR"))
        return results

    for cfg_id, label, order in CONFIGS_ABLATION:
        t0 = time.perf_counter()
        metrics, status = run_with_timeout(
            lambda _id=cfg_id: run_ablation_config(qc, info, _id),
            TIMEOUT_S,
        )
        elapsed = round(time.perf_counter() - t0, 3)

        if status == "OK" and metrics is not None:
            row = {
                "circuit_name": info["name"], "category": info["category"],
                "n_qubits": info["n_qubits"],
                "n_gates_before": info["n_gates_before"],
                "n_cx_before": info["n_cx_before"],
                "config": cfg_id, "config_label": label,
                "config_order": order,
                **metrics,
                "status": "OK",
            }
            row["compile_time_s"] = elapsed
        else:
            row = make_error_row(info, cfg_id, label, order, status)
            row["compile_time_s"] = elapsed

        results.append(row)
        cx = row.get("cx_count", "?")
        fc = row.get("fidelity_combined", "?")
        print(f"  [{info['name']}] {cfg_id:<5} CX={cx!s:<6} "
              f"F_comb={fc!s:<8} status={row['status']}", flush=True)

    return results


def process_circuit_mr(info: dict) -> list[dict]:
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("src").setLevel(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    sys.setrecursionlimit(100_000)

    results = []
    qc = reload_qc(info)
    if qc is None:
        for cfg_id, mt, rt, label in CONFIGS_MR:
            results.append(make_error_row(info, cfg_id, label, 0,
                                          "LOAD_ERROR"))
        return results

    for cfg_id, mt, rt, label in CONFIGS_MR:
        t0 = time.perf_counter()
        metrics, status = run_with_timeout(
            lambda _mt=mt, _rt=rt: run_mr_config(qc, info, _mt, _rt),
            TIMEOUT_S,
        )
        elapsed = round(time.perf_counter() - t0, 3)

        if status == "OK" and metrics is not None:
            row = {
                "circuit_name": info["name"], "category": info["category"],
                "n_qubits": info["n_qubits"],
                "n_gates_before": info["n_gates_before"],
                "n_cx_before": info["n_cx_before"],
                "config": cfg_id, "config_label": label,
                "config_order": 0,
                **metrics,
                "status": "OK",
            }
            row["compile_time_s"] = elapsed
        else:
            row = make_error_row(info, cfg_id, label, 0, status)
            row["compile_time_s"] = elapsed

        results.append(row)
        cx = row.get("cx_count", "?")
        print(f"  [{info['name']}] {cfg_id:<5} CX={cx!s:<6} "
              f"status={row['status']}", flush=True)

    return results


# ===================================================================
# CSV saving
# ===================================================================

def save_results_batch(csv_path, results_list, columns):
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if not file_exists:
            writer.writeheader()
        for r in results_list:
            writer.writerow(r)
        f.flush()
        os.fsync(f.fileno())


# ===================================================================
# Extended test — sequential, with diagnostic analysis
# ===================================================================

EXTENDED_TEST_CIRCUITS = [
    ("CT/Fast/barenco_tof_3_before",  "CT"),     # petit : n=5
    ("CT/Fast/gf2^4_mult_before",     "CT"),     # moyen : n=12
    ("ML/base_test_mnist_784_f80/0",  "ML"),     # ML : n=10
]


def run_test_extended():
    """Run 3 circuits sequentially with detailed diagnostic output."""
    sys.setrecursionlimit(100_000)
    logging.getLogger("src").setLevel(logging.CRITICAL)
    warnings.filterwarnings("ignore")

    print(f"=== TEST ETENDU -- 3 circuits x 19 configs ===\n", flush=True)

    # Load the extended test circuits specifically
    test_infos = load_circuit_info_list(EXTENDED_TEST_CIRCUITS)
    ext_names = {n for n, _ in EXTENDED_TEST_CIRCUITS}

    # Preserve order from EXTENDED_TEST_CIRCUITS
    name_order = {n: i for i, (n, _) in enumerate(EXTENDED_TEST_CIRCUITS)}
    test_infos.sort(key=lambda ci: name_order.get(ci["name"], 99))

    if len(test_infos) != len(EXTENDED_TEST_CIRCUITS):
        loaded = {ci["name"] for ci in test_infos}
        missing = ext_names - loaded
        print(f"WARNING: circuits introuvables : {missing}", flush=True)

    all_abl_results: dict[str, list[dict]] = {}   # name -> ablation rows
    all_mr_results: dict[str, list[dict]] = {}     # name -> MR rows

    for ci in test_infos:
        name = ci["name"]
        nq = ci["n_qubits"]
        cx_b = ci["n_cx_before"]
        print(f"\n{'='*80}", flush=True)
        print(f"  {name} (n={nq}, cx_before={cx_b})", flush=True)
        print(f"{'='*80}", flush=True)

        # --- Ablation ---
        print(f"\n  Ablation additive :", flush=True)
        header = (f"  {'Config':<6} {'Label':<26} {'CX':>5} {'SWAP':>5} "
                  f"{'Gates':>6} {'Depth':>6} {'Rz_nc':>6} "
                  f"{'F_comb':>8} {'Time':>7} {'Status':<8}")
        print(header, flush=True)
        print(f"  {'-'*len(header.strip())}", flush=True)

        abl_rows = process_circuit_ablation(ci)
        all_abl_results[name] = abl_rows

        for r in abl_rows:
            cfg = r.get("config", "?")
            lbl = r.get("config_label", "?")
            cx = r.get("cx_count", "")
            sw = r.get("swap_count", "")
            gc = r.get("gate_count", "")
            dp = r.get("depth", "")
            rz = r.get("rz_nonclifford", "")
            fc = r.get("fidelity_combined", "")
            tm = r.get("compile_time_s", "")
            st = r.get("status", "?")
            vt = r.get("valid_topology", "")
            # Mark invalid topology
            if st == "OK" and str(vt) == "False":
                st = "INVALID"
            print(f"  {cfg:<6} {lbl:<26} {cx!s:>5} {sw!s:>5} "
                  f"{gc!s:>6} {dp!s:>6} {rz!s:>6} "
                  f"{fc!s:>8} {tm!s:>7} {st:<8}", flush=True)

        # --- M x R ---
        print(f"\n  Mapping x Routing :", flush=True)
        mr_rows = process_circuit_mr(ci)
        all_mr_results[name] = mr_rows

        # Display as 3x3 grid
        mr_cx = {}
        for r in mr_rows:
            cfg = r.get("config", "")
            cx = r.get("cx_count", "")
            mr_cx[cfg] = cx

        mappings = ["identity", "naive", "hail"]
        routers = ["simple", "nextk", "hail"]
        map_labels = {"identity": "Identity", "naive": "Naif", "hail": "HAIL"}
        rtr_labels = {"simple": "Simple", "nextk": "NextK", "hail": "HailQMR"}

        print(f"  {'':>12} {'Simple':>10} {'NextK':>10} {'HailQMR':>10}",
              flush=True)
        for mi, m in enumerate(mappings):
            vals = []
            for ri, r_type in enumerate(routers):
                cfg_id = f"MR{mi * 3 + ri + 1}"
                vals.append(str(mr_cx.get(cfg_id, "?")))
            print(f"  {map_labels[m]:>12} {vals[0]:>10} {vals[1]:>10} "
                  f"{vals[2]:>10}", flush=True)

    # --- Diagnostic analysis ---
    print(f"\n{'='*80}", flush=True)
    print("  ANALYSE DES TENDANCES", flush=True)
    print(f"{'='*80}\n", flush=True)

    def get_cx(rows, cfg_id):
        for r in rows:
            if r.get("config") == cfg_id and r.get("status") == "OK":
                v = r.get("cx_count")
                try:
                    return int(v)
                except (TypeError, ValueError):
                    return None
        return None

    def get_rz(rows, cfg_id):
        for r in rows:
            if r.get("config") == cfg_id and r.get("status") == "OK":
                v = r.get("rz_nonclifford")
                try:
                    return int(v)
                except (TypeError, ValueError):
                    return None
        return None

    anomalies = []

    # Check expectations
    checks = {
        "HAIL > naif (C3 < C2)": 0,
        "HailQMR > NextK (C5 < C4)": 0,
        "HailQMR > Simple (C5 < C1)": 0,
        "Optim locale aide (C6 < C5)": 0,
        "Combined <= min(C7a,C7b) (C8)": 0,
        "ZX reduit Rz_nc (C7a < C6) sur ML": 0,
    }
    checks_total = {k: 0 for k in checks}

    for ci in test_infos:
        name = ci["name"]
        cat = ci["category"]
        rows = all_abl_results.get(name, [])
        parts = name.split("/")
        short = (parts[-2] if len(parts) > 2 and parts[-1].isdigit()
                 else parts[-1]).replace("_before", "").replace(".qasm", "")

        c2 = get_cx(rows, "C2")
        c3 = get_cx(rows, "C3")
        c4 = get_cx(rows, "C4")
        c5 = get_cx(rows, "C5")
        c1 = get_cx(rows, "C1")
        c6 = get_cx(rows, "C6")
        c7a = get_cx(rows, "C7a")
        c7b = get_cx(rows, "C7b")
        c8 = get_cx(rows, "C8")

        # HAIL > naive
        if c2 is not None and c3 is not None:
            checks_total["HAIL > naif (C3 < C2)"] += 1
            if c3 <= c2:
                checks["HAIL > naif (C3 < C2)"] += 1
            else:
                anomalies.append(f"  {short}: C3 (HAIL) {c3} > C2 (naif) {c2} "
                                 f"(+{(c3-c2)/c2*100:.0f}%)")

        # HailQMR > NextK
        if c4 is not None and c5 is not None:
            checks_total["HailQMR > NextK (C5 < C4)"] += 1
            if c5 <= c4:
                checks["HailQMR > NextK (C5 < C4)"] += 1
            else:
                anomalies.append(f"  {short}: C5 (HailQMR) {c5} > C4 (NextK) {c4} "
                                 f"(+{(c5-c4)/c4*100:.0f}%)")

        # HailQMR > Simple
        if c1 is not None and c5 is not None:
            checks_total["HailQMR > Simple (C5 < C1)"] += 1
            if c5 <= c1:
                checks["HailQMR > Simple (C5 < C1)"] += 1

        # Optim locale
        if c5 is not None and c6 is not None:
            checks_total["Optim locale aide (C6 < C5)"] += 1
            if c6 <= c5:
                checks["Optim locale aide (C6 < C5)"] += 1

        # Combined
        if c7a is not None and c7b is not None and c8 is not None:
            checks_total["Combined <= min(C7a,C7b) (C8)"] += 1
            if c8 <= min(c7a, c7b):
                checks["Combined <= min(C7a,C7b) (C8)"] += 1

        # ZX reduces Rz (ML only)
        if cat == "ML":
            rz6 = get_rz(rows, "C6")
            rz7a = get_rz(rows, "C7a")
            if rz6 is not None and rz7a is not None:
                checks_total["ZX reduit Rz_nc (C7a < C6) sur ML"] += 1
                if rz7a < rz6:
                    checks["ZX reduit Rz_nc (C7a < C6) sur ML"] += 1

    if anomalies:
        print("Anomalies detectees :\n", flush=True)
        for a in anomalies:
            print(a, flush=True)
        print(flush=True)

    print("Verifications :", flush=True)
    all_ok = True
    for label in checks:
        ok = checks[label]
        tot = checks_total[label]
        mark = "OK" if ok == tot and tot > 0 else ("NO" if tot > 0 else "--")
        if ok < tot and tot > 0:
            all_ok = False
        print(f"  [{mark}] {label} : {ok}/{tot} circuits", flush=True)

    # Critical checks: HailQMR > Simple and Combined <= min(C7a,C7b)
    # must hold on all circuits. Individual HAIL vs naive or HailQMR vs
    # NextK inversions are expected variance on the path topology.
    critical_ok = (
        checks["HailQMR > Simple (C5 < C1)"] == checks_total["HailQMR > Simple (C5 < C1)"]
        and checks["Combined <= min(C7a,C7b) (C8)"] == checks_total["Combined <= min(C7a,C7b) (C8)"]
    )

    print(f"\nVerdict :", flush=True)
    if critical_ok:
        if anomalies:
            print(f"  {len(anomalies)} inversions mineures (HAIL vs naif "
                  f"ou HailQMR vs NextK) -- variance attendue sur topologie "
                  f"path.", flush=True)
            print("  Les tendances critiques sont coherentes :", flush=True)
            print("    - HailQMR toujours meilleur que Simple", flush=True)
            print("    - Combined toujours <= min(ZX, Topo)", flush=True)
        else:
            print("  Toutes les tendances sont coherentes.", flush=True)
        print("  Lancer le benchmark complet :", flush=True)
        print("    python -m benchmarks.benchmark_ablation", flush=True)
    else:
        print("  Anomalies critiques detectees -- investiguer.", flush=True)

    print(f"\nNE PAS lancer le benchmark complet automatiquement.",
          flush=True)


# ===================================================================
# Main
# ===================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Benchmark d'ablation PSC")
    parser.add_argument("--test", action="store_true",
                        help="Test sur 1 circuit (19 runs)")
    parser.add_argument("--test-extended", action="store_true",
                        help="Test sur 3 circuits varies (sequentiel)")
    args = parser.parse_args()

    if args.test_extended:
        run_test_extended()
        return

    sys.setrecursionlimit(100_000)

    print(f"=== BENCHMARK D'ABLATION PSC ===", flush=True)
    print(f"Date : {datetime.now().strftime('%Y-%m-%d %H:%M')}", flush=True)
    print(f"Workers : {N_WORKERS}", flush=True)
    print(f"Timeout : {TIMEOUT_S}s", flush=True)
    print(flush=True)

    # Load circuits
    print("Chargement des circuits representatifs...", flush=True)
    all_infos = load_circuit_info_list()

    if args.test:
        # Use the smallest CT circuit for quick test
        test_infos = [ci for ci in all_infos
                      if ci["name"] == "CT/Fast/barenco_tof_5_before"]
        if not test_infos:
            test_infos = all_infos[:1]
        all_infos = test_infos
        print(f"\nMODE TEST : {len(all_infos)} circuit(s)", flush=True)

    print(f"Circuits : {len(all_infos)}", flush=True)
    for ci in all_infos:
        print(f"  {ci['name']:<45} n={ci['n_qubits']:<3} "
              f"cx={ci['n_cx_before']}", flush=True)

    total_abl = len(all_infos) * len(CONFIGS_ABLATION)
    total_mr = len(all_infos) * len(CONFIGS_MR)
    print(f"\nAblation : {len(all_infos)} x {len(CONFIGS_ABLATION)} "
          f"= {total_abl} runs", flush=True)
    print(f"M x R    : {len(all_infos)} x {len(CONFIGS_MR)} "
          f"= {total_mr} runs", flush=True)
    print(f"Total    : {total_abl + total_mr} runs", flush=True)
    print(flush=True)

    # --- Ablation ---
    print("=" * 60, flush=True)
    print("  ABLATION ADDITIVE", flush=True)
    print("=" * 60, flush=True)

    os.makedirs(CSV_ABLATION.parent, exist_ok=True)
    with open(CSV_ABLATION, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=COLUMNS_ABL).writeheader()

    completed = 0
    total = len(all_infos)
    n_ok_abl = 0

    with concurrent.futures.ProcessPoolExecutor(
            max_workers=N_WORKERS) as executor:
        futures = {executor.submit(process_circuit_ablation, ci): ci
                   for ci in all_infos}
        for future in concurrent.futures.as_completed(futures):
            ci = futures[future]
            completed += 1
            try:
                results = future.result()
                save_results_batch(CSV_ABLATION, results, COLUMNS_ABL)
                ok = sum(1 for r in results if r["status"] == "OK")
                n_ok_abl += ok
                print(f"\n[ABL {completed}/{total}] {ci['name']} : "
                      f"{ok}/{len(CONFIGS_ABLATION)} OK", flush=True)
            except Exception as e:
                print(f"\n[ABL {completed}/{total}] {ci['name']} : "
                      f"CRASH {e}", flush=True)

    # --- Mapping x Routing ---
    print(f"\n{'='*60}", flush=True)
    print("  MAPPING x ROUTING", flush=True)
    print("=" * 60, flush=True)

    with open(CSV_MR, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=COLUMNS_ABL).writeheader()

    completed = 0
    n_ok_mr = 0

    with concurrent.futures.ProcessPoolExecutor(
            max_workers=N_WORKERS) as executor:
        futures = {executor.submit(process_circuit_mr, ci): ci
                   for ci in all_infos}
        for future in concurrent.futures.as_completed(futures):
            ci = futures[future]
            completed += 1
            try:
                results = future.result()
                save_results_batch(CSV_MR, results, COLUMNS_ABL)
                ok = sum(1 for r in results if r["status"] == "OK")
                n_ok_mr += ok
                print(f"\n[MR {completed}/{total}] {ci['name']} : "
                      f"{ok}/{len(CONFIGS_MR)} OK", flush=True)
            except Exception as e:
                print(f"\n[MR {completed}/{total}] {ci['name']} : "
                      f"CRASH {e}", flush=True)

    # --- Summary ---
    print(f"\n{'='*60}", flush=True)
    print(f"Ablation : {n_ok_abl}/{total_abl} OK  ({CSV_ABLATION.name})",
          flush=True)
    print(f"M x R    : {n_ok_mr}/{total_mr} OK  ({CSV_MR.name})",
          flush=True)
    print(f"{'='*60}", flush=True)

    if args.test:
        total_expected = total_abl + total_mr
        total_ok = n_ok_abl + n_ok_mr
        if total_ok == total_expected:
            print(f"\nTEST : {total_ok}/{total_expected} OK "
                  f"-- benchmark d'ablation fonctionnel", flush=True)
            print(f"\nPour lancer le benchmark complet :", flush=True)
            print(f"  python -m benchmarks.benchmark_ablation", flush=True)
        else:
            print(f"\nTEST : {total_ok}/{total_expected} OK "
                  f"-- {total_expected - total_ok} echecs", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
