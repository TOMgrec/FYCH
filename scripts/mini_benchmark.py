"""Mini-benchmark: 15 circuits x 5 pipelines (baseline, zx_pre, topo_aware, combined, auto).

5 ML + 5 CT + 3 QAOA + 2 Trotter = 15 circuits.
"""
from __future__ import annotations

import copy
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import logging
logging.basicConfig(level=logging.WARNING)

import networkx as nx
import pyzx as zx
from qiskit import QuantumCircuit
from qiskit import transpile as qiskit_transpile

from src.core.circuit import Circuit
from src.core.topology import set_nighthawk
from src.core.transpiler import Transpiler, _avg_block_cx
from src.ZX.pass_zx_core import _nc_ratio, NC_RATIO_THRESHOLD

PROJECT_BASIS = ["cx", "rz", "sx", "x"]
TOPO = set_nighthawk()
PIPELINES = ["baseline", "zx_pre", "topo_aware", "combined", "auto"]
TIMEOUT = 120


def _count(circ):
    cx = sum(1 for op in circ.ops if op.get_gate().__class__.__name__ == "CX")
    rz = sum(1 for op in circ.ops if op.get_gate().__class__.__name__ == "RZ")
    g = sum(1 for _ in circ.ops)
    return g, cx, rz


def _run_pipeline(circ, pipeline):
    t = Transpiler(circ)
    if pipeline == "baseline":
        return t.transpile_mapped(use_zx_pre=False)
    elif pipeline == "zx_pre":
        return t.transpile_mapped(use_zx_pre=True)
    elif pipeline == "topo_aware":
        return t.transpile_topo_aware()
    elif pipeline == "combined":
        return t.transpile_combined()
    elif pipeline == "auto":
        return t.transpile_auto()
    raise ValueError(pipeline)


def _run_with_timeout(circ, pipeline, timeout_s=TIMEOUT):
    result = [None]
    error = [None]

    def _go():
        try:
            result[0] = _run_pipeline(circ, pipeline)
        except Exception as e:
            error[0] = str(e)

    t = threading.Thread(target=_go, daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    if t.is_alive():
        return None, "TIMEOUT"
    if error[0]:
        return None, error[0]
    return result[0], None


def _check_equiv(orig, result, n_qubits, timeout_s=30):
    if n_qubits > 12:
        return "SKIP"
    res = [None]
    exc = [None]

    def _go():
        try:
            res[0] = orig.equiv(result.circuit)
        except Exception as e:
            exc[0] = str(e)

    t = threading.Thread(target=_go, daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    if t.is_alive():
        return "TIMEOUT"
    if exc[0]:
        return f"ERR:{exc[0][:30]}"
    return str(res[0])


# --- Loaders ---

def load_ml(count=5):
    suite = ROOT / "resource" / "circuits" / "benchmark_suite.txt"
    out = []
    for raw in suite.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        qasm_path = ROOT / line
        if not qasm_path.exists():
            continue
        try:
            qc_raw = QuantumCircuit.from_qasm_file(str(qasm_path))
            qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS, optimization_level=1)
            folder = qasm_path.parent.parent.name
            out.append({"name": f"ML/{folder}/{qasm_path.name}", "qc": qc, "cat": "ML"})
            if len(out) >= count:
                break
        except Exception:
            pass
    return out


def load_ct(count=5):
    ct_root = ROOT / "data" / "benchmark_cliffordT"
    targets = ["barenco_tof_3_before", "barenco_tof_4_before",
               "barenco_tof_5_before", "mod5_4_before", "mod_mult_55_before"]
    out = []
    folder = ct_root / "Fast"
    if not folder.exists():
        return out
    for f in sorted(folder.iterdir()):
        if f.name in targets:
            try:
                zx_circ = zx.Circuit.load(str(f))
                basic = zx_circ.to_basic_gates()
                from qiskit import qasm2
                qc = qasm2.loads(basic.to_qasm())
                qc = qiskit_transpile(qc, basis_gates=PROJECT_BASIS, optimization_level=1)
                out.append({"name": f"CT/{f.name}", "qc": qc, "cat": "CT"})
            except Exception:
                pass
        if len(out) >= count:
            break
    return out


def load_qaoa(count=3):
    d = ROOT / "resource" / "circuits" / "qaoa"
    targets = ["qaoa_maxcut_6q_p1.qasm", "qaoa_maxcut_8q_p1.qasm", "qaoa_maxcut_10q_p1.qasm"]
    out = []
    for fname in targets:
        f = d / fname
        if not f.exists():
            continue
        try:
            from qiskit import qasm2
            qc = qasm2.load(str(f))
            qc = qiskit_transpile(qc, basis_gates=PROJECT_BASIS, optimization_level=1)
            out.append({"name": f"QAOA/{fname}", "qc": qc, "cat": "QAOA"})
        except Exception:
            pass
        if len(out) >= count:
            break
    return out


def load_trotter(count=2):
    d = ROOT / "resource" / "circuits" / "trotter"
    targets = ["trotter_heisenberg_6q_s1.qasm", "trotter_heisenberg_8q_s1.qasm"]
    out = []
    for fname in targets:
        f = d / fname
        if not f.exists():
            continue
        try:
            from qiskit import qasm2
            qc = qasm2.load(str(f))
            qc = qiskit_transpile(qc, basis_gates=PROJECT_BASIS, optimization_level=1)
            out.append({"name": f"Trotter/{fname}", "qc": qc, "cat": "Trotter"})
        except Exception:
            pass
        if len(out) >= count:
            break
    return out


if __name__ == "__main__":
    all_circuits = load_ml() + load_ct() + load_qaoa() + load_trotter()
    print(f"Mini-benchmark: {len(all_circuits)} circuits x {len(PIPELINES)} pipelines")
    print()

    # Results table
    results = []  # (name, cat, nq, pipeline, gates, cx, rz, equiv, time, dispatch)

    for i, entry in enumerate(all_circuits):
        name = entry["name"]
        qc = entry["qc"]
        n = qc.num_qubits
        cat = entry["cat"]

        sub_topo = nx.subgraph(TOPO, range(min(n, TOPO.number_of_nodes()))).copy()
        circ = Circuit.from_qiskit(qc, sub_topo)
        nc = _nc_ratio(qc)
        avg = _avg_block_cx(circ)

        # Dispatch info
        if avg >= 2.5:
            dispatch = "combined" if nc > NC_RATIO_THRESHOLD else "topo_aware"
        else:
            dispatch = "zx_pre" if nc > NC_RATIO_THRESHOLD else "baseline"

        print(f"[{i+1}/{len(all_circuits)}] {name} ({n}q, nc={nc:.3f}, avg_cx={avg:.1f}, auto->{dispatch})")

        for p in PIPELINES:
            t0 = time.time()
            t_result, err = _run_with_timeout(circ, p)
            elapsed = time.time() - t0

            if err:
                results.append((name, cat, n, p, "ERR", "ERR", "ERR", "ERR", f"{elapsed:.1f}", dispatch))
                print(f"  {p:<12}: ERROR ({err[:40]})")
            else:
                g, cx, rz = _count(t_result.circuit)
                eq = _check_equiv(circ, t_result, n)
                results.append((name, cat, n, p, g, cx, rz, eq, f"{elapsed:.1f}s", dispatch))
                print(f"  {p:<12}: gates={g:>4} CX={cx:>4} Rz={rz:>4} equiv={eq} t={elapsed:.1f}s")

    # Summary by category
    print(f"\n\n{'='*100}")
    print("SUMMARY BY CATEGORY (avg CX count)")
    print(f"{'='*100}")
    cats = ["ML", "CT", "QAOA", "Trotter"]
    print(f"{'Category':<12}", end="")
    for p in PIPELINES:
        print(f" {p:>12}", end="")
    print()
    print("-" * 80)

    for cat in cats:
        print(f"{cat:<12}", end="")
        for p in PIPELINES:
            cx_vals = [r[5] for r in results if r[1] == cat and r[3] == p and r[5] != "ERR"]
            if cx_vals:
                avg_cx = sum(cx_vals) / len(cx_vals)
                print(f" {avg_cx:>12.1f}", end="")
            else:
                print(f" {'N/A':>12}", end="")
        print()

    # Delta vs baseline
    print(f"\n{'='*100}")
    print("DELTA CX vs BASELINE (%)")
    print(f"{'='*100}")
    print(f"{'Category':<12}", end="")
    for p in PIPELINES[1:]:
        print(f" {p:>12}", end="")
    print()
    print("-" * 70)

    for cat in cats:
        baseline_cx = [r[5] for r in results if r[1] == cat and r[3] == "baseline" and r[5] != "ERR"]
        if not baseline_cx:
            continue
        avg_base = sum(baseline_cx) / len(baseline_cx)
        print(f"{cat:<12}", end="")
        for p in PIPELINES[1:]:
            cx_vals = [r[5] for r in results if r[1] == cat and r[3] == p and r[5] != "ERR"]
            if cx_vals and avg_base > 0:
                avg_p = sum(cx_vals) / len(cx_vals)
                delta = (avg_p - avg_base) / avg_base * 100
                print(f" {delta:>+11.1f}%", end="")
            else:
                print(f" {'N/A':>12}", end="")
        print()

    # Semantic correctness
    print(f"\n{'='*100}")
    print("SEMANTIC CORRECTNESS")
    print(f"{'='*100}")
    for p in PIPELINES:
        total = sum(1 for r in results if r[3] == p and r[7] not in ("ERR", "SKIP", "TIMEOUT"))
        ok = sum(1 for r in results if r[3] == p and r[7] == "True")
        fail = sum(1 for r in results if r[3] == p and r[7] == "False")
        skip = sum(1 for r in results if r[3] == p and r[7] in ("SKIP", "TIMEOUT"))
        print(f"  {p:<12}: {ok} OK, {fail} FAIL, {skip} SKIP (of {total + skip} total)")

    # Auto dispatch accuracy
    print(f"\n{'='*100}")
    print("AUTO DISPATCH ACCURACY")
    print(f"{'='*100}")
    auto_results = [(r[0], r[1], r[5]) for r in results if r[3] == "auto" and r[5] != "ERR"]
    correct = 0
    total = 0
    for name, cat, auto_cx in auto_results:
        # Find best CX among non-auto pipelines
        best_cx = min(
            (r[5] for r in results if r[0] == name and r[3] != "auto" and r[5] != "ERR"),
            default=999999,
        )
        total += 1
        if auto_cx <= best_cx * 1.05:
            correct += 1
        else:
            print(f"  MISS: {name} auto_CX={auto_cx} best_CX={best_cx}")
    print(f"  Dispatch accuracy: {correct}/{total} ({100*correct/max(total,1):.0f}%)")
