"""Test combined pipeline + corrected dispatch on representative circuits."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import logging
logging.disable(logging.CRITICAL)

import networkx as nx
import pyzx as zx
from qiskit import QuantumCircuit
from qiskit import transpile as qiskit_transpile

from src.core.circuit import Circuit
from src.core.topology import set_nighthawk
from src.core.transpiler import Transpiler, _avg_block_cx
from src.ZX.pass_zx_core import _nc_ratio

PROJECT_BASIS = ["cx", "rz", "sx", "x"]
TOPO = set_nighthawk()
PIPELINES = ["baseline", "zx_pre", "topo_aware", "combined", "auto"]


def _count(circ):
    cx = sum(1 for op in circ.ops if op.get_gate().__class__.__name__ == "CX")
    rz = sum(1 for op in circ.ops if op.get_gate().__class__.__name__ == "RZ")
    g = sum(1 for _ in circ.ops)
    return g, cx, rz


def _run(circ, pipeline):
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


def load_ml():
    """Load first ML circuit from benchmark suite."""
    suite = ROOT / "resource" / "circuits" / "benchmark_suite.txt"
    for raw in suite.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        qasm_path = ROOT / line
        if not qasm_path.exists():
            continue
        qc_raw = QuantumCircuit.from_qasm_file(str(qasm_path))
        qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS, optimization_level=1)
        return "ML/base_test_mnist_784_f80/0", qc


def load_ct():
    """Load barenco_tof_5."""
    ct_root = ROOT / "data" / "benchmark_cliffordT" / "Fast"
    for f in sorted(ct_root.iterdir()):
        if f.name == "barenco_tof_5_before":
            zx_circ = zx.Circuit.load(str(f))
            basic = zx_circ.to_basic_gates()
            from qiskit import qasm2
            qc = qasm2.loads(basic.to_qasm())
            qc = qiskit_transpile(qc, basis_gates=PROJECT_BASIS, optimization_level=1)
            return "CT/barenco_tof_5", qc
    return None, None


def load_qaoa():
    """Load qaoa_maxcut_10q_p1."""
    d = ROOT / "resource" / "circuits" / "qaoa"
    f = d / "qaoa_maxcut_10q_p1.qasm"
    from qiskit import qasm2
    qc_raw = qasm2.load(str(f))
    qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS, optimization_level=1)
    return "QAOA/qaoa_maxcut_10q_p1", qc


def test_circuit(name, qc):
    n = qc.num_qubits
    nc = _nc_ratio(qc)
    sub_topo = nx.subgraph(TOPO, range(min(n, TOPO.number_of_nodes()))).copy()
    circ = Circuit.from_qiskit(qc, sub_topo)
    avg = _avg_block_cx(circ)

    print(f"\n{'='*80}")
    print(f"{name} ({n}q, nc_ratio={nc:.4f}, avg_block_cx={avg:.2f})")
    print(f"{'='*80}")
    print(f"{'Pipeline':<12} {'Gates':>6} {'CX':>6} {'Rz':>6} {'Equiv':>8} {'Dispatch'}")
    print("-" * 60)

    for p in PIPELINES:
        try:
            t = _run(circ, p)
            g, cx, rz = _count(t.circuit)
            eq = circ.equiv(t.circuit)
            dispatch = ""
            if p == "auto":
                # Check what auto chose
                from src.ZX.pass_zx_core import NC_RATIO_THRESHOLD
                if avg >= 2.5:
                    dispatch = "combined" if nc > NC_RATIO_THRESHOLD else "topo_aware"
                else:
                    dispatch = "zx_pre" if nc > NC_RATIO_THRESHOLD else "baseline"
            print(f"{p:<12} {g:>6} {cx:>6} {rz:>6} {str(eq):>8} {dispatch}")
        except Exception as e:
            print(f"{p:<12} ERROR: {e}")


if __name__ == "__main__":
    print("=" * 80)
    print("COMBINED PIPELINE + DISPATCH VALIDATION")
    print("=" * 80)

    # Test 1: ML circuit
    name, qc = load_ml()
    if qc:
        test_circuit(name, qc)

    # Test 2: CT circuit
    name, qc = load_ct()
    if qc:
        test_circuit(name, qc)

    # Test 3: QAOA circuit
    name, qc = load_qaoa()
    if qc:
        test_circuit(name, qc)

    # Test 4: Dispatch correctness on problem circuits
    print(f"\n\n{'='*80}")
    print("DISPATCH CORRECTNESS ON PROBLEM CIRCUITS")
    print("=" * 80)

    problem_circuits = []

    # QAOA small circuits
    qaoa_dir = ROOT / "resource" / "circuits" / "qaoa"
    for fname in ["qaoa_maxcut_6q_p1.qasm", "qaoa_maxcut_8q_p1.qasm", "qaoa_maxcut_10q_p1.qasm"]:
        f = qaoa_dir / fname
        from qiskit import qasm2
        qc_raw = qasm2.load(str(f))
        qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS, optimization_level=1)
        problem_circuits.append((f"QAOA/{fname}", qc))

    # Trotter
    trotter_dir = ROOT / "resource" / "circuits" / "trotter"
    for fname in ["trotter_heisenberg_6q_s1.qasm", "trotter_heisenberg_8q_s1.qasm"]:
        f = trotter_dir / fname
        qc_raw = qasm2.load(str(f))
        qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS, optimization_level=1)
        problem_circuits.append((f"Trotter/{fname}", qc))

    print(f"\n{'Name':<40} {'nq':>3} {'nc':>8} {'avg_cx':>8} {'auto_dispatch':<15} {'auto_CX':>8} {'best_CX':>8} {'OK?'}")
    print("-" * 100)

    for name, qc in problem_circuits:
        n = qc.num_qubits
        nc = _nc_ratio(qc)
        sub_topo = nx.subgraph(TOPO, range(min(n, TOPO.number_of_nodes()))).copy()
        circ = Circuit.from_qiskit(qc, sub_topo)
        avg = _avg_block_cx(circ)

        from src.ZX.pass_zx_core import NC_RATIO_THRESHOLD
        if avg >= 2.5:
            dispatch = "combined" if nc > NC_RATIO_THRESHOLD else "topo_aware"
        else:
            dispatch = "zx_pre" if nc > NC_RATIO_THRESHOLD else "baseline"

        # Run auto
        try:
            t_auto = Transpiler(circ).transpile_auto()
            _, auto_cx, _ = _count(t_auto.circuit)
            eq_auto = circ.equiv(t_auto.circuit)
        except Exception as e:
            auto_cx = -1
            eq_auto = f"ERR"

        # Find best
        best_cx = 999999
        best_p = ""
        for p in ["baseline", "zx_pre", "topo_aware"]:
            try:
                t = _run(circ, p)
                _, cx, _ = _count(t.circuit)
                if cx < best_cx:
                    best_cx = cx
                    best_p = p
            except:
                pass

        ok = "OK" if auto_cx <= best_cx * 1.05 else "MISS"
        print(f"{name:<40} {n:>3} {nc:>8.4f} {avg:>8.2f} {dispatch:<15} {auto_cx:>8} {best_cx:>8}({best_p:<10}) {ok} equiv={eq_auto}")
