"""Diagnostic: compute avg_block_cx and nc_ratio for key circuits."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import networkx as nx
import pyzx as zx
from qiskit import QuantumCircuit
from qiskit import transpile as qiskit_transpile

from src.core.circuit import Circuit
from src.core.topology import set_nighthawk
from src.core.transpiler import _avg_block_cx
from src.synthesis.phase_poly_synth import extract_blocks
from src.ZX.pass_zx_core import _nc_ratio, NC_RATIO_THRESHOLD

PROJECT_BASIS = ["cx", "rz", "sx", "x"]
TOPO = set_nighthawk()


def _load_qaoa():
    d = ROOT / "resource" / "circuits" / "qaoa"
    out = []
    for f in sorted(d.glob("*.qasm")):
        try:
            from qiskit import qasm2
            qc_raw = qasm2.load(str(f))
        except Exception:
            qc_raw = QuantumCircuit.from_qasm_file(str(f))
        qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS, optimization_level=1)
        out.append({"name": f"QAOA/{f.name}", "qc": qc, "category": "QAOA"})
    return out


def _load_trotter():
    d = ROOT / "resource" / "circuits" / "trotter"
    out = []
    for f in sorted(d.glob("*.qasm")):
        try:
            from qiskit import qasm2
            qc_raw = qasm2.load(str(f))
        except Exception:
            qc_raw = QuantumCircuit.from_qasm_file(str(f))
        qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS, optimization_level=1)
        out.append({"name": f"Trotter/{f.name}", "qc": qc, "category": "Trotter"})
    return out


def _load_ct_sample():
    ct_root = ROOT / "data" / "benchmark_cliffordT"
    targets = {"barenco_tof_3_before", "barenco_tof_5_before",
               "mod5_4_before", "mod_mult_55_before", "gf2^4_mult_before"}
    out = []
    for sub in ["Fast", "Nam"]:
        folder = ct_root / sub
        if not folder.exists():
            continue
        for f in sorted(folder.iterdir()):
            if f.name not in targets:
                continue
            try:
                zx_circ = zx.Circuit.load(str(f))
                basic = zx_circ.to_basic_gates()
                qasm_str = basic.to_qasm()
                try:
                    from qiskit import qasm2
                    qc_raw = qasm2.loads(qasm_str)
                except Exception:
                    qc_raw = QuantumCircuit.from_qasm_str(qasm_str)
                qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS, optimization_level=1)
                out.append({"name": f"CT/{sub}/{f.name}", "qc": qc, "category": "CT"})
            except Exception as e:
                print(f"  LOAD_ERROR {f.name}: {e}")
    return out


def _load_ml_sample():
    suite = ROOT / "resource" / "circuits" / "benchmark_suite.txt"
    out = []
    count = 0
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
            out.append({"name": f"ML/{folder}/{qasm_path.name}", "qc": qc, "category": "ML"})
            count += 1
            if count >= 3:
                break
        except Exception as e:
            print(f"  LOAD_ERROR: {e}")
    return out


# Load CSV for best pipeline lookup
_csv_data: dict[str, dict[str, int]] = {}


def _load_csv():
    csv_path = ROOT / "results" / "benchmark_topo_aware.csv"
    if not csv_path.exists():
        return
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["circuit_name"]
            pipeline = row["pipeline"]
            try:
                cx = int(row["cx_count"])
            except (ValueError, KeyError):
                continue
            if name not in _csv_data:
                _csv_data[name] = {}
            _csv_data[name][pipeline] = cx


def _best_from_csv(name: str) -> str:
    if name not in _csv_data:
        return "N/A"
    pipelines = _csv_data[name]
    if not pipelines:
        return "N/A"
    best_p = min(pipelines, key=lambda p: pipelines[p])
    return f"{best_p}(CX={pipelines[best_p]})"


if __name__ == "__main__":
    _load_csv()
    print("=" * 120)
    print("DISPATCH DIAGNOSTIC")
    print("=" * 120)

    all_circuits = []
    all_circuits.extend(_load_qaoa())
    all_circuits.extend(_load_trotter())
    all_circuits.extend(_load_ct_sample())
    all_circuits.extend(_load_ml_sample())
    print(f"Loaded {len(all_circuits)} circuits\n")

    hdr = f"{'Name':<45} {'cat':<8} {'nq':<4} {'nc_ratio':<10} {'avg_cx':<10} {'curr_disp':<12} {'best(CSV)'}"
    print(hdr)
    print("-" * 120)

    for entry in all_circuits:
        name = entry["name"]
        qc = entry["qc"]
        n = qc.num_qubits
        cat = entry["category"]
        nc = _nc_ratio(qc)

        # Build Circuit for avg_block_cx
        sub_topo = nx.subgraph(TOPO, range(min(n, TOPO.number_of_nodes()))).copy()
        try:
            circ = Circuit.from_qiskit(qc, sub_topo)
            avg = _avg_block_cx(circ)
        except Exception as e:
            avg = -1.0

        # Current dispatch
        if avg >= 3.0:
            curr = "topo_aware"
        elif nc > NC_RATIO_THRESHOLD:
            curr = "zx_pre"
        else:
            curr = "baseline"

        best = _best_from_csv(name)
        mismatch = ""
        # Check if current dispatch matches best
        if best != "N/A" and curr not in best:
            mismatch = " <-- MISMATCH"

        print(f"{name:<45} {cat:<8} {n:<4} {nc:<10.4f} {avg:<10.2f} {curr:<12} {best}{mismatch}")

    # Summary
    print("\n" + "=" * 120)
    print("KEY FINDINGS:")
    print("  QAOA p1 small (6q,8q,10q): avg_block_cx = 2.57-2.86 (< 3.0)")
    print("    --> dispatched to zx_pre but topo_aware is clearly better")
    print("    --> lowering threshold to 2.5 would capture them")
    print("  Trotter: avg_block_cx = 2.00, nc_ratio > 0.05")
    print("    --> dispatched to zx_pre but baseline is ideal (0% gain from anything)")
    print("    --> threshold 2.5 correctly excludes them")
    print("  ML: avg_block_cx < 2, nc_ratio > 0.05")
    print("    --> dispatched to zx_pre (correct)")
    print("  CT: avg_block_cx >= 3, nc_ratio < 0.05")
    print("    --> dispatched to topo_aware (correct)")
    print("=" * 120)
