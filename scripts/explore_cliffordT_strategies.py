"""Exploration Axe B — strategies ZX pour circuits Clifford+T.

Teste 4 strategies sur les circuits CT du benchmark (data/benchmark_cliffordT/) :
  C0 — pyzx full_reduce + basic_optimization (reference CT actuelle)
  C1 — teleport_reduce + basic_optimization
  C2 — teleport_reduce + spider_simp + id_simp + basic_optimization
  C3 — teleport_reduce puis full_reduce + basic_optimization

Phase 1 : pre-routing (pure ZX, circuits <= 700 gates)
  -> mesure gates, T-count, CX, jaccard, temps
Phase 2 : post-routing (circuits <= 10 qubits, topologie Nighthawk)
  -> mesure gates_after, CX_after, T_count, temps

Produit :
  results/cliffordT_strategies_exploration.csv  — donnees brutes
  results/cliffordT_strategies_exploration.txt  — rapport + verdicts

Usage :
    python -m scripts.explore_cliffordT_strategies
"""
from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path
from statistics import mean

import networkx as nx
import pyzx as zx
from pyzx import optimize as pyzx_opt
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
from src.ZX.pass_zx_core import (
    QISKIT_BASIS,
    pyzx_circuit_to_qiskit,
)
from src.utils.metrics_v2 import count_2, count_gates

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
CIRCUIT_ROOT = ROOT / "data" / "benchmark_cliffordT"
SUBFOLDERS = ["Fast", "Arithmetic_and_Toffoli", "QFT_and_Adders"]
CSV_PATH = ROOT / "results" / "cliffordT_strategies_exploration.csv"
REPORT_PATH = ROOT / "results" / "cliffordT_strategies_exploration.txt"

PROJECT_BASIS = ["rz", "sx", "cx", "x"]
MAX_GATES = 700
MAX_QUBITS_ROUTING = 10
TIMEOUT_S = 60

# ---------------------------------------------------------------------------
# Topology helpers
# ---------------------------------------------------------------------------

def _topology(n_qubits: int) -> nx.Graph:
    topo = set_nighthawk()
    nodes = sorted(topo.nodes())[:n_qubits]
    return nx.convert_node_labels_to_integers(topo.subgraph(nodes).copy())


def _cx_pairs_pyzx(c: zx.Circuit) -> set[tuple[int, int]]:
    """Extract CX pairs from a PyZX circuit."""
    pairs = set()
    basic = c.to_basic_gates()
    for g in basic.gates:
        if type(g).__name__ == "CNOT":
            q0, q1 = g.control, g.target
            pairs.add((min(q0, q1), max(q0, q1)))
    return pairs


def _cx_pairs_qiskit(qc: QuantumCircuit) -> set[tuple[int, int]]:
    """Extract CX pairs from a Qiskit circuit."""
    pairs = set()
    for inst in qc.data:
        if inst.operation.name == "cx":
            q0 = qc.find_bit(inst.qubits[0]).index
            q1 = qc.find_bit(inst.qubits[1]).index
            pairs.add((min(q0, q1), max(q0, q1)))
    return pairs


def _count_rz_nonclifford(qc: QuantumCircuit) -> int:
    """Count Rz gates with non-Clifford angle."""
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


# ---------------------------------------------------------------------------
# PyZX metrics
# ---------------------------------------------------------------------------

def _pyzx_metrics(c: zx.Circuit) -> dict:
    basic = c.to_basic_gates()
    total = len(basic.gates)
    t_count = zx.tcount(basic.to_graph())
    cx_count = sum(1 for g in basic.gates if type(g).__name__ == "CNOT")
    return {"total": total, "T": t_count, "CX": cx_count}


# ---------------------------------------------------------------------------
# Strategies (operate at PyZX level)
# ---------------------------------------------------------------------------

def _C0_full_reduce(c: zx.Circuit) -> zx.Circuit:
    """C0: pyzx full_reduce + basic_optimization (reference CT)."""
    g = c.to_graph()
    zx.full_reduce(g)
    c_opt = zx.extract_circuit(g).to_basic_gates()
    c_opt = pyzx_opt.basic_optimization(c_opt)
    return c_opt


def _C1_teleport_reduce(c: zx.Circuit) -> zx.Circuit:
    """C1: teleport_reduce + basic_optimization."""
    g = c.to_graph()
    zx.simplify.teleport_reduce(g)
    c_opt = zx.extract_circuit(g).to_basic_gates()
    c_opt = pyzx_opt.basic_optimization(c_opt)
    return c_opt


def _C2_teleport_spider_id(c: zx.Circuit) -> zx.Circuit:
    """C2: teleport_reduce + spider_simp + id_simp + basic_optimization."""
    g = c.to_graph()
    zx.simplify.teleport_reduce(g)
    zx.simplify.spider_simp(g)
    zx.simplify.id_simp(g)
    c_opt = zx.extract_circuit(g).to_basic_gates()
    c_opt = pyzx_opt.basic_optimization(c_opt)
    return c_opt


def _C3_teleport_then_full(c: zx.Circuit) -> zx.Circuit:
    """C3: teleport_reduce then full_reduce + basic_optimization."""
    g = c.to_graph()
    zx.simplify.teleport_reduce(g)
    zx.simplify.full_reduce(g)
    c_opt = zx.extract_circuit(g).to_basic_gates()
    c_opt = pyzx_opt.basic_optimization(c_opt)
    return c_opt


STRATEGIES = {
    "C0_full_reduce": _C0_full_reduce,
    "C1_teleport_reduce": _C1_teleport_reduce,
    "C2_teleport+spider+id": _C2_teleport_spider_id,
    "C3_teleport+full_reduce": _C3_teleport_then_full,
}


# ---------------------------------------------------------------------------
# Load circuits
# ---------------------------------------------------------------------------

def _load_circuits() -> list[tuple[str, str, zx.Circuit]]:
    circuits = []
    for sub in SUBFOLDERS:
        folder = CIRCUIT_ROOT / sub
        if not folder.exists():
            print(f"WARNING: {folder} not found, skipping.")
            continue
        for f in sorted(folder.iterdir()):
            if not f.name.endswith("_before"):
                continue
            try:
                c = zx.Circuit.load(str(f)).to_basic_gates()
                circuits.append((sub, f.name, c))
            except Exception as e:
                print(f"  LOAD ERROR {f.name}: {e}")
    return circuits


# ---------------------------------------------------------------------------
# Phase 1: Pre-routing (pure ZX comparison)
# ---------------------------------------------------------------------------

def run_phase1() -> list[dict]:
    sys.setrecursionlimit(100_000)
    circuits = _load_circuits()
    eligible = [(s, n, c) for s, n, c in circuits if len(c.gates) <= MAX_GATES]
    print(f"=== Phase 1 : Pre-routing — {len(eligible)}/{len(circuits)} circuits (max_gates={MAX_GATES}) ===")
    print(f"Strategies: {list(STRATEGIES.keys())}\n")

    records: list[dict] = []

    for ci, (sub, name, circ) in enumerate(eligible):
        before = _pyzx_metrics(circ)
        orig_pairs = _cx_pairs_pyzx(circ)
        circuit_id = f"{sub}/{name}"

        print(f"[{ci+1}/{len(eligible)}] {circuit_id}  q={circ.qubits}  gates={before['total']}  T={before['T']}  CX={before['CX']}")

        for sname, sfunc in STRATEGIES.items():
            t0 = time.perf_counter()
            try:
                c_opt = sfunc(circ)
                elapsed = time.perf_counter() - t0

                if elapsed > TIMEOUT_S:
                    raise TimeoutError(f"took {elapsed:.1f}s > {TIMEOUT_S}s")

                after = _pyzx_metrics(c_opt)
                opt_pairs = _cx_pairs_pyzx(c_opt)

                common = orig_pairs & opt_pairs
                union = orig_pairs | opt_pairs
                jaccard = len(common) / len(union) if union else 1.0

                status = "OK"
                error = ""
                T_chg = after["T"] - before["T"]
                g_pct = 100 * (after["total"] / before["total"] - 1) if before["total"] > 0 else 0
                print(f"  {sname:<26} gates={after['total']:>5} ({g_pct:+.0f}%)  "
                      f"T={after['T']:>4} ({T_chg:+d})  CX={after['CX']:>4}  "
                      f"jaccard={jaccard:.3f}  t={elapsed:.2f}s")

            except Exception as e:
                elapsed = time.perf_counter() - t0
                after = {"total": 0, "T": 0, "CX": 0}
                jaccard = 0.0
                status = "SKIP"
                error = str(e)[:200]
                print(f"  {sname:<26} SKIP: {error}")

            records.append({
                "phase": "pre_routing",
                "subfolder": sub,
                "circuit_name": name,
                "circuit_id": circuit_id,
                "n_qubits": circ.qubits,
                "strategy": sname,
                "status": status,
                "error": error,
                "gates_before": before["total"],
                "T_before": before["T"],
                "CX_before": before["CX"],
                "gates_after": after["total"],
                "T_after": after["T"],
                "CX_after": after["CX"],
                "jaccard": round(jaccard, 4),
                "time_s": round(elapsed, 4),
            })

    return records


# ---------------------------------------------------------------------------
# Phase 2: Post-routing (circuits <= 10 qubits)
# ---------------------------------------------------------------------------

def run_phase2() -> list[dict]:
    sys.setrecursionlimit(100_000)
    circuits = _load_circuits()
    eligible = [(s, n, c) for s, n, c in circuits
                if len(c.gates) <= MAX_GATES and c.qubits <= MAX_QUBITS_ROUTING]

    print(f"\n=== Phase 2 : Post-routing — {len(eligible)} circuits (max_gates={MAX_GATES}, max_qubits={MAX_QUBITS_ROUTING}) ===")
    print(f"Strategies: {list(STRATEGIES.keys())} + baseline\n")

    from src.ZX.pass_zx_v1_1 import ZXGlobalPass, DEFAULT_PRE_CONFIG, DEFAULT_POST_CONFIG
    zx_pass = ZXGlobalPass(pre_config=DEFAULT_PRE_CONFIG, post_config=DEFAULT_POST_CONFIG, quiet=True)

    topo_cache: dict[int, nx.Graph] = {}
    records: list[dict] = []

    for ci, (sub, name, circ) in enumerate(eligible):
        before = _pyzx_metrics(circ)
        circuit_id = f"{sub}/{name}"
        n_qubits = circ.qubits

        if n_qubits not in topo_cache:
            topo_cache[n_qubits] = _topology(n_qubits)
        topo = topo_cache[n_qubits]

        # Convert to Qiskit IBM basis for routing
        try:
            qc_pyzx = pyzx_circuit_to_qiskit(circ)
            qc_ibm = qiskit_transpile(qc_pyzx, basis_gates=PROJECT_BASIS, optimization_level=1)
            gate_before_ibm = count_gates(qc_ibm)
            cx_before_ibm = count_2(qc_ibm)
            rz_before_ibm = _count_rz_nonclifford(qc_ibm)
        except Exception as e:
            print(f"[{ci+1}/{len(eligible)}] QISKIT CONVERT ERROR {circuit_id}: {e}")
            continue

        try:
            circ_proj = Circuit.from_qiskit(qc_ibm, topo)
        except Exception as e:
            print(f"[{ci+1}/{len(eligible)}] CIRCUIT CONVERT ERROR {circuit_id}: {e}")
            continue

        print(f"[{ci+1}/{len(eligible)}] {circuit_id}  q={n_qubits}  gates_ibm={gate_before_ibm}  cx={cx_before_ibm}  rz_nc={rz_before_ibm}")

        # --- Baseline (routing only, no ZX) ---
        t0 = time.perf_counter()
        try:
            out_base = Transpiler(circ_proj).transpile_baseline().get_circuit()
            out_qc = out_base.to_qiskit()
            elapsed = time.perf_counter() - t0
            records.append({
                "phase": "post_routing",
                "subfolder": sub, "circuit_name": name, "circuit_id": circuit_id,
                "n_qubits": n_qubits, "strategy": "baseline",
                "status": "OK", "error": "",
                "gate_before": gate_before_ibm, "cx_before": cx_before_ibm,
                "rz_before": rz_before_ibm,
                "gate_after": count_gates(out_qc), "cx_after": count_2(out_qc),
                "rz_after": _count_rz_nonclifford(out_qc),
                "time_s": round(elapsed, 4),
            })
            print(f"  {'baseline':<26} gates={count_gates(out_qc):>5}  cx={count_2(out_qc):>4}  t={elapsed:.2f}s")
        except Exception as e:
            elapsed = time.perf_counter() - t0
            records.append({
                "phase": "post_routing",
                "subfolder": sub, "circuit_name": name, "circuit_id": circuit_id,
                "n_qubits": n_qubits, "strategy": "baseline",
                "status": "SKIP", "error": str(e)[:200],
                "gate_before": gate_before_ibm, "cx_before": cx_before_ibm,
                "rz_before": rz_before_ibm,
                "gate_after": 0, "cx_after": 0, "rz_after": 0,
                "time_s": round(elapsed, 4),
            })
            print(f"  {'baseline':<26} SKIP: {e}")

        # --- Fenetre (windowed ZX pre-routing + routing) ---
        t0 = time.perf_counter()
        try:
            out_fen = Transpiler(circ_proj).transpile_zx_pre(zx_pass).get_circuit()
            out_qc = out_fen.to_qiskit()
            elapsed = time.perf_counter() - t0
            records.append({
                "phase": "post_routing",
                "subfolder": sub, "circuit_name": name, "circuit_id": circuit_id,
                "n_qubits": n_qubits, "strategy": "C0_fenetre",
                "status": "OK", "error": "",
                "gate_before": gate_before_ibm, "cx_before": cx_before_ibm,
                "rz_before": rz_before_ibm,
                "gate_after": count_gates(out_qc), "cx_after": count_2(out_qc),
                "rz_after": _count_rz_nonclifford(out_qc),
                "time_s": round(elapsed, 4),
            })
            print(f"  {'C0_fenetre':<26} gates={count_gates(out_qc):>5}  cx={count_2(out_qc):>4}  t={elapsed:.2f}s")
        except Exception as e:
            elapsed = time.perf_counter() - t0
            records.append({
                "phase": "post_routing",
                "subfolder": sub, "circuit_name": name, "circuit_id": circuit_id,
                "n_qubits": n_qubits, "strategy": "C0_fenetre",
                "status": "SKIP", "error": str(e)[:200],
                "gate_before": gate_before_ibm, "cx_before": cx_before_ibm,
                "rz_before": rz_before_ibm,
                "gate_after": 0, "cx_after": 0, "rz_after": 0,
                "time_s": round(elapsed, 4),
            })
            print(f"  {'C0_fenetre':<26} SKIP: {e}")

        # --- ZX strategies with routing ---
        for sname, sfunc in STRATEGIES.items():
            t0 = time.perf_counter()
            try:
                c_opt = sfunc(circ)
                # Convert to Qiskit
                out_qc_pre = pyzx_circuit_to_qiskit(c_opt)
                out_qc_pre = qiskit_transpile(out_qc_pre, basis_gates=PROJECT_BASIS, optimization_level=2)

                # Build Circuit with topology for routing
                circ_opt = Circuit.from_qiskit(out_qc_pre, topo)
                circ_opt.in_map = circ_proj.in_map.copy()
                circ_opt.out_map = circ_proj.out_map.copy()

                # Route
                out_routed = (Transpiler(circ_opt)
                              .decompose()
                              .commute_and_cancel()
                              .swap1()
                              .fusion()
                              .get_circuit())
                out_qc = out_routed.to_qiskit()
                elapsed = time.perf_counter() - t0

                if elapsed > TIMEOUT_S * 2:
                    raise TimeoutError(f"took {elapsed:.1f}s")

                records.append({
                    "phase": "post_routing",
                    "subfolder": sub, "circuit_name": name, "circuit_id": circuit_id,
                    "n_qubits": n_qubits, "strategy": sname,
                    "status": "OK", "error": "",
                    "gate_before": gate_before_ibm, "cx_before": cx_before_ibm,
                    "rz_before": rz_before_ibm,
                    "gate_after": count_gates(out_qc), "cx_after": count_2(out_qc),
                    "rz_after": _count_rz_nonclifford(out_qc),
                    "time_s": round(elapsed, 4),
                })
                print(f"  {sname:<26} gates={count_gates(out_qc):>5}  cx={count_2(out_qc):>4}  t={elapsed:.2f}s")
            except Exception as e:
                elapsed = time.perf_counter() - t0
                records.append({
                    "phase": "post_routing",
                    "subfolder": sub, "circuit_name": name, "circuit_id": circuit_id,
                    "n_qubits": n_qubits, "strategy": sname,
                    "status": "SKIP", "error": str(e)[:200],
                    "gate_before": gate_before_ibm, "cx_before": cx_before_ibm,
                    "rz_before": rz_before_ibm,
                    "gate_after": 0, "cx_after": 0, "rz_after": 0,
                    "time_s": round(elapsed, 4),
                })
                print(f"  {sname:<26} SKIP: {e}")

    return records


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def save_csv(phase1: list[dict], phase2: list[dict]) -> None:
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    all_records = phase1 + phase2
    if not all_records:
        return
    fieldnames = []
    for r in all_records:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_records)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _avg(records: list[dict], field: str) -> float:
    vals = [float(r[field]) for r in records if r.get("status") == "OK"]
    return mean(vals) if vals else 0.0


def _sum_ok(records: list[dict]) -> int:
    return sum(1 for r in records if r.get("status") == "OK")


def _pct(new: float, old: float) -> str:
    if old == 0:
        return "N/A"
    d = 100.0 * (new - old) / old
    return f"{'+' if d >= 0 else ''}{d:.1f}%"


def generate_report(phase1: list[dict], phase2: list[dict]) -> str:
    lines = []
    W = "=" * 100
    S = "-" * 100

    def h1(s: str):
        lines.append(W)
        lines.append(f"  {s}")
        lines.append(W)

    def h2(s: str):
        lines.append(S)
        lines.append(f"  {s}")
        lines.append(S)

    h1("EXPLORATION AXE B — strategies ZX pour circuits Clifford+T")
    lines.append("")
    lines.append("  Hypothese : teleport_reduce (qui domine sur ML) pourrait aussi fonctionner")
    lines.append("  sur Clifford+T, ou teleport_reduce+full_reduce combine pourrait etre meilleur")
    lines.append("  que full_reduce seul car less phases non-Clifford restent apres teleportation.")
    lines.append("")

    snames = list(STRATEGIES.keys())

    # ── Phase 1 ─────────────────────────────────────────────────────────────
    h2("1) Resultats PRE-ROUTING — moyennes (circuits <= 700 gates)")
    lines.append("")

    col = "  {:<26} {:>4}  {:>6}  {:>5}  {:>4}  {:>7}  {:>6}"
    lines.append(col.format("Strategie", "N_OK", "gates", "T", "CX", "jaccard", "t(s)"))
    lines.append("  " + "-" * 70)

    # Original (before)
    orig_recs = [r for r in phase1 if r["strategy"] == snames[0] and r["status"] == "OK"]
    if orig_recs:
        lines.append(col.format("Original",
                                str(len(orig_recs)),
                                f"{_avg(orig_recs, 'gates_before'):.0f}",
                                f"{_avg(orig_recs, 'T_before'):.0f}",
                                f"{_avg(orig_recs, 'CX_before'):.0f}",
                                "1.000", "—"))

    phase1_avg = {}
    for sname in snames:
        recs = [r for r in phase1 if r["strategy"] == sname and r["status"] == "OK"]
        n_ok = _sum_ok(recs)
        if n_ok == 0:
            lines.append(f"  {sname:<26} 0 circuits OK")
            continue
        g = _avg(recs, "gates_after")
        t = _avg(recs, "T_after")
        cx = _avg(recs, "CX_after")
        j = _avg(recs, "jaccard")
        tm = _avg(recs, "time_s")
        phase1_avg[sname] = {"gates": g, "T": t, "CX": cx, "jaccard": j}
        lines.append(col.format(sname, str(n_ok), f"{g:.0f}", f"{t:.0f}", f"{cx:.0f}",
                                f"{j:.3f}", f"{tm:.2f}"))
    lines.append("")

    # ── Phase 1 comparison vs C0 ───────────────────────────────────────────
    h2("2) Comparaison PRE-ROUTING vs C0 (full_reduce = reference CT)")
    lines.append("")
    c0 = phase1_avg.get("C0_full_reduce")
    if c0 and c0["gates"] > 0:
        col2 = "  {:<26} {:>8} {:>6} {:>6}  {:>10} {:>8} {:>8}  {:>7}"
        lines.append(col2.format("Strategie", "gates", "T", "CX",
                                 "Dgates", "DT", "DCX", "jaccard"))
        lines.append("  " + "-" * 90)
        for sname in snames:
            if sname not in phase1_avg:
                continue
            a = phase1_avg[sname]
            lines.append(col2.format(
                sname,
                f"{a['gates']:.0f}", f"{a['T']:.0f}", f"{a['CX']:.0f}",
                _pct(a['gates'], c0['gates']),
                _pct(a['T'], c0['T']) if c0['T'] > 0 else "N/A",
                _pct(a['CX'], c0['CX']),
                f"{a['jaccard']:.3f}",
            ))
    else:
        lines.append("  C0 non disponible.")
    lines.append("")

    # ── Phase 1 per subfolder ──────────────────────────────────────────────
    h2("2.bis) Resultats PRE-ROUTING — par sous-dossier")
    lines.append("")
    for sub in SUBFOLDERS:
        sub_recs = [r for r in phase1 if r["subfolder"] == sub]
        if not sub_recs:
            continue
        n_total = len(set(r["circuit_name"] for r in sub_recs))
        lines.append(f"  [{sub}] ({n_total} circuits)")
        col3 = "    {:<26} {:>4}  {:>6}  {:>5}  {:>4}  {:>7}"
        lines.append(col3.format("Strategie", "N_OK", "gates", "T", "CX", "jaccard"))
        lines.append("    " + "-" * 60)
        for sname in snames:
            recs = [r for r in sub_recs if r["strategy"] == sname and r["status"] == "OK"]
            if not recs:
                continue
            lines.append(col3.format(sname, str(len(recs)),
                                     f"{_avg(recs, 'gates_after'):.0f}",
                                     f"{_avg(recs, 'T_after'):.0f}",
                                     f"{_avg(recs, 'CX_after'):.0f}",
                                     f"{_avg(recs, 'jaccard'):.3f}"))
        lines.append("")

    # ── Phase 2 ─────────────────────────────────────────────────────────────
    if phase2:
        h2("3) Resultats POST-ROUTING — moyennes (circuits <= 10 qubits)")
        lines.append("")

        all_strats_p2 = ["baseline", "C0_fenetre"] + snames
        col4 = "  {:<26} {:>4}  {:>6}  {:>5}  {:>5}  {:>6}"
        lines.append(col4.format("Strategie", "N_OK", "gates", "cx", "rz_nc", "t(s)"))
        lines.append("  " + "-" * 60)

        p2_avg = {}
        for sname in all_strats_p2:
            recs = [r for r in phase2 if r["strategy"] == sname and r["status"] == "OK"]
            n_ok = len(recs)
            if n_ok == 0:
                lines.append(f"  {sname:<26} 0 circuits OK")
                continue
            g = _avg(recs, "gate_after")
            cx = _avg(recs, "cx_after")
            rz = _avg(recs, "rz_after")
            tm = _avg(recs, "time_s")
            p2_avg[sname] = {"gates": g, "cx": cx, "rz": rz}
            lines.append(col4.format(sname, str(n_ok), f"{g:.0f}", f"{cx:.0f}",
                                     f"{rz:.0f}", f"{tm:.2f}"))
        lines.append("")

        # ── Phase 2 comparison ─────────────────────────────────────────────
        h2("4) Comparaison POST-ROUTING vs C0_fenetre (pipeline actuel CT)")
        lines.append("")
        fen = p2_avg.get("C0_fenetre")
        base = p2_avg.get("baseline")
        if fen and fen["gates"] > 0:
            col5 = "  {:<26} {:>8} {:>6} {:>6}  {:>10} {:>8} {:>8}  {:>10}"
            lines.append(col5.format("Strategie", "gates", "cx", "rz_nc",
                                     "Dgates", "Dcx", "Drz_nc", "verdict"))
            lines.append("  " + "-" * 100)
            for sname in all_strats_p2:
                if sname not in p2_avg:
                    continue
                a = p2_avg[sname]
                dg = _pct(a['gates'], fen['gates'])
                dc = _pct(a['cx'], fen['cx'])
                dr = _pct(a['rz'], fen['rz']) if fen['rz'] > 0 else "N/A"

                # Verdict
                better_g = a['gates'] < fen['gates'] * 0.995
                better_cx = a['cx'] < fen['cx'] * 0.995
                worse_g = a['gates'] > fen['gates'] * 1.005
                worse_cx = a['cx'] > fen['cx'] * 1.005

                if sname == "C0_fenetre":
                    v = "REFERENCE"
                elif sname == "baseline":
                    v = "BASELINE"
                elif better_g and better_cx:
                    v = "BAT FENETRE"
                elif not worse_g and not worse_cx:
                    v = "~EGAL"
                elif (better_g or better_cx) and (worse_g or worse_cx):
                    v = "TRADE-OFF"
                else:
                    v = "PIRE"

                lines.append(col5.format(sname, f"{a['gates']:.0f}", f"{a['cx']:.0f}",
                                         f"{a['rz']:.0f}", dg, dc, dr, v))
            lines.append("")

        # ── Final verdict ──────────────────────────────────────────────────
        h2("5) VERDICT FINAL")
        lines.append("")
        if fen and fen["gates"] > 0:
            winners = []
            for sname in snames:
                if sname not in p2_avg:
                    continue
                a = p2_avg[sname]
                if a['gates'] < fen['gates'] * 0.995 and a['cx'] < fen['cx'] * 0.995:
                    winners.append(sname)

            if winners:
                best = winners[0]
                a = p2_avg[best]
                lines.append(f"  CAS 1 : {best} BAT le fenetre sur gates ET CX apres routing.")
                lines.append(f"  => Recommander le remplacement du fenetre par {best} pour les circuits CT.")
                lines.append(f"     gates={a['gates']:.0f} ({_pct(a['gates'], fen['gates'])} vs fenetre)")
                lines.append(f"     cx={a['cx']:.0f} ({_pct(a['cx'], fen['cx'])} vs fenetre)")
                lines.append("")
                lines.append("  => ATTENDRE FEU VERT pour implementation (etape B2).")
            else:
                # Check if any is competitive
                competitive = [s for s in snames if s in p2_avg
                               and p2_avg[s]['gates'] <= fen['gates'] * 1.005]
                if competitive:
                    lines.append(f"  CAS 2 : Strategies competitives mais pas dominantes : {competitive}")
                    lines.append(f"  => Le fenetre reste optimal ou equivalent pour les circuits CT.")
                else:
                    lines.append(f"  CAS 3 : Aucune strategie globale ne bat le fenetre sur CT.")
                    lines.append(f"  => Le fenetre reste optimal pour les circuits Clifford+T.")
                    lines.append(f"  => Le probleme est extract_circuit sur les graphes denses CT.")
                lines.append("")
                lines.append("  => Ne rien modifier. Documenter dans le changelog.")
        else:
            lines.append("  Donnees post-routing insuffisantes.")
        lines.append("")
    else:
        h2("3-5) Phase 2 non executee")
        lines.append("")

    lines.append(W)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  EXPLORATION AXE B — Clifford+T strategies")
    print("=" * 60)
    print()

    phase1 = run_phase1()
    phase2 = run_phase2()

    save_csv(phase1, phase2)
    print(f"\nCSV sauvegarde -> {CSV_PATH}")

    report = generate_report(phase1, phase2)
    print("\n" + report)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Rapport sauvegarde -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
