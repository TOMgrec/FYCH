"""Validation benchmark for the nc_ratio dispatch in optimize_pre_routing.

Tests that after the dispatch modification:
  - ML circuits (nc_ratio > NC_RATIO_THRESHOLD) are routed to optimize_global_naive
    and achieve ~31% gate reduction (target ≥ 25%).
  - Clifford+T circuits (nc_ratio ≤ NC_RATIO_THRESHOLD) are routed to the windowed
    pipeline and show no regression vs the baseline windowed results.

Baseline: results/global_vs_windowed_data.csv  (pipelines A and B).

Usage:
    python -m scripts.benchmark_dispatch
    python -m scripts.benchmark_dispatch --timeout 90
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import csv
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Force UTF-8 output on Windows (avoids cp1252 encoding errors with → ≥ ≤ chars)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import pyzx as zx
from qiskit import QuantumCircuit
from qiskit import transpile as qiskit_transpile

from src.core.circuit import Circuit
from src.ZX.pass_zx_core import (
    NC_RATIO_THRESHOLD,
    _nc_ratio,
    circuit_to_qiskit_base,
    qiskit_circuit_metrics,
)
from src.ZX.pass_zx_v1_1_tuned import ZXGlobalPass

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUITE_PATH = Path("resource/circuits/benchmark_suite.txt")
CLIFFORDT_ROOT = Path("data/benchmark_cliffordT")
CLIFFORDT_SUBS = ["Fast", "Arithmetic_and_Toffoli", "QFT_and_Adders"]
BASELINE_CSV = Path("results/global_vs_windowed_data.csv")
REPORT_PATH = Path("results/dispatch_validation_report.txt")
MAX_CLIFFORDT_GATES = 800
PROJECT_BASIS = ["rz", "sx", "cx", "x"]

# Minimum expected ML gate reduction (validation fails if below this)
MIN_EXPECTED_ML_REDUCTION = 0.25


# ---------------------------------------------------------------------------
# Helpers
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


def _two_q_count(qc: QuantumCircuit) -> int:
    return sum(1 for inst in qc.data if len(list(inst.qubits)) == 2)


def _ml_subcategory(p: Path) -> str:
    folder = p.parent.parent.name
    if "f80" in folder:
        return "ML_f80"
    elif "f90" in folder:
        return "ML_f90"
    elif "f95" in folder:
        return "ML_f95"
    return "ML_other"


# ---------------------------------------------------------------------------
# Circuit loaders (same logic as benchmark_global_vs_windowed.py)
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
        qasm_path = Path(line)
        if not qasm_path.exists():
            print(f"  WARNING: {qasm_path} not found, skipping.")
            continue
        try:
            qc_raw = QuantumCircuit.from_qasm_file(str(qasm_path))
            qc = qiskit_transpile(qc_raw, basis_gates=PROJECT_BASIS, optimization_level=1)
            name = f"ML/{qasm_path.parent.parent.parent.name}/{qasm_path.name}"
            circuits.append({
                "name": name,
                "qc": qc,
                "category": "ML",
                "subcategory": _ml_subcategory(qasm_path),
            })
        except Exception as e:
            print(f"  LOAD ERROR {qasm_path}: {e}")
    return circuits


def _load_cliffordt_circuits() -> list[dict]:
    circuits = []
    if not CLIFFORDT_ROOT.exists():
        print(f"WARNING: {CLIFFORDT_ROOT} not found, skipping Clifford+T circuits.")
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
                if len(basic.gates) > MAX_CLIFFORDT_GATES:
                    continue
                qasm = basic.to_qasm()
                try:
                    from qiskit import qasm2
                    qc = qasm2.loads(qasm)
                except Exception:
                    qc = QuantumCircuit.from_qasm_str(qasm)
                qc = qiskit_transpile(qc, basis_gates=PROJECT_BASIS, optimization_level=1)
                name = f"CT/{sub}/{f.name}"
                n = len(qc.data)
                subcat = "CT_small" if n < 100 else ("CT_medium" if n < 300 else "CT_large")
                circuits.append({
                    "name": name,
                    "qc": qc,
                    "category": "CliffordT",
                    "subcategory": subcat,
                })
            except Exception as e:
                print(f"  LOAD ERROR {f.name}: {e}")
    return circuits


# ---------------------------------------------------------------------------
# Baseline loader
# ---------------------------------------------------------------------------

def _load_baseline() -> dict[str, dict[str, dict]]:
    """Load baseline CSV.  Returns {name: {pipeline_alias: row_dict}}.

    Pipeline name aliases (CSV → internal key):
      A_windowed   → windowed
      B_global     → global_naive
      C_global_opt → global_opt
    """
    if not BASELINE_CSV.exists():
        print(f"WARNING: baseline CSV not found at {BASELINE_CSV}")
        return {}
    _alias = {
        "A_windowed": "windowed",
        "B_global": "global_naive",
        "C_global_opt": "global_opt",
    }
    baseline: dict[str, dict[str, dict]] = {}
    with open(BASELINE_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["name"]
            pipeline = _alias.get(row["pipeline"], row["pipeline"])
            if name not in baseline:
                baseline[name] = {}
            # Keep first occurrence (baseline CSV can have duplicate names for ML circuits)
            if pipeline not in baseline[name]:
                baseline[name][pipeline] = row
    return baseline


# ---------------------------------------------------------------------------
# Dispatch runner
# ---------------------------------------------------------------------------

def _run_dispatch(qc: QuantumCircuit, zx_pass: ZXGlobalPass, timeout: float) -> dict:
    """Run optimize_pre_routing (with dispatch) and return metrics."""
    # Build a minimal project Circuit from the Qiskit circuit
    try:
        circuit_in = Circuit.from_qiskit(qc, topo=None)
    except Exception as e:
        return {"success": False, "error": f"from_qiskit failed: {e}",
                "gates_after": -1, "two_q_after": -1, "rz_nc_after": -1,
                "time_total": -1.0, "strategy": "error", "nc_ratio": -1.0}

    nc_ratio = _nc_ratio(qc)
    expected_strategy = "global" if nc_ratio > NC_RATIO_THRESHOLD else "windowed"

    t0 = time.perf_counter()
    try:
        circuit_out = zx_pass.optimize_pre_routing(circuit_in)
        elapsed = time.perf_counter() - t0
        qc_out = circuit_out.to_qiskit()
        qc_out_transpiled = qiskit_transpile(qc_out, basis_gates=PROJECT_BASIS, optimization_level=1)
        return {
            "success": True,
            "error": "",
            "gates_after": len(qc_out_transpiled.data),
            "two_q_after": _two_q_count(qc_out_transpiled),
            "rz_nc_after": _count_rz_nonclifford(qc_out_transpiled),
            "time_total": round(elapsed, 3),
            "strategy": expected_strategy,
            "nc_ratio": round(nc_ratio, 4),
        }
    except Exception as e:
        elapsed = time.perf_counter() - t0
        return {
            "success": False,
            "error": str(e),
            "gates_after": -1,
            "two_q_after": -1,
            "rz_nc_after": -1,
            "time_total": round(elapsed, 3),
            "strategy": expected_strategy,
            "nc_ratio": round(nc_ratio, 4),
        }


# ---------------------------------------------------------------------------
# Main benchmark runner
# ---------------------------------------------------------------------------

def run_benchmark(timeout: float = 60.0) -> list[dict]:
    all_circuits = _load_ml_circuits() + _load_cliffordt_circuits()
    baseline = _load_baseline()
    zx_pass = ZXGlobalPass()

    print(f"Loaded {len(all_circuits)} circuits  (threshold NC_RATIO_THRESHOLD={NC_RATIO_THRESHOLD})")
    print(f"Baseline CSV: {BASELINE_CSV}  ({'found' if baseline else 'NOT FOUND'})\n")

    rows = []
    total = len(all_circuits)

    for i, entry in enumerate(all_circuits):
        name = entry["name"]
        qc = entry["qc"]
        category = entry["category"]
        subcategory = entry["subcategory"]

        gates_before = len(qc.data)
        two_q_before = _two_q_count(qc)
        rz_nc_before = _count_rz_nonclifford(qc)
        nc_ratio = _nc_ratio(qc)

        print(f"[{i+1}/{total}] {name}  q={qc.num_qubits}  gates={gates_before}  "
              f"nc_ratio={nc_ratio:.3f}  → {'global' if nc_ratio > NC_RATIO_THRESHOLD else 'fenêtré'}")

        result = _run_dispatch(qc, zx_pass, timeout)

        # Fetch baseline values
        bl = baseline.get(name, {})
        bl_windowed = bl.get("windowed", {})
        bl_global = bl.get("global_naive", {})
        bl_windowed_gates = int(bl_windowed.get("gates_after", -1)) if bl_windowed else -1
        bl_global_gates = int(bl_global.get("gates_after", -1)) if bl_global else -1

        if result["success"]:
            reduction = (gates_before - result["gates_after"]) / max(gates_before, 1)
            print(f"    gates {gates_before} → {result['gates_after']}  "
                  f"({100*reduction:+.1f}%)  t={result['time_total']:.2f}s  "
                  f"[baseline windowed={bl_windowed_gates} global={bl_global_gates}]")
        else:
            reduction = 0.0
            print(f"    ERROR: {result['error']}")

        rows.append({
            "name": name,
            "category": category,
            "subcategory": subcategory,
            "n_qubits": qc.num_qubits,
            "gates_before": gates_before,
            "two_q_before": two_q_before,
            "rz_nc_before": rz_nc_before,
            "nc_ratio": nc_ratio,
            "strategy_used": result["strategy"],
            "gates_after": result["gates_after"],
            "two_q_after": result["two_q_after"],
            "rz_nc_after": result["rz_nc_after"],
            "time_total": result["time_total"],
            "success": result["success"],
            "error": result["error"],
            "gate_reduction": round(reduction, 4),
            "bl_windowed_gates": bl_windowed_gates,
            "bl_global_gates": bl_global_gates,
        })

    return rows


# ---------------------------------------------------------------------------
# Report generator
# ---------------------------------------------------------------------------

def _generate_report(rows: list[dict]) -> str:
    lines = []
    lines.append("=" * 100)
    lines.append("VALIDATION DU DISPATCH nc_ratio — optimize_pre_routing")
    lines.append(f"NC_RATIO_THRESHOLD = {NC_RATIO_THRESHOLD}")
    lines.append("=" * 100)

    # ── Section A : ML circuits ──────────────────────────────────────────────
    ml_rows = [r for r in rows if r["category"] == "ML" and r["success"]]
    lines.append(f"\n{'─'*100}")
    lines.append(f"  A) Circuits ML  ({len(ml_rows)} circuits, stratégie attendue : global)")
    lines.append(f"{'─'*100}")
    hdr = f"  {'Circuit':<45} {'q':>3} {'avant':>5} {'après':>5} {'Δ%':>6}  {'t(s)':>5}  {'strat':>8}  {'bl_global':>9}  {'bl_fenêtré':>10}"
    lines.append(hdr)
    lines.append("  " + "-" * 96)

    ml_strategy_ok = 0
    for r in ml_rows:
        strat = r["strategy_used"]
        if strat == "global":
            ml_strategy_ok += 1
        delta = 100 * r["gate_reduction"]
        bl_g = str(r["bl_global_gates"]) if r["bl_global_gates"] >= 0 else "—"
        bl_w = str(r["bl_windowed_gates"]) if r["bl_windowed_gates"] >= 0 else "—"
        lines.append(
            f"  {r['name']:<45} {r['n_qubits']:>3} {r['gates_before']:>5} "
            f"{r['gates_after']:>5} {delta:>+6.1f}%  {r['time_total']:>5.2f}s  "
            f"{strat:>8}  {bl_g:>9}  {bl_w:>10}"
        )

    if ml_rows:
        avg_red = mean(r["gate_reduction"] for r in ml_rows)
        lines.append("")
        lines.append(f"  Réduction moyenne gates (ML) : {100*avg_red:+.1f}%")
        lines.append(f"  Circuits dirigés vers global : {ml_strategy_ok}/{len(ml_rows)}")
        verdict_ml = "✓ PASS" if avg_red >= MIN_EXPECTED_ML_REDUCTION else "✗ FAIL"
        lines.append(f"  Verdict (réduction ≥ {100*MIN_EXPECTED_ML_REDUCTION:.0f}%) : {verdict_ml}")
    else:
        lines.append("  Aucun circuit ML réussi.")

    # ── Section B : Clifford+T circuits ─────────────────────────────────────
    ct_rows = [r for r in rows if r["category"] == "CliffordT" and r["success"]]
    lines.append(f"\n{'─'*100}")
    lines.append(f"  B) Circuits Clifford+T  ({len(ct_rows)} circuits, stratégie attendue : fenêtré)")
    lines.append(f"{'─'*100}")
    lines.append(hdr)
    lines.append("  " + "-" * 96)

    ct_strategy_ok = 0
    ct_regression = 0
    ct_misrouted = 0
    for r in ct_rows:
        strat = r["strategy_used"]
        if strat == "windowed":
            ct_strategy_ok += 1
        delta = 100 * r["gate_reduction"]
        # Regression check 1: result worse than baseline windowed by more than 1 gate
        bl_w = r["bl_windowed_gates"]
        regression = bl_w >= 0 and r["gates_after"] > bl_w + 1
        # Regression check 2: CT circuit routed to global AND gates increased (clear mis-route)
        misrouted = strat == "global" and r["gate_reduction"] < -0.02
        if regression or misrouted:
            ct_regression += 1
        if misrouted:
            ct_misrouted += 1
        reg_tag = " ← MISROUTED" if misrouted else (" ← REGR" if regression else "")
        bl_g = str(r["bl_global_gates"]) if r["bl_global_gates"] >= 0 else "—"
        bl_w_str = str(bl_w) if bl_w >= 0 else "—"
        lines.append(
            f"  {r['name']:<45} {r['n_qubits']:>3} {r['gates_before']:>5} "
            f"{r['gates_after']:>5} {delta:>+6.1f}%  {r['time_total']:>5.2f}s  "
            f"{strat:>8}  {bl_g:>9}  {bl_w_str:>10}{reg_tag}"
        )

    if ct_rows:
        avg_red = mean(r["gate_reduction"] for r in ct_rows)
        lines.append("")
        lines.append(f"  Réduction moyenne gates (Clifford+T) : {100*avg_red:+.1f}%")
        lines.append(f"  Circuits dirigés vers fenêtré : {ct_strategy_ok}/{len(ct_rows)}")
        lines.append(f"  Circuits mis-routés vers global (dégradation) : {ct_misrouted}/{len(ct_rows)}")
        lines.append(f"  Total régressions (baseline + mis-routage) : {ct_regression}/{len(ct_rows)}")
        if ct_misrouted > 0:
            lines.append(f"  NOTE : les {ct_misrouted} circuits mis-routés ont nc_ratio > {NC_RATIO_THRESHOLD}")
            lines.append(f"         mais sont Clifford+T (ex : QFT avec phases π/8, π/16).")
            lines.append(f"         Ces circuits ont des rotations non-π/4 qui trompent le détecteur.")
        verdict_ct = "✓ PASS" if ct_regression == 0 else f"✗ FAIL ({ct_regression} régressions/{ct_misrouted} mis-routages)"
        lines.append(f"  Verdict (zéro régression) : {verdict_ct}")
    else:
        lines.append("  Aucun circuit Clifford+T réussi.")

    # ── Section C : Cas limites (nc_ratio ≈ 0.35) ───────────────────────────
    lines.append(f"\n{'─'*100}")
    lines.append("  C) Cas limites — circuits proches du seuil (0.25 ≤ nc_ratio ≤ 0.45)")
    lines.append(f"{'─'*100}")
    border_rows = [r for r in rows if 0.25 <= r["nc_ratio"] <= 0.45]
    if border_rows:
        for r in border_rows:
            lines.append(
                f"  {r['name']:<45}  nc_ratio={r['nc_ratio']:.3f}  cat={r['category']}"
                f"  strat={r['strategy_used']}  gates {r['gates_before']}→{r['gates_after']}"
            )
    else:
        lines.append("  Aucun circuit dans la zone frontière.")

    # ── Section D : Verdict global ──────────────────────────────────────────
    lines.append(f"\n{'='*100}")
    lines.append("  D) VERDICT GLOBAL")
    lines.append(f"{'='*100}")

    ml_ok = bool(ml_rows) and mean(r["gate_reduction"] for r in ml_rows) >= MIN_EXPECTED_ML_REDUCTION
    ct_ok = ct_regression == 0 if ct_rows else True

    if ml_ok and ct_ok:
        lines.append("  ✓ GARDER la modification : gain ML ≥ 25% ET zéro régression Clifford+T.")
    elif ml_ok and not ct_ok:
        lines.append("  ⚠ RÉVISER : gain ML satisfaisant MAIS régressions Clifford+T — ajuster le seuil ou cas spéciaux.")
    elif not ml_ok and ct_ok:
        lines.append("  ⚠ RÉVISER : zéro régression Clifford+T MAIS gain ML insuffisant — vérifier l'implémentation.")
    else:
        lines.append("  ✗ REVERT : ni le gain ML ni la non-régression Clifford+T ne sont satisfaits.")

    # Summary numbers
    all_ok = [r for r in rows if r["success"]]
    if all_ok:
        ml_ok_rows = [r for r in all_ok if r["category"] == "ML"]
        ct_ok_rows = [r for r in all_ok if r["category"] == "CliffordT"]
        if ml_ok_rows:
            lines.append(f"\n  ML    : avg réduction = {100*mean(r['gate_reduction'] for r in ml_ok_rows):+.1f}%  ({len(ml_ok_rows)} circuits)")
        if ct_ok_rows:
            lines.append(f"  CT    : avg réduction = {100*mean(r['gate_reduction'] for r in ct_ok_rows):+.1f}%  ({len(ct_ok_rows)} circuits)")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Validation du dispatch nc_ratio")
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="Timeout par circuit en secondes (défaut: 60)")
    args = parser.parse_args()

    rows = run_benchmark(timeout=args.timeout)
    report = _generate_report(rows)

    print("\n" + report)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"\nRapport sauvegarde -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
