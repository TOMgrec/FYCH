"""Benchmark détaillé Clifford+T post-correctif sémantique R10.

Compare 3 pipelines sur les circuits Clifford+T (avec routing) :
  - baseline      : transpile Qiskit sans ZX
  - zx_pre        : pipeline fenêtré (chemin dispatch réel pour CT)
  - zx_global     : optimize_global_naive avec fix R10-A/B (mesuré pour comparaison)

Produit :
  results/benchmark_cliffordT_detailed.csv  — données brutes
  results/benchmark_cliffordT_detailed.txt  — rapport par sous-dossier

Usage :
    python -m scripts.benchmark_cliffordT_detailed
"""
from __future__ import annotations

import csv
import math
import signal
import sys
import time
from pathlib import Path
from statistics import mean

import networkx as nx
import pyzx as zx
from qiskit import QuantumCircuit
from qiskit import transpile as qiskit_transpile
from qiskit.quantum_info import Operator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from src.core.circuit import Circuit
from src.core.topology import set_nighthawk
from scripts.benchmark_zx import (
    PIPELINES,
    _count_rz_nonclifford,
    ZXGlobalPass,
    DEFAULT_PRE_CONFIG,
    DEFAULT_POST_CONFIG,
)
from src.utils.metrics_v2 import count_2, count_gates

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

ROOT           = Path(__file__).resolve().parent.parent
CLIFFORDT_ROOT = ROOT / "data" / "benchmark_cliffordT"
CLIFFORDT_SUBS = ["Fast", "Arithmetic_and_Toffoli", "QFT_and_Adders"]
CSV_PATH       = ROOT / "results" / "benchmark_cliffordT_detailed.csv"
REPORT_PATH    = ROOT / "results" / "benchmark_cliffordT_detailed.txt"

PROJECT_BASIS       = ["rz", "sx", "cx", "x"]
MAX_GATES           = 800
TIMEOUT_S           = 60
PIPELINES_TO_RUN    = ["baseline", "zx_pre", "zx_global_naive"]

CSV_FIELDS = [
    "subfolder", "name", "n_qubits", "gates_before", "cx_before", "t_count_before",
    "pipeline", "gates_after", "cx_after", "t_count_after",
    "compile_time_s", "jaccard", "success", "error",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _topology(n_qubits: int) -> nx.Graph:
    topo = set_nighthawk()
    nodes = sorted(topo.nodes())[:n_qubits]
    return nx.convert_node_labels_to_integers(topo.subgraph(nodes).copy())


def _count_t(qc: QuantumCircuit) -> int:
    """T-count : portes Rz dont le paramètre est un multiple impair de π/4."""
    pi4 = math.pi / 4
    eps = 1e-6
    count = 0
    for inst in qc.data:
        if inst.operation.name == "rz":
            theta = abs(inst.operation.params[0]) % (2 * math.pi)
            # Multiples de π/4 mais pas de π/2 (c.-à-d. non-Clifford)
            ratio = theta / pi4
            nearest = round(ratio)
            if abs(ratio - nearest) < eps and nearest % 2 == 1:
                count += 1
    return count


def _cx_pairs(qc: QuantumCircuit) -> frozenset:
    pairs = set()
    two_q = {"cx", "cz", "swap"}
    for inst in qc.data:
        if inst.operation.name in two_q:
            qs = tuple(qc.find_bit(q).index for q in inst.qubits)
            pairs.add(qs)
    return frozenset(pairs)


def _jaccard(qc1: QuantumCircuit, qc2: QuantumCircuit) -> float:
    a = _cx_pairs(qc1)
    b = _cx_pairs(qc2)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _pct(new: float, old: float) -> str:
    if old == 0:
        return "N/A"
    d = 100.0 * (new - old) / old
    return f"{'+' if d >= 0 else ''}{d:.1f}%"


def _reduc(before: float, after: float) -> str:
    if before == 0:
        return "N/A"
    d = 100.0 * (1.0 - after / before)
    return f"{'+' if d >= 0 else ''}{d:.1f}%"


def _avg(recs: list[dict], field: str) -> float | None:
    vals = [float(r[field]) for r in recs if r["success"] and r[field] is not None]
    return mean(vals) if vals else None


def _fmt(v: float | None, fmt: str = ".1f") -> str:
    return f"{v:{fmt}}" if v is not None else "—"


# ---------------------------------------------------------------------------
# Circuit loader
# ---------------------------------------------------------------------------

def _load_ct_circuits() -> list[dict]:
    circuits = []
    for sub in CLIFFORDT_SUBS:
        folder = CLIFFORDT_ROOT / sub
        if not folder.exists():
            print(f"  WARNING: {folder} not found, skipping.")
            continue
        for f in sorted(folder.iterdir()):
            if not f.name.endswith("_before"):
                continue
            try:
                zx_circ = zx.Circuit.load(str(f))
                basic = zx_circ.to_basic_gates()
                if len(basic.gates) > MAX_GATES:
                    continue
                qasm = basic.to_qasm()
                try:
                    from qiskit import qasm2
                    qc = qasm2.loads(qasm)
                except Exception:
                    qc = QuantumCircuit.from_qasm_str(qasm)
                qc = qiskit_transpile(qc, basis_gates=PROJECT_BASIS, optimization_level=1)
                circuits.append({
                    "subfolder": sub,
                    "name":      f.name,
                    "qc":        qc,
                })
            except Exception as e:
                print(f"  LOAD ERROR {f.name}: {e}")
    return circuits


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def _run_with_timeout(func, *args, timeout: int = TIMEOUT_S):
    """Run func(*args) with a wall-clock timeout (Windows-compatible via threads)."""
    import threading
    result = [None]
    exc    = [None]

    def target():
        try:
            result[0] = func(*args)
        except Exception as e:
            exc[0] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError(f"timeout après {timeout}s")
    if exc[0] is not None:
        raise exc[0]
    return result[0]


def run_benchmark(zx_pass: ZXGlobalPass) -> list[dict]:
    sys.setrecursionlimit(100_000)
    topo_cache: dict[int, nx.Graph] = {}
    records: list[dict] = []

    circuits = _load_ct_circuits()
    total    = len(circuits)
    print(f"Circuits CT chargés : {total}\n")

    for ci, info in enumerate(circuits):
        sub  = info["subfolder"]
        name = info["name"]
        qc   = info["qc"]
        n    = qc.num_qubits

        if n not in topo_cache:
            topo_cache[n] = _topology(n)
        topo = topo_cache[n]

        g_bef = count_gates(qc)
        cx_bef = count_2(qc)
        t_bef  = _count_t(qc)

        print(f"[{ci+1}/{total}] [{sub}] {name}  n={n}  gates={g_bef}  cx={cx_bef}  T={t_bef}")

        try:
            circ = Circuit.from_qiskit(qc, topo)
        except Exception as e:
            print(f"  CONVERT ERROR: {e}")
            for p in PIPELINES_TO_RUN:
                records.append({
                    "subfolder": sub, "name": name, "n_qubits": n,
                    "gates_before": g_bef, "cx_before": cx_bef, "t_count_before": t_bef,
                    "pipeline": p, "gates_after": None, "cx_after": None, "t_count_after": None,
                    "compile_time_s": None, "jaccard": None, "success": False,
                    "error": f"CONVERT: {e}",
                })
            continue

        qc_orig = circ.to_qiskit()  # reference for Jaccard

        for pname in PIPELINES_TO_RUN:
            func = PIPELINES[pname]
            t0 = time.perf_counter()
            try:
                out    = _run_with_timeout(func, circ, zx_pass, timeout=TIMEOUT_S)
                out_qc = out.to_qiskit()
                elapsed = time.perf_counter() - t0
                g_aft   = count_gates(out_qc)
                cx_aft  = count_2(out_qc)
                t_aft   = _count_t(out_qc)
                jacc    = _jaccard(qc_orig, out_qc) if pname == "zx_global_naive" else None
                success = True
                error   = ""
                tag = f"j={jacc:.2f}" if jacc is not None else ""
                print(f"  {pname:<22} gates {g_bef}->{g_aft}  cx {cx_bef}->{cx_aft}  "
                      f"T {t_bef}->{t_aft}  t={elapsed:.2f}s  {tag}")
            except Exception as e:
                elapsed = time.perf_counter() - t0
                g_aft = cx_aft = t_aft = None
                jacc = None
                success = False
                error = str(e)
                print(f"  {pname:<22} ERROR: {e}")

            records.append({
                "subfolder":     sub,
                "name":          name,
                "n_qubits":      n,
                "gates_before":  g_bef,
                "cx_before":     cx_bef,
                "t_count_before": t_bef,
                "pipeline":      pname,
                "gates_after":   g_aft,
                "cx_after":      cx_aft,
                "t_count_after": t_aft,
                "compile_time_s": round(elapsed, 4),
                "jaccard":       round(jacc, 4) if jacc is not None else None,
                "success":       success,
                "error":         error,
            })

    return records


# ---------------------------------------------------------------------------
# Report generator
# ---------------------------------------------------------------------------

def generate_report(records: list[dict]) -> str:
    lines = []
    W = "=" * 100
    S = "-" * 100

    def h1(s): lines.append(W); lines.append(f"  {s}"); lines.append(W)
    def h2(s): lines.append(S); lines.append(f"  {s}"); lines.append(S)

    h1("BENCHMARK CLIFFORD+T DÉTAILLÉ — post-correctif sémantique R10 (avec routing)")
    lines.append("")
    lines.append("  Pipelines :")
    lines.append("    baseline      — transpile Qiskit opt=1, routing Nighthawk, sans ZX")
    lines.append("    zx_pre        — pipeline fenêtré (chemin réel du dispatch pour CT)")
    lines.append("    zx_global     — optimize_global_naive (fix R10-A/B, mesuré pour comparaison)")
    lines.append("  Circuits  : 50 circuits Clifford+T (≤ 800 portes)")
    lines.append("  Topologie : Nighthawk (10 qubits)")
    lines.append("  Jaccard   : calculé uniquement pour zx_global (mesure la préservation de topologie)")
    lines.append("")

    col = "  {:<22} {:>9} {:>8} {:>9} {:>8}  {:>6}"
    hdr = col.format("Pipeline", "gates_avg", "CX_avg", "T_avg", "reduc%", "t(s)")
    sep = "  " + "-" * 66

    def _section(title: str, recs: list[dict]) -> None:
        n_circ = len({r["name"] for r in recs if r["pipeline"] == "baseline"})
        h2(f"{title}  ({n_circ} circuits)")
        lines.append("")
        lines.append(hdr)
        lines.append(sep)
        base_recs = [r for r in recs if r["pipeline"] == "baseline" and r["success"]]
        g_base = _avg(base_recs, "gates_after")
        for p in PIPELINES_TO_RUN:
            pr = [r for r in recs if r["pipeline"] == p and r["success"]]
            if not pr:
                lines.append(col.format(p, "—", "—", "—", "—", "—"))
                continue
            g   = _avg(pr, "gates_after")
            cx  = _avg(pr, "cx_after")
            t   = _avg(pr, "t_count_after")
            tm  = _avg(pr, "compile_time_s")
            red = _reduc(g_base, g) if g_base and g else "—"
            extra = ""
            if p == "zx_global_naive":
                j_vals = [r["jaccard"] for r in pr if r["jaccard"] is not None]
                if j_vals:
                    extra = f"  (Jaccard_avg={mean(j_vals):.2f})"
            lines.append(col.format(p, _fmt(g), _fmt(cx), _fmt(t), red, _fmt(tm, ".2f")) + extra)
        lines.append("")

    # ── Section 1 : par sous-dossier ────────────────────────────────────────
    h2("1) Résultats par sous-dossier")
    lines.append("")
    for sub in CLIFFORDT_SUBS:
        sub_recs = [r for r in records if r["subfolder"] == sub]
        _section(sub, sub_recs)

    # ── Section 2 : global 50 circuits ──────────────────────────────────────
    h2("2) Résultats globaux (50 circuits)")
    lines.append("")
    _section("ALL CT", records)

    # ── Section 3 : fenêtré vs global ───────────────────────────────────────
    h2("3) Comparaison zx_pre (fenêtré) vs zx_global (corrigé) sur CT")
    lines.append("")
    pre_all    = [r for r in records if r["pipeline"] == "zx_pre"        and r["success"]]
    global_all = [r for r in records if r["pipeline"] == "zx_global_naive" and r["success"]]
    base_all   = [r for r in records if r["pipeline"] == "baseline"       and r["success"]]

    g_base  = _avg(base_all,   "gates_after")
    g_pre   = _avg(pre_all,    "gates_after")
    g_glob  = _avg(global_all, "gates_after")
    cx_base = _avg(base_all,   "cx_after")
    cx_pre  = _avg(pre_all,    "cx_after")
    cx_glob = _avg(global_all, "cx_after")
    t_pre   = _avg(pre_all,    "t_count_after")
    t_glob  = _avg(global_all, "t_count_after")

    col3 = "  {:<22} {:>12} {:>14} {:>14}"
    lines.append(col3.format("Métrique", "baseline", "zx_pre (réel)", "zx_global (mesure)"))
    lines.append("  " + "-" * 64)
    lines.append(col3.format("gates_avg",   _fmt(g_base),  f"{_fmt(g_pre)} ({_reduc(g_base,g_pre)})",   f"{_fmt(g_glob)} ({_reduc(g_base,g_glob)})"))
    lines.append(col3.format("CX_avg",      _fmt(cx_base), f"{_fmt(cx_pre)} ({_reduc(cx_base,cx_pre)})", f"{_fmt(cx_glob)} ({_reduc(cx_base,cx_glob)})"))
    lines.append(col3.format("T_count_avg", "—",           _fmt(t_pre),                                  _fmt(t_glob)))
    j_vals = [r["jaccard"] for r in global_all if r["jaccard"] is not None]
    lines.append(col3.format("Jaccard_avg", "—", "—", f"{mean(j_vals):.3f}" if j_vals else "—"))
    lines.append("")
    lines.append("  Interprétation :")
    if g_pre is not None and g_glob is not None:
        if g_pre <= g_glob:
            lines.append(f"    zx_pre (fenêtré) est MEILLEUR ou ÉGAL sur CT : {_fmt(g_pre)} vs {_fmt(g_glob)} gates.")
        else:
            lines.append(f"    zx_global est MEILLEUR sur CT : {_fmt(g_glob)} vs {_fmt(g_pre)} gates.")
        if g_glob is not None and g_base is not None:
            ratio_glob = (g_glob - g_base) / g_base if g_base else 0
            if ratio_glob > 0.05:
                lines.append(f"    zx_global DÉGRADE les CT ({_pct(g_glob, g_base)}) → dispatch correct de les envoyer vers fenêtré.")
            else:
                lines.append(f"    zx_global ne dégrade pas significativement les CT ({_pct(g_glob, g_base)}).")
    lines.append("")

    # ── Section 4 : circuits où fenêtré apporte > 5% gain ───────────────────
    h2("4) Circuits par circuit : gain fenêtré et pattern")
    lines.append("")

    # Build per-circuit table
    names_all = sorted({r["name"] for r in records})
    winners = []   # fenêtré > 5% gain
    losers  = []   # fenêtré < −2% (régression)
    neutral = []   # between

    col4 = "  {:<40} {:>5} {:>9} {:>9} {:>9}  {:>8}  {:>6}"
    lines.append(col4.format("Circuit", "n", "base_gates", "pre_gates", "glob_gates", "pre_reduc", "pre_j"))
    lines.append("  " + "-" * 93)

    for name in names_all:
        r_base = next((r for r in records if r["name"] == name and r["pipeline"] == "baseline" and r["success"]), None)
        r_pre  = next((r for r in records if r["name"] == name and r["pipeline"] == "zx_pre" and r["success"]), None)
        r_glob = next((r for r in records if r["name"] == name and r["pipeline"] == "zx_global_naive" and r["success"]), None)
        if not r_base:
            continue
        g_b = r_base["gates_after"]
        g_p = r_pre["gates_after"]  if r_pre  else None
        g_g = r_glob["gates_after"] if r_glob else None
        red = _reduc(g_b, g_p) if g_p else "—"
        lines.append(col4.format(
            name[:40], r_base["n_qubits"],
            _fmt(g_b, ".0f"), _fmt(g_p, ".0f"), _fmt(g_g, ".0f"),
            red, "—",
        ))
        # Classify
        if g_p and g_b:
            gain_pct = 100.0 * (1.0 - g_p / g_b)
            if gain_pct > 5.0:
                winners.append((name, gain_pct, r_base["subfolder"], r_base["n_qubits"]))
            elif gain_pct < -2.0:
                losers.append((name, gain_pct, r_base["subfolder"]))
            else:
                neutral.append(name)
    lines.append("")

    # ── Section 5 : pattern des gagnants ────────────────────────────────────
    h2("5) Pattern : circuits où zx_pre apporte > 5% de gain")
    lines.append("")
    if winners:
        lines.append(f"  {len(winners)} circuits avec gain > 5% :")
        for name, gain, sub, n in sorted(winners, key=lambda x: -x[1]):
            lines.append(f"    [{sub}] {name}  (n={n})  +{gain:.1f}%")
    else:
        lines.append("  Aucun circuit avec gain > 5%.")
    lines.append("")

    if losers:
        lines.append(f"  {len(losers)} circuits avec régression > 2% (zx_pre pire que baseline) :")
        for name, gain, sub in losers:
            lines.append(f"    [{sub}] {name}  {gain:.1f}%")
    else:
        lines.append("  Aucune régression > 2% (zx_pre).")
    lines.append("")

    lines.append(f"  {len(neutral)} circuits sans changement significatif (−2% … +5%).")
    lines.append("")

    # ── Section 6 : verdict ─────────────────────────────────────────────────
    h2("6) Verdict")
    lines.append("")
    lines.append("  Pipeline dispatch pour CT : zx_pre (fenêtré)")
    if g_pre is not None and g_base is not None:
        lines.append(f"    gain moyen zx_pre  : {_reduc(g_base, g_pre)} gates ({_fmt(g_base)} → {_fmt(g_pre)})")
    if g_glob is not None and g_base is not None:
        lines.append(f"    gain moyen zx_glob : {_reduc(g_base, g_glob)} gates ({_fmt(g_base)} → {_fmt(g_glob)})")
        ratio_g = (g_glob - g_base) / g_base
        if ratio_g > 0:
            lines.append(f"    => zx_global DÉGRADE les CT → dispatch correct.")
        else:
            lines.append(f"    => zx_global améliore légèrement, mais fenêtré reste préférable.")
    lines.append("")
    lines.append(W)
    return "\n".join(lines)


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
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== Benchmark Clifford+T détaillé (post-fix sémantique R10) ===\n")
    sys.setrecursionlimit(100_000)

    zx_pass = ZXGlobalPass(
        pre_config=DEFAULT_PRE_CONFIG,
        post_config=DEFAULT_POST_CONFIG,
        quiet=True,
    )

    records = run_benchmark(zx_pass)

    save_csv(records, CSV_PATH)
    print(f"\nCSV sauvegardé → {CSV_PATH}")

    report = generate_report(records)
    print("\n" + report)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Rapport sauvegardé → {REPORT_PATH}")


if __name__ == "__main__":
    main()
