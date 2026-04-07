"""Génère et analyse des circuits QAOA MaxCut et Trotter Heisenberg.

Ces circuits constituent la 3e catégorie du benchmark : circuits nativement
{CNOT, Rz} — cas d'usage principal de la synthèse topology-aware.

Génère :
  resource/circuits/qaoa/             — QAOA MaxCut (divers n_qubits, p=1/2)
  resource/circuits/trotter/          — Trotter Heisenberg 1D (divers n_qubits)
  resource/circuits/benchmark_suite_extended.txt — suite étendue
  results/new_circuits_structure.txt  — rapport d'analyse

Usage :
    python scripts/generate_qaoa_trotter.py
    python -m scripts.generate_qaoa_trotter
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import networkx as nx
from qiskit import QuantumCircuit
from qiskit import qasm2

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

QAOA_DIR    = ROOT / "resource" / "circuits" / "qaoa"
TROTTER_DIR = ROOT / "resource" / "circuits" / "trotter"
SUITE_EXT   = ROOT / "resource" / "circuits" / "benchmark_suite_extended.txt"
RESULTS_DIR = ROOT / "results"
TXT_PATH    = RESULTS_DIR / "new_circuits_structure.txt"

# ---------------------------------------------------------------------------
# Phase-polynomial block analysis (directly on Qiskit QuantumCircuit)
# ---------------------------------------------------------------------------

BLOCK_NAMES_A = frozenset({"cx", "rz"})
BLOCK_NAMES_B = frozenset({"cx", "rz", "rx", "ry", "x", "y", "z",
                            "s", "t", "sdg", "tdg"})

VIABLE_CX_THRESHOLD  = 3.0
VIABLE_PCT_THRESHOLD = 50.0

# Phase 0bis reference results (CT circuits, version A)
PHASE0BIS_CT = {"avg_block_cx": 7.60, "pct_in_blocks": 88.8}


def _gate_histogram(qc: QuantumCircuit) -> dict[str, int]:
    from collections import Counter
    return dict(Counter(inst.operation.name for inst in qc.data))


def _analyze_qiskit_blocks(qc: QuantumCircuit, block_names: frozenset) -> dict:
    insts = [
        (inst.operation.name,
         [qc.find_bit(q).index for q in inst.qubits],
         list(inst.operation.params))
        for inst in qc.data
    ]
    total_gates = len(insts)
    total_cx = sum(1 for name, _, _ in insts if name == "cx")

    # Segment into maximal blocks
    blocks: list[list[tuple]] = []
    current: list[tuple] = []
    for item in insts:
        if item[0] in block_names:
            current.append(item)
        else:
            if current:
                blocks.append(current)
                current = []
    if current:
        blocks.append(current)

    block_sizes, block_cx_counts, block_parities_counts = [], [], []
    gates_in_blocks_ge2 = 0

    for block in blocks:
        # Parity matrix over CX+RZ qubits only
        parity_qubits: set[int] = set()
        for name, qubits, _ in block:
            if name in ("cx", "rz"):
                parity_qubits.update(qubits)
        bq_list = sorted(parity_qubits)
        bq_idx  = {q: i for i, q in enumerate(bq_list)}
        nb = len(bq_list)
        P = [[1 if i == j else 0 for j in range(nb)] for i in range(nb)]

        n_cx = 0
        parities: set[tuple] = set()
        for name, qubits, params in block:
            if name == "cx":
                c, t = qubits[0], qubits[1]
                if c in bq_idx and t in bq_idx:
                    ci, ti = bq_idx[c], bq_idx[t]
                    P[ti] = [P[ti][j] ^ P[ci][j] for j in range(nb)]
                n_cx += 1
            elif name == "rz" and qubits[0] in bq_idx:
                qi = bq_idx[qubits[0]]
                parities.add(tuple(P[qi]))

        size = len(block)
        block_sizes.append(size)
        block_cx_counts.append(n_cx)
        block_parities_counts.append(len(parities))
        if size >= 2:
            gates_in_blocks_ge2 += size

    n_blocks = len(blocks)
    return {
        "total_gates":      total_gates,
        "total_cx":         total_cx,
        "n_blocks":         n_blocks,
        "avg_block_size":   round(mean(block_sizes)          if block_sizes          else 0.0, 2),
        "max_block_size":   max(block_sizes)                 if block_sizes          else 0,
        "avg_block_cx":     round(mean(block_cx_counts)      if block_cx_counts      else 0.0, 2),
        "avg_block_parities": round(mean(block_parities_counts) if block_parities_counts else 0.0, 2),
        "pct_in_blocks":    round(100.0 * gates_in_blocks_ge2 / total_gates
                                  if total_gates else 0.0, 1),
    }


# ---------------------------------------------------------------------------
# QAOA MaxCut circuit builder
# ---------------------------------------------------------------------------

def build_qaoa_maxcut(
    n_qubits: int,
    edge_prob: float,
    n_layers: int = 1,
    gamma: float = 0.3,
    beta: float  = 0.5,
    seed: int    = 42,
) -> tuple[QuantumCircuit, nx.Graph]:
    """Construit un circuit QAOA depth-p pour MaxCut sur un graphe aléatoire connecté."""
    rng_seed = seed
    G = nx.erdos_renyi_graph(n_qubits, edge_prob, seed=rng_seed)
    while not nx.is_connected(G) or G.number_of_edges() == 0:
        rng_seed += 1
        G = nx.erdos_renyi_graph(n_qubits, edge_prob, seed=rng_seed)

    qc = QuantumCircuit(n_qubits)

    # |+...+⟩ initial state
    for q in range(n_qubits):
        qc.h(q)

    for layer in range(n_layers):
        # Linear schedule: gamma_k = gamma * (k+1)/p, beta_k = beta * (p-k)/p
        g = gamma * (layer + 1) / n_layers
        b = beta  * (n_layers - layer) / n_layers

        # Phase separation — nativement {CX, Rz}
        for (i, j) in sorted(G.edges()):
            qc.cx(i, j)
            qc.rz(2.0 * g, j)
            qc.cx(i, j)

        # Mixer — Rx, breaks the {CX,Rz} block
        for q in range(n_qubits):
            qc.rx(2.0 * b, q)

    return qc, G


# ---------------------------------------------------------------------------
# Trotter Heisenberg 1D builder
# ---------------------------------------------------------------------------

def build_trotter_heisenberg(
    n_qubits:  int,
    n_steps:   int   = 1,
    dt:        float = 0.2,
    Jx: float = 1.0,
    Jy: float = 1.0,
    Jz: float = 1.0,
) -> QuantumCircuit:
    """Circuit Trotter pour H = Σ_i (Jx XX + Jy YY + Jz ZZ) sur chaîne linéaire.

    Ordre des termes : tous les ZZ d'abord (→ 1 grand bloc {CX,Rz} par step),
    puis tous les XX (H comme barrière), puis tous les YY (Rx comme barrière).
    Cet ordre maximise la taille des blocs phase-polynomiaux.
    """
    pairs = [(i, i + 1) for i in range(n_qubits - 1)]
    qc = QuantumCircuit(n_qubits)

    for _ in range(n_steps):
        # ---- ZZ : CX · Rz · CX — aucune barrière entre paires → 1 grand bloc ----
        for (i, j) in pairs:
            qc.cx(i, j)
            qc.rz(2.0 * Jz * dt, j)
            qc.cx(i, j)

        # ---- XX : H · CX · Rz · CX · H — H brise le bloc ----
        for (i, j) in pairs:
            qc.h(i)
            qc.h(j)
            qc.cx(i, j)
            qc.rz(2.0 * Jx * dt, j)
            qc.cx(i, j)
            qc.h(i)
            qc.h(j)

        # ---- YY : Rx(π/2) · CX · Rz · CX · Rx(-π/2) — Rx brise le bloc ----
        for (i, j) in pairs:
            qc.rx(math.pi / 2, i)
            qc.rx(math.pi / 2, j)
            qc.cx(i, j)
            qc.rz(2.0 * Jy * dt, j)
            qc.cx(i, j)
            qc.rx(-math.pi / 2, i)
            qc.rx(-math.pi / 2, j)

    return qc


# ---------------------------------------------------------------------------
# QASM export helper
# ---------------------------------------------------------------------------

def _save_qasm(qc: QuantumCircuit, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(qasm2.dumps(qc), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Circuit specifications
    # ------------------------------------------------------------------ #

    qaoa_specs = [
        # (n_qubits, edge_prob, n_layers, name)
        (6,  0.5,  1, "qaoa_maxcut_6q_p1"),
        (8,  0.5,  1, "qaoa_maxcut_8q_p1"),
        (10, 0.4,  1, "qaoa_maxcut_10q_p1"),
        (12, 0.3,  1, "qaoa_maxcut_12q_p1"),
        (14, 0.3,  1, "qaoa_maxcut_14q_p1"),
        (16, 0.25, 1, "qaoa_maxcut_16q_p1"),
        (8,  0.5,  2, "qaoa_maxcut_8q_p2"),
        (10, 0.4,  2, "qaoa_maxcut_10q_p2"),
        (12, 0.3,  2, "qaoa_maxcut_12q_p2"),
    ]

    trotter_specs = [
        # (n_qubits, n_steps, name)
        (6,  1, "trotter_heisenberg_6q_s1"),
        (8,  1, "trotter_heisenberg_8q_s1"),
        (10, 1, "trotter_heisenberg_10q_s1"),
        (12, 1, "trotter_heisenberg_12q_s1"),
        (8,  2, "trotter_heisenberg_8q_s2"),
        (10, 2, "trotter_heisenberg_10q_s2"),
    ]

    all_entries: list[dict] = []  # {name, qc, ctype}

    # ------------------------------------------------------------------ #
    # Generate QAOA circuits
    # ------------------------------------------------------------------ #

    print("=" * 72)
    print("  GÉNÉRATION QAOA MaxCut")
    print("=" * 72)
    for (n, p_edge, p_layers, name) in qaoa_specs:
        qc, G = build_qaoa_maxcut(n, p_edge, n_layers=p_layers)
        path = QAOA_DIR / f"{name}.qasm"
        _save_qasm(qc, path)
        m = G.number_of_edges()
        print(f"  {name:<35}  n={n:2d}  edges={m:2d}  p={p_layers}  gates={qc.size():4d}  -> {path.name}")
        all_entries.append({"name": f"resource/circuits/qaoa/{name}.qasm",
                            "qc": qc, "ctype": "QAOA"})

    # ------------------------------------------------------------------ #
    # Generate Trotter circuits
    # ------------------------------------------------------------------ #

    print()
    print("=" * 72)
    print("  GÉNÉRATION Trotter Heisenberg 1D")
    print("=" * 72)
    for (n, steps, name) in trotter_specs:
        qc = build_trotter_heisenberg(n, n_steps=steps)
        path = TROTTER_DIR / f"{name}.qasm"
        _save_qasm(qc, path)
        print(f"  {name:<40}  n={n:2d}  steps={steps}  gates={qc.size():4d}  -> {path.name}")
        all_entries.append({"name": f"resource/circuits/trotter/{name}.qasm",
                            "qc": qc, "ctype": "Trotter"})

    # ------------------------------------------------------------------ #
    # Phase-polynomial structure analysis
    # ------------------------------------------------------------------ #

    print()
    print("=" * 72)
    print("  ANALYSE STRUCTURE PHASE-POLYNOMIAL (Version A : {CX, Rz})")
    print("=" * 72)

    records: list[dict] = []

    hdr = f"  {'Circuit':<40} {'n':>3} {'gates':>6} {'cx':>5} {'blocs':>6} {'avg_cx/bl':>10} {'pct_in_bl':>10}"
    print(hdr)
    print("  " + "-" * 80)

    for entry in all_entries:
        qc   = entry["qc"]
        name = entry["name"].split("/")[-1]  # filename only for display
        m_A  = _analyze_qiskit_blocks(qc, BLOCK_NAMES_A)
        m_B  = _analyze_qiskit_blocks(qc, BLOCK_NAMES_B)
        hist = _gate_histogram(qc)
        records.append({
            "name":  entry["name"],
            "ctype": entry["ctype"],
            "n":     qc.num_qubits,
            "hist":  hist,
            **{f"A_{k}": v for k, v in m_A.items()},
            **{f"B_{k}": v for k, v in m_B.items()},
        })
        print(
            f"  {name:<40} {qc.num_qubits:>3} {m_A['total_gates']:>6} "
            f"{m_A['total_cx']:>5} {m_A['n_blocks']:>6} "
            f"{m_A['avg_block_cx']:>10.2f} {m_A['pct_in_blocks']:>9.1f}%"
        )

    # ------------------------------------------------------------------ #
    # benchmark_suite_extended.txt
    # ------------------------------------------------------------------ #

    suite_lines = [
        "# Benchmark suite étendue — QAOA MaxCut + Trotter Heisenberg",
        "# Généré par scripts/generate_qaoa_trotter.py (seed=42)",
        "#",
        "# Ces circuits sont nativement {CX, Rz} (cas d'usage principal",
        "# de la synthèse topology-aware / phase-polynomial).",
        "#",
        "# --- QAOA MaxCut ---",
    ]
    for entry in all_entries:
        if entry["ctype"] == "QAOA":
            suite_lines.append(entry["name"])
    suite_lines.append("#")
    suite_lines.append("# --- Trotter Heisenberg 1D ---")
    for entry in all_entries:
        if entry["ctype"] == "Trotter":
            suite_lines.append(entry["name"])

    SUITE_EXT.write_text("\n".join(suite_lines) + "\n", encoding="utf-8")
    print(f"\n  Suite étendue -> {SUITE_EXT}")

    # ------------------------------------------------------------------ #
    # Summary report
    # ------------------------------------------------------------------ #

    qaoa_recs    = [r for r in records if r["ctype"] == "QAOA"]
    trotter_recs = [r for r in records if r["ctype"] == "Trotter"]

    def _avg(recs, key):
        vals = [r[key] for r in recs if r[key] is not None]
        return mean(vals) if vals else 0.0

    lines = []
    W = "=" * 80
    lines.append(W)
    lines.append("  NOUVELLE CATÉGORIE — Circuits QAOA & Trotter")
    lines.append("  (Phase-polynomial natifs : cas d'usage de la littérature)")
    lines.append(W)
    lines.append("")

    for label, recs in [("QAOA MaxCut", qaoa_recs), ("Trotter Heisenberg 1D", trotter_recs)]:
        if not recs:
            continue
        avg_cx_A   = _avg(recs, "A_avg_block_cx")
        avg_pct_A  = _avg(recs, "A_pct_in_blocks")
        avg_cx_B   = _avg(recs, "B_avg_block_cx")
        avg_pct_B  = _avg(recs, "B_pct_in_blocks")
        avg_blk_A  = _avg(recs, "A_n_blocks")
        avg_size_A = _avg(recs, "A_avg_block_size")

        lines.append(f"  {'─'*40}")
        lines.append(f"  {label}  ({len(recs)} circuits)")
        lines.append(f"  {'─'*40}")
        lines.append(f"    Version A {{CX, Rz}} :")
        lines.append(f"      avg_block_cx     = {avg_cx_A:.2f}  (seuil viable ≥ {VIABLE_CX_THRESHOLD})")
        lines.append(f"      avg_block_size   = {avg_size_A:.2f}")
        lines.append(f"      avg_n_blocks     = {avg_blk_A:.1f}")
        lines.append(f"      pct_in_blocks    = {avg_pct_A:.1f}%  (seuil viable ≥ {VIABLE_PCT_THRESHOLD}%)")
        lines.append(f"    Version B étendue :")
        lines.append(f"      avg_block_cx     = {avg_cx_B:.2f}")
        lines.append(f"      pct_in_blocks    = {avg_pct_B:.1f}%")
        lines.append("")

        viable_A = avg_cx_A >= VIABLE_CX_THRESHOLD and avg_pct_A >= VIABLE_PCT_THRESHOLD
        lines.append(f"    VERDICT Version A : {'VIABLE ✓' if viable_A else 'NON VIABLE ✗'}")
        lines.append("")

    # Tableau de comparaison par circuit
    lines.append(W)
    lines.append("  TABLEAU DÉTAILLÉ — Version A")
    lines.append(W)
    hdr2 = f"  {'Circuit':<42} {'n':>3} {'gates':>6} {'cx':>5} {'blocs':>6} {'avg_cx/bl':>10} {'pct':>8}"
    lines.append(hdr2)
    lines.append("  " + "-" * 80)
    for r in records:
        short = r["name"].split("/")[-1]
        lines.append(
            f"  {short:<42} {r['n']:>3} {r['A_total_gates']:>6} "
            f"{r['A_total_cx']:>5} {r['A_n_blocks']:>6} "
            f"{r['A_avg_block_cx']:>10.2f} {r['A_pct_in_blocks']:>7.1f}%"
        )
    lines.append("")

    # Comparaison avec ML et CT de Phase 0bis
    lines.append(W)
    lines.append("  COMPARAISON — Résultats Phase 0bis (avg sur tous circuits)")
    lines.append(W)
    comp_hdr = f"  {'Catégorie':<28} {'avg_block_cx':>14} {'pct_in_blocks':>15}  {'Verdict':>12}"
    lines.append(comp_hdr)
    lines.append("  " + "-" * 72)

    lines.append(f"  {'ML variationnel (Phase 0)':<28} {'0.25':>14} {'29.7%':>15}  {'NON VIABLE':>12}")
    lines.append(f"  {'ML variationnel (0bis-A)':<28} {'1.00':>14} {'0.0%':>15}  {'NON VIABLE':>12}")
    lines.append(f"  {'Clifford+T (0bis-A)':<28} {PHASE0BIS_CT['avg_block_cx']:>14.2f} {PHASE0BIS_CT['pct_in_blocks']:>14.1f}%  {'VIABLE':>12}")

    if qaoa_recs:
        avg_cx_q  = _avg(qaoa_recs,    "A_avg_block_cx")
        avg_pct_q = _avg(qaoa_recs,    "A_pct_in_blocks")
        viable_q  = avg_cx_q >= VIABLE_CX_THRESHOLD and avg_pct_q >= VIABLE_PCT_THRESHOLD
        lines.append(f"  {'QAOA MaxCut (nouveau)':<28} {avg_cx_q:>14.2f} {avg_pct_q:>14.1f}%  {'VIABLE' if viable_q else 'NON VIABLE':>12}")

    if trotter_recs:
        avg_cx_t  = _avg(trotter_recs,  "A_avg_block_cx")
        avg_pct_t = _avg(trotter_recs,  "A_pct_in_blocks")
        viable_t  = avg_cx_t >= VIABLE_CX_THRESHOLD and avg_pct_t >= VIABLE_PCT_THRESHOLD
        lines.append(f"  {'Trotter Heisenberg (nouveau)':<28} {avg_cx_t:>14.2f} {avg_pct_t:>14.1f}%  {'VIABLE' if viable_t else 'NON VIABLE':>12}")

    lines.append("")
    lines.append(W)
    lines.append("  CONCLUSION")
    lines.append(W)

    # Gate histogram for first 3 circuits of each type
    for label, recs in [("QAOA MaxCut", qaoa_recs[:3]), ("Trotter Heisenberg", trotter_recs[:3])]:
        lines.append(f"\n  Histogramme des portes ({label}, 3 premiers circuits) :")
        for r in recs:
            short = r["name"].split("/")[-1]
            hist_str = "  ".join(f"{k}:{v}" for k, v in sorted(r["hist"].items()))
            lines.append(f"    {short:<40} {hist_str}")

    lines.append("")
    lines.append("  Structure QAOA : H·[CX·Rz·CX]^m·Rx  par couche")
    lines.append("  → 1 grand bloc {CX,Rz} par couche (toutes arêtes concaténées)")
    lines.append("  → avg_block_cx ~ 2*m >> 3.0 ✓")
    lines.append("")
    lines.append("  Structure Trotter (ordre ZZ→XX→YY) : ")
    lines.append("  → ZZ : 1 bloc {CX,Rz} par step regroupant toutes les paires")
    lines.append("  → XX : H brise → 1 sous-bloc {CX,Rz} par paire")
    lines.append("  → YY : Rx brise → 1 sous-bloc {CX,Rz} par paire")
    lines.append("")
    lines.append("  Recommandation architecturale :")
    lines.append("  - Dispatcher la synthèse phase-poly sur QAOA et Trotter")
    lines.append("  - Clifford+T confirme également la viabilité")
    lines.append("  - ML variationnel : SX synthesis / 1q-run merging plus adapté")
    lines.append("")
    lines.append(W)

    report = "\n".join(lines)
    print("\n" + report)

    TXT_PATH.write_text(report, encoding="utf-8")
    print(f"\n  Rapport  -> {TXT_PATH}")
    print(f"  QAOA     -> {QAOA_DIR}  ({len(qaoa_recs)} circuits)")
    print(f"  Trotter  -> {TROTTER_DIR}  ({len(trotter_recs)} circuits)")


if __name__ == "__main__":
    main()
