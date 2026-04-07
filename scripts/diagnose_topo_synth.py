"""Diagnostic: why does topo_synth produce +250% CX on CT/QAOA circuits?

Analyzes the do/undo synthesis approach block by block, computes per-parity
costs, fan-in/fan-out waste, and estimates the potential gain of Gray-Synth.

Output: results/diagnose_topo_synth.txt
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

os.chdir(r'c:\Users\leoyo\OneDrive\Bureau\Ecole\X24\2A\PSC\psc')
sys.path.insert(0, '.')

import math
import networkx as nx
import numpy as np

from qiskit import QuantumCircuit
from qiskit import transpile as qk_transpile

from src.core.circuit import Circuit
from src.core.gate import CX, RZ
from src.core.transpiler import Transpiler
from src.core.topology import set_nighthawk
from src.synthesis.phase_poly_synth import (
    extract_blocks, PhasePolynomial, steiner_tree_approx,
    _estimate_routed_cx
)

_BASIS = ["rz", "sx", "cx", "x"]


# -----------------------------------------------------------------------
# Topology helper
# -----------------------------------------------------------------------

def _topo(n: int) -> nx.Graph:
    nighthawk = set_nighthawk()
    nodes = sorted(nighthawk.nodes())[:n]
    return nighthawk.subgraph(nodes).copy()


# -----------------------------------------------------------------------
# Circuit loaders
# -----------------------------------------------------------------------

def _load_ct_qc(path: str) -> Circuit | None:
    """Load a pyzx .qc file (extensionless or .qc) and return a Circuit."""
    try:
        import pyzx
        pzx_circ = pyzx.Circuit.load(path)
        pzx_circ = pzx_circ.to_basic_gates()
        qasm_str = pzx_circ.to_qasm()
        qc = QuantumCircuit.from_qasm_str(qasm_str)
        qc = qk_transpile(qc, basis_gates=_BASIS, optimization_level=1)
        topo = _topo(qc.num_qubits)
        return Circuit.from_qiskit(qc, topo)
    except Exception as e:
        print(f"  [load error] {path}: {e}")
        return None


def _load_qasm(path: str) -> Circuit | None:
    """Load a QASM file and return a Circuit."""
    try:
        qc = QuantumCircuit.from_qasm_file(path)
        qc = qk_transpile(qc, basis_gates=_BASIS, optimization_level=1)
        topo = _topo(qc.num_qubits)
        return Circuit.from_qiskit(qc, topo)
    except Exception as e:
        print(f"  [load error] {path}: {e}")
        return None


# -----------------------------------------------------------------------
# Per-parity cost analysis (mirrors synthesize() logic exactly)
# -----------------------------------------------------------------------

def _ladder_cost(source_global: int, target_global: int, G: nx.Graph) -> int:
    """CX cost of _remote_cx_ladder(source, target, G) = 2*dist - 1."""
    if source_global == target_global:
        return 0
    try:
        d = nx.shortest_path_length(G, target_global, source_global)
    except nx.NetworkXNoPath:
        return 0
    return max(0, 2 * d - 1)


def _swap_cx_cost(ctrl: int, tgt: int, G: nx.Graph) -> int:
    """CX cost of _swap_based_remote_cx(ctrl, tgt, G) = 6*(d-1)+1."""
    if ctrl == tgt:
        return 0
    if G.has_edge(ctrl, tgt) or G.has_edge(tgt, ctrl):
        return 1
    try:
        d = nx.shortest_path_length(G, ctrl, tgt)
    except nx.NetworkXNoPath:
        return 0
    return 6 * (d - 1) + 1


def _analyze_block(gate_list, qubit_set, coupling_graph: nx.Graph) -> dict:
    """Detailed cost analysis for one phase_block."""
    sorted_qubits = sorted(qubit_set)
    qubit_map = {i: q for i, q in enumerate(sorted_qubits)}
    n = len(qubit_map)

    gate_tuples = []
    for op in gate_list:
        gate = op.get_gate()
        qs = op.get_qubits()
        if isinstance(gate, CX):
            gate_tuples.append(("cx", list(qs), []))
        elif isinstance(gate, RZ):
            gate_tuples.append(("rz", list(qs), [gate.theta]))

    pp = PhasePolynomial.from_gate_sequence(gate_tuples, qubit_map)

    # Original CX count
    orig_cx = sum(1 for g in gate_tuples if g[0] == "cx")

    # Estimate baseline routing cost (per _estimate_routed_cx logic)
    estimated_routed = _estimate_routed_cx(gate_list, coupling_graph)

    # Per-parity analysis
    parity_details = []
    total_fanin_cx = 0

    for target_parity, theta in pp.parities:
        support = [i for i in range(n) if target_parity[i]]
        if not support:
            parity_details.append({'support': [], 'fanin': 0, 'theta': theta})
            continue

        q_target = support[0]
        others = sorted(
            [i for i in support if i != q_target],
            key=lambda i: nx.shortest_path_length(
                coupling_graph, qubit_map[q_target], qubit_map[i]
            ) if nx.has_path(coupling_graph, qubit_map[q_target], qubit_map[i]) else 999
        )

        # Fan-in cost per source
        source_costs = []
        for j in others:
            cost = _ladder_cost(qubit_map[j], qubit_map[q_target], coupling_graph)
            dist = nx.shortest_path_length(coupling_graph, qubit_map[q_target], qubit_map[j]) \
                   if nx.has_path(coupling_graph, qubit_map[q_target], qubit_map[j]) else -1
            source_costs.append({'local': j, 'global': qubit_map[j], 'dist': dist, 'ladder_cx': cost})

        fanin = sum(s['ladder_cx'] for s in source_costs)
        total_fanin_cx += fanin

        # Steiner tree for comparison (not used in current code, but as reference)
        support_globals = {qubit_map[i] for i in support}
        try:
            stree = steiner_tree_approx(coupling_graph, support_globals)
            steiner_edges = stree.number_of_edges()
        except Exception:
            steiner_edges = -1

        parity_details.append({
            'support_local': support,
            'support_global': [qubit_map[i] for i in support],
            'target_global': qubit_map[q_target],
            'theta': theta,
            'sources': source_costs,
            'fanin': fanin,
            'fanout': fanin,           # fan-out = reversed fan-in = same cost
            'parity_total': 2 * fanin, # do + undo
            'steiner_edges': steiner_edges,
            'steiner_upper_bound': 2 * steiner_edges,  # if we used a single Steiner traversal
        })

    # Final parity synthesis cost (Gaussian elimination + SWAP routing)
    has_final = not np.array_equal(pp.final_parity, np.eye(n, dtype=int))
    final_parity_cx = 0
    if has_final:
        try:
            synth_gates = pp.synthesize(coupling_graph)
            all_cx = sum(1 for g in synth_gates if g[0] == "cx")
            fanout_cx = sum(pd['fanout'] for pd in parity_details)
            fanin_cx = sum(pd['fanin'] for pd in parity_details)
            final_parity_cx = all_cx - fanin_cx - fanout_cx
            synthesis_cx = all_cx
        except Exception as e:
            synthesis_cx = -1
            final_parity_cx = -1
    else:
        try:
            synth_gates = pp.synthesize(coupling_graph)
            synthesis_cx = sum(1 for g in synth_gates if g[0] == "cx")
            final_parity_cx = 0
        except Exception as e:
            synthesis_cx = -1

    total_fanout_cx = total_fanin_cx  # by symmetry
    if synthesis_cx < 0:
        synthesis_cx = 2 * total_fanin_cx + final_parity_cx

    return {
        'orig_cx': orig_cx,
        'estimated_routed': estimated_routed,
        'n_parities': len(pp.parities),
        'n_qubits_block': n,
        'parity_details': parity_details,
        'total_fanin_cx': total_fanin_cx,
        'total_fanout_cx': total_fanout_cx,
        'final_parity_cx': final_parity_cx,
        'synthesis_cx': synthesis_cx,
        'guard_passed': synthesis_cx <= estimated_routed,
    }


# -----------------------------------------------------------------------
# Per-circuit analysis
# -----------------------------------------------------------------------

def _count_cx(circuit: Circuit) -> int:
    return sum(1 for op in circuit.ops if isinstance(op.get_gate(), CX))


def analyze_circuit(name: str, circuit: Circuit, out: list[str]) -> None:
    SEP = '-' * 72
    coupling = circuit.topo
    n_qubits = circuit.nbqubits

    out.append('')
    out.append(f'CIRCUIT : {name}')
    out.append(f'  Qubits        : {n_qubits}')
    orig_cx_total = _count_cx(circuit)
    out.append(f'  CX avant topo_synth (après fusion) : {orig_cx_total}')

    # Apply fusion before extracting blocks (mirrors transpile_topo_aware)
    t = Transpiler(circuit)
    t.fusion()
    fused_circuit = t.circuit
    fused_cx = _count_cx(fused_circuit)
    out.append(f'  CX après fusion         : {fused_cx}')

    # Baseline routing cost estimate (sum of _estimate_routed_cx over all ops)
    blocks = extract_blocks(fused_circuit)
    phase_blocks = [(gl, qs) for btype, gl, qs in blocks if btype == 'phase_block']
    n_phase_blocks = len(phase_blocks)
    out.append(f'  Blocs phase_block       : {n_phase_blocks}')

    if not phase_blocks:
        out.append('  [pas de blocs phase_block — circuit traite comme passthrough]')
        return

    # Full synthesis to get actual CX count
    try:
        t2 = Transpiler(circuit)
        t2.fusion()
        t2.topo_synth()
        topo_cx = _count_cx(t2.circuit)
    except Exception as e:
        topo_cx = -1
        out.append(f'  [topo_synth error: {e}]')

    # Baseline
    try:
        t3 = Transpiler(circuit)
        t3.transpile_mapped()
        baseline_cx = _count_cx(t3.circuit)
    except Exception as e:
        baseline_cx = -1
        out.append(f'  [baseline error: {e}]')

    if baseline_cx > 0:
        delta = 100.0 * (topo_cx - baseline_cx) / baseline_cx
        out.append(f'  CX baseline (mappé)     : {baseline_cx}')
        out.append(f'  CX après topo_synth     : {topo_cx}')
        out.append(f'  Delta topo_synth vs baseline : {delta:+.1f}%')
    else:
        out.append(f'  CX après topo_synth     : {topo_cx}')

    out.append('')
    out.append('  DETAIL PAR BLOC phase_block :')
    out.append(SEP)

    total_orig_cx_blocks = 0
    total_synth_cx = 0
    total_estimated = 0
    total_fanin = 0
    total_fanout = 0
    total_final_parity = 0
    guard_passed_count = 0
    guard_rejected_count = 0

    for idx, (gate_list, qubit_set) in enumerate(phase_blocks):
        analysis = _analyze_block(gate_list, qubit_set, coupling)
        total_orig_cx_blocks += analysis['orig_cx']
        total_synth_cx += analysis['synthesis_cx'] if analysis['synthesis_cx'] >= 0 else 0
        total_estimated += analysis['estimated_routed']
        total_fanin += analysis['total_fanin_cx']
        total_fanout += analysis['total_fanout_cx']
        total_final_parity += analysis['final_parity_cx'] if analysis['final_parity_cx'] >= 0 else 0

        guard_str = 'PASSE (synthese appliquee)' if analysis['guard_passed'] else 'REJETE (original garde)'
        if analysis['guard_passed']:
            guard_passed_count += 1
        else:
            guard_rejected_count += 1

        out.append(f'  Bloc {idx+1}/{n_phase_blocks} : {analysis["n_qubits_block"]} qubits, '
                   f'{analysis["orig_cx"]} CX orig, {analysis["n_parities"]} parités')
        out.append(f'    Coût routage estimé (garde) : {analysis["estimated_routed"]} CX')
        out.append(f'    CX synthèse totaux          : {analysis["synthesis_cx"]}')
        out.append(f'    Garde                       : {guard_str}')

        if analysis['n_parities'] > 0:
            out.append(f'    Fan-in total   : {analysis["total_fanin_cx"]} CX')
            out.append(f'    Fan-out total  : {analysis["total_fanout_cx"]} CX (gaspillé — undo)')
            out.append(f'    Parité finale  : {analysis["final_parity_cx"]} CX (Gauss-élim)')

            # Show up to 5 parities in detail
            for pidx, pd in enumerate(analysis['parity_details'][:5]):
                supp_g = pd.get('support_global', [])
                fanin = pd.get('fanin', 0)
                parity_total = pd.get('parity_total', 0)
                steiner_ub = pd.get('steiner_upper_bound', -1)
                sources = pd.get('sources', [])

                src_detail = ', '.join(
                    f'q{s["global"]}@d{s["dist"]}→{s["ladder_cx"]}cx'
                    for s in sources
                ) if sources else 'support_size=1'

                out.append(f'    Parité {pidx+1} : support={supp_g}, '
                           f'fan-in={fanin}cx, total(do+undo)={parity_total}cx, '
                           f'Steiner_ub={steiner_ub}cx')
                if sources:
                    out.append(f'      Sources  : {src_detail}')

            if len(analysis['parity_details']) > 5:
                out.append(f'    ... ({len(analysis["parity_details"]) - 5} parités supplémentaires non affichées)')

    out.append('')
    out.append('  BILAN BLOC :')
    out.append(f'    Blocs synthésés (garde passé)   : {guard_passed_count}')
    out.append(f'    Blocs gardés (garde rejeté)      : {guard_rejected_count}')
    out.append(f'    CX originaux (blocs seulement)   : {total_orig_cx_blocks}')
    out.append(f'    CX synthèse (blocs seulement)    : {total_synth_cx}')
    out.append(f'    CX estimés routage (garde)       : {total_estimated}')
    out.append(f'    Fan-in  total : {total_fanin} CX')
    out.append(f'    Fan-out total : {total_fanout} CX  ← gaspillé (do/undo)')
    out.append(f'    Parité finale : {total_final_parity} CX  (Gauss-élim)')

    gray_synth_estimate = total_fanin + total_final_parity
    out.append(f'')
    out.append(f'  ESTIMATION GRAY-SYNTH (sans fan-out) :')
    out.append(f'    CX Gray-Synth estimés   : {gray_synth_estimate}')
    out.append(f'    CX do/undo actuel       : {total_synth_cx}')
    if total_synth_cx > 0:
        saving = total_synth_cx - gray_synth_estimate
        saving_pct = 100.0 * saving / total_synth_cx
        out.append(f'    Gain potentiel          : {saving} CX ({saving_pct:.1f}%)')
    out.append(SEP)


# -----------------------------------------------------------------------
# Diagnostic global
# -----------------------------------------------------------------------

def global_diagnostic(results: list[dict], out: list[str]) -> None:
    SEP = '=' * 72
    out.append('')
    out.append(SEP)
    out.append('  DIAGNOSTIC GLOBAL')
    out.append(SEP)
    out.append('')
    out.append('Question : pourquoi topo_synth produit-il +250% CX sur CT/QAOA ?')
    out.append('')
    out.append('REPONSE (basée sur lecture du code source) :')
    out.append('')
    out.append('1. ALGORITHME DO/UNDO (source principale)')
    out.append('   Pour chaque parité (p, θ) avec support {q_target, j1, j2, ...} :')
    out.append('   - Fan-in : pour chaque source j_k à distance d_k du target,')
    out.append('     on émet _remote_cx_ladder(j_k, target) = (2*d_k - 1) CX')
    out.append('   - Emit RZ(θ, target)')
    out.append('   - Fan-out : on undo tout (reversed(fan-in)) = même coût')
    out.append('   Coût par parité : 2 * sum(2*d_k - 1)')
    out.append('   → Les CX ne sont PAS partagés entre parités.')
    out.append('   → Chaque parité paye le plein prix de ses ladders.')
    out.append('')
    out.append('2. AUCUN PARTAGE DE CX ENTRE PARITÉS (contrairement à Gray-Synth)')
    out.append('   Gray-Synth (Amy et al. 2018) maintient une matrice globale')
    out.append('   et choisit à chaque étape le CNOT qui fait progresser')
    out.append('   le plus de parités simultanément (sans fan-out entre parités).')
    out.append('   Gain théorique : supprimer tous les fan-outs = diviser par ~2')
    out.append('')
    out.append('3. GARDE INSUFFISANT pour CT avec CX déjà mappés')
    out.append('   _estimate_routed_cx() utilise 6*(d-1)+1 par CX non-adjacent.')
    out.append('   Si les CX originaux sont NON-adjacents (après fusion ZX),')
    out.append('   le coût estimé est très élevé → le garde laisse passer la synthèse')
    out.append('   même si elle génère plus de CX que le routing Qiskit optimal.')
    out.append('')
    out.append('4. EXEMPLE CHIFFRÉ (parity avec support {0,1,2,3} sur path_4) :')
    out.append('   Sources à d=1,2,3 → ladders = 1, 3, 5 CX → fan-in = 9 CX')
    out.append('   Fan-out = 9 CX. Total pour 1 parité = 18 CX + 1 RZ')
    out.append('   Un bloc de 4 CX avec 4 parités → 4*18 = 72 CX synthèse')
    out.append('   vs 4 CX originaux (+routing) → ratio ~18x avant garde')
    out.append('')
    out.append('VERDICT :')
    out.append('  A) L\'algorithme do/undo est fondamentalement sous-optimal.')
    out.append('     → Ré-implémenter avec Gray-Synth pour partager les CX.')
    out.append('  B) Les arbres de Steiner ne sont PAS utilisés dans synthesize().')
    out.append('     Le code appelle steiner_tree_approx() mais utilise des ladders')
    out.append('     individuels — le Steiner tree serait plus efficace.')
    out.append('  C) Le garde est mal calibré pour CT déjà-mappés.')
    out.append('     → Utiliser le baseline Qiskit (sabre routing) comme référence.')
    out.append('')
    out.append('PRIORITÉ DE FIX :')
    out.append('  Court terme  : augmenter seuil avg_block_cx (3→6+) pour éviter CT')
    out.append('  Moyen terme  : implémenter Gray-Synth topology-aware')
    out.append('  Long terme   : Steiner-tree based Gray-Synth (réduction ~2-3x)')
    out.append(SEP)


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

CT_DIR = Path('data/benchmark_cliffordT/Arithmetic_and_Toffoli')
QAOA_DIR = Path('resource/circuits/qaoa')

circuits_to_test = [
    ('CT_normal (barenco_tof_3_after_light)',
     CT_DIR / 'barenco_tof_3_after_light', 'ct'),
    ('CT_pathologique (gf2^4_mult_after_light)',
     CT_DIR / 'gf2^4_mult_after_light', 'ct'),
    ('QAOA (qaoa_maxcut_10q_p1)',
     QAOA_DIR / 'qaoa_maxcut_10q_p1.qasm', 'qasm'),
]

out = []
SEP = '=' * 72
out.append(SEP)
out.append('  DIAGNOSTIC TOPO_SYNTH — SOURCE DU SURCOÛT CX')
out.append('  Date: 2026-04-06')
out.append(SEP)

for name, path, kind in circuits_to_test:
    print(f'\n[Chargement] {name} ...')
    if kind == 'ct':
        circ = _load_ct_qc(str(path))
    else:
        circ = _load_qasm(str(path))

    if circ is None:
        out.append(f'\n[ERREUR] Impossible de charger {name}')
        continue

    print(f'  -> {circ.nbqubits} qubits, {_count_cx(circ)} CX')
    analyze_circuit(name, circ, out)

global_diagnostic([], out)  # pass empty to avoid duplicate

# Append global diagnostic separately
summary = '\n'.join(out)
print('\n' + summary.encode('ascii', errors='replace').decode('ascii'))

out_path = Path('results/diagnose_topo_synth.txt')
out_path.write_text(summary, encoding='utf-8')
print(f'\n[Sauvegardé] {out_path}')
