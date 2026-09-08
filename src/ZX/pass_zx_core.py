"""Shared logic for ZX-based optimization passes (P11 refactor).

This module contains the common infrastructure used by both
``pass_zx_v1_1`` (no equivalence check) and ``pass_zx_v1_1_tuned``
(with equivalence verification).
"""
from __future__ import annotations

import hashlib
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

import pyzx as zx
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Instruction
from qiskit.converters import circuit_to_dag

import src.ZX.simplifyZX as project_simp
from src.ZX.simplifyZX import ZXSimplifyConfig, DEFAULT_SIMPLIFY_CONFIG  # A1: re-exported for callers
from src.core.circuit import Circuit


QISKIT_BASIS = ["cx", "rz", "sx", "x"]
PHASE_GATES = {"rz", "rx", "ry", "p", "u", "u1", "u2", "u3", "t", "tdg", "s", "sdg"}
TWO_Q_GATES = {"cx", "cz", "swap", "iswap", "ecr", "rxx", "ryy", "rzz", "crz", "cp"}

# Dispatch threshold: circuits with nc_ratio > this value are routed to global ZX,
# others to the windowed pipeline.  Calibrated on 74 circuits (24 ML + 50 Clifford+T).
# _nc_ratio measures the fraction of *truly variational* Rz gates (angle not a multiple of
# π/4).  After IBM transpilation: ML circuits have nc_ratio ≈ 0.36–0.39 (all Rz are
# arbitrary); Clifford+T circuits have nc_ratio = 0 (only T-gates = Rz(π/4) which ARE
# π/4-multiples).  A threshold of 0.05 gives a clean margin between the two populations.
NC_RATIO_THRESHOLD: float = 0.05


# ---------------------------------------------------------------------------
# Qiskit <-> PyZX helpers
# ---------------------------------------------------------------------------


def pyzx_circuit_to_qiskit(circ: zx.Circuit) -> QuantumCircuit:
    qasm = circ.to_qasm()
    try:
        from qiskit import qasm2

        return qasm2.loads(qasm)
    except Exception:
        return QuantumCircuit.from_qasm_str(qasm)



def qiskit_to_pyzx_circuit(qc: QuantumCircuit) -> zx.Circuit:
    try:
        from qiskit.qasm2 import dumps as qasm2_dumps

        qasm = qasm2_dumps(qc)
    except Exception:
        if hasattr(qc, "qasm"):
            qasm = qc.qasm()
        else:
            raise
    return zx.Circuit.from_qasm(qasm)



def circuit_to_qiskit_base(circuit: Circuit, basis_gates: Sequence[str] | None = None) -> QuantumCircuit:
    basis_gates = list(basis_gates or QISKIT_BASIS)
    return transpile(circuit.to_qiskit(), basis_gates=basis_gates, optimization_level=1)



def qiskit_to_project_circuit(qc: QuantumCircuit, ref: Circuit) -> Circuit:
    normalized = transpile(qc, basis_gates=QISKIT_BASIS, optimization_level=1)
    out = Circuit.from_qiskit(normalized, ref.topo)
    out.in_map = ref.in_map.copy()
    out.out_map = ref.out_map.copy()
    return out


# ---------------------------------------------------------------------------
# Instruction helpers
# ---------------------------------------------------------------------------


# R9: use modern Qiskit API (inst.operation/qubits/clbits) — no inst[0]/[1]/[2] fallback
def _inst_operation(inst) -> Instruction:
    return inst.operation


def _inst_qargs(inst):
    return list(inst.qubits)


def _inst_cargs(inst):
    return list(inst.clbits)



def _qubit_index(qc: QuantumCircuit, qubit) -> int:
    return int(qc.find_bit(qubit).index)



def _instruction_name(inst) -> str:
    return str(_inst_operation(inst).name).lower()



def _is_phase_gate(name: str) -> bool:
    return name.lower() in PHASE_GATES



def _is_two_qubit_gate(name: str) -> bool:
    return name.lower() in TWO_Q_GATES


# ---------------------------------------------------------------------------
# Metrics / acceptance
# ---------------------------------------------------------------------------


def qiskit_circuit_metrics(qc: QuantumCircuit, *, compute_cx: bool = False) -> dict[str, int]:
    # fix P10: transpile for cx_equivalent is expensive and unused in acceptance
    # decisions — skip it by default.
    if compute_cx:
        qc_decomp = transpile(qc, basis_gates=["cx", "u"], optimization_level=0)
        cx_equivalent = int(qc_decomp.count_ops().get("cx", 0))
    else:
        cx_equivalent = -1

    total_gates = int(sum(qc.count_ops().values()))
    two_qubit_gates = sum(1 for inst in qc.data if len(_inst_qargs(inst)) == 2)
    swap_gates = int(qc.count_ops().get("swap", 0))
    depth_total = int(qc.depth())

    dag = circuit_to_dag(qc)
    depth_2q = 0
    for layer in dag.layers():
        if any(len(node.qargs) == 2 for node in layer["graph"].op_nodes()):
            depth_2q += 1

    return {
        "total_gates": total_gates,
        "two_qubit_gates": int(two_qubit_gates),
        "cx_equivalent": cx_equivalent,
        "swap_gates": swap_gates,
        "depth_total": depth_total,
        "depth_2q": int(depth_2q),
    }



def accept_gatecount_first(before: dict[str, int], after: dict[str, int]) -> bool:
    if after["total_gates"] < before["total_gates"]:
        return True
    if after["total_gates"] > before["total_gates"]:
        return False

    if after["two_qubit_gates"] <= before["two_qubit_gates"] - 2:
        return True
    if after["two_qubit_gates"] > before["two_qubit_gates"]:
        return False

    if after["depth_total"] < before["depth_total"]:
        return True
    if after["depth_total"] > before["depth_total"]:
        return False

    return after["swap_gates"] < before["swap_gates"]


def _nc_ratio(qc: QuantumCircuit) -> float:
    """Fraction of instructions that are *variational* Rz gates.

    A gate Rz(θ) is considered *structured* (not variational) if θ/π is a rational
    number whose denominator is a power of 2 up to 2^20 = 1048576, i.e.
        abs(θ/π * 1048576 - round(θ/π * 1048576)) < 1e-6

    This correctly classifies:
    - Rz(kπ/2)  → Clifford   (structured)
    - Rz(kπ/4)  → T-gate     (structured)
    - Rz(kπ/8), Rz(kπ/16), ... Rz(kπ/2^20) → QFT phases (structured)
    - Rz(0.7342) → variational (NOT structured) → counted
    """
    total = len(qc.data)
    if total == 0:
        return 0.0
    nc = 0
    for inst in qc.data:
        op = _inst_operation(inst)
        if op.name == "rz":
            try:
                theta = float(op.params[0])
                ratio_1024 = theta / math.pi * 1048576
                if abs(ratio_1024 - round(ratio_1024)) > 1e-6:
                    nc += 1
            except (TypeError, ValueError, IndexError):
                pass
    return nc / total


# ---------------------------------------------------------------------------
# Window selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ZXWindowConfig:
    min_block_gates: int = 8
    max_block_gates: int = 14
    max_block_qubits: int = 5
    min_two_qubit_gates: int = 3
    min_phase_gates: int = 2
    max_windows: int = 6
    max_rounds: int = 2
    cleanup_optimization_level: int = 2
    enable_pivot: bool = True
    enable_lcomp: bool = True
    enable_gadgets: bool = True
    # fix P12: max qubit count for safe tensor comparison in zx_equivalent
    max_safe_qubits: int = 5
    # A1: use adaptive simplification strategy instead of fixed pass order
    use_adaptive: bool = False
    simplify_config: ZXSimplifyConfig = DEFAULT_SIMPLIFY_CONFIG
    # A4: density-guided window selection — bonus weight for windows in high-density zones
    # 0.0 = disabled (legacy behaviour), >0 = prioritize high T/2Q density regions
    density_bonus_weight: float = 3.0
    # A6: cache optimization results by QASM fingerprint of the input sub-circuit
    use_cache: bool = True
    # A10: try pyzx.optimize.phase_block_optimize on Clifford+T windows (off by default)
    # Only applied when all Rz angles in the window are multiples of pi/4.
    use_phase_block: bool = False


@dataclass(frozen=True)
class WindowCandidate:
    start: int
    end: int
    score: float
    stats: dict[str, int]


DEFAULT_PRE_CONFIG = ZXWindowConfig(
    min_block_gates=8,
    max_block_gates=14,
    max_block_qubits=5,
    min_two_qubit_gates=3,
    min_phase_gates=2,
    max_windows=8,
    max_rounds=2,
    cleanup_optimization_level=2,
    enable_pivot=True,
    enable_lcomp=True,
    enable_gadgets=True,
)

DEFAULT_POST_CONFIG = ZXWindowConfig(
    min_block_gates=6,
    max_block_gates=10,
    max_block_qubits=4,
    min_two_qubit_gates=2,
    min_phase_gates=1,
    max_windows=4,
    max_rounds=1,
    cleanup_optimization_level=1,
    enable_pivot=True,
    enable_lcomp=False,
    enable_gadgets=False,
)



def _window_stats(qc: QuantumCircuit) -> dict[str, int]:
    gate_count = len(qc.data)
    qubits = set()
    two_q = 0
    phase_count = 0
    cx_phase_cx_patterns = 0
    repeated_pairs = 0

    names: List[str] = []
    qarg_sets: List[set[int]] = []
    pair_counts: dict[tuple[int, int], int] = {}

    for inst in qc.data:
        name = _instruction_name(inst)
        qset = {_qubit_index(qc, q) for q in _inst_qargs(inst)}
        qubits |= qset
        names.append(name)
        qarg_sets.append(qset)

        if len(qset) == 2 or _is_two_qubit_gate(name):
            two_q += 1
            if len(qset) == 2:
                pair = tuple(sorted(qset))
                pair_counts[pair] = pair_counts.get(pair, 0) + 1
        if _is_phase_gate(name):
            phase_count += 1

    for i in range(1, len(names) - 1):
        if names[i - 1] == "cx" and _is_phase_gate(names[i]) and names[i + 1] == "cx":
            if qarg_sets[i - 1] & qarg_sets[i] and qarg_sets[i] & qarg_sets[i + 1]:
                cx_phase_cx_patterns += 1

    for count in pair_counts.values():
        if count >= 2:
            repeated_pairs += count - 1

    return {
        "gate_count": gate_count,
        "qubit_count": len(qubits),
        "two_q": two_q,
        "phase_count": phase_count,
        "cx_phase_cx_patterns": cx_phase_cx_patterns,
        "repeated_pairs": repeated_pairs,
    }



def _window_score(stats: dict[str, int]) -> float:
    return (
        5.0 * stats["two_q"]
        + 4.0 * stats["phase_count"]
        + 6.0 * stats["cx_phase_cx_patterns"]
        + 2.0 * stats["repeated_pairs"]
        - 0.5 * stats["gate_count"]
        - 1.8 * stats["qubit_count"]
    )



def _window_is_candidate(stats: dict[str, int], config: ZXWindowConfig) -> bool:
    return (
        3 <= stats["qubit_count"] <= config.max_block_qubits
        and config.min_block_gates <= stats["gate_count"] <= config.max_block_gates
        and stats["two_q"] >= config.min_two_qubit_gates
        and stats["phase_count"] >= config.min_phase_gates
    )



def _slice_to_subcircuit(qc: QuantumCircuit, start: int, end: int) -> QuantumCircuit:
    sub = QuantumCircuit(qc.num_qubits)
    for inst in qc.data[start:end]:
        op = _inst_operation(inst)
        qargs = [_qubit_index(qc, q) for q in _inst_qargs(inst)]
        cargs = _inst_cargs(inst)
        if cargs:
            raise ValueError("Classical bits are not supported in ZX windows.")
        sub.append(op.copy(), qargs, [])
    return sub



def _extract_window_circuit(qc: QuantumCircuit, start: int, end: int) -> Tuple[QuantumCircuit, List[int]]:
    full = _slice_to_subcircuit(qc, start, end)
    used_qubits = sorted({q for inst in full.data for q in [_qubit_index(full, x) for x in _inst_qargs(inst)]})
    local_map = {q: i for i, q in enumerate(used_qubits)}
    sub = QuantumCircuit(len(used_qubits))
    for inst in full.data:
        op = _inst_operation(inst)
        qargs = [local_map[_qubit_index(full, q)] for q in _inst_qargs(inst)]
        sub.append(op.copy(), qargs, [])
    return sub, used_qubits



def select_best_windows(qc: QuantumCircuit, config: ZXWindowConfig) -> List[WindowCandidate]:
    # fix P8: pre-compute per-instruction metadata once, then derive window
    # stats from arrays instead of building a QuantumCircuit sub-copy per window.
    n = len(qc.data)
    if n < config.min_block_gates:
        return []

    # Pre-compute per-instruction arrays
    names: List[str] = []
    qarg_sets: List[set[int]] = []
    is_two_q: List[bool] = []
    is_phase: List[bool] = []

    for inst in qc.data:
        name = _instruction_name(inst)
        qset = {_qubit_index(qc, q) for q in _inst_qargs(inst)}
        names.append(name)
        qarg_sets.append(qset)
        is_two_q.append(len(qset) == 2 or _is_two_qubit_gate(name))
        is_phase.append(_is_phase_gate(name))

    # Prefix sums for O(1) range queries
    prefix_two_q = [0] * (n + 1)
    prefix_phase = [0] * (n + 1)
    for i in range(n):
        prefix_two_q[i + 1] = prefix_two_q[i] + int(is_two_q[i])
        prefix_phase[i + 1] = prefix_phase[i] + int(is_phase[i])

    # A4: global averages for density-guided scoring
    total_two_q = prefix_two_q[n]
    total_phase = prefix_phase[n]
    global_two_q_density = total_two_q / n if n > 0 else 0.0
    global_phase_density = total_phase / n if n > 0 else 0.0

    candidates: List[WindowCandidate] = []

    for start in range(n):
        for size in range(config.min_block_gates, config.max_block_gates + 1):
            end = start + size
            if end > n:
                break

            gate_count = size
            two_q = prefix_two_q[end] - prefix_two_q[start]
            phase_count = prefix_phase[end] - prefix_phase[start]

            # Quick reject before computing expensive stats
            if two_q < config.min_two_qubit_gates or phase_count < config.min_phase_gates:
                continue

            # Compute qubit_count from pre-computed qarg_sets
            window_qubits: set[int] = set()
            for i in range(start, end):
                window_qubits |= qarg_sets[i]
            qubit_count = len(window_qubits)

            if qubit_count < 3 or qubit_count > config.max_block_qubits:
                continue

            # Compute cx_phase_cx patterns and repeated pairs from arrays
            cx_phase_cx_patterns = 0
            for i in range(start + 1, end - 1):
                if names[i - 1] == "cx" and is_phase[i] and names[i + 1] == "cx":
                    if qarg_sets[i - 1] & qarg_sets[i] and qarg_sets[i] & qarg_sets[i + 1]:
                        cx_phase_cx_patterns += 1

            pair_counts: dict[tuple[int, ...], int] = {}
            for i in range(start, end):
                if is_two_q[i] and len(qarg_sets[i]) == 2:
                    pair = tuple(sorted(qarg_sets[i]))
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1
            repeated_pairs = sum(c - 1 for c in pair_counts.values() if c >= 2)

            stats = {
                "gate_count": gate_count,
                "qubit_count": qubit_count,
                "two_q": two_q,
                "phase_count": phase_count,
                "cx_phase_cx_patterns": cx_phase_cx_patterns,
                "repeated_pairs": repeated_pairs,
            }

            base_score = _window_score(stats)

            # A4: density bonus — reward windows that are denser than the global average
            # Uses the prefix sums already computed; no extra O(n) work per window.
            if config.density_bonus_weight > 0.0:
                local_two_q_density = two_q / gate_count
                local_phase_density = phase_count / gate_count
                density_bonus = config.density_bonus_weight * (
                    max(0.0, local_two_q_density - global_two_q_density)
                    + max(0.0, local_phase_density - global_phase_density)
                ) * gate_count
            else:
                density_bonus = 0.0

            candidates.append(WindowCandidate(
                start=start, end=end,
                score=base_score + density_bonus, stats=stats,
            ))

    candidates.sort(key=lambda c: c.score, reverse=True)

    selected: List[WindowCandidate] = []
    occupied = set()
    for cand in candidates:
        if any(i in occupied for i in range(cand.start, cand.end)):
            continue
        selected.append(cand)
        occupied.update(range(cand.start, cand.end))
        if len(selected) >= config.max_windows:
            break

    selected.sort(key=lambda c: c.start)
    return selected



# ---------------------------------------------------------------------------
# A6: simplification cache helpers
# ---------------------------------------------------------------------------

def _qc_fingerprint(qc: QuantumCircuit) -> str:
    """A6: Compute a compact fingerprint of a QuantumCircuit for cache keying.

    Uses a fast hash of the instruction sequence (gate name + qubit indices)
    without going through the expensive QASM serialisation path.
    """
    parts = []
    for inst in qc.data:
        name = _instruction_name(inst)
        qidxs = tuple(_qubit_index(qc, q) for q in _inst_qargs(inst))
        params = tuple(round(float(p), 6) if hasattr(p, "__float__") else str(p)
                       for p in _inst_operation(inst).params)
        parts.append(f"{name}:{qidxs}:{params}")
    raw = ";".join(parts).encode()
    return hashlib.md5(raw, usedforsecurity=False).hexdigest()


# ---------------------------------------------------------------------------
# A7: Debug equivalence verification (non-blocking)
# ---------------------------------------------------------------------------


def _verify_equivalent(
    qc1: QuantumCircuit, qc2: QuantumCircuit, *, max_safe_qubits: int = 5
) -> Optional[bool]:
    """A7: Non-blocking equivalence check via PyZX tensor comparison.

    Tri-etat, volontairement :

    - ``True``  : equivalence verifiee.
    - ``False`` : non-equivalence prouvee.
    - ``None``  : **non verifiable** (trop de qubits pour la comparaison
      tensorielle, ou conversion QASM impossible).

    Auparavant cette fonction renvoyait ``True`` dans le cas non verifiable
    ("fail open"). Comme ``max_safe_qubits`` vaut 5 et que la quasi-totalite des
    circuits de benchmark depasse ce seuil, le garde-fou etait inactif tout en
    produisant des logs rassurants. Renvoyer ``None`` force l'appelant a
    distinguer "verifie OK" de "pas verifie". Ne leve jamais.
    """
    try:
        from qiskit.qasm2 import dumps as qasm2_dumps
        g1 = zx.Circuit.from_qasm(qasm2_dumps(qc1)).to_graph()
        g2 = zx.Circuit.from_qasm(qasm2_dumps(qc2)).to_graph()
    except Exception as e:
        logger.warning("_verify_equivalent: conversion QASM impossible (%s) — NON VERIFIE", e)
        return None

    num_qubits = max(g1.qubit_count(), g2.qubit_count())
    if num_qubits > max_safe_qubits:
        logger.warning(
            "_verify_equivalent: %d qubits > max_safe_qubits=%d — NON VERIFIE",
            num_qubits, max_safe_qubits,
        )
        return None

    try:
        return bool(zx.compare_tensors(g1, g2, preserve_scalar=False))
    except Exception as e:
        logger.warning("_verify_equivalent: compare_tensors a echoue (%s) — NON VERIFIE", e)
        return None


# ---------------------------------------------------------------------------
# A8: Structured compilation report
# ---------------------------------------------------------------------------


@dataclass
class PassRecord:
    """Metrics collected for a single optimization pass."""
    name: str
    gates_before: int
    two_q_before: int
    gates_after: int
    two_q_after: int
    time_s: float
    windows_tried: int = 0
    windows_accepted: int = 0
    # Garde-fou d'equivalence (renseigne uniquement si verify=True)
    verify_ok: int = 0
    verify_failed: int = 0
    verify_unverifiable: int = 0

    @property
    def gate_reduction(self) -> int:
        return self.gates_before - self.gates_after

    @property
    def two_q_reduction(self) -> int:
        return self.two_q_before - self.gates_after


@dataclass
class CompilationReport:
    """Structured report collecting per-pass metrics for a full compilation run."""
    passes: List[PassRecord] = field(default_factory=list)

    def add(self, record: PassRecord) -> None:
        self.passes.append(record)

    def summary(self) -> str:
        if not self.passes:
            return "CompilationReport: (no passes recorded)"
        lines = ["CompilationReport:"]
        for r in self.passes:
            lines.append(
                f"  {r.name:<24} {r.gates_before:>5}→{r.gates_after:<5} gates "
                f"({r.gate_reduction:+d}), "
                f"{r.two_q_before}→{r.two_q_after} 2Q, "
                f"win {r.windows_accepted}/{r.windows_tried} accepted, "
                f"{r.time_s:.3f}s"
            )
            if r.verify_ok or r.verify_failed or r.verify_unverifiable:
                lines.append(
                    f"  {'':<24} equivalence: {r.verify_ok} verifiees, "
                    f"{r.verify_failed} NON equivalentes, "
                    f"{r.verify_unverifiable} non verifiables"
                )
        total_before = self.passes[0].gates_before if self.passes else 0
        total_after = self.passes[-1].gates_after if self.passes else 0
        lines.append(f"  {'TOTAL':<24} {total_before:>5}→{total_after:<5} ({total_after - total_before:+d})")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "passes": [
                {
                    "name": r.name,
                    "gates_before": r.gates_before,
                    "gates_after": r.gates_after,
                    "two_q_before": r.two_q_before,
                    "two_q_after": r.two_q_after,
                    "windows_tried": r.windows_tried,
                    "windows_accepted": r.windows_accepted,
                    "verify_ok": r.verify_ok,
                    "verify_failed": r.verify_failed,
                    "verify_unverifiable": r.verify_unverifiable,
                    "time_s": r.time_s,
                }
                for r in self.passes
            ]
        }


# ---------------------------------------------------------------------------
# Local optimization
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# A10: phase_block_optimize helpers
# ---------------------------------------------------------------------------

import math as _math

# Basis accepted by pyzx.optimize.phase_block_optimize after QASM round-trip
_CLIFFORD_T_QISKIT_BASIS = ["t", "tdg", "h", "s", "sdg", "cx", "x", "z"]


def _is_clifford_t(qc: QuantumCircuit) -> bool:
    """A10: True if all Rz angles in qc are multiples of pi/4 (Clifford+T compatible).

    After Qiskit transpilation to {rz, sx, cx, x}, T-dense circuits keep Rz angles
    that are exact multiples of pi/4.  Variational circuits have arbitrary angles
    and return False.
    """
    for inst in qc.data:
        op = _inst_operation(inst)
        if op.name == "rz":
            try:
                angle = float(op.params[0])
                ratio = angle / (_math.pi / 4)
                if abs(ratio - round(ratio)) > 1e-6:
                    return False
            except Exception:
                return False
    return True


def _try_phase_block_optimize(sub_qc: QuantumCircuit) -> Optional[QuantumCircuit]:
    """A10: Apply phase_block_optimize on a Clifford+T window.

    Converts to {t, tdg, h, s, sdg, cx, x, z} basis, runs PBO, converts back.
    Returns the optimized circuit in QISKIT_BASIS, or None if it fails.
    """
    try:
        ct_qc = transpile(
            sub_qc,
            basis_gates=_CLIFFORD_T_QISKIT_BASIS,
            optimization_level=0,
        )
        zx_circ = qiskit_to_pyzx_circuit(ct_qc)
        opt = zx.optimize.phase_block_optimize(zx_circ, pre_optimize=True, quiet=True)
        out_qc = pyzx_circuit_to_qiskit(opt)
        return transpile(out_qc, basis_gates=QISKIT_BASIS, optimization_level=1)
    except Exception as exc:
        logger.debug("_try_phase_block_optimize failed: %s", exc)
        return None


def _extract_circuit_from_graph(g) -> zx.Circuit:
    try:
        return zx.extract.extract_circuit(g)
    except Exception:
        from pyzx.extract import extract_circuit

        return extract_circuit(g)



def optimize_local_block_zx_pre(sub_qc: QuantumCircuit, config: ZXWindowConfig, quiet: bool = True) -> QuantumCircuit:
    stats = _window_stats(sub_qc)
    if not _window_is_candidate(stats, config):
        return sub_qc

    before = qiskit_circuit_metrics(sub_qc)

    try:
        zx_circ = qiskit_to_pyzx_circuit(sub_qc)
        g = zx_circ.to_graph()
        project_simp.to_graph_like(g)

        if config.use_adaptive:
            # A1: adaptive strategy — selects pass order based on graph profile
            project_simp.adaptive_reduce(g, config=config.simplify_config, quiet=quiet)
        else:
            # fix P7: use interior_clifford_simp which iterates id+spider+pivot+lcomp
            # in a proper fixpoint loop, instead of a hand-rolled partial sequence.
            if config.enable_pivot:
                project_simp.interior_clifford_simp(g, quiet=quiet)
            else:
                project_simp.basic_simp(g, quiet=quiet)

            if config.enable_gadgets:
                try:
                    project_simp.gadget_simp(g, quiet=quiet)
                except Exception as e:
                    logger.debug("gadget_simp failed (window %d gates, %d qubits): %s",
                                 stats["gate_count"], stats["qubit_count"], e)
                try:
                    project_simp.supplementarity_simp(g, quiet=quiet)
                except Exception as e:
                    logger.debug("supplementarity_simp failed (window %d gates, %d qubits): %s",
                                 stats["gate_count"], stats["qubit_count"], e)
                # Re-run Clifford simplification after gadget passes
                if config.enable_pivot:
                    project_simp.interior_clifford_simp(g, quiet=quiet)
                else:
                    project_simp.basic_simp(g, quiet=quiet)

        project_simp.to_graph_like(g)

        out_zx = _extract_circuit_from_graph(g)
        out_qc = pyzx_circuit_to_qiskit(out_zx)
        out_qc = transpile(
            out_qc,
            basis_gates=QISKIT_BASIS,
            optimization_level=config.cleanup_optimization_level,
        )
    except Exception:
        return sub_qc

    after = qiskit_circuit_metrics(out_qc)
    zx_result = out_qc if accept_gatecount_first(before, after) else sub_qc

    # A10: optionally try phase_block_optimize and pick the best result
    if config.use_phase_block and _is_clifford_t(sub_qc):
        pbo_qc = _try_phase_block_optimize(sub_qc)
        if pbo_qc is not None:
            pbo_after = qiskit_circuit_metrics(pbo_qc)
            if accept_gatecount_first(before, pbo_after):
                # PBO is better than original; now compare with ZX result
                if zx_result is sub_qc:
                    # ZX didn't improve → use PBO if it did
                    return pbo_qc
                # Both improved: pick the one with fewer total gates
                zx_after = qiskit_circuit_metrics(zx_result)
                if pbo_after["total_gates"] < zx_after["total_gates"]:
                    return pbo_qc

    return zx_result



def _rebuild_circuit_with_replacements(
    qc: QuantumCircuit,
    replacements: Dict[int, Tuple[int, QuantumCircuit, Sequence[int]]],
) -> QuantumCircuit:
    new_qc = QuantumCircuit(qc.num_qubits)
    i = 0

    while i < len(qc.data):
        if i in replacements:
            end, sub_qc, qubits = replacements[i]
            new_qc.compose(sub_qc, qubits=list(qubits), inplace=True)
            i = end
            continue

        inst = qc.data[i]
        op = _inst_operation(inst)
        qargs = [_qubit_index(qc, q) for q in _inst_qargs(inst)]
        cargs = _inst_cargs(inst)
        new_qc.append(op.copy(), qargs, cargs if cargs else [])
        i += 1

    return new_qc


# ---------------------------------------------------------------------------
# Base pass class
# ---------------------------------------------------------------------------


class ZXGlobalPassBase:
    """Base ZX optimization pass with window-based local optimization.

    Subclasses can override ``_check_equivalence`` to add verification.
    """

    def __init__(
        self,
        *,
        pre_config: ZXWindowConfig | None = None,
        post_config: ZXWindowConfig | None = None,
        quiet: bool = True,
        verify: bool = False,
    ) -> None:
        self.pre_config = pre_config or DEFAULT_PRE_CONFIG
        self.post_config = post_config or DEFAULT_POST_CONFIG
        self.quiet = quiet
        # A7: debug mode — logs equivalence warnings without blocking pipeline
        self.verify = verify
        # A6: per-instance cache: fingerprint(sub_qc) → optimized QuantumCircuit
        self._opt_cache: Dict[str, QuantumCircuit] = {}
        # A8: set to a dict by optimize_qiskit_tracked to collect per-round stats
        self._stats_collector: Optional[Dict] = None

    def _check_equivalence(self, sub_qc: QuantumCircuit, opt_sub: QuantumCircuit) -> bool:
        """Return True if opt_sub is equivalent to sub_qc. Base impl always returns True."""
        return True

    def optimize_qiskit(self, qc: QuantumCircuit, *, config: ZXWindowConfig) -> QuantumCircuit:
        current = qc.copy()
        # A7: max_safe_qubits for debug verify
        _verify_max_q = max(self.pre_config.max_safe_qubits, self.post_config.max_safe_qubits)
        # Comptabilite du garde-fou d'equivalence : on doit pouvoir dire
        # "X blocs verifies, Y non verifiables" et non pas seulement "pas d'alerte".
        n_verify_ok = 0
        n_verify_failed = 0
        n_verify_unverifiable = 0

        for _ in range(config.max_rounds):
            windows = select_best_windows(current, config)
            if not windows:
                break

            replacements: Dict[int, Tuple[int, QuantumCircuit, Sequence[int]]] = {}
            changed = False
            round_tried = 0
            round_accepted = 0

            for window in windows:
                sub_qc, qubits = _extract_window_circuit(current, window.start, window.end)
                round_tried += 1

                # A6: check cache before running the expensive ZX simplification
                if config.use_cache:
                    fp = _qc_fingerprint(sub_qc)
                    if fp in self._opt_cache:
                        opt_sub = self._opt_cache[fp]
                    else:
                        opt_sub = optimize_local_block_zx_pre(sub_qc, config=config, quiet=self.quiet)
                        self._opt_cache[fp] = opt_sub
                else:
                    opt_sub = optimize_local_block_zx_pre(sub_qc, config=config, quiet=self.quiet)

                # fix P9: optimize_local_block_zx_pre already applies accept_gatecount_first
                # internally and returns sub_qc unchanged when rejected — no need to re-check.
                # We only need to verify equivalence (for the tuned variant) and detect change.
                improved = opt_sub is not sub_qc
                if improved and not self._check_equivalence(sub_qc, opt_sub):
                    if not self.quiet:
                        logger.info("[ZX] rejected (not equivalent)")  # R4
                    improved = False

                # A7: debug verify — non-blocking equivalence warning
                if self.verify and improved:
                    verdict = _verify_equivalent(sub_qc, opt_sub, max_safe_qubits=_verify_max_q)
                    if verdict is False:
                        n_verify_failed += 1
                        logger.warning(
                            "[ZX verify] Window %d-%d: optimized result is NOT equivalent! "
                            "%d gates → %d gates.",
                            window.start, window.end,
                            len(sub_qc.data), len(opt_sub.data),
                        )
                    elif verdict is None:
                        n_verify_unverifiable += 1
                    else:
                        n_verify_ok += 1

                if improved:
                    replacements[window.start] = (window.end, opt_sub, qubits)
                    changed = True
                    round_accepted += 1
                else:
                    replacements[window.start] = (window.end, sub_qc, qubits)

            # A8: accumulate per-round window stats if tracking is active
            if self._stats_collector is not None:
                self._stats_collector["windows_tried"] = (
                    self._stats_collector.get("windows_tried", 0) + round_tried
                )
                self._stats_collector["windows_accepted"] = (
                    self._stats_collector.get("windows_accepted", 0) + round_accepted
                )
                self._stats_collector["verify_ok"] = n_verify_ok
                self._stats_collector["verify_failed"] = n_verify_failed
                self._stats_collector["verify_unverifiable"] = n_verify_unverifiable

            if not changed:
                break

            rebuilt = _rebuild_circuit_with_replacements(current, replacements)
            current = transpile(
                rebuilt,
                basis_gates=QISKIT_BASIS,
                optimization_level=config.cleanup_optimization_level,
            )

        return current

    def optimize_pre_routing(self, circuit: Circuit) -> Circuit:
        qc = circuit_to_qiskit_base(circuit)
        ratio = _nc_ratio(qc)
        if ratio > NC_RATIO_THRESHOLD:
            logger.info("[ZX dispatch] nc_ratio=%.2f → stratégie global", ratio)
            return self.optimize_global_naive(circuit)
        logger.info("[ZX dispatch] nc_ratio=%.2f → stratégie fenêtré", ratio)
        out_qc = self.optimize_qiskit(qc, config=self.pre_config)
        return qiskit_to_project_circuit(out_qc, circuit)

    def optimize_post_routing(self, circuit: Circuit) -> Circuit:
        qc = circuit_to_qiskit_base(circuit)
        out_qc = self.optimize_qiskit(qc, config=self.post_config)
        return qiskit_to_project_circuit(out_qc, circuit)

    # A8: tracked variants return (Circuit, PassRecord) for structured reporting

    def optimize_pre_routing_tracked(self, circuit: Circuit) -> Tuple[Circuit, PassRecord]:
        """A8: Like optimize_pre_routing but returns a PassRecord with timing + window stats."""
        qc = circuit_to_qiskit_base(circuit)
        m_before = qiskit_circuit_metrics(qc)
        collector: Dict = {}
        self._stats_collector = collector
        t0 = time.perf_counter()
        out_qc = self.optimize_qiskit(qc, config=self.pre_config)
        elapsed = time.perf_counter() - t0
        self._stats_collector = None
        m_after = qiskit_circuit_metrics(out_qc)
        record = PassRecord(
            name="pre_routing",
            gates_before=m_before["total_gates"],
            two_q_before=m_before["two_qubit_gates"],
            gates_after=m_after["total_gates"],
            two_q_after=m_after["two_qubit_gates"],
            time_s=elapsed,
            windows_tried=collector.get("windows_tried", 0),
            windows_accepted=collector.get("windows_accepted", 0),
            verify_ok=collector.get("verify_ok", 0),
            verify_failed=collector.get("verify_failed", 0),
            verify_unverifiable=collector.get("verify_unverifiable", 0),
        )
        return qiskit_to_project_circuit(out_qc, circuit), record

    def optimize_global_naive(self, circuit: Circuit) -> Circuit:
        qc = circuit_to_qiskit_base(circuit)
        try:
            zx_circ = qiskit_to_pyzx_circuit(qc)
            g = zx_circ.to_graph()
            # LEGACY: full_reduce remplacé par teleport_reduce
            # Raison: full_reduce restructure la topologie (jaccard=0.627) →
            #   +21.9% CX après routing. teleport_reduce préserve la topologie
            #   (jaccard=1.000) → -19.5% CX après routing.
            # Benchmark: results/zx_strategies_comparison.txt
            # zx.simplify.full_reduce(g)
            # FIX R10-A: zx.simplify.teleport_reduce (PyZX natif) ne
            # préserve pas l'unitaire sur phases arbitraires.
            # Utiliser la version projet avec tracking de phases.
            # to_graph_like est requis avant extract_circuit (comme dans
            # optimize_local_block_zx_pre) — sans ça, extract_circuit
            # produit un unitaire incorrect sur graphe non-simplifié.
            project_simp.to_graph_like(g)
            g = project_simp.teleport_reduce(g, quiet=self.quiet)
            out = _extract_circuit_from_graph(g)
            out_qc = pyzx_circuit_to_qiskit(out)
            out_qc = transpile(out_qc, basis_gates=QISKIT_BASIS, optimization_level=2)
            return qiskit_to_project_circuit(out_qc, circuit)
        except Exception:
            return circuit

    def optimize_global_iterative(
        self,
        circuit: Circuit,
        *,
        max_rounds: int = 3,
        min_gain_ratio: float = 0.01,
    ) -> Circuit:
        """A3: full_reduce → extract → full_reduce loop until convergence.

        Applies :func:`simplifyZX.iterative_full_reduce` which iterates
        full_reduce + circuit extraction until the gate count stops decreasing
        by more than `min_gain_ratio` or `max_rounds` is reached.
        """
        qc = circuit_to_qiskit_base(circuit)
        try:
            zx_circ = qiskit_to_pyzx_circuit(qc)
            g = zx_circ.to_graph()
            out = project_simp.iterative_full_reduce(
                g,
                max_rounds=max_rounds,
                min_gain_ratio=min_gain_ratio,
                quiet=self.quiet,
            )
            out_qc = pyzx_circuit_to_qiskit(out)
            out_qc = transpile(out_qc, basis_gates=QISKIT_BASIS, optimization_level=2)
            return qiskit_to_project_circuit(out_qc, circuit)
        except Exception:
            return circuit

    def optimize_teleport(self, circuit: Circuit) -> Circuit:
        """Phase-teleportation pass (P14): optimizes phases without changing
        graph structure.  Ideal for post-routing because it preserves qubit
        layout and connectivity.

        Reverts to the original circuit if teleport_reduce produces a larger
        circuit (teleport_reduce is not always beneficial on arbitrary inputs).
        """
        qc = circuit_to_qiskit_base(circuit)
        before = qiskit_circuit_metrics(qc)
        try:
            zx_circ = qiskit_to_pyzx_circuit(qc)
            g = zx_circ.to_graph()
            g_opt = project_simp.teleport_reduce(g, quiet=self.quiet)
            out = _extract_circuit_from_graph(g_opt)
            out_qc = pyzx_circuit_to_qiskit(out)
            out_qc = transpile(out_qc, basis_gates=QISKIT_BASIS, optimization_level=1)
            after = qiskit_circuit_metrics(out_qc)
            if not accept_gatecount_first(before, after):
                return circuit
            return qiskit_to_project_circuit(out_qc, circuit)
        except Exception:
            return circuit
