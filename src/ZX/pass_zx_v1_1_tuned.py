from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Sequence, Tuple

import pyzx as zx
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Instruction
from qiskit.converters import circuit_to_dag

import src.ZX.simplifyZX as project_simp
from src.core.circuit import Circuit


QISKIT_BASIS = ["cx", "rz", "sx", "x"]
PHASE_GATES = {"rz", "rx", "ry", "p", "u", "u1", "u2", "u3", "t", "tdg", "s", "sdg"}
TWO_Q_GATES = {"cx", "cz", "swap", "iswap", "ecr", "rxx", "ryy", "rzz", "crz", "cp"}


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


def _inst_operation(inst) -> Instruction:
    return getattr(inst, "operation", inst[0])



def _inst_qargs(inst):
    return list(getattr(inst, "qubits", inst[1]))



def _inst_cargs(inst):
    return list(getattr(inst, "clbits", inst[2] if len(inst) > 2 else []))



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


def qiskit_circuit_metrics(qc: QuantumCircuit) -> dict[str, int]:
    qc_decomp = transpile(qc, basis_gates=["cx", "u"], optimization_level=0)
    cx_equivalent = int(qc_decomp.count_ops().get("cx", 0))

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


def make_pre_config(*, max_block_gates: int, min_block_gates: int | None = None) -> ZXWindowConfig:
    """Return a copy of DEFAULT_PRE_CONFIG with a different max_block_gates.

    By default, the lower bound is kept at the default value but clipped so that
    min_block_gates <= max_block_gates.
    """
    effective_min = DEFAULT_PRE_CONFIG.min_block_gates if min_block_gates is None else min_block_gates
    effective_min = min(effective_min, max_block_gates)
    return replace(DEFAULT_PRE_CONFIG, min_block_gates=effective_min, max_block_gates=max_block_gates)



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
    candidates: List[WindowCandidate] = []
    n = len(qc.data)

    for start in range(n):
        for size in range(config.min_block_gates, config.max_block_gates + 1):
            end = start + size
            if end > n:
                break
            sub_qc, _ = _extract_window_circuit(qc, start, end)
            stats = _window_stats(sub_qc)
            if not _window_is_candidate(stats, config):
                continue
            candidates.append(WindowCandidate(start=start, end=end, score=_window_score(stats), stats=stats))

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
# Local optimization
# ---------------------------------------------------------------------------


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

        for _ in range(3):
            changed = False
            changed |= project_simp.id_simp(g, quiet=quiet) > 0
            changed |= project_simp.spider_simp(g, quiet=quiet) > 0
            if not changed:
                break

        if config.enable_pivot and stats["two_q"] >= 4 and stats["phase_count"] >= 2 and stats["gate_count"] <= 12:
            project_simp.pivot_simp(g, quiet=quiet)
            if config.enable_lcomp:
                project_simp.lcomp_simp(g, quiet=quiet)

        if config.enable_gadgets and stats["phase_count"] >= 4 and stats["qubit_count"] <= 4:
            try:
                project_simp.gadget_simp(g, quiet=quiet)
            except Exception:
                pass
            try:
                project_simp.supplementarity_simp(g, quiet=quiet)
            except Exception:
                pass

        project_simp.id_simp(g, quiet=quiet)
        project_simp.spider_simp(g, quiet=quiet)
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
    return out_qc if accept_gatecount_first(before, after) else sub_qc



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


def _to_zx_graph(obj):
    """
    Convert a supported object to a PyZX graph.

    Supported:
    - pyzx.Circuit
    - pyzx graph-like object (has vertices()/edges())
    - qiskit.QuantumCircuit
    """
    # Case 1: PyZX circuit
    if isinstance(obj, zx.Circuit):
        return obj.to_graph()

    # Case 2: already a graph-like object
    if hasattr(obj, "vertices") and hasattr(obj, "edges"):
        return obj.copy()

    # Case 3: Qiskit circuit
    if QuantumCircuit is not None and isinstance(obj, QuantumCircuit):
        try:
            from qiskit.qasm2 import dumps as qasm2_dumps
            qasm_str = qasm2_dumps(obj)
        except Exception:
            if hasattr(obj, "qasm"):
                qasm_str = obj.qasm()
            else:
                raise TypeError("Cannot export QuantumCircuit to OpenQASM2.")
        return zx.Circuit.from_qasm(qasm_str).to_graph()

    raise TypeError(f"Unsupported object type: {type(obj)}")


def zx_equivalent(initial_obj, modified_obj, *, full_reduce_first=False, preserve_scalar=False):
    """
    Test whether two ZX objects are semantically equivalent.

    Parameters
    ----------
    initial_obj, modified_obj
        Can be:
        - pyzx.Circuit
        - pyzx graph
        - qiskit.QuantumCircuit
    full_reduce_first : bool
        If True, applies zx.simplify.full_reduce(...) before comparison.
        Usually not necessary, but can help in some workflows.
    preserve_scalar : bool
        If False, compares up to global scalar / phase.
        This is usually what you want for circuit equivalence.

    Returns
    -------
    bool
        True if equivalent, False otherwise.
    """
    g1 = _to_zx_graph(initial_obj)
    g2 = _to_zx_graph(modified_obj)

    if full_reduce_first:
        zx.simplify.full_reduce(g1)
        zx.simplify.full_reduce(g2)

    return zx.compare_tensors(g1, g2, preserve_scalar=preserve_scalar)
# ---------------------------------------------------------------------------
# Public pass class
# ---------------------------------------------------------------------------


class ZXGlobalPass:
    def __init__(
        self,
        *,
        pre_config: ZXWindowConfig | None = None,
        post_config: ZXWindowConfig | None = None,
        quiet: bool = True,
    ) -> None:
        self.pre_config = pre_config or DEFAULT_PRE_CONFIG
        self.post_config = post_config or DEFAULT_POST_CONFIG
        self.quiet = quiet

    def optimize_qiskit(self, qc: QuantumCircuit, *, config: ZXWindowConfig) -> QuantumCircuit:
        current = qc.copy()

        for _ in range(config.max_rounds):
            windows = select_best_windows(current, config)
            if not windows:
                break

            replacements: Dict[int, Tuple[int, QuantumCircuit, Sequence[int]]] = {}
            changed = False

            for window in windows:
                sub_qc, qubits = _extract_window_circuit(current, window.start, window.end)
                opt_sub = optimize_local_block_zx_pre(sub_qc, config=config, quiet=self.quiet)

                before = qiskit_circuit_metrics(sub_qc)
                after = qiskit_circuit_metrics(opt_sub)

                if not zx_equivalent(sub_qc, opt_sub):
                    if not self.quiet:
                        print("[ZX] rejected (not equivalent)")
                    continue
                if accept_gatecount_first(before, after):
                    replacements[window.start] = (window.end, opt_sub, qubits)
                    changed = True
                else:
                    replacements[window.start] = (window.end, sub_qc, qubits)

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
        out_qc = self.optimize_qiskit(qc, config=self.pre_config)
        return qiskit_to_project_circuit(out_qc, circuit)

    def optimize_post_routing(self, circuit: Circuit) -> Circuit:
        qc = circuit_to_qiskit_base(circuit)
        out_qc = self.optimize_qiskit(qc, config=self.post_config)
        return qiskit_to_project_circuit(out_qc, circuit)

    def optimize_global_naive(self, circuit: Circuit) -> Circuit:
        qc = circuit_to_qiskit_base(circuit)
        try:
            zx_circ = qiskit_to_pyzx_circuit(qc)
            g = zx_circ.to_graph()
            zx.simplify.full_reduce(g)
            out = _extract_circuit_from_graph(g)
            out_qc = pyzx_circuit_to_qiskit(out)
            out_qc = transpile(out_qc, basis_gates=QISKIT_BASIS, optimization_level=2)
            return qiskit_to_project_circuit(out_qc, circuit)
        except Exception:
            return circuit
