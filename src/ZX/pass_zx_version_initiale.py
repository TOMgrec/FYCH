from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import pyzx as zx
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Instruction
from qiskit.converters import circuit_to_dag

import src.ZX.simplifyZX as project_simp
from src.core.circuit import Circuit


# ---------------------------------------------------------------------------
# Qiskit <-> PyZX helpers
# ---------------------------------------------------------------------------

QISKIT_BASIS = ["cx", "rz", "sx", "x"]



def pyzx_circuit_to_qiskit(circ: zx.Circuit) -> QuantumCircuit:
    """Convert a PyZX circuit to Qiskit via OpenQASM 2."""
    qasm = circ.to_qasm()
    try:
        from qiskit import qasm2

        return qasm2.loads(qasm)
    except Exception:
        return QuantumCircuit.from_qasm_str(qasm)



def qiskit_to_pyzx_circuit(qc: QuantumCircuit) -> zx.Circuit:
    """Convert a Qiskit circuit to a PyZX circuit via OpenQASM 2."""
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
    """Convert a project Circuit to a Qiskit circuit in a simple basis.

    The project-side ``Circuit.from_qiskit`` only supports a subset of gate names,
    so we normalize the Qiskit circuit before converting back.
    """
    basis_gates = list(basis_gates or QISKIT_BASIS)
    return transpile(circuit.to_qiskit(), basis_gates=basis_gates, optimization_level=1)



def qiskit_to_project_circuit(qc: QuantumCircuit, ref: Circuit) -> Circuit:
    """Convert Qiskit back into the project Circuit while preserving topology/maps."""
    normalized = transpile(qc, basis_gates=QISKIT_BASIS, optimization_level=1)
    out = Circuit.from_qiskit(normalized, ref.topo)
    out.in_map = ref.in_map.copy()
    out.out_map = ref.out_map.copy()
    return out


# ---------------------------------------------------------------------------
# Metrics / acceptance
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



def qiskit_circuit_metrics(qc: QuantumCircuit) -> dict[str, int]:
    """Metrics used to accept or reject local ZX rewrites."""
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



def better_for_gate_count(before: dict[str, int], after: dict[str, int]) -> bool:
    """Gate-count-first lexicographic acceptance policy."""
    return (
        after["total_gates"],
        after["cx_equivalent"],
        after["depth_total"],
        after["swap_gates"],
    ) < (
        before["total_gates"],
        before["cx_equivalent"],
        before["depth_total"],
        before["swap_gates"],
    )


# ---------------------------------------------------------------------------
# Local window selection
# ---------------------------------------------------------------------------

PHASE_LIKE_GATES = {
    "p",
    "u1",
    "u",
    "u2",
    "u3",
    "rz",
    "rx",
    "ry",
    "s",
    "sdg",
    "t",
    "tdg",
    "sx",
}

TWO_QUBIT_GATES = {
    "cx",
    "cz",
    "swap",
    "iswap",
    "ecr",
    "rxx",
    "ryy",
    "rzz",
    "xx_plus_yy",
}


@dataclass(frozen=True)
class ZXWindowConfig:
    chunk_size: int
    max_rounds: int
    max_windows: int
    min_block_gates: int
    max_block_qubits: int
    min_two_qubit_gates: int
    min_phase_gates: int
    enable_pivot: bool = True
    enable_lcomp: bool = True
    enable_gadgets: bool = False
    cleanup_optimization_level: int = 2


@dataclass(frozen=True)
class WindowCandidate:
    start: int
    end: int
    qubits: Tuple[int, ...]
    score: float
    gate_count: int
    two_qubit_count: int
    phase_count: int


DEFAULT_PRE_CONFIG = ZXWindowConfig(
    chunk_size=14,
    max_rounds=4,
    max_windows=4,
    min_block_gates=8,
    max_block_qubits=5,
    min_two_qubit_gates=3,
    min_phase_gates=2,
    enable_pivot=True,
    enable_lcomp=True,
    enable_gadgets=False,
    cleanup_optimization_level=2,
)

DEFAULT_POST_CONFIG = ZXWindowConfig(
    chunk_size=10,
    max_rounds=3,
    max_windows=4,
    min_block_gates=6,
    max_block_qubits=4,
    min_two_qubit_gates=2,
    min_phase_gates=1,
    enable_pivot=True,
    enable_lcomp=False,
    enable_gadgets=False,
    cleanup_optimization_level=2,
)



def _window_stats(qc: QuantumCircuit, start: int, end: int) -> Tuple[List[int], int, int, int]:
    used_qubits: List[int] = []
    seen = set()
    two_qubit_count = 0
    phase_count = 0

    for inst in qc.data[start:end]:
        qargs = _inst_qargs(inst)
        name = _instruction_name(inst)
        for q in qargs:
            qi = _qubit_index(qc, q)
            if qi not in seen:
                seen.add(qi)
                used_qubits.append(qi)

        if len(qargs) == 2 or name in TWO_QUBIT_GATES:
            two_qubit_count += 1
        if name in PHASE_LIKE_GATES:
            phase_count += 1

    return used_qubits, end - start, two_qubit_count, phase_count



def _candidate_score(gate_count: int, qubit_count: int, two_qubit_count: int, phase_count: int) -> float:
    return 4.0 * two_qubit_count + 3.0 * phase_count - 0.4 * gate_count - 1.5 * qubit_count



def _window_is_interesting(
    gate_count: int,
    qubit_count: int,
    two_qubit_count: int,
    phase_count: int,
    *,
    config: ZXWindowConfig,
) -> bool:
    if gate_count < config.min_block_gates or gate_count > config.chunk_size:
        return False
    if qubit_count < 3 or qubit_count > config.max_block_qubits:
        return False
    if two_qubit_count < config.min_two_qubit_gates:
        return False
    if phase_count < config.min_phase_gates:
        return False
    return (two_qubit_count / max(gate_count, 1)) >= 0.25



def select_local_windows(qc: QuantumCircuit, *, config: ZXWindowConfig) -> List[WindowCandidate]:
    """Select non-overlapping local windows that are likely to benefit from ZX."""
    data_len = len(qc.data)
    if data_len == 0:
        return []

    candidates: List[WindowCandidate] = []
    for start in range(data_len):
        best_for_start: WindowCandidate | None = None

        for end in range(start + 1, min(data_len, start + config.chunk_size) + 1):
            qubits, gate_count, twoq, phase = _window_stats(qc, start, end)
            if len(qubits) > config.max_block_qubits:
                break

            if not _window_is_interesting(gate_count, len(qubits), twoq, phase, config=config):
                continue

            cand = WindowCandidate(
                start=start,
                end=end,
                qubits=tuple(qubits),
                score=_candidate_score(gate_count, len(qubits), twoq, phase),
                gate_count=gate_count,
                two_qubit_count=twoq,
                phase_count=phase,
            )
            if best_for_start is None or cand.score > best_for_start.score:
                best_for_start = cand

        if best_for_start is not None:
            candidates.append(best_for_start)

    candidates.sort(key=lambda c: (-c.score, c.start, c.end))
    selected: List[WindowCandidate] = []
    occupied: List[Tuple[int, int]] = []

    for cand in candidates:
        if len(selected) >= config.max_windows:
            break
        if any(not (cand.end <= a or cand.start >= b) for a, b in occupied):
            continue
        selected.append(cand)
        occupied.append((cand.start, cand.end))

    selected.sort(key=lambda c: c.start)
    return selected


# ---------------------------------------------------------------------------
# Local extraction / rebuilding
# ---------------------------------------------------------------------------


def _extract_window_circuit(qc: QuantumCircuit, start: int, end: int) -> Tuple[QuantumCircuit, List[int]]:
    used_qubits, _, _, _ = _window_stats(qc, start, end)
    local_map = {q: i for i, q in enumerate(used_qubits)}
    sub = QuantumCircuit(len(used_qubits))

    for inst in qc.data[start:end]:
        op = _inst_operation(inst)
        qargs = [_qubit_index(qc, q) for q in _inst_qargs(inst)]
        cargs = _inst_cargs(inst)
        if cargs:
            raise ValueError("Classical bits are not supported inside local ZX windows.")
        sub.append(op.copy(), [local_map[q] for q in qargs], [])

    return sub, used_qubits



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
        if cargs:
            new_qc.append(op.copy(), qargs, cargs)
        else:
            new_qc.append(op.copy(), qargs, [])
        i += 1

    return new_qc


# ---------------------------------------------------------------------------
# ZX optimization of a local block
# ---------------------------------------------------------------------------


def _extract_circuit_from_graph(g) -> zx.Circuit:
    try:
        return zx.extract.extract_circuit(g)
    except Exception:
        from pyzx.extract import extract_circuit

        return extract_circuit(g)



def optimize_local_block_with_zx(
    sub_qc: QuantumCircuit,
    *,
    config: ZXWindowConfig,
    quiet: bool = True,
) -> QuantumCircuit:
    before_metrics = qiskit_circuit_metrics(sub_qc)

    try:
        circ = qiskit_to_pyzx_circuit(sub_qc)
        g = circ.to_graph()
        project_simp.to_graph_like(g)

        phase_count = sum(1 for inst in sub_qc.data if _instruction_name(inst) in PHASE_LIKE_GATES)
        allow_pivot = config.enable_pivot and before_metrics["two_qubit_gates"] >= 4
        allow_lcomp = config.enable_lcomp and before_metrics["two_qubit_gates"] >= 5 and len(sub_qc.qubits) <= 5
        allow_gadgets = config.enable_gadgets and phase_count >= 3 and len(sub_qc.qubits) <= 4

        for _ in range(6):
            changed = False
            changed |= project_simp.id_simp(g, quiet=quiet) > 0
            changed |= project_simp.spider_simp(g, quiet=quiet) > 0
            changed |= project_simp.spider_simp(g, quiet=quiet) > 0

            if allow_pivot:
                changed |= project_simp.pivot_simp(g, quiet=quiet) > 0
            if allow_lcomp:
                changed |= project_simp.lcomp_simp(g, quiet=quiet) > 0
            if allow_gadgets:
                changed |= project_simp.gadget_simp(g, quiet=quiet) > 0
                changed |= project_simp.supplementarity_simp(g, quiet=quiet) > 0

            changed |= project_simp.id_simp(g, quiet=quiet) > 0
            changed |= project_simp.spider_simp(g, quiet=quiet) > 0
            if not changed:
                break

        project_simp.to_graph_like(g)
        out_circ = _extract_circuit_from_graph(g)
        out_qc = pyzx_circuit_to_qiskit(out_circ)
        out_qc = transpile(
            out_qc,
            basis_gates=QISKIT_BASIS,
            optimization_level=config.cleanup_optimization_level,
        )
    except Exception:
        return sub_qc

    after_metrics = qiskit_circuit_metrics(out_qc)
    return out_qc if better_for_gate_count(before_metrics, after_metrics) else sub_qc


# ---------------------------------------------------------------------------
# Public pass class
# ---------------------------------------------------------------------------


class ZXGlobalPass:
    """ZX optimization pass integrated into the global project transpilation flow.

    Strategy:
    - pre-routing pass: optimize phase-rich 3-5 qubit logical windows,
    - post-routing pass: smaller, conservative cleanup after SWAP insertion,
    - optional global naive baseline for experiments only.
    """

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
            windows = select_local_windows(current, config=config)
            if not windows:
                break

            replacements: Dict[int, Tuple[int, QuantumCircuit, Sequence[int]]] = {}
            changed_any = False

            for window in windows:
                sub_qc, qubits = _extract_window_circuit(current, window.start, window.end)
                opt_sub_qc = optimize_local_block_with_zx(sub_qc, config=config, quiet=self.quiet)
                if better_for_gate_count(qiskit_circuit_metrics(sub_qc), qiskit_circuit_metrics(opt_sub_qc)):
                    changed_any = True
                    replacements[window.start] = (window.end, opt_sub_qc, qubits)
                else:
                    replacements[window.start] = (window.end, sub_qc, qubits)

            if not changed_any:
                break

            current = _rebuild_circuit_with_replacements(current, replacements)
            current = transpile(
                current,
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
