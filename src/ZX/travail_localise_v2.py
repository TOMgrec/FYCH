from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import pyzx as zx
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Instruction
from qiskit.converters import circuit_to_dag

import src.ZX.simplifyZX as project_simp


# ---------------------------------------------------------------------------
# Qiskit <-> PyZX helpers
# ---------------------------------------------------------------------------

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



def pyzx_full_reduce_qiskit(qc: QuantumCircuit) -> QuantumCircuit:
    """Baseline: global PyZX full_reduce on the whole circuit."""
    circ = qiskit_to_pyzx_circuit(qc)
    g = circ.to_graph()
    zx.simplify.full_reduce(g)
    try:
        circ2 = zx.extract.extract_circuit(g)
    except Exception:
        from pyzx.extract import extract_circuit

        circ2 = extract_circuit(g)
    return pyzx_circuit_to_qiskit(circ2)


# ---------------------------------------------------------------------------
# Metrics / objective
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



def circuit_metrics(qc: QuantumCircuit) -> dict:
    """Return metrics useful for local ZX benchmarking."""
    qc_decomp = transpile(qc, basis_gates=["cx", "u"], optimization_level=0)
    cx_equivalent = int(qc_decomp.count_ops().get("cx", 0))

    total_gates = int(sum(qc.count_ops().values()))
    two_qubit_gates = sum(1 for inst in qc.data if len(_inst_qargs(inst)) == 2)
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
        "depth_total": depth_total,
        "depth_2q": int(depth_2q),
    }



def better_for_gate_count(before: dict, after: dict) -> bool:
    """Lexicographic objective focused on lowering total gate count first."""
    return (
        after["total_gates"],
        after["cx_equivalent"],
        after["depth_total"],
        after["depth_2q"],
    ) < (
        before["total_gates"],
        before["cx_equivalent"],
        before["depth_total"],
        before["depth_2q"],
    )


# ---------------------------------------------------------------------------
# Local block selection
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
class WindowCandidate:
    start: int
    end: int
    qubits: Tuple[int, ...]
    score: float
    gate_count: int
    two_qubit_count: int
    phase_count: int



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
    """Prefer compact windows rich in 2Q gates and phases."""
    return (
        4.0 * two_qubit_count
        + 3.0 * phase_count
        - 0.4 * gate_count
        - 1.5 * qubit_count
    )



def _window_is_interesting(
    gate_count: int,
    qubit_count: int,
    two_qubit_count: int,
    phase_count: int,
    *,
    min_block_gates: int,
    max_block_gates: int,
    max_block_qubits: int,
    min_two_qubit_gates: int,
    min_phase_gates: int,
) -> bool:
    if gate_count < min_block_gates or gate_count > max_block_gates:
        return False
    if qubit_count < 3 or qubit_count > max_block_qubits:
        return False
    if two_qubit_count < min_two_qubit_gates:
        return False
    if phase_count < min_phase_gates:
        return False
    return (two_qubit_count / max(gate_count, 1)) >= 0.25



def select_local_windows(
    qc: QuantumCircuit,
    *,
    chunk_size: int,
    max_block_qubits: int = 5,
    min_block_gates: int = 8,
    min_two_qubit_gates: int = 3,
    min_phase_gates: int = 2,
    max_windows: int = 4,
) -> List[WindowCandidate]:
    """Select compact windows most likely to benefit from local ZX rewrites."""
    data_len = len(qc.data)
    if data_len == 0:
        return []

    max_block_gates = min(chunk_size, 16)
    min_block_gates = min(min_block_gates, max_block_gates)
    candidates: List[WindowCandidate] = []

    for start in range(data_len):
        best_for_start: WindowCandidate | None = None

        for end in range(start + 1, min(data_len, start + max_block_gates) + 1):
            qubits, gate_count, twoq, phase = _window_stats(qc, start, end)
            if len(qubits) > max_block_qubits:
                break

            if not _window_is_interesting(
                gate_count,
                len(qubits),
                twoq,
                phase,
                min_block_gates=min_block_gates,
                max_block_gates=max_block_gates,
                max_block_qubits=max_block_qubits,
                min_two_qubit_gates=min_two_qubit_gates,
                min_phase_gates=min_phase_gates,
            ):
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
        if len(selected) >= max_windows:
            break
        if any(not (cand.end <= a or cand.start >= b) for a, b in occupied):
            continue
        selected.append(cand)
        occupied.append((cand.start, cand.end))

    selected.sort(key=lambda c: c.start)
    return selected


# ---------------------------------------------------------------------------
# Local block extraction / replacement
# ---------------------------------------------------------------------------

def _extract_window_circuit(qc: QuantumCircuit, start: int, end: int) -> Tuple[QuantumCircuit, List[int]]:
    """Build a local circuit from a contiguous instruction window."""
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



def _post_cleanup(qc: QuantumCircuit) -> QuantumCircuit:
    """Cheap circuit cleanup after local replacement."""
    try:
        return transpile(
            qc,
            basis_gates=["cx", "rz", "sx", "x"],
            optimization_level=2,
        )
    except Exception:
        return qc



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

    return _post_cleanup(new_qc)


# ---------------------------------------------------------------------------
# Local ZX optimization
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
    quiet: bool = True,
) -> QuantumCircuit:
    """Optimize a local block while prioritizing lower total gate count."""
    before_metrics = circuit_metrics(sub_qc)

    try:
        circ = qiskit_to_pyzx_circuit(sub_qc)
        g = circ.to_graph()
        project_simp.to_graph_like(g)

        gate_count = len(sub_qc.data)
        phase_count = sum(1 for inst in sub_qc.data if _instruction_name(inst) in PHASE_LIKE_GATES)
        use_clifford_moves = (
            before_metrics["two_qubit_gates"] >= 5
            and phase_count >= 3
            and gate_count <= 14
        )
        use_phase_gadgets = phase_count >= 4 and sub_qc.num_qubits <= 4 and gate_count <= 12

        for _ in range(4):
            changed = False
            changed |= project_simp.id_simp(g, quiet=quiet) > 0
            changed |= project_simp.spider_simp(g, quiet=quiet) > 0
            changed |= project_simp.spider_simp(g, quiet=quiet) > 0

            if use_clifford_moves:
                changed |= project_simp.pivot_simp(g, quiet=quiet) > 0
                changed |= project_simp.lcomp_simp(g, quiet=quiet) > 0
                changed |= project_simp.spider_simp(g, quiet=quiet) > 0

            if use_phase_gadgets:
                changed |= project_simp.gadget_simp(g, quiet=quiet) > 0
                changed |= project_simp.supplementarity_simp(g, quiet=quiet) > 0
                changed |= project_simp.id_simp(g, quiet=quiet) > 0
                changed |= project_simp.spider_simp(g, quiet=quiet) > 0

            if not changed:
                break

        project_simp.to_graph_like(g)
        out_circ = _extract_circuit_from_graph(g)
        out_qc = _post_cleanup(pyzx_circuit_to_qiskit(out_circ))
    except Exception:
        return sub_qc

    after_metrics = circuit_metrics(out_qc)
    if better_for_gate_count(before_metrics, after_metrics):
        return out_qc
    return sub_qc


# ---------------------------------------------------------------------------
# Public pipeline
# ---------------------------------------------------------------------------

def iterative_zx_transpile(
    qc: QuantumCircuit,
    *,
    chunk_size: int = 14,
    max_rounds: int = 8,
    max_block_qubits: int = 5,
    min_block_gates: int = 8,
    min_two_qubit_gates: int = 3,
    min_phase_gates: int = 2,
    draw: bool = False,
) -> QuantumCircuit:
    """Apply conservative local ZX rewrites aimed at lowering total gate count."""
    current = _post_cleanup(qc.copy())

    for _ in range(max_rounds):
        windows = select_local_windows(
            current,
            chunk_size=chunk_size,
            max_block_qubits=max_block_qubits,
            min_block_gates=min_block_gates,
            min_two_qubit_gates=min_two_qubit_gates,
            min_phase_gates=min_phase_gates,
        )
        if not windows:
            break

        replacements: Dict[int, Tuple[int, QuantumCircuit, Sequence[int]]] = {}
        changed_any = False

        for window in windows:
            sub_qc, qubits = _extract_window_circuit(current, window.start, window.end)
            before = circuit_metrics(sub_qc)
            opt_sub_qc = optimize_local_block_with_zx(sub_qc)
            after = circuit_metrics(opt_sub_qc)
            if better_for_gate_count(before, after):
                changed_any = True
                replacements[window.start] = (window.end, opt_sub_qc, qubits)
            else:
                replacements[window.start] = (window.end, sub_qc, qubits)

        if not changed_any:
            break

        current = _rebuild_circuit_with_replacements(current, replacements)

    if draw:
        try:
            zx.draw(qiskit_to_pyzx_circuit(current).to_graph())
        except Exception:
            pass

    return current
