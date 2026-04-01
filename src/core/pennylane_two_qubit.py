from __future__ import annotations

import numpy as np

from src.core.gate import CX
from src.core.operation import Op
from src.core.pennylane_one_qubit import pennylane_ops_to_internal_gates


_SWAP_2Q = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex
)


def _embed_1q_on_pair(u1: np.ndarray, local_wire: int) -> np.ndarray:
    eye = np.eye(2, dtype=complex)
    # Convention alignée Qiskit (little-endian): pour le pair [q0, q1],
    # la matrice agit sur l'ordre de base |q1 q0>.
    # Donc une porte sur q0 => I ⊗ U, sur q1 => U ⊗ I.
    return np.kron(eye, u1) if local_wire == 0 else np.kron(u1, eye)

def _equiv_up_to_global_phase(a: np.ndarray, b: np.ndarray, tol: float = 1e-7) -> bool:
    a = np.asarray(a, dtype=complex)
    b = np.asarray(b, dtype=complex)
    ref = np.argmax(np.abs(b))
    if np.abs(b.flat[ref]) < tol:
        return np.allclose(a, b, rtol=tol, atol=tol)
    phase = a.flat[ref] / b.flat[ref]
    return np.allclose(a, phase * b, rtol=tol, atol=tol)


def compose_2q_run_unitary(run_ops: list[Op], pair: tuple[int, int]) -> np.ndarray:
    """Compose l'unitaire 4x4 d'un run agissant uniquement sur ``pair``."""
    u = np.eye(4, dtype=complex)
    p0, p1 = pair
    for op in run_ops:
        g = op.get_gate()
        qs = op.get_qubits()
        if g.NQUBITS == 1:
            w = 0 if qs[0] == p0 else 1
            op_u = _embed_1q_on_pair(g.unitary_matrix(), w)
        else:
            op_u = g.unitary_matrix()
            if tuple(qs) == (p1, p0):
                op_u = _SWAP_2Q @ op_u @ _SWAP_2Q
        u = op_u @ u
    return u


def synthesize_2q_run_via_pennylane(run_ops: list[Op], pair: tuple[int, int]) -> list[Op]:
    import pennylane as qml

    u = compose_2q_run_unitary(run_ops, pair)
    pl_ops = qml.ops.two_qubit_decomposition(u, wires=[0, 1])
    out: list[Op] = []
    for o in pl_ops:
        name = getattr(o, "name", "").lower()
        wires = list(getattr(o, "wires", ()))
        if name == "globalphase":
            continue
        if len(wires) == 1:
            if name == "qubitunitary":
                umat = np.asarray(getattr(o, "parameters", [None])[0], dtype=complex)
                oneq_ops = qml.ops.one_qubit_decomposition(umat, wire=0, rotations="ZYZ")
                mapped = pennylane_ops_to_internal_gates(oneq_ops)
            else:
                mapped = pennylane_ops_to_internal_gates([o])
            q = pair[int(wires[0])]
            for g in mapped:
                out.append(Op(g, q))
        elif len(wires) == 2 and name in ("cnot", "cx"):
            out.append(Op(CX(), pair[int(wires[0])], pair[int(wires[1])]))
        else:
            raise NotImplementedError(f"Opération 2q PennyLane non supportée: {name} ({o!r})")
    # Garde-fou : on n'accepte la réécriture que si l'unitaire est préservée (à phase globale près).
    u_before = compose_2q_run_unitary(run_ops, pair)
    u_after = compose_2q_run_unitary(out, pair)
    return out if _equiv_up_to_global_phase(u_after, u_before) else run_ops
