"""
Vérifications pour ``Gate.unitary_matrix`` et la passe ``synth_1q_runs_pennylane``.

- ``unitary_matrix_matches_qiskit_test`` : cohérence des matrices avec Qiskit (préexistant).
- ``synth_1q_runs_pennylane_equiv_test`` : la synthèse 1q (Pennylane) préserve l’unitaire global.
- ``pennylane_run_roundtrip_unitary_test`` : décomposition interne sans ``Transpiler``.
- ``parallel_conv_after_synth_test`` : ``valid_parallel_conv`` après synthèse (représentation parallèle).

Si Pennylanne n’est pas installé, les tests qui en dépendent s’affichent comme ignorés et retournent True.
"""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from src.core.circuit import Circuit
from src.core.gate import (
    CCX,
    CX,
    H,
    RX,
    RY,
    RZ,
    S,
    SWAP,
    SX,
    T,
    U,
    X,
    Y,
    Z,
)
from src.core.operation import Op
from src.core.parallel_circuit import valid_parallel_conv
from src.core.pennylane_one_qubit import (
    compose_1q_run_unitary,
    synthesize_1q_run_via_pennylane,
    unitary_to_su2,
)
from src.core.pennylane_two_qubit import compose_2q_run_unitary, synthesize_2q_run_via_pennylane
from src.core.transpiler import Transpiler


def _operator_unitary(qc: QuantumCircuit) -> np.ndarray:
    op = Operator(qc)
    if hasattr(op, "to_matrix"):
        return np.asarray(op.to_matrix(), dtype=complex)
    return np.asarray(op.data, dtype=complex)


def unitary_matrix_matches_qiskit_test(_circuit: Circuit | None = None) -> bool:
    """Chaque porte a une ``unitary_matrix()`` alignée sur ce que produit Qiskit pour ``to_qiskit``."""
    tol = 1e-6
    one_q: list = [
        H(),
        X(),
        Y(),
        Z(),
        S(),
        T(),
        SX(),
        RZ(0.37),
        RX(-0.21),
        RY(1.1),
        U(0.44, -0.2, 0.55),
    ]
    for g in one_q:
        qc = QuantumCircuit(1)
        g.to_qiskit([0], qc)
        exp = _operator_unitary(qc)
        got = g.unitary_matrix()
        if not np.allclose(got, exp, rtol=tol, atol=tol):
            print(f"Gate {g} unitary matrix does not match Qiskit")
            print(f"Expected: {exp}")
            return False

    for g, n, fn in (
        (CX(), 2, lambda qc: qc.cx(0, 1)),
        (SWAP(), 2, lambda qc: qc.swap(0, 1)),
    ):
        qc = QuantumCircuit(n)
        fn(qc)
        exp = _operator_unitary(qc)
        got = g.unitary_matrix()
        if not np.allclose(got, exp, rtol=tol, atol=tol):
            print(f"Gate {g} unitary matrix does not match Qiskit")
            print(f"Expected: {exp}")
            print(f"Got: {got}")
            return False

    g = CCX()
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    exp = _operator_unitary(qc)
    got = g.unitary_matrix()

    if not np.allclose(got, exp, rtol=tol, atol=tol):
        print(f"Gate {g} unitary matrix does not match Qiskit")
        print(f"Expected: {exp}")
        print(f"Got: {got}")
        return False
    return True


def _pennylane_available() -> bool:
    try:
        import pennylane  # noqa: F401
    except ImportError:
        return False
    return True


def pennylane_run_roundtrip_unitary_test(_circuit: Circuit | None = None) -> bool:
    """Run 1q → SU(2) → Pennylane → portes internes → même SU(2)."""
    if not _pennylane_available():
        print("  (Pennylane absent : test roundtrip interne ignoré.)")
        return True
    ops = [Op(H(), 0), Op(RZ(0.2), 0), Op(SX(), 0)]
    u_before = unitary_to_su2(compose_1q_run_unitary(ops))
    gates = synthesize_1q_run_via_pennylane(ops, rotations="ZYZ")
    u_after = unitary_to_su2(
        compose_1q_run_unitary([Op(g, 0) for g in gates])
    )
    return bool(np.allclose(u_before, u_after, rtol=1e-8, atol=1e-8))


def synth_1q_runs_pennylane_equiv_test(circuit: Circuit) -> bool:
    """``synth_1q_runs_pennylane`` préserve l’opérateur du circuit (benchmark sur chaque circuit de la liste)."""
    if not _pennylane_available():
        print("  (Pennylane absent : test synthèse 1q sur circuit ignoré.)")
        return True
    cq1 = circuit.to_qiskit()
    t = Transpiler(circuit)
    t.decompose()               # Sinon, problème avec la porte CCX à 3 qubits qui n'est pas prise en compte dans ParallelCircuit
    t.synth_1q_runs_pennylane()
    cq2 = t.get_circuit().to_qiskit()
    return Operator(cq1).equiv(Operator(cq2))


def parallel_conv_after_synth_test(circuit: Circuit) -> bool:
    """La conversion parallèle reste valide après synthèse (si CCX / 3q, le test existant peut « ignorer »)."""
    if not _pennylane_available():
        print("  (Pennylane absent : test parallel après synth ignoré.)")
        return True
    t = Transpiler(circuit)
    t.decompose()               # Sinon, problème avec la porte CCX à 3 qubits qui n'est pas prise en compte dans ParallelCircuit
    t.synth_1q_runs_pennylane()
    return valid_parallel_conv(t.get_circuit())


def transpile_chain_after_synth_test(circuit: Circuit) -> bool:
    """Le pipeline ``transpile()`` existant s’exécute toujours après une passe de synthèse."""
    if not _pennylane_available():
        print("  (Pennylane absent : test transpile après synth ignoré.)")
        return True
    t = Transpiler(circuit)
    t.decompose()               # Sinon, problème avec la porte CCX à 3 qubits qui n'est pas prise en compte dans ParallelCircuit
    t.synth_1q_runs_pennylane()
    t.transpile()
    return True


def pennylane_2q_run_roundtrip_unitary_test(_circuit: Circuit | None = None) -> bool:
    if not _pennylane_available():
        print("  (Pennylane absent : test roundtrip 2q ignoré.)")
        return True
    pair = (0, 1)
    run = [Op(CX(), 0, 1), Op(RZ(0.33), 0), Op(RY(-0.17), 1), Op(CX(), 1, 0)]
    u_before = compose_2q_run_unitary(run, pair)
    run_after = synthesize_2q_run_via_pennylane(run, pair)
    u_after = compose_2q_run_unitary(run_after, pair)
    ref = np.argmax(np.abs(u_after))
    phase = 1.0 if np.abs(u_after.flat[ref]) < 1e-12 else (u_before.flat[ref] / u_after.flat[ref])
    return bool(np.allclose(u_before, phase * u_after, rtol=1e-7, atol=1e-7))


def synth_2q_runs_pennylane_equiv_test(circuit: Circuit) -> bool:
    if not _pennylane_available():
        print("  (Pennylane absent : test synthèse 2q sur circuit ignoré.)")
        return True
    cq1 = circuit.to_qiskit()
    t = Transpiler(circuit)
    t.decompose()  # évite les portes >=3 qubits non gérées ici
    t.synth_2q_runs_pennylane()
    cq2 = t.get_circuit().to_qiskit()
    return Operator(cq1).equiv(Operator(cq2))
