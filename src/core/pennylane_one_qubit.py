"""
Pont entre PennyLane et les portes de ``src.core.gate``.

``pennylane_ops_to_internal_gates`` traduit le *résultat* de
``qml.ops.one_qubit_decomposition`` (objets du type ``qml.RX``, ``qml.Rot``, …)
en instances concrètes de nos classes ``RX``, ``RY``, ``RZ``, etc.

Ce module est volontairement séparé du ``Transpiler`` : la transpilation ne
dépend que de l’appel à ``synthesize_1q_run_via_pennylane``; la conversion
PennyLane ↔ IR du projet reste localisée ici pour la clarté et les tests.
"""
from __future__ import annotations

import numpy as np

from src.core.gate import Gate, RX, RY, RZ
from src.core.operation import Op
from src.utils.error import GateError


def _param_to_float(x) -> float:
    return float(np.asarray(x).item())


def compose_1q_run_unitary(ops: list[Op]) -> np.ndarray:
    """Produit des matrices 1-qubit (première porte du run appliquée en premier)."""
    u = np.eye(2, dtype=complex)
    for op in ops:
        u = op.get_gate().unitary_matrix() @ u
    return u


def unitary_to_su2(Umat: np.ndarray) -> np.ndarray:
    det = np.linalg.det(Umat)
    phase = np.angle(det) / 2
    return Umat * np.exp(-1j * phase)


def pennylane_ops_to_internal_gates(pl_ops) -> list[Gate]:
    """
    Convertit une liste d’opérations Pennylane sur un seul fil en portes du projet.

    PennyLane n’instancie pas nos classes : cette fonction est le seul endroit
    où l’on mappe les noms / paramètres vers ``RX``, ``RY``, ``RZ``, etc.
    """
    out: list[Gate] = []
    for o in pl_ops:
        name = getattr(o, "name", "").lower()
        params = list(getattr(o, "parameters", ()))
        if name == "rx":
            out.append(RX(_param_to_float(params[0])))
        elif name == "ry":
            out.append(RY(_param_to_float(params[0])))
        elif name == "rz":
            out.append(RZ(_param_to_float(params[0])))
        elif name == "rot":
            if len(params) != 3:
                raise GateError(f"Rot attend 3 paramètres, obtenu {params!r}")
            phi = _param_to_float(params[0])
            theta = _param_to_float(params[1])
            omega = _param_to_float(params[2])
            if abs(theta % (2 * np.pi)) > 1e-14:
                out.append(RZ(phi))
                out.append(RY(theta))
                out.append(RZ(omega))
            else:
                out.append(RZ(phi + omega))
        elif name in ("phase", "phaseshift"):
            out.append(RZ(_param_to_float(params[0])))
        elif name == "paulirot" or name.startswith(("paulix", "pauliy", "pauliz")):
            raise NotImplementedError(
                f"Opération Pennylane non mappée explicitement: {name}"
            )
        else:
            raise NotImplementedError(
                f"Opération Pennylane non reconnue pour le mapping: {name} ({o!r})"
            )
    return out


def synthesize_1q_run_via_pennylane(
    run_ops: list[Op], *, rotations: str = "ZYZ"
) -> list[Gate]:
    """Compose le run 1-qubit, décompose via PennyLane, retourne des ``Gate`` internes."""
    import pennylane as qml

    u = compose_1q_run_unitary(run_ops)
    u_su2 = unitary_to_su2(u)
    pl_ops = qml.ops.one_qubit_decomposition(u_su2, wire=0, rotations=rotations)
    return pennylane_ops_to_internal_gates(pl_ops)
