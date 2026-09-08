from abc import ABC, abstractmethod
from pathlib import Path
import qiskit as qk
import json
import numpy as np


CLIFFORD_T_GATESET = ["H", "S", "Sdg", "T", "Tdg", "CX"]
IBM_GATESET = ["RZ", "SX", "CX"]

# Chemin absolu depuis ce fichier : le projet doit rester importable
# quel que soit le repertoire de travail courant.
GATESET_DIR = Path(__file__).resolve().parents[2] / "resource" / "gateset"

with open(GATESET_DIR / "clifford_t.json") as f:
    CLIFFORD_T_JSON = json.load(f)

with open(GATESET_DIR / "ibm.json") as f:
    IBM_JSON = json.load(f)


def _parse_symbolic_param(expr: str, gate: 'Gate'):
    """
    Parse des expressions simples de paramètres dans les JSON de décomposition.
    Exemples supportés: "pi", "-pi/4", "3*pi/2", "theta", "theta+pi", "phi+3*pi", "lam".
    """
    s = expr.strip().replace(" ", "")
    if s == "theta":
        return gate.theta
    if s == "phi":
        return gate.phi
    if s == "lam":
        return gate.lam
    if s == "theta+pi":
        return gate.theta + np.pi
    if s == "phi+3pi" or s == "phi+3*pi":
        return gate.phi + 3 * np.pi
    if s == "pi":
        return np.pi
    if s == "-pi":
        return -np.pi
    if "pi" in s:
        # Gestion simple de a*pi/b ou +/-pi/b
        sign = -1.0 if s.startswith("-") else 1.0
        t = s[1:] if s[:1] in "+-" else s
        # "pi/4"
        if t.startswith("pi/"):
            return sign * np.pi / float(t.split("/", 1)[1])
        # "3*pi/2" ou "3pi/2"
        if "*pi/" in t:
            a, b = t.split("*pi/", 1)
            return sign * float(a) * np.pi / float(b)
        if "pi/" in t:
            a, b = t.split("pi/", 1)
            a = a if a else "1"
            return sign * float(a) * np.pi / float(b)
        # "3*pi" ou "3pi"
        if t.endswith("*pi"):
            return sign * float(t[:-3]) * np.pi
        if t.endswith("pi"):
            a = t[:-2] or "1"
            return sign * float(a) * np.pi
    raise ValueError(f"Paramètre symbolique non supporté: {expr!r}")


def decompose_gate_from_json(gate, qubits:list[int], base_data:dict) -> 'OpList':
    from src.core.operation import Op, OpList
    gate_data = base_data["conversion"].get(gate.GEN_NAME)
    
    if gate_data is None:
        raise ValueError(f"Gate {gate.GEN_NAME} non trouvée dans la base {base_data}")
    
    op_list = OpList(max(qubits)+1)
    for step in gate_data["decomposition"]:
        step_gate_name = step["gate"]
        step_qubits = [qubits[i] for i in step["qubits"]]
        step_gate_class = GATE_LOOKUP.get(step_gate_name)

        resolved_params = []
        for p in step["params"]:
            if isinstance(p, str):
                resolved_params.append(_parse_symbolic_param(p, gate))
            else:
                resolved_params.append(p)

        if step_gate_class is None:
            raise ValueError(f"Gate {step_gate_name} non reconnue")
        op_list.append(Op(step_gate_class(*resolved_params), *step_qubits))

    return op_list


class Gate(ABC):
    """Porte quantique.

    Une sous-classe se decrit par des attributs de classe plutot que par des
    methodes repetees a l'identique :

    ============= ==========================================================
    `NQUBITS`     nombre de qubits (obligatoire)
    `NAME`        nom affiche ; les portes parametrees le calculent dans
                  `__init__` (ex. ``RZ(1.57)``)
    `GEN_NAME`    nom generique, cle dans `GATE_LOOKUP` et dans les JSON
    `IS_CLIFFORD` appartenance au groupe de Clifford
    `IS_PAULI`    matrice de Pauli
    `QISKIT_METHOD` methode de `QuantumCircuit` a appeler, invoquee
                  ``methode(*params, *qubits)``
    `MATRIX`      matrice unitaire, pour les portes sans parametre
    ============= ==========================================================

    Les portes parametrees redefinissent `params()` et `unitary_matrix()`.
    """

    NQUBITS = 0
    NAME = GEN_NAME = "Gate"
    IS_CLIFFORD = False
    IS_PAULI = False
    QISKIT_METHOD: str | None = None
    MATRIX: np.ndarray | None = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # `Gate.NQUBITS` vaut 0 : une sous-classe qui l'oublie est detectee ici,
        # a la definition de la classe, plutot qu'a la premiere utilisation.
        if cls.NQUBITS == 0:
            raise NotImplementedError(
                f"La sous-classe {cls.__name__} doit definir NQUBITS"
            )
        if not cls.GEN_NAME or cls.GEN_NAME == "Gate":
            raise NotImplementedError(
                f"La sous-classe {cls.__name__} doit definir GEN_NAME"
            )

    # -- identite -----------------------------------------------------------

    def __str__(self):
        return self.NAME

    def __repr__(self):
        return self.NAME

    def nbqubits(self) -> int:
        """Alias historique de `NQUBITS`. Les deux formes coexistent dans le code."""
        return self.NQUBITS

    def is_clifford(self) -> bool:
        return self.IS_CLIFFORD

    def is_pauli(self) -> bool:
        return self.IS_PAULI

    # -- parametres ---------------------------------------------------------

    def params(self) -> tuple:
        """Parametres continus de la porte, dans l'ordre attendu par Qiskit."""
        return ()

    # -- conversions --------------------------------------------------------

    def to_qiskit(self, qubits: list[int], circuit: qk.QuantumCircuit):
        if self.QISKIT_METHOD is None:
            raise NotImplementedError(
                f"{type(self).__name__} doit definir QISKIT_METHOD ou surcharger to_qiskit()"
            )
        getattr(circuit, self.QISKIT_METHOD)(*self.params(), *qubits)

    def unitary_matrix(self) -> np.ndarray:
        """Matrice unitaire, coherente avec `to_qiskit` (convention Qiskit little-endian)."""
        if self.MATRIX is None:
            raise NotImplementedError(
                f"{type(self).__name__}.unitary_matrix() n'est pas implementee"
            )
        # Copie : `MATRIX` est partagee par toutes les instances de la classe.
        return self.MATRIX.copy()

    # -- decomposition ------------------------------------------------------

    def clifford_t_decompose(self, qubits) -> 'OpList':
        return decompose_gate_from_json(self, qubits, CLIFFORD_T_JSON)

    def ibm_decompose(self, qubits) -> 'OpList':
        return decompose_gate_from_json(self, qubits, IBM_JSON)

    def decompose(self, base, qubits) -> 'OpList':
        if base == CLIFFORD_T_GATESET:
            return self.clifford_t_decompose(qubits)
        elif base == IBM_GATESET:
            return self.ibm_decompose(qubits)
        else:
            raise NotImplementedError(f"Base {base} non supportee")


_INV_SQRT2 = 1 / np.sqrt(2)


# ---------------------------------------------------------------------------
# Portes a 1 qubit, sans parametre
# ---------------------------------------------------------------------------

class ID(Gate):
    NQUBITS = 1
    NAME = GEN_NAME = "ID"
    IS_CLIFFORD = True
    QISKIT_METHOD = "id"
    MATRIX = np.eye(2, dtype=complex)


class H(Gate):
    NQUBITS = 1
    NAME = GEN_NAME = "H"
    IS_CLIFFORD = True
    QISKIT_METHOD = "h"
    MATRIX = np.array([[1, 1], [1, -1]], dtype=complex) * _INV_SQRT2


class X(Gate):
    NQUBITS = 1
    NAME = GEN_NAME = "X"
    IS_CLIFFORD = True
    IS_PAULI = True
    QISKIT_METHOD = "x"
    MATRIX = np.array([[0, 1], [1, 0]], dtype=complex)


class Y(Gate):
    NQUBITS = 1
    NAME = GEN_NAME = "Y"
    IS_CLIFFORD = True
    IS_PAULI = True
    QISKIT_METHOD = "y"
    MATRIX = np.array([[0, -1j], [1j, 0]], dtype=complex)


class Z(Gate):
    NQUBITS = 1
    NAME = GEN_NAME = "Z"
    IS_CLIFFORD = True
    IS_PAULI = True
    QISKIT_METHOD = "z"
    MATRIX = np.array([[1, 0], [0, -1]], dtype=complex)


class SX(Gate):
    NQUBITS = 1
    NAME = GEN_NAME = "SX"
    # sqrt(X) normalise le groupe de Pauli (SX X SX+ = X, SX Z SX+ = -Y) : elle
    # est bien de Clifford. Elle appartient a IBM_GATESET, donc tout comptage de
    # non-Clifford sur un circuit transpile IBM en depend.
    IS_CLIFFORD = True
    QISKIT_METHOD = "sx"
    MATRIX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)


class S(Gate):
    NQUBITS = 1
    NAME = GEN_NAME = "S"
    IS_CLIFFORD = True
    QISKIT_METHOD = "s"
    MATRIX = np.array([[1, 0], [0, 1j]], dtype=complex)


class SDG(Gate):
    NQUBITS = 1
    NAME = GEN_NAME = "SDG"
    IS_CLIFFORD = True
    QISKIT_METHOD = "sdg"
    MATRIX = np.array([[1, 0], [0, -1j]], dtype=complex)


class T(Gate):
    NQUBITS = 1
    NAME = GEN_NAME = "T"
    QISKIT_METHOD = "t"
    MATRIX = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)


class TDG(Gate):
    NQUBITS = 1
    NAME = GEN_NAME = "TDG"
    QISKIT_METHOD = "tdg"
    MATRIX = np.array([[1, 0], [0, np.exp(-1j * np.pi / 4)]], dtype=complex)


# ---------------------------------------------------------------------------
# Portes a 1 qubit, parametrees
# ---------------------------------------------------------------------------

class _Rotation(Gate):
    """Rotation d'angle `theta` autour d'un axe. Classe interne, non instanciable."""

    NQUBITS = 1
    GEN_NAME = "Rotation"

    def __init__(self, theta):
        self.theta = theta
        self.NAME = f"{self.GEN_NAME}({theta})"

    def params(self) -> tuple:
        return (self.theta,)


class RZ(_Rotation):
    GEN_NAME = "RZ"
    QISKIT_METHOD = "rz"
    # RZ n'est de Clifford que pour theta multiple de pi/2 : on ne le suppose pas.

    def unitary_matrix(self) -> np.ndarray:
        t = float(self.theta)
        return np.array(
            [[np.exp(-1j * t / 2), 0], [0, np.exp(1j * t / 2)]], dtype=complex
        )

    def ibm_decompose(self, qubits):
        # RZ appartient deja a IBM_GATESET : rien a decomposer.
        from src.core.operation import Op, OpList
        return OpList(max(qubits) + 1, Op(self, qubits[0]))


class RX(_Rotation):
    GEN_NAME = "RX"
    QISKIT_METHOD = "rx"

    def unitary_matrix(self) -> np.ndarray:
        t = float(self.theta)
        c, s = np.cos(t / 2), np.sin(t / 2)
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


class RY(_Rotation):
    GEN_NAME = "RY"
    QISKIT_METHOD = "ry"

    def unitary_matrix(self) -> np.ndarray:
        t = float(self.theta)
        c, s = np.cos(t / 2), np.sin(t / 2)
        return np.array([[c, -s], [s, c]], dtype=complex)


class U(Gate):
    NQUBITS = 1
    GEN_NAME = "U"
    QISKIT_METHOD = "u"

    def __init__(self, theta, phi, lam):
        self.theta = theta
        self.phi = phi
        self.lam = lam
        self.NAME = f"U({self.theta, self.phi, self.lam})"

    def params(self) -> tuple:
        return (self.theta, self.phi, self.lam)

    def unitary_matrix(self) -> np.ndarray:
        t, p, l = self.theta, self.phi, self.lam
        return np.array([
            [np.cos(t / 2), -np.exp(1j * l) * np.sin(t / 2)],
            [np.exp(1j * p) * np.sin(t / 2), np.exp(1j * (p + l)) * np.cos(t / 2)],
        ])


# ---------------------------------------------------------------------------
# Portes a 2 qubits
# ---------------------------------------------------------------------------

class CX(Gate):
    """Le qubit de controle est toujours ecrit en premier."""

    NQUBITS = 2
    NAME = GEN_NAME = "CX"
    IS_CLIFFORD = True
    QISKIT_METHOD = "cx"
    # Convention little-endian (Qiskit) : controle = qubit 0.
    MATRIX = np.array([
        [1, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
    ], dtype=complex)


class CZ(Gate):
    NQUBITS = 2
    NAME = GEN_NAME = "CZ"
    IS_CLIFFORD = True
    QISKIT_METHOD = "cz"
    MATRIX = np.diag([1, 1, 1, -1]).astype(complex)


class SWAP(Gate):
    NQUBITS = 2
    NAME = GEN_NAME = "SWAP"
    IS_CLIFFORD = True
    QISKIT_METHOD = "swap"
    MATRIX = np.array([
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ], dtype=complex)


class Conditional(Gate):
    """Porte `base_gate` munie d'un qubit de controle supplementaire."""

    # Valeur de facade : la vraie est fixee par instance dans __init__.
    NQUBITS = -1
    NAME = GEN_NAME = "Conditional"

    def __init__(self, base_gate: Gate):
        self.base_gate = base_gate
        self.NQUBITS = base_gate.NQUBITS + 1
        self.NAME = f"C{base_gate.NAME}"
        self.GEN_NAME = f"C{base_gate.GEN_NAME}"

    def is_pauli(self) -> bool:
        # Une porte controlee n'est jamais une pure matrice de Pauli.
        return False

    def is_clifford(self) -> bool:
        # C(U) est de Clifford ssi U est de Pauli (CX, CY, CZ).
        return self.base_gate.is_pauli()

    def to_qiskit(self, qubits: list[int], circuit: qk.QuantumCircuit):
        sub_qc = qk.QuantumCircuit(self.base_gate.nbqubits())
        self.base_gate.to_qiskit([0], sub_qc)
        c_gate = sub_qc.data[-1].operation.control(1)
        # Premier qubit = controle, les suivants = cibles.
        circuit.append(c_gate, qubits)

    def unitary_matrix(self) -> np.ndarray:
        U_base = self.base_gate.unitary_matrix()
        N = self.base_gate.nbqubits()
        P0 = np.array([[1, 0], [0, 0]], dtype=complex)
        P1 = np.array([[0, 0], [0, 1]], dtype=complex)
        # Little-endian : le controle est a l'index 0, donc a droite du produit.
        return np.kron(U_base, P1) + np.kron(np.eye(2 ** N, dtype=complex), P0)


# ---------------------------------------------------------------------------
# Portes a 3 qubits et plus
# ---------------------------------------------------------------------------

def _ccx_matrix() -> np.ndarray:
    """Toffoli (convention Qiskit) : echange les etats 011 et 111."""
    m = np.eye(8, dtype=complex)
    m[3, 3] = m[7, 7] = 0
    m[3, 7] = m[7, 3] = 1
    return m


class CCX(Gate):
    """Les deux qubits de controle sont toujours ecrits en premier."""

    NQUBITS = 3
    NAME = GEN_NAME = "CCX"
    IS_CLIFFORD = True
    QISKIT_METHOD = "ccx"
    MATRIX = _ccx_matrix()


GATE_LOOKUP = {
    "ID": ID,
    "H": H,
    "X": X,
    "SX": SX,
    "Y": Y,
    "Z": Z,
    "S": S,
    "SDG": SDG,
    "T": T,
    "TDG": TDG,
    "RZ": RZ,
    "RX": RX,
    "RY": RY,
    "U": U,
    # OpenQASM 2 / Qiskit : u3(theta, phi, lambda) est notre U.
    "U3": U,
    "CX": CX,
    "CZ": CZ,
    "SWAP": SWAP,
    "CCX": CCX,
}
