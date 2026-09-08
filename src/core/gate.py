from abc import ABC, abstractmethod
from pathlib import Path
from src.utils.linked_list import LinkedList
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

    NQUBITS = 0
    NAME = GEN_NAME = "Gate"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Vérifie si la sous-classe a défini NQUBITS
        if not hasattr(cls, "NQUBITS") or cls.NQUBITS is None:
            raise NotImplementedError(
                f"La sous-classe {cls.__name__} doit définir la variable de classe NQUBITS"
            )
        if not hasattr(cls, "NAME") or cls.NAME is None:
            raise NotImplementedError(
                f"La sous-classe {cls.__name__} doit définir la variable de classe NAME"
            )
        if not hasattr(cls, "GEN_NAME") or cls.NAME is None:
            raise NotImplementedError(
                f"La sous-classe {cls.__name__} doit définir la variable de classe GEN_NAME"
            )


    def __init__(self):
        pass

    @abstractmethod
    def __str__(self):
        pass
        
    @abstractmethod
    def is_pauli(self):
        pass

    @abstractmethod
    def is_clifford(self):
        pass

    @abstractmethod
    def nbqubits(self):
        pass

    @abstractmethod
    def to_qiskit(self, qubits:list[int], circuit:qk.QuantumCircuit):
        pass
    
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
            raise NotImplementedError(f"Base {base} non supportée")

    def unitary_matrix(self) -> np.ndarray:
        """Matrice unitaire de la porte, cohérente avec ``to_qiskit`` (convention Qiskit)."""
        raise NotImplementedError(
            f"{type(self).__name__}.unitary_matrix() n'est pas implémentée"
        )


## Différentes portes quantiques

# Portes à 1 qubit

class ID(Gate):
    NQUBITS = 1
    NAME = GEN_NAME = "ID"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def is_pauli(self):
        return False

    def is_clifford(self):
        return True

    def nbqubits(self):
        return self.NQUBITS
    
    def to_qiskit(self, qubits, circuit):
        circuit.id(qubits[0])

    def unitary_matrix(self) -> np.ndarray:
        return np.array([[1, 0], [0, 1]], dtype=complex)


class H(Gate):

    NQUBITS = 1
    NAME = GEN_NAME = "H"


    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def is_pauli(self):
        return False

    def is_clifford(self):
        return True

    def nbqubits(self):
        return self.NQUBITS
    
    def to_qiskit(self, qubits, circuit):
        circuit.h(qubits[0])

    def unitary_matrix(self) -> np.ndarray:
        s2 = np.sqrt(2)
        return np.array([[1, 1], [1, -1]], dtype=complex) / s2


class X(Gate):

    NQUBITS = 1
    NAME = GEN_NAME = "X"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def is_clifford(self):
        return True

    def is_pauli(self):
        return True

    def nbqubits(self):
        return self.NQUBITS

    def to_qiskit(self, qubits, circuit):
        circuit.x(qubits[0])

    def unitary_matrix(self) -> np.ndarray:
        return np.array([[0, 1], [1, 0]], dtype=complex)


class SX(Gate):

    NQUBITS = 1
    NAME = GEN_NAME = "SX"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def is_clifford(self):
        # sqrt(X) est bien une porte de Clifford (elle normalise le groupe de Pauli :
        # SX X SX+ = X, SX Z SX+ = -Y). Elle appartient a IBM_GATESET, donc tout
        # comptage de non-Clifford sur un circuit transpile IBM en depend.
        return True

    def is_pauli(self):
        return False

    def nbqubits(self):
        return self.NQUBITS
    
    def to_qiskit(self, qubits, circuit):
        circuit.sx(qubits[0])

    def unitary_matrix(self):
        return 0.5 * np.array([
            [1+1j, 1-1j],
            [1-1j, 1+1j]
        ], dtype=complex)


class Y(Gate):

    NQUBITS = 1
    NAME = GEN_NAME = "Y"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def is_clifford(self):
        return True

    def is_pauli(self):
        return True

    def nbqubits(self):
        return self.NQUBITS

    def to_qiskit(self, qubits, circuit):
        circuit.y(qubits[0])

    def unitary_matrix(self) -> np.ndarray:
        return np.array([[0, -1j], [1j, 0]], dtype=complex)


class Z(Gate):

    NQUBITS = 1
    NAME = GEN_NAME = "Z"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def is_clifford(self):
        return True

    def is_pauli(self):
        return True

    def nbqubits(self):
        return self.NQUBITS

    def to_qiskit(self, qubits, circuit):
        circuit.z(qubits[0])

    def unitary_matrix(self) -> np.ndarray:
        return np.array([[1, 0], [0, -1]], dtype=complex)


class T(Gate):

    NQUBITS = 1
    NAME = GEN_NAME = "T"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def is_clifford(self):
        return False

    def is_pauli(self):
        return False

    def nbqubits(self):
        return self.NQUBITS

    def to_qiskit(self, qubits, circuit):
        circuit.t(qubits[0])

    def unitary_matrix(self) -> np.ndarray:
        return np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)


class TDG(Gate):
    NQUBITS = 1
    NAME = GEN_NAME = "TDG"

    def __init__(self):
        pass
    
    def __str__(self):
        return(self.NAME)

    def is_clifford(self):
        return False

    def is_pauli(self):
        return False

    def nbqubits(self):
        return self.NQUBITS

    def to_qiskit(self, qubits, circuit):
        circuit.tdg(qubits[0])

    def unitary_matrix(self) -> np.ndarray:
        return np.array([[1, 0], [0, np.exp(-1j * np.pi / 4)]], dtype=complex)


class S(Gate):

    NQUBITS = 1
    NAME = GEN_NAME = "S"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def is_clifford(self):
        return True

    def is_pauli(self):
        return False

    def nbqubits(self):
        return self.NQUBITS

    def to_qiskit(self, qubits, circuit):
        circuit.s(qubits[0])

    def unitary_matrix(self) -> np.ndarray:
        return np.array([[1, 0], [0, 1j]], dtype=complex)


class SDG(Gate):
    NQUBITS = 1
    NAME = GEN_NAME = "SDG"

    def __init__(self):
        pass
    
    def __str__(self):
        return(self.NAME)

    def is_clifford(self):
        return True

    def is_pauli(self):
        return False

    def nbqubits(self):
        return self.NQUBITS

    def to_qiskit(self, qubits, circuit):
        circuit.sdg(qubits[0])

    def unitary_matrix(self) -> np.ndarray:
        return np.array([[1, 0], [0, -1j]], dtype=complex)

class RZ(Gate):
    
    NQUBITS = 1
    GEN_NAME = "RZ"

    def __init__(self, theta):
        self.theta = theta
        self.NAME = f"RZ({self.theta})"

    def __str__(self):
        return(self.NAME)

    def is_clifford(self):
        return False        # RZ n'est une Clifford que pour theta multiple de pi/2

    def is_pauli(self):
        return False

    def nbqubits(self):
        return self.NQUBITS
    
    def to_qiskit(self, qubits, circuit):
        circuit.rz(self.theta, qubits[0])

    def unitary_matrix(self) -> np.ndarray:
        t = float(self.theta)
        return np.array(
            [[np.exp(-1j * t / 2), 0], [0, np.exp(1j * t / 2)]], dtype=complex
        )

    def ibm_decompose(self, qubits):
        from src.core.operation import Op, OpList
        return OpList(max(qubits)+1, Op(self, qubits[0]))


class RX(Gate):

    NQUBITS = 1
    GEN_NAME = "RX"

    def __init__(self, theta):
        self.theta = theta
        self.NAME = f"RX({self.theta})"

    def __str__(self):
        return self.NAME

    def is_clifford(self):
        return False

    def is_pauli(self):
        return False

    def nbqubits(self):
        return self.NQUBITS

    def to_qiskit(self, qubits, circuit):
        circuit.rx(self.theta, qubits[0])

    def unitary_matrix(self) -> np.ndarray:
        t = float(self.theta)
        c, s = np.cos(t / 2), np.sin(t / 2)
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

    def ibm_decompose(self, qubits):
        from src.core.operation import Op, OpList
        return decompose_gate_from_json(self, qubits, IBM_JSON)


class RY(Gate):

    NQUBITS = 1
    GEN_NAME = "RY"

    def __init__(self, theta):
        self.theta = theta
        self.NAME = f"RY({self.theta})"

    def __str__(self):
        return self.NAME

    def is_clifford(self):
        return False

    def is_pauli(self):
        return False

    def nbqubits(self):
        return self.NQUBITS

    def to_qiskit(self, qubits, circuit):
        circuit.ry(self.theta, qubits[0])

    def unitary_matrix(self) -> np.ndarray:
        t = float(self.theta)
        c, s = np.cos(t / 2), np.sin(t / 2)
        return np.array([[c, -s], [s, c]], dtype=complex)

    def ibm_decompose(self, qubits):
        from src.core.operation import Op, OpList
        return decompose_gate_from_json(self, qubits, IBM_JSON)


class U(Gate):
    
    NQUBITS = 1
    GEN_NAME = "U"

    def __init__(self, theta, phi, lam):
        self.theta = theta
        self.phi = phi
        self.lam = lam
        self.NAME = f"U({self.theta, self.phi, self.lam})"

    def __str__(self):
        return(self.NAME)

    def is_clifford(self):
        return False        # sauf pour des angles particuliers

    def is_pauli(self):
        return False

    def nbqubits(self):
        return self.NQUBITS
    
    def to_qiskit(self, qubits, circuit):
        circuit.u(self.theta, self.phi, self.lam, qubits[0])

    def matrix(self):
        t, p, l = self.theta, self.phi, self.lam
        return np.array([
            [np.cos(t/2), -np.exp(1j*l)*np.sin(t/2)],
            [np.exp(1j*p)*np.sin(t/2), np.exp(1j*(p+l))*np.cos(t/2)]
        ])

    def unitary_matrix(self) -> np.ndarray:
        return self.matrix()


# Portes à 2 qubits

class CX(Gate):
    """ Important : le qubit de contrôle est toujours écrit en 1er """
    NQUBITS = 2
    NAME = GEN_NAME = "CX"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def is_clifford(self):
        return True

    def is_pauli(self):
        return False

    def nbqubits(self):
        return self.NQUBITS
    
    def to_qiskit(self, qubits, circuit):
        circuit.cx(qubits[0], qubits[1])

    def unitary_matrix(self) -> np.ndarray:
        # Matrice CX(control=0, target=1) en convention Little-Endian (Qiskit) !!!
        return np.array([
            [1, 0, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 0],
            [0, 1, 0, 0]
        ], dtype=complex)


class CZ(Gate):
    NQUBITS = 2
    NAME = GEN_NAME = "CZ"

    def __init__(self):
        pass
    
    def __str__(self):
        return(self.NAME)

    def is_clifford(self):
        return True

    def is_pauli(self):
        return False

    def nbqubits(self):
        return self.NQUBITS

    def to_qiskit(self, qubits, circuit):
        circuit.cz(qubits[0], qubits[1])

    def unitary_matrix(self) -> np.ndarray:
        # Matrice CZ(control=0, target=1) en convention Little-Endian (Qiskit) !!!
        return np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, -1]
        ], dtype=complex)


class SWAP(Gate):
    NQUBITS = 2
    NAME = GEN_NAME = "SWAP"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def is_clifford(self):
        return True

    def is_pauli(self):
        return False

    def nbqubits(self):
        return self.NQUBITS

    def to_qiskit(self, qubits, circuit):
        circuit.swap(qubits[0], qubits[1])

    def unitary_matrix(self) -> np.ndarray:
        # Base computational order: |00>, |01>, |10>, |11>
        return np.array(
            [
                [1, 0, 0, 0],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 1],
            ],
            dtype=complex,
        )


class Conditional(Gate):
    # Valeur par défaut pour satisfaire la vérification de la métaclasse Gate.__init_subclass__
    # La vraie valeur sera définie dans l'instance
    NQUBITS = -1
    NAME = GEN_NAME = "Conditional"

    def __init__(self, base_gate: Gate):
        self.base_gate = base_gate
        self.NQUBITS = base_gate.NQUBITS + 1
        self.NAME = f"C{self.base_gate.NAME}"
        self.GEN_NAME = f"C{self.base_gate.GEN_NAME}"

    def __str__(self):
        return self.NAME

    def is_pauli(self):
        # Une porte contrôlée n'est jamais une pure matrice de Pauli
        return False

    def is_clifford(self):
        # Dans le formalisme stabilisateur, une porte C(U) est de Clifford
        # si et seulement si U est une porte de Pauli (ex: CX, CY, CZ).
        return self.base_gate.is_pauli()

    def nbqubits(self):
        return self.NQUBITS

    def to_qiskit(self, qubits: list[int], circuit: qk.QuantumCircuit):
        # On crée un sous-circuit contenant uniquement la porte de base
        sub_qc = qk.QuantumCircuit(self.base_gate.nbqubits())
        self.base_gate.to_qiskit([0], sub_qc)

        # On le convertit en gate et on ajoute 1 qubit de contrôle
        c_gate = sub_qc.data[-1].operation.control(1)

        # Le premier qubit de la liste 'qubits' est le contrôle, les suivants sont les cibles
        circuit.append(c_gate, qubits)

    def unitary_matrix(self) -> np.ndarray:
        U = self.base_gate.unitary_matrix()
        N = self.base_gate.nbqubits()

        # Projecteurs sur le qubit de contrôle (0 ou 1)
        P0 = np.array([[1, 0], [0, 0]], dtype=complex)
        P1 = np.array([[0, 0], [0, 1]], dtype=complex)

        # Matrice identité pour les qubits cibles
        I_N = np.eye(2 ** N, dtype=complex)

        # Convention Qiskit (Little-Endian) : le qubit de contrôle est à l'index 0 (à droite dans le produit tensoriel).
        # U_c = (U ⊗ |1><1|) + (I_N ⊗ |0><0|)
        return np.kron(U, P1) + np.kron(I_N, P0)


# Portes à n>=3 qubits

class CCX(Gate):

    """ Important : les qubits de contrôle sont toujours écrits en 1er et 2e """
    NQUBITS = 3
    NAME = GEN_NAME = "CCX"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def is_clifford(self):
        return True

    def is_pauli(self):
        return False

    def nbqubits(self):
        return self.NQUBITS
    
    def to_qiskit(self, qubits, circuit):
        circuit.ccx(qubits[0], qubits[1], qubits[2])

    def unitary_matrix(self) -> np.ndarray:
        # Matrice Toffoli (CCX) Convention Qiskit : ctrl=0, ctrl=1, target=2
        # On permute les lignes/colonnes 3 (011) et 7 (111)
        res = np.eye(8, dtype=complex)
        res[3, 3] = 0
        res[7, 7] = 0
        res[3, 7] = 1
        res[7, 3] = 1
        return res


GATE_LOOKUP = {
    "ID": ID,
    "H": H,
    "X" : X,
    "SX" : SX,
    "Y": Y,
    "Z": Z,
    "S": S,
    "T": T,
    "TDG": TDG,
    "RZ": RZ,
    "RX": RX,
    "RY": RY,
    "U" : U,
    # QASM OpenQASM 2 / Qiskit : u3(theta, phi, lambda) ≡ U (même convention que circuit.u)
    "U3": U,
    "CX": CX,
    "SWAP": SWAP,
    "CCX" : CCX,
    "SDG": SDG,
    "CZ": CZ,
}