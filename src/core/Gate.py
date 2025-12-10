from abc import ABC, abstractmethod
from src.utils.linked_list import LinkedList
import qiskit as qk
import json


CLIFFORD_T_GATESET = ["H", "S", "Sdg", "T", "Tdg", "CX"]
IBM_GATESET = ["RZ", "SX", "CX"]

with open("resource/gateset/clifford_t.json") as f:
    CLIFFORD_T_JSON = json.load(f)

with open("resource/gateset/ibm.json") as f:
    IBM_JSON = json.load(f)


def decompose_gate_from_json(gate, qubits:list[int], base_data:dict) -> 'OpList':
    from src.core.Operation import Op, OpList
    gate_data = base_data["conversion"].get(gate.GEN_NAME)
    
    if gate_data is None:
        raise ValueError(f"Gate {gate.GEN_NAME} non trouvée dans la base {base_data}")
    
    op_list = OpList(max(qubits)+1)
    for step in gate_data["decomposition"]:
        step_gate_name = step["gate"]
        step_qubits = [qubits[i] for i in step["qubits"]]
        step_params = step["params"]
        step_gate_class = GATE_LOOKUP.get(step_gate_name)
        if step_gate_class is None:
            raise ValueError(f"Gate {step_gate_name} non reconnue")
        op_list.append(Op(step_gate_class(*step_params), *step_qubits))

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
    def isPauli(self):
        pass

    @abstractmethod
    def nbqubits(self):
        pass

    @abstractmethod
    def toQiskit(self, qubits:list[int], circuit:qk.QuantumCircuit):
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


## Différentes portes quantiques

# Portes à 1 qubit

class H(Gate):

    NQUBITS = 1
    NAME = GEN_NAME = "H"


    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def isPauli(self):
        return 1

    def nbqubits(self):
        return self.NQUBITS
    
    def toQiskit(self, qubits, circuit):
        circuit.h(qubits[0])
    

class X(Gate):

    NQUBITS = 1
    NAME = GEN_NAME = "X"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def isPauli(self):
        return 1

    def nbqubits(self):
        return self.NQUBITS

    def toQiskit(self, qubits, circuit):
        circuit.x(qubits[0])
    
    
class SX(Gate):

    NQUBITS = 1
    NAME = GEN_NAME = "SX"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def isPauli(self):
        return 1

    def nbqubits(self):
        return self.NQUBITS
    
    def toQiskit(self, qubits, circuit):
        circuit.sx(qubits[0])

class Y(Gate):

    NQUBITS = 1
    NAME = GEN_NAME = "Y"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def isPauli(self):
        return 1

    def nbqubits(self):
        return self.NQUBITS

    def toQiskit(self, qubits, circuit):
        circuit.y(qubits[0])


class Z(Gate):

    NQUBITS = 1
    NAME = GEN_NAME = "Z"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def isPauli(self):
        return 1

    def nbqubits(self):
        return self.NQUBITS

    def toQiskit(self, qubits, circuit):
        circuit.z(qubits[0])


class T(Gate):

    NQUBITS = 1
    NAME = GEN_NAME = "T"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def isPauli(self):
        return 1

    def nbqubits(self):
        return self.NQUBITS

    def toQiskit(self, qubits, circuit):
        circuit.t(qubits[0])


class S(Gate):

    NQUBITS = 1
    NAME = GEN_NAME = "S"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def isPauli(self):
        return 1

    def nbqubits(self):
        return self.NQUBITS

    def toQiskit(self, qubits, circuit):
        circuit.s(qubits[0])
    

class RZ(Gate):
    
    NQUBITS = 1
    GEN_NAME = "RZ"

    def __init__(self, theta):
        self.theta = theta
        self.NAME = f"RZ({self.theta})"

    def __str__(self):
        return(self.NAME)

    def isPauli(self):
        return 1

    def nbqubits(self):
        return self.NQUBITS
    
    def toQiskit(self, qubits, circuit):
        circuit.rz(self.theta, qubits[0])
    
    def ibm_decompose(self, qubits):
        from src.core.Operation import Op, OpList
        return OpList(max(qubits)+1, Op(self, qubits[0]))



# Portes à 2 qubits

class CX(Gate):
    """ Important : le qubit de contrôle est toujours écrit en 1er """
    NQUBITS = 2
    NAME = GEN_NAME = "CX"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def isPauli(self):
        return 0

    def nbqubits(self):
        return self.NQUBITS
    
    def toQiskit(self, qubits, circuit):
        circuit.cx(qubits[0], qubits[1])
    
    
class SWAP(Gate):
    NQUBITS = 2
    NAME = GEN_NAME = "SWAP"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def isPauli(self):
        return 0

    def nbqubits(self):
        return self.NQUBITS

    def toQiskit(self, qubits, circuit):
        circuit.swap(qubits[0], qubits[1])



# Portes à n>=3 qubits

class CCX(Gate):

    """ Important : les qubits de contrôle sont toujours écrits en 1er et 2e """
    NQUBITS = 3
    NAME = GEN_NAME = "CCX"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def isPauli(self):
        return 0

    def nbqubits(self):
        return self.NQUBITS
    
    def toQiskit(self, qubits, circuit):
        circuit.ccx(qubits[0], qubits[1], qubits[2])
    


GATE_LOOKUP = {
    "H": H,
    "X" : X,
    "SX" : SX,
    "Y": Y,
    "Z": Z,
    "T": T,
    "CX": CX,
    "RZ": RZ,
    "SWAP": SWAP,
    "CCX" : CCX
}