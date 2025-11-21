from abc import ABC, abstractmethod
from LinkedList import LinkedList
import os
import json
base_path = "D:/Polytechnique/2A/PSC/codes/Codes transpilateur/base CX T H"
import sympy

# bonjour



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
    def decompose1(self, data, qubits):
        pass
    
    @abstractmethod
    def decompose2(self, data, qubits):
        pass

    def decompose(self, base, qubits):
        if base == ["CX", "H", "T"]:
            with open("CX T H.json", "r", encoding="utf-8") as f:
                data = json.load(f)
            return self.decompose1(data, qubits)
        elif base == ["RZ", "SX", "CX"]:
            with open("IBM.json", "r", encoding="utf-8") as f:
                data = json.load(f)
            return self.decompose2(data, qubits)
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
    
    def decompose1(self, data, qubits):
        pass
    
    def decompose2(self, data, qubits):
        q = qubits[0]
        from Operation import Op
        op_list = LinkedList()
        gates = data[self.NAME]
        for elt in gates:
            gate = gate_lookup.get(elt)
            op_list.append(Op(gate, q))
        return op_list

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
    
    def decompose1(self, data, qubits):
        q = qubits[0]
        from Operation import Op
        op_list = LinkedList()
        gates = data[self.NAME]
        for elt in gates:
            gate = gate_lookup.get(elt)
            op_list.append(Op(gate, q))
        return op_list
    
    def decompose2(self, data, qubits):
        q = qubits[0]
        from Operation import Op
        op_list = LinkedList()
        gates = data[self.NAME]
        for elt in gates:
            gate = gate_lookup.get(elt)
            op_list.append(Op(gate, q))
        return op_list
    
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
    
    def decompose1(self, data, qubits):
        q = qubits[0]
        from Operation import Op
        op_list = LinkedList()
        gates = data[self.NAME]
        for elt in gates:
            gate = gate_lookup.get(elt)
            op_list.append(Op(gate, q))
        return op_list
    
    def decompose2(self, data, qubits):
        pass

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

    def decompose1(self, data, qubits):
        q = qubits[0]
        from Operation import Op
        op_list = LinkedList()
        gates = data[self.NAME]
        for elt in gates:
            gate = gate_lookup.get(elt)
            op_list.append(Op(gate, q))
        return op_list

    def decompose2(self, data, qubits):
        q = qubits[0]
        from Operation import Op
        op_list = LinkedList()
        gates = data[self.NAME]
        for elt in gates:
            if elt[:2] == "RZ":
                elt = elt.split('(')
                gate = RZ(sympy.sympify(elt[-1][:-1]))
            else:
                gate = gate_lookup.get(elt)
            op_list.append(Op(gate, q))
        return op_list
        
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

    def decompose1(self, data, qubits):
        q = qubits[0]
        from Operation import Op
        op_list = LinkedList()
        gates = data[self.NAME]
        for elt in gates:
            gate = gate_lookup.get(elt)
            op_list.append(Op(gate, q))
        return op_list
    
    def decompose2(self, data, qubits):
        q = qubits[0]
        from Operation import Op
        op_list = LinkedList()
        gates = data[self.NAME]
        for elt in gates:
            if elt[:2] == "RZ":
                elt = elt.split('(')
                gate = RZ(sympy.sympify(elt[-1][:-1]))
            else:
                gate = gate_lookup.get(elt)
            op_list.append(Op(gate, q))
        return op_list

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

    def decompose1(self, data, qubits):
        pass
    
    def decompose2(self, data, qubits):
        q = qubits[0]
        from Operation import Op
        op_list = LinkedList()
        gates = data[self.NAME]
        for elt in gates:
            if elt[:2] == "RZ":
                elt = elt.split('(')
                gate = RZ(sympy.sympify(elt[-1][:-1]))
            else:
                gate = gate_lookup.get(elt)
            op_list.append(Op(gate, q))
        return op_list
    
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

    def decompose1(self, data, qubits):
        q = qubits[0]
        from Operation import Op
        op_list = LinkedList()
        gates = data[self.NAME]
        for elt in gates:
            gate = gate_lookup.get(elt)
            op_list.append(Op(gate, q))
        return op_list
    
    def decompose2(self, data, qubits):
        q = qubits[0]
        from Operation import Op
        op_list = LinkedList()
        gates = data[self.NAME]
        for elt in gates:
            if elt[:2] == "RZ":
                elt = elt.split('(')
                gate = RZ(sympy.sympify(elt[-1][:-1]))
            else:
                gate = gate_lookup.get(elt)
            op_list.append(Op(gate, q))
        return op_list
    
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

    def decompose1(self, data, qubits):
        raise Exception("Impossible to use RZ with base [CX, T, H]")
    
    def decompose2(self, data, qubits):
        q = qubits[0]
        from Operation import Op
        op_list = LinkedList()
        if self.NAME[:2] != "RZ":
            gates = data[self.NAME]
        else:
            gates = data[self.GEN_NAME]
        for elt in gates:
            gate = gate_lookup.get(elt)
            op_list.append(Op(gate, q))
        return op_list


# Portes à 2 qubits

class CX(Gate):
    """ Important : le qubit de contrôle est toujours écrit en 1er """
    NQUBITS = 2
    NAME = GEN_NAM = "CX"

    def __init__(self):
        pass

    def __str__(self):
        return(self.NAME)

    def isPauli(self):
        return 0

    def nbqubits(self):
        return self.NQUBITS
    
    def decompose1(self, data, qubits):
        pass
    
    def decompose2(self, data, qubits):
        pass
    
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

    def decompose1(self, data, qubits):
        c, t = qubits
        from Operation import Op
        op_list = LinkedList()
        gates = data[self.NAME]
        for elt in gates:
            gate = gate_lookup.get(elt)
            if elt[0] == "!":
                op_list.append(Op(gate), t, c)
            else:
                op_list.append(Op(gate), c, t)
        return op_list
        pass
    
    def decompose2(self, data, qubits):
        pass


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
    
    def decompose1(self, data, qubits):
        pass
    
    def decompose2(self, data, qubits):
        pass



gate_lookup = {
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