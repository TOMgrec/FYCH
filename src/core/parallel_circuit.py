from src.core.operation import OpList
from src.core.circuit import Circuit, Op, Gate, SWAP
from src.utils.linked_list import LinkedList, Node
from abc import ABC, abstractmethod
from typing import Iterable, Self, Type, Callable


class ParallelOp:
    """Class to represent a parallel operation on qubits. Used for `ParallelCircuit`."""

    _count = 0

    def __init__(self, gate: Gate) -> None:
        self.gate: Gate = gate
        self.first: bool = False
        self.id:int = ParallelOp._count
        ParallelOp._count += 1
    
    @staticmethod
    def from_gate(gate: Gate) -> list['ParallelOp']:
        if gate.NQUBITS == 1:
            return [ParallelOp(gate)]
        elif gate.NQUBITS == 2:
            p1 = ParallelOp(gate)
            ParallelOp._count -= 1
            p2 = ParallelOp(gate)
            p1.first = True
            p2.first = False
            return [p1, p2]
        else:
            raise ValueError(f"Gate {gate} not supported")
        
    def __repr__(self) -> str:
        return f"[{self.gate} {'X' if self.first else ''} ({self.id})]"


class DummyGate(Gate):
    """
    Class pour un dummy gate
    """


    NQUBITS = 1
    NAME = GEN_NAME = "H"


    def __init__(self):
        pass

    def __str__(self):
        return "[DUMMY]"

    def is_pauli(self):
        raise NotImplementedError("Dummy class")

    def is_clifford(self):
        raise NotImplementedError("Dummy class")

    def nbqubits(self):
        raise NotImplementedError("Dummy class")
    
    def to_qiskit(self, qubits, circuit):
        raise NotImplementedError("Dummy class")
    

class ParallelCircuit:
    """Classe proposant une représentation d'un circuit en séparant les données 
    de chaque qubit sur sa propre liste.



    Attributes:
        qubitCircuits (list[LinkedList[ParallelOp]]): Liste des listes d'instructions pour chaque qubit. 
            Attention les listes de chaque qubit commence par un DummyGate (utile pour l'itérateur).
        nbqubits (int): Nombre de qubits.
    """

    qubitCircuits: list[LinkedList[ParallelOp]]
    nbqubits: int

    def __init__(self, nbQubits:int) -> None:
        self.nbqubits = nbQubits
        self.qubitCircuits = [LinkedList() for _ in range(nbQubits)]
        # Initialiser les listes avec un DummyGate
        for qubit in range(nbQubits):
            self.qubitCircuits[qubit].prepend(*ParallelOp.from_gate(DummyGate()))

    def add_op(self, op: Op):
        for node, qubit in zip(ParallelOp.from_gate(op.gate), op.qubits):
            self.qubitCircuits[qubit].append(node)


    @staticmethod
    def from_oplist(oplist: OpList) -> 'ParallelCircuit':
        p_circ = ParallelCircuit(oplist.nbqubits)
        for op in oplist:
            p_circ.add_op(op)
        return p_circ
    
    def to_oplist(self) -> OpList:
        class Converter(LayerOrderer):
            oplist: OpList = None

            def link(self, iter_parallel: IterParallel) -> None:
                super().link(iter_parallel)
                self.oplist = OpList(iter_parallel.nbqubits)

            def choose_next(self, possible_gates: list[Op]) -> Op:
                return possible_gates[0]
            
            def update_forward(self, op: Op):
                self.oplist.append(op)
        
        conv = Converter()
        copy_it = IterParallel(self, conv)
        while copy_it.get_next():
            pass
        return conv.oplist
    
    def true_swap(self, pos1: Node['ParallelOp'], pos2: Node['ParallelOp']) -> tuple[Node['ParallelOp'], Node['ParallelOp']]:
        p_ops = ParallelOp.from_gate(SWAP())
        new_node1, new_node2 = Node(p_ops[0]), Node(p_ops[1])
        save_node1, save_node2 = pos1.next, pos2.next

        pos1.next, pos2.next = new_node1, new_node2
        new_node1.next, new_node2.next = save_node2, save_node1
        return new_node1, new_node2

    def copy(self) -> 'ParallelCircuit':
        return ParallelCircuit.from_oplist(self.to_oplist())


class LayerOrderer(ABC):

    ref_iter: 'IterParallel'

    def __init__(self) -> None:
        pass

    def link(self, iter_parallel: 'IterParallel') -> None:
        """Lie l'objet à son itérateur.

        Args:
            iter_parallel (IterParallel): L'itérateur auquel lié.
        """
        self.ref_iter = iter_parallel

    def data(self, q: int) -> dict:
        """Retourne la donnée associée à un qubit.

        Args:
            q (int): Le numéro du qubit.

        Returns:
            dict[str, Any]: La donnée associée au qubit.
        """
        return self.ref_iter.qubit_datas[q]

    def copy(self) -> Self:
        other = type(self)()
        other.link(self.ref_iter)
        return other

    @abstractmethod
    def update_forward(self, op: Op) -> None:
        pass

    @abstractmethod
    def choose_next(self, possible_gates: list[Op]) -> Op:
        pass


class IterParallel:
    """Iterateur sur la classe `ParallelCircuit`.

    Attributes:
        nbqubits (int): Le nombre de qubits du circuit.
        ref_pcirc (ParallelCircuit): Le circuit parallèle sur lequel on itère.
        head_iter (list[Node['ParallelOp']]): L'itérateur sur les opérations du circuit.
        qubitDatas (list[dict]): Les données des qubits.
    """

    nbqubits: int
    ref_pcirc: ParallelCircuit
    head_iter: list[Node[ParallelOp]]
    qubit_datas: list[dict]
    layer_orderer: LayerOrderer

    only2q: bool


    def __init__(self, pcirc: ParallelCircuit, layer_orderer: LayerOrderer | Type[LayerOrderer], only2q: bool = True) -> None:
        self.nbqubits = pcirc.nbqubits
        self.ref_pcirc = pcirc
        self.head_iter = [oplist.head for oplist in pcirc.qubitCircuits]
        self.qubit_datas = [{} for _ in range(self.nbqubits)]
        if isinstance(layer_orderer, type):
            layer_orderer = layer_orderer()
        self.layer_orderer = layer_orderer
        self.layer_orderer.link(self)
        self.only2q = only2q

    def set_layer_orderer(self, layer_orderer: LayerOrderer | Type[LayerOrderer]) -> None:
        if isinstance(layer_orderer, type):
            layer_orderer = layer_orderer()
        self.layer_orderer = layer_orderer
        self.layer_orderer.link(self)

    def copy(self) -> Self:
        """Copie l'itérateur."""
        other = type(self)(self.ref_pcirc, self.layer_orderer.copy())
        other.head_iter = self.head_iter.copy()
        other.qubit_datas = self.qubit_datas.copy()
        other.only2q = self.only2q
        return other

    def get_layer(self) -> list[Op]:
        """Renvoie la liste des opérations réalisables au niveau de l'itérateur."""
        if self.only2q:
            return self.explore_for_2q()
        return self._calc_layer()

    def explore_for_2q(self, to_explore: Iterable[int]|None = None) -> list[Op]:
        """Explore le circuit parallélisé jusqu'à ce qu'il n'y est plus que des portes à 2 qubits devant.

        Returns:
            list[Op]: Les portes à deux qubits pouvant être éxécutés.
        """
        if not to_explore:
            to_explore = range(self.nbqubits)
        to_explore = set(to_explore)

        w_qubit = 0
        while w_qubit<self.nbqubits:
            # Qubit ignoré OU Fin des opérations sur le qubit OU Porte à 2 qubits
            if not w_qubit in to_explore or not self.head_iter[w_qubit].next or self._get_pop(w_qubit).gate.NQUBITS == 2: 
                w_qubit += 1
            # Traite la porte à un qubit
            else:
                self.forward(Op(self._get_pop(w_qubit).gate, w_qubit))

        return self._calc_layer()
    
    def forward(self, op: Op):
        """Avance la tête de lecture et met à jour le circuit parallélisé.
        
        Args:
            op (Op): L'opération où l'on avance la tête de lecture.
        """
        qubit1 = op.qubits[0]

        # Avance la tête de lecture
        if len(op.qubits) == 1:
            assert self._get_pop(qubit1).gate.NQUBITS == 1

            self.head_iter[qubit1] = self.head_iter[qubit1].next

        else:
            qubit2 = op.qubits[1]

            assert self._get_pop(qubit1).gate.NQUBITS == 2
            assert self._get_pop(qubit1).id == self._get_pop(qubit2).id

            self.head_iter[qubit1] = self.head_iter[qubit1].next
            self.head_iter[qubit2] = self.head_iter[qubit2].next

        # Met à jour les dictionnaires
        self.layer_orderer.update_forward(op)

    
    def get_next(self) -> Op | None:
        """Donne la prochaîne opération de l'itérateur.

        Returns:
            next_op(Op | None): La prochaîne opération. Vaut None si il n'y en a plus.
        """
        if self.only2q:
            pos_gates = self.explore_for_2q()
        else:
            pos_gates = self.get_layer()
        
        if len(pos_gates) == 0: # Fin du circuit
            return None
        
        # Choisit une des portes a 2 qubits
        choosed_op = self.layer_orderer.choose_next(pos_gates)

        # Avance la tête de lecture
        self.forward(choosed_op)

        return choosed_op
    
    def get_next_k(self, k:int) -> list[Op]:
        """Donne les prochaines opérations de l'itérateur.

        Args:
            k (int): Le nombre de prochaines opérations à obtenir.

        Returns:
            liste(list[Op]): Les prochaines opérations.
        """
        res = []
        for i in range(k):
            res.append(self.get_next())
        return res
    
    def _get_pop(self, q: int) -> ParallelOp:
        """Renvoie l'opération sur le qubit au nieveau de l'itérateur."""
        return self.head_iter[q].next.value

    def _calc_layer(self) -> list[Op]:
        pos_ops: list[Op] = []
        next_head_iter = [(q,node.next) for q,node in enumerate(self.head_iter) if node.next]
        found_ids = {}
        for q, node in next_head_iter:
            if node.value.gate.NQUBITS == 1:
                pos_ops.append(Op(node.value.gate, q))
            else:
                nghb_id = found_ids.get(node.value.id, None)
                if nghb_id is not None:
                    if node.value.first:
                        pos_ops.append(Op(node.value.gate, q, nghb_id))
                    else:
                        pos_ops.append(Op(node.value.gate, nghb_id, q))
                else:
                    found_ids[node.value.id] = q
        return pos_ops




def valid_parallel_conv(circuit: Circuit) -> bool:
    from qiskit.quantum_info import Operator
    cq1 = circuit.to_qiskit()
    print(cq1)
    try:
        pcirc = ParallelCircuit.from_oplist(circuit.get_ops())
    except ValueError as e:
        print(e.args[0])
        print("Ignore : porte à 3 qubits")
        return True
    c2 = Circuit(circuit.nbqubits, circuit.topo)
    c2.ops = pcirc.to_oplist()
    cq2 = c2.to_qiskit()
    op1 = Operator(cq1)
    op2 = Operator(cq2)
    return op1.equiv(op2)