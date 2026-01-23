from src.core.parallel_circuit import ParallelCircuit, ParallelOp
from src.core.gate import SX
from src.core.circuit import Circuit, Op
from src.utils.linked_list import Node
from src.utils.mapping import Mapping
from abc import ABC, abstractmethod
from typing import Self, Type, Callable
import networkx as nx


class Q2Searcher(ABC):

    nbqubits: int
    ref_pcirc: ParallelCircuit
    head_iter: list[Node[ParallelOp]]
    qubitDatas: list[dict]

    @staticmethod
    def configure_for_search(pcirc: ParallelCircuit) -> None:
        for oplist in pcirc.qubitCircuits:
            oplist.prepend(ParallelOp(SX()))

    @staticmethod
    def reset_after_search(pcirc: ParallelCircuit) -> None:
        for oplist in pcirc.qubitCircuits:
            oplist.pop_front()

    def __init__(self, pcirc: ParallelCircuit) -> None:
        self.nbqubits = pcirc.nbqubits
        self.ref_pcirc = pcirc
        self.head_iter = [oplist.head for oplist in pcirc.qubitCircuits]
        self.qubitDatas = [{} for _ in range(self.nbqubits)]

    def copy(self) -> Self:
        other = type(self)(self.ref_pcirc)
        other.head_iter = self.head_iter.copy()
        other.qubitDatas = self.qubitDatas.copy()
        return other
    
    def explore_for_2q(self) -> list[tuple[int,int]]:
        """Explore le circuit parallélisé jusqu'à ce qu'il n'y est plus que des portes à 2 qubits devant.

        Returns:
            list[tuple[int,int]]: Les portes à deux qubits pouvant être éxécutés.
        """
        w_qubit = 0
        while w_qubit<self.nbqubits:
            # Fin des opérations sur le qubit OU Porte à 2 qubits
            if not self.head_iter[w_qubit].next or self.head_iter[w_qubit].next.value.q2node: 
                w_qubit += 1
            # Traite la porte à un qubit
            else:
                self.update_forward(Op(self.head_iter[w_qubit].next.value.gate, w_qubit))
                self.head_iter[w_qubit] = self.head_iter[w_qubit].next

        pos_gates: list[tuple[int,int]] = []
        next_head_iter = [node.next for node in self.head_iter]
        for q1, q1node in enumerate(next_head_iter):
            if q1node and q1node.value.first:
                try:
                    q2 = next_head_iter.index(q1node.value.q2node)
                    pos_gates.append((q1,q2))
                except ValueError:
                    pass
        return pos_gates
    
    def forward_2q(self, qubit1: int, qubit2: int):
        pos_gates = self.explore_for_2q()
        assert (qubit1, qubit2) in pos_gates or (qubit2, qubit1) in pos_gates, "Avancée non légale"

        # Avance la tête de lecture
        self.head_iter[qubit1] = self.head_iter[qubit1].next
        self.head_iter[qubit2] = self.head_iter[qubit2].next

        # Met à jour les dictionnaires
        self.update_forward(Op(self.head_iter[qubit1].value.gate, qubit1, qubit2))

    
    def get_next(self) -> tuple[int,int] | None:
        # Cherche les prochaines portes a 2 qubits
        pos_gates = self.explore_for_2q()
        if len(pos_gates) == 0: # Fin du circuit
            return None
        
        # Choisit une des portes a 2 qubits
        choosed_gate = self.choose_next(pos_gates)

        # Avance la tête de lecture
        self.forward_2q(*choosed_gate)

        return choosed_gate
    
    def get_next_k(self, k:int) -> list[tuple[int,int]]:
        res = []
        for i in range(k):
            res.append(self.get_next())
        return res

    @abstractmethod
    def update_forward(self, op: Op):
        pass

    @abstractmethod
    def choose_next(self, possible_gates: list[tuple[int, int]]) -> tuple[int,int]:
        pass


class TimeQ2Searcher(Q2Searcher):
    def __init__(self, pcirc: ParallelCircuit) -> None:
        super().__init__(pcirc)
        for data in self.qubitDatas:
            data['time'] = 0

    def update_forward(self, op: Op):
        if op.gate.NQUBITS == 1:
            self.qubitDatas[op.qubits[0]]['time'] += 1
        elif op.gate.NQUBITS == 2:
            new_time = max(self.qubitDatas[op.qubits[0]]['time'], self.qubitDatas[op.qubits[1]]['time']) + 10
            self.qubitDatas[op.qubits[0]]['time'] = new_time
            self.qubitDatas[op.qubits[1]]['time'] = new_time

    def choose_next(self, possible_gates: list[tuple[int, int]]) -> tuple[int,int]:
        return min(possible_gates, key=lambda qubits: max(self.qubitDatas[qubits[0]]['time'], self.qubitDatas[qubits[1]]['time']))

    

class IterQMR(ABC):

    nbqubits: int
    ref_circuit: Circuit
    pcirc: ParallelCircuit
    q2searcher: Q2Searcher
    in_map: Mapping
    out_map: Mapping
    topo: nx.Graph

    def __init__(self, circuit: Circuit, q2search: Type[Q2Searcher]) -> None:
        self.nbqubits = circuit.nbqubits
        self.ref_circuit = circuit
        self.pcirc = ParallelCircuit.from_oplist(circuit.get_ops())
        Q2Searcher.configure_for_search(self.pcirc)
        self.q2searcher = q2search(self.pcirc)
        self.in_map = circuit.in_map.copy()
        self.out_map = circuit.out_map.copy()
        self.topo = circuit.topo

    def insert_swap(self, qubit1:int, qubit2:int):
        self.q2searcher.head_iter[qubit1], self.q2searcher.head_iter[qubit2] = self.pcirc.true_swap(self.q2searcher.head_iter[qubit1], self.q2searcher.head_iter[qubit2])
        self.out_map.add_swap(qubit1, qubit2)
    
    def init_mapping(self, qubit_mapper: Callable[[Circuit], Mapping]):
        self.in_map = qubit_mapper(self.ref_circuit)
        self.out_map = self.in_map.inv()
        self.pcirc.qubitCircuits = [self.pcirc.qubitCircuits[self.in_map.inv().transform(i)] for i in range(self.nbqubits)]
        # Remapper le q2searcher
        self.q2searcher.head_iter = [self.q2searcher.head_iter[self.in_map.inv().transform(i)] for i in range(self.nbqubits)]

    def rout(self):
        # Note technique : on inverse des maintenant parce que pour retablir un SWAP
        # il faut composer par une transposition mais DEVANT (ie oppose de add_swap)
        # donc en inversant en mettant a la fin on fait les deux d'un coup
        self.out_map = self.in_map.inv()
        while len(self.q2searcher.explore_for_2q()) != 0:
            c_q2searcher = self.q2searcher.copy()
            swaps, pgate = self.calc_swaps(c_q2searcher)
            for swap in swaps:
                self.insert_swap(*swap)
            self.q2searcher.forward_2q(*pgate)

    def get_circuit(self):
        res = Circuit(self.nbqubits, self.topo)
        c_pcirc = self.pcirc.copy()
        Q2Searcher.reset_after_search(c_pcirc)
        res.ops = ParallelCircuit.to_oplist(c_pcirc)
        res.in_map = self.in_map.copy()
        res.out_map = self.out_map.copy()
        return res
            
    @abstractmethod
    def calc_swaps(self, q2searcher: Q2Searcher) -> tuple[list[tuple[int,int]], tuple[int,int]]:
        """Calcule les SWAP a intégrer à partir de l'état actuel du circuit.

        Args:
            q2searcher (Q2Searcher): état actuel

        Returns:
            (list_of_swaps, gate_place): couple des swaps à intégrer et la place finale de la porte sélectionnée.
        """
        pass


class SimpleQMR(IterQMR):
    def __init__(self, circuit: Circuit, q2search: Type[Q2Searcher]):
        super().__init__(circuit, q2search)
    
    def calc_swaps(self, q2searcher: Q2Searcher) -> tuple[list[tuple[int,int]], tuple[int,int]]:
        qubits = q2searcher.get_next()
        assert qubits
        
        a, b = qubits
        path = nx.shortest_path(self.topo, source=a, target=b)
        swaps = []
        for i in range(len(path) - 2):
            swaps.append((path[i], path[i+1]))
        return swaps, (path[-2],path[-1])
