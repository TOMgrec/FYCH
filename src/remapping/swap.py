from src.core.parallel_circuit import ParallelCircuit, IterParallel, LayerOrderer
from src.core.gate import CX
from src.core.circuit import Circuit, Op
from src.utils.linked_list import Node
from src.utils.mapping import Mapping
from abc import ABC, abstractmethod
from typing import Self, Type, Callable
import networkx as nx


class TimeOrderer(LayerOrderer):
    def link(self, iter_parallel: IterParallel) -> None:
        super().link(iter_parallel)
        for data in iter_parallel.qubit_datas:
            data['time'] = 0

    def _op_value(self, op: Op) -> int:
        if op.gate.NQUBITS == 1:
            return self.data(op.qubits[0])['time'] + 1
        elif op.gate.NQUBITS == 2:
            return max(
                self.data(op.qubits[0])['time'],
                self.data(op.qubits[1])['time']
            ) + 10

    def update_forward(self, op: Op):
        if op.gate.NQUBITS == 1:
            self.data(op.qubits[0])['time'] += 1
        elif op.gate.NQUBITS == 2:
            new_time = self._op_value(op)
            self.data(op.qubits[0])['time'] = new_time
            self.data(op.qubits[1])['time'] = new_time

    def choose_next(self, possible_gates: list[Op]) -> Op:
        return min(possible_gates, key=lambda op: self._op_value(op))

    

class IterQMR(ABC):

    nbqubits: int
    ref_circuit: Circuit
    pcirc: ParallelCircuit
    iter_parallel: IterParallel
    in_map: Mapping
    out_map: Mapping
    topo: nx.Graph

    def __init__(self, circuit: Circuit, layer_orderer: LayerOrderer | Type[LayerOrderer]) -> None:
        self.nbqubits = circuit.nbqubits
        self.ref_circuit = circuit
        self.pcirc = ParallelCircuit.from_oplist(circuit.get_ops())
        self.iter_parallel = IterParallel(self.pcirc, layer_orderer, only2q=True)
        self.in_map = circuit.in_map.copy()
        self.out_map = circuit.out_map.copy()
        self.topo = circuit.topo

    def insert_swap(self, qubit1:int, qubit2:int):
        self.iter_parallel.head_iter[qubit1], self.iter_parallel.head_iter[qubit2] = self.pcirc.true_swap(self.iter_parallel.head_iter[qubit1], self.iter_parallel.head_iter[qubit2])
        self.out_map.add_swap(qubit1, qubit2)
    
    def init_mapping(self, qubit_mapper: Callable[[Circuit], Mapping]):
        self.in_map = qubit_mapper(self.ref_circuit)
        self.out_map = self.in_map.inv()
        self.pcirc.qubitCircuits = [self.pcirc.qubitCircuits[self.in_map.inv().transform(i)] for i in range(self.nbqubits)]
        # Remapper le q2searcher
        self.iter_parallel.head_iter = [self.iter_parallel.head_iter[self.in_map.inv().transform(i)] for i in range(self.nbqubits)]

    def rout(self):
        # Note technique : on inverse des maintenant parce que pour retablir un SWAP
        # il faut composer par une transposition mais DEVANT (ie oppose de add_swap)
        # donc en inversant en mettant a la fin on fait les deux d'un coup
        self.out_map = self.in_map.inv()
        while len(self.iter_parallel.explore_for_2q()) != 0:
            c_q2searcher = self.iter_parallel.copy()
            swaps, pgates = self.calc_swaps(c_q2searcher)
            for swap in swaps:
                self.insert_swap(*swap)
            for pgate in pgates:
                self.iter_parallel.forward(Op(CX, *pgate))
                self.iter_parallel.explore_for_2q()

    def get_circuit(self):
        res = Circuit(self.nbqubits, self.topo)
        res.ops = ParallelCircuit.to_oplist(self.pcirc)
        res.in_map = self.in_map.copy()
        res.out_map = self.out_map.copy()
        return res
            
    @abstractmethod
    def calc_swaps(self, iter_parallel: IterParallel) -> tuple[list[tuple[int,int]], list[tuple[int,int]]]:
        """Calcule les SWAP a intégrer à partir de l'état actuel du circuit.

        Args:
            q2searcher (Q2Searcher): état actuel

        Returns:
            (list_of_swaps, list_of_gates): couple des swaps à intégrer 
                et les portes sélectionnées comme étant éxécutable (indiqués par leur position FINALE).
        """
        pass


class SimpleQMR(IterQMR):
    def calc_swaps(self, iter_parallel: IterParallel) -> tuple[list[tuple[int,int]], list[tuple[int,int]]]:
        op = iter_parallel.get_next()
        assert op
        
        a, b = op.qubits[0], op.qubits[1]
        path = nx.shortest_path(self.topo, source=a, target=b)
        swaps = []
        for i in range(len(path) - 2):
            swaps.append((path[i], path[i+1]))
        return swaps, [(path[-2],path[-1])]
    