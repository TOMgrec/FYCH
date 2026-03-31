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

    def rout(self) -> int:
        # Note technique : on inverse des maintenant parce que pour retablir un SWAP
        # il faut composer par une transposition mais DEVANT (ie oppose de add_swap)
        # donc en inversant en mettant a la fin on fait les deux d'un coup
        swap_count = 0
        self.out_map = self.in_map.inv()
        while len(self.iter_parallel.explore_for_2q()) != 0:
            c_q2searcher = self.iter_parallel.copy()
            swaps, pgates = self.calc_swaps(c_q2searcher)
            for swap in swaps:
                self.insert_swap(*swap)
                swap_count += 1
            for pgate in pgates:
                self.iter_parallel.forward(Op(CX, *pgate))
                self.iter_parallel.explore_for_2q() # enable for multiline qubit passing
        return swap_count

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
    

class PathSwapSave:
    edge_start: tuple[int, int]
    edge_end: tuple[int, int]
    swaps: list[tuple[int, int]]

    def __init__(self, topo: nx.Graph, edge_start: tuple[int, int], edge_end: tuple[int, int]) -> None:
        self.edge_start = edge_start
        self.edge_end = edge_end
        self.swaps = []

        path0 = nx.shortest_path(topo, edge_start[0], edge_end[0])
        path1 = nx.shortest_path(topo, edge_start[1], edge_end[1])
        for path in [path0, path1]:
            for i in range(len(path) - 1):
                self.swaps.append((path[i], path[i+1]))

    def apply_swaps(self, perm: Mapping) -> None:
        for a,b in self.swaps[::-1]:
            perm.add_swap(a,b)

    def reverse(self) -> 'PathSwapSave':
        rev = object.__new__(PathSwapSave)
        rev.edge_start = (self.edge_start[1], self.edge_start[0])
        rev.edge_end = (self.edge_end[1], self.edge_end[0])
        rev.swaps = self.swaps
        return rev

    @staticmethod
    def all_path_swap(topo: nx.Graph, edge: tuple[int, int]) -> list['PathSwapSave']:
        a,b = edge
        all = set()
        for path in nx.all_shortest_paths(topo, a, b):
            for i in range(len(path) - 1):
                f,g = path[i],path[i+1]
                if not (f,g) in all:
                    all.add(PathSwapSave(topo, edge, (f,g)))
        return list(all)




class NextKQMR(IterQMR):
    K = 3

    all_paths: dict[tuple[int,int], list[PathSwapSave]]

    def __init__(self, circuit: Circuit, layer_orderer: LayerOrderer | LayerOrderer) -> None:
        super().__init__(circuit, layer_orderer)
        self.all_paths = {}

        for a in range(self.nbqubits):
            for b in range(a+1, self.nbqubits):
                self.all_paths[(a, b)] = PathSwapSave.all_path_swap(circuit.topo, (a,b))
                self.all_paths[(b, a)] = [pss.reverse() for pss in self.all_paths[(a, b)]]


    def rec_search(self, iter_parallel: IterParallel, k: int, perm: Mapping) -> tuple[list[tuple[int, int]], list[tuple[int, int]], int]:
        if k==0:
            return [],[], 0
        w_gate = iter_parallel.get_next()
        if w_gate is None:
            return [],[], 0
        paths = nx.all_shortest_paths(self.topo, perm[w_gate.qubits[0]], perm[w_gate.qubits[1]])
        explored_edges = {}
        a,b = perm[w_gate.qubits[0]], perm[w_gate.qubits[1]]
        for pss in self.all_paths[(a, b)]:
            permC = perm.copy()
            pss.apply_swaps(permC)
            explored_edges[pss.edge_end] = self.rec_search(iter_parallel.copy(), k-1, permC)
        best_edge = min(explored_edges, key=lambda e : explored_edges[e][2])
        o_e, c_g, v = explored_edges[best_edge]
        return [best_edge] + o_e, [(w_gate.qubits[0], w_gate.qubits[1])] + c_g, v + len(pss.swaps)



    def calc_swaps(self, iter_parallel: IterParallel) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        fus_edge, gates, _ = self.rec_search(iter_parallel, self.K, Mapping(n=self.nbqubits))
        lay_res = [(fus_edge[0], gates[0])]
        swaps = []
        for e,g in lay_res:
            path0 = nx.shortest_path(self.topo, g[0], e[0])
            path1 = nx.shortest_path(self.topo, g[1], e[1])
            for path in [path0, path1]:
                for i in range(len(path)-1):
                    swaps.append((path[i], path[i+1]))
        return swaps, [e for e,_ in lay_res]
