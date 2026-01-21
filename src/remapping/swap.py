from src.core.circuit import Circuit
from src.utils.mapping import Mapping
from abc import ABC, abstractmethod
import copy


class BaseQRouter(ABC):

    circuit: Circuit
    start_mapping: Mapping
    prog_swaps: dict[int, list[tuple[int,int]]]       # index to insert list of swap before
    routed: bool

    def __init__(self, circuit: Circuit) -> None:
        self.circuit = circuit
        self.start_mapping = Mapping(n=circuit.nbqubits)
        self.prog_swaps = {}
        self.routed = False
    
    def init_map(self, mapping : Mapping):
        self.start_mapping = copy.deepcopy(mapping)
    
    @abstractmethod
    def calc_swaps(self):
        pass

    def map_prog(self) -> None:
        assert not self.routed, "Circuit already mapped"
        self.routed = True
        it_map = self.start_mapping.copy()
        self.circuit.in_map = self.start_mapping.copy()
        for i, op in enumerate(self.circuit.get_ops()):
            swap = self.prog_swaps.get(i)
            if swap:
                it_map.add_swap(*swap)
            op.qubits = [it_map.transform(qubit, direct=True) for qubit in op.qubits]
        self.circuit.out_map = it_map.inv()

    def insert_swaps(self, i: int, swaps: list[tuple[int,int]]) -> None:
        assert not self.routed, "Circuit already mapped"
        new_swaps = self.prog_swaps.get(i, []) + swaps
        self.prog_swaps[i] = new_swaps
