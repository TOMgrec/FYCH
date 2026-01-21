import copy
from remapping.swap import BaseQRouter
from src.core.gate import *
from typing import Callable, List, Type
from src.core.circuit import Circuit
from src.utils.mapping import Mapping
import networkx as nx

class Transpiler:

    def __init__(self, circuit: Circuit):
        self.circuit = copy.deepcopy(circuit)
        self.base = IBM_GATESET

    def set_base(self, base: List[str]):
        self.base = base
    
    def get_base(self):
        return self.base
    
    def set_topology(self, topo: nx.Graph):
        self.circuit.topo = topo

    def get_circuit(self):
        return self.circuit


### étapes de la transpilation


    def decompose(self):
        prev = None
        current = self.circuit.ops.head

        while current:
            prev = self.circuit.ops.insert_sublist(prev, current.value.decompose(self.base))
            self.circuit.ops.delete_next(prev)
            current = prev.next

        print(f"Décomposition dans la base {[g for g in self.base]}")
        return self  


    def swap1(self):

        print("\nDébut du déplacement des qubits à l'aide de SWAPs :\n")

        prev = None
        current_op = self.circuit.ops.head

        while current_op:
            op = current_op.value
            gate = op.get_gate()

            if gate.nbqubits() == 2:
                qubits = op.get_qubits()
                if (qubits[0], qubits[1]) not in self.circuit.topo.edges():
                    
                    op_list = op.swap1_oplist(op, qubits, self.circuit.topo)
                    print(f"Déplacement pour l'opération {op}, remplacement par :\n {op_list}")

                    prev = self.circuit.ops.insert_sublist(prev, op_list)
                    self.circuit.ops.delete_next(prev)
                    current_op = prev.next
                    continue  # on passe à l'élément suivant après insertion
                    

            # Mettre à jour prev même si aucune insertion n’a eu lieu
            prev = current_op
            current_op = current_op.next

        print("\nFin du déplacement des qubits à l'aide de SWAPs\n")
        return self

    def qubit_mapping(self, qubit_mapper: Callable[[Circuit], Mapping]):
        self.circuit.in_map = qubit_mapper(self.circuit)
        return self

    def qubit_routing(self, qubit_router: Type[BaseQRouter]):
        router = qubit_router(self.circuit)
        router.calc_swaps()
        router.map_prog()
        return self

    def fusion(self):
        identity = {H, X, Y, Z, CX, SWAP}

        prev = None
        current = self.circuit.ops.head

        while current and current.next:
            op1 = current.value
            op2 = current.next.value

            g1, g2 = op1.get_gate(), op2.get_gate()

            if (
                type(g1) == type(g2)
                and type(g1) in identity
                and (op1.get_qubits() == op2.get_qubits()
                     or (isinstance(g1, SWAP) and op1.get_qubits()==op2.get_qubits()[::-1])
                )
            ):
                next_node = current.next.next

                if prev is None:
                    self.circuit.ops.head = next_node
                else:
                    prev.next = next_node

                current = next_node
            else:
                prev = current
                current = current.next

        print(f"Fusion de portes redondantes")
        return self


### transpilation globale

    def transpile(self):
        return self.fusion().decompose().swap1().fusion()