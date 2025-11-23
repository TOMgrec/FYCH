import copy
from src.core.Gate import *
from typing import List
from src.core.Circuit import Circuit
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

    def decompose(self):
        prev = None
        current = self.circuit.ops.head

        while current:
            prev = self.circuit.ops.insert_sublist(prev, current.value.decompose(self.base))
            self.circuit.ops.delete_next(prev)
            current = prev.next

        print(f"Décomposition dans la base {[g for g in self.base]}")
        return self  

    def reordonner(self):
        print("Réordonnancement appliqué")
        return self

    def get_circuit(self):
        return self.circuit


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


