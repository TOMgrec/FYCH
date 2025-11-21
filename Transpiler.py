import copy
from Gate import *
from typing import List
from Circuit import Circuit

class Transpiler:

    def __init__(self, circuit: Circuit):
        self.circuit = copy.deepcopy(circuit)
        self.base = ["CX", "H", "T"]


    def set_base(self, base: List[Gate]):
        self.base = base
    
    def get_base(self):
        return self.base

    def decompose(self):
        prev = None
        current = self.circuit.ops.head

        while current:
            op = current.value
            gate = op.get_gate()

            name = gate.GEN_NAME.split('(')[0]

            if name in self.base:
                prev = current
                current = current.next
            else:
                op_list = op.decompose(self.base)
                current = self.circuit.ops.insert_sublist_at_current(prev, current, op_list)
                prev = op_list.tail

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
            next_op = current_op.next  # mémoriser le suivant

            if gate.nbqubits() == 2:
                qubits = op.get_qubits()
                if qubits[0] not in self.circuit.topo[qubits[1]]:
                    
                    op_list = op.swap1_oplist(op, qubits, self.circuit.topo)
                    print(f"Déplacement pour l'opération {op}, remplacement par :\n{op_list}")

                    self.circuit.ops.insert_sublist_at_current(prev, current_op, op_list)
                    prev = op_list.tail
                    current_op = next_op
                    continue  # on passe à l'élément suivant après insertion
                    

            # Mettre à jour prev même si aucune insertion n’a eu lieu
            prev = current_op
            current_op = next_op

        print("\nFin du déplacement des qubits à l'aide de SWAPs\n")
        return self


