import copy
from src.remapping.swap import IterQMR, TimeOrderer
from src.core.parallel_circuit import ParallelCircuit, IterParallel, LayerOrderer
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


            # Mettre à jour prev même si aucune insertion n'a eu lieu
            prev = current_op
            current_op = current_op.next

        print("\nFin du déplacement des qubits à l'aide de SWAPs\n")
        return self

    def qubit_mapping_routing(self, qubit_mapper: Callable[[Circuit], Mapping], qubit_router: Type[IterQMR], layer_orderer: LayerOrderer | Type[LayerOrderer]):
        router = qubit_router(self.circuit, layer_orderer)
        router.init_mapping(qubit_mapper)
        router.rout()
        self.circuit = router.get_circuit()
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


    def reordonnancement_naif1(self):
        """
        Réordonne les qubits du circuit selon une heuristique naïve :
        - Les qubits logiques passant par le plus de portes à 2 qubits
          sont mappés aux qubits physiques ayant le plus d'arêtes dans la topologie.

        Principe :
        1. Compter le nombre de portes 2-qubits pour chaque qubit logique
        2. Calculer le degré de chaque qubit physique dans la topologie
        3. Trier les deux listes par ordre croissant
        4. Mapper : qubit logique avec le plus de portes → qubit physique avec le plus d'arêtes
        """
        n = self.circuit.nbqubits

        # 1. Compter les portes 2-qubits par qubit logique
        count_2q_gates = [0] * n
        for op in self.circuit.ops:
            if op.get_gate().nbqubits() == 2:
                for q in op.get_qubits():
                    count_2q_gates[q] += 1

        # 2. Calculer le degré de chaque qubit physique dans la topologie
        degrees = [self.circuit.topo.degree(i) for i in range(n)]

        # 3. Trier les qubits logiques par nombre croissant de portes 2-qubits
        logical_sorted = sorted(range(n), key=lambda q: count_2q_gates[q])

        # 4. Trier les qubits physiques par degré croissant
        physical_sorted = sorted(range(n), key=lambda q: degrees[q])

        # 5. Construire le mapping : logical_sorted[i] → physical_sorted[i]
        # Le qubit logique avec le moins de portes 2-qubits → qubit physique avec le moins d'arêtes
        # Le qubit logique avec le plus de portes 2-qubits → qubit physique avec le plus d'arêtes
        mapping = [0] * n
        for i in range(n):
            mapping[logical_sorted[i]] = physical_sorted[i]

        # 6. Appliquer le mapping à toutes les opérations du circuit
        current = self.circuit.ops.head
        while current:
            op = current.value
            old_qubits = op.get_qubits()
            new_qubits = [mapping[q] for q in old_qubits]
            op.qubits = new_qubits
            current = current.next

        print(f"Réordonnancement naïf appliqué:")
        print(f"  Portes 2-qubits par qubit logique: {count_2q_gates}")
        print(f"  Degrés des qubits physiques: {degrees}")
        print(f"  Mapping appliqué: {mapping}")

        return self


### transpilation globale

    def transpile(self):
        return self.fusion().decompose().swap1().fusion()
