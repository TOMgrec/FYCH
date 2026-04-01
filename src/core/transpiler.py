import copy
from src.remapping.swap import IterQMR, TimeOrderer
from src.core.parallel_circuit import ParallelCircuit, ParallelOp, IterParallel, LayerOrderer
from src.core.gate import (
    H,
    X,
    Y,
    Z,
    CX,
    SWAP,
    Gate,
    IBM_GATESET,
)
from src.core.operation import Op
from src.core.pennylane_one_qubit import synthesize_1q_run_via_pennylane
from src.core.pennylane_two_qubit import synthesize_2q_run_via_pennylane
from typing import Callable, List, Type
from src.core.circuit import Circuit
from src.utils.mapping import Mapping
from src.utils.linked_list import Node
import networkx as nx


def _splice_parallel_1q_run(
    ll,
    prev: Node[ParallelOp],
    start: Node[ParallelOp],
    end: Node[ParallelOp],
    after: Node[ParallelOp] | None,
    new_gates: list[Gate],
) -> Node[ParallelOp]:
    """
    Remplace la chaîne start..end (inclus) par une chaîne de ParallelOp(new_gates),
    avec prev.next == start et end.next == after.
    Retourne le dernier nœud inséré.
    """
    if not new_gates:
        raise ValueError("new_gates ne peut pas être vide.")

    n_removed = 0
    w = start
    while True:
        n_removed += 1
        if w is end:
            break
        w = w.next
        if w is None:
            raise ValueError("Run 1q incohérent : fin de liste avant le dernier nœud du run.")

    n_added = len(new_gates)
    ll.length += n_added - n_removed

    first = Node(ParallelOp(new_gates[0]))
    tail = first
    for g in new_gates[1:]:
        nxt = Node(ParallelOp(g))
        tail.next = nxt
        tail = nxt
    tail.next = after
    prev.next = first

    if after is None:
        ll.tail = tail

    return tail


class Transpiler:

    def __init__(self, circuit: Circuit):
        # Copie itérative du circuit pour éviter les dépassements de récursion
        # sur de très longues OpList (QASMBench, etc.).
        self.circuit = Circuit(circuit.nbqubits, circuit.topo.copy())
        self.circuit.ops = circuit.ops.copy()
        self.circuit.in_map = circuit.in_map.copy()
        self.circuit.out_map = circuit.out_map.copy()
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

    def synth_1q_runs_pennylane(self, rotations: str = "ZYZ", min_run_len: int = 2) -> "Transpiler":
        """
        Sur chaque fil de `ParallelCircuit`, remplace tout run maximal de portes 1-qubit
        (sans porte 2-qubit sur ce fil entre deux portes du run) par une décomposition
        Eulerienne obtenue via PennyLane (`qml.ops.one_qubit_decomposition`).

        Par défaut ``rotations="ZYZ"`` produit typiquement des ``RZ`` / ``RY`` / ``RZ`` ;
        d'autres chaînes (ex. ``"XYX"``) sont disponibles suivant Pennylane.
        Les portes ``RX`` / ``RY`` / ``RZ`` du projet servent à matérialiser le résultat.
        """
        pcirc = ParallelCircuit.from_oplist(self.circuit.ops)
        for q in range(pcirc.nbqubits):
            ll = pcirc.qubitCircuits[q]
            prev = ll.head
            curr = prev.next
            while curr is not None:
                g = curr.value.gate
                if g.NQUBITS != 1:
                    prev = curr
                    curr = curr.next
                    continue

                run_start = curr
                run_end = curr
                run_len = 0
                while curr is not None and curr.value.gate.NQUBITS == 1:
                    run_len += 1
                    run_end = curr
                    curr = curr.next
                after = curr

                if run_len >= min_run_len:
                    run_ops: list[Op] = []
                    w = run_start
                    while w is not after:
                        run_ops.append(Op(w.value.gate, q))
                        w = w.next
                    new_gates = synthesize_1q_run_via_pennylane(
                        run_ops, rotations=rotations
                    )
                    prev = _splice_parallel_1q_run(
                        ll, prev, run_start, run_end, after, new_gates
                    )
                    curr = after
                else:
                    prev = run_end
                    curr = after

        self.circuit.ops = pcirc.to_oplist()
        return self

    def synth_2q_runs_pennylane(self, min_run_len: int = 2) -> "Transpiler":
        """Synthèse locale 2q sur runs d'une paire fixe (1q sur la paire + 2q sur la paire)."""
        old_ops = list(self.circuit.ops)
        new_ops: list[Op] = []
        i = 0
        while i < len(old_ops):
            op0 = old_ops[i]
            if op0.get_gate().NQUBITS != 2:
                new_ops.append(op0)
                i += 1
                continue

            pair = tuple(op0.get_qubits())
            pset = set(pair)
            j = i
            run: list[Op] = []
            n2 = 0
            while j < len(old_ops):
                op = old_ops[j]
                g = op.get_gate()
                qs = op.get_qubits()
                if g.NQUBITS > 2:
                    break
                if not set(qs).issubset(pset):
                    break
                if g.NQUBITS == 2 and set(qs) != pset:
                    break
                run.append(op)
                if g.NQUBITS == 2:
                    n2 += 1
                j += 1

            if len(run) >= min_run_len and n2 > 0:
                new_ops.extend(synthesize_2q_run_via_pennylane(run, pair))
            else:
                new_ops.extend(run)
            i = j

        self.circuit.ops = self.circuit.ops.__class__(self.circuit.nbqubits, *new_ops)
        return self


### transpilation globale

    def transpile(self):
        return self.fusion().decompose().swap1().fusion()
