import copy
from typing import Callable, List, Type

import networkx as nx

from src.ZX.pass_zx_v1_1_tuned import ZXGlobalPass
from src.core.circuit import Circuit
from src.core.gate import *
from src.core.parallel_circuit import LayerOrderer
from src.remapping.hail import HailQMR, hail_mapping
from src.remapping.swap import IterQMR, TimeOrderer
from src.utils.mapping import Mapping


class Transpiler:
    """Global transpiler with optional ZX passes before and after routing."""

    def __init__(self, circuit: Circuit):
        self.circuit = copy.deepcopy(circuit)
        self.base = IBM_GATESET

    def set_base(self, base: List[str]):
        self.base = base
        return self

    def get_base(self):
        return self.base

    def set_topology(self, topo: nx.Graph):
        self.circuit.topo = topo
        return self

    def get_circuit(self):
        return self.circuit

    # ------------------------------------------------------------------
    # Elementary stages
    # ------------------------------------------------------------------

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
                    continue

            prev = current_op
            current_op = current_op.next

        print("\nFin du déplacement des qubits à l'aide de SWAPs\n")
        return self

    def qubit_mapping_routing(
        self,
        qubit_mapper: Callable[[Circuit], Mapping],
        qubit_router: Type[IterQMR],
        layer_orderer: LayerOrderer | Type[LayerOrderer],
    ):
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
                and (
                    op1.get_qubits() == op2.get_qubits()
                    or (isinstance(g1, SWAP) and op1.get_qubits() == op2.get_qubits()[::-1])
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

        print("Fusion de portes redondantes")
        return self

    def reordonnancement_naif1(self):
        n = self.circuit.nbqubits
        count_2q_gates = [0] * n
        for op in self.circuit.ops:
            if op.get_gate().nbqubits() == 2:
                for q in op.get_qubits():
                    count_2q_gates[q] += 1

        degrees = [self.circuit.topo.degree(i) for i in range(n)]
        logical_sorted = sorted(range(n), key=lambda q: count_2q_gates[q])
        physical_sorted = sorted(range(n), key=lambda q: degrees[q])

        mapping = [0] * n
        for i in range(n):
            mapping[logical_sorted[i]] = physical_sorted[i]

        current = self.circuit.ops.head
        while current:
            op = current.value
            old_qubits = op.get_qubits()
            op.qubits = [mapping[q] for q in old_qubits]
            current = current.next

        print("Réordonnancement naïf appliqué:")
        print(f"  Portes 2-qubits par qubit logique: {count_2q_gates}")
        print(f"  Degrés des qubits physiques: {degrees}")
        print(f"  Mapping appliqué: {mapping}")
        return self

    # ------------------------------------------------------------------
    # ZX integration points
    # ------------------------------------------------------------------

    def zx_optimize_pre_routing(self, zx_pass: ZXGlobalPass | None = None):
        zx_pass = zx_pass or ZXGlobalPass()
        self.circuit = zx_pass.optimize_pre_routing(self.circuit)
        print("ZX pré-routing appliqué")
        return self

    def zx_optimize_post_routing(self, zx_pass: ZXGlobalPass | None = None):
        zx_pass = zx_pass or ZXGlobalPass()
        self.circuit = zx_pass.optimize_post_routing(self.circuit)
        print("ZX post-routing appliqué")
        return self

    def zx_optimize_global_naive(self, zx_pass: ZXGlobalPass | None = None):
        zx_pass = zx_pass or ZXGlobalPass()
        self.circuit = zx_pass.optimize_global_naive(self.circuit)
        print("ZX global naïf appliqué")
        return self

    # ------------------------------------------------------------------
    # Global pipelines
    # ------------------------------------------------------------------

    def transpile_baseline(self):
        return self.fusion().decompose().swap1().fusion()

    def transpile_zx_pre(self, zx_pass: ZXGlobalPass | None = None):
        return self.fusion().zx_optimize_pre_routing(zx_pass).decompose().swap1().fusion()

    def transpile_zx_pre_post(self, zx_pass: ZXGlobalPass | None = None):
        return (
            self.fusion()
            .zx_optimize_pre_routing(zx_pass)
            .decompose()
            .swap1()
            .zx_optimize_post_routing(zx_pass)
            .fusion()
        )

    def transpile_zx_global_naive(self, zx_pass: ZXGlobalPass | None = None):
        return self.fusion().zx_optimize_global_naive(zx_pass).decompose().swap1().fusion()

    def transpile_mapped(
        self,
        *,
        use_zx_pre: bool = False,
        use_zx_post: bool = False,
        use_zx_global_naive: bool = False,
        zx_pass: ZXGlobalPass | None = None,
        qubit_mapper: Callable[[Circuit], Mapping] = hail_mapping,
        qubit_router: Type[IterQMR] = HailQMR,
        layer_orderer: LayerOrderer | Type[LayerOrderer] = TimeOrderer,
    ):
        if use_zx_global_naive:
            self.zx_optimize_global_naive(zx_pass)
        else:
            self.fusion()
            if use_zx_pre:
                self.zx_optimize_pre_routing(zx_pass)

        self.decompose().qubit_mapping_routing(qubit_mapper, qubit_router, layer_orderer)

        if use_zx_post:
            self.zx_optimize_post_routing(zx_pass)

        return self.fusion()

    def transpile(self):
        return self.transpile_baseline()
