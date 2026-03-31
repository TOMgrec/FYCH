# R1: ZX-augmented transpiler — inherits base stages from transpiler.py,
#     overrides print→logging, adds ZX integration points and pipelines.
import logging
import math
from typing import Callable, List, Type

import networkx as nx

from src.core.transpiler import Transpiler as _BaseTranspiler
from src.ZX.pass_zx_v1_1_tuned import ZXGlobalPass
from src.core.circuit import Circuit
from src.core.gate import *
from src.core.operation import Op, OpList
from src.core.parallel_circuit import LayerOrderer
from src.remapping.hail import HailQMR, hail_mapping
from src.remapping.swap import IterQMR, TimeOrderer
from src.utils.mapping import Mapping

# R4: structured logging replaces print()
logger = logging.getLogger(__name__)


class Transpiler(_BaseTranspiler):
    """Transpiler with optional ZX-calculus passes before and after routing.

    Inherits elementary stages (decompose, swap1, fusion, etc.) from
    ``src.core.transpiler.Transpiler``.  Overrides use ``logging`` instead of
    ``print()`` and add fluent return-self to setters.
    """

    # ------------------------------------------------------------------
    # Setters — fluent API (return self, unlike base)
    # ------------------------------------------------------------------

    def set_base(self, base: List[str]):
        self.base = base
        return self

    def set_topology(self, topo: nx.Graph):
        self.circuit.topo = topo
        return self

    # ------------------------------------------------------------------
    # Elementary stages — override for logging (base uses print)
    # ------------------------------------------------------------------

    def decompose(self):
        prev = None
        current = self.circuit.ops.head

        while current:
            prev = self.circuit.ops.insert_sublist(prev, current.value.decompose(self.base))
            self.circuit.ops.delete_next(prev)
            current = prev.next

        logger.info("Décomposition dans la base %s", [g for g in self.base])
        return self

    def swap1(self):
        logger.info("Début du déplacement des qubits à l'aide de SWAPs")

        prev = None
        current_op = self.circuit.ops.head

        while current_op:
            op = current_op.value
            gate = op.get_gate()

            if gate.nbqubits() == 2:
                qubits = op.get_qubits()
                if (qubits[0], qubits[1]) not in self.circuit.topo.edges():
                    op_list = op.swap1_oplist(op, qubits, self.circuit.topo)
                    # print(f"Déplacement pour l'opération {op}, remplacement par :\n {op_list}")

                    prev = self.circuit.ops.insert_sublist(prev, op_list)
                    self.circuit.ops.delete_next(prev)
                    current_op = prev.next
                    continue

            prev = current_op
            current_op = current_op.next

        logger.info("Fin du déplacement des qubits à l'aide de SWAPs")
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

        logger.info("Fusion de portes redondantes")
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

        logger.info("Réordonnancement naïf appliqué: 2q_par_qubit=%s degrés=%s mapping=%s",
                    count_2q_gates, degrees, mapping)
        return self

    # ------------------------------------------------------------------
    # R3: gate commutation + Rz fusion
    # ------------------------------------------------------------------

    def commute_and_cancel(self):
        """Fuse Rz gates on the same qubit, exploiting CX-control commutation.

        Rules applied:
        - Rz(θ₁)·Rz(θ₂) = Rz(θ₁+θ₂)  (when on same qubit, no interfering gate)
        - Rz(θ) commutes through CX on the control qubit
        - Rz(θ≈0 mod 2π) is removed
        """
        TWO_PI = 2 * math.pi
        EPS = 1e-10

        ops = list(self.circuit.ops)  # drain linked list to Python list
        changed = True
        while changed:
            changed = False
            # --- sub-pass: fuse Rz with implicit CX-control commutation ---
            last_rz = {}   # qubit -> index in ops
            to_remove = set()
            for i, op in enumerate(ops):
                gate = op.get_gate()
                qubits = op.get_qubits()

                if isinstance(gate, RZ) and len(qubits) == 1:
                    q = qubits[0]
                    if q in last_rz:
                        j = last_rz[q]
                        new_theta = ops[j].get_gate().theta + gate.theta
                        ops[j] = Op(RZ(new_theta), q)
                        to_remove.add(i)
                        changed = True
                    else:
                        last_rz[q] = i
                elif isinstance(gate, CX):
                    # Rz commutes through CX control — keep tracking
                    # Rz does NOT commute through CX target — clear
                    target = qubits[1]
                    if target in last_rz:
                        del last_rz[target]
                else:
                    # Any other gate breaks Rz tracking on its qubits
                    for q in qubits:
                        if q in last_rz:
                            del last_rz[q]

            if to_remove:
                ops = [op for i, op in enumerate(ops) if i not in to_remove]

            # --- sub-pass: remove Rz with angle ≈ 0 mod 2π ---
            new_ops = []
            for op in ops:
                gate = op.get_gate()
                if isinstance(gate, RZ):
                    theta = gate.theta % TWO_PI
                    if theta < EPS or TWO_PI - theta < EPS:
                        changed = True
                        continue
                new_ops.append(op)
            ops = new_ops

        # Rebuild linked list
        new_oplist = OpList(self.circuit.nbqubits)
        for op in ops:
            new_oplist.append(op)
        self.circuit.ops = new_oplist

        logger.info("Commutation Rz/CX + fusion Rz appliquée")
        return self

    # ------------------------------------------------------------------
    # ZX integration points
    # ------------------------------------------------------------------

    def zx_optimize_pre_routing(self, zx_pass: ZXGlobalPass | None = None):
        zx_pass = zx_pass or ZXGlobalPass()
        self.circuit = zx_pass.optimize_pre_routing(self.circuit)
        logger.info("ZX pré-routing appliqué")
        return self

    def zx_optimize_post_routing(self, zx_pass: ZXGlobalPass | None = None):
        zx_pass = zx_pass or ZXGlobalPass()
        self.circuit = zx_pass.optimize_post_routing(self.circuit)
        logger.info("ZX post-routing appliqué")
        return self

    def zx_optimize_global_naive(self, zx_pass: ZXGlobalPass | None = None):
        zx_pass = zx_pass or ZXGlobalPass()
        self.circuit = zx_pass.optimize_global_naive(self.circuit)
        logger.info("ZX global naïf appliqué")
        return self

    # A3: iterative full_reduce → extract → full_reduce
    def zx_optimize_global_iterative(
        self,
        zx_pass: ZXGlobalPass | None = None,
        *,
        max_rounds: int = 3,
        min_gain_ratio: float = 0.01,
    ):
        zx_pass = zx_pass or ZXGlobalPass()
        self.circuit = zx_pass.optimize_global_iterative(
            self.circuit, max_rounds=max_rounds, min_gain_ratio=min_gain_ratio
        )
        logger.info("ZX global itératif appliqué")
        return self

    # fix P14: expose teleport_reduce as an optional post-routing pass
    def zx_teleport_reduce(self, zx_pass: ZXGlobalPass | None = None):
        zx_pass = zx_pass or ZXGlobalPass()
        self.circuit = zx_pass.optimize_teleport(self.circuit)
        logger.info("ZX teleport_reduce appliqué")
        return self

    # ------------------------------------------------------------------
    # Global pipelines
    # ------------------------------------------------------------------

    def transpile_baseline(self):
        return self.fusion().decompose().commute_and_cancel().swap1().fusion()

    def transpile_zx_pre(self, zx_pass: ZXGlobalPass | None = None, *, use_teleport: bool = False):
        # P15: decompose() after zx_pre is intentional — the ZX pass outputs
        # QISKIT_BASIS (cx, rz, sx, x) which may differ from self.base
        # (e.g. IBM_GATESET = RZ, SX, CX without X).  decompose() re-targets
        # the project's gate set.  Removing it would break non-default bases.
        # fix P14: optional teleport_reduce after routing
        pipeline = self.fusion().zx_optimize_pre_routing(zx_pass).decompose().commute_and_cancel().swap1()
        if use_teleport:
            pipeline = pipeline.zx_teleport_reduce(zx_pass)
        return pipeline.fusion()

    def transpile_zx_pre_post(self, zx_pass: ZXGlobalPass | None = None):
        return (
            self.fusion()
            .zx_optimize_pre_routing(zx_pass)
            .decompose()
            .commute_and_cancel()
            .swap1()
            .zx_optimize_post_routing(zx_pass)
            .fusion()
        )

    def transpile_zx_global_naive(self, zx_pass: ZXGlobalPass | None = None):
        return self.fusion().zx_optimize_global_naive(zx_pass).decompose().commute_and_cancel().swap1().fusion()

    # A2: teleport_reduce as a systematic post-routing pass.
    def transpile_baseline_teleport(self, zx_pass: ZXGlobalPass | None = None):
        """Baseline pipeline + teleport_reduce after SWAP routing."""
        return self.fusion().decompose().commute_and_cancel().swap1().zx_teleport_reduce(zx_pass).fusion()

    def transpile_zx_pre_teleport(self, zx_pass: ZXGlobalPass | None = None):
        """ZX pre-routing + teleport_reduce after SWAP routing (always on)."""
        return (
            self.fusion()
            .zx_optimize_pre_routing(zx_pass)
            .decompose()
            .commute_and_cancel()
            .swap1()
            .zx_teleport_reduce(zx_pass)
            .fusion()
        )

    def transpile_mapped(
        self,
        *,
        use_zx_pre: bool = False,
        use_zx_post: bool = False,
        use_zx_global_naive: bool = False,
        use_teleport: bool = False,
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

        self.decompose().commute_and_cancel().qubit_mapping_routing(qubit_mapper, qubit_router, layer_orderer)

        if use_zx_post:
            self.zx_optimize_post_routing(zx_pass)
        # fix P14: optional teleport_reduce after routing (preserves graph structure)
        if use_teleport:
            self.zx_teleport_reduce(zx_pass)

        return self.fusion()

    def transpile(self):
        return self.transpile_baseline()
