import copy
import logging
import math
from typing import Callable, List, Type

import networkx as nx

from src.core.circuit import Circuit, OpList
from src.core.gate import (
    CX,
    IBM_GATESET,
    SWAP,
    Gate,
    H,
    X,
    Y,
    Z,
)
from src.core.operation import Op
from src.core.parallel_circuit import (
    IterParallel,
    LayerOrderer,
    ParallelCircuit,
    ParallelOp,
)
from src.core.pennylane_one_qubit import synthesize_1q_run_via_pennylane
from src.core.pennylane_two_qubit import synthesize_2q_run_via_pennylane
from src.remapping.swap import IterQMR, TimeOrderer
from src.utils.linked_list import Node
from src.utils.mapping import Mapping

logger = logging.getLogger(__name__)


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
            raise ValueError(
                "Run 1q incohérent : fin de liste avant le dernier nœud du run."
            )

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
        self.circuit = copy.deepcopy(circuit)
        self.base = IBM_GATESET

    # ------------------------------------------------------------------
    # Setters — fluent API
    # ------------------------------------------------------------------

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
            prev = self.circuit.ops.insert_sublist(
                prev, current.value.decompose(self.base)
            )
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

                    prev = self.circuit.ops.insert_sublist(prev, op_list)
                    self.circuit.ops.delete_next(prev)
                    current_op = prev.next
                    continue

            prev = current_op
            current_op = current_op.next

        logger.info("Fin du déplacement des qubits à l'aide de SWAPs")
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
                    or (
                        isinstance(g1, SWAP)
                        and op1.get_qubits() == op2.get_qubits()[::-1]
                    )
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

        logger.info(
            "Réordonnancement naïf appliqué: 2q_par_qubit=%s degrés=%s mapping=%s",
            count_2q_gates,
            degrees,
            mapping,
        )
        return self

    def synth_1q_runs_pennylane(
        self, rotations: str = "ZYZ", min_run_len: int = 2
    ) -> "Transpiler":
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

    def commute_and_cancel(self):
        """Fuse Rz gates on the same qubit, exploiting CX-control commutation.

        Rules applied:
        - Rz(θ₁)·Rz(θ₂) = Rz(θ₁+θ₂)  (when on same qubit, no interfering gate)
        - Rz(θ) commutes through CX on the control qubit
        - Rz(θ≈0 mod 2π) is removed
        """
        from src.core.gate import RZ

        TWO_PI = 2 * math.pi
        EPS = 1e-10

        ops = list(self.circuit.ops)  # drain linked list to Python list
        changed = True
        while changed:
            changed = False
            # --- sub-pass: fuse Rz with implicit CX-control commutation ---
            last_rz = {}  # qubit -> index in ops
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

    def zx_optimize_pre_routing(self, zx_pass=None):
        from src.ZX.pass_zx_v1_1_tuned import ZXGlobalPass

        zx_pass = zx_pass or ZXGlobalPass()
        self.circuit = zx_pass.optimize_pre_routing(self.circuit)
        logger.info("ZX pré-routing appliqué")
        return self

    def zx_optimize_post_routing(self, zx_pass=None):
        from src.ZX.pass_zx_v1_1_tuned import ZXGlobalPass

        zx_pass = zx_pass or ZXGlobalPass()
        self.circuit = zx_pass.optimize_post_routing(self.circuit)
        logger.info("ZX post-routing appliqué")
        return self

    def zx_optimize_global_naive(self, zx_pass=None):
        from src.ZX.pass_zx_v1_1_tuned import ZXGlobalPass

        zx_pass = zx_pass or ZXGlobalPass()
        self.circuit = zx_pass.optimize_global_naive(self.circuit)
        logger.info("ZX global naïf appliqué")
        return self

    def zx_optimize_global_iterative(
        self, zx_pass=None, *, max_rounds: int = 3, min_gain_ratio: float = 0.01
    ):
        from src.ZX.pass_zx_v1_1_tuned import ZXGlobalPass

        zx_pass = zx_pass or ZXGlobalPass()
        self.circuit = zx_pass.optimize_global_iterative(
            self.circuit, max_rounds=max_rounds, min_gain_ratio=min_gain_ratio
        )
        logger.info("ZX global itératif appliqué")
        return self

    def zx_teleport_reduce(self, zx_pass=None):
        from src.ZX.pass_zx_v1_1_tuned import ZXGlobalPass

        zx_pass = zx_pass or ZXGlobalPass()
        self.circuit = zx_pass.optimize_teleport(self.circuit)
        logger.info("ZX teleport_reduce appliqué")
        return self

    # ------------------------------------------------------------------
    # Global pipelines
    # ------------------------------------------------------------------

    def transpile_baseline(self):
        return self.fusion().decompose().commute_and_cancel().swap1().fusion()

    def transpile_zx_pre(self, zx_pass=None, *, use_teleport: bool = False):
        pipeline = (
            self.fusion()
            .zx_optimize_pre_routing(zx_pass)
            .decompose()
            .commute_and_cancel()
            .swap1()
        )
        if use_teleport:
            pipeline = pipeline.zx_teleport_reduce(zx_pass)
        return pipeline.fusion()

    def transpile_zx_pre_post(self, zx_pass=None):
        return (
            self.fusion()
            .zx_optimize_pre_routing(zx_pass)
            .decompose()
            .commute_and_cancel()
            .swap1()
            .zx_optimize_post_routing(zx_pass)
            .fusion()
        )

    def transpile_zx_global_naive(self, zx_pass=None):
        return (
            self.fusion()
            .zx_optimize_global_naive(zx_pass)
            .decompose()
            .commute_and_cancel()
            .swap1()
            .fusion()
        )

    def transpile_baseline_teleport(self, zx_pass=None):
        """Baseline pipeline + teleport_reduce after SWAP routing."""
        return (
            self.fusion()
            .decompose()
            .commute_and_cancel()
            .swap1()
            .zx_teleport_reduce(zx_pass)
            .fusion()
        )

    def transpile_zx_pre_teleport(self, zx_pass=None):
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
        zx_pass=None,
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

        self.decompose().commute_and_cancel().qubit_mapping_routing(
            qubit_mapper, qubit_router, layer_orderer
        )

        if use_zx_post:
            self.zx_optimize_post_routing(zx_pass)
        if use_teleport:
            self.zx_teleport_reduce(zx_pass)

        return self.fusion()

    def transpile(self):
        return self.transpile_baseline()
