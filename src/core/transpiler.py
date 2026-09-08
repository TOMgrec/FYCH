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
from src.synthesis.phase_poly_synth import topo_synth_pass, extract_blocks
from src.core.operation import Op
from src.core.parallel_circuit import (
    IterParallel,
    LayerOrderer,
    ParallelCircuit,
    ParallelOp,
)
from src.core.pennylane_one_qubit import synthesize_1q_run_via_pennylane
from src.core.pennylane_two_qubit import synthesize_2q_run_via_pennylane
from src.remapping.hail import hail_mapping, HailQMR
from src.remapping.swap import IterQMR, TimeOrderer
from src.utils.linked_list import Node
from src.utils.mapping import Mapping
from src.utils.metrics import count_2

logger = logging.getLogger(__name__)


def _avg_block_cx(circuit: Circuit) -> float:
    """Average CX count per phase-polynomial block.

    Used by the dispatch to decide whether topology-aware synthesis is viable.
    Threshold: avg_block_cx >= 3.0 → topo_synth is applicable.

    Returns 0.0 if no phase_block is found.
    """
    blocks = extract_blocks(circuit)
    phase_blocks = [b for b in blocks if b[0] == "phase_block"]
    if not phase_blocks:
        return 0.0
    total_cx = sum(
        sum(1 for op in block[1] if isinstance(op.get_gate(), CX))
        for block in phase_blocks
    )
    return total_cx / len(phase_blocks)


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
        # Copie itérative du circuit pour éviter les dépassements de récursion
        # sur de très longues OpList (QASMBench, etc.).
        topo = circuit.topo.copy() if circuit.topo is not None else None
        self.circuit = Circuit(circuit.nbqubits, topo)
        self.circuit.ops = circuit.ops.copy()
        self.circuit.in_map = circuit.in_map.copy()
        self.circuit.out_map = circuit.out_map.copy()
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
    ) -> "Transpiler":
        """Mappe les qubits logiques puis insere les SWAP de routing.

        Retourne ``self`` pour rester chainable comme les autres etapes.
        """
        # Sans porte a 2 qubits, il n'y a rien a router.
        if not any(len(op.qubits) == 2 for op in self.circuit.ops):
            return self

        router = qubit_router(self.circuit, layer_orderer)
        router.init_mapping(qubit_mapper)
        router.rout()
        self.circuit = router.get_circuit()
        return self


    def qubit_mapping_routing_multipass(
        self,
        qubit_mapper: Callable[[Circuit], Mapping],
        qubit_router: Type[IterQMR],
        layer_orderer: LayerOrderer | Type[LayerOrderer],
        *,
        nb_pass: int = 3,
        eval_metric: Callable[..., float] = count_2,
        refine_mapper: Callable[[Circuit, Mapping], Mapping] | None = None,
    ) -> "Transpiler":
        """Mapping + routing avec raffinement aller-retour du placement initial.

        Principe (SABRE bidirectionnel). Router le circuit **a l'envers** ne sert
        pas a produire un resultat, mais a decouvrir un meilleur placement
        initial : le placement final d'une passe arriere est un bon point de
        depart pour la passe avant suivante.

            placement <- qubit_mapper(circuit)
            repeter nb_pass fois :
                candidat  <- router(circuit a l'endroit, depuis placement)
                placement <- router(circuit a l'envers, depuis fin du candidat)
            garder le meilleur candidat au sens de `eval_metric`

        **Seuls les circuits routes a l'endroit sont candidats.** C'est la
        difference avec l'ancienne option `nb_pass` de `qubit_mapping_routing`
        (retiree) : celle-ci mettait les passes arriere en concurrence avec les
        passes avant et pouvait donc retenir un circuit dont les portes etaient
        dans l'ordre inverse — non equivalent au circuit d'entree. Inverser
        l'ordre des portes sans les inverser une a une ne donne ni le circuit,
        ni son inverse.

        :param nb_pass: nombre de passes avant. `nb_pass=1` equivaut a
            `qubit_mapping_routing`.
        :param eval_metric: critere de selection, applique au circuit Qiskit.
            Par defaut le nombre de portes a 2 qubits.
        :param refine_mapper: si fourni, raffine le placement entre deux passes
            (ex. ``lambda c, m: dist_mapping(c, m, rng=random.Random(0))``).
        :return: ``self`` (chainable). L'historique des metriques est expose
            dans ``self.multipass_history`` et l'indice de la meilleure passe
            dans ``self.multipass_best_pass``.
        """
        if nb_pass < 1:
            raise ValueError("nb_pass doit valoir au moins 1")

        self.multipass_history: List[float] = []
        self.multipass_best_pass: int = 0

        if not any(len(op.qubits) == 2 for op in self.circuit.ops):
            return self

        source_ops = self.circuit.ops.copy()
        topo = self.circuit.topo
        nbqubits = self.circuit.nbqubits

        def _route(ops: OpList, layout: Mapping) -> Circuit:
            work = Circuit(nbqubits, topo)
            work.ops = ops.copy()
            router = qubit_router(work, layer_orderer)
            router.init_mapping(lambda _circ: layout)
            router.rout()
            return router.get_circuit()

        reversed_ops = source_ops.copy()
        reversed_ops.reverse()

        layout = qubit_mapper(self.circuit)
        best_circuit: Circuit | None = None
        best_metric = math.inf

        for i in range(nb_pass):
            candidate = _route(source_ops, layout)
            metric = eval_metric(candidate.to_qiskit())
            self.multipass_history.append(metric)
            if metric < best_metric:
                best_metric = metric
                best_circuit = candidate
                self.multipass_best_pass = i

            if i + 1 < nb_pass:
                # Passe arriere : sert uniquement a proposer un placement.
                backward = _route(reversed_ops, candidate.out_map.inv())
                layout = backward.out_map.inv()
                if refine_mapper is not None:
                    layout = refine_mapper(self.circuit, layout)

        self.circuit = best_circuit
        logger.info(
            "multipasse: %d passes, metriques=%s, meilleure=%d",
            nb_pass, self.multipass_history, self.multipass_best_pass,
        )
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

                ops = self.circuit.ops
                if prev is None:
                    ops.pop_front()
                    ops.pop_front()
                else:
                    ops.delete_next(prev)
                    ops.delete_next(prev)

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
    # Mapping / routing split helpers
    # ------------------------------------------------------------------

    def _apply_mapping_only(
        self,
        qubit_mapper: Callable[[Circuit], Mapping],
        *,
        full_topology: nx.Graph | None = None,
    ) -> "Transpiler":
        """Apply HAIL mapping: renumber qubits to physical positions.

        After this call every gate qubit index corresponds to a physical
        position on ``self.circuit.topo``.  ``circuit.in_map`` is set to
        the computed mapping so that semantic equivalence is preserved.

        Parameters
        ----------
        full_topology : nx.Graph, optional
            When provided (and larger than *circuit.nbqubits*), HAIL
            searches on this full topology for optimal placement, then
            the induced subgraph is extracted and relabeled to 0..n-1.
            This gives a denser coupling graph (e.g. 2-D grid edges)
            than the path-graph that results from taking the first *n*
            nodes of Nighthawk.
        """
        n = self.circuit.nbqubits

        if full_topology is not None and full_topology.number_of_nodes() > n:
            # --- HAIL search on the full (large) topology ---------------
            n_phys = full_topology.number_of_nodes()
            temp = Circuit(n_phys, full_topology)
            for op in self.circuit.ops:
                temp.ops.append(Op(op.get_gate(), *op.get_qubits()))

            mapping_full = qubit_mapper(temp)

            # Physical positions chosen by HAIL for our n logical qubits
            physical_positions = [mapping_full[i] for i in range(n)]

            # Induced subgraph of the full topology on those positions
            induced = full_topology.subgraph(physical_positions).copy()

            # Relabel physical node IDs → local indices 0..n-1
            sorted_phys = sorted(set(physical_positions))
            phys_to_local = {p: i for i, p in enumerate(sorted_phys)}
            local_topo = nx.relabel_nodes(induced, phys_to_local)

            # Mapping: logical qubit → local index (permutation of 0..n-1)
            local_mapping = Mapping(
                [phys_to_local[physical_positions[i]] for i in range(n)]
            )

            # Remap ops and update circuit metadata
            current = self.circuit.ops.head
            while current:
                op = current.value
                op.qubits = [local_mapping[q] for q in op.qubits]
                current = current.next
            self.circuit.topo = local_topo
            self.circuit.in_map = local_mapping
        else:
            # --- Original behaviour: HAIL on circuit.topo directly ------
            mapping = qubit_mapper(self.circuit)
            current = self.circuit.ops.head
            while current:
                op = current.value
                op.qubits = [mapping[q] for q in op.qubits]
                current = current.next
            self.circuit.in_map = mapping

        return self

    def _route_only(
        self,
        qubit_router: Type[IterQMR],
        layer_orderer: LayerOrderer | Type[LayerOrderer],
    ) -> "Transpiler":
        """Route residual 2-qubit gates (insert SWAPs) without re-mapping.

        Assumes the circuit already uses physical qubit indices (after
        ``_apply_mapping_only``) and that ``circuit.in_map`` is set to
        the HAIL mapping.

        Skips ``init_mapping`` — the router inherits ``in_map`` from the
        circuit.  ``rout()`` initialises ``out_map = in_map.inv()``
        (i.e. HAIL⁻¹) and accumulates routing SWAPs on top, so the
        output permutation correctly compensates the initial mapping.
        """
        router = qubit_router(self.circuit, layer_orderer)
        # Do NOT call router.init_mapping():
        #   - The circuit ops already use physical qubit indices.
        #   - IterQMR.__init__ copies circuit.in_map (= HAIL mapping).
        #   - rout() sets out_map = in_map.inv() = HAIL⁻¹, then
        #     accumulates routing SWAPs — exactly what we need.
        router.rout()
        self.circuit = router.get_circuit()
        return self

    # ------------------------------------------------------------------
    # Phase-polynomial synthesis pass
    # ------------------------------------------------------------------

    def topo_synth(self) -> "Transpiler":
        """Topology-aware phase-polynomial synthesis.

        Splits the circuit into {CX, Rz} blocks, extracts the phase
        polynomial of each block, and re-synthesises CX gates directly
        on the coupling graph via Steiner trees.

        Targets: Clifford+T and QAOA circuits (avg_block_cx ≥ 3).
        NOT suited for ML variational circuits.

        Prerequisites:
        - Circuit must be in {CX, Rz, ...} basis (after decompose or
          Qiskit basis transpilation).
        - self.circuit.topo must be set.

        Returns: self
        """
        if self.circuit.topo is None:
            raise ValueError(
                "topo_synth() requires a topology. "
                "Set circuit.topo before calling."
            )
        new_circuit, _ = topo_synth_pass(self.circuit, self.circuit.topo)
        self.circuit = new_circuit
        logger.info("Synthèse phase-polynomiale topology-aware appliquée")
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

    def transpile_zx_global_naive(self, zx_pass=None):
        return (
            self.fusion()
            .zx_optimize_global_naive(zx_pass)
            .decompose()
            .commute_and_cancel()
            .swap1()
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
        use_zx_global_naive: bool = False,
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

        return self.fusion()

    def transpile_topo_aware(
        self,
        *,
        topology: nx.Graph | None = None,
        qubit_mapper: Callable[[Circuit], Mapping] = hail_mapping,
        qubit_router: Type[IterQMR] = HailQMR,
        layer_orderer: LayerOrderer | Type[LayerOrderer] = TimeOrderer,
    ) -> "Transpiler":
        """Pipeline with topology-aware synthesis for CT/QAOA circuits.

        Pipeline:
            fusion → mapping (HAIL on full topology) → topo_synth
            → decompose → commute_and_cancel → routing (residual) → fusion

        Parameters
        ----------
        topology : nx.Graph, optional
            Full hardware topology for HAIL placement.  Defaults to
            Nighthawk (120-node 10x12 grid).  HAIL maps *n* logical
            qubits onto the best *n*-node subgraph of this topology,
            giving a denser coupling graph than a naive first-*n*-nodes
            subgraph.

        The mapping step places logical qubits onto physical positions
        using HAIL *before* synthesis, so that topo_synth sees physical
        qubit indices and can verify connectivity on the coupling graph.
        The routing step handles only residual 2-qubit gates that are
        not on coupling edges (passthrough gates, rejected blocks).
        """
        if topology is None:
            from src.core.topology import set_nighthawk
            topology = set_nighthawk()

        return (
            self.fusion()
            ._apply_mapping_only(qubit_mapper, full_topology=topology)
            .topo_synth()
            .decompose()
            .commute_and_cancel()
            ._route_only(qubit_router, layer_orderer)
            .fusion()
        )

    def transpile_combined(
        self,
        *,
        topology: nx.Graph | None = None,
        qubit_mapper: Callable[[Circuit], Mapping] = hail_mapping,
        qubit_router: Type[IterQMR] = HailQMR,
        layer_orderer: LayerOrderer | Type[LayerOrderer] = TimeOrderer,
    ) -> "Transpiler":
        """Combined pipeline: topology-aware synthesis + ZX teleport_reduce.

        Combines the best of both worlds:
        - topo_synth reduces CX via Steiner trees (-29% on ML, -35% on QAOA)
        - zx_teleport_reduce reduces Rz post-routing
        - HAIL mapping on full topology gives denser coupling subgraph

        Pipeline:
            fusion -> mapping (HAIL on full topology) -> topo_synth
            -> decompose -> commute_and_cancel -> routing (residual)
            -> zx_teleport_reduce -> fusion

        Note: ZX must run AFTER topo_synth.  Running zx_optimize_pre_routing
        before topo_synth breaks the phase-polynomial structure that
        topo_synth relies on (verified: topo_synth produces non-equiv
        output on ZX-optimized circuits).

        Targets: QAOA + ML with large blocks (nc_ratio > 0.05,
        avg_block_cx >= 2.5).
        """
        if topology is None:
            from src.core.topology import set_nighthawk
            topology = set_nighthawk()

        return (
            self.fusion()
            ._apply_mapping_only(qubit_mapper, full_topology=topology)
            .topo_synth()
            .decompose()
            .commute_and_cancel()
            ._route_only(qubit_router, layer_orderer)
            .zx_teleport_reduce()
            .fusion()
        )

    def transpile_auto(
        self,
        *,
        topology: nx.Graph | None = None,
        qubit_mapper: Callable[[Circuit], Mapping] = hail_mapping,
        qubit_router: Type[IterQMR] = HailQMR,
        layer_orderer: LayerOrderer | Type[LayerOrderer] = TimeOrderer,
    ) -> "Transpiler":
        """Pipeline with automatic 4-way dispatch.

        Dispatch logic (priority order):

          1. Compute avg_block_cx on the circuit (after fusion, before
             decompose — SX gates would fragment blocks).
          2. If avg_block_cx >= AVG_BLOCK_CX_THRESHOLD (2.5):
             The circuit has sizeable {CX, Rz} blocks for topo_synth.
             a) nc_ratio > 0.05 (arbitrary phases, e.g. ML, QAOA)
                -> transpile_combined (teleport + topo_synth)
             b) nc_ratio <= 0.05 (structured phases, e.g. CT)
                -> transpile_topo_aware (topo_synth only)
          3. If avg_block_cx < AVG_BLOCK_CX_THRESHOLD:
             Not enough material for topo_synth.
             a) nc_ratio > 0.05 (variational, e.g. ML pure)
                -> transpile_mapped(use_zx_pre=True) (teleport only)
             b) Otherwise
                -> transpile_mapped(use_zx_pre=False) (baseline)

        Threshold rationale (from diagnostic):
          - QAOA p1 small: avg_block_cx 2.57-2.86 -> must reach topo path
          - Trotter:       avg_block_cx 2.00       -> must stay below
          - Threshold 2.5 separates the two cleanly.

        Error handling: if avg_block_cx computation fails (e.g. timeout
        on very large circuits), fallback to topo_aware (since CT/QAOA
        benefit from it, and the error likely means large blocks).
        """
        from src.ZX.pass_zx_core import _nc_ratio, NC_RATIO_THRESHOLD

        AVG_BLOCK_CX_THRESHOLD = 2.5

        # Step 1: compute avg_block_cx (after fusion, before decompose)
        try:
            fused = Transpiler(self.circuit)
            fused.fusion()
            avg_cx = _avg_block_cx(fused.get_circuit())
        except Exception as exc:
            logger.warning(
                "transpile_auto: avg_block_cx failed (%s), fallback to topo_aware",
                exc,
            )
            return self.transpile_topo_aware(
                topology=topology,
                qubit_mapper=qubit_mapper,
                qubit_router=qubit_router,
                layer_orderer=layer_orderer,
            )

        # Step 2: compute nc_ratio
        try:
            qc = self.circuit.to_qiskit()
            nc = _nc_ratio(qc)
        except Exception as exc:
            logger.warning(
                "transpile_auto: nc_ratio failed (%s), using 0.0", exc,
            )
            nc = 0.0

        logger.info(
            "transpile_auto: avg_block_cx=%.2f, nc_ratio=%.3f, threshold=%.1f",
            avg_cx, nc, AVG_BLOCK_CX_THRESHOLD,
        )

        if avg_cx >= AVG_BLOCK_CX_THRESHOLD:
            if nc > NC_RATIO_THRESHOLD:
                # QAOA / ML with large blocks -> combined
                logger.info(
                    "transpile_auto: avg_cx>=%.1f + nc>%.2f -> combined",
                    AVG_BLOCK_CX_THRESHOLD, NC_RATIO_THRESHOLD,
                )
                return self.transpile_combined(
                    topology=topology,
                    qubit_mapper=qubit_mapper,
                    qubit_router=qubit_router,
                    layer_orderer=layer_orderer,
                )
            else:
                # CT / Arithmetic -> topo_aware only
                logger.info(
                    "transpile_auto: avg_cx>=%.1f + nc<=%.2f -> topo_aware",
                    AVG_BLOCK_CX_THRESHOLD, NC_RATIO_THRESHOLD,
                )
                return self.transpile_topo_aware(
                    topology=topology,
                    qubit_mapper=qubit_mapper,
                    qubit_router=qubit_router,
                    layer_orderer=layer_orderer,
                )
        else:
            if nc > NC_RATIO_THRESHOLD:
                # ML variational (small blocks) -> ZX pre-routing
                logger.info(
                    "transpile_auto: avg_cx<%.1f + nc>%.2f -> zx_pre",
                    AVG_BLOCK_CX_THRESHOLD, NC_RATIO_THRESHOLD,
                )
                return self.transpile_mapped(
                    use_zx_pre=True,
                    qubit_mapper=qubit_mapper,
                    qubit_router=qubit_router,
                    layer_orderer=layer_orderer,
                )
            else:
                # Trotter / small structured -> baseline
                logger.info(
                    "transpile_auto: avg_cx<%.1f + nc<=%.2f -> baseline",
                    AVG_BLOCK_CX_THRESHOLD, NC_RATIO_THRESHOLD,
                )
                return self.transpile_mapped(
                    use_zx_pre=False,
                    qubit_mapper=qubit_mapper,
                    qubit_router=qubit_router,
                    layer_orderer=layer_orderer,
                )

    def transpile(self):
        return self.transpile_baseline()
