from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

import pyzx as zx
from qiskit import QuantumCircuit, transpile
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import Operator

from src.core.circuit import Circuit


PHASE_GATES = {
    "rz", "rx", "ry", "p", "u", "u1", "u2", "u3", "t", "tdg", "s", "sdg", "z"
}
TWO_Q_GATES = {
    "cx", "cz", "swap", "iswap", "ecr", "rxx", "ryy", "rzz", "crz", "cp", "cy", "ch"
}
DEFAULT_BASIS_GATES = ["cx", "rz", "sx", "x"]


@dataclass(frozen=True)
class InteractionBlock:
    qubits: Tuple[int, ...]
    indices: Tuple[int, ...]
    score: float
    span: Tuple[int, int]
    stats: Dict[str, int]

    @property
    def start(self) -> int:
        return self.span[0]

    @property
    def end(self) -> int:
        return self.span[1]


class ZXGlobalPass:
    """Debug version of v4 with heavy validation/logging.

    Main additions vs v4:
    - per-block semantic validation before accepting a replacement
    - global semantic validation after rebuild when qubit count is small
    - topology validation after post-routing/global passes
    - detailed logs showing selected blocks and accepted/rejected replacements
    """

    def __init__(
        self,
        *,
        basis_gates: Sequence[str] | None = None,
        quiet: bool = True,
        pre_rounds: int = 2,
        post_rounds: int = 1,
        debug: bool = True,
        semantic_check_qubits: int = 6,
    ) -> None:
        self.basis_gates = list(basis_gates or DEFAULT_BASIS_GATES)
        self.quiet = quiet
        self.pre_rounds = pre_rounds
        self.post_rounds = post_rounds
        self.debug = debug
        self.semantic_check_qubits = semantic_check_qubits
        if self.debug:
            print("[ZX V4 DEBUG] module loaded")

    # ------------------------------------------------------------------
    # Public API on core Circuit
    # ------------------------------------------------------------------

    def optimize_pre_routing(self, circuit: Circuit) -> Circuit:
        self._log("optimize_pre_routing called")
        qc = circuit.to_qiskit()
        opt = self._optimize_qiskit_by_interaction_blocks(
            qc,
            rounds=self.pre_rounds,
            min_qubits=3,
            max_qubits=5,
            min_instr=8,
            max_instr=14,
            max_blocks=6,
            topo=None,
            stage="pre",
        )
        return Circuit.from_qiskit(opt, circuit.topo)

    def optimize_post_routing(self, circuit: Circuit) -> Circuit:
        self._log("optimize_post_routing called")
        qc = circuit.to_qiskit()
        opt = self._optimize_qiskit_by_interaction_blocks(
            qc,
            rounds=self.post_rounds,
            min_qubits=2,
            max_qubits=4,
            min_instr=6,
            max_instr=10,
            max_blocks=4,
            topo=circuit.topo,
            stage="post",
        )
        return Circuit.from_qiskit(opt, circuit.topo)

    def optimize_global_naive(self, circuit: Circuit) -> Circuit:
        self._log("optimize_global_naive called")
        qc = circuit.to_qiskit()
        try:
            pyzx_circ = self._qiskit_to_pyzx(qc)
            g = pyzx_circ.to_graph()
            zx.simplify.full_reduce(g)
            try:
                out = zx.extract.extract_circuit(g)
            except Exception:
                from pyzx.extract import extract_circuit
                out = extract_circuit(g)
            qc_out = self._pyzx_to_qiskit(out)
            qc_out = self._cleanup_qiskit(qc_out)
            if not self._topology_ok(qc_out, circuit.topo):
                self._log("global_naive violates topology; rejecting")
                return Circuit.from_qiskit(qc, circuit.topo)
            if not self._safe_equiv(qc, qc_out, "global_naive"):
                self._log("global_naive changes semantics; rejecting")
                return Circuit.from_qiskit(qc, circuit.topo)
            return Circuit.from_qiskit(qc_out, circuit.topo)
        except Exception as exc:
            self._log(f"global_naive exception: {exc!r}")
            return Circuit.from_qiskit(qc, circuit.topo)

    # ------------------------------------------------------------------
    # Logging / validation helpers
    # ------------------------------------------------------------------

    def _log(self, msg: str) -> None:
        if self.debug:
            print(f"[ZX V4 DEBUG] {msg}")

    @staticmethod
    def _safe_equiv(qc1: QuantumCircuit, qc2: QuantumCircuit, label: str = "") -> bool:
        if qc1.num_qubits != qc2.num_qubits:
            return False
        try:
            return Operator(qc1).equiv(Operator(qc2))
        except Exception:
            return False

    @staticmethod
    def _topology_ok(qc: QuantumCircuit, topo) -> bool:
        if topo is None:
            return True
        allowed = {tuple(sorted(e)) for e in topo.edges()}
        for inst in qc.data:
            qargs = inst.qubits if hasattr(inst, "qubits") else inst[1]
            if len(qargs) == 2:
                pair = tuple(sorted((qargs[0]._index, qargs[1]._index)))
                if pair not in allowed:
                    return False
        return True

    # ------------------------------------------------------------------
    # Qiskit/PyZX helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _qiskit_to_pyzx(qc: QuantumCircuit) -> zx.Circuit:
        try:
            from qiskit.qasm2 import dumps as qasm2_dumps
            qasm = qasm2_dumps(qc)
        except Exception:
            if hasattr(qc, "qasm"):
                qasm = qc.qasm()
            else:
                raise
        return zx.Circuit.from_qasm(qasm)

    @staticmethod
    def _pyzx_to_qiskit(circ: zx.Circuit) -> QuantumCircuit:
        qasm = circ.to_qasm()
        try:
            from qiskit import qasm2
            return qasm2.loads(qasm)
        except Exception:
            return QuantumCircuit.from_qasm_str(qasm)

    def _cleanup_qiskit(self, qc: QuantumCircuit) -> QuantumCircuit:
        return transpile(qc, basis_gates=self.basis_gates, optimization_level=2)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    @staticmethod
    def _inst_name(inst) -> str:
        if hasattr(inst, "operation"):
            return inst.operation.name.lower()
        if isinstance(inst, tuple):
            return inst[0].name.lower()
        return inst.name.lower()

    @staticmethod
    def _inst_qargs(inst) -> List[int]:
        qargs = inst.qubits if hasattr(inst, "qubits") else inst[1]
        return [q._index for q in qargs]

    def _circuit_metrics(self, qc: QuantumCircuit) -> Dict[str, int]:
        qc_decomp = transpile(qc, basis_gates=["cx", "u"], optimization_level=0)
        cx_equivalent = int(qc_decomp.count_ops().get("cx", 0))
        total_gates = int(sum(qc.count_ops().values()))
        two_qubit_gates = sum(1 for inst in qc.data if len(self._inst_qargs(inst)) == 2)
        swap_gates = int(qc.count_ops().get("swap", 0))
        depth_total = int(qc.depth())
        dag = circuit_to_dag(qc)
        depth_2q = 0
        for layer in dag.layers():
            if any(len(node.qargs) == 2 for node in layer["graph"].op_nodes()):
                depth_2q += 1
        return {
            "total_gates": total_gates,
            "two_qubit_gates": int(two_qubit_gates),
            "cx_equivalent": cx_equivalent,
            "depth_total": depth_total,
            "depth_2q": int(depth_2q),
            "swap_gates": swap_gates,
        }

    @staticmethod
    def _better_metrics(before: Dict[str, int], after: Dict[str, int]) -> bool:
        return (
            after["total_gates"],
            after["two_qubit_gates"],
            after["depth_total"],
            after["swap_gates"],
        ) < (
            before["total_gates"],
            before["two_qubit_gates"],
            before["depth_total"],
            before["swap_gates"],
        )

    # ------------------------------------------------------------------
    # Interaction-graph block selection
    # ------------------------------------------------------------------

    @staticmethod
    def _is_phase_gate(name: str) -> bool:
        return name.lower() in PHASE_GATES

    @staticmethod
    def _is_two_qubit_gate(name: str) -> bool:
        return name.lower() in TWO_Q_GATES

    def _instruction_summary(self, qc: QuantumCircuit) -> List[Dict[str, object]]:
        out: List[Dict[str, object]] = []
        for idx, inst in enumerate(qc.data):
            name = self._inst_name(inst)
            qubits = tuple(self._inst_qargs(inst))
            out.append({"idx": idx, "name": name, "qubits": qubits, "nq": len(qubits)})
        return out

    def _pair_features(self, info: List[Dict[str, object]]) -> Dict[Tuple[int, int], Dict[str, object]]:
        pair_positions: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        pair_pattern_bonus: Dict[Tuple[int, int], int] = defaultdict(int)

        for entry in info:
            if entry["nq"] == 2:
                a, b = sorted(entry["qubits"])
                pair_positions[(a, b)].append(entry["idx"])

        for pair, positions in pair_positions.items():
            for p0, p1 in zip(positions, positions[1:]):
                mid = info[p0 + 1 : p1]
                if any(self._is_phase_gate(e["name"]) and set(e["qubits"]) & set(pair) for e in mid):
                    pair_pattern_bonus[pair] += 1

        return {
            pair: {"count": len(pos), "positions": pos, "pattern_bonus": pair_pattern_bonus[pair]}
            for pair, pos in pair_positions.items()
        }

    def _qubit_adjacency_from_info(self, info: List[Dict[str, object]]) -> Dict[int, Counter]:
        adj: Dict[int, Counter] = defaultdict(Counter)
        for entry in info:
            qubits = list(entry["qubits"])
            if len(qubits) == 2:
                a, b = qubits
                adj[a][b] += 1
                adj[b][a] += 1
        return adj

    def _grow_qubit_set(self, seed_pair: Tuple[int, int], adj: Dict[int, Counter], *, max_qubits: int) -> Tuple[int, ...]:
        chosen: List[int] = [seed_pair[0], seed_pair[1]]
        frontier = Counter()
        for q in chosen:
            frontier.update(adj.get(q, Counter()))
        for q in chosen:
            frontier.pop(q, None)
        while len(chosen) < max_qubits and frontier:
            nxt, score = frontier.most_common(1)[0]
            if score <= 0:
                break
            chosen.append(nxt)
            frontier.pop(nxt, None)
            for neigh, w in adj.get(nxt, Counter()).items():
                if neigh not in chosen:
                    frontier[neigh] += w
        return tuple(sorted(chosen))

    def _closed_block_indices(self, info: List[Dict[str, object]], qubit_set: Set[int], start: int, end: int) -> Tuple[bool, Tuple[int, ...]]:
        indices: List[int] = []
        for entry in info[start : end + 1]:
            qset = set(entry["qubits"])
            if qset & qubit_set:
                if not qset <= qubit_set:
                    return False, ()
                indices.append(entry["idx"])
        if not indices:
            return False, ()
        return True, tuple(indices)

    def _build_subcircuit_from_indices(self, qc: QuantumCircuit, info: List[Dict[str, object]], indices: Sequence[int]) -> Tuple[QuantumCircuit, Dict[int, int], Dict[int, int]]:
        qubits: List[int] = sorted({q for i in indices for q in info[i]["qubits"]})
        global_to_local = {q: i for i, q in enumerate(qubits)}
        local_to_global = {i: q for q, i in global_to_local.items()}
        sub = QuantumCircuit(len(qubits))
        idx_set = set(indices)
        for entry in info:
            if entry["idx"] not in idx_set:
                continue
            inst = qc.data[entry["idx"]]
            op = inst.operation if hasattr(inst, "operation") else inst[0]
            qargs = inst.qubits if hasattr(inst, "qubits") else inst[1]
            cargs = inst.clbits if hasattr(inst, "clbits") else inst[2]
            mapped_qargs = [sub.qubits[global_to_local[q._index]] for q in qargs]
            sub.append(op.copy(), mapped_qargs, list(cargs))
        return sub, global_to_local, local_to_global

    def _block_stats(self, sub_qc: QuantumCircuit, pair_counts: Counter | None = None) -> Dict[str, int]:
        pair_counts = pair_counts or Counter()
        info = self._instruction_summary(sub_qc)
        gate_count = len(info)
        qubits = {q for entry in info for q in entry["qubits"]}
        two_q = sum(1 for entry in info if entry["nq"] == 2)
        phase_count = sum(1 for entry in info if self._is_phase_gate(entry["name"]))
        cx_phase_cx = 0
        repeated_pair_hits = 0
        for i in range(1, len(info) - 1):
            if info[i - 1]["name"] == "cx" and self._is_phase_gate(info[i]["name"]) and info[i + 1]["name"] == "cx":
                q0 = set(info[i - 1]["qubits"])
                q1 = set(info[i]["qubits"])
                q2 = set(info[i + 1]["qubits"])
                if q0 & q1 and q1 & q2:
                    cx_phase_cx += 1
        for entry in info:
            if entry["nq"] == 2:
                pair = tuple(sorted(entry["qubits"]))
                if pair_counts[pair] >= 2:
                    repeated_pair_hits += 1
        return {
            "gate_count": gate_count,
            "qubit_count": len(qubits),
            "two_q": two_q,
            "phase_count": phase_count,
            "cx_phase_cx": cx_phase_cx,
            "repeated_pair_hits": repeated_pair_hits,
        }

    @staticmethod
    def _block_score(stats: Dict[str, int]) -> float:
        return (
            4.0 * stats["two_q"]
            + 3.0 * stats["phase_count"]
            + 3.5 * stats["cx_phase_cx"]
            + 2.0 * stats["repeated_pair_hits"]
            - 0.4 * stats["gate_count"]
            - 1.4 * stats["qubit_count"]
        )

    def _is_candidate_stats(self, stats: Dict[str, int], *, min_qubits: int, max_qubits: int, min_instr: int, max_instr: int) -> bool:
        return (
            min_qubits <= stats["qubit_count"] <= max_qubits
            and min_instr <= stats["gate_count"] <= max_instr
            and stats["two_q"] >= 3
            and stats["phase_count"] >= 2
        )

    def _select_interaction_blocks(self, qc: QuantumCircuit, *, min_qubits: int, max_qubits: int, min_instr: int, max_instr: int, max_blocks: int) -> List[InteractionBlock]:
        info = self._instruction_summary(qc)
        pair_features = self._pair_features(info)
        adj = self._qubit_adjacency_from_info(info)
        pair_counts = Counter({pair: int(feat["count"]) for pair, feat in pair_features.items()})
        candidates: List[InteractionBlock] = []

        sorted_pairs = sorted(pair_features.items(), key=lambda kv: (kv[1]["count"], kv[1]["pattern_bonus"]), reverse=True)
        self._log(f"pair candidates={len(sorted_pairs)}")

        for pair, feat in sorted_pairs:
            positions: List[int] = feat["positions"]  # type: ignore[assignment]
            if len(positions) < 2:
                continue
            for max_q in range(min_qubits, max_qubits + 1):
                qubits = self._grow_qubit_set(pair, adj, max_qubits=max_q)
                qset = set(qubits)
                start = max(0, positions[0] - 2)
                end = min(len(info) - 1, positions[-1] + 2)
                closed, indices = self._closed_block_indices(info, qset, start, end)
                if not closed:
                    continue
                sub, _, _ = self._build_subcircuit_from_indices(qc, info, indices)
                stats = self._block_stats(sub, pair_counts=pair_counts)
                if not self._is_candidate_stats(stats, min_qubits=min_qubits, max_qubits=max_qubits, min_instr=min_instr, max_instr=max_instr):
                    continue
                score = self._block_score(stats) + 1.5 * int(feat["pattern_bonus"])
                candidates.append(InteractionBlock(qubits=qubits, indices=tuple(indices), score=score, span=(indices[0], indices[-1]), stats=stats))

        unique: Dict[Tuple[int, ...], InteractionBlock] = {}
        for cand in candidates:
            key = cand.indices
            if key not in unique or cand.score > unique[key].score:
                unique[key] = cand

        ordered = sorted(unique.values(), key=lambda c: c.score, reverse=True)
        selected: List[InteractionBlock] = []
        used_indices: Set[int] = set()
        for cand in ordered:
            idx_set = set(cand.indices)
            if idx_set & used_indices:
                continue
            selected.append(cand)
            used_indices |= idx_set
            if len(selected) >= max_blocks:
                break

        self._log(f"selected blocks={len(selected)}")
        for i, block in enumerate(selected):
            self._log(f"  block#{i}: qubits={block.qubits} span={block.span} n_idx={len(block.indices)} score={block.score:.2f} stats={block.stats}")
        return selected

    # ------------------------------------------------------------------
    # Local ZX optimization on a selected block
    # ------------------------------------------------------------------

    def _optimize_subcircuit(self, sub_qc: QuantumCircuit, stats: Dict[str, int], *, label: str) -> QuantumCircuit:
        before = self._circuit_metrics(sub_qc)
        self._log(f"opt block {label}: before={before} stats={stats}")
        try:
            pyzx_circ = self._qiskit_to_pyzx(sub_qc)
            g = pyzx_circ.to_graph()

            for _ in range(3):
                changed = False
                changed |= zx.simplify.id_simp(g, quiet=self.quiet) > 0
                changed |= zx.simplify.spider_simp(g, quiet=self.quiet) > 0
                if not changed:
                    break

            if stats["two_q"] >= 4 and stats["phase_count"] >= 2 and stats["gate_count"] <= 12:
                try:
                    zx.simplify.pivot_simp(g, quiet=self.quiet)
                except Exception as exc:
                    self._log(f"pivot_simp failed on {label}: {exc!r}")
                try:
                    zx.simplify.lcomp_simp(g, quiet=self.quiet)
                except Exception as exc:
                    self._log(f"lcomp_simp failed on {label}: {exc!r}")

            if stats["phase_count"] >= 4 and stats["qubit_count"] <= 4:
                try:
                    zx.simplify.gadget_simp(g, quiet=self.quiet)
                except Exception as exc:
                    self._log(f"gadget_simp failed on {label}: {exc!r}")
                try:
                    zx.simplify.supplementarity_simp(g, quiet=self.quiet)
                except Exception as exc:
                    self._log(f"supplementarity_simp failed on {label}: {exc!r}")

            try:
                out = zx.extract.extract_circuit(g)
            except Exception:
                from pyzx.extract import extract_circuit
                out = extract_circuit(g)
            out_qc = self._pyzx_to_qiskit(out)
            out_qc = self._cleanup_qiskit(out_qc)
            after = self._circuit_metrics(out_qc)
            self._log(f"opt block {label}: after={after}")

            if sub_qc.num_qubits <= self.semantic_check_qubits and not self._safe_equiv(sub_qc, out_qc, label):
                self._log(f"opt block {label}: LOCAL SEMANTIC FAILURE; rejecting")
                return sub_qc

            if self._better_metrics(before, after):
                self._log(f"opt block {label}: accepted")
                return out_qc

            self._log(f"opt block {label}: rejected by metrics")
            return sub_qc
        except Exception as exc:
            self._log(f"opt block {label}: exception {exc!r}")
            return sub_qc

    # ------------------------------------------------------------------
    # Rebuild whole circuit with optimized non-contiguous blocks
    # ------------------------------------------------------------------

    def _rebuild_with_blocks(self, qc: QuantumCircuit, blocks: Sequence[InteractionBlock]) -> QuantumCircuit:
        info = self._instruction_summary(qc)
        by_start = {b.start: b for b in blocks}
        skip_indices = {i for b in blocks for i in b.indices[1:]}
        replacement_cache: Dict[int, QuantumCircuit] = {}

        for block_id, block in enumerate(blocks):
            sub, _, _ = self._build_subcircuit_from_indices(qc, info, block.indices)
            replacement_cache[block.start] = self._optimize_subcircuit(sub, block.stats, label=f"block#{block_id}@{block.start}")

        rebuilt = QuantumCircuit(qc.num_qubits)
        for idx, inst in enumerate(qc.data):
            if idx in by_start:
                repl = replacement_cache[idx]
                block = by_start[idx]
                block_qubits = list(block.qubits)
                self._log(f"rebuild replacing span={block.span} indices={block.indices} with {len(repl.data)} ops")
                for repl_inst in repl.data:
                    op = repl_inst.operation if hasattr(repl_inst, "operation") else repl_inst[0]
                    qargs = repl_inst.qubits if hasattr(repl_inst, "qubits") else repl_inst[1]
                    cargs = repl_inst.clbits if hasattr(repl_inst, "clbits") else repl_inst[2]
                    mapped_qargs = [rebuilt.qubits[block_qubits[q._index]] for q in qargs]
                    rebuilt.append(op.copy(), mapped_qargs, list(cargs))
                continue
            if idx in skip_indices:
                continue
            op = inst.operation if hasattr(inst, "operation") else inst[0]
            qargs = inst.qubits if hasattr(inst, "qubits") else inst[1]
            cargs = inst.clbits if hasattr(inst, "clbits") else inst[2]
            rebuilt.append(op.copy(), list(qargs), list(cargs))
        return rebuilt

    # ------------------------------------------------------------------
    # Main optimization loop on Qiskit circuits
    # ------------------------------------------------------------------

    def _optimize_qiskit_by_interaction_blocks(self, qc: QuantumCircuit, *, rounds: int, min_qubits: int, max_qubits: int, min_instr: int, max_instr: int, max_blocks: int, topo, stage: str) -> QuantumCircuit:
        """Optimize only if at least one interaction block is selected.

        Critical invariant for debugging/benchmarking:
        if no block is selected in a round, this function must behave as a strict no-op
        and return the exact current circuit object unchanged.
        """
        current = qc
        changed_any = False

        for round_idx in range(rounds):
            self._log(f"{stage} round {round_idx}: current metrics={self._circuit_metrics(current)}")
            blocks = self._select_interaction_blocks(
                current,
                min_qubits=min_qubits,
                max_qubits=max_qubits,
                min_instr=min_instr,
                max_instr=max_instr,
                max_blocks=max_blocks,
            )
            if not blocks:
                self._log(f"{stage} round {round_idx}: no blocks")
                return current if changed_any else qc

            before = self._circuit_metrics(current)
            rebuilt = self._rebuild_with_blocks(current, blocks)
            rebuilt = self._cleanup_qiskit(rebuilt)
            after = self._circuit_metrics(rebuilt)
            self._log(f"{stage} round {round_idx}: rebuilt metrics={after}")

            if topo is not None and not self._topology_ok(rebuilt, topo):
                self._log(f"{stage} round {round_idx}: TOPOLOGY FAILURE; rejecting round")
                return current if changed_any else qc

            if current.num_qubits <= self.semantic_check_qubits and not self._safe_equiv(current, rebuilt, f"{stage}-round-{round_idx}"):
                self._log(f"{stage} round {round_idx}: GLOBAL SEMANTIC FAILURE; rejecting round")
                return current if changed_any else qc

            if not self._better_metrics(before, after):
                self._log(f"{stage} round {round_idx}: no metric gain")
                return current if changed_any else qc

            current = rebuilt
            changed_any = True

        return current if changed_any else qc


__all__ = ["ZXGlobalPass", "InteractionBlock"]
