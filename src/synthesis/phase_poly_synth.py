"""Topology-aware phase-polynomial synthesis.

Implements a do/undo synthesis with remote CX ladders (for parity terms)
and SWAP-based Gaussian elimination (for final parity).

Components:
    steiner_tree_approx  — ratio-2 Steiner tree approximation
    PhasePolynomial      — extract & synthesize {CX, RZ} blocks
    extract_blocks       — split a Circuit into phase-poly blocks + passthrough
    topo_synth_pass      — top-level pass for the Transpiler
"""
from __future__ import annotations

import logging
from collections import deque

import networkx as nx
import numpy as np

from src.core.circuit import Circuit
from src.core.gate import CX, RZ
from src.core.operation import Op, OpList

logger = logging.getLogger(__name__)


class SynthesisError(RuntimeError):
    """Raised when phase-polynomial synthesis cannot satisfy all parities."""


# ======================================================================
# A. Steiner tree approximation (ratio 2)
# ======================================================================

def steiner_tree_approx(G: nx.Graph, terminals: set[int]) -> nx.Graph:
    """Return a ratio-2 approximate Steiner tree of *G* spanning *terminals*.

    Every edge of the returned tree is an edge of *G*.
    """
    terminals = set(terminals)
    if not terminals:
        return nx.Graph()
    if len(terminals) == 1:
        t = nx.Graph()
        t.add_node(next(iter(terminals)))
        return t
    if len(terminals) == 2:
        u, v = terminals
        path = nx.shortest_path(G, u, v)
        t = nx.Graph()
        nx.add_path(t, path)
        return t

    term_list = sorted(terminals)
    K = nx.Graph()
    sp_cache: dict[tuple[int, int], list[int]] = {}
    for i, u in enumerate(term_list):
        for v in term_list[i + 1:]:
            path = nx.shortest_path(G, u, v)
            sp_cache[(u, v)] = path
            sp_cache[(v, u)] = list(reversed(path))
            K.add_edge(u, v, weight=len(path) - 1)

    mst_K = nx.minimum_spanning_tree(K)

    sub = nx.Graph()
    for u, v in mst_K.edges():
        path = sp_cache.get((u, v)) or nx.shortest_path(G, u, v)
        nx.add_path(sub, path)

    mst_sub = nx.minimum_spanning_tree(sub)

    tree = mst_sub.copy()
    changed = True
    while changed:
        changed = False
        leaves = [n for n in tree.nodes() if tree.degree(n) == 1
                  and n not in terminals]
        for leaf in leaves:
            tree.remove_node(leaf)
            changed = True

    return tree


# ======================================================================
# Helper: remote CX via ladder pattern
# ======================================================================

def _remote_cx_ladder(
    source_global: int,
    target_global: int,
    coupling_graph: nx.Graph,
) -> list[tuple[str, list[int], list[float]]]:
    """Emit CX gates implementing CX(source, target) on *coupling_graph*.

    Uses the "ladder up / ladder down" pattern:
        path = [target, v1, v2, …, source]
        up:   CX(v1, target), CX(v2, v1), …, CX(source, v_{k-1})
        down: CX(v_{k-1}, v_{k-2}), …, CX(v1, target)

    All emitted CX are on coupling edges.  The net effect on the parity
    matrix is P[target] ^= P[source] (the *original* value of the source
    row), regardless of intermediate corruption.  Proven correct when
    source qubits are processed in order of increasing distance from
    target (closest first).

    Cost: 2k − 1 CX for a path of length k.
    """
    if source_global == target_global:
        return []

    path = nx.shortest_path(coupling_graph, target_global, source_global)
    k = len(path) - 1
    if k == 0:
        return []

    result: list[tuple[str, list[int], list[float]]] = []
    # Ladder up
    for i in range(k):
        result.append(("cx", [path[i + 1], path[i]], []))
    # Ladder down
    for i in range(k - 2, -1, -1):
        result.append(("cx", [path[i + 1], path[i]], []))
    return result


# ======================================================================
# Helper: SWAP-based remote CX (clean, no corruption)
# ======================================================================

def _swap_based_remote_cx(
    control_global: int,
    target_global: int,
    coupling_graph: nx.Graph,
) -> list[tuple[str, list[int], list[float]]]:
    """Emit CX(control, target) via SWAP routing.

    All CX are on coupling edges.  Intermediate qubits are fully restored
    (SWAPs are undone), so no corruption propagates to subsequent operations.

    Cost: 6(d−1) + 1 CX for distance d.
    """
    if control_global == target_global:
        return []
    if (coupling_graph.has_edge(control_global, target_global)
            or coupling_graph.has_edge(target_global, control_global)):
        return [("cx", [control_global, target_global], [])]

    path = nx.shortest_path(coupling_graph, control_global, target_global)
    result: list[tuple[str, list[int], list[float]]] = []

    # Forward SWAPs: move control from path[0] toward path[-2]
    for i in range(len(path) - 2):
        a, b = path[i], path[i + 1]
        # SWAP(a, b) = CX(a,b) · CX(b,a) · CX(a,b)
        result.append(("cx", [a, b], []))
        result.append(("cx", [b, a], []))
        result.append(("cx", [a, b], []))

    # CX between the moved control and target (now adjacent)
    result.append(("cx", [path[-2], path[-1]], []))

    # Backward SWAPs: restore positions
    for i in range(len(path) - 3, -1, -1):
        a, b = path[i], path[i + 1]
        result.append(("cx", [a, b], []))
        result.append(("cx", [b, a], []))
        result.append(("cx", [a, b], []))

    return result


# ======================================================================
# Gray-Synth helpers
# ======================================================================

def _find_best_gray_cx(
    P: np.ndarray,
    remaining: set[int],
    parities: list[tuple[np.ndarray, float]],
    local_edges: list[tuple[int, int]],
    n: int,
    final_parity: np.ndarray | None = None,
) -> tuple[int, int] | None:
    """Find the CX on a coupling edge that best advances remaining parities.

    Returns (ctrl_local, tgt_local) or None if no direct edge helps.
    """
    # Precompute per-parity: dist_before and per-row Hamming distances
    rem_list = list(remaining)
    targets = [parities[idx][0] for idx in rem_list]
    n_rem = len(rem_list)

    # hamming_matrix[q][i] = Hamming distance between P[q] and targets[i]
    # Using vectorized numpy for speed
    P_3d = P[:, np.newaxis, :]           # (n, 1, n)
    T_2d = np.array(targets)             # (n_rem, n)
    T_3d = T_2d[np.newaxis, :, :]       # (1, n_rem, n)
    hamming_all = np.sum(P_3d != T_3d, axis=2)  # (n, n_rem)

    dist_before = hamming_all.min(axis=0)  # (n_rem,) — best row per parity

    # Precompute dist_excl for each possible tgt_l (avoids np.delete in loop)
    # dist_excl_cache[tgt_l] = min over q != tgt_l of hamming_all[q]
    # Use sorted top-2 approach: for each parity, store the two smallest
    # Hamming distances and their row indices
    min1_val = hamming_all.min(axis=0)  # (n_rem,)
    min1_row = hamming_all.argmin(axis=0)  # (n_rem,)
    # Second minimum: mask the first
    hamming_masked = hamming_all.copy()
    hamming_masked[min1_row, np.arange(n_rem)] = n + 1
    min2_val = hamming_masked.min(axis=0)  # (n_rem,)

    best: tuple[int, int] | None = None
    best_score = 0
    best_fp_red = float("-inf")
    best_total_dist = float("inf")

    for ctrl_l, tgt_l in local_edges:
        P_tgt_new = (P[tgt_l] + P[ctrl_l]) % 2

        new_ham = np.sum(P_tgt_new[np.newaxis, :] != T_2d, axis=1)  # (n_rem,)

        # dist_excl_tgt = min over q != tgt_l
        # If tgt_l was the argmin, use min2; otherwise use min1
        is_argmin = min1_row == tgt_l
        dist_excl = np.where(is_argmin, min2_val, min1_val)
        dist_after = np.minimum(dist_excl, new_ham)

        improved = dist_after < dist_before
        satisfied = dist_after == 0
        score = int(np.sum(improved)) + n * int(np.sum(satisfied))
        total_dist = int(np.sum(dist_after))

        # Joint optimization: final_parity progress (tie-breaker)
        if final_parity is not None:
            fp_before = int(np.sum(P[tgt_l] != final_parity[tgt_l]))
            fp_after = int(np.sum(P_tgt_new != final_parity[tgt_l]))
            fp_red = fp_before - fp_after
        else:
            fp_red = 0

        if score > best_score:
            best_score = score
            best_fp_red = fp_red
            best_total_dist = total_dist
            best = (ctrl_l, tgt_l)
        elif score == best_score and score > 0:
            if (fp_red > best_fp_red
                    or (fp_red == best_fp_red
                        and total_dist < best_total_dist)):
                best_fp_red = fp_red
                best_total_dist = total_dist
                best = (ctrl_l, tgt_l)

    return best if best_score > 0 else None


def _gray_synth_fallback(
    P: np.ndarray,
    remaining: set[int],
    parities: list[tuple[np.ndarray, float]],
    coupling_graph: nx.Graph,
    qmap: dict[int, int],
    inv_map: dict[int, int],
    n: int,
    block_subgraph: nx.Graph | None = None,
) -> tuple[int, int] | None:
    """Fallback when no direct coupling edge makes progress.

    Uses block-subgraph pathfinding (paths only traverse block qubits)
    and evaluates multiple candidate first-hop CX, selecting the one
    that best reduces Hamming distances across remaining parities.
    """
    # Find the parity with smallest Hamming distance to any row of P
    best_idx = None
    best_q = 0
    best_dist = n + 1
    for idx in remaining:
        target_p = parities[idx][0]
        for q in range(n):
            d = int(np.sum(P[q] != target_p))
            if d < best_dist:
                best_dist = d
                best_q = q
                best_idx = idx

    if best_idx is None:
        return None

    target_p = parities[best_idx][0]
    diff = (P[best_q] + target_p) % 2  # XOR
    diff_locals = [j for j in range(n) if diff[j]]
    if not diff_locals:
        return None

    # Use block subgraph for pathfinding (guarantees all hops are block qubits)
    path_graph = block_subgraph if block_subgraph is not None else coupling_graph

    # Collect candidate first-hop CX from all diff qubits
    candidates: set[tuple[int, int]] = set()
    for j in diff_locals:
        try:
            path = nx.shortest_path(path_graph, qmap[j], qmap[best_q])
        except nx.NetworkXNoPath:
            continue
        if len(path) >= 2:
            u_l, v_l = inv_map[path[0]], inv_map[path[1]]
            candidates.add((u_l, v_l))
            candidates.add((v_l, u_l))  # also try reverse direction

    if not candidates:
        return None

    # Score each candidate using vectorized Hamming distance reduction
    rem_list = list(remaining)
    targets_arr = np.array([parities[idx][0] for idx in rem_list])
    n_rem = len(rem_list)
    P_3d = P[:, np.newaxis, :]
    T_3d = targets_arr[np.newaxis, :, :]
    ham_all = np.sum(P_3d != T_3d, axis=2)  # (n, n_rem)
    dist_before = ham_all.min(axis=0)  # (n_rem,)
    min1_row = ham_all.argmin(axis=0)
    ham_masked = ham_all.copy()
    ham_masked[min1_row, np.arange(n_rem)] = n + 1
    min2_val = ham_masked.min(axis=0)

    best_cx: tuple[int, int] | None = None
    best_total_reduction = float("-inf")

    for ctrl_l, tgt_l in candidates:
        P_tgt_new = (P[tgt_l] + P[ctrl_l]) % 2
        new_ham = np.sum(P_tgt_new[np.newaxis, :] != targets_arr, axis=1)

        is_argmin = min1_row == tgt_l
        dist_excl = np.where(is_argmin, min2_val, dist_before)
        dist_after = np.minimum(dist_excl, new_ham)

        total_reduction = int(np.sum(dist_before - dist_after))
        if total_reduction > best_total_reduction:
            best_total_reduction = total_reduction
            best_cx = (ctrl_l, tgt_l)

    return best_cx


def _focused_satisfy_parity(
    P: np.ndarray,
    target_p: np.ndarray,
    local_edges: list[tuple[int, int]],
    block_subgraph: nx.Graph,
    qmap: dict[int, int],
    inv_map: dict[int, int],
    n: int,
    output: list[tuple[str, list[int], list[float]]],
    max_iter: int,
) -> bool:
    """Try to make some row of P equal *target_p* using focused CX.

    Focuses all CX selection on a single target parity, unlike the main
    Gray-Synth loop which balances all remaining parities.

    Returns True if successful (some row matches), False if stuck.
    Emits CX into *output* and mutates *P* in-place.
    """
    for _ in range(max_iter):
        # Check if any row already matches
        for q in range(n):
            if np.array_equal(P[q], target_p):
                return True

        # Closest row and its Hamming distance
        best_q = 0
        min_dist = n + 1
        for q in range(n):
            d = int(np.sum(P[q] != target_p))
            if d < min_dist:
                min_dist = d
                best_q = q

        # Find best CX on a local edge for this specific parity
        best_cx = None
        best_reduction = 0

        for ctrl_l, tgt_l in local_edges:
            P_tgt_new = (P[tgt_l] + P[ctrl_l]) % 2
            d_new = int(np.sum(P_tgt_new != target_p))
            # Min distance after: check new tgt row + unchanged rows
            dist_after = d_new
            for q in range(n):
                if q != tgt_l:
                    d = int(np.sum(P[q] != target_p))
                    if d < dist_after:
                        dist_after = d
            reduction = min_dist - dist_after
            if reduction > best_reduction:
                best_reduction = reduction
                best_cx = (ctrl_l, tgt_l)

        if best_cx is not None and best_reduction > 0:
            ctrl_l, tgt_l = best_cx
            output.append(("cx", [qmap[ctrl_l], qmap[tgt_l]], []))
            P[tgt_l] = (P[tgt_l] + P[ctrl_l]) % 2
            continue

        # Fallback: try candidates from block-subgraph paths
        diff = (P[best_q] + target_p) % 2
        diff_locals = [j for j in range(n) if diff[j]]
        fb_cx = None
        fb_reduction = float("-inf")
        for j in diff_locals:
            try:
                path = nx.shortest_path(block_subgraph, qmap[j], qmap[best_q])
            except nx.NetworkXNoPath:
                continue
            if len(path) < 2:
                continue
            for cl, tl in [(inv_map[path[0]], inv_map[path[1]]),
                           (inv_map[path[1]], inv_map[path[0]])]:
                P_tgt_new = (P[tl] + P[cl]) % 2
                d_new = int(np.sum(P_tgt_new != target_p))
                dist_after = d_new
                for q in range(n):
                    if q != tl:
                        d = int(np.sum(P[q] != target_p))
                        if d < dist_after:
                            dist_after = d
                reduction = min_dist - dist_after
                if reduction > fb_reduction:
                    fb_reduction = reduction
                    fb_cx = (cl, tl)

        if fb_cx is not None:
            ctrl_l, tgt_l = fb_cx
            output.append(("cx", [qmap[ctrl_l], qmap[tgt_l]], []))
            P[tgt_l] = (P[tgt_l] + P[ctrl_l]) % 2
        else:
            return False  # truly stuck

    # Check once more after max iterations
    for q in range(n):
        if np.array_equal(P[q], target_p):
            return True
    return False


def _greedy_final_parity(
    P: np.ndarray,
    target: np.ndarray,
    coupling_graph: nx.Graph,
    qmap: dict[int, int],
    inv_map: dict[int, int],
    local_edges: list[tuple[int, int]],
    n: int,
) -> list[tuple[str, list[int], list[float]]]:
    """Transform P into target using greedy CX on coupling edges.

    Falls back to SWAP-based Gaussian elimination for residual bits.
    """
    P = P.copy()
    output: list[tuple[str, list[int], list[float]]] = []

    if np.array_equal(P, target):
        return output

    max_iter = n * n * 10
    for _ in range(max_iter):
        if np.array_equal(P, target):
            break

        best_cx = None
        best_reduction = 0
        dist_before = int(np.sum(P != target))

        for ctrl_l, tgt_l in local_edges:
            P_test_tgt = (P[tgt_l] + P[ctrl_l]) % 2
            # Only row tgt_l changes
            diff_before_row = int(np.sum(P[tgt_l] != target[tgt_l]))
            diff_after_row = int(np.sum(P_test_tgt != target[tgt_l]))
            reduction = diff_before_row - diff_after_row

            if reduction > best_reduction:
                best_reduction = reduction
                best_cx = (ctrl_l, tgt_l)

        if best_cx is None or best_reduction <= 0:
            break

        ctrl_l, tgt_l = best_cx
        output.append(("cx", [qmap[ctrl_l], qmap[tgt_l]], []))
        P[tgt_l] = (P[tgt_l] + P[ctrl_l]) % 2

    # Fallback: SWAP-based Gaussian elimination for any remaining differences
    if not np.array_equal(P, target):
        output.extend(
            _gaussian_final_parity_fallback(P, target, coupling_graph, qmap, n)
        )

    return output


def _gaussian_final_parity_fallback(
    current: np.ndarray,
    target: np.ndarray,
    coupling_graph: nx.Graph,
    qmap: dict[int, int],
    n: int,
) -> list[tuple[str, list[int], list[float]]]:
    """Fallback: Gaussian elimination with SWAP routing for residual bits."""
    current = current.copy()
    output: list[tuple[str, list[int], list[float]]] = []

    for j in range(n):
        for i in range(j + 1, n):
            if target[i][j] != current[i][j]:
                output.extend(
                    _swap_based_remote_cx(qmap[j], qmap[i], coupling_graph)
                )
                current[i] = (current[i] + current[j]) % 2

    for j in range(n - 1, -1, -1):
        for i in range(j):
            if target[i][j] != current[i][j]:
                output.extend(
                    _swap_based_remote_cx(qmap[j], qmap[i], coupling_graph)
                )
                current[i] = (current[i] + current[j]) % 2

    return output


# ======================================================================
# B. PhasePolynomial
# ======================================================================

class PhasePolynomial:
    """Representation of a {CX, RZ} sub-circuit as a phase polynomial.

    Attributes
    ----------
    n_qubits      : number of local qubits in the block
    qubit_map     : {local_index: global_qubit}
    parities      : list of (binary_vector, theta)
    final_parity  : n×n GF(2) matrix (the residual linear map after all gates)
    """

    def __init__(self, n_qubits: int, qubit_map: dict[int, int]):
        self.n_qubits = n_qubits
        self.qubit_map = qubit_map
        self.parities: list[tuple[np.ndarray, float]] = []
        self.final_parity: np.ndarray = np.eye(n_qubits, dtype=int)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @staticmethod
    def from_gate_sequence(
        gates: list[tuple[str, list[int], list[float]]],
        qubit_map: dict[int, int],
    ) -> "PhasePolynomial":
        """Build from a gate list.

        *gates* : ('cx', [ctrl, tgt], [])  or  ('rz', [q], [theta])
        *qubit_map* : {local_index: global_qubit}
        """
        n = len(qubit_map)
        pp = PhasePolynomial(n, qubit_map)
        inv_map: dict[int, int] = {g: l for l, g in qubit_map.items()}

        P = np.eye(n, dtype=int)

        for gtype, qubits, params in gates:
            if gtype == "cx":
                c_local = inv_map[qubits[0]]
                t_local = inv_map[qubits[1]]
                P[t_local] = (P[t_local] + P[c_local]) % 2
            elif gtype == "rz":
                q_local = inv_map[qubits[0]]
                pp.parities.append((P[q_local].copy(), params[0]))

        pp.final_parity = P.copy()
        return pp

    # ------------------------------------------------------------------
    # Synthesis — Gray-Synth (Amy et al. 2018), topology-aware
    # ------------------------------------------------------------------

    def synthesize(
        self, coupling_graph: nx.Graph,
    ) -> list[tuple[str, list[int], list[float]]]:
        """Synthesize the phase polynomial onto *coupling_graph*.

        Returns a gate list where **every CX is on a coupling edge**.

        Algorithm — Gray-Synth (topology-constrained)
        ----------------------------------------------
        Maintains a global parity matrix P (starts at identity).
        At each step, either:
          - emits an RZ for a parity that is already satisfied by some
            row of P, or
          - emits the best CX (on a coupling edge) that makes progress
            toward satisfying the most remaining parities.

        After all parities are emitted, transforms P into final_parity
        using greedy topology-constrained Gaussian elimination.
        """
        n = self.n_qubits
        qmap = self.qubit_map
        inv_map: dict[int, int] = {g: l for l, g in qmap.items()}
        output: list[tuple[str, list[int], list[float]]] = []

        P = np.eye(n, dtype=int)
        remaining = set(range(len(self.parities)))

        # Pre-check: block qubits must form a connected subgraph.
        # If disconnected, parities spanning separate components can
        # never be satisfied — reject immediately.
        block_globals = sorted(qmap.values())
        block_subgraph = coupling_graph.subgraph(block_globals)
        if not nx.is_connected(block_subgraph):
            raise SynthesisError(
                f"Block qubits {block_globals} are disconnected in coupling "
                f"graph ({nx.number_connected_components(block_subgraph)} "
                f"components) — cannot synthesize"
            )

        # Collect coupling edges that involve block qubits (local indices)
        local_edges: list[tuple[int, int]] = []
        for u_g, v_g in coupling_graph.edges():
            if u_g in inv_map and v_g in inv_map:
                u_l, v_l = inv_map[u_g], inv_map[v_g]
                local_edges.append((u_l, v_l))
                local_edges.append((v_l, u_l))

        max_iterations = n * n * len(self.parities) + n * n * 10
        iteration = 0

        while remaining and iteration < max_iterations:
            iteration += 1

            # 1. Emit any parities that are already satisfied
            emitted = True
            while emitted:
                emitted = False
                for idx in list(remaining):
                    target_p, theta = self.parities[idx]
                    for q in range(n):
                        if np.array_equal(P[q], target_p):
                            output.append(("rz", [qmap[q]], [theta]))
                            remaining.discard(idx)
                            emitted = True
                            break

            if not remaining:
                break

            # 2. Find the best CX on a coupling edge
            best_cx = _find_best_gray_cx(
                P, remaining, self.parities, local_edges, n,
                final_parity=self.final_parity,
            )

            if best_cx is not None:
                ctrl_l, tgt_l = best_cx
                output.append(("cx", [qmap[ctrl_l], qmap[tgt_l]], []))
                P[tgt_l] = (P[tgt_l] + P[ctrl_l]) % 2
            else:
                # Fallback: route toward the closest unsatisfied parity
                fb = _gray_synth_fallback(
                    P, remaining, self.parities, coupling_graph, qmap, inv_map, n,
                    block_subgraph=block_subgraph,
                )
                if fb is not None:
                    ctrl_l, tgt_l = fb
                    output.append(("cx", [qmap[ctrl_l], qmap[tgt_l]], []))
                    P[tgt_l] = (P[tgt_l] + P[ctrl_l]) % 2
                else:
                    break  # no progress possible

        # --- Focused fallback: satisfy remaining parities one by one ---
        if remaining:
            focused_order = sorted(remaining, key=lambda i: min(
                int(np.sum(P[q] != self.parities[i][0])) for q in range(n)
            ))
            for idx in focused_order:
                target_p, theta = self.parities[idx]
                if _focused_satisfy_parity(
                    P, target_p, local_edges, block_subgraph,
                    qmap, inv_map, n, output, max_iter=n * n * 5,
                ):
                    for q in range(n):
                        if np.array_equal(P[q], target_p):
                            output.append(("rz", [qmap[q]], [theta]))
                            remaining.discard(idx)
                            break

        # Post-check: all parities must have been satisfied.
        # If any remain, the synthesis is semantically incorrect
        # (RZ gates would be silently dropped).  Reject the block.
        if remaining:
            unsatisfied = sorted(remaining)
            raise SynthesisError(
                f"{len(unsatisfied)} unsatisfied parities after Gray-Synth "
                f"(indices {unsatisfied}) — rejecting block to avoid "
                f"dropping RZ gates"
            )

        # --- Phase 2: final parity (P -> self.final_parity) ---
        output.extend(
            _greedy_final_parity(P, self.final_parity, coupling_graph,
                                 qmap, inv_map, local_edges, n)
        )

        return output


# ======================================================================
# C. extract_blocks
# ======================================================================

def extract_blocks(
    circuit: Circuit,
) -> list[tuple[str, list, set[int] | None]]:
    """Split *circuit* into phase-polynomial blocks and passthrough gates.

    Returns a list of:
      ('phase_block', gate_list, qubit_set)   — blocks with ≥ 2 CX
      ('passthrough', gate_list, None)         — everything else
    """
    ops = list(circuit.ops)
    result: list[tuple[str, list, set[int] | None]] = []
    current_block: list[Op] = []
    current_qubits: set[int] = set()

    def _flush_block():
        if not current_block:
            return
        n_cx = sum(1 for op in current_block if isinstance(op.get_gate(), CX))
        if n_cx >= 2:
            result.append(("phase_block", list(current_block), set(current_qubits)))
        else:
            result.append(("passthrough", list(current_block), None))

    for op in ops:
        gate = op.get_gate()
        if isinstance(gate, (CX, RZ)):
            current_block.append(op)
            for q in op.get_qubits():
                current_qubits.add(q)
        else:
            _flush_block()
            current_block = []
            current_qubits = set()
            result.append(("passthrough", [op], None))

    _flush_block()
    return result


# ======================================================================
# D. topo_synth_pass
# ======================================================================

def _estimate_routed_cx(gate_list: list[Op], coupling_graph: nx.Graph) -> int:
    """Estimate CX count after HAIL/SABRE routing of the original block.

    Heuristic: each non-adjacent CX costs 1 + 3*(d-1) where d is the
    shortest-path distance (1 SWAP = 3 CX, ~(d-1) SWAPs on average).
    This is a conservative under-estimate so the guard rejects synthesis
    that is clearly worse than routing.
    """
    total = 0
    for op in gate_list:
        if isinstance(op.get_gate(), CX):
            qs = op.get_qubits()
            if (coupling_graph.has_edge(qs[0], qs[1])
                    or coupling_graph.has_edge(qs[1], qs[0])):
                total += 1
            else:
                try:
                    d = nx.shortest_path_length(coupling_graph, qs[0], qs[1])
                except nx.NetworkXNoPath:
                    d = 10  # fallback
                total += 1 + 3 * (d - 1)
    return total


def topo_synth_pass(
    circuit: Circuit,
    coupling_graph: nx.Graph,
) -> tuple[Circuit, bool]:
    """Top-level pass: topology-aware phase-polynomial synthesis.

    Returns (new_circuit, has_residual) where *has_residual* is True if
    some 2-qubit gates may still violate the coupling constraints.
    """
    blocks = extract_blocks(circuit)
    new_ops: list[Op] = []
    has_residual = False

    for btype, gate_list, qubit_set in blocks:
        if btype == "passthrough":
            new_ops.extend(gate_list)
            for op in gate_list:
                if op.get_gate().NQUBITS == 2:
                    qs = op.get_qubits()
                    if not coupling_graph.has_edge(qs[0], qs[1]):
                        has_residual = True
            continue

        # phase_block — synthesize
        sorted_qubits = sorted(qubit_set)
        qubit_map = {i: q for i, q in enumerate(sorted_qubits)}

        gate_tuples: list[tuple[str, list[int], list[float]]] = []
        for op in gate_list:
            gate = op.get_gate()
            qs = op.get_qubits()
            if isinstance(gate, CX):
                gate_tuples.append(("cx", list(qs), []))
            elif isinstance(gate, RZ):
                gate_tuples.append(("rz", list(qs), [gate.theta]))

        pp = PhasePolynomial.from_gate_sequence(gate_tuples, qubit_map)

        try:
            synth_gates = pp.synthesize(coupling_graph)
        except SynthesisError as e:
            logger.warning("Synthesis failed for block: %s — keeping original", e)
            new_ops.extend(gate_list)
            has_residual = True
            continue

        # Guard: compare against estimated routed cost
        synth_cx = sum(1 for g in synth_gates if g[0] == "cx")
        estimated_routed = _estimate_routed_cx(gate_list, coupling_graph)

        if synth_cx <= estimated_routed:
            for gtype, qs, params in synth_gates:
                if gtype == "cx":
                    new_ops.append(Op(CX(), qs[0], qs[1]))
                elif gtype == "rz":
                    new_ops.append(Op(RZ(params[0]), qs[0]))
        else:
            logger.info(
                "Guard: synth CX=%d > estimated routed CX=%d — keeping original",
                synth_cx, estimated_routed,
            )
            new_ops.extend(gate_list)
            for op in gate_list:
                if op.get_gate().NQUBITS == 2:
                    qs = op.get_qubits()
                    if not coupling_graph.has_edge(qs[0], qs[1]):
                        has_residual = True

    new_circuit = Circuit(circuit.nbqubits, circuit.topo)
    new_circuit.in_map = circuit.in_map.copy()
    new_circuit.out_map = circuit.out_map.copy()
    oplist = OpList(circuit.nbqubits)
    for op in new_ops:
        oplist.append(op)
    new_circuit.ops = oplist

    return new_circuit, has_residual
