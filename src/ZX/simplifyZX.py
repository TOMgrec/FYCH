# PyZX - Python library for quantum circuit rewriting
#        and optimization using the ZX-calculus
# Copyright (C) 2018 - Aleks Kissinger and John van de Wetering
#
# Modifications (project FYCH_Léo):
# - Accepts an `AnnotatedZX` wrapper (see src/ZX/zx_and_data_v2.py) in simplification passes
# - Keeps vertex annotations consistent across rewrites (spider/pivot/lcomp mainly)

"""ZX-diagram simplification strategies (PyZX fork).

This module is largely based on `pyzx.simplify`, with small adaptations so that
it can operate on either:
- a raw `pyzx.graph.base.BaseGraph`, or
- an `AnnotatedZX` wrapper carrying a `.g` graph + `.store` annotation payloads.

The public API mirrors PyZX's simplify module.
"""

from __future__ import annotations

import logging
import itertools

# R4: structured logging replaces print()
logger = logging.getLogger(__name__)
from dataclasses import dataclass
from functools import reduce
from typing import Any, Callable, Dict, Generic, List, Optional, Set, Tuple, Union, cast

import pyzx as zx
from pyzx.circuit import Circuit
from pyzx.graph.base import BaseGraph, ET, VT
# fix P2: explicit imports instead of wildcard from pyzx.rules
from pyzx.rules import (
    MatchObject,
    RewriteOutputType,
    # rewrite functions
    spider,
    remove_ids,
    pivot,
    lcomp,
    bialg,
    merge_phase_gadgets,
    apply_supplementarity,
    apply_copy,
    # match functions
    match_spider_parallel,
    match_ids_parallel,
    match_pivot_parallel,
    match_pivot_gadget,
    match_pivot_boundary,
    match_lcomp_parallel,
    match_bialg_parallel,
    match_phase_gadgets,
    match_supplementarity,
    match_copy,
)
from pyzx.utils import EdgeType, VertexType, phase_is_clifford, toggle_edge, vertex_is_zx


__all__ = ['bialg_simp','spider_simp', 'id_simp', 'phase_free_simp', 'pivot_simp',
        'pivot_gadget_simp', 'pivot_boundary_simp', 'gadget_simp',
        'lcomp_simp', 'clifford_simp', 'tcount', 'to_gh', 'to_rg',
        'full_reduce', 'teleport_reduce', 'reduce_scalar', 'supplementarity_simp',
        'to_clifford_normal_form_graph', 'to_graph_like', 'is_graph_like',
        'ZXSimplifyConfig', 'adaptive_reduce', 'iterative_full_reduce']


# ---------------------------------------------------------------------------
# A1: Adaptive simplification configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ZXSimplifyConfig:
    """Tunable thresholds for :func:`adaptive_reduce`.

    The adaptive strategy inspects the graph profile (T-gate ratio,
    Clifford ratio, edge density) and chooses the simplification order
    that is expected to yield the best reduction for that profile.
    """
    # T-gate ratio threshold: if #non-Clifford / #vertices > this, prioritize gadgets
    t_ratio_high: float = 0.25
    # Clifford ratio threshold: if #Clifford / #vertices > this, prioritize clifford_simp
    clifford_ratio_high: float = 0.60
    # Edge density threshold: if #edges / #vertices > this, prioritize pivot before lcomp
    density_threshold: float = 2.5
    # Maximum iterations for the outer adaptive loop
    max_iterations: int = 10
    # Enable supplementarity pass for high-T circuits
    enable_supplementarity: bool = True


DEFAULT_SIMPLIFY_CONFIG = ZXSimplifyConfig()

# ---- detection AnnotatedZX sans import cyclique
def _is_annotatedzx(obj: Any) -> bool:
    return hasattr(obj, "g") and hasattr(obj, "store") and hasattr(obj, "get_ann") and hasattr(obj, "set_ann")

def _ax_graph(g: Union[BaseGraph[VT,ET], Any]) -> BaseGraph[VT,ET]:
    return cast(BaseGraph[VT,ET], g.g if _is_annotatedzx(g) else g)

def _cleanup_removed_annotations(ax: Any, rem_verts: List[int], *, delete_payload: bool = False) -> None:
    # IMPORTANT: delete_payload=False par défaut (car ann_id peut être partagé après move)
    for v in rem_verts:
        try:
            aid = ax._ann_id(v)
        except Exception:
            aid = None
        if aid is not None:
            # detach from vertex
            ax._set_ann_id(v, None)
            if delete_payload:
                ax.store.pop(aid, None)

def _apply_spider_fuse_annotation_policy(ax: Any, keep: int, removed: int) -> None:
    """
    Politique par défaut: si removed a une annotation et keep n'en a pas -> move.
    Si les deux ont une annotation -> on garde celle de keep (ou tu peux appeler ton hook).
    """
    ak = ax.get_ann(keep, None)
    ar = ax.get_ann(removed, None)

    if ak is None and ar is not None:
        ax.move_annotation(removed, keep)
    # sinon: keep wins (ne rien faire)
    ax._set_ann_id(removed, None)


class Stats(object):
    def __init__(self) -> None:
        self.num_rewrites: Dict[str,int] = {}
    def count_rewrites(self, rule: str, n: int) -> None:
        if rule in self.num_rewrites:
            self.num_rewrites[rule] += n
        else:
            self.num_rewrites[rule] = n
    def __str__(self) -> str:
        s = "REWRITES\n"
        nt = 0
        for r,n in self.num_rewrites.items():
            nt += n
            s += "%s %s\n" % (str(n).rjust(6),r)
        s += "%s TOTAL" % str(nt).rjust(6)
        return s


def simp(
    g: Union[BaseGraph[VT,ET], Any],   # <-- MODIF: accepte AnnotatedZX
    name: str,
    match: Callable[..., List[MatchObject]],
    rewrite: Callable[[BaseGraph[VT,ET],List[MatchObject]],RewriteOutputType[VT,ET]],
    auto_simplify_parallel_edges: bool = False,
    matchf:Optional[Union[Callable[[ET],bool], Callable[[VT],bool]]]=None,
    quiet:bool=True,
    stats:Optional[Stats]=None,
    *,
    # options annotation
    delete_removed_payload: bool = False,
    relabel_spiders_with_qubit_after: bool = False,
) -> int:

    ax = g if _is_annotatedzx(g) else None
    gx = _ax_graph(g)   # BaseGraph effectif

    auto_simp_value = gx.get_auto_simplify()
    if auto_simplify_parallel_edges:
        gx.set_auto_simplify(True)

    i = 0
    new_matches = True
    while new_matches:
        new_matches = False

        if matchf is not None:
            m = match(gx, matchf)
        else:
            m = match(gx)

        if len(m) > 0:
            i += 1
            if i == 1 and not quiet: logger.debug("%s: %d", name, len(m))
            elif not quiet: logger.debug("%s: %d", name, len(m))

            # ---- rewrite plan
            etab, rem_verts, rem_edges, check_isolated_vertices = rewrite(gx, m)
            if ax is not None and name in ("pivot_simp", "lcomp_simp"):
                rem_set = set(rem_verts)
                for v in rem_verts:
                    target = _choose_transfer_target(gx, v, rem_set)
                    try:
                        ax._call_removed_hook(name, v, target, m)
                    except Exception:
                        pass
            # ---- IMPORTANT: update annotations BEFORE removing vertices
            if ax is not None:
                if name == "spider_simp":
                    # inférer keep/removed à partir de rem_verts et des matches
                    rem_set = set(rem_verts)
                    for (v1, v2) in m:
                        r1 = v1 in rem_set
                        r2 = v2 in rem_set
                        if r1 ^ r2:
                            removed = v1 if r1 else v2
                            keep = v2 if r1 else v1

                            # 1) ton hook si tu l’as branché dans AnnotatedZX
                            try:
                                ax._call_spider_hook(keep, removed, (v1, v2))
                            except Exception:
                                pass

                            # 2) politique par défaut (si ton hook ne fait rien)
                            _apply_spider_fuse_annotation_policy(ax, keep, removed)

                else:
                    # autres règles: au minimum détacher les ann_id des sommets supprimés
                    _cleanup_removed_annotations(ax, rem_verts, delete_payload=delete_removed_payload)

            # ---- apply actual graph edits
            gx.add_edge_table(etab)
            gx.remove_edges(rem_edges)
            gx.remove_vertices(rem_verts)
            if check_isolated_vertices:
                gx.remove_isolated_vertices()

            pass  # R4: progress dot removed (was print('. '))
            new_matches = True
            if stats is not None: stats.count_rewrites(name, len(m))

    if not quiet and i > 0: logger.debug("%s completed: %d iterations", name, i)

    if auto_simplify_parallel_edges:
        gx.set_auto_simplify(auto_simp_value)

    # Optionnel: après certaines passes qui créent des sommets,
    # re-étiqueter les spiders par leur qubit actuel
    if ax is not None and relabel_spiders_with_qubit_after:
        try:
            ax.annotate_spiders_with_qubit(overwrite=False)
        except Exception:
            pass

    return i

def spider_simp(g: Union[BaseGraph[VT,ET], Any], matchf=None, quiet:bool=True, stats:Optional[Stats]=None) -> int:
    return simp(g, 'spider_simp', match_spider_parallel, spider, matchf=matchf, quiet=quiet, stats=stats)

def id_simp(g: Union[BaseGraph[VT,ET], Any], matchf=None, quiet:bool=True, stats:Optional[Stats]=None) -> int:
    return simp(g, 'id_simp', match_ids_parallel, remove_ids, matchf=matchf, quiet=quiet, stats=stats,
                delete_removed_payload=False)


def pivot_simp(g: Union[BaseGraph[VT,ET], Any], matchf:Optional[Callable[[ET],bool]]=None, quiet:bool=True, stats:Optional[Stats]=None) -> int:
    return simp(g, 'pivot_simp', match_pivot_parallel, pivot, 
                auto_simplify_parallel_edges=True, matchf=matchf, quiet=quiet, stats=stats)

def pivot_gadget_simp(g: Union[BaseGraph[VT,ET], Any], matchf:Optional[Callable[[ET],bool]]=None, quiet:bool=True, stats:Optional[Stats]=None) -> int:
    return simp(g, 'pivot_gadget_simp', match_pivot_gadget, pivot, 
                auto_simplify_parallel_edges=True, matchf=matchf, quiet=quiet, stats=stats)

def pivot_boundary_simp(g: Union[BaseGraph[VT,ET], Any], matchf:Optional[Callable[[ET],bool]]=None, quiet:bool=True, stats:Optional[Stats]=None) -> int:
    return simp(g, 'pivot_boundary_simp', match_pivot_boundary, pivot, 
                auto_simplify_parallel_edges=True, matchf=matchf, quiet=quiet, stats=stats)

def lcomp_simp(g: Union[BaseGraph[VT,ET], Any], matchf:Optional[Callable[[VT],bool]]=None, quiet:bool=True, stats:Optional[Stats]=None) -> int:
    return simp(g, 'lcomp_simp', match_lcomp_parallel, lcomp, 
                auto_simplify_parallel_edges=True, matchf=matchf, quiet=quiet, stats=stats)

def bialg_simp(g: BaseGraph[VT,ET], quiet:bool=True, stats: Optional[Stats]=None) -> int:
    return simp(g, 'bialg_simp', match_bialg_parallel, bialg, quiet=quiet, stats=stats)


def gadget_simp(g: BaseGraph[VT,ET], matchf: Optional[Callable[[VT],bool]]=None, quiet:bool=True, stats:Optional[Stats]=None) -> int:
    return simp(g, 'gadget_simp', match_phase_gadgets, merge_phase_gadgets, 
                auto_simplify_parallel_edges=True, matchf=matchf, quiet=quiet, stats=stats)

def supplementarity_simp(g: BaseGraph[VT,ET], quiet:bool=True, stats:Optional[Stats]=None) -> int:
    return simp(g, 'supplementarity_simp', match_supplementarity, apply_supplementarity, 
                auto_simplify_parallel_edges=True, quiet=quiet, stats=stats)

def copy_simp(g: BaseGraph[VT,ET], quiet:bool=True, stats:Optional[Stats]=None) -> int:
    """Copies 1-ary spiders with 0/pi phase through neighbors.
    WARNING: only use on maximally fused diagrams consisting solely of Z-spiders."""
    return simp(g, 'copy_simp', match_copy, apply_copy, quiet=quiet, stats=stats)

def phase_free_simp(g: BaseGraph[VT,ET], quiet:bool=True, stats:Optional[Stats]=None) -> int:
    '''Performs the following set of simplifications on the graph:
    spider -> bialg'''
    i1 = spider_simp(g, quiet=quiet, stats=stats)
    i2 = bialg_simp(g, quiet=quiet, stats=stats)
    return i1+i2

def basic_simp(g: BaseGraph[VT,ET], matchf: Optional[Callable[[Union[VT, ET]],bool]]=None, quiet:bool=True, stats:Optional[Stats]=None) -> int:
    """Keeps doing the simplifications ``id_simp`` and ``spider_simp`` until none of them can be applied anymore. If
    starting from a circuit, the result should still have causal flow."""
    spider_simp(g, matchf=matchf, quiet=quiet, stats=stats)
    to_gh(g)
    i = 0
    while True:
        i1 = id_simp(g, matchf=matchf, quiet=quiet, stats=stats)
        i2 = spider_simp(g, matchf=matchf, quiet=quiet, stats=stats)
        if i1+i2==0: break
        i += 1
    return i

def interior_clifford_simp(g: BaseGraph[VT,ET], matchf: Optional[Callable[[Union[VT, ET]],bool]]=None, quiet:bool=True, stats:Optional[Stats]=None) -> int:
    """Keeps doing the simplifications ``id_simp``, ``spider_simp``,
    ``pivot_simp`` and ``lcomp_simp`` until none of them can be applied anymore."""
    spider_simp(g, matchf=matchf, quiet=quiet, stats=stats)
    to_gh(g)
    i = 0
    while True:
        i1 = id_simp(g, matchf=matchf, quiet=quiet, stats=stats)
        i2 = spider_simp(g, matchf=matchf, quiet=quiet, stats=stats)
        i3 = pivot_simp(g, matchf=matchf, quiet=quiet, stats=stats)
        i4 = lcomp_simp(g, matchf=matchf, quiet=quiet, stats=stats)
        if i1+i2+i3+i4==0: break
        i += 1
    return i

def clifford_simp(g: BaseGraph[VT,ET], matchf: Optional[Callable[[Union[VT, ET]],bool]]=None, quiet:bool=True, stats:Optional[Stats]=None) -> int:
    """Keeps doing rounds of :func:`interior_clifford_simp` and
    :func:`pivot_boundary_simp` until they can't be applied anymore."""
    i = 0
    while True:
        i += interior_clifford_simp(g, matchf=matchf, quiet=quiet, stats=stats)
        i2 = pivot_boundary_simp(g, matchf=matchf, quiet=quiet, stats=stats)
        if i2 == 0:
            break
    return i

def reduce_scalar(g: BaseGraph[VT,ET], quiet:bool=True, stats:Optional[Stats]=None) -> int:
    """Modification of ``full_reduce`` that is tailered for scalar ZX-diagrams.
    It skips the boundary pivots, and it additionally does ``supplementarity_simp``."""
    i = 0
    while True:
        i1 = id_simp(g, quiet=quiet, stats=stats)
        i2 = spider_simp(g, quiet=quiet, stats=stats)
        i3 = pivot_simp(g, quiet=quiet, stats=stats)
        i4 = lcomp_simp(g, quiet=quiet, stats=stats)
        if i1+i2+i3+i4:
            i += 1
            continue
        i5 = pivot_gadget_simp(g,quiet=quiet, stats=stats)
        i6 = gadget_simp(g, quiet=quiet, stats=stats)
        if i5 + i6:
            i += 1
            continue
        i7 = supplementarity_simp(g,quiet=quiet, stats=stats)
        if not i7: break
        i += 1
    return i


def full_reduce(g: BaseGraph[VT,ET], matchf: Optional[Callable[[Union[VT, ET]],bool]]=None, quiet:bool=True, stats:Optional[Stats]=None) -> None:
    """The main simplification routine of PyZX. It uses a combination of :func:`clifford_simp` and
    the gadgetization strategies :func:`pivot_gadget_simp` and :func:`gadget_simp`.

    Precondition: the input graph must be a ZX-diagram (no H-boxes).
    If it is not already in graph-like form, it will be converted automatically
    (pivot/lcomp rules assume graph-like form).

    Note on scalars (P5): PyZX's rewrite rules update ``g.scalar`` internally,
    so the global scalar is tracked by the graph object itself.  However,
    circuit extraction (``extract_circuit``) may not preserve the scalar
    exactly.  Current callers use ``compare_tensors(..., preserve_scalar=False)``
    which compares up to global phase — this is correct for circuit equivalence.
    If you need exact scalar tracking, verify ``g.scalar`` after reduction.
    """
    if any(g.types()[h] == VertexType.H_BOX for h in g.vertices()):
        raise ValueError("Input graph is not a ZX-diagram as it contains an H-box. "
                         "Maybe call pyzx.hsimplify.from_hypergraph_form(g) first?")
    # fix P3: ensure graph-like form before applying rules that require it
    if not is_graph_like(g):
        to_graph_like(g)
    interior_clifford_simp(g, matchf=matchf, quiet=quiet, stats=stats)
    pivot_gadget_simp(g, matchf=matchf, quiet=quiet, stats=stats)
    while True:
        clifford_simp(g, matchf=matchf, quiet=quiet, stats=stats)
        i = gadget_simp(g, matchf=matchf, quiet=quiet, stats=stats)
        interior_clifford_simp(g, matchf=matchf, quiet=quiet, stats=stats)
        j = pivot_gadget_simp(g, matchf=matchf, quiet=quiet, stats=stats)
        if i+j == 0:
            break

# A1: adaptive simplification strategy

def _graph_profile(g: BaseGraph[VT, ET]) -> dict:
    """Compute a lightweight profile of a ZX graph for adaptive strategy selection.

    Returns a dict with keys: n_vertices, n_edges, t_ratio, clifford_ratio, density.
    """
    verts = list(g.vertices())
    n = len(verts)
    if n == 0:
        return {"n_vertices": 0, "n_edges": 0, "t_ratio": 0.0, "clifford_ratio": 0.0, "density": 0.0}

    phases = g.phases()
    n_t = sum(1 for v in verts if not phase_is_clifford(phases[v]))
    n_clifford = n - n_t
    m = sum(1 for _ in g.edges())
    return {
        "n_vertices": n,
        "n_edges": m,
        "t_ratio": n_t / n,
        "clifford_ratio": n_clifford / n,
        "density": m / n,
    }


def adaptive_reduce(
    g: BaseGraph[VT, ET],
    config: "ZXSimplifyConfig | None" = None,
    quiet: bool = True,
    stats: Optional[Stats] = None,
) -> None:
    """A1: Adaptive simplification that selects the pass order based on the graph profile.

    Strategy selection rules (evaluated on the initial graph profile):
    - High T-gate ratio (t_ratio > config.t_ratio_high):
        prioritize gadget_simp + supplementarity to reduce T-count first,
        then fall back to clifford_simp.
    - High Clifford ratio (clifford_ratio > config.clifford_ratio_high):
        run interior_clifford_simp aggressively, skip gadget passes if no T-gates.
    - Dense graph (density > config.density_threshold):
        run pivot_simp before lcomp_simp (pivot reduces edges faster on dense graphs).
    - Default:
        equivalent to full_reduce (standard PyZX strategy).

    All paths converge to a fixpoint loop. The adaptive selection only affects
    the *order* of passes in the first iterations, not correctness.
    """
    if config is None:
        config = DEFAULT_SIMPLIFY_CONFIG

    # Ensure graph-like form
    if not is_graph_like(g):
        to_graph_like(g)

    profile = _graph_profile(g)

    if profile["t_ratio"] > config.t_ratio_high:
        # T-gate-dense: gadget/supplementarity first, then Clifford cleanup
        _adaptive_reduce_t_heavy(g, config, quiet=quiet, stats=stats)
    elif profile["clifford_ratio"] > config.clifford_ratio_high:
        # Clifford-heavy: aggressive interior_clifford, skip gadget unless needed
        _adaptive_reduce_clifford_heavy(g, config, quiet=quiet, stats=stats)
    elif profile["density"] > config.density_threshold:
        # Dense graph: pivot before lcomp to reduce edge count faster
        _adaptive_reduce_dense(g, config, quiet=quiet, stats=stats)
    else:
        # Default: standard full_reduce strategy
        full_reduce(g, quiet=quiet, stats=stats)


def _adaptive_reduce_t_heavy(
    g: BaseGraph[VT, ET],
    config: "ZXSimplifyConfig",
    quiet: bool,
    stats: Optional[Stats],
) -> None:
    """Adaptive strategy for T-gate-dense circuits."""
    # Phase gadgetization first to expose T-gates as gadgets
    pivot_gadget_simp(g, quiet=quiet, stats=stats)
    gadget_simp(g, quiet=quiet, stats=stats)
    if config.enable_supplementarity:
        supplementarity_simp(g, quiet=quiet, stats=stats)
    # Then Clifford cleanup in a loop
    for _ in range(config.max_iterations):
        c1 = clifford_simp(g, quiet=quiet, stats=stats)
        c2 = gadget_simp(g, quiet=quiet, stats=stats)
        c3 = pivot_gadget_simp(g, quiet=quiet, stats=stats)
        if config.enable_supplementarity:
            c4 = supplementarity_simp(g, quiet=quiet, stats=stats)
        else:
            c4 = 0
        interior_clifford_simp(g, quiet=quiet, stats=stats)
        if c1 + c2 + c3 + c4 == 0:
            break


def _adaptive_reduce_clifford_heavy(
    g: BaseGraph[VT, ET],
    config: "ZXSimplifyConfig",
    quiet: bool,
    stats: Optional[Stats],
) -> None:
    """Adaptive strategy for Clifford-heavy circuits (few or zero T-gates)."""
    # Aggressive Clifford simplification
    for _ in range(config.max_iterations):
        c1 = interior_clifford_simp(g, quiet=quiet, stats=stats)
        c2 = pivot_boundary_simp(g, quiet=quiet, stats=stats)
        if c1 + c2 == 0:
            break
    # One pass of gadget reduction in case T-gates showed up after Clifford cleanup
    pivot_gadget_simp(g, quiet=quiet, stats=stats)
    gadget_simp(g, quiet=quiet, stats=stats)
    interior_clifford_simp(g, quiet=quiet, stats=stats)


def _adaptive_reduce_dense(
    g: BaseGraph[VT, ET],
    config: "ZXSimplifyConfig",
    quiet: bool,
    stats: Optional[Stats],
) -> None:
    """Adaptive strategy for dense graphs: pivot before lcomp to reduce edge count."""
    spider_simp(g, quiet=quiet, stats=stats)
    to_gh(g)
    # Dense-first: run pivot before lcomp
    for _ in range(config.max_iterations):
        c1 = id_simp(g, quiet=quiet, stats=stats)
        c2 = spider_simp(g, quiet=quiet, stats=stats)
        c3 = pivot_simp(g, quiet=quiet, stats=stats)
        c4 = lcomp_simp(g, quiet=quiet, stats=stats)
        if c1 + c2 + c3 + c4 == 0:
            break
    # Boundary pivots to finalise
    pivot_boundary_simp(g, quiet=quiet, stats=stats)
    # Gadget passes
    pivot_gadget_simp(g, quiet=quiet, stats=stats)
    for _ in range(config.max_iterations):
        clifford_simp(g, quiet=quiet, stats=stats)
        c1 = gadget_simp(g, quiet=quiet, stats=stats)
        interior_clifford_simp(g, quiet=quiet, stats=stats)
        c2 = pivot_gadget_simp(g, quiet=quiet, stats=stats)
        if c1 + c2 == 0:
            break


# A3: iterative full_reduce → extract → full_reduce

def iterative_full_reduce(
    g: BaseGraph[VT, ET],
    *,
    max_rounds: int = 3,
    min_gain_ratio: float = 0.01,
    quiet: bool = True,
    stats: Optional[Stats] = None,
) -> "zx.Circuit":
    """A3: Iterate full_reduce → extract_circuit → full_reduce until convergence.

    After each round of full_reduce + circuit extraction, the extracted circuit
    is re-converted to a ZX graph.  Re-conversion can expose new simplification
    opportunities (e.g. freshly introduced CNOT patterns become pivot candidates).
    The loop stops when:
    - the gate count reduction in a round is below `min_gain_ratio` (default 1%), or
    - `max_rounds` is reached.

    Parameters
    ----------
    g : BaseGraph
        Input ZX graph (modified in-place during the first round, then discarded).
    max_rounds : int
        Maximum number of full_reduce → extract → re-convert iterations.
    min_gain_ratio : float
        Stop early when (prev_gates - current_gates) / prev_gates < min_gain_ratio.
    quiet : bool
        Suppress pyzx progress output.
    stats : Stats | None
        Optional stats collector forwarded to each simplification call.

    Returns
    -------
    pyzx.Circuit
        The best extracted circuit found across all rounds.
    """
    import pyzx as zx  # local import to avoid circular dependency at module level

    # Round 0
    full_reduce(g, quiet=quiet, stats=stats)
    try:
        best_circ = zx.extract.extract_circuit(g)
    except Exception:
        from pyzx.extract import extract_circuit
        best_circ = extract_circuit(g)

    best_gate_count = best_circ.stats_dict()["gates"]

    for _round in range(1, max_rounds):
        g2 = best_circ.to_graph()
        full_reduce(g2, quiet=quiet, stats=stats)
        try:
            circ2 = zx.extract.extract_circuit(g2)
        except Exception:
            from pyzx.extract import extract_circuit
            circ2 = extract_circuit(g2)

        new_count = circ2.stats_dict()["gates"]
        gain = (best_gate_count - new_count) / max(1, best_gate_count)
        if not quiet:
            logger.info("iterative_full_reduce round %d: %d → %d gates (gain=%.3f)",
                        _round, best_gate_count, new_count, gain)

        if new_count < best_gate_count:
            best_circ = circ2
            best_gate_count = new_count

        if gain < min_gain_ratio:
            break  # converged

    return best_circ


def teleport_reduce(g: BaseGraph[VT,ET], quiet:bool=True, stats:Optional[Stats]=None) -> BaseGraph[VT,ET]:
    """This simplification procedure runs :func:`full_reduce` in a way
    that does not change the graph structure of the resulting diagram.
    The only thing that is different in the output graph are the location and value of the phases."""
    s = Simplifier(g)
    s.full_reduce(quiet=quiet, stats=stats)
    return s.mastergraph


class Simplifier(Generic[VT, ET]):
    """Class used for :func:`teleport_reduce`."""
    def __init__(self, g: BaseGraph[VT,ET]) -> None:
        g.track_phases = True
        self.mastergraph = g.copy()
        self.simplifygraph = g.copy()
        self.simplifygraph.set_phase_master(self)
        self.phantom_phases: Dict[VT, Tuple[VT,int]] = dict()

    def fuse_phases(self,i1:int, i2: int) -> None:
        try:
            v1 = self.mastergraph.vertex_from_phase_index(i1)
            v2 = self.mastergraph.vertex_from_phase_index(i2)
        except ValueError: return
        #self.mastergraph.phase_index[v2] = i1
        p1 = self.mastergraph.phase(v1)
        p2 = self.mastergraph.phase(v2)
        m1 = self.simplifygraph.phase_mult[i1]
        m2 = self.simplifygraph.phase_mult[i2]
        if (p2 == 0 or p2.denominator <= 2): # Deleted vertex contains Clifford phase
            if v2 in self.phantom_phases:
                v3,i3 = self.phantom_phases[v2]
                m2 = cast(Literal[1, -1], m2*self.simplifygraph.phase_mult[i3])
                v2,i2 = v3,i3
                p2 = self.mastergraph.phase(v2)
            else: return
        if (p1 == 0 or p1.denominator <= 2): # Need to save non-Clifford location
            self.simplifygraph.phase_mult[i1] = 1
            if v1 in self.phantom_phases: # Already fused with non-Clifford before
                v3,i3 = self.phantom_phases[v1]
                self.mastergraph.phase_index[v3] = i1
                del self.mastergraph.phase_index[v1]
                p1 = self.mastergraph.phase(v3)
                if (p1+p2).denominator <= 2:
                    del self.phantom_phases[v1]
                v1,i1 = v3,i3
                m1 = cast(Literal[1, -1], m1*self.simplifygraph.phase_mult[i3])
            else:
                self.phantom_phases[v1] = (v2,i2)
                self.simplifygraph.phase_mult[i2] = m2
                return
        if p1.denominator <= 2 or p2.denominator <= 2: raise Exception("Clifford phases here??")
        # Both have non-Clifford phase
        if m1*m2 == 1: phase = (p1 + p2)%2
        else: phase = p1 - p2
        self.mastergraph.set_phase(v1,phase)
        self.mastergraph.set_phase(v2,0)

        self.simplifygraph.phase_mult[i2] = 1

    def full_reduce(self, quiet:bool=True, stats:Optional[Stats]=None) -> None:
        full_reduce(self.simplifygraph,quiet=quiet, stats=stats)



def to_gh(g: BaseGraph[VT,ET],quiet:bool=True) -> None:
    """Turns every red node into a green node by changing regular edges into hadamard edges"""
    ty = g.types()
    for v in g.vertices():
        if ty[v] == VertexType.X:
            g.set_type(v, VertexType.Z)
            for e in g.incident_edges(v):
                et = g.edge_type(e)
                g.set_edge_type(e, toggle_edge(et))


def max_cut(g: BaseGraph[VT,ET], vs0: Optional[Set[VT]]=None, vs1: Optional[Set[VT]]=None) -> Tuple[Set[VT],Set[VT]]:
    """Approximate the MAX-CUT of a graph, starting with an initial partition

    This uses the quadratic-time SG3 heuristic explained by Wang et al in https://arxiv.org/abs/2312.10895 .
    """
    if vs0 is None: vs0 = set()
    if vs1 is None: vs1 = set()
    # print(f'vs0={vs0} vs1={vs1}')
    remaining = set(g.vertices()) - vs0 - vs1
    while len(remaining) > 0:
        score_max = -1
        v_max: Optional[VT] = None
        in0 = True
        for v in remaining:
            wt0 = sum(len(list(g.edges(v,w))) for w in vs1)
            wt1 = sum(len(list(g.edges(v,w))) for w in vs0)
            score = abs(wt0 - wt1)
            if score > score_max:
                # print(f'{v}: score={score}, wt0={wt0}, wt1={wt1}')
                score_max = score
                v_max = v
                in0 = wt0 >= wt1
        # print(f'choosing {v_max} for set {"vs0" if in0 else "vs1"}')
        
        if v_max is None: raise RuntimeError("No max found")
        remaining.remove(v_max)
        if in0: vs0.add(v_max)
        else: vs1.add(v_max)
    return(vs0, vs1)

def to_rg(g: BaseGraph[VT,ET], init_z: Optional[Set[VT]]=None, init_x: Optional[Set[VT]]=None) -> None:
    """Try to eliminate H-edges by turning green nodes red

    This implements a quadratic-time max-cut heuristic to eliminate H-edges. In the future, we may want
    to implement a linear-time version that does a worse job for very large graphs.

    :param g: A ZX-graph.
    :param init_z: An optional set of vertices to make Z.
    :param init_x: An optional set of vertices to make X.
    """

    ty = g.types()
    vs0, vs1 = max_cut(g, init_z, init_x)
    for v in vs0:
        if ty[v] == VertexType.X:
            g.set_type(v, VertexType.Z)
            for e in g.incident_edges(v):
                g.set_edge_type(e, toggle_edge(g.edge_type(e)))
    for v in vs1:
        if ty[v] == VertexType.Z:
            g.set_type(v, VertexType.X)
            for e in g.incident_edges(v):
                g.set_edge_type(e, toggle_edge(g.edge_type(e)))

def gadgetize(g: BaseGraph[VT,ET], graphlike:bool=True):
    """Convert every non-Clifford phase to a phase gadget"""
    for v in list(g.vertices()):
        p = g.phase(v)
        if not phase_is_clifford(p) and g.vertex_degree(v) > 1:
            y = g.add_vertex(VertexType.Z, -2, g.row(v))
            if graphlike:
                x = g.add_vertex(VertexType.Z, -1, g.row(v))
                g.add_edge((x, y), EdgeType.HADAMARD)
                g.add_edge((v, x), EdgeType.HADAMARD)
            else:
                x = g.add_vertex(VertexType.X, -1, g.row(v))
                g.add_edge((x, y), EdgeType.SIMPLE)
                g.add_edge((v, x), EdgeType.SIMPLE)
            g.set_phase(y, p)
            g.set_phase(v, 0)

def tcount(g: Union[BaseGraph[VT,ET], Circuit]) -> int:
    """Returns the amount of nodes in g that have a non-Clifford phase."""
    if isinstance(g, Circuit):
        return g.tcount()
    count = 0
    phases = g.phases()
    for v in g.vertices():
        if not phase_is_clifford(phases[v]):
            count += 1
    return count

# fix P6: legacy iterator functions (simp_iter, pivot_iter, clifford_iter, etc.)
# moved to src/ZX/_legacy.py — they were unmaintained and did not support
# AnnotatedZX.  Import from there if needed for debugging/visualization.

def is_graph_like(g: BaseGraph[VT,ET], strict:bool=False) -> bool:
    """Checks if a ZX-diagram is graph-like:
    only contains Z-spiders which are connected by Hadamard edges.
    If `strict` is True, then also checks that each boundary vertex is connected to a Z-spider,
    and that each Z-spider is connected to at most one boundary."""

    # checks that all spiders are Z-spiders
    for v in g.vertices():
        if g.type(v) not in [VertexType.Z, VertexType.BOUNDARY]:
            return False

    # fix P4: iterate over edges O(m) instead of combinations(vertices, 2) O(n^2)
    for e in g.edges():
        v1, v2 = g.edge_st(e)
        # self-loop check
        if v1 == v2:
            return False
        # Z-spiders are only connected via Hadamard edges
        if g.type(v1) == VertexType.Z and g.type(v2) == VertexType.Z \
           and g.edge_type(e) != EdgeType.HADAMARD:
            return False

    if strict:
        # every I/O is connected to a Z-spider
        bs = [v for v in g.vertices() if g.type(v) == VertexType.BOUNDARY]
        for b in bs:
            if g.vertex_degree(b) != 1 or g.type(list(g.neighbors(b))[0]) != VertexType.Z:
                return False

        # every Z-spider is connected to at most one I/O
        zs = [v for v in g.vertices() if g.type(v) == VertexType.Z]
        for z in zs:
            b_neighbors = [n for n in g.neighbors(z) if g.type(n) == VertexType.BOUNDARY]
            if len(b_neighbors) > 1:
                return False

    return True


def to_graph_like(g: Union[BaseGraph[VT,ET], Any]) -> None:
    """Puts a ZX-diagram in graph-like form."""
    gx = _ax_graph(g)

    # NOTE: to_gh operates on gx (raw BaseGraph) because it only mutates vertex/edge types.
    # spider_simp operates on g (possibly AnnotatedZX) so that annotation bookkeeping in
    # simp() is triggered.  This asymmetry is intentional — do not "fix" without updating
    # the AnnotatedZX annotation policy.  (See related issue from P1 audit.)
    to_gh(gx)
    spider_simp(g, quiet=True)
    # turn all red spiders into green spiders
    to_gh(gx)

    # simplify: remove excess HAD's, fuse along non-HAD edges, remove parallel edges and self-loops
    spider_simp(g, quiet=True)

    # ensure all I/O are connected to a Z-spider
    bs = [v for v in gx.vertices() if gx.type(v) == VertexType.BOUNDARY]
    for v in bs:

        # if it's already connected to a Z-spider, continue on
        if any([gx.type(n) == VertexType.Z for n in gx.neighbors(v)]):
            continue

        # have to connect the (boundary) vertex to a Z-spider
        ns = list(gx.neighbors(v))
        for n in ns:
            # every neighbor is another boundary or an H-Box
            assert(gx.type(n) in [VertexType.BOUNDARY, VertexType.H_BOX])
            if gx.type(n) == VertexType.BOUNDARY:
                z1 = gx.add_vertex(ty=VertexType.Z)
                z2 = gx.add_vertex(ty=VertexType.Z)
                z3 = gx.add_vertex(ty=VertexType.Z)
                gx.remove_edge(gx.edge(v, n))  # fix P1: use gx instead of g
                gx.add_edge((v, z1), edgetype=EdgeType.SIMPLE)
                gx.add_edge((z1, z2), edgetype=EdgeType.HADAMARD)
                gx.add_edge((z2, z3), edgetype=EdgeType.HADAMARD)
                gx.add_edge((z3, n), edgetype=EdgeType.SIMPLE)
            else: # gx.type(n) == VertexType.H_BOX
                z = gx.add_vertex(ty=VertexType.Z)
                gx.remove_edge(gx.edge(v, n))  # fix P1: use gx instead of g
                gx.add_edge((v, z), edgetype=EdgeType.SIMPLE)
                gx.add_edge((z, n), edgetype=EdgeType.SIMPLE)

    # each Z-spider can only be connected to at most 1 I/O
    vs = list(gx.vertices())
    for v in vs:
        if not gx.type(v) == VertexType.Z:
            continue
        boundary_ns = [n for n in gx.neighbors(v) if gx.type(n) == VertexType.BOUNDARY]
        if len(boundary_ns) <= 1:
            continue

        # add dummy spiders for all but one
        for b in boundary_ns[:-1]:
            e = gx.edge(v,b)
            if gx.edge_type(e) == EdgeType.SIMPLE:
                z1 = gx.add_vertex(ty=VertexType.Z,row=0.3*gx.row(v)+0.7*gx.row(b),qubit=0.3*gx.qubit(v)+0.7*gx.qubit(b))
                z2 = gx.add_vertex(ty=VertexType.Z,row=0.7*gx.row(v)+0.3*gx.row(b),qubit=0.7*gx.qubit(v)+0.3*gx.qubit(b))

                gx.remove_edge(e)
                gx.add_edge((z1, z2), edgetype=EdgeType.HADAMARD)
                gx.add_edge((b, z1), edgetype=EdgeType.SIMPLE)
                gx.add_edge((z2, v), edgetype=EdgeType.HADAMARD)
            elif gx.edge_type(e) == EdgeType.HADAMARD:
                z = gx.add_vertex(ty=VertexType.Z,row=0.5*gx.row(v)+0.5*gx.row(b),qubit=0.5*gx.qubit(v)+0.5*gx.qubit(b))
                gx.remove_edge(e)
                gx.add_edge((b,z),EdgeType.SIMPLE)
                gx.add_edge((z,v),EdgeType.HADAMARD)
    if _is_annotatedzx(g):
        g.annotate_spiders_with_qubit(overwrite=False)
    assert(is_graph_like(gx,strict=True))

def _choose_transfer_target(g: BaseGraph, v: int, removed_set: set[int]) -> Optional[int]:
    """
    Pick a surviving neighbor to receive v's annotation.
    Heuristic:
      1) among neighbors not removed, prefer same qubit coordinate
      2) then prefer closest by |row difference|
    """
    ns = [n for n in g.neighbors(v) if n not in removed_set]
    if not ns:
        return None

    qv = g.qubit(v)
    rv = g.row(v)

    same_qubit = [n for n in ns if g.qubit(n) == qv]
    cand = same_qubit if same_qubit else ns

    # closest in row
    cand.sort(key=lambda n: abs(g.row(n) - rv))
    return cand[0]


def unfuse_non_cliffords(g: BaseGraph[VT,ET]) -> None:
    """Unfuses any non-Clifford spider into a magic state connected to a phase-free spider

    Replaces any spider with a non-Clifford phase p and degree n > 1 with a degree 1 spider with phase p connected to
    a degree n+1 spider with phase 0.
    """
    for v in list(g.vertices()):
        ty = g.type(v)
        p = g.phase(v)
        if vertex_is_zx(ty) and not phase_is_clifford(p) and g.vertex_degree(v) > 1:
            v1 = g.add_vertex(ty, qubit=-1, row=g.row(v), phase=p)
            g.set_phase(v, 0)
            g.add_edge((v, v1))

def to_clifford_normal_form_graph(g: BaseGraph[VT,ET]) -> None:
    """Converts a graph that is Clifford into the form described by the right-hand side of eq. (11) of
    *Graph-theoretic Simplification of Quantum Circuits with the ZX-calculus* (https://arxiv.org/abs/1902.03178).
    That is, writes it as a series of layers: 
    Hadamards, phase gates, CZ gates, parity form of Z-spiders to X-spiders, Hadamards, CZ gates, phase gates, Hadamards.
    Changes the graph in place.
    """
    full_reduce(g)
    g.normalize()
    # At this point the only vertices g should have are those directly connected to an input or an output (and not both).
    if any([((g.phase(v)*4) % 2 != 0) for v in g.vertices()]):  # If any phase is not a multiple of 1/2, then this will fail.
        raise ValueError("Specified graph is not Clifford.")

    inputs = list(g.inputs())
    outputs = list(g.outputs())
    v_inputs = [list(g.neighbors(i))[0] for i in inputs] # input vertices should have a unique spider neighbor
    v_outputs = [list(g.neighbors(o))[0] for o in outputs] # input vertices should have a unique spider neighbor
    # create more spacing
    for v in v_inputs:
        g.set_row(v, 3)
    for v in v_outputs:
        g.set_row(v,  5)
    for o in outputs:
        g.set_row(o, 8)
    
    # Separate out the Hadamards 
    for q in range(len(inputs)):
        v = v_inputs[q]
        i = inputs[q]
        e = g.edge(v,i)
        e_type = g.edge_type(e)
        if e_type == EdgeType.HADAMARD or g.phase(v) != 0:
            h = g.add_vertex(VertexType.Z, q, row=1, phase=g.phase(v))
            g.add_edge((i,h),e_type)
            g.add_edge((h,v),EdgeType.SIMPLE)
            g.remove_edge(e)
            g.set_phase(v,0)
            inputs[q] = h
    
    for q in range(len(outputs)):
        v = v_outputs[q]
        o = outputs[q]
        e = g.edge(v,o)
        e_type = g.edge_type(e)
        if e_type == EdgeType.HADAMARD or g.phase(v) != 0:
            h = g.add_vertex(VertexType.Z, q, row=7, phase=g.phase(v))
            g.add_edge((h,o),e_type)
            g.add_edge((v,h),EdgeType.SIMPLE)
            g.remove_edge(e)
            g.set_phase(v,0)
            outputs[q] = h
    
    # Unfuse the czs on the inputs
    czs = []
    cz_qubits = set()
    for q1 in range(len(inputs)):
        for q2 in range(q1+1,len(inputs)):
            if g.connected(v_inputs[q1],v_inputs[q2]):
                g.remove_edge(g.edge(v_inputs[q1],v_inputs[q2]))
                czs.append((q1,q2))
                cz_qubits.add(q1)
                cz_qubits.add(q2)
    cz_v = {}
    for q in cz_qubits:
        w = g.add_vertex(VertexType.Z,q,row=2)
        g.remove_edge(g.edge(inputs[q],v_inputs[q]))
        g.add_edge((inputs[q],w))
        g.add_edge((w,v_inputs[q]))
        cz_v[q] = w
    for q1,q2 in czs:
        g.add_edge((cz_v[q1],cz_v[q2]),EdgeType.HADAMARD)
    
    # Unfuse the czs on the outputs
    czs = []
    cz_qubits = set(range(len(outputs))) # We actually definitely need to add another spider at every position, as we are going to introduce Hadamards everywhere later
    for q1 in range(len(outputs)):
        for q2 in range(q1+1,len(outputs)):
            if g.connected(v_outputs[q1],v_outputs[q2]):
                g.remove_edge(g.edge(v_outputs[q1],v_outputs[q2]))
                czs.append((q1,q2))
                cz_qubits.add(q1)
                cz_qubits.add(q2)
    cz_v = {}
    for q in cz_qubits:
        w = g.add_vertex(VertexType.Z,q,row=6)
        g.remove_edge(g.edge(v_outputs[q],outputs[q]))
        g.add_edge((w,outputs[q]))
        g.add_edge((v_outputs[q],w))
        cz_v[q] = w
    for q1,q2 in czs:
        g.add_edge((cz_v[q1],cz_v[q2]),EdgeType.HADAMARD)
    
    # TODO: re-introduce correct to_rg behaviour here
    #to_rg(g,select=lambda v: v in v_outputs)
