"""
AnnotatedZX (PyZX wrapper)
-------------------------

This file defines `AnnotatedZX`, a small wrapper around a PyZX graph (`pyzx.graph.base.BaseGraph`)
that attaches *external* Python annotations to vertices.

Design goals
- Keep PyZX graph operations fast and unchanged.
- Store rich Python objects in `self.store` keyed by a UUID string.
- Store only an `ann_id` reference on each vertex using `g.set_vdata(v, "ann_id", ...)`.
- Provide helpers so annotations remain consistent when vertices are removed/merged during
  simplification (spider fusion, pivot, lcomp). The actual rewrite bookkeeping is implemented
  in `src.ZX.simplifyZX` which accepts either a BaseGraph or an AnnotatedZX instance.

Only the parts that are used by the project pipeline are kept here (conversion, hooks,
subgraph extract/insert, and a "hook-aware" reduce loop).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import uuid

import pyzx as zx
from pyzx.graph.base import BaseGraph
from pyzx.utils import EdgeType, VertexType

import src.ZX.simplifyZX as simp


# ---------------------------------------------------------------------------
# Hook types
# ---------------------------------------------------------------------------

SpiderFuseHook = Callable[["AnnotatedZX", int, int, str, Any], None]
RemovedVertexHook = Callable[["AnnotatedZX", str, int, Optional[int], Any], None]


# ---------------------------------------------------------------------------
# Subgraph bundles
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CutEdge:
    """Edge cut when extracting an induced subgraph.

    Attributes
    ----------
    inside:
        Vertex id inside the *subgraph*.
    outside:
        Vertex id in the *host graph*.
    edgetype:
        EdgeType of the cut edge in the host.
    """
    inside: int
    outside: int
    edgetype: EdgeType


@dataclass(frozen=True)
class SubgraphBundle:
    """Return object for `extract_subgraph`."""
    sub: "AnnotatedZX"
    host_to_sub: Dict[int, int]  # host vertex id -> subgraph vertex id
    boundary: List[CutEdge]


# ---------------------------------------------------------------------------
# AnnotatedZX
# ---------------------------------------------------------------------------

class AnnotatedZX:
    """A thin wrapper around a PyZX graph, with stable external annotations."""

    ANN_KEY = "ann_id"
    QUBIT_KEY = "qubit"

    def __init__(self, g: Optional[BaseGraph] = None) -> None:
        self.g: BaseGraph = g if g is not None else zx.Graph()
        self.store: Dict[str, Any] = {}  # ann_id -> payload

        # Optional hooks (all are "best effort": exceptions are swallowed upstream)
        self._spider_fuse_hook: Optional[SpiderFuseHook] = None
        self._removed_vertex_hook: Optional[RemovedVertexHook] = None
        self._pivot_hook: Optional[RemovedVertexHook] = None
        self._lcomp_hook: Optional[RemovedVertexHook] = None
    

    def __getattr__(self, name):
        """
        Proxy automatique: si un attribut/méthode n'existe pas sur AnnotatedZX,
        on le cherche sur le graphe PyZX sous-jacent.

        Permet à simplifyZX.to_graph_like(self) de fonctionner (edge, remove_edge, etc.).
        """
        g = object.__getattribute__(self, "g")  # ou "graph" si ton champ s'appelle autrement
        return getattr(g, name)

    # ---------------------------------------------------------------------
    # Annotation primitives (expected by simplifyZX.py)
    # ---------------------------------------------------------------------

    def _new_ann_id(self) -> str:
        return uuid.uuid4().hex

    def _ann_id(self, v: int) -> Optional[str]:
        if self.ANN_KEY not in self.g.vdata_keys(v):
            return None
        return self.g.vdata(v, self.ANN_KEY, None)

    def _set_ann_id(self, v: int, aid: Optional[str]) -> None:
        self.g.set_vdata(v, self.ANN_KEY, aid)

    def _set_qubit_vdata(self, v: int) -> None:
        """Cache the current qubit coordinate in vertex vdata."""
        self.g.set_vdata(v, self.QUBIT_KEY, int(self.g.qubit(v)))

    def set_ann(self, v: int, payload: Any, *, ann_id: Optional[str] = None) -> str:
        """Attach `payload` to vertex `v` (stored in `self.store`)."""
        aid = ann_id or self._new_ann_id()
        self.store[aid] = payload
        self._set_ann_id(v, aid)
        self._set_qubit_vdata(v)
        return aid

    def get_ann(self, v: int, default: Any = None) -> Any:
        aid = self._ann_id(v)
        if aid is None:
            return default
        return self.store.get(aid, default)

    def move_annotation(self, src: int, dst: int, *, clear_src: bool = True) -> None:
        """Move ann_id reference from `src` to `dst` (payload stays in store)."""
        aid = self._ann_id(src)
        if aid is None:
            return
        self._set_ann_id(dst, aid)
        self._set_qubit_vdata(dst)
        if clear_src:
            self._set_ann_id(src, None)

    def annotate_spiders_with_qubit(self, *, overwrite: bool = True) -> None:
        """Attach `int(g.qubit(v))` to every Z/X spider."""
        for v in self.g.vertices():
            if self.g.type(v) in (VertexType.Z, VertexType.X):
                if not overwrite and self._ann_id(v) is not None:
                    continue
                self.set_ann(v, int(self.g.qubit(v)))

    # ---------------------------------------------------------------------
    # Hooks
    # ---------------------------------------------------------------------

    def set_spider_fuse_hook(self, hook: Optional[SpiderFuseHook]) -> None:
        self._spider_fuse_hook = hook

    def set_removed_vertex_hook(self, hook: Optional[RemovedVertexHook]) -> None:
        self._removed_vertex_hook = hook

    def set_pivot_hook(self, hook: Optional[RemovedVertexHook]) -> None:
        self._pivot_hook = hook

    def set_lcomp_hook(self, hook: Optional[RemovedVertexHook]) -> None:
        self._lcomp_hook = hook

    # Called by simplifyZX
    def _call_spider_hook(self, keep: int, removed: int, match: Any) -> None:
        if self._spider_fuse_hook is not None:
            self._spider_fuse_hook(self, keep, removed, "spider_simp", match)

    # Called by simplifyZX (pivot/lcomp removals)
    def _call_removed_hook(self, rule: str, removed_v: int, target_v: Optional[int], match: Any) -> None:
        if self._removed_vertex_hook is not None:
            self._removed_vertex_hook(self, rule, removed_v, target_v, match)
        if rule == "pivot_simp" and self._pivot_hook is not None:
            self._pivot_hook(self, rule, removed_v, target_v, match)
        if rule == "lcomp_simp" and self._lcomp_hook is not None:
            self._lcomp_hook(self, rule, removed_v, target_v, match)

    # ---------------------------------------------------------------------
    # Subgraph extract / insert (used by iterative transpile)
    # ---------------------------------------------------------------------

    def _copy_vertex_to(self, src_v: int, dst: "AnnotatedZX") -> int:
        """Copy a vertex (structural attrs + vdata + referenced payload) into `dst`."""
        ty = self.g.type(src_v)
        q = int(self.g.qubit(src_v))
        r = self.g.row(src_v)
        ph = self.g.phase(src_v) if ty != VertexType.BOUNDARY else None
        ground = self.g.is_ground(src_v)

        new_v = dst.g.add_vertex(ty=ty, qubit=q, row=r, phase=ph, ground=ground)

        # Copy vdata (including ann_id)
        for k in self.g.vdata_keys(src_v):
            dst.g.set_vdata(new_v, k, self.g.vdata(src_v, k))

        # Copy payload if any
        aid = self._ann_id(src_v)
        if aid is not None and aid in self.store:
            dst.store[aid] = self.store[aid]

        return new_v

    def extract_subgraph(self, verts: Iterable[int], *, include_boundary: bool = True) -> SubgraphBundle:
        """Extract induced subgraph on `verts` into a new AnnotatedZX."""
        V = set(verts)
        sub = AnnotatedZX(zx.Graph())
        host_to_sub: Dict[int, int] = {}

        for v in V:
            host_to_sub[v] = self._copy_vertex_to(v, sub)

        for e in self.g.edges():
            s = self.g.edge_s(e)
            t = self.g.edge_t(e)
            if s in V and t in V:
                sub.g.add_edge((host_to_sub[s], host_to_sub[t]), edgetype=self.g.edge_type(e))

        boundary: List[CutEdge] = []
        if include_boundary:
            for e in self.g.edges():
                s = self.g.edge_s(e)
                t = self.g.edge_t(e)
                if (s in V) ^ (t in V):
                    inside_host = s if s in V else t
                    outside_host = t if s in V else s
                    boundary.append(
                        CutEdge(
                            inside=host_to_sub[inside_host],
                            outside=outside_host,
                            edgetype=self.g.edge_type(e),
                        )
                    )

        return SubgraphBundle(sub=sub, host_to_sub=host_to_sub, boundary=boundary)

    def insert_subgraph(
        self,
        bundle: SubgraphBundle,
        *,
        reconnect_boundary: bool = True,
        extra_connections: Optional[Sequence[Tuple[int, int, EdgeType]]] = None,
    ) -> Dict[int, int]:
        """Insert `bundle.sub` into self (using BaseGraph.merge).

        Returns mapping: sub_vertex_id -> new_host_vertex_id.
        """
        subg = bundle.sub.g
        old_vs = list(subg.vertices())

        new_vs, _ = self.g.merge(subg)
        sub_to_host = dict(zip(old_vs, new_vs))

        # Copy payloads
        for old_v in old_vs:
            aid = bundle.sub._ann_id(old_v)
            if aid is not None and aid in bundle.sub.store:
                self.store[aid] = bundle.sub.store[aid]

        if reconnect_boundary:
            for ce in bundle.boundary:
                self.g.add_edge((sub_to_host[ce.inside], ce.outside), edgetype=ce.edgetype)

        if extra_connections:
            for host_v, sub_v, et in extra_connections:
                self.g.add_edge((host_v, sub_to_host[sub_v]), edgetype=et)

        return sub_to_host

    # ---------------------------------------------------------------------
    # Conversions
    # ---------------------------------------------------------------------

    @staticmethod
    def _qiskit_to_qasm2(qc) -> str:
        """Best-effort export of a Qiskit circuit to OpenQASM 2."""
        # Qiskit newer: qasm2.dumps
        try:
            from qiskit.qasm2 import dumps as qasm2_dumps
            return qasm2_dumps(qc)
        except Exception:
            pass

        # Qiskit older: qc.qasm()
        try:
            return qc.qasm()
        except Exception as e:
            raise RuntimeError(
                "Could not export QuantumCircuit to OpenQASM2. "
                "Install qiskit-qasm2 or use a Qiskit version that supports qc.qasm()."
            ) from e

    @classmethod
    def from_qiskit(
        cls,
        qc,
        *,
        annotate_spiders: bool = True,
        spider_payload_fn: Optional[Callable[[int, int, VertexType], Any]] = None,
    ) -> "AnnotatedZX":
        """Build an AnnotatedZX from a Qiskit `QuantumCircuit`."""
        # Prefer direct PyZX bridge when available
        circ = None
        try:
            if hasattr(zx.Circuit, "from_qiskit"):
                circ = zx.Circuit.from_qiskit(qc)
        except Exception:
            circ = None

        if circ is None:
            qasm = cls._qiskit_to_qasm2(qc)
            circ = zx.Circuit.from_qasm(qasm)

        g = circ.to_graph()
        out = cls(g)

        if annotate_spiders:
            if spider_payload_fn is None:
                spider_payload_fn = lambda v, q, ty: q
            for v in out.g.vertices():
                ty = out.g.type(v)
                if ty in (VertexType.Z, VertexType.X):
                    q = int(out.g.qubit(v))
                    out.set_ann(v, spider_payload_fn(v, q, ty))

        return out

    # ---------------------------------------------------------------------
    # Reduction loop (hook-aware)
    # ---------------------------------------------------------------------

    def full_reduce_hooked(
        self,
        *,
        max_rounds: int = 50,
        quiet: bool = True,
        relabel_spiders_with_qubit: bool = True,
    ) -> None:
        """Run a `full_reduce`-style loop, but keeping annotations consistent.

        The heavy lifting is done in `src.ZX.simplifyZX`, which supports AnnotatedZX.
        """
        for _ in range(max_rounds):
            changed = False

            # Canonicalize
            simp.to_graph_like(self)

            # Standard passes. These return iteration counts; treat >0 as "changed".
            changed |= simp.id_simp(self, quiet=quiet) > 0
            changed |= simp.spider_simp(self, quiet=quiet) > 0
            changed |= simp.pivot_simp(self, quiet=quiet) > 0
            changed |= simp.lcomp_simp(self, quiet=quiet) > 0
            changed |= simp.bialg_simp(self.g, quiet=quiet) > 0  # purely graph-local
            changed |= simp.supplementarity_simp(self.g, quiet=quiet) > 0  # purely graph-local
            changed |= simp.spider_simp(self, quiet=quiet) > 0

            if relabel_spiders_with_qubit:
                # optional: refresh labels after structural changes
                self.annotate_spiders_with_qubit(overwrite=False)

            if not changed:
                break
