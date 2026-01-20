"""
Annotated PyZX wrapper (PyZX 0.9.0)
----------------------------------
Features aggregated from our discussion:

1) Annotation storage:
   - Store rich Python objects externally in self.store: ann_id -> payload (dataclass, dict, etc.)
   - Store only ann_id on vertices via g.set_vdata(v, "ann_id", ann_id)

2) Wrapper behavior:
   - Provides helper methods that keep annotations consistent when performing vertex operations when using OWN methods, not the native ones
   - Provides extraction of an induced annotated subgraph + its "boundary" (cut edges)
   - Provides reinsertion (paste) of an annotated subgraph into a host graph and reconnect boundary

3) Spider fusion hook:
   - A user-defined hook called whenever spider fusion removes one of two matched spiders.
   - Implemented via a hooked spider simplification using pyzx.rules.match_spider_parallel + pyzx.rules.spider

4) full_reduce_hooked():
   - Reuses pyzx.simplify passes as much as possible
   - Routes spider fusions through your hook by NEVER calling simp.spider_simp()

Notes:
- This is designed to work with vertex ids as ints (PyZX style).
- It assumes the rewrite plan returned by zx.rules.spider(...) has the common form:
  (edges_to_add_table, vertices_to_remove, edges_to_remove, changed)
  If your local build differs, you can adapt the small "plan unpacking" section.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import uuid

import pyzx as zx
from pyzx.utils import EdgeType, VertexType
from pyzx.graph.base import BaseGraph
import src.ZX.simplifyZX as simp


# -----------------------------
# Types for hooks and bundles
# -----------------------------

SpiderFuseHook = Callable[["AnnotatedZX", int, int, str, Any], None]
# (self, keep_vertex, removed_vertex, rule_name, match_obj)
RemovedVertexHook = Callable[["AnnotatedZX", str, int, Optional[int], Any], None]

@dataclass(frozen=True)
class SpiderAnn:
    origin_qubit: int
    # Optional: track merges if you want
    merged_from: Tuple[int, ...] = ()


@dataclass(frozen=True)
class CutEdge:
    """An edge cut by extraction:
    - inside: vertex id inside the EXTRACTED subgraph (subgraph-local id)
    - outside: vertex id in the ORIGINAL host graph (host id)
    - edgetype: EdgeType of the cut edge
    """
    inside: int
    outside: int
    edgetype: EdgeType


@dataclass(frozen=True)
class SubgraphBundle:
    """Return type of extract_subgraph()."""
    sub: "AnnotatedZX"
    host_to_sub: Dict[int, int]     # host vertex -> subgraph vertex
    boundary: List[CutEdge]         # cut edges, referenced as (sub.inside, host.outside)


# -----------------------------
# Annotated ZX Graph Wrapper
# -----------------------------

class AnnotatedZX:
    ANN_KEY = "ann_id"
    QUBIT = "qubit"

    def __init__(self, g: Optional[zx.BaseGraph] = None):
        self.g: BaseGraph = g if g is not None else zx.Graph()
        self.store: Dict[str, Any] = {}  # ann_id -> rich annotation payload
        self._spider_fuse_hook: Optional[SpiderFuseHook] = None
        self._removed_vertex_hook: Optional[RemovedVertexHook] = None
        self._pivot_hook: Optional[RemovedVertexHook] = None
        self._lcomp_hook: Optional[RemovedVertexHook] = None
    # ----------
    # Annotations
    # ----------

    def _new_ann_id(self) -> str:
        """renvoie un unique nombre random"""
        return uuid.uuid4().hex

    def set_spider_fuse_hook(self, hook: Optional[SpiderFuseHook]) -> None:
        """Set to None to disable."""
        self._spider_fuse_hook = hook

    def _call_spider_hook(self, keep: int, removed: int, match: Any) -> None:
        if self._spider_fuse_hook is not None:
            self._spider_fuse_hook(self, keep, removed, "spider", match)

    def _ann_id(self, v: int) -> Optional[str]:
        """ renvoie la valeur (id) stockée dans vdata si elle existe"""
        if self.ANN_KEY not in self.g.vdata_keys(v):
            return None
        return self.g.vdata(v, self.ANN_KEY, None)
    
    def _qubit_vertex(self,v:int):
        """ renvoie le qubit de vertex stockée dans vdata si il existe"""
        if self.QUBIT not in self.g.vdata_keys(v):
            return None
        return self.g.vdata(v, self.QUBIT, None)

    def _set_ann_id(self, v: int, aid: Optional[str]) -> None:
        """attribe à vdata un identifiant lié à self.store"""
        self.g.set_vdata(v, self.ANN_KEY, aid)
    
    def _set_qubit_vertex(self,v:int):
        self.g.set_vdata(v,self.QUBIT,self.g.qubit(v))

    def set_ann(self, v: int, payload: Any, *, ann_id: Optional[str] = None) -> str:
        """modifie le store pour que self.store[ann_id] = payload
        Returns ann_id used.
        """
        self._set_qubit_vertex(v)
        aid = ann_id or self._new_ann_id()
        self.store[aid] = payload
        self._set_ann_id(v, aid)
        return aid

    def get_ann(self, v: int, default: Any = None) -> Any:
        """renvoie self.store[aid] si la vertex v admet un aid"""
        aid = self._ann_id(v)
        if aid is None:
            return default
        return self.store.get(aid, default)

    def move_annotation(self, src: int, dst: int, *, clear_src: bool = True) -> None:
        """Move ann_id reference from vertex src to vertex dst (payload remains in self.store)."""
        aid = self._ann_id(src)
        if aid is None:
            return
        self._set_ann_id(dst, aid)
        self._set_qubit_vertex(dst)
        if clear_src:
            self._set_ann_id(src, None)
    
    # def set_all_vertex_label(self):
    #     """set le label de v (vertex) comme etant store[vdata[ANN ID]]"""
    #     for v in self.g.vertices():
    #         aid = self._ann_id(v)
    #         if aid is None:
    #             continue
    #         self.g.set_vertex_label(v, str(self.store[aid]))
                    

    def annotate_spiders_with_qubit(self, *, overwrite: bool = True) -> None:
        """
        Set annotation payload of every Z/X spider to g.qubit(v).
        """
        for v in self.g.vertices():
            ty = self.g.type(v)
            if ty in (VertexType.Z, VertexType.X):
                if (not overwrite) and (self.get_ann(v, None) is not None):
                    continue
                self.set_ann(v, int(self.g.qubit(v)))

    def set_removed_vertex_hook(self, hook: Optional[RemovedVertexHook]) -> None:
        self._removed_vertex_hook = hook

    def set_pivot_hook(self, hook: Optional[RemovedVertexHook]) -> None:
        self._pivot_hook = hook

    def set_lcomp_hook(self, hook: Optional[RemovedVertexHook]) -> None:
        self._lcomp_hook = hook

    # NEW: internal dispatch
    def _call_removed_hook(self, rule: str, removed_v: int, target_v: Optional[int], match: Any) -> None:
        if self._removed_vertex_hook is not None:
            self._removed_vertex_hook(self, rule, removed_v, target_v, match)

        if rule == "pivot_simp" and self._pivot_hook is not None:
            self._pivot_hook(self, rule, removed_v, target_v, match)

        if rule == "lcomp_simp" and self._lcomp_hook is not None:
            self._lcomp_hook(self, rule, removed_v, target_v, match)
    # --------------------------------
    # Display
    # --------------------------------

    # def display(
    #     self,
    #     *,
    #     show_annotations: bool = True,
    #     annotation_formatter: Optional[Callable[[Any], str]] = None,
    #     figsize: tuple = (8, 6),
    # ) -> None:
    #     """
    #     Display the ZX graph with optional annotation labels.

    #     Parameters
    #     ----------
    #     show_annotations:
    #         If True, show annotation text on vertices.
    #     annotation_formatter:
    #         Function payload -> string. Defaults to str(payload).
    #     figsize:
    #         Figure size for matplotlib backend.
    #     """
    #     if annotation_formatter is None:
    #         annotation_formatter = lambda x: str(x)

    #     # Build a temporary vdata label for drawing
    #     temp_key = "__ann_label__"

    #     if show_annotations:
    #         # for v in self.g.vertices():
    #         #     ann = self.get_ann(v, None)
    #         #     if ann is not None:
    #         #         self.g.set_vdata(v, temp_key, annotation_formatter(ann))
    #         self.set_all_vertex_label()

    #     # Draw
    #     zx.draw(
    #         self.g,
    #         labels=show_annotations,
    #         figsize=figsize
    #     )

    #     # Cleanup temporary labels
    #     # if show_annotations:
    #     #     for v in self.g.vertices():
    #     #         if temp_key in self.g.vdata_keys(v):
    #     #             self.g.set_vdata(v, temp_key, None)


    def display2(self, *, show_annotations: bool = True, figsize=(8, 6)) -> None:
        labels = False
        if show_annotations:
            labels = {}
            for v in self.g.vertices():
                ty = self.g.type(v)
                if ty in (VertexType.Z, VertexType.X):
                    # 1) soit via annotation store
                    ann = self.get_ann(v, None)
                    if ann is not None:
                        labels[v] = f"q{ann}"  # si ann = qubit (int)
                    else:
                        # 2) fallback direct au qubit du graph
                        labels[v] = f"q{self.g.qubit(v)}"

        zx.draw(self.g, labels=labels, figsize=figsize)

    # def display2(
    # self,
    # *,
    # show_annotations: bool = True,
    # annotation_formatter: Optional[Callable[[Any], str]] = None,
    # figsize: tuple = (8, 6),
    # ):
    #     """
    #     Display the ZX graph. In PyZX 0.9.0, zx.draw(labels=...) expects a bool or a dict,
    #     not a vdata key. Passing a string makes it show vertex ids (what you saw).
    #     """
    #     if annotation_formatter is None:
    #         annotation_formatter = lambda x: str(x)

    #     labels = False
    #     if show_annotations:
    #         labels = {}
    #         for v in self.g.vertices():
    #             ann = self.get_ann(v, None)
    #             if ann is not None:
    #                 labels[v] = annotation_formatter(ann)

    #     # zx.draw exists and takes labels=... :contentReference[oaicite:1]{index=1}
    #     return zx.draw(self.g, labels=labels, figsize=figsize)

    # def display3(
    #     self,
    #     *,
    #     show_annotations: bool = True,
    #     annotation_formatter: Optional[Callable[[Any], str]] = None,
    #     figsize: tuple = (10, 6),
    #     show: bool = True,
    # ):
    #     """
    #     Correct display for PyZX 0.9.0:
    #     zx.draw(labels=...) must be a dict (or False/True), not a vdata key string.
    #     """
    #     if annotation_formatter is None:
    #         annotation_formatter = lambda x: str(x)

    #     labels = False
    #     if show_annotations:
    #         labels = {}
    #         for v in self.g.vertices():
    #             ann = self.get_ann(v, None)
    #             if ann is not None:
    #                 labels[v] = annotation_formatter(ann)

    #     fig = zx.draw(self.g, labels=labels, figsize=figsize)

    #     if show:
    #         import matplotlib.pyplot as plt
    #         plt.show()

    #     return fig



    # --------------------------------
    # Equality
    # --------------------------------

    def equals(
        self,
        other: "AnnotatedZX",
        *,
        check_semantic: bool = True,
        check_annotations: bool = True,
        preserve_scalar: bool = True,
        annotation_eq: Optional[Callable[[Any,Any],bool]] = None
    ) -> bool:
        """
        Test equality of two AnnotatedZX graphs.

        Parameters
        ----------
        check_semantic:
            If True, compare ZX tensors (linear maps).
        check_annotations:
            If True, also compare annotation payloads.
        preserve_scalar:
            Passed to zx.compare_tensors.

        Returns
        -------
        bool
        """
        # 1) ZX semantic equality
        if check_semantic:
            try:
                zx.compare_tensors(self.g, other.g, preserve_scalar=preserve_scalar)
            except Exception:
                return False

        # 2) Annotation equality
        if not check_annotations:
            return True

        if annotation_eq is None:
            annotation_eq = lambda a, b: a == b

        # vertex correspondence must exist
        if len(self.g.vertices()) != len(other.g.vertices()):
            return False

        # Compare per-vertex annotations
        for v in self.g.vertices():
            if v not in other.g.vertices():
                return False

            ann1 = self.get_ann(v, None)
            ann2 = other.get_ann(v, None)

            if ann1 is None and ann2 is None:
                continue
            if ann1 is None or ann2 is None:
                return False
            if self.store[ann1] != other.store[ann2]:
                return False

        return True

    # --------------------------------
    # Vertex/Edge creation with copying
    # --------------------------------

    def add_vertex(
        self,
        *,
        ty: VertexType = VertexType.Z,
        qubit: int = 0,
        row: int = 0,
        phase: Any = 0,
        ground: bool = False,
        ann: Any = None,
    ) -> int:
        v = self.g.add_vertex(ty=ty, qubit=qubit, row=row, phase=phase, ground=ground)
        if ann is not None:
            self.set_ann(v, ann)
        return v

    def add_edge(self, s: int, t: int, *, edgetype: EdgeType = EdgeType.SIMPLE) -> None:
        self.g.add_edge((s, t), edgetype=edgetype)

    def _copy_vertex_to(self, src_v: int, dst: "AnnotatedZX") -> int:
        """Create a vertex in dst with copied structural attrs + vdata.
        Also copies referenced annotation payloads (ann_id) into dst.store.
        """
        ty = self.g.type(src_v)
        q = self.g.qubit(src_v)
        r = self.g.row(src_v)

        # Some vertex types don't carry phase; safe to query only for non-boundary
        ph = self.g.phase(src_v) if ty != VertexType.BOUNDARY else None
        ground = self.g.is_ground(src_v)

        new_v = dst.g.add_vertex(ty=ty, qubit=q, row=r, phase=ph, ground=ground)

        # Copy vdata keys (including ann_id)
        for k in self.g.vdata_keys(src_v):
            dst.g.set_vdata(new_v, k, self.g.vdata(src_v, k))

        # Copy payload if ann_id exists
        if self.ANN_KEY in self.g.vdata_keys(src_v):
            aid = self.g.vdata(src_v, self.ANN_KEY, None)
            if aid is not None and aid in self.store:
                dst.store[aid] = self.store[aid]

        return new_v

    # ---------------------------
    # Extract / Insert subgraphs
    # ---------------------------

    def extract_subgraph(
        self,
        verts: Iterable[int],
        *,
        include_boundary: bool = True,
    ) -> SubgraphBundle:
        """Extract an induced subgraph on 'verts' into a NEW AnnotatedZX.

        - Copies vertices + vdata + payloads.
        - Copies only internal edges among verts.
        - Optionally returns boundary cut edges that connect inside->outside.
        """
        V = set(verts)
        sub = AnnotatedZX(zx.Graph())  # you may pick a backend matching self.g if needed
        host_to_sub: Dict[int, int] = {}

        # 1) Copy vertices
        for v in V:
            host_to_sub[v] = self._copy_vertex_to(v, sub)

        # 2) Copy internal edges
        for e in self.g.edges():
            s = self.g.edge_s(e)
            t = self.g.edge_t(e)
            if s in V and t in V:
                et = self.g.edge_type(e)
                sub.g.add_edge((host_to_sub[s], host_to_sub[t]), edgetype=et)

        # 3) Boundary (cut) edges
        boundary: List[CutEdge] = []
        if include_boundary:
            for e in self.g.edges():
                s = self.g.edge_s(e)
                t = self.g.edge_t(e)
                if (s in V) ^ (t in V):  # exactly one inside
                    inside_host = s if s in V else t
                    outside_host = t if s in V else s
                    boundary.append(
                        CutEdge(
                            inside=host_to_sub[inside_host],   # sub-vertex id
                            outside=outside_host,              # host-vertex id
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
        """Insert (paste) bundle.sub into self using BaseGraph.merge().

        Returns mapping: sub_vertex_id -> new_host_vertex_id.

        - reconnect_boundary: reconnect cut edges inside(sub)->outside(host)
        - extra_connections: list of (host_v, sub_v, edgetype) edges to add after merge
        """
        subg = bundle.sub.g
        old_sub_vertices = list(subg.vertices())

        # merge returns new ids of inserted vertices in same order as other.vertices()
        new_vertices, _new_edges = self.g.merge(subg)

        if len(old_sub_vertices) != len(new_vertices):
            raise RuntimeError("merge(): inconsistent vertex list size (backend mismatch?)")

        sub_to_host = {old: new for old, new in zip(old_sub_vertices, new_vertices)}

        # Copy payloads for ann_id referenced in pasted vertices
        for old_v in old_sub_vertices:
            if self.ANN_KEY in subg.vdata_keys(old_v):
                aid = subg.vdata(old_v, self.ANN_KEY, None)
                if aid is not None and aid in bundle.sub.store:
                    self.store[aid] = bundle.sub.store[aid]

        # Reconnect boundary
        if reconnect_boundary:
            for ce in bundle.boundary:
                inside_new_host = sub_to_host[ce.inside]
                self.g.add_edge((inside_new_host, ce.outside), edgetype=ce.edgetype)

        # Extra connections
        if extra_connections:
            for host_v, sub_v, et in extra_connections:
                self.g.add_edge((host_v, sub_to_host[sub_v]), edgetype=et)

        return sub_to_host

    @classmethod
    def from_qiskit(
        cls,
        qc,  # qiskit.QuantumCircuit
        *,
        annotate_spiders: bool = True,
        spider_payload_fn: Optional[Callable[[int, int, VertexType], Any]] = None,
    ) -> "AnnotatedZX":
        """
        Build an AnnotatedZX from a Qiskit QuantumCircuit.

        Annotations:
          - For each spider (VertexType.Z or VertexType.X), payload defaults to the
            graph qubit index g.qubit(v) at creation time (i.e. the wire it lies on).

        Parameters
        ----------
        qc:
          Qiskit QuantumCircuit.
        annotate_spiders:
          If True, attach payload on Z/X vertices.
        spider_payload_fn:
          Optional custom function to build payload:
            payload = spider_payload_fn(v, g.qubit(v), g.type(v))
          If None -> payload is just the qubit index (int).

        Returns
        -------
        AnnotatedZX
        """
        # -------- 1) Convert Qiskit -> PyZX Circuit --------
        circ = None

        # Route A: direct from_qiskit (exists on some PyZX versions)
        try:
            if hasattr(zx, "Circuit") and hasattr(zx.Circuit, "from_qiskit"):
                circ = zx.Circuit.from_qiskit(qc)
        except Exception:
            circ = None

        # Route B: via QASM2 -> PyZX Circuit
        if circ is None:
            qasm_str = None

            # Qiskit newer: qasm2.dumps
            try:
                from qiskit.qasm2 import dumps as qasm2_dumps  # qiskit-terra
                qasm_str = qasm2_dumps(qc)
            except Exception:
                qasm_str = None

            # Qiskit older: qc.qasm()
            if qasm_str is None:
                try:
                    qasm_str = qc.qasm()
                except Exception as e:
                    raise RuntimeError(
                        "Could not export circuit to QASM2. "
                        "Try installing qiskit-qasm2 or use an older QuantumCircuit.qasm()."
                    ) from e

            # Build PyZX Circuit from QASM string
            try:
                # Common in PyZX: Circuit.from_qasm(qasm_str)
                if hasattr(zx, "Circuit") and hasattr(zx.Circuit, "from_qasm"):
                    circ = zx.Circuit.from_qasm(qasm_str)
                else:
                    # Fallback: some installs expose it under pyzx.circuit
                    import pyzx.circuit as zxc
                    circ = zxc.Circuit.from_qasm(qasm_str)
            except Exception as e:
                raise RuntimeError(
                    "Failed to parse QASM into a PyZX Circuit. "
                    "Check that the QASM is OpenQASM 2.0 compatible and that PyZX is installed correctly."
                ) from e

        # -------- 2) Convert PyZX Circuit -> PyZX Graph --------
        try:
            g = circ.to_graph()
        except Exception:
            # fallback name (some versions)
            try:
                g = zx.circuit_to_graph(circ)
            except Exception as e:
                raise RuntimeError(
                    "Could not convert PyZX Circuit to Graph. "
                    "Expected circ.to_graph() or zx.circuit_to_graph(circ) to exist."
                ) from e

        out = cls(g)

        # -------- 3) Annotate spiders with their qubit index --------
        if annotate_spiders:
            if spider_payload_fn is None:
                spider_payload_fn = lambda v, q, ty: q

            for v in out.g.vertices():
                ty = out.g.type(v)
                if ty in (VertexType.Z, VertexType.X):
                    q = out.g.qubit(v)
                    payload = spider_payload_fn(v, q, ty)
                    print(payload)
                    out.set_ann(v, payload)
                    #out.set_all_vertex_label()

        return out


    # --------------------------
    # Hooked spider simplification
    # --------------------------

    def _apply_rewrite_plan(self, plan: Tuple[Any, List[int], List[int], Any]) -> bool:
        """Apply (edge_table_to_add, vertices_to_remove, edges_to_remove, changed)."""
        etab, v_remove, e_remove, changed = plan

        if e_remove:
            self.g.remove_edges(e_remove)
        if etab:
            self.g.add_edge_table(etab)
        if v_remove:
            self.g.remove_vertices(v_remove)

        return bool(changed)

    def spider_simp_hooked(self, *, num: int = -1) -> bool:
        """Run spider fusion with hook calls on (keep, removed) per match."""
        matches = zx.rules.match_spider_parallel(self.g, num=num)
        if not matches:
            return False

        plan = zx.rules.spider(self.g, matches)

        # Expect a 4-tuple plan
        if not (isinstance(plan, tuple) and len(plan) == 4):
            raise RuntimeError(
                "Unexpected return from zx.rules.spider(). "
                "Adapt spider_simp_hooked() to your local PyZX 0.9.0 build."
            )

        etab, v_remove, e_remove, changed = plan
        v_remove_set = set(v_remove)

        # Call hook BEFORE applying deletions
        for (v1, v2) in matches:
            r1 = v1 in v_remove_set
            r2 = v2 in v_remove_set
            if r1 ^ r2:
                removed = v1 if r1 else v2
                keep = v2 if r1 else v1
                self._call_spider_hook(keep, removed, (v1, v2))

        # Apply plan
        self._apply_rewrite_plan((etab, v_remove, e_remove, changed))
        return bool(changed)

    # --------------------------
    # full_reduce_hooked (spiders only)
    # --------------------------

    def full_reduce_hooked(
        self,
        *,
        max_iters: int = 100,
        spider_num: int = -1,
        spider_safety_loop: bool = True,
    ) -> bool:
        """A 'full_reduce'-style loop:
        - Reuses simplify passes as much as possible
        - Routes ALL spider fusions through spider_simp_hooked()

        spider_safety_loop:
          If True, we repeatedly apply spider_simp_hooked() to a fixpoint
          at key moments (useful if other passes create new spider fusions).
        """
        changed_any = False

        def apply(fn) -> bool:
            out = fn(self.g)
            # simplify fns usually return bool; treat None conservatively
            return bool(out) if out is not None else True

        for _ in range(max_iters):
            changed_round = False

            # 0) Put graph in a canonical-ish form
            changed_round |= apply(simp.to_graph_like)

            # 1) Local cleanups that don't "need" spider fusion hooks
            changed_round |= apply(simp.id_simp)

            # 2) Spider fusions HOOKED (possibly to fixpoint)
            if spider_safety_loop:
                while True:
                    c = apply(simp.spider_simp)
                    if not c:
                        break
                    changed_round |= c
            else:
                changed_round |= apply(simp.spider_simp)

            # 3) Other powerful passes (reuse PyZX)
            changed_round |= apply(simp.pivot_simp)
            changed_round |= apply(simp.lcomp_simp)
            changed_round |= apply(simp.bialg_simp)
            changed_round |= apply(simp.supplementarity_simp)

            # 4) Another safety spider sweep (optional but recommended)
            if spider_safety_loop:
                while True:
                    c = apply(simp.spider_simp)
                    if not c:
                        break
                    changed_round |= c

            changed_any |= changed_round
            if not changed_round:
                break

        return changed_any


# -----------------------------
# Example custom spider fuse hook
# -----------------------------

def origin_qubit_removed_vertex_hook(ax: AnnotatedZX, rule: str, removed: int, target: Optional[int], match: Any) -> None:
    """Policy for pivot/lcomp deletions:
    - If removed has ann and target exists:
        - if target has no ann: move
        - else merge into target (keep target origin_qubit, extend merged_from)
    - If no target: keep nothing (or log if you want)
    """
    if target is None:
        # optional: log removals somewhere
        return

    ann_r = ax.get_ann(removed, None)
    if ann_r is None:
        return

    ann_t = ax.get_ann(target, None)

    # If target is empty -> move annotation
    if ann_t is None:
        ax.move_annotation(removed, target, clear_src=True)
        return

    # Merge if both exist and both are SpiderAnn (or int)
    def to_spiderann(x):
        if isinstance(x, SpiderAnn):
            return x
        if isinstance(x, int):
            return SpiderAnn(origin_qubit=x, merged_from=())
        return None

    sr = to_spiderann(ann_r)
    st = to_spiderann(ann_t)

    # if not convertible, fallback: keep target as-is
    if sr is None or st is None:
        ax._set_ann_id(removed, None)
        return

    merged = tuple(dict.fromkeys((st.origin_qubit,) + st.merged_from + (sr.origin_qubit,) + sr.merged_from))
    ax.set_ann(target, SpiderAnn(origin_qubit=st.origin_qubit, merged_from=merged), ann_id=ax._ann_id(target))

    # detach removed vertex annotation reference
    ax._set_ann_id(removed, None)

def example_spider_fuse_hook(ax: AnnotatedZX, keep: int, removed: int, rule: str, match: Any) -> None:
    """Example policy:
    - If only removed has annotation: move it to keep
    - If both have annotations: combine into a new dict stored under keep's ann_id
    - Clear removed ann_id (optional)
    """
    aid_k = ax._ann_id(keep)
    aid_r = ax._ann_id(removed)

    ann_k = ax.store.get(aid_k) if aid_k else None
    ann_r = ax.store.get(aid_r) if aid_r else None

    if ann_k is None and ann_r is not None:
        ax.move_annotation(removed, keep)
        return

    if ann_k is not None and ann_r is None:
        # keep as-is
        return

    if ann_k is None and ann_r is None:
        return

    # both exist
    ax.store[aid_k] = {
        "type": "spider_fused",
        "rule": rule,
        "match": match,
        "keep": ann_k,
        "removed": ann_r,
    }
    # clear removed vertex reference
    ax._set_ann_id(removed, None)
    # optional: delete payload for removed ann_id (only if you're sure nothing else references it)
    # if aid_r in ax.store:
    #     del ax.store[aid_r]


# -----------------------------
# Minimal usage sketch
# -----------------------------
if __name__ == "__main__":
    A = AnnotatedZX(zx.Graph())
    A.set_spider_fuse_hook(example_spider_fuse_hook)

    # build a tiny example (two Z spiders connected => can fuse)
    v1 = A.add_vertex(ty=VertexType.Z, qubit=0, row=0, phase=0, ann={"name": "v1"})
    v2 = A.add_vertex(ty=VertexType.Z, qubit=0, row=1, phase=0, ann={"name": "v2"})
    A.add_edge(v1, v2)

    # run hooked reduction
    A.full_reduce_hooked()

    # extract/paste example
    verts = list(A.g.vertices())
    bundle = A.extract_subgraph(verts, include_boundary=True)

    B = AnnotatedZX(zx.Graph())
    B.insert_subgraph(bundle, reconnect_boundary=False)
