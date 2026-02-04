"""
Local ZX-based transpilation utilities.

This module implements an "iterative ZX transpile" pipeline:
Qiskit QuantumCircuit -> AnnotatedZX -> global simplify -> local subgraph extraction
-> local simplify + circuit extraction -> reinsertion -> final circuit extraction.

Used by `tests.py`.
"""

from __future__ import annotations

from typing import Optional, Set, Tuple

import pyzx as zx
from pyzx.utils import EdgeType, VertexType
from qiskit import QuantumCircuit

from src.ZX.zx_and_data_v2 import AnnotatedZX, SubgraphBundle


def select_top_degree_vertices(g: zx.BaseGraph, n: int) -> Set[int]:
    """Return the `n` vertices with the largest degree."""
    vs = list(g.vertices())
    vs.sort(key=lambda v: g.vertex_degree(v), reverse=True)
    return set(vs[:n])


def pyzx_circuit_to_qiskit(circ: zx.Circuit) -> QuantumCircuit:
    """Convert a PyZX Circuit to a Qiskit QuantumCircuit via OpenQASM2."""
    qasm = circ.to_qasm()
    try:
        # Qiskit newer
        from qiskit import qasm2
        return qasm2.loads(qasm)
    except Exception:
        # Fallback older
        return QuantumCircuit.from_qasm_str(qasm)


def ensure_valid_box(g: zx.BaseGraph) -> bool:
    """Best-effort checks before calling `zx.extract_circuit(g)`."""
    if len(g.inputs()) == 0 or len(g.outputs()) == 0:
        return False
    try:
        import pyzx.simplify as simp_ref
        simp_ref.to_graph_like(g)
        return True
    except Exception:
        return False


def boxify_subgraph(bundle: SubgraphBundle, host_g: zx.BaseGraph) -> Tuple[list[int], list[int]]:
    """Add BOUNDARY vertices in `bundle.sub` for each cut-edge.

    Heuristic:
      If outside is at a smaller row than inside => boundary is considered an input.
      Else => output.
    """
    sub = bundle.sub
    inputs: list[int] = []
    outputs: list[int] = []

    for ce in bundle.boundary:
        b = sub.g.add_vertex(ty=VertexType.BOUNDARY)
        sub.g.add_edge((b, ce.inside), edgetype=ce.edgetype)

        if host_g.row(ce.outside) < host_g.row(ce.inside):
            inputs.append(b)
        else:
            outputs.append(b)

    sub.g.set_inputs(inputs)
    sub.g.set_outputs(outputs)
    return inputs, outputs


def zx_subgraph_to_annotatedzx(sub_ax: AnnotatedZX) -> Optional[AnnotatedZX]:
    """Try to extract a circuit from `sub_ax`, then re-import as an AnnotatedZX (fresh IDs)."""
    g = sub_ax.g
    if not ensure_valid_box(g):
        return None
    try:
        circ = zx.extract_circuit(g)
    except Exception:
        return None

    qc = pyzx_circuit_to_qiskit(circ)
    return AnnotatedZX.from_qiskit(qc, annotate_spiders=True)


def replace_subgraph_by_fragment(ax: AnnotatedZX, bundle: SubgraphBundle, frag_ax: AnnotatedZX) -> None:
    """Delete the original region and insert `frag_ax`, reconnecting boundary edges."""
    removed_host_vertices = set(bundle.host_to_sub.keys())
    ax.g.remove_vertices(list(removed_host_vertices))

    new_vertices, _ = ax.g.merge(frag_ax.g)
    mapping = dict(zip(list(frag_ax.g.vertices()), new_vertices))

    for ce in bundle.boundary:
        new_inside = mapping[ce.inside]
        ax.g.add_edge((new_inside, ce.outside), edgetype=ce.edgetype)

    ax.store.update(frag_ax.store)


def iterative_zx_transpile(
    qc: QuantumCircuit,
    *,
    chunk_size: int = 10,
    max_rounds: int = 40,
    debug_draw: bool = False,
) -> QuantumCircuit:
    """Full pipeline: Qiskit -> AnnotatedZX -> iterative local ZX rewrites -> Qiskit."""

    ax = AnnotatedZX.from_qiskit(qc, annotate_spiders=True)
    if debug_draw:
        zx.draw(ax.g)

    # warm-up global simplify
    for _ in range(5):
        ax.full_reduce_hooked()

    if debug_draw:
        zx.draw(ax.g)

    for _ in range(max_rounds):
        ax.full_reduce_hooked()

        region = select_top_degree_vertices(ax.g, chunk_size)
        if not region:
            break

        bundle = ax.extract_subgraph(region, include_boundary=True)
        boxify_subgraph(bundle, ax.g)

        bundle.sub.full_reduce_hooked()

        frag_ax = zx_subgraph_to_annotatedzx(bundle.sub)
        if frag_ax is None:
            # If the extracted subgraph is not circuit-extractable, skip (or stop).
            break

        replace_subgraph_by_fragment(ax, bundle, frag_ax)

        if debug_draw:
            zx.draw(ax.g)

        if len(ax.g.vertices()) < chunk_size:
            break

    ax.full_reduce_hooked()
    if debug_draw:
        zx.draw(ax.g)

    final_circ = zx.extract_circuit(ax.g)
    return pyzx_circuit_to_qiskit(final_circ)
