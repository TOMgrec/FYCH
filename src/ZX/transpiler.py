"""
Transpiler helpers (work-in-progress).

The goal of this module is to expose a higher-level "Transpiler" object that can:
- run full graph-level reduction on an AnnotatedZX,
- select and optimize subgraphs (hardware-aware later),
- return a simplified circuit in the target gate set.

For now, only the structure + a default vertex-selection heuristic is provided.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

from src.ZX.zx_and_data_v2 import AnnotatedZX
from src.core.gate import IBM_GATESET


VertexSelector = Callable[[AnnotatedZX, int], Sequence[int]]


class Transpiler:
    """A small convenience wrapper around an AnnotatedZX graph."""

    def __init__(self, graph: AnnotatedZX) -> None:
        self.g = graph
        self.base_gateset = IBM_GATESET

    # ------------------------------------------------------------------
    # Selection rules
    # ------------------------------------------------------------------

    @staticmethod
    def select_top_degree_vertices(ax: AnnotatedZX, n: int) -> list[int]:
        """Return the `n` vertices of highest degree (descending)."""
        vertices = list(ax.g.vertices())
        if n > len(vertices):
            raise ValueError("n is larger than the number of vertices in the graph.")
        vertices.sort(key=lambda v: ax.g.vertex_degree(v), reverse=True)
        return vertices[:n]

    # ------------------------------------------------------------------
    # Core passes
    # ------------------------------------------------------------------

    def full_reduce(self, *, quiet: bool = True) -> None:
        """Run the project reduction loop (keeps annotations consistent)."""
        # `quiet` is forwarded to simplify passes in simplifyZX via AnnotatedZX.full_reduce_hooked.
        self.g.full_reduce_hooked(quiet=quiet)

    def optimize_subgraph(self, selector: Optional[VertexSelector] = None, *, n: int = 10) -> None:
        """Extract a subgraph and optimize it (placeholder).

        Parameters
        ----------
        selector:
            Function `(ax, n) -> vertices`. If None, uses top-degree heuristic.
        n:
            Size of the region.
        """
        selector = selector or Transpiler.select_top_degree_vertices
        _region = selector(self.g, n)

        # TODO: implement using:
        #   bundle = self.g.extract_subgraph(...)
        #   boxify_subgraph(bundle, ...)
        #   bundle.sub.full_reduce_hooked()
        #   frag = zx_subgraph_to_annotatedzx(bundle.sub)
        #   replace_subgraph_by_fragment(self.g, bundle, frag)
        raise NotImplementedError("Subgraph optimization is not implemented yet.")
