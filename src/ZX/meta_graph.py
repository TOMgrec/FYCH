import pyzx as zx
from dataclasses import dataclass

@dataclass
class SpiderInfo:
    logical_qubit: int | None = None
    time: int | None = None
    kind: str = ""          # e.g. "input", "Z_phase", "CNOT_ctrl", ...
    note: str = ""          # free text, weights, whatever you want


class MetaGraph(zx.graph.graph_s.GraphS):
    """GraphS + metadata that tracks spiders through rewrites as much as possible."""
    def __init__(self):
        super().__init__()
        self.meta: dict[int, SpiderInfo] = {}
        self.time_counter = 0

    # --- creation / deletion hooks -------------------------

    def add_vertex(self, *args, **kwargs) -> int:
        """Add a vertex and create blank metadata for it."""
        v = super().add_vertex(*args, **kwargs)
        # Ensure every vertex has a SpiderInfo entry
        if v not in self.meta:
            self.meta[v] = SpiderInfo()
        return v

    def remove_vertex(self, v: int):
        """Remove vertex and its metadata."""
        self.meta.pop(v, None)
        return super().remove_vertex(v)

    # optional: if some rewrites leave "dangling" metadata, call this
    def sync_meta(self):
        """Remove metadata entries for vertices that no longer exist."""
        existing = set(self.vertices())
        for v in list(self.meta.keys()):
            if v not in existing:
                del self.meta[v]
