import pyzx as zx
from .meta_graph import MetaGraph, SpiderInfo

class ZXWeighted(MetaGraph):
    def __init__(self, n_qubits: int):
        super().__init__()
        self.n_qubits = n_qubits
        self.inputs_vertices: list[int] = []
        self.outputs_vertices: list[int] = []
        self.current_node: list[int] = [None]*n_qubits

        # create input spiders
        for q in range(n_qubits):
            v = self.add_vertex(ty=zx.VertexType.Z)
            self.set_qubit(v, q)
            self.set_row(v, 0)
            self.meta[v].logical_qubit = q
            self.meta[v].time = 0
            self.meta[v].kind = "input"

            self.inputs_vertices.append(v)
            self.current_node[q] = v

    def _new_spider(self, q: int, vtype, phase=0.0, kind=""):
        self.time_counter += 1
        v_old = self.current_node[q]

        v = self.add_vertex(ty=vtype, phase=phase)
        self.set_qubit(v, q)
        self.set_row(v, self.time_counter)
        self.add_edge(v_old, v)

        info = self.meta[v]
        info.logical_qubit = q
        info.time = self.time_counter
        info.kind = kind

        self.current_node[q] = v
        return v

    def add_z_phase(self, q: int, phase, kind="Z_phase"):
        return self._new_spider(q, zx.VertexType.Z, phase, kind)

    def add_x_phase(self, q: int, phase, kind="X_phase"):
        return self._new_spider(q, zx.VertexType.X, phase, kind)

    def add_h(self, q: int):
        self.time_counter += 1
        v_old = self.current_node[q]

        v = self.add_vertex(ty=zx.VertexType.Z)
        self.set_qubit(v, q)
        self.set_row(v, self.time_counter)
        self.add_edge(v_old, v, ty=zx.EdgeType.HADAMARD)

        info = self.meta[v]
        info.logical_qubit = q
        info.time = self.time_counter
        info.kind = "H"

        self.current_node[q] = v
        return v

    def add_cnot(self, ctrl: int, targ: int):
        self.time_counter += 1
        vc_old = self.current_node[ctrl]
        vt_old = self.current_node[targ]

        vc = self.add_vertex(ty=zx.VertexType.Z)
        vt = self.add_vertex(ty=zx.VertexType.X)

        self.set_qubit(vc, ctrl)
        self.set_qubit(vt, targ)
        self.set_row(vc, self.time_counter)
        self.set_row(vt, self.time_counter)

        self.add_edge(vc_old, vc)
        self.add_edge(vt_old, vt)
        self.add_edge(vc, vt)

        self.meta[vc].logical_qubit = ctrl
        self.meta[vc].time = self.time_counter
        self.meta[vc].kind = "CNOT_ctrl"

        self.meta[vt].logical_qubit = targ
        self.meta[vt].time = self.time_counter
        self.meta[vt].kind = "CNOT_targ"

        self.current_node[ctrl] = vc
        self.current_node[targ] = vt
        return vc, vt

    @classmethod
    def from_zx_circuit(cls, circ: zx.Circuit) -> "ZXWeighted":
        """
        Build an AnnotatedZX from a PyZX Circuit by iterating gates
        and inserting ZX gadgets step by step.
        Currently handles a small gate set; extend as needed.
        """
        g = cls(circ.qubits)

        for gate in circ.gates:
            name = gate.name.upper()
            qs = gate.qubits

            if name in ["Z", "RZ", "S", "T"]:
                q = qs[0]
                phase = getattr(gate, "phase", getattr(gate, "angle", 0.0))
                g.add_z_phase(q, phase)

            elif name in ["X", "RX"]:
                q = qs[0]
                phase = getattr(gate, "phase", getattr(gate, "angle", 0.0))
                g.add_x_phase(q, phase)

            elif name == "H":
                g.add_h(qs[0])

            elif name in ["CNOT", "CX"]:
                ctrl, targ = qs
                g.add_cnot(ctrl, targ)

            else:
                # you can decompose unsupported gates to this basis first,
                # or extend this mapping.
                raise NotImplementedError(f"Gate {name} not handled in AnnotatedZX.from_zx_circuit")

        # add outputs
        g.time_counter += 1
        for q in range(g.n_qubits):
            v_last = g.current_node[q]
            v_out = g.add_vertex(ty=zx.VertexType.Z)
            g.set_qubit(v_out, q)
            g.set_row(v_out, g.time_counter)

            if v_last is not None:
                g.add_edge(v_last, v_out)

            info = g.meta[v_out]
            info.logical_qubit = q
            info.time = g.time_counter
            info.kind = "output"

            g.outputs.append(v_out)

        g.set_inputs(g.inputs_vertices)
        g.set_outputs(g.outputs_vertices)
        return g
    
    @classmethod
    def from_graph(cls, g: zx.Graph) -> "ZXWeighted":
        """Create an AnnotatedZX (or subclass) by copying a pyzx.Graph."""
        try:
            n_qubits = g.qubit_count()
        except Exception:
            # Fallback if qubit_count is not available
            n_qubits = 0

        # Create instance (of cls, so it works for ZXWeighted as well)
        obj = cls(n_qubits)

        # Wipe the default inputs/structure created in __init__
        for v in list(obj.vertices()):
            obj.remove_vertex(v)
        obj.inputs_vertices.clear()
        obj.outputs_vertices.clear()
        obj.current_node = [None] * n_qubits
        obj.meta.clear()
        obj.time_counter = 0

        vmap: dict[int, int] = {}
        max_row = 0

        # Copy vertices
        for v in g.vertices():
            t = g.type(v)
            nv = obj.add_vertex(t)
            obj.set_phase(nv, g.phase(v))

            # qubit / row if present
            try:
                q = g.qubit(v)
                obj.set_qubit(nv, q)
            except Exception:
                q = None

            try:
                r = g.row(v)
                obj.set_row(nv, r)
                if r is not None and r > max_row:
                    max_row = r
            except Exception:
                r = None

            # basic metadata
            kind = ""
            if t == zx.VertexType.BOUNDARY:
                kind = "boundary"

            obj.meta[nv] = SpiderInfo(
                logical_qubit=q,
                time=r,
                kind=kind,
                note="",
            )

            vmap[v] = nv

        # Copy edges
        for (u, v) in g.edges():
            et = g.edge_type((u, v))
            obj.add_edge((vmap[u], vmap[v]), et)

        # Copy inputs/outputs if defined
        try:
            ins = list(g.inputs_ve)
            outs = list(g.outputs())
        except Exception:
            ins, outs = [], []

        if ins:
            obj.inputs_vertices = [vmap[v] for v in ins]
            obj.set_inputs(obj.inputs_vertices)
        if outs:
            obj.outputs_vertices = [vmap[v] for v in outs]
            obj.set_outputs(obj.outputs_vertices)

        # Keep a reasonable "time counter"
        obj.time_counter = max_row

        return obj
    
    def strip_annotations(self) -> zx.Graph:
        """
        Convert an AnnotatedZX graph into a standard PyZX zx.Graph.
        Preserves:
        - vertex types
        - phases
        - qubits
        - rows
        - edges and edge types
        - inputs / outputs
        Removes:
        - all metadata (SpiderInfo, etc.)
        - any custom fields from AnnotatedZX
        """

        # Create a plain graph
        g = zx.Graph()

        # Map annotated vertex -> fresh vertex
        vmap = {}

        # ---- Copy vertices ----
        for v in self.vertices():
            t = self.type(v)
            nv = g.add_vertex(t)
            g.set_phase(nv, self.phase(v))

            # copy qubit if available
            try:
                q = self.qubit(v)
                if q is not None:
                    g.set_qubit(nv, q)
            except Exception:
                pass

            # copy row if available
            try:
                r = self.row(v)
                if r is not None:
                    g.set_row(nv, r)
            except Exception:
                pass

            vmap[v] = nv

        # ---- Copy edges ----
        for (u, v) in self.edges():
            et = self.edge_type((u, v))
            g.add_edge((vmap[u], vmap[v]), et)

        # ---- Copy inputs/outputs if present ----
        try:
            ins = list(self.inputs())
            if ins:
                g.set_inputs([vmap[v] for v in ins])
        except Exception:
            pass

        try:
            outs = list(self.outputs())
            if outs:
                g.set_outputs([vmap[v] for v in outs])
        except Exception:
            pass

        return g

    @staticmethod
    def debug_graph_for_extraction(g):
        print("num qubits:", g.qubit_count())
        print("num inputs:", g.num_inputs(), "inputs:", list(g.inputs()))
        print("num outputs:", g.num_outputs(), "outputs:", list(g.outputs()))
        print("num vertices:", g.num_vertices())
        print("num edges:", g.num_edges())
        print("is_graph_like(strict=False):", zx.simplify.is_graph_like(g, strict=False))
        print("is_graph_like(strict=True):", zx.simplify.is_graph_like(g, strict=True))

    def circuit_from_annotated(self):
        g_plain = self.strip_annotations()
        self.add_missing_inputs_outputs()
        g_like = g_plain.copy()
        zx.simplify.to_graph_like(g_like)
        self.debug_graph_for_extraction(g_like)
        return zx.extract_circuit(g_like)
    
    def add_missing_inputs_outputs(self) -> None:
        """
        Ensure g has one input and one output per qubit.
        We assume:
        - g.qubit(v) is defined for all vertices,
        - g.row(v) is defined (so we can find leftmost/rightmost on each qubit).

        Modifies g in-place:
        - adds BOUNDARY vertices for inputs/outputs,
        - connects them with SIMPLE edges,
        - calls set_inputs / set_outputs.
        """
        try:
            n_qubits = self.qubit_count()
        except Exception:
            # fallback if qubit_count is not available
            # infer from max qubit index
            qs = [self.qubit(v) for v in self.vertices() if self.qubit(v) is not None]
            n_qubits = max(qs) + 1 if qs else 0

        if n_qubits == 0:
            return  # nothing to do

        # If graph already has inputs/outputs, don't touch them
        try:
            if self.num_inputs() > 0 or self.num_outputs() > 0:
                return
        except Exception:
            pass

        inputs = []
        outputs = []

        for q in range(n_qubits):
            # collect all vertices on qubit q with their row
            vs_q = []
            for v in self.vertices():
                try:
                    if self.qubit(v) == q:
                        r = self.row(v)
                        vs_q.append((r, v))
                except Exception:
                    continue

            if not vs_q:
                # no vertex on this qubit? skip
                continue

            vs_q.sort(key=lambda x: x[0])
            row_min, v_min = vs_q[0]
            row_max, v_max = vs_q[-1]

            # create input boundary
            b_in = self.add_vertex(ty=zx.VertexType.BOUNDARY)
            self.add_edge((b_in, v_min))  # SIMPLE edge
            inputs.append(b_in)

            # create output boundary
            b_out = self.add_vertex(ty=zx.VertexType.BOUNDARY)
            self.add_edge((b_out, v_max))
            outputs.append(b_out)

        if inputs:
            self.set_inputs(inputs)
        if outputs:
            self.set_outputs(outputs)