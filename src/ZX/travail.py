from pyzx.utils import VertexType, EdgeType
import pyzx as zx
from src.ZX.zx_and_data_v2 import AnnotatedZX
from qiskit import QuantumCircuit

def select_top_degree_vertices(g, n: int):
    vs = list(g.vertices())
    vs.sort(key=lambda v: g.vertex_degree(v), reverse=True)
    return set(vs[:n])

def pyzx_circuit_to_qiskit(circ) -> QuantumCircuit:
    # PyZX Circuit -> QASM (OpenQASM2)
    qasm = circ.to_qasm()

    # Qiskit: parse QASM2
    try:
        # Qiskit "moderne"
        from qiskit import qasm2
        return qasm2.loads(qasm)
    except Exception:
        # Fallback Qiskit plus ancien
        return QuantumCircuit.from_qasm_str(qasm)

def boxify_subgraph(bundle, host_g):
    """
    Ajoute des vertices BOUNDARY dans bundle.sub pour chaque cut-edge.
    Déclare inputs / outputs selon la position (row).
    Retourne l'ordre des ports.
    """
    sub = bundle.sub
    inputs = []
    outputs = []

    for ce in bundle.boundary:
        inside = ce.inside
        outside = ce.outside
        et = ce.edgetype

        b = sub.g.add_vertex(ty=VertexType.BOUNDARY)
        sub.g.add_edge((b, inside), edgetype=et)

        # Heuristique input / output
        if host_g.row(outside) < host_g.row(inside):
            inputs.append(b)
        else:
            outputs.append(b)

    sub.g.set_inputs(inputs)
    sub.g.set_outputs(outputs)

    return inputs, outputs

def zx_subgraph_to_annotatedzx(sub_ax: AnnotatedZX) -> AnnotatedZX | None:
    g = sub_ax.g

    # Sécurité PyZX
    if not ensure_valid_box(g):
        return None

    try:
        circ = zx.extract_circuit(g)
    except Exception:
        return None

    qc = pyzx_circuit_to_qiskit(circ)
    return AnnotatedZX.from_qiskit(qc, annotate_spiders=True)


def replace_subgraph_by_fragment(ax: AnnotatedZX, bundle, frag_ax: AnnotatedZX):
    """
    Supprime le sous-graphe initial et insère frag_ax à sa place
    en reconnectant correctement les frontières.
    """

    # 1) supprimer les vertices initiaux
    removed = set(bundle.host_to_sub.keys())
    ax.g.remove_vertices(list(removed))

    # 2) insérer le fragment
    mapping = ax.g.merge(frag_ax.g)[0]  # new vertex ids

    # 3) reconnecter les cut edges (ordre conservé)
    for ce in bundle.boundary:
        old_inside = ce.inside
        outside = ce.outside
        et = ce.edgetype

        new_inside = mapping[old_inside]
        ax.g.add_edge((new_inside, outside), edgetype=et)

    # 4) copier les annotations
    ax.store.update(frag_ax.store)

def ensure_valid_box(g):
    """
    Garantit que le ZX-graph g peut être passé à zx.extract_circuit.
    Retourne False si impossible.
    """
    if len(g.inputs()) == 0 or len(g.outputs()) == 0:
        return False

    try:
        import pyzx.simplify as simp
        simp.to_graph_like(g)
    except Exception:
        return False

    return True

def iterative_zx_transpile(
    qc,
    *,
    chunk_size: int = 40,
    max_rounds: int = 20,
):
    """
    Pipeline complet :
    Qiskit → ZX → simplification → extraction locale → remplacement → Qiskit final
    """

    ax = AnnotatedZX.from_qiskit(qc, annotate_spiders=True)

    for _ in range(max_rounds):
        # 1) simplification globale
        ax.full_reduce_hooked()

        # 2) sélection région
        region = select_top_degree_vertices(ax.g, chunk_size)
        if not region:
            break

        # 3) extraction
        bundle = ax.extract_subgraph(region, include_boundary=True)

        # 4) boxify + simplif locale
        boxify_subgraph(bundle, ax.g)
        bundle.sub.full_reduce_hooked()

        # 5) ZX → circuit → ZX
        frag_ax = zx_subgraph_to_annotatedzx(bundle.sub)

        # ❗ Si extraction impossible, on SKIP cette région
        if frag_ax is None:
            break  # ou continue, selon ta stratégie

        replace_subgraph_by_fragment(ax, bundle, frag_ax)

        # critère d’arrêt simple
        if len(ax.g.vertices()) < chunk_size:
            break

    # simplification finale
    ax.full_reduce_hooked()

    # extraction finale
    final_circ = zx.extract_circuit(ax.g)
    return pyzx_circuit_to_qiskit(final_circ)
