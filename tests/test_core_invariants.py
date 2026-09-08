"""Tests de non-regression sur les invariants du coeur (audit P0/P1).

Chaque test ici correspond a un bug reellement constate, pas a une precaution
theorique. Si l'un casse, relire l'entree correspondante du rapport d'audit.
"""
from __future__ import annotations

import random

import networkx as nx
import pytest

from src.core.circuit import Circuit
from src.core.gate import CX, SX, H, X
from src.core.operation import Op, OpList
from src.core.parallel_circuit import IterParallel, ParallelCircuit
from src.core.topology import gen_topo_lin, gen_topo_ring
from src.core.transpiler import Transpiler
from src.remapping.hail import dist_mapping
from src.remapping.swap import TimeOrderer


def _lin_circuit(n=4, ngates=30, seed=0) -> Circuit:
    rng = random.Random(seed)
    c = Circuit(n, gen_topo_lin(n))
    for _ in range(ngates):
        if rng.random() < 0.5:
            c.add_op(H, rng.randrange(n))
        else:
            a, b = rng.sample(range(n), 2)
            c.add_op(CX, a, b)
    return c


# ---------------------------------------------------------------------------
# P0 — OpList : `length` et `tail` doivent rester coherents apres chaque passe
# ---------------------------------------------------------------------------

def _assert_oplist_sane(ops: OpList, label: str):
    real = len(list(ops))
    assert ops.length == real, f"{label}: length={ops.length} mais {real} elements reels"
    if ops.head is None:
        assert ops.tail is None, f"{label}: liste vide mais tail={ops.tail}"
    else:
        assert ops.tail is not None and ops.tail.next is None, (
            f"{label}: tail orphelin ({ops.tail}) — les append suivants seraient perdus"
        )


@pytest.mark.parametrize(
    "pass_name", ["fusion", "decompose", "commute_and_cancel", "swap1"]
)
def test_oplist_invariants_after_each_pass(pass_name):
    t = Transpiler(_lin_circuit())
    getattr(t, pass_name)()
    _assert_oplist_sane(t.get_circuit().ops, pass_name)


def test_fusion_does_not_lose_gates_appended_afterwards():
    """Regression : `fusion()` relinkait `prev.next` a la main et laissait un
    `tail` orphelin. Un `add_op()` suivant etait alors perdu en silence."""
    c = Circuit(3, gen_topo_lin(3))
    c.add_op(CX, 0, 1)
    c.add_op(H, 2)
    c.add_op(H, 2)  # paire en fin de liste : s'annule, emportait le tail

    fused = Transpiler(c).fusion().get_circuit()
    assert [str(op) for op in fused.ops] == ["Op(CX, [0, 1])"]

    fused.add_op(X, 0)
    assert "Op(X, [0])" in [str(op) for op in fused.ops]
    _assert_oplist_sane(fused.ops, "fusion + add_op")


def test_fusion_gate_count_is_accurate():
    """`gate_count()` lit `ops.length` : il mentait apres toute fusion."""
    c = Circuit(2, gen_topo_lin(2))
    for _ in range(3):
        c.add_op(H, 0)
        c.add_op(H, 0)  # 6 portes, toutes annulables deux a deux
    fused = Transpiler(c).fusion().get_circuit()
    assert fused.gate_count() == len(list(fused.ops)) == 0


def test_fusion_at_head_and_full_cancellation():
    c = Circuit(3, gen_topo_lin(3))
    c.add_op(H, 2)
    c.add_op(H, 2)
    c.add_op(CX, 0, 1)
    fused = Transpiler(c).fusion().get_circuit()
    assert [str(op) for op in fused.ops] == ["Op(CX, [0, 1])"]
    _assert_oplist_sane(fused.ops, "fusion en tete")


# ---------------------------------------------------------------------------
# P0 — le constructeur ne doit pas masquer le garde-fou de topo_synth
# ---------------------------------------------------------------------------

def test_transpiler_accepts_none_topology():
    """`Transpiler.__init__` faisait `circuit.topo.copy()` sans garde : il levait
    un AttributeError avant que le ValueError explicite de topo_synth() ne parle."""
    c = Circuit(2, None)
    c.add_op(CX, 0, 1)
    with pytest.raises(ValueError, match="topo_synth.*topology"):
        Transpiler(c).topo_synth()


# ---------------------------------------------------------------------------
# P1 — reproductibilite
# ---------------------------------------------------------------------------

def test_dist_mapping_is_reproducible_and_seed_sensitive():
    def circ():
        r = random.Random(1234)
        c = Circuit(6, gen_topo_ring(6))
        for _ in range(40):
            a, b = r.sample(range(6), 2)
            c.add_op(CX, a, b)
        return c

    a = str(dist_mapping(circ(), rng=random.Random(42)))
    b = str(dist_mapping(circ(), rng=random.Random(42)))
    c_ = str(dist_mapping(circ(), rng=random.Random(43)))
    assert a == b, "meme graine -> meme mapping"
    assert a != c_, "graines differentes -> mappings differents"


def test_dist_mapping_does_not_touch_global_rng():
    c = Circuit(5, gen_topo_ring(5))
    for i in range(5):
        c.add_op(CX, i, (i + 1) % 5)

    random.seed(7)
    expected = random.random()
    random.seed(7)
    dist_mapping(c, rng=random.Random(0))
    assert random.random() == expected


def test_generate_circuit_accepts_seed_zero():
    """`if seed:` ignorait silencieusement seed=0 (falsy) et seedait le RNG global."""
    from benchmarks.framework import generate_circuit

    a = str(generate_circuit(4, 12, seed=0))
    b = str(generate_circuit(4, 12, seed=0))
    c = str(generate_circuit(4, 12, seed=1))
    assert a == b
    assert a != c


# ---------------------------------------------------------------------------
# P1 — l'iterateur ne doit pas partager son etat avec ses copies
# ---------------------------------------------------------------------------

def test_iterparallel_copy_does_not_share_qubit_state():
    """`copy()` faisait une copie *superficielle* de `qubit_datas` : les dicts
    etaient partagees, donc chaque branche de recherche speculative de
    NextKQMR polluait ses branches soeurs."""
    c = Circuit(4, gen_topo_lin(4))
    c.add_op(CX, 0, 1)
    c.add_op(CX, 1, 2)
    c.add_op(H, 3)

    it = IterParallel(ParallelCircuit.from_oplist(c.get_ops()), TimeOrderer)
    it.explore_for_2q()
    snapshot = [dict(d) for d in it.qubit_datas]

    it.copy().get_next()  # fait avancer la COPIE uniquement

    assert [dict(d) for d in it.qubit_datas] == snapshot


# ---------------------------------------------------------------------------
# P1 — divers
# ---------------------------------------------------------------------------

def test_all_path_swap_is_deduplicated_and_deterministic():
    """`PathSwapSave.all_path_swap` accumulait dans un `set` d'objets tout en
    testant l'appartenance avec un tuple : aucune dedup, et un ordre dependant
    des `id()`. Le routage HailQMR/NextKQMR n'etait donc pas reproductible."""
    import networkx as nx

    from src.remapping.swap import PathSwapSave

    grid = nx.convert_node_labels_to_integers(nx.grid_2d_graph(3, 3))
    runs = [
        [p.edge_end for p in PathSwapSave.all_path_swap(grid, (0, 8))]
        for _ in range(3)
    ]
    assert len(runs[0]) == len(set(runs[0])), "doublons dans all_path_swap"
    assert runs[0] == runs[1] == runs[2], "ordre non deterministe"


def test_hail_routing_is_reproducible():
    """Deux routages identiques doivent donner exactement le meme circuit."""
    import networkx as nx

    from src.remapping.hail import HailQMR, hail_mapping
    from src.remapping.swap import TimeOrderer

    def route():
        rng = random.Random(3)
        c = Circuit(6, nx.path_graph(6))
        for _ in range(18):
            a, b = rng.sample(range(6), 2)
            c.add_op(CX, a, b)
        t = Transpiler(c).decompose()
        t.qubit_mapping_routing(hail_mapping, HailQMR, TimeOrderer)
        out = t.get_circuit()
        return str(out.ops), str(out.in_map), str(out.out_map)

    assert route() == route()


def test_sx_is_clifford():
    """SX = sqrt(X) normalise le groupe de Pauli ; elle est dans IBM_GATESET."""
    assert SX().is_clifford() is True


def test_verify_equivalent_reports_unverifiable_instead_of_true():
    """Le garde-fou renvoyait True quand il ne pouvait pas verifier ("fail open"),
    ce qui le rendait inactif au-dela de max_safe_qubits tout en rassurant."""
    from qiskit import QuantumCircuit

    from src.ZX.pass_zx_core import _verify_equivalent

    small = QuantumCircuit(2)
    small.cx(0, 1)
    other = QuantumCircuit(2)
    other.h(0)
    assert _verify_equivalent(small, small.copy(), max_safe_qubits=5) is True
    assert _verify_equivalent(small, other, max_safe_qubits=5) is False

    big1 = QuantumCircuit(8)
    big1.cx(0, 7)
    big2 = QuantumCircuit(8)
    big2.x(3)
    assert _verify_equivalent(big1, big2, max_safe_qubits=5) is None


def test_gate_module_imports_from_any_cwd(tmp_path):
    """Les JSON de decomposition etaient ouverts via un chemin relatif : le projet
    n'etait importable que depuis la racine du repo.

    Lance dans un sous-processus : un `importlib.reload` in-process recreerait
    les classes de portes et casserait les `isinstance(gate, CX)` du reste de la
    suite (pollution inter-tests).
    """
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    code = (
        f"import sys; sys.path.insert(0, {str(root)!r})\n"
        "from src.core.gate import IBM_JSON, CLIFFORD_T_JSON\n"
        "assert IBM_JSON and CLIFFORD_T_JSON\n"
        "print('ok')\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True
    )
    assert res.returncode == 0, f"import hors racine impossible:\n{res.stderr}"
