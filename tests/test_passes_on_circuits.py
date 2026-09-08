"""Matrice « passe x circuit » — remplace l'ancien runner maison `run_all.py`.

Chaque test prend la fixture `circuit` (voir conftest.py) et est donc rejoue
automatiquement sur les 7 circuits du catalogue `tests/circuits.py`.

Equivalences avec l'ancienne CLI :

    python -m tests.run_all                     ->  pytest tests/test_passes_on_circuits.py
    python -m tests.run_all --tests f           ->  pytest -k fusion
    python -m tests.run_all --circuits cx       ->  pytest -k cx
    python -m tests.run_all --tests f --circuits cx  ->  pytest -k "fusion and cx"

Ce que l'unification apporte :
  - les 7 predicats de `test_unitary_synth.py` etaient ecrits en
    `print(...); return False` : ils ne faisaient echouer *rien*. Ils sont
    desormais de vrais asserts.
  - « circuit incompatible » devient un `skip` visible, plus un `return True`
    silencieux qui se comptait comme un succes.
"""
from __future__ import annotations

import random

import networkx as nx
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from src.core.circuit import Circuit
from src.core.gate import (
    CCX,
    CX,
    CZ,
    ID,
    RX,
    RY,
    RZ,
    SDG,
    SWAP,
    SX,
    TDG,
    Conditional,
    H,
    S,
    T,
    U,
    X,
    Y,
    Z,
)
from src.core.operation import Op
from src.core.parallel_circuit import IterParallel, ParallelCircuit
from src.core.pennylane_one_qubit import (
    compose_1q_run_unitary,
    synthesize_1q_run_via_pennylane,
    unitary_to_su2,
)
from src.core.pennylane_two_qubit import (
    compose_2q_run_unitary,
    synthesize_2q_run_via_pennylane,
)
from src.core.transpiler import Transpiler
from src.remapping.hail import HailQMR, dist_mapping, hail_mapping
from src.remapping.swap import NextKQMR, PathSwapSave, SimpleQMR, TimeOrderer
from src.utils.mapping import Mapping
from tests.circuits import has_3q_gate

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_equivalent(before: Circuit, after: Circuit, label: str):
    """Egalite des operateurs unitaires (a phase globale pres)."""
    assert Operator(after.to_qiskit()).equiv(Operator(before.to_qiskit())), (
        f"{label}: l'unitaire n'est pas preserve"
    )


def _skip_if_3q(circuit: Circuit):
    """`ParallelCircuit` ne gere que 1 et 2 qubits."""
    if has_3q_gate(circuit):
        pytest.skip("porte a 3 qubits : representation parallele non supportee")


def _pennylane_or_skip():
    return pytest.importorskip("pennylane", reason="pennylane absent")


def _routing_roundtrip(circuit: Circuit, router):
    """decompose -> mapping/routing, puis verifie topologie + equivalence."""
    t = Transpiler(circuit).decompose()
    reference = t.get_circuit()
    t.qubit_mapping_routing(hail_mapping, router, TimeOrderer)
    out = t.get_circuit()
    assert out._valid_topology(), (
        f"{router.__name__}: le circuit route ne respecte pas la topologie"
    )
    assert out.equiv(reference), f"{router.__name__}: routing non equivalent"


# ---------------------------------------------------------------------------
# Passes elementaires du Transpiler  (ex-tests/conversion.py)
# ---------------------------------------------------------------------------


def test_decompose_preserves_unitary(circuit):
    out = Transpiler(circuit).decompose().get_circuit()
    _assert_equivalent(circuit, out, "decompose")


def test_fusion_preserves_unitary(circuit):
    out = Transpiler(circuit).fusion().get_circuit()
    _assert_equivalent(circuit, out, "fusion")


def test_swap1_respects_topology_and_unitary(circuit):
    out = Transpiler(circuit).swap1().get_circuit()
    assert out._valid_topology(), "swap1: topologie non respectee"
    _assert_equivalent(circuit, out, "swap1")


def test_decompose_then_swap1(circuit):
    out = Transpiler(circuit).decompose().swap1().get_circuit()
    assert out._valid_topology(), "decompose+swap1: topologie non respectee"
    _assert_equivalent(circuit, out, "decompose+swap1")


def test_reordonnancement_naif1_preserves_dimension(circuit):
    # NOTE: ce test est volontairement faible. `reordonnancement_naif1` permute
    # les qubits sans mettre a jour in_map/out_map, donc l'unitaire N'EST PAS
    # preserve et on ne peut verifier que la dimension. Reconstruire la
    # permutation pour un vrai test d'equivalence reste a faire (cf. audit).
    out = Transpiler(circuit).reordonnancement_naif1().get_circuit()
    assert Operator(out.to_qiskit()).dim == Operator(circuit.to_qiskit()).dim


# ---------------------------------------------------------------------------
# Aller-retour Qiskit  (ex-tests/qiskit_liaison.py)
# ---------------------------------------------------------------------------


def test_qiskit_roundtrip(circuit):
    """Circuit -> Qiskit -> Circuit doit rendre le meme circuit."""
    back = Circuit.from_qiskit(circuit.to_qiskit(), circuit.topo)
    assert circuit == back


# ---------------------------------------------------------------------------
# Representation parallele  (ex-src/core/parallel_circuit.valid_parallel_conv)
# ---------------------------------------------------------------------------


def test_parallel_conversion_preserves_unitary(circuit):
    _skip_if_3q(circuit)
    rebuilt = Circuit(circuit.nbqubits, circuit.topo)
    rebuilt.ops = ParallelCircuit.from_oplist(circuit.get_ops()).to_oplist()
    _assert_equivalent(circuit, rebuilt, "OpList -> ParallelCircuit -> OpList")


def test_iter_parallel_traverses_whole_circuit(circuit):
    """L'iterateur doit consommer tout le circuit sans lever."""
    decomposed = Transpiler(circuit).decompose().get_circuit()
    pcirc = ParallelCircuit.from_oplist(decomposed.ops)
    it = IterParallel(pcirc, TimeOrderer, only2q=False)
    seen = 0
    while it.get_next():
        seen += 1
    assert seen == len(list(decomposed.ops)), (
        f"iterateur: {seen} operations parcourues sur {len(list(decomposed.ops))}"
    )


# ---------------------------------------------------------------------------
# Mapping / routing  (ex-tests/swap_remap.py + src/remapping/hail.verify_hail)
# ---------------------------------------------------------------------------


def test_hail_mapping_is_a_valid_permutation(circuit):
    _skip_if_3q(circuit)
    assert hail_mapping(circuit)._is_valid()


def test_dist_mapping_is_a_valid_permutation(circuit):
    _skip_if_3q(circuit)
    assert dist_mapping(circuit, rng=random.Random(0))._is_valid()


def test_routing_simple_qmr(circuit):
    _routing_roundtrip(circuit, SimpleQMR)


def test_routing_hail_qmr(circuit):
    _routing_roundtrip(circuit, HailQMR)


def test_routing_next_k_qmr(circuit):
    _routing_roundtrip(circuit, NextKQMR)


def test_multipass_routing_is_equivalent_and_never_worse(circuit):
    """Le multipasse aller-retour doit rester equivalent ET ne jamais degrader.

    Regression sur l'ancienne option `nb_pass` (retiree) : elle mettait les
    passes *arriere* en concurrence avec les passes avant, et pouvait donc
    retenir un circuit dont les portes etaient dans l'ordre inverse — non
    equivalent a l'entree. La parite de la passe gagnante etant independante du
    metrique, cela se produisait environ une fois sur deux.
    """
    from src.utils.metrics import count_2

    base = Transpiler(circuit).decompose().get_circuit()

    single = Transpiler(base)
    single.qubit_mapping_routing(hail_mapping, SimpleQMR, TimeOrderer)
    one = single.get_circuit()

    multi_t = Transpiler(base).qubit_mapping_routing_multipass(
        hail_mapping, SimpleQMR, TimeOrderer, nb_pass=3
    )
    multi = multi_t.get_circuit()

    assert multi._valid_topology(), "multipasse: topologie non respectee"
    assert multi.equiv(base), "multipasse: circuit non equivalent (passe arriere retenue ?)"
    assert len(multi_t.multipass_history) == 3
    # la passe 0 est exactement la passe simple : le meilleur ne peut etre pire
    assert count_2(multi.to_qiskit()) <= count_2(one.to_qiskit())


def test_multipass_single_pass_matches_simple_routing(circuit):
    """`nb_pass=1` doit rendre exactement le meme circuit que la passe simple."""
    base = Transpiler(circuit).decompose().get_circuit()

    single = Transpiler(base)
    single.qubit_mapping_routing(hail_mapping, SimpleQMR, TimeOrderer)

    multi = Transpiler(base).qubit_mapping_routing_multipass(
        hail_mapping, SimpleQMR, TimeOrderer, nb_pass=1
    )
    assert str(multi.get_circuit().ops) == str(single.get_circuit().ops)
    assert multi.multipass_best_pass == 0


def test_multipass_rejects_zero_passes():
    from src.core.topology import gen_topo_lin

    c = Circuit(3, gen_topo_lin(3))
    c.add_op(CX, 0, 1)
    with pytest.raises(ValueError, match="nb_pass"):
        Transpiler(c).qubit_mapping_routing_multipass(
            hail_mapping, SimpleQMR, TimeOrderer, nb_pass=0
        )


def test_path_swap_save_moves_the_pair_where_expected(circuit):
    """Un PathSwapSave doit n'utiliser que des aretes de la topologie et amener
    la paire (a, b) exactement sur (f, g)."""
    rng = random.Random(0)
    checked = 0
    for op in circuit.ops:
        if op.gate.NQUBITS != 2:
            continue
        a, b = op.qubits
        sp = nx.shortest_path(circuit.topo, a, b)
        if len(sp) <= 2:
            continue
        i = rng.randrange(len(sp) - 1)
        f, g = sp[i], sp[i + 1]
        pss = PathSwapSave(circuit.topo, (a, b), (f, g))
        for variant in (pss, pss.reverse()):
            assert all(circuit.topo.has_edge(*sw) for sw in variant.swaps), (
                "PathSwapSave utilise une arete absente de la topologie"
            )
        m = Mapping(n=circuit.nbqubits)
        pss.apply_swaps(m)
        assert (m[a], m[b]) == (f, g), (
            f"PathSwapSave: ({a},{b}) devait arriver en ({f},{g}), obtenu ({m[a]},{m[b]})"
        )
        checked += 1
    if checked == 0:
        pytest.skip("aucune paire 2q a distance > 1 dans ce circuit")


# ---------------------------------------------------------------------------
# Matrices unitaires  (ex-tests/test_unitary_synth.py — jamais collecte jusqu'ici)
# ---------------------------------------------------------------------------

_GATES_TO_CHECK = [
    ID(), H(), X(), Y(), Z(), S(), SDG(), T(), TDG(), SX(),
    RX(0.7), RY(-1.3), RZ(2.1), U(0.3, 0.5, 0.7),
    CX(), CZ(), SWAP(), CCX(),
]


@pytest.mark.parametrize(
    "gate",
    _GATES_TO_CHECK + [Conditional(X()), Conditional(Z())],
    ids=lambda g: g.GEN_NAME,
)
def test_gate_unitary_matches_qiskit(gate):
    """`Gate.unitary_matrix()` doit coller a ce que Qiskit produit pour la meme porte.

    Egalite EXACTE, pas seulement a phase globale pres : les conventions
    (little-endian Qiskit) sont documentees porte par porte dans gate.py, et
    toutes les portes du projet la respectent aujourd'hui. Relacher ce critere
    laisserait passer une erreur de phase reelle.
    """
    qc = QuantumCircuit(gate.NQUBITS)
    gate.to_qiskit(list(range(gate.NQUBITS)), qc)
    expected = Operator(qc).data
    got = gate.unitary_matrix()
    assert got.shape == expected.shape, f"{gate.GEN_NAME}: mauvaise dimension"
    assert np.allclose(got, expected, atol=1e-9), (
        f"{gate.GEN_NAME}: matrice incoherente avec Qiskit\nattendu={expected}\nobtenu={got}"
    )


# ---------------------------------------------------------------------------
# Synthese Pennylane  (idem : predicats jamais collectes jusqu'ici)
# ---------------------------------------------------------------------------


def test_pennylane_1q_roundtrip_preserves_unitary():
    _pennylane_or_skip()
    run = [Op(H(), 0), Op(RZ(0.9), 0), Op(SX(), 0), Op(RY(-0.4), 0)]
    target = unitary_to_su2(compose_1q_run_unitary(run))
    rebuilt = compose_1q_run_unitary(
        [Op(g, 0) for g in synthesize_1q_run_via_pennylane(run)]
    )
    assert np.allclose(unitary_to_su2(rebuilt), target, atol=1e-8) or np.allclose(
        unitary_to_su2(rebuilt), -target, atol=1e-8
    )


def test_pennylane_2q_roundtrip_preserves_unitary():
    _pennylane_or_skip()
    pair = (0, 1)
    run = [Op(H(), 0), Op(CX(), 0, 1), Op(RZ(0.6), 1), Op(CX(), 1, 0), Op(SX(), 0)]
    before = compose_2q_run_unitary(run, pair)
    after = compose_2q_run_unitary(synthesize_2q_run_via_pennylane(run, pair), pair)
    ref = np.argmax(np.abs(before))
    phase = after.flat[ref] / before.flat[ref]
    assert np.allclose(after, phase * before, atol=1e-7)


def test_synth_1q_runs_preserves_unitary(circuit):
    _pennylane_or_skip()
    _skip_if_3q(circuit)
    out = Transpiler(circuit).synth_1q_runs_pennylane().get_circuit()
    _assert_equivalent(circuit, out, "synth_1q_runs_pennylane")


def test_synth_2q_runs_preserves_unitary(circuit):
    _pennylane_or_skip()
    out = Transpiler(circuit).synth_2q_runs_pennylane().get_circuit()
    _assert_equivalent(circuit, out, "synth_2q_runs_pennylane")


def test_parallel_conversion_after_synth_1q(circuit):
    _pennylane_or_skip()
    _skip_if_3q(circuit)
    synth = Transpiler(circuit).synth_1q_runs_pennylane().get_circuit()
    rebuilt = Circuit(synth.nbqubits, synth.topo)
    rebuilt.ops = ParallelCircuit.from_oplist(synth.get_ops()).to_oplist()
    _assert_equivalent(synth, rebuilt, "parallele apres synth 1q")


def test_transpile_after_synth_1q(circuit):
    """La chaine complete doit encore tourner apres une synthese 1q."""
    _pennylane_or_skip()
    _skip_if_3q(circuit)
    t = Transpiler(circuit).synth_1q_runs_pennylane()
    reference = t.get_circuit()
    out = t.transpile().get_circuit()
    assert out._valid_topology(), "transpile apres synth 1q: topologie non respectee"
    _assert_equivalent(reference, out, "transpile apres synth 1q")
