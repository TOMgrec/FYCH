from tests.circuit_list import CIRCUITS
from tests.conversion import decompose_test, swap1_test, decompose_swap1_test, fusion_test, reordonnancement_naif1_test
from tests.qiskit_liaison import verify_qiskit_to_circuit_conversion
from src.remapping.hail import verify_hail
from src.core.parallel_circuit import valid_parallel_conv
import sys
import argparse
from tests.test_unitary_synth import pennylane_2q_run_roundtrip_unitary_test, synth_2q_runs_pennylane_equiv_test

# R2: removed dead import (tests_zx_pass module does not exist)

from tests.swap_remap import test_hail_remap, test_iter_qmr, test_iter_parallel, test_kqmr
from tests.test_unitary_synth import (
    unitary_matrix_matches_qiskit_test,
    pennylane_run_roundtrip_unitary_test,
    synth_1q_runs_pennylane_equiv_test,
    parallel_conv_after_synth_test,
    transpile_chain_after_synth_test,
)
from tests.swap_remap import (
    path_swap_save_test,
    test_hail_remap,
    test_iter_qmr,
    test_iter_parallel,
    test_kqmr,
    test_rdqmr
)

TESTS = [
    {"name": "Décomposition", "func": decompose_test, "code": "d"},
    {"name": "Swap1", "func": swap1_test, "code": "s1"},
    {"name": "Décomposition + Swap1", "func": decompose_swap1_test, "code": "ds1"},
    {"name": "Qiskit Link", "func": verify_qiskit_to_circuit_conversion, "code": "q"},
    {"name": "Fusion", "func": fusion_test, "code": "f"},
    {"name": "Hail", "func": verify_hail, "code": "h"},
    {"name": "ParallelCircuit", "func": valid_parallel_conv, "code": "pc"},
    {"name": "IterParallel", "func": test_iter_parallel, "code": "q2s"},
    {"name": "IterQMR", "func": test_iter_qmr, "code": "iqmr"},
    {"name": "Réordonnancement Naïf 1", "func": reordonnancement_naif1_test, "code": "r1"},
    {"name": "HailQMR", "func": test_hail_remap, "code":"hr"},
    {"name": "KQMR", "func": test_kqmr, "code":"kqmr"},
    # {"name": "RDQMR", "func": test_rdqmr, "code":"rq"},
    {"name": "Gate.unitary vs Qiskit", "func": unitary_matrix_matches_qiskit_test, "code": "um"},
    {"name": "Pennylane roundtrip 1q (interne)", "func": pennylane_run_roundtrip_unitary_test, "code": "plrt"},
    {"name": "Pennylane roundtrip 2q (interne)", "func": pennylane_2q_run_roundtrip_unitary_test, "code": "plrt2"},
    {"name": "Synthèse 1q Pennylane (équiv. circuit)", "func": synth_1q_runs_pennylane_equiv_test, "code": "s1q"},
    {"name": "Synthèse 2q Pennylane (équiv. circuit)", "func": synth_2q_runs_pennylane_equiv_test, "code": "s2q"},
    {"name": "ParallelCircuit après synth 1q", "func": parallel_conv_after_synth_test, "code": "pcs1q"},
    {"name": "transpile() après synth 1q", "func": transpile_chain_after_synth_test, "code": "ts1q"},
    {"name": "PathSwapRemap", "func": path_swap_save_test, "code": "pss"}
    # R2: removed RDQMR entry (test_rdqmr does not exist)
    {"name": "Gate.unitary vs Qiskit", "func": unitary_matrix_matches_qiskit_test, "code": "um"},
    {"name": "Pennylane roundtrip 1q (interne)", "func": pennylane_run_roundtrip_unitary_test, "code": "plrt"},
    {"name": "Synthèse 1q Pennylane (équiv. circuit)", "func": synth_1q_runs_pennylane_equiv_test, "code": "s1q"},
    {"name": "ParallelCircuit après synth 1q", "func": parallel_conv_after_synth_test, "code": "pcs1q"},
    {"name": "transpile() après synth 1q", "func": transpile_chain_after_synth_test, "code": "ts1q"},
]


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Lancer des tests sur certains circuits")
    parser.add_argument("--tests", nargs="+", help="Codes des tests à lancer")
    parser.add_argument("--circuits", nargs="+", help="Codes des circuits à utiliser")

    args = parser.parse_args()

    # Sélection des tests
    print("\n====== Tests exécutés ======\n")
    if not args.tests:
        selected_tests = TESTS
        print('Tous :')
    else:
        selected_tests = []
        for code in args.tests:
            matched = [t for t in TESTS if t["code"] == code]
            if matched:
                selected_tests.extend(matched)
            else:
                print(f"Aucun test correspondant au code '{code}'.")
                sys.exit()
    for test in selected_tests:
        print(" -", test["name"])

    # Sélection des circuits
    print("\n====== Circuits testés ======\n")
    if not args.circuits:
        selected_circuits = CIRCUITS
        print('Tous :')
    else:
        selected_circuits = []
        for code in args.circuits:
            matched = [c for c in CIRCUITS if c["code"] == code]
            if matched:
                selected_circuits.extend(matched)
            else:
                print(f"Aucun circuit correspondant au code '{code}'.")
                sys.exit()
    for circuit in selected_circuits:
        print(" -", circuit["name"])
    
    
    failed_tests = [[] for _ in selected_tests]
    for i,test in enumerate(selected_tests):
        print(f"\n====== Exécution du test {test['name']} ======\n")
        for acirc in selected_circuits:
            print(f"------ Sur {acirc['name']} ------")
            circuit = acirc["circuit"]
            if test["func"](circuit):
                print("Test réussi.")
            else:
                print("Test échoué.")
                failed_tests[i].append(acirc["name"])
            print()
    
    print("\n====== Résultats des tests ======")
    for i,test in enumerate(selected_tests):
        if not failed_tests[i]:
            print(f"\n'{test['name']}' : OK")
        else:
            print(f"\n'{test['name']}' : ÉCHEC")
            print(f" -> Total échoués : {len(failed_tests[i])} sur {len(selected_circuits)}")
            print(" -> Circuits échoués :")
            for cname in failed_tests[i]:
                print(f"    - {cname}")
    print()