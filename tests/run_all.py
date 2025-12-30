from tests.circuit_list import CIRCUITS
from tests.conversion import decompose_test, swap1_test, decompose_swap1_test
from tests.qiskit_liaison import verify_qiskit_to_circuit_conversion

TESTS = [
    {"name": "Décomposition", "func": decompose_test},
    {"name": "Swap1", "func": swap1_test},
    {"name": "Décomposition + Swap1", "func": decompose_swap1_test},
    {"name": "Qiskit Link", "func": verify_qiskit_to_circuit_conversion}
]

if __name__ == "__main__":
    failed_tests = [[] for _ in TESTS]
    for i,test in enumerate(TESTS):
        print(f"====== Exécution du test {test['name']} ======")
        for acirc in CIRCUITS:
            print(f"------ Sur {acirc['name']} ------")
            circuit = acirc["circuit"]
            if test["func"](circuit):
                print("Test réussi.")
            else:
                print("Test échoué.")
                failed_tests[i].append(acirc["name"])
            print()
    
    print("\n====== Résultats des tests ======")
    for i,test in enumerate(TESTS):
        if not failed_tests[i]:
            print(f"\n'{test['name']}' : OK")
        else:
            print(f"\n'{test['name']}' : ÉCHEC")
            print(f" -> Total échoués : {len(failed_tests[i])} sur {len(CIRCUITS)}")
            print(" -> Circuits échoués :")
            for cname in failed_tests[i]:
                print(f"    - {cname}")