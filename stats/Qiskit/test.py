import qiskit as qk
from src.utils.metrics import METRICS
from tests.circuit_list import CIRCUITS
import os
from qiskit import QuantumCircuit, transpile
from qiskit.providers.fake_provider import GenericBackendV2  
backend = GenericBackendV2(num_qubits=10)




if __name__ == '__main__':

    before = {}
    after = {}
    script_dir = os.path.dirname(__file__)
    file_path = os.path.join(script_dir, "results_on_CIRCUITS.txt")

    with open(file_path, 'w+', encoding="utf-8") as f:
        for acirc in CIRCUITS:
            print(f"------ Sur {acirc['name']} ------")
            circuit = acirc["circuit"]
            circ_name = acirc['name']

            qc = circuit.to_qiskit()
            qc_transpiled = transpile(qc, backend=backend, optimization_level=3)

            before[acirc["name"]] = {}
            after[acirc["name"]] = {}
            for m in METRICS[:-1]:
                before[acirc["name"]][m["name"]] = m["metric"](qc)
                after[acirc["name"]][m["name"]] = m["metric"](qc_transpiled)


            f.write(f"For {circ_name} : \n")
            f.write("Before transpilation : \n")
            for metric_name, res in before[circ_name].items():
                f.write(f"- {metric_name} : {res}\n")
            
            f.write(str(qc.draw(output='text')))
            f.write("\n")

            f.write("After transpilation :\n")
            for metric_name, res in after[circ_name].items():
                f.write(f"- {metric_name} : {res}\n")

            f.write(str(qc_transpiled.draw(output='text')))
            f.write("\n\n")

