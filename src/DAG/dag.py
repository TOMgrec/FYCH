from src.core.circuit import Circuit
import qiskit as qk
import qiskit.dagcircuit as qdag

class DAG():

    def __init__(self, circuit: Circuit):
        self.circuit = circuit
        self.qc = self.circuit.to_qiskit()
        self.dag = circuit_to_dag(self.qc)
    

