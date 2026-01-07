from src.core.circuit import Circuit
import qiskit as qk

class DAG():

    def __init__(self, circuit):
        self.circuit = circuit
        self.qc = self.circuit.to_qiskit()
        self.dag = circuit_to_dag(self.qc)
    

