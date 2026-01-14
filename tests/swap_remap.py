from core.circuit import Circuit
from src.remapping.hail import hail_mapping

def test_hail(circuit: Circuit):
    mapping = hail_mapping(circuit)
    print(mapping)
    return mapping._is_valid()