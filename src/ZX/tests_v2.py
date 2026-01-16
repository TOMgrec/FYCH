from __future__ import annotations
import pyzx as zx
# from pyzx.simplify import full_reduce
from src.ZX.zx_and_data_v2 import AnnotatedZX, example_spider_fuse_hook
from pyzx.utils import EdgeType, VertexType
# import tests.circuit_list as clist
# from src.core.circuit import Circuit
# from qiskit.qasm2 import dumps
# from pyzx import Circuit as ZXCircuit
# from copy import deepcopy

import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
# # IL FAUT MODIFIER LES ANNOTATIONS ! ELLES N'AFFICHENT PAS LENUMERO DE QBIT


# circt = clist.CIRCUITS[0]["circuit"]
# qiskit_circ = Circuit.toQiskit(circt)

# A = AnnotatedZX.from_qiskit(qiskit_circ)

# A.display2()
# A.set_spider_fuse_hook(example_spider_fuse_hook)

#     # run hooked reduction
# A.full_reduce_hooked()
# print("V:", len(list(A.g.vertices())))
# print("E:", len(list(A.g.edges())))
# print("scalar:", A.g.scalar)
# print("inputs:", A.g.inputs())
# print("outputs:", A.g.outputs())
# A.display()
#     # extract/paste example
# verts = list(A.g.vertices())
# bundle = A.extract_subgraph(verts, include_boundary=True)

# B = AnnotatedZX(zx.Graph())
# B.insert_subgraph(bundle, reconnect_boundary=False)
# B.display()

"""
Script: qiskit_to_annotatedzx_display.py

Takes a Qiskit QuantumCircuit -> AnnotatedZX (PyZX 0.9.0) and displays the ZX graph
WITH vertex labels equal to the QUBIT index of each spider (Z/X vertex).

IMPORTANT:
- Use AnnotatedZX.display2(), NOT display(), because in PyZX 0.9.0 zx.draw(labels=...)
  expects a dict/bool. Passing a string shows vertex ids ("spider numbers").
"""



# Import your AnnotatedZX class definition (paste it in same file OR import it)
# from your_module import AnnotatedZX
# Here we assume AnnotatedZX is already defined above in the same file.


qc = QuantumCircuit(3)
qc.h(0)
qc.cx(0, 2)
qc.t(2)
qc.cx(1, 2)
qc.s(1)

ax = AnnotatedZX.from_qiskit(qc, annotate_spiders=True)

# Ensure spiders are annotated with their wire/qubit index
#ax.annotate_spiders_with_qubit(overwrite=True)

# Sanity check: confirm ann == g.qubit(v) for spiders
# print("v | type | g.qubit(v) | ann")
# for v in ax.g.vertices():
#     ty = ax.g.type(v)
#     if ty in (VertexType.Z, VertexType.X):
#         print(v, ty, ax.g.qubit(v), ax.get_ann(v))

# Display with labels = qubit index
print(ax.store)
ax.display2(
    show_annotations=True,
    figsize=(12, 6),
)

