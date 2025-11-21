from Circuit import Circuit
from Gate import *
from Transpiler import Transpiler
from sympy import pi

topo = {
    0: [1, 7],
    1: [0, 2],
    2: [1, 3],
    3: [2, 4],
    4: [3, 5],
    5: [4, 6],
    6: [5, 7],
    7: [6, 0]
}

c = Circuit(8, topo)

c.add_op(SWAP, 6, 0) 
c.add_op(CX, 0, 6)   
c.add_op(Y, 3)      
c.add_op(SWAP, 0, 3) 
c.add_op(H, 2)      
c.add_op(CX, 0, 4)   


print("\nCircuit initial : ")
c.print_ops()

t = Transpiler(c)
# t.set_base(["RZ", "SX", "CX"])
t.swap1()
c2 = t.get_circuit()
print("Résultat final")
c2.print_ops()
print()