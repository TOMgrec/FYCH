from src.ZX import Enveloppe as envlp
import tests.circuit_list as clist
import pyzx as zx
import copy

EnvCirc = []

for Dcirc in clist.CIRCUITS:
    EnvCirc.append(envlp.Enveloppe(Dcirc["circuit"]))

for obj in EnvCirc:
    CopyObj = copy.deepcopy(obj)
    centre = obj.lePlusCentral()
    h,bmap,old2new = obj.extract_subgraph({centre})
    h2g = obj.reinsert_subgraph({centre},h,bmap)  
    #reinsert_subgraph retire le sous graphe généré (ici par centre)
    #et le remplace par celui donné en argument (ici h)
    print(obj.isEqual_cicuit(CopyObj.graphzx))

    #lePlusCentral et les méthodes extract_subgraph reinsert_subgraph ont l'air de fonctionner
    







