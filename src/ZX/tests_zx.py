from src.ZX import Enveloppe as envlp
import tests.circuit_list as clist
import copy

EnvCirc = []

for Dcirc in clist.CIRCUITS:
    EnvCirc.append(envlp.Enveloppe(Dcirc["circuit"]))

for obj in EnvCirc:
    CopyObj = copy.deepcopy(obj)
    centre = obj.lePlusCentral(1)[0]
    h,bmap,old2new = obj.extract_subgraph({centre})
    #print(bmap)
    h2g = obj.reinsert_subgraph({centre},h,bmap)  
    #reinsert_subgraph retire le sous graphe généré (ici par centre)
    #et le remplace par celui donné en argument (ici h)
    print(obj.isEqual_circuit(CopyObj.graphzx))

    #lePlusCentral et les méthodes extract_subgraph reinsert_subgraph ont l'air de fonctionner
    







