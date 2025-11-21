Codes pour l'instant :

Circuit 


Operation


Gate


Transpiler


LinkedList


decorator


11/11/2025 :

Problème de représentation des portes RZ(theta). Pour l'instant, les portes n'ont pas d'argument.
La décomposition ne fonctionne pas pour l'instant à cause des portes à plusieurs qubits, il va falloir réfléchir à une implémentation efficace, et améliorer les .json.

Aujourd'hui, je me concentre sur une partie indépendante, qui est l'implémentation d'une première transpilation "simple" consistant à déplacer 2 qubits pour les mettre à côté quand je veux leur appliquer une porte à 2 qubits.
Pour l'instant, je vais en déplacer un, appliquer la porte et le redéplacer dans l'autre sens, avec des SWAPs. Il faudra changer ça plus tard. 
Pour l'instant, je vais représenter la topologie des qubits par un dictionnaire. C'est un graphe non orienté.
Le premier exemple est un graphe linéaire comme les circuits habituels.

La fonction qui fait l'essentiel du travail se situe dans la classe Op dans Operation.py. Le Transpiler l'appelle.