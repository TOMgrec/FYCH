from collections import deque

def shortest_path(graphe, depart, arrivee):
    visite = set()
    precedent = {}
    queue = deque([depart])
    visite.add(depart)
    
    while queue:
        sommet = queue.popleft()
        if sommet == arrivee:
            # reconstruire le chemin jusqu'au sommet juste avant l'arrivée
            chemin = []
            sommet_precedent = precedent.get(sommet)
            while sommet_precedent is not None:
                chemin.append(sommet_precedent)
                sommet_precedent = precedent.get(sommet_precedent)
            return chemin[::-1]
        
        for voisin in graphe.get(sommet, []):
            if voisin not in visite:
                visite.add(voisin)
                precedent[voisin] = sommet
                queue.append(voisin)
    
    return None
