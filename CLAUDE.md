# Analyse du Projet PSC

## But du projet

Ce projet est un **compilateur et optimiseur de circuits quantiques** développé dans le cadre d'un PSC (Projet Scientifique Collaboratif) à l'École Polytechnique.

### Objectifs principaux

- Créer et manipuler des circuits quantiques de manière abstraite
- **Transpiler** les circuits vers différentes bases de portes (Clifford-T, IBM)
- **Respecter les contraintes topologiques** du matériel quantique (connectivité des qubits)
- **Optimiser** les circuits via les diagrammes ZX (technique moderne d'optimisation quantique)
- Intégrer avec Qiskit et PyZX pour la conversion et vérification

---

## Contributeurs

| Contributeur | Email | Commits |
|--------------|-------|---------|
| Théophile Faure | anonym.signup@gmail.com | 14 |
| Axel Hovasse | axel.hovasse@polytechnique.edu | 11 |
| Leo Yomtov | leo.yomtov@polytechnique.edu | 10 |

---

## Structure des fichiers

```
psc/
├── src/
│   ├── core/                    # Noyau du projet
│   │   ├── Gate.py              # Définition des portes quantiques (H, X, CX, etc.)
│   │   ├── Operation.py         # Opérations et algorithme swap1
│   │   ├── Circuit.py           # Classe Circuit principale
│   │   ├── Topology.py          # Topologie matérielle (connectivité des qubits)
│   │   └── Transpiler.py        # Décomposition vers base cible
│   │
│   ├── ZX/                      # Module diagrammes ZX (optimisation)
│   │   ├── meta_graph.py        # Graphes avec métadonnées
│   │   ├── zx_weighted.py       # Construction step-by-step de graphes ZX
│   │   ├── Enveloppe.py         # Wrapper pour conversion/optimisation
│   │   └── tests_zx.py          # Tests du module ZX
│   │
│   ├── DAG/                     # Module DAG (représentation alternative)
│   │   └── dag.py               # Conversion Circuit → DAG Qiskit
│   │
│   └── utils/                   # Utilitaires
│       └── linked_list.py       # Implémentation de liste chaînée
│
├── tests/                       # Suite de tests
│   ├── run_all.py               # Lanceur de tous les tests
│   ├── circuit_list.py          # Circuits de test prédéfinis
│   ├── conversion.py            # Tests de conversion et transpilation
│   └── qiskit_liaison.py        # Tests d'interopérabilité Qiskit
│
├── resource/
│   ├── gateset/                 # Définitions des bases de portes
│   │   ├── ibm.json             # Base IBM (RZ, SX, CX)
│   │   └── clifford_t.json      # Base Clifford-T (H, S, T, CX)
│   └── circuits/
│       └── dataDownloader.py    # Script de téléchargement de datasets
│
├── README.md                    # Documentation et guide Git
├── CLAUDE.md                    # Ce fichier
└── requirements.txt             # Dépendances Python
```

**Note** : Le projet n'utilise pas de fichiers `__init__.py`. C'est un projet basé sur des scripts, pas un package Python installable. Les imports doivent être exécutés depuis la racine du projet.

---

## Technologies utilisées

| Bibliothèque | Utilité |
|--------------|---------|
| **Qiskit** | Framework quantique principal |
| **PyZX** | Optimisation via diagrammes ZX |
| **NetworkX** | Modélisation des topologies (graphes) |
| **NumPy/SciPy** | Calculs numériques |
| **rustworkx** | Algorithmes de graphe haute performance |

---

## Modules principaux

### Core (Noyau)

- **Gate.py** : Portes quantiques (H, X, Y, Z, S, T, SX, RZ, U, CX, SWAP, CCX) avec décomposition automatique vers bases Clifford-T et IBM
- **Operation.py** : Classe `Op` (opération = porte + qubits), `OpList` (liste chaînée d'opérations), algorithme `swap1` pour respecter la topologie
- **Circuit.py** : Conteneur principal, conversion vers/depuis Qiskit
- **Topology.py** : Graphe de connectivité du matériel quantique
- **Transpiler.py** : Pattern de chaînage pour décomposition, placement, fusion de portes et réordonnancement des qubits
  - `decompose()` : Décompose les portes vers la base cible (IBM ou Clifford-T)
  - `swap1()` : Insère des SWAPs pour respecter la topologie
  - `fusion()` : Fusionne les portes auto-inverses consécutives identiques
  - `reordonnancement_naif1()` : Réordonne les qubits logiques → physiques selon une heuristique basée sur le degré

### Module ZX

- **meta_graph.py** : Extension de PyZX avec métadonnées (qubit logique, temps, type)
  - `SpiderInfo` : dataclass stockant `logical_qubit`, `time`, `kind`, `note`
  - `MetaGraph` : sous-classe de `GraphS` avec hooks pour ajout/suppression de vertices
- **zx_weighted.py** : Construction step-by-step de graphes ZX à partir de portes
  - `ZXWeighted` : gère un compteur temporel (`time_counter`) pour ordonner les spiders
  - Méthodes : `add_z_phase()`, `add_x_phase()`, `add_h()`, `add_cnot()`
  - Conversion depuis/vers PyZX : `from_zx_circuit()`, `from_graph()`, `strip_annotations()`
- **Enveloppe.py** : Wrapper pour conversion Circuit → Qiskit → QASM → PyZX → ZXWeighted
  - `extract_subgraph()` / `reinsert_subgraph()` : optimisation locale de sous-graphes
  - `ZX_aware_local_opti()` : applique les règles de simplification PyZX

---

## Architecture interne détaillée

### Structure des circuits quantiques

#### Classe Circuit (`src/core/Circuit.py`)

```python
class Circuit:
    def __init__(self, nbqubits, topo):
        self.ops = OpList(nbqubits)  # Liste chaînée d'opérations
        self.nbqubits = nbqubits
        self.topo = topo             # Graphe de connectivité (NetworkX)
```

#### Classe Op (`src/core/Operation.py`)

```python
class Op:
    def __init__(self, gate: Gate, *qubits):
        self.gate = gate           # Instance de Gate (H, CX, etc.)
        self.qubits = list(qubits) # Liste d'indices de qubits
```

#### Liste chaînée OpList

Les opérations sont stockées dans une **liste doublement chaînée** (`LinkedList`), permettant :
- Insertion/suppression efficace au milieu du circuit
- Remplacement de portions par des sous-circuits

### Modification des circuits

#### Remplacement de portions (décomposition)

Dans `Transpiler.py:23-33`, chaque opération est remplacée par sa décomposition :

```python
def decompose(self):
    prev = None
    current = self.circuit.ops.head
    while current:
        # Remplace chaque opération par sa décomposition
        prev = self.circuit.ops.insert_sublist(prev, current.value.decompose(self.base))
        self.circuit.ops.delete_next(prev)
        current = prev.next
```

#### Méthodes de LinkedList (`src/utils/linked_list.py`)

| Méthode | Description |
|---------|-------------|
| `append(op)` | Ajoute à la fin |
| `prepend(op)` | Ajoute au début |
| `insert(node, op)` | Insère après un nœud |
| `insert_sublist(node, sublist)` | Remplace par une sous-liste |
| `delete_next(node)` | Supprime le nœud suivant |

### Contrainte topologique

#### Représentation de la topologie

La topologie est un **graphe NetworkX** où :
- Les **nœuds** représentent les qubits physiques
- Les **arêtes** représentent les connexions possibles pour les portes 2-qubits

Exemple :
```python
topo_graph = nx.Graph()
topo_graph.add_edges_from([(0,1), (1,2), (2,3), (3,4), (4,0)])
#    0 --- 1
#    |     |
#    4     2
#     \   /
#       3
```

#### Algorithme swap1 (`Operation.py:28-37`)

Quand une porte CX(a, b) opère sur des qubits non adjacents :

```python
def swap1_oplist(self, op, qubits, topo):
    a, b = qubits
    path = nx.shortest_path(topo, source=a, target=b)  # Chemin le plus court
    op_list = OpList(...)
    # 1. SWAP pour rapprocher a de b
    for i in range(len(path) - 2):
        op_list.append(Op(SWAP, path[i], path[i+1]))
    # 2. Appliquer la porte sur qubits adjacents
    op_list.append(Op(gate, path[-2], b))
    # 3. SWAP inverse pour restaurer
    for i in range(len(path) - 2, 0, -1):
        op_list.append(Op(SWAP, path[i-1], path[i]))
    return op_list
```

**Exemple** : CX(0, 2) sur topologie linéaire 0-1-2
```
Avant:  CX(0, 2)                         # Impossible, 0 et 2 non adjacents
Après:  SWAP(0,1) → CX(1,2) → SWAP(0,1)  # Équivalent, respecte la topologie
```

#### Algorithme reordonnancement_naif1 (`Transpiler.py:109-160`)

Heuristique de réordonnancement des qubits logiques vers physiques pour réduire le nombre de SWAPs nécessaires :

```python
def reordonnancement_naif1(self):
    # 1. Compter les portes 2-qubits par qubit logique
    count_2q_gates = [0] * n
    for op in self.circuit.ops:
        if op.get_gate().nbqubits() == 2:
            for q in op.get_qubits():
                count_2q_gates[q] += 1

    # 2. Calculer le degré de chaque qubit physique
    degrees = [self.circuit.topo.degree(i) for i in range(n)]

    # 3. Trier par ordre croissant
    logical_sorted = sorted(range(n), key=lambda q: count_2q_gates[q])
    physical_sorted = sorted(range(n), key=lambda q: degrees[q])

    # 4. Mapper : qubit logique avec le plus de portes → physique avec le plus d'arêtes
    mapping = [0] * n
    for i in range(n):
        mapping[logical_sorted[i]] = physical_sorted[i]

    # 5. Appliquer le mapping à toutes les opérations
    for op in self.circuit.ops:
        op.qubits = [mapping[q] for q in op.get_qubits()]
```

**Principe** : Les qubits logiques les plus sollicités par des portes 2-qubits sont placés sur les qubits physiques ayant le plus de connexions dans la topologie, maximisant ainsi les chances que les portes 2-qubits opèrent sur des qubits adjacents.

**Exemple** : Sur une topologie en étoile (qubit central avec 4 connexions), si le qubit logique 2 est impliqué dans 10 portes CX, il sera mappé au qubit physique central.

### Décomposition des portes

Les décompositions sont définies dans des fichiers JSON (`resource/gateset/`) :
- `ibm.json` : Base IBM (RZ, SX, CX)
- `clifford_t.json` : Base Clifford-T (H, S, T, CX)

La fonction `decompose_gate_from_json()` dans `Gate.py:17-34` lit ces fichiers et construit la liste d'opérations équivalentes.

---

## Flux de travail

```
Circuit initial
     │
     ▼
[Conversion] Qiskit ↔ Circuit PSC
     │
     ▼
[Transpilation] Décomposition vers base (IBM ou Clifford-T)
     │
     ▼
[Topologie] Placement des portes 2-qubits (algorithme swap1)
     │
     ▼
[Optimisation] Analyse ZX (diagrammes de Penrose)
     │
     ▼
Circuit optimisé respectant la topologie matérielle
```

---

## Bugs connus

### Décomposition CCX incomplète dans `resource/gateset/ibm.json`

La décomposition de la porte Toffoli (CCX) vers la base IBM est **incorrecte/incomplète**. La décomposition actuelle ne produit pas une matrice unitaire équivalente à CCX.

**Symptôme** : Le test de décomposition échoue sur les circuits contenant CCX.

**Solution** : Remplacer la décomposition dans `ibm.json` par la décomposition standard de Toffoli (15 portes : 6 CX + rotations).

### Conflits avec PyZX dans `src/ZX/zx_weighted.py`

1. **Ligne 144** : Confusion attribut/méthode
   ```python
   # Erreur
   g.outputs.append(v_out)
   # Correction
   g.outputs_vertices.append(v_out)
   ```

2. **Ligne 216** : Faute de frappe
   ```python
   # Erreur
   ins = list(g.inputs_ve)
   # Correction
   ins = list(g.inputs())
   ```

### Portes Sdg et Tdg non implémentées

La constante `CLIFFORD_T_GATESET` dans `Gate.py` liste `["H", "S", "Sdg", "T", "Tdg", "CX"]`, mais les classes `Sdg` et `Tdg` n'existent pas.

**Symptôme** : Erreur `KeyError` si on tente de décomposer vers ces portes.

**Solution** : Implémenter les classes `Sdg` (S†) et `Tdg` (T†) dans `Gate.py`.

### Décompositions incomplètes dans `clifford_t.json`

Le fichier `resource/gateset/clifford_t.json` ne contient que des mappings identité (chaque porte se décompose en elle-même). Les vraies décompositions vers la base Clifford-T ne sont pas implémentées.

**Exemple actuel** :
```json
"X": [["X", [0]]]  // X se décompose en X (inutile)
```

**Solution attendue** :
```json
"X": [["H", [0]], ["S", [0]], ["S", [0]], ["H", [0]]]  // X = HSS†H (exemple)
```

---

## Limitations actuelles

1. **Réordonnancement naïf** : L'algorithme `reordonnancement_naif1` utilise une heuristique simple (degré des qubits) mais ne considère pas les patterns d'interaction entre qubits spécifiques
2. **Pas de distinction qubits logiques/physiques persistante** : Les circuits travaillent directement sur les indices de qubits ; le mapping est appliqué immédiatement sans couche d'abstraction
3. **Fusion limitée** : La méthode `fusion()` du Transpiler ne gère que les portes auto-inverses (H, X, Y, Z, CX, SWAP) consécutives identiques

---

## État du projet

- **Statut** : En développement actif (derniers commits : décembre 2025)
- **Focus récent** : Module ZX et optimisation de circuits
- **À faire** :
  - Corriger les bugs PyZX mentionnés ci-dessus (zx_weighted.py lignes 144 et 216)
  - Implémenter les portes `Sdg` et `Tdg` dans `Gate.py`
  - Compléter les décompositions dans `clifford_t.json`
  - Compléter les tests ZX

---

## Pistes potentielles

### Mapping de qubits logiques → physiques

Une amélioration possible serait de distinguer les **qubits logiques** (utilisés dans les opérations) des **qubits physiques** (sur le processeur). Un mapping permettrait de définir le placement optimal des qubits logiques sur les qubits physiques.

#### Principe envisagé

```
Circuit logique:     H(0), CX(0,1), CX(1,2)     # Opérations sur qubits logiques
                              ↓
Mapping:             [2, 1, 0, 3, 4]            # logique 0→physique 2, etc.
                              ↓
Circuit physique:    H(2), CX(2,1), CX(1,0)     # Mêmes opérations, qubits remappés
```

#### API proposée pour `Circuit.py`

| Méthode | Description |
|---------|-------------|
| `swap_logical_mapping(q1, q2)` | Permute le placement de 2 qubits logiques en O(1) |
| `set_mapping(mapping)` | Définit directement le mapping complet |
| `get_mapping()` | Retourne le mapping actuel |
| `get_physical_qubit(logical)` | Traduit un qubit logique en physique |
| `get_logical_qubit(physical)` | Traduit un qubit physique en logique |
| `reset_mapping()` | Réinitialise le mapping à l'identité |
| `to_physical_ops()` | Retourne les opérations avec qubits physiques |
| `toQiskit(apply_mapping=True)` | Convertit vers Qiskit avec le mapping appliqué |

#### Exemple d'utilisation potentiel

```python
from src.core.Circuit import Circuit
from src.core.Gate import H, CX
import networkx as nx

topo = nx.Graph()
topo.add_edges_from([(0,1), (1,2), (2,3)])

circuit = Circuit(4, topo)
circuit.add_op(H, 0)
circuit.add_op(CX, 0, 1)

# Changer le placement : qubit logique 0 → physique 2
circuit.swap_logical_mapping(0, 2)

# Circuit logique inchangé
print(circuit.toQiskit(apply_mapping=False))  # H(0), CX(0,1)

# Circuit physique (pour exécution sur processeur)
print(circuit.toQiskit(apply_mapping=True))   # H(2), CX(2,1)
```

#### Intérêt pour l'optimisation

Un bon mapping initial peut **réduire le nombre de SWAPs** nécessaires lors de la transpilation. Par exemple, si le circuit utilise souvent CX(0,2) et que la topologie a l'arête 1-3, placer les qubits logiques 0 et 2 sur les physiques 1 et 3 évite d'insérer des SWAPs.

### Autres pistes

- **Algorithme de placement avancé** : Améliorer `reordonnancement_naif1` en analysant les patterns d'interaction entre paires de qubits (graphe d'interaction)
- **Intégration du mapping dans swap1** : Mettre à jour le mapping dynamiquement lors de l'insertion de SWAPs au lieu de les annuler
- **Fusion de portes étendue** : Étendre `fusion()` pour gérer S·S=Z, T·T·T·T=Z, et les inverses (S·Sdg=I, etc.)
- **Réordonnancement temporel** : Réordonner les opérations dans le temps (commutation) pour minimiser le nombre de SWAPs nécessaires
- **Package Python installable** : Ajouter des fichiers `__init__.py` pour permettre `pip install`
