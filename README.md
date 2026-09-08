# PSC


## Configuration du projet

Instructions à suivre :
 1. Installer l'extension `GitLab Workflow`.
 2. Créer un environnement virtuel pour Python :
 ```
 python3 -m venv .venv
 source .venv/bin/activate
 ```
 Pour vérifer si ça marche, regarder dans le terminal d'exécution Python si vous avez `(.venv)` avant le début de la ligne de commande.
 3. Configurer votre `launch.json` comme suit :
 ```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Python Debugger: Module",
            "type": "debugpy",
            "request": "launch",
            "module": "${relativeFileDirname}.${fileBasenameNoExtension}",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}"
        }
    ]
}
 ```
 4. Installer les bibliothèques nécessaires (`pip install [bib]`).
 5. Familiarisez vous avec `push`, `stash` et `pull` OU utiliser l'interface de VSCode.


## Structure du projet

- `src/core` : classes principales.
  - `gate.py` — portes decrites par attributs de classe (`NQUBITS`, `MATRIX`,
    `QISKIT_METHOD`, ...) plutot que par des methodes repetees.
  - `topology.py` — `Topology(nx.Graph)` : graphe de couplage + donnees derivees
    (`distances`, `diameter`, `shortest_path`) calculees **a la demande** et mises
    en cache. `Circuit.__init__` enveloppe la topologie une fois ; tout le code en
    aval en beneficie sans le savoir.
  - `operation.py` — `Op` et `OpList` (adossee a une `list`).
  - `parallel_circuit.py` — vue par fil de qubit ; c'est la seule structure qui
    utilise encore `LinkedList`, pour son besoin reel de splice O(1).
- `src/remapping` : mapping initial (HAIL, dist_mapping) et routing par insertion de SWAP.
- `src/synthesis` : synthèse phase-polynomiale topology-aware (Gray-Synth + arbres de Steiner).
- `src/ZX` : passes d'optimisation ZX-calculus (fork de `pyzx.simplify` + fenêtrage).
- `src/utils` : LinkedList, Mapping, métriques, exceptions.
- `tests` : suite pytest.
- `benchmarks` : framework de benchmark et campagnes de mesure.

## Lancer les tests

```bash
pip install -r requirements.txt
pytest
```

Les tests de `tests/test_passes_on_circuits.py` forment une **matrice passe × circuit** :
chaque test prend la fixture `circuit` et est rejoué sur les 7 circuits de
`tests/circuits.py`. La sélection se fait avec `-k`, sur les deux axes :

```bash
pytest -k cx                     # tous les tests, sur le seul circuit "cx"
pytest -k fusion                 # le test "fusion", sur tous les circuits
pytest -k "fusion and cx"        # une seule case de la matrice
pytest tests/test_zx_passes.py   # un module précis
```

Codes des circuits : `c1`, `c2`, `c3`, `c4`, `cx`, `qmr`, `s1q3` (voir `tests/circuits.py`).
Pour ajouter un circuit, ajouter une `CircuitCase` à `CIRCUIT_CASES` : il est
automatiquement pris en compte par tous les tests de la matrice.

> Ceci remplace l'ancien runner maison `tests/run_all.py` (`--tests` / `--circuits`),
> supprimé : `pytest -k` couvre les deux axes de sélection, avec en plus un vrai
> rapport d'échec et l'introspection des `assert`.

## Lancer un benchmark

Tout passe par `benchmarks/framework.py` (`BenchmarkSuite`). Une campagne est
un produit *circuits x methodes*, une methode etant une simple fonction
`Circuit -> Circuit`.

```bash
# mapping x routing : 3 placements initiaux x 3 routeurs
python -m benchmarks.bench_mapping_routing --test          # version courte
python -m benchmarks.bench_mapping_routing --workers 8

# pipelines de bout en bout, avec Qiskit opt=3 en reference
python -m benchmarks.bench_pipelines
python -m benchmarks.bench_pipelines --mode ablation       # apport de chaque module
python -m benchmarks.bench_pipelines --qasm resource/QASMBench/small
```

Options communes : `--test` (campagne courte), `--workers N`, `--timeout S`,
`--verify` (controle topologie + equivalence, cout en `2^n` : reserve aux
petits circuits).

Sorties dans `results/<nom>_<date>/` :

| Fichier | Contenu |
|---|---|
| `raw.csv` | une ligne par (methode, circuit) — metriques avant/apres, temps, statut |
| `summary.csv` | moyennes par methode et par categorie, avec les deltas en % |
| `run.json` | metadonnees du run (methodes, nb de circuits, statuts) |

Metriques : portes 2 qubits, portes totales, profondeur, SWAP, et une fidelite
estimee (`fid`, `fid_deco`) a partir de taux d'erreur IBM typiques.

**Ajouter une campagne** : ~20 lignes suffisent.

```python
from benchmarks.framework import BenchmarkSuite, random_circuits
from src.core.transpiler import Transpiler

suite = BenchmarkSuite("ma_campagne")
suite.add_circuits("8q_lin", random_circuits(n=15, nbqubits=8, ngates=40, seed=1))
suite.add_method("baseline", lambda c: Transpiler(c).transpile_baseline().get_circuit())
suite.run(n_workers=4, timeout=120)
```

Les corpus aleatoires sont **reproductibles** : meme graine, meme corpus.
Toute campagne doit consigner sa graine — c'est ce qui manquait aux anciens runs.

## Fonctionnnement de Git

### Commandes Git de base
- `git pull` : Récupérer les dernières modifications du dépôt distant.
- `git add .` : Ajouter toutes les modifications locales à l'index pour le prochain commit.
- `git commit -m "message"` : Enregistrer les modifications ajoutées avec un message descriptif.
- `git push` : Envoyer les commits locaux vers le dépôt distant.
- `git status` : Vérifier l'état des fichiers dans le dépôt local.
- `git log` : Voir l'historique des commits.
- `git branch` : Lister les branches locales.
- `git checkout branch_name` : Changer de branche.
- `git merge branch_name` : Fusionner une branche dans la branche courante.

### Bonnes pratiques
- Faire des commits fréquents avec des messages clairs.
- Toujours pull avant de commencer à travailler pour éviter les conflits.
- Utiliser des branches pour développer de nouvelles fonctionnalités ou corriger des bugs.
- Résoudre les conflits de fusion dès qu'ils surviennent.

### Dans VSCode
- Utiliser l'interface intégrée de Git pour gérer les modifications, les commits et les push/pull.
- Utiliser l'extension `GitLab Workflow` pour une meilleure intégration avec GitLab.


### Base de données d'algorithmes quantiques à utiliser

https://github.com/pnnl/QASMBench