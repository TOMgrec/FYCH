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

- `psc/src/core` : Contient les classes principales du projet (Opération, Porte quantique, Circuit, Topologie, etc.).
- `psc/src/utils` : Contient des utilitaires pour la manipulation des circuits et des topologies.
- `psc/tests` : Contient les tests unitaires pour vérifier le bon fonctionnement des différentes parties du code.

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