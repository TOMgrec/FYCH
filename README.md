# PSC


## Configuration du projet

Instructions à suivre :
 1. Installer l'extension `GitLab Workflow`.
 2. Créer un environnement virtuel pour Python :
 ```
 python3 -m venv .venv
 source .venv/bin/activate
 ```
 Pour vérifer si ça marche, regarder dans le terminal d'éxécution Pyhton si vous avez `(.venv)` avant le début de la ligne de commande.
 3. Installer les bibliothèques nécessaires (`pip install [bib]`).
 4. Familiarisez vous avec `push`, `stash` et `pull` OU utiliser l'interface de VSCode.


## Add your files

- [ ] [Create](https://docs.gitlab.com/ee/user/project/repository/web_editor.html#create-a-file) or [upload](https://docs.gitlab.com/ee/user/project/repository/web_editor.html#upload-a-file) files
- [ ] [Add files using the command line](https://docs.gitlab.com/topics/git/add_files/#add-files-to-a-git-repository) or push an existing Git repository with the following command:

```
cd existing_repo
git remote add origin https://gitlab.binets.fr/fych/psc.git
git branch -M main
git push -uf origin main
```

