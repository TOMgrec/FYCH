import os
import requests
from concurrent.futures import ThreadPoolExecutor

# Configuration
REPO_OWNER = "pnnl"
REPO_NAME = "QASMBench"
FOLDER_PATH = "small"
API_URL = f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}/contents/{FOLDER_PATH}"
MAX_THREADS = 10  # Nombre de téléchargements simultanés

# Utiliser une session pour réutiliser les connexions TCP (plus rapide)
session = requests.Session()

def get_all_files(api_url, local_path):
    """Parcourt l'API récursivement pour lister tous les fichiers à télécharger."""
    files_to_download = []
    response = session.get(api_url)
    
    if response.status_code != 200:
        print(f"❌ Erreur API : {api_url}")
        return []

    items = response.json()
    for item in items:
        if item['type'] == 'dir':
            # Appel récursif pour récupérer les fichiers des sous-dossiers
            files_to_download.extend(get_all_files(item['url'], os.path.join(local_path, item['name'])))
        elif item['type'] == 'file':
            files_to_download.append({
                'url': item['download_url'],
                'dest': os.path.join(local_path, item['name'])
            })
    return files_to_download

def download_one_file(file_info):
    """Fonction exécutée par chaque thread pour télécharger un fichier unique."""
    url = file_info['url']
    dest = file_info['dest']
    
    try:
        # Créer le sous-dossier si nécessaire
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        
        print(f"⬇️ Téléchargement : {dest}")
        r = session.get(url)
        with open(dest, 'wb') as f:
            f.write(r.content)
    except Exception as e:
        print(f"⚠️ Erreur sur {dest}: {e}")

if __name__ == "__main__":
    print(f"🔍 Récupération de la liste des fichiers dans '{FOLDER_PATH}'...")
    all_files = get_all_files(API_URL, FOLDER_PATH)
    
    total = len(all_files)
    print(f"🚀 {total} fichiers trouvés. Lancement du téléchargement avec {MAX_THREADS} threads...\n")

    # Le ThreadPoolExecutor gère la file d'attente
    with ThreadPoolExecutor(max_workers=MAX_THREADS) as executor:
        executor.map(download_one_file, all_files)

    print(f"\n✅ Terminé ! {total} fichiers sont prêts dans le dossier 'small/'.")