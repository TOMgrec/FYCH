import os, time
import csv
import networkx as nx
import random as rd
import concurrent.futures
from src.core.transpiler import Transpiler
from src.core.circuit import Circuit
from src.core.topology import gen_topo_lin, gen_topo_ring, gen_topo_ring_and3s
from datetime import datetime
from typing import List, Dict, Callable, Any, TypedDict
from src.core.gate import *
from src.utils.metrics import METRICS
from src.remapping.hail import HailQMR, hail_mapping, Mapping
from src.remapping.swap import NextKQMR, SimpleQMR, TimeOrderer
from src.utils.error import InvalidTopologyError, UnequivalentError, TranspilerError


def generate_circuit(nbqubits: int, ngates: int, gates = [H, Z, SX, CX], topo_gen: Callable[[int], nx.Graph] = gen_topo_lin, seed = None):
    if seed:
        rd.seed(seed)
    nbqubits = nbqubits

    circuit = Circuit(nbqubits, topo_gen(nbqubits))

    for _ in range(ngates):
        gate = rd.choice(gates)
        k = gate.NQUBITS
        qubits = rd.sample(range(nbqubits), k)
        rd.shuffle(qubits)
        qubits = tuple(qubits)
        circuit.add_op(gate, *qubits)

    return circuit



# --- Benchmark --- #

class DataCircuit(TypedDict):
    category: str
    name: str
    circuit: Circuit

class BenchmarkSuite:

    name: str
    mother_dir: str
    output_dir: str
    metrics: list[dict[str, Any]]

    circuits: list[DataCircuit]
    methods: dict[str, Callable[[Transpiler], None]]
    results: list[dict]


    def __init__(self, name: str, metrics: List[Dict[str, Any]], mother_dir: str = "results"):
        """
        Initialise la suite de benchmark.
        :param name: Nom de la campagne de test.
        :param metrics: Liste des métriques (ex: METRICS[:-1]).
        :param output_dir: Dossier de destination des résultats.
        """
        self.name = name
        self.mother_dir = mother_dir
        self.metrics = metrics
        
        self.circuits = []  # Liste de dictionnaires contenant les infos du circuit
        self.methods = {}   # Dictionnaire {nom_methode: fonction_transpilation}
        
        self.results = []   # Stockage brut des résultats
        
        # Création du dossier si inexistant
        self.timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        self.output_dir = os.path.join(self.mother_dir, f"{self.name}_{self.timestamp}")
        os.makedirs(self.output_dir, exist_ok=True)

    # ==========================================
    # 1. CUSTOMISATION DES CIRCUITS
    # ==========================================
    def add_static_circuits(self, category: str, circuits: List[Circuit], prefix: str = "static"):
        """Ajoute une liste de circuits prédéfinis."""
        for i, circ in enumerate(circuits):
            self.circuits.append({
                "category": category,
                "name": f"{prefix}_{i}",
                "circuit": circ
            })

    def add_random_circuits(self, category: str, n: int, nbqubits: int, ngates: int, 
                            topo_gen: Callable, gates: list, prefix: str = "rand", seed: int|None = None):
        """Génère et ajoute des circuits aléatoires."""
        rd.seed(seed)
        for i in range(n):
            circ = generate_circuit(nbqubits, ngates, gates=gates, topo_gen=topo_gen)
            self.circuits.append({
                "category": category,
                "name": f"{prefix}_{nbqubits}q_{ngates}g_{i}",
                "circuit": circ
            })

    # ==========================================
    # 2. CUSTOMISATION DES METHODES
    # ==========================================
    def add_method(self, name: str, transpile_func: Callable[[Transpiler], None]):
        """
        Ajoute une méthode de transpilation.
        La fonction doit prendre un Circuit en entrée et retourner un Transpiler configuré/exécuté.
        """
        self.methods[name] = transpile_func

    # ==========================================
    # 3. MOTEUR D'EXECUTION
    # ==========================================
    def run(self, n_threads: int | None = None):
        """
        Exécute toutes les méthodes sur tous les circuits.
        :param n_threads: Nombre de threads à utiliser. Si None ou 1, exécution séquentielle.
        """
        print(f"Lancement de la suite '{self.name}'...")
        print(f"- {len(self.circuits)} circuits à tester.")
        print(f"- {len(self.methods)} méthodes configurées.")

        # 1. Préparer la liste de toutes les tâches à effectuer
        tasks = []
        for method_name, transpile_func in self.methods.items():
            for circ_info in self.circuits:
                tasks.append((method_name, transpile_func, circ_info))

        total_tasks = len(tasks)

        # 2. Exécution Séquentielle (Sans Threading)
        if n_threads is None or n_threads <= 1:
            print(f">>> Exécution séquentielle (1 thread)...")
            for i, task in enumerate(tasks, 1):
                method_name, _, circ_info = task
                print(f"  [{i}/{total_tasks}] Transpilation de {circ_info['name']} avec {method_name}...")
                result = self._run_single_task(*task)
                self.results.append(result)

        # 3. Exécution Parallèle (Avec Threading)
        else:
            print(f">>> Exécution parallèle sur {n_threads} threads...")
            # Utilisation de ThreadPoolExecutor
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_threads) as executor:
                # On lance toutes les tâches
                futures = [executor.submit(self._run_single_task, *task) for task in tasks]

                # On récupère les résultats dans l'ordre d'insertion pour garder des logs propres
                for i, future in enumerate(futures, 1):
                    # future.result() bloque jusqu'à ce que la tâche spécifique soit terminée
                    result = future.result()
                    self.results.append(result)
                    print(f"  [{i}/{total_tasks}] Terminé : {result['circuit_name']} avec {result['method']}")

        # Une fois fini, on sauvegarde tout
        self._export_logs()
        self._export_csv()

    def _run_single_task(self, method_name: str, transpile_func: Callable, circ_info: DataCircuit) -> dict:
        """Exécute une seule tâche de transpilation (utile pour le threading)."""
        c_name = circ_info["name"]
        category = circ_info["category"]
        original_circuit = circ_info["circuit"]

        # 3.1 Métriques AVANT
        qiskit_before = original_circuit.to_qiskit()
        metrics_before = {m["name"]: m["metric"](qiskit_before) for m in self.metrics}

        exec_time = None

        # 3.2 Transpilation
        try:
            transpiler = Transpiler(original_circuit)
            start_time = time.perf_counter()
            transpile_func(transpiler)
            end_time = time.perf_counter()
            exec_time = end_time - start_time
            qiskit_after = transpiler.circuit.to_qiskit()
            # self._check_transpilation_validity(original_circuit, transpiler.circuit) # beware really long
            status = "SUCCESS"
            error_msg = ""
            metrics_after = {m["name"]: m["metric"](qiskit_after) for m in self.metrics}
            transpiled_str = str(transpiler.circuit)
        except Exception as e:
            status = "FAILED"
            error_msg = str(e)
            metrics_after = {m["name"]: None for m in self.metrics}
            transpiled_str = "N/A"

        # On retourne un dictionnaire de résultats au lieu de modifier self.results directement
        return {
            "method": method_name,
            "category": category,
            "circuit_name": c_name,
            "status": status,
            "error": error_msg,
            "time": exec_time,
            "original_circuit_str": str(original_circuit),
            "transpiled_circuit_str": transpiled_str,
            "metrics_before": metrics_before,
            "metrics_after": metrics_after
        }

    def _check_transpilation_validity(self, original_circuit: Circuit, transpiled_circuit: Circuit) -> None:
        if not transpiled_circuit._valid_topology():
            raise InvalidTopologyError("Transpiled circuit does not respect the topology")
        if not original_circuit.equiv(transpiled_circuit):
            raise UnequivalentError("Transpiled circuit is not equivalent to the original circuit")


    # ==========================================
    # 4. SAUVEGARDE ET EXPORTS
    # ==========================================
    def _export_logs(self):
        """Génère le fichier texte détaillé (équivalent à ton code actuel)."""
        log_path = os.path.join(self.output_dir, f"circuits.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"=== BENCHMARK SUITE : {self.name} ===\n")
            f.write(f"Date : {self.timestamp}\n\n")
            
            for res in self.results:
                f.write(f"### Méthode: {res['method']} | Catégorie: {res['category']} | Circuit: {res['circuit_name']} ###\n")
                if res['status'] == "FAILED":
                    f.write(f"!! ECHEC DE LA TRANSPILATION : {res['error']} !!\n\n")
                    continue
                f.write(f"\t-> Time : {res['time']}\n")

                f.write("\nCircuit initial :\n")
                f.write(res['original_circuit_str'])
                f.write("\n\nMétriques AVANT :\n")
                for k, v in res['metrics_before'].items(): f.write(f"- {k} : {v}\n")
                
                f.write("\n\nCircuit après transpilation :\n")
                f.write(res['transpiled_circuit_str'])
                f.write("\n\nMétriques APRES :\n")
                for k, v in res['metrics_after'].items(): f.write(f"- {k} : {v}\n")
                f.write("\n" + "="*50 + "\n\n")

    def _export_csv(self):
        """Génère les fichiers CSV (Résultats bruts, Bilan Catégorie, Bilan Global)."""
        # --- 1. CSV RAW (Tous les résultats) ---
        metric_names = [m["name"] for m in self.metrics]
        headers = ["Method", "Category", "Circuit", "Status", "Time"]
        headers += [f"{m}_before" for m in metric_names] + [f"{m}_after" for m in metric_names]
        
        raw_path = os.path.join(self.output_dir, f"raw.csv")
        with open(raw_path, "w", newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for r in self.results:
                row = [r['method'], r['category'], r['circuit_name'], r['status'], r['time']]
                row += [r['metrics_before'].get(m, "") for m in metric_names]
                row += [r['metrics_after'].get(m, "") for m in metric_names]
                writer.writerow(row)

        # --- 2. CSV AGRÉGÉ (Bilan par catégorie & Bilan global) ---
        # Structure pour accumuler : stats[method][category][metric] = list_of_values
        stats = {} 
        for r in self.results:
            if r['status'] == "FAILED": continue
            meth = r['method']
            cat = r['category']
            
            if meth not in stats: stats[meth] = {}
            if cat not in stats[meth]: stats[meth][cat] = {"count": 0, "time": 0}
            if "global" not in stats[meth]: stats[meth]["global"] = {"count": 0, "time": 0}
            
            stats[meth][cat]["count"] += 1
            stats[meth]["global"]["count"] += 1

            stats[meth][cat]["time"] += r['time']
            stats[meth]["global"]["time"] += r['time']
            
            for m in metric_names:
                # Accumulation Catégorie
                stats[meth][cat].setdefault(f"{m}_before", 0)
                stats[meth][cat].setdefault(f"{m}_after", 0)
                stats[meth][cat][f"{m}_before"] += r['metrics_before'][m]
                stats[meth][cat][f"{m}_after"] += r['metrics_after'][m]
                
                # Accumulation Globale
                stats[meth]["global"].setdefault(f"{m}_before", 0)
                stats[meth]["global"].setdefault(f"{m}_after", 0)
                stats[meth]["global"][f"{m}_before"] += r['metrics_before'][m]
                stats[meth]["global"][f"{m}_after"] += r['metrics_after'][m]

        summary_path = os.path.join(self.output_dir, "summary.csv")
        with open(summary_path, "w", newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Method", "Scope (Category or Global)", "Count", "Time"] +
                            [f"Avg_{m}_before" for m in metric_names] + 
                            [f"Avg_{m}_after" for m in metric_names])
            
            for meth, categories in stats.items():
                for cat, data in categories.items():
                    count = data["count"]
                    exec_time = data["time"]
                    if count == 0: continue
                    row = [meth, cat, count, exec_time/count]
                    row += [data[f"{m}_before"]/count for m in metric_names]
                    row += [data[f"{m}_after"]/count for m in metric_names]
                    writer.writerow(row)
                    
        print(f"\nSauvegarde terminée dans {self.mother_dir}/ :")
        print(f"- Raw    : {raw_path}")
        print(f"- Bilans : {summary_path}")



# --- Exemples d'utilisation --- #

# 1. Définir des "wrappers" pour tes méthodes de transpilation
def method_hail_naif(t: Transpiler):
    t.qubit_mapping_routing(hail_mapping, NextKQMR, TimeOrderer)

def method_hail_time(t: Transpiler):
    t.qubit_mapping_routing(hail_mapping, SimpleQMR, TimeOrderer) # Exemple alternatif

if __name__ == "__main__":
    # 2. Initialiser la suite
    suite = BenchmarkSuite(name="Example_old", metrics=METRICS[:-1])

    # 3. Ajouter les méthodes à comparer
    suite.add_method("Hail_NextK_Naif", method_hail_naif)
    suite.add_method("Hail_Simple_Time", method_hail_time)

    # 4. Ajouter les circuits (Catégorisés !)
    # - Catégorie 1 : Petits circuits linéaires
    suite.add_random_circuits(
        category="10Q_Linear", n=50, nbqubits=10, ngates=50, 
        topo_gen=gen_topo_lin, gates=[CX]
    )

    # - Catégorie 2 : Gros circuits circulaires
    suite.add_random_circuits(
        category="20Q_Ring", n=20, nbqubits=20, ngates=100, 
        topo_gen=gen_topo_ring, gates=[CX]
    )

    # - Catégorie 3 : Liste prédéfinie (les tiens)
    mes_circuits_custom = [generate_circuit(5, 10) for _ in range(5)]
    suite.add_static_circuits("Custom_Shor", mes_circuits_custom)

    # 5. Lancer l'usine
    suite.run()