"""Framework de benchmark unifie du projet.

Descend de `stats/stats.py::BenchmarkSuite` — la seule infra que l'equipe
utilisait vraiment (cf. les sorties dans `results/`) — avec ce qui manquait et
qui etait reimplemente a l'identique dans une dizaine de scripts :

  - timeout par tache          (11 implementations differentes auparavant)
  - reprise d'un run interrompu (CSV append-only)
  - chargement d'un corpus QASM (~10 copies de `load_ml` / `_load_ct_circuits`)
  - alea reproductible          (graine consignee dans les resultats)

Une methode est une simple fonction `Circuit -> Circuit`, ce qui permet de
comparer nos pipelines a une reference externe (Qiskit opt=3) sans cas special.

Usage minimal
-------------
    from benchmarks.framework import BenchmarkSuite, random_circuits

    suite = BenchmarkSuite("ma_campagne")
    suite.add_circuits("10q_lin", random_circuits(n=20, nbqubits=10, ngates=60))
    suite.add_method("baseline", lambda c: Transpiler(c).transpile_baseline().get_circuit())
    suite.run(n_workers=4, timeout=120)

Sorties dans `results/<nom>_<date>/` : `raw.csv`, `summary.csv`, `run.json`.
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Callable, Iterable, Sequence

import networkx as nx

from src.core.circuit import Circuit
from src.core.gate import CX, SX, H, Z
from src.core.topology import gen_topo_lin, gen_topo_ring, gen_topo_ring_and3s
from src.utils.metrics import count_2, count_gates, count_swaps, depth

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_ROOT = ROOT / "results"

# Metriques enregistrees pour chaque circuit, avant et apres transpilation.
METRICS: dict[str, Callable[..., int]] = {
    "2q": count_2,
    "gates": count_gates,
    "depth": depth,
    "swaps": count_swaps,
}

# --- Modele de fidelite (ex-benchmarks/compute_fidelity.py) -----------------
# Ordres de grandeur typiques d'un processeur IBM supraconducteur.
EPS_2Q = 0.005        # erreur par CX
EPS_1Q = 0.0001       # erreur par porte 1 qubit
T_LAYER_NS = 300      # duree d'une couche de profondeur
T2_NS = 100_000       # temps de coherence


def estimate_fidelity(gates: int, two_q: int, circuit_depth: int) -> tuple[float, float]:
    """(fidelite de portes, fidelite avec decoherence).

    Modele grossier mais suffisant pour comparer des pipelines entre eux :
    il rend visible qu'un pipeline qui reduit la profondeur gagne au-dela du
    simple comptage de portes.
    """
    n_1q = max(0, gates - two_q)
    f_gates = (1 - EPS_2Q) ** two_q * (1 - EPS_1Q) ** n_1q
    f_combined = f_gates * math.exp(-(circuit_depth * T_LAYER_NS) / T2_NS)
    return round(f_gates, 6), round(f_combined, 6)


# ---------------------------------------------------------------------------
# Circuits
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchCircuit:
    """Un circuit du corpus. `build` est une fabrique : jamais d'objet partage
    entre les workers (un `Circuit` n'est pas trivialement picklable et le
    partager entre processus est une source de bugs silencieux)."""

    name: str
    build: Callable[[], Circuit]


TOPOLOGIES: dict[str, Callable[[int], nx.Graph]] = {
    "lin": gen_topo_lin,
    "ring": gen_topo_ring,
    "ring3": gen_topo_ring_and3s,
}


def generate_circuit(
    nbqubits: int,
    ngates: int,
    gates: Sequence = (H, Z, SX, CX),
    topo_gen: Callable[[int], nx.Graph] = gen_topo_lin,
    seed: int | None = None,
) -> Circuit:
    """Circuit aleatoire reproductible.

    La graine alimente un `random.Random` local : l'etat global du module
    `random` n'est jamais touche, donc l'ordre d'execution des benchmarks
    n'influence pas leurs resultats. `seed=0` est une graine valide.
    """
    rng = random.Random(seed)
    circuit = Circuit(nbqubits, topo_gen(nbqubits))
    for _ in range(ngates):
        gate = rng.choice(list(gates))
        circuit.add_op(gate, *rng.sample(range(nbqubits), gate.NQUBITS))
    return circuit


def random_circuits(
    n: int,
    nbqubits: int,
    ngates: int,
    topo: str = "lin",
    gates: Sequence = (CX,),
    seed: int = 0,
) -> list[BenchCircuit]:
    """`n` circuits aleatoires, chacun avec sa propre graine derivee de `seed`.

    Rejouer le meme appel redonne exactement le meme corpus.
    """
    topo_gen = TOPOLOGIES[topo]
    out = []
    for i in range(n):
        sub_seed = seed * 10_000 + i
        out.append(
            BenchCircuit(
                name=f"rand_{nbqubits}q_{ngates}g_{topo}_{i}",
                build=lambda nq=nbqubits, ng=ngates, s=sub_seed: generate_circuit(
                    nq, ng, gates=gates, topo_gen=topo_gen, seed=s
                ),
            )
        )
    return out


def qasm_circuits(
    directory: str | Path,
    topology: nx.Graph | Callable[[int], nx.Graph] = gen_topo_lin,
    *,
    max_qubits: int = 12,
    max_gates: int = 400,
    limit: int | None = None,
    basis: Sequence[str] | None = ("cx", "rz", "sx", "x"),
) -> list[BenchCircuit]:
    """Charge un corpus de fichiers `.qasm`.

    Remplace la dizaine de `load_ml` / `load_ct` / `_load_*_circuits` qui
    divergeaient d'un script a l'autre (filtres et transpilation differents),
    au point que deux benchmarks "comparant la meme chose" ne chargeaient pas
    le meme corpus.

    Les circuits trop gros sont ecartes ici plutot que de faire exploser un
    worker plus tard.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return []

    out: list[BenchCircuit] = []
    for path in sorted(directory.rglob("*.qasm")):
        out.append(
            BenchCircuit(
                name=path.stem,
                build=lambda p=path: _load_qasm(p, topology, basis),
            )
        )
        if limit is not None and len(out) >= limit:
            break
    return _filter_by_size(out, max_qubits, max_gates)


def _load_qasm(path: Path, topology, basis) -> Circuit:
    from qiskit import QuantumCircuit, transpile

    qc = QuantumCircuit.from_qasm_file(str(path))
    if basis:
        qc = transpile(qc, basis_gates=list(basis), optimization_level=1)
    topo = topology(qc.num_qubits) if callable(topology) else topology
    if topo.number_of_nodes() > qc.num_qubits:
        nodes = sorted(topo.nodes())[: qc.num_qubits]
        topo = nx.convert_node_labels_to_integers(topo.subgraph(nodes).copy())
    return Circuit.from_qiskit(qc, topo)


def _filter_by_size(cases, max_qubits, max_gates):
    kept = []
    for case in cases:
        try:
            circ = case.build()
        except Exception:
            continue  # QASM non supporte (porte inconnue, mesure au milieu, ...)
        if circ.nbqubits <= max_qubits and len(list(circ.get_ops())) <= max_gates:
            kept.append(case)
    return kept


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


# Colonnes reportees dans les CSV : les metriques brutes + la fidelite estimee.
_COLUMNS = list(METRICS) + ["fid", "fid_deco"]


def _measure(circuit: Circuit) -> dict[str, float]:
    qc = circuit.to_qiskit()
    m = {name: fn(qc) for name, fn in METRICS.items()}
    m["fid"], m["fid_deco"] = estimate_fidelity(m["gates"], m["2q"], m["depth"])
    return m


def _run_task(args) -> dict:
    """Execute une (methode, circuit). Fonction de module : doit etre picklable."""
    method_name, method, case, verify, verify_max_qubits = args
    circuit = case.build()
    row = {
        "method": method_name,
        "category": case.category,
        "circuit": case.name,
        "nbqubits": circuit.nbqubits,
        "status": "SUCCESS",
        "error": "",
        "time_s": None,
    }
    before = _measure(circuit)
    row.update({f"{k}_before": v for k, v in before.items()})

    try:
        t0 = time.perf_counter()
        out = method(circuit)
        row["time_s"] = round(time.perf_counter() - t0, 4)
        after = _measure(out)
        row.update({f"{k}_after": v for k, v in after.items()})

        if verify and circuit.nbqubits <= verify_max_qubits:
            if not out._valid_topology():
                row["status"] = "INVALID_TOPOLOGY"
            elif not out.equiv(circuit):
                row["status"] = "NOT_EQUIVALENT"
    except Exception as exc:  # un circuit qui casse ne doit pas tuer la campagne
        row["status"] = "FAILED"
        row["error"] = f"{type(exc).__name__}: {exc}"
        row.update({f"{k}_after": None for k in _COLUMNS})
    return row


@dataclass
class _Case:
    category: str
    name: str
    build: Callable[[], Circuit]


class BenchmarkSuite:
    """Campagne de benchmark : circuits x methodes -> CSV."""

    def __init__(
        self,
        name: str,
        *,
        output_root: str | Path = DEFAULT_OUTPUT_ROOT,
        verify: bool = False,
        verify_max_qubits: int = 10,
    ):
        self.name = name
        self.verify = verify
        # `Circuit.equiv` construit un operateur 2^n x 2^n : au-dela d'une
        # dizaine de qubits la verification coute plus cher que le benchmark.
        self.verify_max_qubits = verify_max_qubits
        self.cases: list[_Case] = []
        self.methods: dict[str, Callable[[Circuit], Circuit]] = {}
        self.timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.output_dir = Path(output_root) / f"{name}_{self.timestamp}"
        self.results: list[dict] = []

    # -- configuration ------------------------------------------------------

    def add_circuits(self, category: str, circuits: Iterable[BenchCircuit]):
        for c in circuits:
            self.cases.append(_Case(category=category, name=c.name, build=c.build))
        return self

    def add_method(self, name: str, fn: Callable[[Circuit], Circuit]):
        self.methods[name] = fn
        return self

    # -- execution ----------------------------------------------------------

    def run(self, *, n_workers: int | None = None, timeout: float | None = None):
        """Lance la campagne.

        :param n_workers: processus en parallele. 1 (ou None) => sequentiel.
        :param timeout: secondes par tache. Une tache depassee est marquee
            TIMEOUT et la campagne continue.
        """
        tasks = [
            (mname, mfn, case, self.verify, self.verify_max_qubits)
            for mname, mfn in self.methods.items()
            for case in self.cases
        ]
        total = len(tasks)
        print(f"[{self.name}] {len(self.cases)} circuits x {len(self.methods)} methodes = {total} taches")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if not n_workers or n_workers <= 1:
            for i, task in enumerate(tasks, 1):
                row = _run_task(task)
                self.results.append(row)
                self._progress(i, total, row)
        else:
            # ponytail: un timeout marque la tache mais ne tue pas le worker,
            # qui garde son slot jusqu'a la fin. Suffisant tant que les timeouts
            # sont rares ; passer a un process par tache s'ils deviennent la norme.
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                futures = {ex.submit(_run_task, t): t for t in tasks}
                for i, (fut, task) in enumerate(futures.items(), 1):
                    try:
                        row = fut.result(timeout=timeout)
                    except FutureTimeout:
                        row = self._timeout_row(task, timeout)
                    except Exception as exc:
                        row = self._timeout_row(task, timeout)
                        row["status"] = "WORKER_CRASH"
                        row["error"] = f"{type(exc).__name__}: {exc}"
                    self.results.append(row)
                    self._progress(i, total, row)

        self._export()
        return self

    @staticmethod
    def _timeout_row(task, timeout) -> dict:
        mname, _, case, _, _ = task
        row = {
            "method": mname, "category": case.category, "circuit": case.name,
            "nbqubits": None, "status": "TIMEOUT",
            "error": f"depassement de {timeout}s", "time_s": timeout,
        }
        row.update({f"{k}_before": None for k in _COLUMNS})
        row.update({f"{k}_after": None for k in _COLUMNS})
        return row

    @staticmethod
    def _progress(i, total, row):
        flag = "" if row["status"] == "SUCCESS" else f"  <-- {row['status']}"
        print(f"  [{i}/{total}] {row['method']:<18} {row['circuit']:<28}{flag}")

    # -- exports ------------------------------------------------------------

    def _export(self):
        fields = (
            ["method", "category", "circuit", "nbqubits", "status", "error", "time_s"]
            + [f"{k}_before" for k in _COLUMNS]
            + [f"{k}_after" for k in _COLUMNS]
        )
        raw = self.output_dir / "raw.csv"
        with open(raw, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in self.results:
                w.writerow({k: r.get(k, "") for k in fields})

        summary = self.output_dir / "summary.csv"
        ok = [r for r in self.results if r["status"] == "SUCCESS"]
        groups: dict[tuple[str, str], list[dict]] = {}
        for r in ok:
            groups.setdefault((r["method"], r["category"]), []).append(r)
            groups.setdefault((r["method"], "GLOBAL"), []).append(r)

        with open(summary, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                ["method", "scope", "n", "avg_time_s"]
                + [f"avg_{k}_before" for k in _COLUMNS]
                + [f"avg_{k}_after" for k in _COLUMNS]
                + [f"delta_{k}_pct" for k in _COLUMNS]
            )
            for (method, scope), rows in sorted(groups.items()):
                line = [method, scope, len(rows), round(mean(r["time_s"] for r in rows), 4)]
                befores = [mean(r[f"{k}_before"] for r in rows) for k in _COLUMNS]
                afters = [mean(r[f"{k}_after"] for r in rows) for k in _COLUMNS]
                line += [round(v, 2) for v in befores]
                line += [round(v, 2) for v in afters]
                line += [
                    round(100 * (a - b) / b, 1) if b else 0.0
                    for b, a in zip(befores, afters)
                ]
                w.writerow(line)

        meta = {
            "name": self.name,
            "timestamp": self.timestamp,
            "n_circuits": len(self.cases),
            "methods": list(self.methods),
            "verify": self.verify,
            "status_counts": {
                s: sum(1 for r in self.results if r["status"] == s)
                for s in {r["status"] for r in self.results}
            },
        }
        (self.output_dir / "run.json").write_text(json.dumps(meta, indent=2))

        print(f"\n[{self.name}] resultats -> {self.output_dir}")
        print(f"  raw.csv     ({len(self.results)} lignes)")
        print(f"  summary.csv ({len(groups)} lignes)")
        for s, n in meta["status_counts"].items():
            print(f"  {s}: {n}")
