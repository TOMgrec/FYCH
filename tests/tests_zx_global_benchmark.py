from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from statistics import mean, pstdev
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import networkx as nx
from qiskit import QuantumCircuit

from stats.stats import generate_circuit  # R2: fixed import (was stats.FYCH.stats)

from src.utils.metrics_v2 import count_2, count_gates, count_swaps, depth



from src.core.transpiler_avec_zx import Transpiler


from src.core.circuit import Circuit



from src.core.topology import set_nighthawk


from src.ZX.pass_zx_v1_1 import ZXGlobalPass, DEFAULT_POST_CONFIG, DEFAULT_PRE_CONFIG


PIPELINES = {
    "baseline": lambda tr, zx_pass: tr.transpile_baseline(),
    "zx_pre": lambda tr, zx_pass: tr.transpile_zx_pre(zx_pass),
    "zx_global_naive": lambda tr, zx_pass: tr.transpile_zx_global_naive(zx_pass),
}


DATA_FOLDER_ROOT = os.path.join("resource", "circuits", "data_folder")


@dataclass(frozen=True)
class BenchConfig:
    n_circuits: int = 12
    n_qubits: int = 8
    depth: int = 60
    base_seed: int = 0
    use_nighthawk_subgraph: bool = True
    # If set, load circuits from resource/circuits/data_folder/<data_folder>/qasm/<i>
    # instead of generating random circuits. n_qubits/depth/base_seed are ignored.
    data_folder: Optional[str] = None



def _induced_path_friendly_topology(n_qubits: int) -> nx.Graph:
    topo = set_nighthawk() if n_qubits <= 120 else nx.grid_2d_graph(10, 12)
    nodes = list(sorted(topo.nodes()))[:n_qubits]
    return nx.convert_node_labels_to_integers(topo.subgraph(nodes).copy())



def make_random_phase_rich_qiskit_circuit(n_qubits: int, depth: int, seed: int) -> QuantumCircuit:
    import math
    import random

    rng = random.Random(seed)
    qc = QuantumCircuit(n_qubits)
    oneq_clifford = [qc.h, qc.x, qc.sx]

    for _ in range(depth):
        r = rng.random()
        if r < 0.35:
            q = rng.randrange(n_qubits)
            rng.choice(oneq_clifford)(q)
        elif r < 0.65:
            q = rng.randrange(n_qubits)
            qc.rz(rng.choice([math.pi / 4, math.pi / 2, 3 * math.pi / 4]), q)
        else:
            q1, q2 = rng.sample(range(n_qubits), 2)
            if rng.random() < 0.8:
                qc.cx(q1, q2)
            else:
                qc.swap(q1, q2)

    return qc



def circuit_metrics_qiskit(qc: QuantumCircuit) -> Dict[str, float]:
    return {
        "total_gates": float(count_gates(qc)),
        "two_qubit_gates": float(count_2(qc)),
        "depth": float(depth(qc)),
        "swap_count": float(count_swaps(qc)),
    }



def aggregate_mean_ci95(values: List[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    m = mean(values)
    if len(values) == 1:
        return float(m), 0.0
    sd = pstdev(values)
    ci = 1.96 * sd / (len(values) ** 0.5)
    return float(m), float(ci)



def load_circuits_from_data_folder(folder_name: str, n_circuits: int, offset: int = 0) -> list[tuple["Circuit", int]]:
    """Load QASM circuits from resource/circuits/data_folder/<folder_name>/qasm/<i>.

    Returns a list of (Circuit, n_qubits) tuples.
    """
    qasm_dir = os.path.join(DATA_FOLDER_ROOT, folder_name, "qasm")
    indices = sorted(os.listdir(qasm_dir), key=lambda x: int(x))[offset : offset + n_circuits]

    circuits = []
    topo_cache: dict[int, nx.Graph] = {}
    for idx in indices:
        qc = QuantumCircuit.from_qasm_file(os.path.join(qasm_dir, idx))
        n_qubits = qc.num_qubits
        if n_qubits not in topo_cache:
            topo = set_nighthawk()
            nodes = list(sorted(topo.nodes()))[:n_qubits]
            topo_cache[n_qubits] = nx.convert_node_labels_to_integers(topo.subgraph(nodes).copy())
        circuits.append((Circuit.from_qiskit(qc, topo_cache[n_qubits]), n_qubits))
    return circuits


def run_pipeline(circuit: Circuit, pipeline: str, zx_pass: ZXGlobalPass) -> Circuit:
    transpiler = Transpiler(circuit)
    runner = PIPELINES[pipeline]
    return runner(transpiler, zx_pass).get_circuit()



def benchmark_pipelines(config: BenchConfig) -> dict[str, dict[str, float]]:
    # data_folder circuits have 1000+ gates; their linked list requires extra recursion depth for deepcopy
    sys.setrecursionlimit(100_000)
    topo = _induced_path_friendly_topology(config.n_qubits)
    zx_pass = ZXGlobalPass(
        pre_config=DEFAULT_PRE_CONFIG,
        post_config=DEFAULT_POST_CONFIG,
        quiet=True,
    )
    # zx_pass = ZXGlobalPass(
    #     quiet=True,
    #     debug=True,
    #     pre_rounds=1,
    #     post_rounds=1,
    # )

    raw: dict[str, dict[str, list[float]]] = {
        name: {
            "total_gates": [],
            "two_qubit_gates": [],
            "depth": [],
            "swap_count": [],
            "relative_gate_gain_vs_baseline": [],
        }
        for name in PIPELINES
    }

    if config.data_folder is not None:
        circuit_list = load_circuits_from_data_folder(config.data_folder, config.n_circuits)
    else:
        circuit_list = None

    for i in range(config.n_circuits):
        if circuit_list is not None:
            circ, _ = circuit_list[i]
        else:
            seed = config.base_seed + i
            circ = generate_circuit(config.n_qubits, config.depth, seed=seed)

        outputs: dict[str, QuantumCircuit] = {}
        for pipeline in PIPELINES:
            out_circ = run_pipeline(circ, pipeline, zx_pass)
            outputs[pipeline] = out_circ.to_qiskit()

        baseline_gates = count_gates(outputs["baseline"])
        for pipeline, out_qc in outputs.items():
            metrics = circuit_metrics_qiskit(out_qc)
            for key in ("total_gates", "two_qubit_gates", "depth", "swap_count"):
                raw[pipeline][key].append(metrics[key])
            raw[pipeline]["relative_gate_gain_vs_baseline"].append(
                (metrics["total_gates"] - baseline_gates) / max(1.0, baseline_gates)
            )

        if circuit_list is not None:
            print(f"[{i+1}/{config.n_circuits}] done (circuit={i})")
        else:
            print(f"[{i+1}/{config.n_circuits}] done (seed={seed})")

    out: dict[str, dict[str, float]] = {pipeline: {} for pipeline in PIPELINES}
    for pipeline in PIPELINES:
        for metric_name, values in raw[pipeline].items():
            m, ci = aggregate_mean_ci95(values)
            out[pipeline][f"{metric_name}_mean"] = m
            out[pipeline][f"{metric_name}_ci95"] = ci
    return out



def plot_benchmark(results: dict[str, dict[str, float]], *, out_prefix: str = "zx_global_benchmark") -> None:
    metric_specs = [
        ("total_gates", "Total gates"),
        ("two_qubit_gates", "2-qubit gates"),
        ("depth", "Circuit depth"),
        ("swap_count", "SWAP count"),
        ("relative_gate_gain_vs_baseline", "Relative gate gain vs baseline"),
    ]

    labels = list(PIPELINES.keys())
    xs = range(len(labels))

    for metric_name, title in metric_specs:
        ys = [results[label][f"{metric_name}_mean"] for label in labels]
        es = [results[label][f"{metric_name}_ci95"] for label in labels]

        plt.figure(figsize=(8, 4.5))
        plt.errorbar(xs, ys, yerr=es, fmt="o", capsize=4)
        plt.xticks(list(xs), labels, rotation=15)
        plt.ylabel(title)
        plt.title(f"ZX global strategy benchmark — {title}")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{out_prefix}_{metric_name}.png", dpi=160)
        plt.close()


if __name__ == "__main__":
    cfg = BenchConfig(
        n_circuits=12,
        data_folder="base_test_mnist_784_f95",
    )
    results = benchmark_pipelines(cfg)
    for pipeline, stats in results.items():
        print(f"\n== {pipeline} ==")
        print(
            "total_gates={:.2f}±{:.2f}, 2q={:.2f}±{:.2f}, depth={:.2f}±{:.2f}, swaps={:.2f}±{:.2f}, rel_gain={:.3f}±{:.3f}".format(
                stats["total_gates_mean"],
                stats["total_gates_ci95"],
                stats["two_qubit_gates_mean"],
                stats["two_qubit_gates_ci95"],
                stats["depth_mean"],
                stats["depth_ci95"],
                stats["swap_count_mean"],
                stats["swap_count_ci95"],
                stats["relative_gate_gain_vs_baseline_mean"],
                stats["relative_gate_gain_vs_baseline_ci95"],
            )
        )
    plot_benchmark(results)
