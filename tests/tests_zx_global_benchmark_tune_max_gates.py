from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, pstdev
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import networkx as nx
from qiskit import QuantumCircuit

import pyzx as zx


from stats.FYCH.stats import generate_circuit
from src.utils.metrics_v2 import count_2, count_gates, count_swaps, depth
from src.core.transpiler_avec_zx import Transpiler
from src.core.topology import set_nighthawk
from src.ZX.pass_zx_v1_1_tuned import ZXGlobalPass, DEFAULT_POST_CONFIG, DEFAULT_PRE_CONFIG, make_pre_config

PIPELINES = {
    "baseline": lambda tr, zx_pass: tr.transpile_baseline(),
    "zx_pre": lambda tr, zx_pass: tr.transpile_zx_pre(zx_pass),
    "zx_global_naive": lambda tr, zx_pass: tr.transpile_zx_global_naive(zx_pass),
}




@dataclass(frozen=True)
class BenchConfig:
    n_circuits: int = 12
    n_qubits: int = 8
    depth: int = 60
    base_seed: int = 0
    max_gates_values: Sequence[int] = (8, 10, 12, 14, 16, 18)


def _induced_path_friendly_topology(n_qubits: int) -> nx.Graph:
    topo = set_nighthawk() if n_qubits <= 120 else nx.grid_2d_graph(10, 12)
    nodes = list(sorted(topo.nodes()))[:n_qubits]
    return nx.convert_node_labels_to_integers(topo.subgraph(nodes).copy())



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



def run_pipeline(circuit, pipeline: str, zx_pass: ZXGlobalPass):
    transpiler = Transpiler(circuit)
    runner = PIPELINES[pipeline]
    return runner(transpiler, zx_pass).get_circuit()



def benchmark_for_max_gates(config: BenchConfig, max_gates: int) -> dict[str, dict[str, float]]:
    _ = _induced_path_friendly_topology(config.n_qubits)  # kept for consistency / future use
    pre_config = make_pre_config(max_block_gates=max_gates)
    verif = True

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

    for i in range(config.n_circuits):
        seed = config.base_seed + i
        qc = generate_circuit(config.n_qubits, config.depth, seed=seed)
        circ = qc

        outputs: dict[str, QuantumCircuit] = {}
        for pipeline in PIPELINES:
            zx_pass = ZXGlobalPass(
                pre_config=pre_config,
                post_config=DEFAULT_POST_CONFIG,
                quiet=True,
            )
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

        print(f"[max_gates={max_gates}] [{i+1}/{config.n_circuits}] done (seed={seed})")
        print("vérif : ", verif)

    out: dict[str, dict[str, float]] = {pipeline: {} for pipeline in PIPELINES}
    for pipeline in PIPELINES:
        for metric_name, values in raw[pipeline].items():
            m, ci = aggregate_mean_ci95(values)
            out[pipeline][f"{metric_name}_mean"] = m
            out[pipeline][f"{metric_name}_ci95"] = ci
    return out



def benchmark_over_max_gates(config: BenchConfig) -> dict[int, dict[str, dict[str, float]]]:
    results: dict[int, dict[str, dict[str, float]]] = {}
    for max_gates in config.max_gates_values:
        results[int(max_gates)] = benchmark_for_max_gates(config, int(max_gates))
    return results



def _best_max_gates(results: dict[int, dict[str, dict[str, float]]]) -> int:
    return min(results.keys(), key=lambda mg: results[mg]["zx_pre"]["total_gates_mean"])



def plot_benchmark_vs_max_gates(results: dict[int, dict[str, dict[str, float]]], *, out_prefix: str = "zx_max_gates") -> None:
    metric_specs = [
        ("total_gates", "Total gates"),
        ("two_qubit_gates", "2-qubit gates"),
        ("depth", "Circuit depth"),
        ("swap_count", "SWAP count"),
        ("relative_gate_gain_vs_baseline", "Relative gate gain vs baseline"),
    ]

    xs = sorted(results.keys())
    baseline_ref = results[xs[0]]["baseline"]

    for metric_name, title in metric_specs:
        plt.figure(figsize=(8, 4.5))

        baseline_y = [baseline_ref[f"{metric_name}_mean"] for _ in xs]
        baseline_e = [baseline_ref[f"{metric_name}_ci95"] for _ in xs]
        zx_y = [results[x]["zx_pre"][f"{metric_name}_mean"] for x in xs]
        zx_e = [results[x]["zx_pre"][f"{metric_name}_ci95"] for x in xs]

        plt.errorbar(xs, baseline_y, yerr=baseline_e, fmt="o--", capsize=4, label="baseline")
        plt.errorbar(xs, zx_y, yerr=zx_e, fmt="o-", capsize=4, label="zx_pre")
        plt.xlabel("max_gates")
        plt.ylabel(title)
        plt.title(f"ZX benchmark vs max_gates — {title}")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        #plt.savefig(f"{out_prefix}_{metric_name}.png", dpi=160)
        plt.close()



if __name__ == "__main__":
    cfg = BenchConfig(
        n_circuits=12,
        n_qubits=8,
        depth=60,
        base_seed=0,
        max_gates_values=(8, 10, 12, 14, 16, 18),
    )

    results = benchmark_over_max_gates(cfg)
    best = _best_max_gates(results)
    print(f"\nBest max_gates for zx_pre total_gates_mean: {best}\n")

    for max_gates in sorted(results.keys()):
        stats = results[max_gates]
        print(f"== max_gates={max_gates} ==")
        for pipeline in ("baseline", "zx_pre", "zx_global_naive"):
            s = stats[pipeline]
            print(
                f"{pipeline}: total_gates={s['total_gates_mean']:.2f}±{s['total_gates_ci95']:.2f}, "
                f"2q={s['two_qubit_gates_mean']:.2f}±{s['two_qubit_gates_ci95']:.2f}, "
                f"depth={s['depth_mean']:.2f}±{s['depth_ci95']:.2f}, "
                f"swaps={s['swap_count_mean']:.2f}±{s['swap_count_ci95']:.2f}, "
                f"rel_gain={s['relative_gate_gain_vs_baseline_mean']:.3f}±{s['relative_gate_gain_vs_baseline_ci95']:.3f}"
            )
        print()

    plot_benchmark_vs_max_gates(results)
