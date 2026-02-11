from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, pstdev
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from qiskit import QuantumCircuit

from src.ZX.travail import (
    circuit_metrics,
    iterative_zx_transpile,
    pyzx_full_reduce_qiskit,
)


# -----------------------------
# Circuit generation
# -----------------------------

def make_random_qiskit_circuit(n_qubits: int, depth: int, seed: int) -> QuantumCircuit:
    """Generate a simple random circuit (portable across Qiskit versions).

    Mix of 1Q gates and 2Q gates (CX/SWAP/iSWAP).
    """
    import random

    rng = random.Random(seed)
    qc = QuantumCircuit(n_qubits)

    oneq = [qc.h, qc.x, qc.sx, qc.y, qc.z, qc.t]

    for _ in range(depth):
        if rng.random() < 0.65:
            q = rng.randrange(n_qubits)
            rng.choice(oneq)(q)
        else:
            q1, q2 = rng.sample(range(n_qubits), 2)
            r = rng.random()
            if r < 0.70:
                qc.cx(q1, q2)
            elif r < 0.90:
                qc.swap(q1, q2)
            else:
                qc.iswap(q1, q2)

    return qc


# -----------------------------
# Benchmark
# -----------------------------

@dataclass
class AggPoint:
    chunk_size: int
    mean_val: float
    ci95: float


def _agg_ci95(values: List[float]) -> AggPoint:
    # placeholder (not used directly)
    raise NotImplementedError


def aggregate_mean_ci95(values: List[float]) -> Tuple[float, float]:
    """Return mean and 95% CI half-width using normal approx."""
    if not values:
        return 0.0, 0.0
    m = mean(values)
    if len(values) == 1:
        return float(m), 0.0
    sd = pstdev(values)  # population sd; OK for reporting variability, CI uses sqrt(n)
    ci = 1.96 * sd / (len(values) ** 0.5)
    return float(m), float(ci)


def benchmark_over_circuits(
    *,
    n_circuits: int,
    n_qubits: int,
    depth: int,
    chunk_sizes: List[int],
    max_rounds: int = 30,
    base_seed: int = 0,
) -> Dict[str, Dict[int, Dict[str, float]]]:
    """Run benchmark over many circuits and return aggregated metrics per chunk_size."""

    # storage: metric -> algo -> chunk -> list[values]
    metrics = ["total_gates", "cx_equivalent", "depth_total", "depth_2q"]
    algos = ["initial", "full_reduce", "iterative"]

    store: Dict[str, Dict[str, Dict[int, List[float]]]] = {
        met: {algo: {cs: [] for cs in chunk_sizes} for algo in algos} for met in metrics
    }

    for i in range(n_circuits):
        seed = base_seed + i
        qc = make_random_qiskit_circuit(n_qubits, depth, seed)

        m_ini = circuit_metrics(qc)
        qc_full = pyzx_full_reduce_qiskit(qc)
        m_full = circuit_metrics(qc_full)

        for cs in chunk_sizes:
            qc_iter = iterative_zx_transpile(qc, chunk_size=cs, max_rounds=max_rounds, draw=False)
            m_it = circuit_metrics(qc_iter)

            for met in metrics:
                store[met]["initial"][cs].append(float(m_ini[met]))
                store[met]["full_reduce"][cs].append(float(m_full[met]))
                store[met]["iterative"][cs].append(float(m_it[met]))

        print(f"[{i+1}/{n_circuits}] done (seed={seed})")

    # aggregate
    out: Dict[str, Dict[int, Dict[str, float]]] = {met: {} for met in metrics}
    for met in metrics:
        for cs in chunk_sizes:
            out[met][cs] = {}
            for algo in algos:
                m, ci = aggregate_mean_ci95(store[met][algo][cs])
                out[met][cs][f"{algo}_mean"] = m
                out[met][cs][f"{algo}_ci95"] = ci

    return out


def plot_metric_vs_chunksize(
    results: Dict[int, Dict[str, float]],
    *,
    metric_name: str,
    chunk_sizes: List[int],
    out_png: str,
):
    xs = chunk_sizes

    def series(algo: str):
        ys = [results[cs][f"{algo}_mean"] for cs in xs]
        es = [results[cs][f"{algo}_ci95"] for cs in xs]
        return ys, es

    y_ini, e_ini = series("initial")
    y_full, e_full = series("full_reduce")
    y_it, e_it = series("iterative")

    plt.figure()
    plt.errorbar(xs, y_it, yerr=e_it, marker="o", linestyle="-", label="iterative_zx_transpile (mean ± CI95)")
    plt.errorbar(xs, y_full, yerr=e_full, marker="s", linestyle="--", label="pyzx_full_reduce_qiskit (mean ± CI95)")
    plt.errorbar(xs, y_ini, yerr=e_ini, marker="^", linestyle=":", label="initial (mean ± CI95)")

    plt.xlabel("chunk_size (taille des sous-graphes extraits)")
    plt.ylabel(metric_name)
    plt.title(f"{metric_name} vs chunk_size (moyenne sur plusieurs circuits)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.show()


if __name__ == "__main__":
    # -----------------------------
    # Settings (edit freely)
    # -----------------------------
    N_CIRCUITS = 10
    N_QUBITS = 12
    DEPTH = 120
    CHUNK_SIZES = [4, 6, 8, 10, 12, 16, 20, 24]
    MAX_ROUNDS = 30
    BASE_SEED = 0

    res = benchmark_over_circuits(
        n_circuits=N_CIRCUITS,
        n_qubits=N_QUBITS,
        depth=DEPTH,
        chunk_sizes=CHUNK_SIZES,
        max_rounds=MAX_ROUNDS,
        base_seed=BASE_SEED,
    )

    # 4 plots: total gates, CX-equivalent, depth total, depth_2Q
    plot_metric_vs_chunksize(res["total_gates"], metric_name="Total gates", chunk_sizes=CHUNK_SIZES,
                             out_png="bench_mean_total_gates.png")
    plot_metric_vs_chunksize(res["cx_equivalent"], metric_name="CX-equivalent (2Q cost)", chunk_sizes=CHUNK_SIZES,
                             out_png="bench_mean_cx_equivalent.png")
    plot_metric_vs_chunksize(res["depth_total"], metric_name="Depth (total)", chunk_sizes=CHUNK_SIZES,
                             out_png="bench_mean_depth_total.png")
    plot_metric_vs_chunksize(res["depth_2q"], metric_name="Depth_2Q (layers with 2Q ops)", chunk_sizes=CHUNK_SIZES,
                             out_png="bench_mean_depth_2q.png")
