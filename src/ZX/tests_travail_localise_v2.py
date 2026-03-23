from __future__ import annotations

from statistics import mean, pstdev
from typing import Dict, List, Tuple

import math
import random

import matplotlib.pyplot as plt
from qiskit import QuantumCircuit

from src.ZX.travail_localise import (
    circuit_metrics,
    iterative_zx_transpile,
    pyzx_full_reduce_qiskit,
)



def make_random_qiskit_circuit(n_qubits: int, depth: int, seed: int) -> QuantumCircuit:
    """Generate phase-rich random circuits suited for local ZX optimization."""
    rng = random.Random(seed)
    qc = QuantumCircuit(n_qubits)

    oneq_named = [qc.h, qc.sx, qc.x, qc.t, qc.s]

    for _ in range(depth):
        r = rng.random()
        if r < 0.45:
            q = rng.randrange(n_qubits)
            rng.choice(oneq_named)(q)
        elif r < 0.70:
            q = rng.randrange(n_qubits)
            angle = rng.choice([math.pi / 8, math.pi / 4, math.pi / 3, math.pi / 2])
            if rng.random() < 0.5:
                qc.rz(angle, q)
            else:
                qc.rx(angle, q)
        else:
            q1, q2 = rng.sample(range(n_qubits), 2)
            rr = rng.random()
            if rr < 0.60:
                qc.cx(q1, q2)
            elif rr < 0.80:
                qc.cz(q1, q2)
            elif rr < 0.92:
                qc.swap(q1, q2)
            else:
                qc.iswap(q1, q2)

    return qc



def aggregate_mean_ci95(values: List[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    m = mean(values)
    if len(values) == 1:
        return float(m), 0.0
    sd = pstdev(values)
    ci = 1.96 * sd / (len(values) ** 0.5)
    return float(m), float(ci)



def benchmark_over_circuits(
    *,
    n_circuits: int,
    n_qubits: int,
    depth: int,
    chunk_sizes: List[int],
    max_rounds: int = 8,
    base_seed: int = 0,
) -> Dict[str, Dict[int, Dict[str, float]]]:
    metrics = [
        "total_gates",
        "cx_equivalent",
        "depth_total",
        "depth_2q",
        "relative_gate_gain",
    ]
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
            qc_iter = iterative_zx_transpile(
                qc,
                chunk_size=cs,
                max_rounds=max_rounds,
                draw=False,
            )
            m_it = circuit_metrics(qc_iter)

            for met in ["total_gates", "cx_equivalent", "depth_total", "depth_2q"]:
                store[met]["initial"][cs].append(float(m_ini[met]))
                store[met]["full_reduce"][cs].append(float(m_full[met]))
                store[met]["iterative"][cs].append(float(m_it[met]))

            ini_total = max(float(m_ini["total_gates"]), 1.0)
            store["relative_gate_gain"]["initial"][cs].append(0.0)
            store["relative_gate_gain"]["full_reduce"][cs].append(
                (float(m_full["total_gates"]) - ini_total) / ini_total
            )
            store["relative_gate_gain"]["iterative"][cs].append(
                (float(m_it["total_gates"]) - ini_total) / ini_total
            )

        print(f"[{i + 1}/{n_circuits}] done (seed={seed})")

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
    plt.errorbar(xs, y_it, yerr=e_it, marker="o", linestyle="-", label="iterative local ZX (mean ± CI95)")
    plt.errorbar(xs, y_full, yerr=e_full, marker="s", linestyle="--", label="pyzx_full_reduce_qiskit (mean ± CI95)")
    plt.errorbar(xs, y_ini, yerr=e_ini, marker="^", linestyle=":", label="initial (mean ± CI95)")

    plt.xlabel("chunk_size (max local gate count)")
    plt.ylabel(metric_name)
    plt.title(f"{metric_name} vs local chunk_size")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.show()



if __name__ == "__main__":
    N_CIRCUITS = 10
    N_QUBITS = 12
    DEPTH = 120
    CHUNK_SIZES = [8, 10, 12, 14, 16]
    MAX_ROUNDS = 8
    BASE_SEED = 0

    res = benchmark_over_circuits(
        n_circuits=N_CIRCUITS,
        n_qubits=N_QUBITS,
        depth=DEPTH,
        chunk_sizes=CHUNK_SIZES,
        max_rounds=MAX_ROUNDS,
        base_seed=BASE_SEED,
    )

    plot_metric_vs_chunksize(
        res["total_gates"],
        metric_name="Total gates",
        chunk_sizes=CHUNK_SIZES,
        out_png="bench_mean_total_gates.png",
    )
    plot_metric_vs_chunksize(
        res["relative_gate_gain"],
        metric_name="Relative gate gain",
        chunk_sizes=CHUNK_SIZES,
        out_png="bench_relative_gate_gain.png",
    )
    plot_metric_vs_chunksize(
        res["cx_equivalent"],
        metric_name="CX-equivalent (2Q cost)",
        chunk_sizes=CHUNK_SIZES,
        out_png="bench_mean_cx_equivalent.png",
    )
    plot_metric_vs_chunksize(
        res["depth_total"],
        metric_name="Depth (total)",
        chunk_sizes=CHUNK_SIZES,
        out_png="bench_mean_depth_total.png",
    )
    plot_metric_vs_chunksize(
        res["depth_2q"],
        metric_name="Depth_2Q (layers with 2Q ops)",
        chunk_sizes=CHUNK_SIZES,
        out_png="bench_mean_depth_2q.png",
    )
