from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataclasses import dataclass
from statistics import mean, pstdev
from typing import Dict, List

import matplotlib.pyplot as plt
import networkx as nx
from qiskit import QuantumCircuit

from src.utils.metrics_v2 import count_2, count_gates, count_swaps, depth
from src.core.transpiler_avec_zx import Transpiler
from src.core.circuit import Circuit
from src.core.topology import set_nighthawk
from src.ZX.pass_zx_v4_debug_patched import ZXGlobalPass as BaseZXGlobalPass


PIPELINES = {
    "baseline": lambda tr, zx_pass: tr.transpile_baseline(),
    "zx_pre": lambda tr, zx_pass: tr.transpile_zx_pre(zx_pass),
    "zx_pre_post": lambda tr, zx_pass: tr.transpile_zx_pre_post(zx_pass),
    "zx_global_naive": lambda tr, zx_pass: tr.transpile_zx_global_naive(zx_pass),
}


@dataclass(frozen=True)
class BenchConfig:
    n_circuits: int = 12
    n_qubits: int = 8
    depth: int = 60
    base_seed: int = 0
    debug_zx: bool = True
    pre_rounds: int = 1
    post_rounds: int = 1
    strict_no_block_assertions: bool = True


class ZXGlobalPass(BaseZXGlobalPass):
    """
    Instrumented wrapper around pass_zx_v4_debug.ZXGlobalPass
    to expose exact benchmark-state information.

    This is aligned with the actual v4_debug implementation, which does NOT
    expose any last_* attributes by default.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.last_pre_selected_blocks: int | None = None
        self.last_post_selected_blocks: int | None = None
        self.last_pre_no_blocks: bool | None = None
        self.last_post_no_blocks: bool | None = None
        self.last_global_naive_rejected: bool | None = None

    def _select_interaction_blocks(self, qc: QuantumCircuit, **kwargs):
        blocks = super()._select_interaction_blocks(qc, **kwargs)
        stage = kwargs.get("stage_name", None)
        # fallback: infer by current caller via kwargs passed from wrapper below
        if stage == "pre":
            self.last_pre_selected_blocks = len(blocks)
            self.last_pre_no_blocks = len(blocks) == 0
        elif stage == "post":
            self.last_post_selected_blocks = len(blocks)
            self.last_post_no_blocks = len(blocks) == 0
        return blocks

    def _optimize_qiskit_by_interaction_blocks(
        self,
        qc: QuantumCircuit,
        *,
        rounds: int,
        min_qubits: int,
        max_qubits: int,
        min_instr: int,
        max_instr: int,
        max_blocks: int,
        topo,
        stage: str,
    ) -> QuantumCircuit:
        current = self._cleanup_qiskit(qc)

        if stage == "pre":
            self.last_pre_selected_blocks = 0
            self.last_pre_no_blocks = True
        elif stage == "post":
            self.last_post_selected_blocks = 0
            self.last_post_no_blocks = True

        for round_idx in range(rounds):
            self._log(f"{stage} round {round_idx}: current metrics={self._circuit_metrics(current)}")

            blocks = super()._select_interaction_blocks(
                current,
                min_qubits=min_qubits,
                max_qubits=max_qubits,
                min_instr=min_instr,
                max_instr=max_instr,
                max_blocks=max_blocks,
            )

            if stage == "pre":
                self.last_pre_selected_blocks = len(blocks)
                self.last_pre_no_blocks = len(blocks) == 0
            elif stage == "post":
                self.last_post_selected_blocks = len(blocks)
                self.last_post_no_blocks = len(blocks) == 0

            if not blocks:
                self._log(f"{stage} round {round_idx}: no blocks")
                break

            before = self._circuit_metrics(current)
            rebuilt = self._rebuild_with_blocks(current, blocks)
            rebuilt = self._cleanup_qiskit(rebuilt)
            after = self._circuit_metrics(rebuilt)
            self._log(f"{stage} round {round_idx}: rebuilt metrics={after}")

            if topo is not None and not self._topology_ok(rebuilt, topo):
                self._log(f"{stage} round {round_idx}: TOPOLOGY FAILURE; rejecting round")
                break

            if current.num_qubits <= self.semantic_check_qubits and not self._safe_equiv(current, rebuilt, f"{stage}-round-{round_idx}"):
                self._log(f"{stage} round {round_idx}: GLOBAL SEMANTIC FAILURE; rejecting round")
                break

            if not self._better_metrics(before, after):
                self._log(f"{stage} round {round_idx}: no metric gain")
                break

            current = rebuilt

        return current

    def optimize_global_naive(self, circuit: Circuit) -> Circuit:
        self.last_global_naive_rejected = None
        qc = circuit.to_qiskit()
        try:
            pyzx_circ = self._qiskit_to_pyzx(qc)
            g = pyzx_circ.to_graph()
            import pyzx as zx
            zx.simplify.full_reduce(g)
            try:
                out = zx.extract.extract_circuit(g)
            except Exception:
                from pyzx.extract import extract_circuit
                out = extract_circuit(g)
            qc_out = self._pyzx_to_qiskit(out)
            qc_out = self._cleanup_qiskit(qc_out)
            if not self._topology_ok(qc_out, circuit.topo):
                self._log("global_naive violates topology; rejecting")
                self.last_global_naive_rejected = True
                return Circuit.from_qiskit(qc, circuit.topo)
            if not self._safe_equiv(qc, qc_out, "global_naive"):
                self._log("global_naive changes semantics; rejecting")
                self.last_global_naive_rejected = True
                return Circuit.from_qiskit(qc, circuit.topo)
            self.last_global_naive_rejected = False
            return Circuit.from_qiskit(qc_out, circuit.topo)
        except Exception as exc:
            self._log(f"global_naive exception: {exc!r}")
            self.last_global_naive_rejected = True
            return Circuit.from_qiskit(qc, circuit.topo)


def _induced_path_friendly_topology(n_qubits: int) -> nx.Graph:
    topo = set_nighthawk() if n_qubits <= 120 else nx.grid_2d_graph(10, 12)
    nodes = list(sorted(topo.nodes()))[:n_qubits]
    return nx.convert_node_labels_to_integers(topo.subgraph(nodes).copy())


def make_random_phase_rich_qiskit_circuit(n_qubits: int, depth_value: int, seed: int) -> QuantumCircuit:
    import math
    import random

    rng = random.Random(seed)
    qc = QuantumCircuit(n_qubits)
    oneq_clifford = [qc.h, qc.x, qc.sx]

    for _ in range(depth_value):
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


def make_fresh_zx_pass(config: BenchConfig) -> ZXGlobalPass:
    return ZXGlobalPass(
        quiet=not config.debug_zx,
        debug=config.debug_zx,
        pre_rounds=config.pre_rounds,
        post_rounds=config.post_rounds,
    )


def run_pipeline(circuit: Circuit, pipeline: str, zx_pass: ZXGlobalPass) -> Circuit:
    transpiler = Transpiler(circuit)
    runner = PIPELINES[pipeline]
    return runner(transpiler, zx_pass).get_circuit()


def _metric_tuple(qc: QuantumCircuit) -> tuple[float, float, float, float]:
    m = circuit_metrics_qiskit(qc)
    return (
        m["total_gates"],
        m["two_qubit_gates"],
        m["depth"],
        m["swap_count"],
    )


def _assert_no_block_consistency(
    *,
    pipeline: str,
    baseline_qc: QuantumCircuit,
    out_qc: QuantumCircuit,
    zx_pass: ZXGlobalPass,
    strict: bool,
) -> None:
    baseline_metrics = _metric_tuple(baseline_qc)
    out_metrics = _metric_tuple(out_qc)

    if pipeline == "zx_pre":
        if zx_pass.last_pre_no_blocks is True:
            msg = (
                f"[NO-BLOCK CONSISTENCY FAILURE] pipeline={pipeline} "
                f"declared no pre blocks but metrics changed: "
                f"baseline={baseline_metrics}, out={out_metrics}"
            )
            if strict:
                assert out_metrics == baseline_metrics, msg
            elif out_metrics != baseline_metrics:
                print(msg)

    elif pipeline == "zx_pre_post":
        if zx_pass.last_pre_no_blocks is True and zx_pass.last_post_no_blocks is True:
            msg = (
                f"[NO-BLOCK CONSISTENCY FAILURE] pipeline={pipeline} "
                f"declared no pre/post blocks but metrics changed: "
                f"baseline={baseline_metrics}, out={out_metrics}"
            )
            if strict:
                assert out_metrics == baseline_metrics, msg
            elif out_metrics != baseline_metrics:
                print(msg)

    elif pipeline == "zx_global_naive":
        if zx_pass.last_global_naive_rejected is True:
            msg = (
                f"[NO-BLOCK CONSISTENCY FAILURE] pipeline={pipeline} "
                f"declared global naive rejection but metrics changed: "
                f"baseline={baseline_metrics}, out={out_metrics}"
            )
            if strict:
                assert out_metrics == baseline_metrics, msg
            elif out_metrics != baseline_metrics:
                print(msg)


def benchmark_pipelines(config: BenchConfig) -> dict[str, dict[str, float]]:
    topo = _induced_path_friendly_topology(config.n_qubits)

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
        qc = make_random_phase_rich_qiskit_circuit(config.n_qubits, config.depth, seed)

        outputs: dict[str, QuantumCircuit] = {}
        debug_info: dict[str, dict[str, object]] = {}

        baseline_circ = Circuit.from_qiskit(qc, topo)
        baseline_out = run_pipeline(baseline_circ, "baseline", make_fresh_zx_pass(config))
        outputs["baseline"] = baseline_out.to_qiskit()

        for pipeline in PIPELINES:
            if pipeline == "baseline":
                continue

            circ = Circuit.from_qiskit(qc, topo)
            zx_pass = make_fresh_zx_pass(config)
            out_circ = run_pipeline(circ, pipeline, zx_pass)
            out_qc = out_circ.to_qiskit()
            outputs[pipeline] = out_qc

            debug_info[pipeline] = {
                "last_pre_selected_blocks": zx_pass.last_pre_selected_blocks,
                "last_post_selected_blocks": zx_pass.last_post_selected_blocks,
                "last_pre_no_blocks": zx_pass.last_pre_no_blocks,
                "last_post_no_blocks": zx_pass.last_post_no_blocks,
                "last_global_naive_rejected": zx_pass.last_global_naive_rejected,
            }

            _assert_no_block_consistency(
                pipeline=pipeline,
                baseline_qc=outputs["baseline"],
                out_qc=out_qc,
                zx_pass=zx_pass,
                strict=config.strict_no_block_assertions,
            )

        baseline_gates = count_gates(outputs["baseline"])

        for pipeline, out_qc in outputs.items():
            metrics = circuit_metrics_qiskit(out_qc)
            for key in ("total_gates", "two_qubit_gates", "depth", "swap_count"):
                raw[pipeline][key].append(metrics[key])
            raw[pipeline]["relative_gate_gain_vs_baseline"].append(
                (metrics["total_gates"] - baseline_gates) / max(1.0, baseline_gates)
            )

        print(f"[{i+1}/{config.n_circuits}] done (seed={seed})")
        if config.debug_zx:
            for pipeline, info in debug_info.items():
                print(f"  [debug {pipeline}] {info}")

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
        n_qubits=8,
        depth=60,
        base_seed=0,
        debug_zx=True,
        pre_rounds=1,
        post_rounds=1,
        strict_no_block_assertions=True,
    )

    results = benchmark_pipelines(cfg)

    for pipeline, stats in results.items():
        print(f"\n== {pipeline} ==")
        print(
            "total_gates={:.2f}±{:.2f}, "
            "2q={:.2f}±{:.2f}, "
            "depth={:.2f}±{:.2f}, "
            "swaps={:.2f}±{:.2f}, "
            "rel_gain={:.3f}±{:.3f}".format(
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