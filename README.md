# Quantum Algorithm Compilation and Optimization

A research prototype for topology-aware quantum circuit transpilation,
developed as a six-month *Projet scientifique collectif* (PSC) at École
polytechnique.

This project explores how decomposition, local optimization, qubit placement,
routing, ZX-calculus, and phase-polynomial synthesis can be combined to adapt
quantum circuits to constrained hardware topologies.

> **Project status:** completed in April 2026. This repository is maintained as
> an academic archive and for reproducibility; it is not intended to be a
> production-ready transpiler.

## Highlights

- Custom circuit representation with conversion to and from Qiskit
- Gate decomposition and local simplification passes
- Initial qubit placement using HAIL or distance-based simulated annealing
- SWAP-based routing with SimpleQMR, HailQMR, and NextKQMR
- ZX-calculus optimization passes built on PyZX
- Topology-aware phase-polynomial synthesis using Gray-Synth and Steiner trees
- Reproducible benchmark campaigns with a Qiskit level-3 baseline

## Report

The methodology, algorithms, and experimental results are described in the
[final project report](report/rapport_final.pdf). The report is available in
French only.

## Installation

The project requires Python 3.13 or later.

```bash
python -m venv .venv
```

Activate the virtual environment:

```bash
# Linux and macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the project and its development dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The exact dependency versions used when the project was finalized are recorded
in `requirements.txt`.

## Quick start

```python
import networkx as nx

from src.core.circuit import Circuit
from src.core.gate import CX, H
from src.core.transpiler import Transpiler

topology = nx.path_graph(3)
circuit = Circuit(3, topology)
circuit.add_op(H, 0)
circuit.add_op(CX, 0, 2)

result = Transpiler(circuit).transpile_baseline().get_circuit()
print(result.to_qiskit().count_ops())
```

This example builds a three-qubit circuit and transpiles it for a linear
topology. The `transpile_mapped`, `transpile_topo_aware`,
`transpile_combined`, and `transpile_auto` methods expose the other project
pipelines.

## Tests

Run the complete test suite from the repository root:

```bash
python -m pytest
```

The tests in `tests/test_passes_on_circuits.py` are parameterized over seven
representative circuits. Pytest's `-k` option can select a pass, a circuit, or
their intersection:

```bash
python -m pytest -k cx
python -m pytest -k fusion
python -m pytest -k "fusion and cx"
python -m pytest tests/test_zx_passes.py
```

## Benchmarks

Two main benchmark campaigns are provided:

```bash
# Compare qubit placement and routing strategies
python -m benchmarks.bench_mapping_routing --test
python -m benchmarks.bench_mapping_routing --workers 8

# Compare complete pipelines against Qiskit optimization level 3
python -m benchmarks.bench_pipelines
python -m benchmarks.bench_pipelines --mode ablation
python -m benchmarks.bench_pipelines --qasm resource/QASMBench/small
```

Both commands support `--test`, `--workers N`, `--timeout S`, and
`--verify`. Verification checks topology compliance and unitary equivalence;
because its cost grows exponentially, it should only be enabled for small
circuits.

Each run writes the following files to
`results/<campaign>_<timestamp>/`:

| File | Contents |
| --- | --- |
| `raw.csv` | Detailed measurements for each method and circuit |
| `summary.csv` | Aggregated metrics and relative differences by method |
| `run.json` | Run metadata and execution statuses |

The built-in random corpora use fixed seeds. Additional OpenQASM circuits can
be supplied with `--qasm`; the external corpus used during the project comes
from [QASMBench](https://github.com/pnnl/QASMBench).

## Repository structure

```text
src/core/       Circuit representation and transpilation pipelines
src/remapping/  Initial qubit placement and routing
src/synthesis/  Topology-aware phase-polynomial synthesis
src/ZX/         ZX-calculus optimization passes
src/utils/      Data structures, metrics, and exceptions
tests/          Automated pytest test suite
benchmarks/     Benchmark framework and campaigns
resource/       Topologies, gate sets, and input circuits
report/         Final project report
```

## Project team

- Théophile Faure
- Léo Yomtov
- Florian Crahès
- Axel Hovasse

Supervised by Thomas Ayral, with support from Titouan Carette on ZX-calculus.
