"""
Quantum circuit characterization script.
Analyzes 18 circuit folders, sampling 5 circuits each.
Uses only Python stdlib — no qiskit, no numpy.
"""

import os
import re
import math
import statistics

DATA_ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "data_folder"
)

SAMPLE_INDICES = [0, 200, 1000, 3000, 7000]

# Gate-name prefixes that count as gate lines
GATE_PREFIXES = ("x ", "x\t", "u(", "cx ")


def is_gate_line(line: str) -> bool:
    """Return True if the stripped line represents a gate operation."""
    s = line.strip()
    if not s:
        return False
    if s.startswith("//"):
        return False
    for kw in ("OPENQASM", "include", "qreg", "creg", "barrier", "measure"):
        if s.startswith(kw):
            return False
    # Any remaining non-comment, non-header line that ends with ';' is a gate
    return s.endswith(";")


def parse_u_angles(line: str):
    """Extract the three angle floats from a u(theta,phi,lambda) line."""
    m = re.match(r"u\(([^)]+)\)", line.strip())
    if not m:
        return []
    raw = m.group(1)
    angles = []
    for tok in raw.split(","):
        tok = tok.strip()
        # Replace 'pi' with the numeric value if present
        tok = tok.replace("pi", str(math.pi))
        try:
            angles.append(float(tok))
        except ValueError:
            pass
    return angles


def is_nonclifford(angle: float) -> bool:
    """Return True if the angle is not a multiple of π/2 (to within 1e-3)."""
    return abs(angle % (math.pi / 2)) > 1e-3


def analyze_circuit(filepath: str) -> dict:
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    n_qubits = 10  # default
    gate_count = 0
    cx_count = 0
    u_count = 0
    nonclifford_u_count = 0

    for raw in lines:
        line = raw.strip()

        # Parse qubit register
        m = re.match(r"qreg\s+\w+\[(\d+)\]", line)
        if m:
            n_qubits = int(m.group(1))
            continue

        if not is_gate_line(line):
            continue

        gate_count += 1

        if line.startswith("cx "):
            cx_count += 1
        elif line.startswith("u("):
            u_count += 1
            angles = parse_u_angles(line)
            # Count the gate as non-Clifford if ANY angle is non-Clifford
            if any(is_nonclifford(a) for a in angles):
                nonclifford_u_count += 1

    return {
        "n_qubits": n_qubits,
        "gate_count": gate_count,
        "cx_count": cx_count,
        "u_count": u_count,
        "nonclifford_u_count": nonclifford_u_count,
    }


def main():
    folders = sorted(
        d for d in os.listdir(DATA_ROOT)
        if os.path.isdir(os.path.join(DATA_ROOT, d))
    )

    col_w = [35, 13, 10, 8, 7, 18]
    header = (
        f"{'folder':<{col_w[0]}} "
        f"{'circuit_idx':>{col_w[1]}} "
        f"{'gate_count':>{col_w[2]}} "
        f"{'cx_count':>{col_w[3]}} "
        f"{'u_count':>{col_w[4]}} "
        f"{'nonclifford_u_count':>{col_w[5]}}"
    )
    sep = "-" * len(header)

    print(sep)
    print(header)
    print(sep)

    all_stats = []          # list of dicts for global stats
    folder_summaries = []   # list of (folder_name, mean_gate, mean_cx, mean_noncl)

    for folder in folders:
        qasm_dir = os.path.join(DATA_ROOT, folder, "qasm")
        if not os.path.isdir(qasm_dir):
            print(f"  [WARNING] No qasm/ dir in {folder}")
            continue

        # Build sorted numeric file list
        try:
            file_names = sorted(
                (int(f) for f in os.listdir(qasm_dir) if f.isdigit()),
            )
        except Exception as e:
            print(f"  [WARNING] Could not list {qasm_dir}: {e}")
            continue

        n_files = len(file_names)
        indices_to_use = [i for i in SAMPLE_INDICES if i < n_files]

        folder_gate_counts = []
        folder_cx_counts = []
        folder_noncl_counts = []

        for idx in indices_to_use:
            circuit_file = os.path.join(qasm_dir, str(file_names[idx]))
            try:
                stats = analyze_circuit(circuit_file)
            except Exception as e:
                print(f"  [ERROR] {folder}/{file_names[idx]}: {e}")
                continue

            print(
                f"{folder:<{col_w[0]}} "
                f"{idx:>{col_w[1]}} "
                f"{stats['gate_count']:>{col_w[2]}} "
                f"{stats['cx_count']:>{col_w[3]}} "
                f"{stats['u_count']:>{col_w[4]}} "
                f"{stats['nonclifford_u_count']:>{col_w[5]}}"
            )

            folder_gate_counts.append(stats["gate_count"])
            folder_cx_counts.append(stats["cx_count"])
            folder_noncl_counts.append(stats["nonclifford_u_count"])
            all_stats.append(stats)

        # Per-folder summary
        if folder_gate_counts:
            mean_g = sum(folder_gate_counts) / len(folder_gate_counts)
            mean_cx = sum(folder_cx_counts) / len(folder_cx_counts)
            mean_nc = sum(folder_noncl_counts) / len(folder_noncl_counts)
            folder_summaries.append((folder, mean_g, mean_cx, mean_nc))
            print(
                f"  --> mean gate={mean_g:.1f}  cx={mean_cx:.1f}  nonclifford_u={mean_nc:.1f}"
            )
        print()

    # ── Per-folder summary table ────────────────────────────────────────────
    print(sep)
    print("PER-FOLDER SUMMARY")
    print(sep)
    sum_col_w = [35, 12, 10, 16]
    print(
        f"{'folder':<{sum_col_w[0]}} "
        f"{'mean_gate':>{sum_col_w[1]}} "
        f"{'mean_cx':>{sum_col_w[2]}} "
        f"{'mean_noncl_u':>{sum_col_w[3]}}"
    )
    print(sep)
    for folder, mg, mcx, mn in folder_summaries:
        print(
            f"{folder:<{sum_col_w[0]}} "
            f"{mg:>{sum_col_w[1]}.1f} "
            f"{mcx:>{sum_col_w[2]}.1f} "
            f"{mn:>{sum_col_w[3]}.1f}"
        )

    # ── Global stats ────────────────────────────────────────────────────────
    if all_stats:
        all_gates = [s["gate_count"] for s in all_stats]
        all_cx = [s["cx_count"] for s in all_stats]
        all_noncl = [s["nonclifford_u_count"] for s in all_stats]

        print()
        print(sep)
        print("GLOBAL STATS (across all sampled circuits)")
        print(sep)
        print(f"{'metric':<22} {'min':>8} {'max':>8} {'median':>10}")
        print(sep)
        for label, vals in [
            ("gate_count", all_gates),
            ("cx_count", all_cx),
            ("nonclifford_u_count", all_noncl),
        ]:
            print(
                f"{label:<22} "
                f"{min(vals):>8} "
                f"{max(vals):>8} "
                f"{statistics.median(vals):>10.1f}"
            )
        print(sep)


if __name__ == "__main__":
    main()
