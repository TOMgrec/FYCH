"""ZX optimization pass v1.1 — no equivalence verification.

Thin wrapper around ``pass_zx_core``.  All shared logic lives there (P11 refactor).
"""
from __future__ import annotations

# Re-export everything that consumers of this module expect
from src.ZX.pass_zx_core import (  # noqa: F401 – public re-exports
    QISKIT_BASIS,
    DEFAULT_POST_CONFIG,
    DEFAULT_PRE_CONFIG,
    ZXWindowConfig,
    WindowCandidate,
    ZXGlobalPassBase,
    ZXSimplifyConfig,
    DEFAULT_SIMPLIFY_CONFIG,
    CompilationReport,
    PassRecord,
    accept_gatecount_first,
    circuit_to_qiskit_base,
    optimize_local_block_zx_pre,
    pyzx_circuit_to_qiskit,
    qiskit_circuit_metrics,
    qiskit_to_project_circuit,
    qiskit_to_pyzx_circuit,
    select_best_windows,
)


class ZXGlobalPass(ZXGlobalPassBase):
    """ZX pre-routing pass v1.1 (no equivalence check).

    v1.1 keeps the stable v1 design and only adds three low-risk improvements:
    - more pre-routing windows (``max_windows=8``),
    - slightly better scoring via repeated 2Q pairs,
    - slightly more permissive acceptance when total gate count is unchanged but
      2Q pressure drops by at least 2 gates.
    """
    pass
