"""DEPRECIE — conserve pour compatibilite des scripts existants.

`metrics.py` et `metrics_v2.py` ont fusionne : tout vit desormais dans
`src.utils.metrics`. Ce module ne fait que re-exporter. Nouveaux appels :
`from src.utils.metrics import ...`.
"""
from src.utils.metrics import (  # noqa: F401
    METRICS,
    METRICS_BY_CODE,
    count_2,
    count_gates,
    count_swaps,
    depth,
    evaluate_all,
    runtime,
)
