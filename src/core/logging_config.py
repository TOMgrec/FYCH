"""logging_config.py — configuration de base du logging pour le projet."""
import logging


def configure_logging(level: int = logging.INFO) -> None:
    """Configure le logger racine avec un format standard.

    À appeler depuis le point d'entrée principal (ex: scripts/benchmark_*.py).
    Les modules src/ utilisent logging.getLogger(__name__) sans configurer
    eux-mêmes le handler — c'est ce module qui fixe le format global.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
