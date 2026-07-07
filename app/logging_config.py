"""Centralized logging configuration.

Emits single-line, timestamped log records suitable for aggregation by a log
shipper. Configuration is idempotent so repeated calls (for example across test
runs) do not stack duplicate handlers.
"""

from __future__ import annotations

import logging

_LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
_configured = False


def configure_logging(level: str = "INFO") -> None:
    """Configure the root logger once for the whole process."""
    global _configured
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    if _configured:
        logging.getLogger().setLevel(numeric_level)
        return
    logging.basicConfig(level=numeric_level, format=_LOG_FORMAT)
    _configured = True
