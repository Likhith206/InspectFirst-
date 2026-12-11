"""Centralized logging configuration for InspectFirst."""

from __future__ import annotations

import logging
import os
import sys


class _SecretRedactingFilter(logging.Filter):
    """Redact sensitive tokens such as SOCRATA_APP_TOKEN if accidentally formatted."""

    def filter(self, record: logging.LogRecord) -> bool:
        token = os.environ.get("SOCRATA_APP_TOKEN", "")
        if token and len(token) > 3:
            message = record.getMessage()
            if token in message:
                record.msg = message.replace(token, "***REDACTED***")
                record.args = ()
        return True


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure root logging with consistent formatting and secret redaction."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    if not any(getattr(h, "_inspectfirst_handler", False) for h in root_logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler._inspectfirst_handler = True  # type: ignore[attr-defined]
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%SZ",
        )
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)

    for handler in root_logger.handlers:
        if not any(isinstance(f, _SecretRedactingFilter) for f in handler.filters):
            handler.addFilter(_SecretRedactingFilter())

    return logging.getLogger("inspectfirst")


def get_logger(name: str) -> logging.Logger:
    """Return a module logger configured under the inspectfirst hierarchy."""
    setup_logging()
    return logging.getLogger(name)
