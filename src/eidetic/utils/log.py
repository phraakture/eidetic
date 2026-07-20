"""Structured logging with structlog, timing, and request-id tracing.

Usage
-----
    from eidetic.utils.log import get_logger, Timer

    logger = get_logger("eidetic.service")
    logger.info("memory.add", conversation_id=42, msg_count=2)

    with Timer(logger, "embedding.call", model="text-embedding-3-small"):
        result = await embed(...)

Request IDs can be passed through public methods and logged automatically.
"""

from __future__ import annotations

import time
from typing import Any

import structlog

_LOG_LEVEL: str = "INFO"


def configure_logging(*, debug: bool = False) -> None:
    """Call once at startup to set up structlog processors and level."""
    global _LOG_LEVEL
    _LOG_LEVEL = "DEBUG" if debug else "INFO"

    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> Any:
    """Get a structlog logger for *name* (module-level recommended)."""
    return structlog.get_logger(name)


class Timer:
    """Context manager that logs elapsed seconds on exit.

    Safe to use inside both sync and async code — the timing logic is
    purely synchronous.

    Example
    -------
        with Timer(logger, "faiss.search", conversation_id=42):
            results = await store.search(...)
    """

    def __init__(self, logger: Any, event: str, **kwargs: Any) -> None:
        self._logger = logger
        self._event = event
        self._kwargs = kwargs
        self._start: float | None = None

    def __enter__(self) -> Timer:
        self._start = time.monotonic()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        elapsed = time.monotonic() - (self._start or time.monotonic())
        self._logger.debug(
            self._event,
            duration_ms=round(elapsed * 1000, 1),
            **self._kwargs,
        )


__all__ = ["configure_logging", "get_logger", "Timer"]
