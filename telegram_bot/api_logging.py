"""Structured logging helpers for LLM and MCP (full payloads, timing)."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

_LOG = logging.getLogger(__name__)


def now_perf() -> float:
    """Monotonic clock for durations."""
    return time.perf_counter()


def elapsed_ms(start: float) -> float:
    """Milliseconds since ``start`` (``perf_counter``)."""
    return (time.perf_counter() - start) * 1000.0


def dumps_full(obj: Any) -> str:
    """JSON for logging; falls back to ``str``."""
    try:
        return json.dumps(obj, ensure_ascii=False, default=_json_default)
    except (TypeError, ValueError) as exc:
        return f"<serialize_error {exc!r}>: {obj!r}"


def _json_default(o: Any) -> Any:
    if hasattr(o, "model_dump") and callable(o.model_dump):
        return o.model_dump()
    return str(o)


def log_block(
    logger: logging.Logger,
    title: str,
    payload: Any,
) -> None:
    """Log one titled block with full payload string."""
    logger.info("%s\n%s", title, dumps_full(payload))
