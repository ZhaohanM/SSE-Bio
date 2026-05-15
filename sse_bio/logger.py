from __future__ import annotations

"""
Minimal logging compatibility layer.

The project prefers `loguru` when available, but falls back to the standard
library so the codebase can still import and run in lightweight environments.
"""

import logging
import sys
from pathlib import Path
from typing import Any

try:
    from loguru import logger as logger  # type: ignore
except Exception:
    class _LoggerCompat:
        def __init__(self) -> None:
            self._logger = logging.getLogger("sse_bio")
            self._logger.propagate = False
            if not self._logger.handlers:
                handler = logging.StreamHandler(sys.stderr)
                handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
                self._logger.addHandler(handler)
            self._logger.setLevel(logging.INFO)

        def remove(self) -> None:
            for handler in list(self._logger.handlers):
                self._logger.removeHandler(handler)

        def add(self, sink: Any, level: str = "INFO", format: str | None = None, **_: Any) -> None:
            if sink is sys.stderr:
                handler = logging.StreamHandler(sys.stderr)
            else:
                path = Path(str(sink))
                path.parent.mkdir(parents=True, exist_ok=True)
                handler = logging.FileHandler(path, encoding="utf-8")
            # The rest of the codebase passes Loguru-style format strings. When
            # we fall back to stdlib logging, keep a safe formatter instead of
            # crashing on the unsupported brace-based syntax.
            resolved_format = format or "%(asctime)s | %(levelname)s | %(message)s"
            if "{" in resolved_format and "}" in resolved_format:
                resolved_format = "%(asctime)s | %(levelname)s | %(name)s - %(message)s"
            formatter = logging.Formatter(resolved_format)
            handler.setFormatter(formatter)
            handler.setLevel(getattr(logging, level.upper(), logging.INFO))
            self._logger.addHandler(handler)
            self._logger.setLevel(getattr(logging, level.upper(), logging.INFO))

        def info(self, message: str, *args: Any) -> None:
            self._logger.info(message.format(*args) if args else message)

        def warning(self, message: str, *args: Any) -> None:
            self._logger.warning(message.format(*args) if args else message)

        def error(self, message: str, *args: Any) -> None:
            self._logger.error(message.format(*args) if args else message)

    logger = _LoggerCompat()
