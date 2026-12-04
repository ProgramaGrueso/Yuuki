"""Configuración de logging estructurado con correlación (`turn_id`, `epoch`)."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from typing import Any, TextIO


_turn_id_var: ContextVar[int | None] = ContextVar("milixita_turn_id", default=None)
_epoch_var: ContextVar[int | None] = ContextVar("milixita_epoch", default=None)
_component_var: ContextVar[str | None] = ContextVar("milixita_component", default=None)


def get_log_context() -> dict[str, int | str | None]:
    """Obtiene el contexto actual de correlación de turno/epoch."""
    return {
        "turn_id": _turn_id_var.get(),
        "epoch": _epoch_var.get(),
        "component": _component_var.get(),
    }


def set_log_context(
    *,
    turn_id: int | None = None,
    epoch: int | None = None,
    component: str | None = None,
) -> tuple[Token[int | None] | None, Token[int | None] | None, Token[str | None] | None]:
    """Fija variables de contexto para correlación de logs y devuelve sus tokens."""
    t_turn = _turn_id_var.set(turn_id) if turn_id is not None else None
    t_epoch = _epoch_var.set(epoch) if epoch is not None else None
    t_comp = _component_var.set(component) if component is not None else None
    return (t_turn, t_epoch, t_comp)


def clear_log_context() -> None:
    """Limpia el contexto activo de correlación de turno/epoch."""
    _turn_id_var.set(None)
    _epoch_var.set(None)
    _component_var.set(None)


@contextmanager
def bind_turn_context(
    *,
    turn_id: int | None = None,
    epoch: int | None = None,
    component: str | None = None,
) -> Iterator[None]:
    """Context manager que asocia temporalmente `(turn_id, epoch, component)` al hilo/tarea."""
    tokens = (
        _turn_id_var.set(turn_id) if turn_id is not None else None,
        _epoch_var.set(epoch) if epoch is not None else None,
        _component_var.set(component) if component is not None else None,
    )
    try:
        yield
    finally:
        if tokens[2] is not None:
            _component_var.reset(tokens[2])
        if tokens[1] is not None:
            _epoch_var.reset(tokens[1])
        if tokens[0] is not None:
            _turn_id_var.reset(tokens[0])


class ContextFilter(logging.Filter):
    """Inyecta `turn_id`, `epoch` y `component` sin fallar si no hay turno activo."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "turn_id") or getattr(record, "turn_id") is None:
            record.turn_id = _turn_id_var.get()
        if not hasattr(record, "epoch") or getattr(record, "epoch") is None:
            record.epoch = _epoch_var.get()
        if not hasattr(record, "component") or getattr(record, "component") is None:
            record.component = _component_var.get()

        record.turn_id_str = "-" if record.turn_id is None else str(record.turn_id)
        record.epoch_str = "-" if record.epoch is None else str(record.epoch)
        return True


class ContextAdapter(logging.LoggerAdapter[logging.Logger]):
    """Adaptador de logger que propaga metadatos `turn_id` y `epoch` por defecto."""

    def process(
        self,
        msg: Any,
        kwargs: MutableMapping[str, Any],
    ) -> tuple[Any, MutableMapping[str, Any]]:
        merged_extra: dict[str, Any] = dict(self.extra or {})
        incoming_extra = kwargs.get("extra")
        if isinstance(incoming_extra, dict):
            merged_extra.update(incoming_extra)

        merged_extra.setdefault("turn_id", _turn_id_var.get())
        merged_extra.setdefault("epoch", _epoch_var.get())
        merged_extra.setdefault("component", _component_var.get())
        kwargs["extra"] = merged_extra
        return msg, kwargs


class StructuredLineFormatter(logging.Formatter):
    """Formateador legible y estructurado seguro ante ausencia de `turn_id`/`epoch`."""

    def format(self, record: logging.LogRecord) -> str:
        turn_id = getattr(record, "turn_id", _turn_id_var.get())
        epoch = getattr(record, "epoch", _epoch_var.get())
        turn_str = "-" if turn_id is None else str(turn_id)
        epoch_str = "-" if epoch is None else str(epoch)
        ts = datetime.fromtimestamp(record.created, tz=UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        message = record.getMessage()
        base = f"{ts} | {record.levelname:<8} | {record.name} | epoch={epoch_str} turn={turn_str} | {message}"
        if record.exc_info:
            base = f"{base}\n{self.formatException(record.exc_info)}"
        return base


class JsonLineFormatter(logging.Formatter):
    """Formateador JSON por línea para ingesta estructurada."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "epoch": getattr(record, "epoch", _epoch_var.get()),
            "turn_id": getattr(record, "turn_id", _turn_id_var.get()),
            "component": getattr(record, "component", _component_var.get()),
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _resolve_level(level: str | int) -> int:
    if isinstance(level, int):
        return level
    normalized = level.strip().upper()
    resolved = logging.getLevelName(normalized)
    if isinstance(resolved, int):
        return resolved
    raise ValueError(f"Nivel de logging inválido: {level!r}")


def configure_logging(
    level: str | int = "INFO",
    *,
    json_output: bool = False,
    stream: TextIO | None = None,
) -> logging.Logger:
    """Configura el logger raíz de `milixita` con correlación `(turn_id, epoch)`."""
    numeric_level = _resolve_level(level)
    logger = logging.getLogger("milixita")
    logger.setLevel(numeric_level)
    logger.handlers.clear()
    logger.filters.clear()

    context_filter = ContextFilter()
    logger.addFilter(context_filter)

    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setLevel(numeric_level)
    handler.addFilter(context_filter)
    handler.setFormatter(JsonLineFormatter() if json_output else StructuredLineFormatter())
    logger.addHandler(handler)
    return logger


def get_logger(name: str, **extra: Any) -> ContextAdapter:
    """Devuelve un `ContextAdapter` bajo el espacio de nombres `milixita`."""
    full_name = name if name.startswith("milixita") else f"milixita.{name}"
    return ContextAdapter(logging.getLogger(full_name), extra)


__all__ = [
    "ContextAdapter",
    "ContextFilter",
    "JsonLineFormatter",
    "StructuredLineFormatter",
    "bind_turn_context",
    "clear_log_context",
    "configure_logging",
    "get_log_context",
    "get_logger",
    "set_log_context",
]
