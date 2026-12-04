"""Contratos base para clientes de modelos de lenguaje en Milixita."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMClient(Protocol):
    """Protocolo asíncrono para generación de texto por streaming desde un LLM."""

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
        temperature: float = 0.7,
        slot_id: int = 0,
    ) -> AsyncIterator[str]:
        """Emite fragmentos de texto UTF-8 en streaming abortables por `cancel_event`."""
        ...


__all__ = ["LLMClient"]
