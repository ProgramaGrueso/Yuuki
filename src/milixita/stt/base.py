"""Contratos base para motores de transcripción STT en Milixita."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True, slots=True)
class TranscriptResult:
    """Resultado estructurado de transcripción en español."""

    text: str
    language: str
    confidence: float
    no_speech_prob: float
    duration_ms: int


@runtime_checkable
class STTEngine(Protocol):
    """Protocolo asíncrono para motores Speech-to-Text (`16 kHz` mono float32)."""

    async def transcribe(
        self,
        pcm_16k_f32: np.ndarray,
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
    ) -> TranscriptResult:
        """Transcribe un segmento de voz a texto en español."""
        ...


__all__ = ["STTEngine", "TranscriptResult"]
