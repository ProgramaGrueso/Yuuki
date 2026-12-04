"""Contratos base y utilidades PCM para motores TTS en Milixita."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

import numpy as np


TTS_SAMPLE_RATE: int = 24000
TTS_CHANNELS: int = 1
TTS_PACKET_SAMPLES: int = 960  # 40 ms @ 24 kHz
TTS_PACKET_BYTES: int = TTS_PACKET_SAMPLES * 2  # PCM_S16LE mono


def float32_to_pcm_s16le_packets(
    audio_f32: np.ndarray,
    *,
    packet_samples: int = TTS_PACKET_SAMPLES,
    pad_last: bool = True,
) -> list[bytes]:
    """Convierte audio `float32` mono [-1, 1] en paquetes `PCM_S16LE` de 960 muestras."""
    arr = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return []

    clipped = np.clip(arr, -1.0, 1.0)
    pcm_i16 = np.round(clipped * 32767.0).astype("<i2")

    packets: list[bytes] = []
    total = pcm_i16.shape[0]
    for start in range(0, total, packet_samples):
        chunk = pcm_i16[start : start + packet_samples]
        if pad_last and chunk.shape[0] < packet_samples:
            padded = np.zeros((packet_samples,), dtype="<i2")
            padded[: chunk.shape[0]] = chunk
            chunk = padded
        packets.append(chunk.tobytes())
    return packets


@runtime_checkable
class TTSEngine(Protocol):
    """Protocolo para motores TTS multi-estilo con identidad vocal constante."""

    def preload_voice_identity(self, identity_id: str) -> None:
        """Precarga los prompts/referencias de identidad vocal en memoria."""
        ...

    def synthesize_clause(
        self,
        text_es: str,
        style_id: str,
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[bytes]:
        """Sintetiza una cláusula en español emitiendo paquetes `PCM_S16LE` @ 24 kHz mono."""
        ...


__all__ = [
    "TTS_CHANNELS",
    "TTS_PACKET_BYTES",
    "TTS_PACKET_SAMPLES",
    "TTS_SAMPLE_RATE",
    "TTSEngine",
    "float32_to_pcm_s16le_packets",
]
