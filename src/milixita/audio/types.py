"""Tipos fundamentales de audio y decisiones VAD para el pipeline en tiempo real."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np


@dataclass(frozen=True, slots=True)
class AudioFrame:
    """Trama PCM mono `s16le` etiquetada con `(turn_id, epoch, seq)`."""

    pcm_s16le: bytes
    sample_rate: int = 16000
    turn_id: int = 0
    epoch: int = 0
    seq: int = 0

    def __post_init__(self) -> None:
        if len(self.pcm_s16le) % 2 != 0:
            raise ValueError(
                f"pcm_s16le debe tener longitud par (múltiplo de 2 bytes), recibido {len(self.pcm_s16le)}"
            )
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate debe ser positivo, recibido {self.sample_rate}")

    @property
    def num_samples(self) -> int:
        """Cantidad de muestras mono de 16 bits en la trama."""
        return len(self.pcm_s16le) // 2

    @property
    def duration_ms(self) -> float:
        """Duración exacta de la trama en milisegundos."""
        return (self.num_samples * 1000.0) / float(self.sample_rate)

    def to_float32(self) -> np.ndarray:
        """Convierte `pcm_s16le` a vector `float32` normalizado en `[-1.0, 1.0]`."""
        if not self.pcm_s16le:
            return np.empty(0, dtype=np.float32)
        samples = np.frombuffer(self.pcm_s16le, dtype="<i2")
        return (samples.astype(np.float32)) / 32768.0


@dataclass(frozen=True, slots=True)
class VADDecision:
    """Resultado de análisis VAD + guardia acústica para una trama de `32 ms`."""

    prob: float
    rms: float
    rms_db: float
    peak_db: float
    is_speech: bool
    barge_in_confirmed: bool = False


@dataclass(frozen=True, slots=True)
class EchoMetrics:
    """Métricas instantáneas del guardia de fuga acústica y holdoff."""

    noise_floor_rms: float
    tts_rms_window: float
    residual_echo_ratio: float
    holdoff_active: bool


@dataclass(frozen=True, slots=True)
class AudioTurnBuffer:
    """Segmento sellado de voz del usuario listo para transcripción STT."""

    turn_id: int
    epoch: int
    sample_rate: int
    pcm_s16le: bytes
    duration_ms: int
    speech_ms: int
    pre_roll_ms: int = 0

    def __post_init__(self) -> None:
        if len(self.pcm_s16le) % 2 != 0:
            raise ValueError(
                f"pcm_s16le debe tener longitud par, recibido {len(self.pcm_s16le)}"
            )
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate debe ser positivo, recibido {self.sample_rate}")

    @property
    def num_samples(self) -> int:
        """Total de muestras mono s16le contenidas en el turno sellado."""
        return len(self.pcm_s16le) // 2

    def to_float32(self) -> np.ndarray:
        """Convierte todo el audio del turno a `float32` normalizado `[-1.0, 1.0]`."""
        if not self.pcm_s16le:
            return np.empty(0, dtype=np.float32)
        samples = np.frombuffer(self.pcm_s16le, dtype="<i2")
        return np.ascontiguousarray(samples.astype(np.float32) / 32768.0)


class VADEventType(StrEnum):
    """Tipos de eventos estructurados emitidos por `VoiceActivityPipeline`."""

    SPEECH_START = "speech_start"
    SPEECH_CHUNK = "speech_chunk"
    SPEECH_END = "speech_end"
    BARGE_IN_CONFIRMED = "barge_in_confirmed"


@dataclass(frozen=True, slots=True)
class VADEvent:
    """Evento emitido por `VoiceActivityPipeline` al detectar transiciones de habla."""

    event_type: VADEventType
    frame: AudioFrame
    decision: VADDecision
    echo_metrics: EchoMetrics
    pre_roll_frames: tuple[AudioFrame, ...] = ()
    pre_roll_pcm: bytes = b""
    turn_buffer: AudioTurnBuffer | None = None


__all__ = [
    "AudioFrame",
    "AudioTurnBuffer",
    "EchoMetrics",
    "VADDecision",
    "VADEvent",
    "VADEventType",
]
