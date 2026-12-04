"""Subpaquete de transcripción Speech-to-Text en español de Milixita."""

from milixita.stt.base import STTEngine, TranscriptResult
from milixita.stt.faster_whisper_engine import (
    DummySTTEngine,
    FasterWhisperEngine,
    STT_SAMPLE_RATE,
    is_spanish_hallucination,
    preload_cuda12_libs,
)

__all__ = [
    "DummySTTEngine",
    "FasterWhisperEngine",
    "STTEngine",
    "STT_SAMPLE_RATE",
    "TranscriptResult",
    "is_spanish_hallucination",
    "preload_cuda12_libs",
]
