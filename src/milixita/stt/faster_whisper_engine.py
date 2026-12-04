"""Motor STT `faster-whisper` forzado a español con filtro de alucinaciones y `DummySTTEngine`."""

from __future__ import annotations

import asyncio
import ctypes
import math
import os
import re
import site
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from milixita.config import MilixitaSettings
from milixita.logging_setup import get_logger
from milixita.stt.base import TranscriptResult


logger = get_logger("stt.faster_whisper")

STT_SAMPLE_RATE: int = 16000

_CUDA12_RELATIVE_LIBS: tuple[str, ...] = (
    "nvidia/cublas/lib/libcublasLt.so.12",
    "nvidia/cublas/lib/libcublas.so.12",
    "nvidia/cudnn/lib/libcudnn_ops.so.9",
    "nvidia/cudnn/lib/libcudnn_cnn.so.9",
    "nvidia/cudnn/lib/libcudnn.so.9",
)

_HALLUCINATION_EXACT: frozenset[str] = frozenset(
    {
        "musica",
        "silencio",
        "aplausos",
        "risas",
        "suscribete",
        "dale like",
        "gracias",
        "muchas gracias",
        "gracias por ver",
        "gracias por ver el video",
        "gracias por ver este video",
        "gracias por su atencion",
        "subtitulos por la comunidad de amara org",
        "subtitulos realizados por la comunidad de amara org",
        "amara org",
        "fin",
        "continuara",
        "de",
        "y",
    }
)

_HALLUCINATION_PREFIXES: tuple[str, ...] = (
    "subtitulos realizados por",
    "subtitulos por",
    "subtitulado por",
    "transcripcion realizada por",
    "gracias por ver",
    "gracias por suscribirte",
    "suscribete al canal",
    "no olvides suscribirte",
    "dale like y suscribete",
    "activa la campanita",
    "realizado por la comunidad de amara",
)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

_PRELOADED_LIBS_CACHE: list[str] | None = None


def preload_cuda12_libs() -> list[str]:
    """Precarga librerías CUDA 12 (`cublas`/`cudnn`) con `RTLD_GLOBAL` para `ctranslate2`."""
    global _PRELOADED_LIBS_CACHE
    if _PRELOADED_LIBS_CACHE is not None:
        return list(_PRELOADED_LIBS_CACHE)

    loaded: list[str] = []
    search_roots: list[str] = []
    try:
        search_roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if isinstance(user_site, str):
            search_roots.append(user_site)
    except Exception:
        pass

    seen_paths: set[str] = set()
    for root in search_roots:
        if not root:
            continue
        for rel in _CUDA12_RELATIVE_LIBS:
            full_path = os.path.join(root, rel)
            if full_path in seen_paths or not os.path.exists(full_path):
                continue
            seen_paths.add(full_path)
            try:
                ctypes.CDLL(full_path, mode=ctypes.RTLD_GLOBAL)
                loaded.append(full_path)
            except OSError as exc:
                logger.warning("No se pudo precargar librería CUDA %s: %s", full_path, exc)

    _PRELOADED_LIBS_CACHE = loaded
    return list(loaded)


def _strip_accents_and_punct(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text.casefold())
    ascii_ish = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    cleaned = _NON_ALNUM_RE.sub(" ", ascii_ish)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def is_spanish_hallucination(
    text: str,
    *,
    no_speech_prob: float = 0.0,
    avg_logprob: float = 0.0,
) -> bool:
    """Detecta alucinaciones típicas de Whisper sobre silencio o ruido en español."""
    if not text or not text.strip():
        return True

    norm = _strip_accents_and_punct(text)
    if not norm:
        return True

    if norm in _HALLUCINATION_EXACT:
        return True

    for prefix in _HALLUCINATION_PREFIXES:
        if norm.startswith(prefix):
            return True

    if "amara org" in norm or "subtitul" in norm and "comunidad" in norm:
        return True

    # Silencio probable con baja probabilidad logarítmica media
    if no_speech_prob >= 0.85 and (avg_logprob < -1.1 or len(norm.split()) <= 3):
        return True

    return False


def _normalize_pcm_16k_f32(pcm: np.ndarray) -> np.ndarray:
    arr = np.asarray(pcm)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / 32768.0
    else:
        arr = arr.astype(np.float32, copy=False)
    return np.ascontiguousarray(arr, dtype=np.float32)


class FasterWhisperEngine:
    """Motor STT en español puro sobre `faster-whisper` con carga perezosa (lazy)."""

    def __init__(
        self,
        model_id: str | None = None,
        *,
        settings: MilixitaSettings | None = None,
        device: str | None = None,
        compute_type: str | None = None,
        cpu_threads: int = 6,
        beam_size: int = 1,
        local_files_only: bool = True,
        vad_filter: bool = False,
    ) -> None:
        resolved = settings or MilixitaSettings()
        self.model_id = model_id or resolved.stt_model_id
        self.device = device or resolved.stt_device
        if compute_type is not None:
            self.compute_type = compute_type
        elif self.device == "cpu":
            self.compute_type = "int8"
        else:
            self.compute_type = resolved.stt_compute_type
        self.cpu_threads = cpu_threads
        self.beam_size = beam_size
        self.local_files_only = local_files_only
        self.vad_filter = vad_filter
        self._model: Any = None

    @property
    def is_loaded(self) -> bool:
        """Indica si el modelo `WhisperModel` ya fue inicializado en memoria."""
        return self._model is not None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model

        if self.device.startswith("cuda"):
            preload_cuda12_libs()

        from faster_whisper import WhisperModel

        kwargs: dict[str, Any] = {
            "device": self.device,
            "compute_type": self.compute_type,
            "local_files_only": self.local_files_only,
        }
        if self.device == "cpu":
            kwargs["cpu_threads"] = self.cpu_threads

        logger.info(
            "Cargando faster-whisper model=%s device=%s compute_type=%s",
            self.model_id,
            self.device,
            self.compute_type,
        )
        self._model = WhisperModel(self.model_id, **kwargs)
        return self._model

    def _transcribe_sync(self, audio_f32: np.ndarray) -> TranscriptResult:
        duration_ms = int(round((audio_f32.shape[0] / float(STT_SAMPLE_RATE)) * 1000.0))
        if audio_f32.size == 0:
            return TranscriptResult(
                text="",
                language="es",
                confidence=0.0,
                no_speech_prob=1.0,
                duration_ms=0,
            )

        model = self._ensure_model()
        segments_iter, _info = model.transcribe(
            audio_f32,
            language="es",
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
        )

        texts: list[str] = []
        avg_logprobs: list[float] = []
        no_speech_probs: list[float] = []

        for seg in segments_iter:
            seg_text = (seg.text or "").strip()
            seg_no_speech = float(getattr(seg, "no_speech_prob", 0.0))
            seg_logprob = float(getattr(seg, "avg_logprob", -0.25))
            if not seg_text:
                continue
            if is_spanish_hallucination(
                seg_text,
                no_speech_prob=seg_no_speech,
                avg_logprob=seg_logprob,
            ):
                continue
            texts.append(seg_text)
            avg_logprobs.append(seg_logprob)
            no_speech_probs.append(seg_no_speech)

        joined = " ".join(texts).strip()
        if not joined or is_spanish_hallucination(joined):
            mean_no_speech = float(np.mean(no_speech_probs)) if no_speech_probs else 1.0
            return TranscriptResult(
                text="",
                language="es",
                confidence=0.0,
                no_speech_prob=min(1.0, max(0.0, mean_no_speech)),
                duration_ms=duration_ms,
            )

        mean_logprob = float(np.mean(avg_logprobs)) if avg_logprobs else -0.25
        mean_no_speech = float(np.mean(no_speech_probs)) if no_speech_probs else 0.0
        confidence = min(1.0, max(0.0, math.exp(mean_logprob)))

        return TranscriptResult(
            text=joined,
            language="es",
            confidence=round(confidence, 4),
            no_speech_prob=round(min(1.0, max(0.0, mean_no_speech)), 4),
            duration_ms=duration_ms,
        )

    async def transcribe(
        self,
        pcm_16k_f32: np.ndarray,
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
    ) -> TranscriptResult:
        """Transcribe `pcm_16k_f32` en español sin bloquear el event loop."""
        audio_f32 = _normalize_pcm_16k_f32(pcm_16k_f32)
        duration_ms = int(round((audio_f32.shape[0] / float(STT_SAMPLE_RATE)) * 1000.0))

        if cancel_event.is_set():
            return TranscriptResult(
                text="",
                language="es",
                confidence=0.0,
                no_speech_prob=1.0,
                duration_ms=duration_ms,
            )

        result = await asyncio.to_thread(self._transcribe_sync, audio_f32)
        if cancel_event.is_set():
            return TranscriptResult(
                text="",
                language="es",
                confidence=0.0,
                no_speech_prob=1.0,
                duration_ms=duration_ms,
            )
        return result


class DummySTTEngine:
    """Motor STT determinista en CPU (0 % GPU) para pruebas y modo `--mock-models`."""

    def __init__(
        self,
        default_text: str = "Hola Milixita, ¿cómo estás hoy?",
        *,
        callback: Callable[[np.ndarray, int, int], str | TranscriptResult] | None = None,
        confidence: float = 0.96,
        delay_s: float = 0.0,
    ) -> None:
        self.default_text = default_text
        self.callback = callback
        self.confidence = confidence
        self.delay_s = delay_s

    async def transcribe(
        self,
        pcm_16k_f32: np.ndarray,
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
    ) -> TranscriptResult:
        audio_f32 = _normalize_pcm_16k_f32(pcm_16k_f32)
        duration_ms = int(round((audio_f32.shape[0] / float(STT_SAMPLE_RATE)) * 1000.0))

        if cancel_event.is_set() or audio_f32.size == 0:
            return TranscriptResult(
                text="",
                language="es",
                confidence=0.0,
                no_speech_prob=1.0,
                duration_ms=duration_ms,
            )

        if self.delay_s > 0.0:
            await asyncio.sleep(self.delay_s)
            if cancel_event.is_set():
                return TranscriptResult(
                    text="",
                    language="es",
                    confidence=0.0,
                    no_speech_prob=1.0,
                    duration_ms=duration_ms,
                )

        if self.callback is not None:
            out = self.callback(audio_f32, turn_id, epoch)
            if isinstance(out, TranscriptResult):
                return out
            raw_text = str(out).strip()
        else:
            raw_text = self.default_text.strip()

        if is_spanish_hallucination(raw_text):
            return TranscriptResult(
                text="",
                language="es",
                confidence=0.0,
                no_speech_prob=1.0,
                duration_ms=duration_ms,
            )

        return TranscriptResult(
            text=raw_text,
            language="es",
            confidence=self.confidence,
            no_speech_prob=0.02,
            duration_ms=duration_ms,
        )


__all__ = [
    "DummySTTEngine",
    "FasterWhisperEngine",
    "STT_SAMPLE_RATE",
    "is_spanish_hallucination",
    "preload_cuda12_libs",
]
