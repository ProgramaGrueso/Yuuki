"""Motores TTS `Qwen3TTSEngine` (1.7B / 0.6B Base) y `DummyTTSEngine` sin GPU."""

from __future__ import annotations

import asyncio
import math
import threading
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from milixita.config import MilixitaSettings
from milixita.logging_setup import get_logger
from milixita.server.ws_protocol import VocalStyleId
from milixita.tts.base import (
    TTS_PACKET_SAMPLES,
    TTS_SAMPLE_RATE,
    float32_to_pcm_s16le_packets,
)
from milixita.tts.speaker_verify import SpeakerIdentityGate
from milixita.tts.styles import (
    StyleProfile,
    StyleRefBank,
    apply_style_post_dsp,
    get_style_profile,
    resolve_style_id,
)


logger = get_logger("tts.qwen3")

SUPPORTED_QWEN3_TTS_MODELS: tuple[str, ...] = (
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "Qwen/Qwen3-TTS-0.6B-Base",
)

_MODEL_ID_ALIASES: dict[str, str] = {
    "Qwen/Qwen3-TTS-0.6B-Base": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
}


def _resolve_tts_model_id(model_id: str) -> str:
    return _MODEL_ID_ALIASES.get(model_id, model_id)


def _append_trailing_pause(
    audio_f32: np.ndarray,
    text_es: str,
    profile: StyleProfile,
    *,
    sr: int = TTS_SAMPLE_RATE,
) -> np.ndarray:
    pause_ms = profile.extra_pause_ms
    if pause_ms <= 0:
        return audio_f32
    if profile.style_id is VocalStyleId.EXPLICATIVA_DIDACTICA:
        stripped = text_es.rstrip()
        if not stripped.endswith((":", ".")):
            return audio_f32
    pause_samples = int(round(sr * (pause_ms / 1000.0)))
    if pause_samples <= 0:
        return audio_f32
    silence = np.zeros((pause_samples,), dtype=np.float32)
    return np.concatenate([audio_f32, silence])


def _resample_if_needed(audio_f32: np.ndarray, orig_sr: int, target_sr: int = TTS_SAMPLE_RATE) -> np.ndarray:
    arr = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
    if orig_sr == target_sr or arr.size == 0:
        return arr
    gcd = math.gcd(int(orig_sr), int(target_sr))
    up = target_sr // gcd
    down = orig_sr // gcd
    return resample_poly(arr, up, down).astype(np.float32, copy=False)


class Qwen3TTSEngine:
    """Motor TTS multi-estilo sobre `Qwen3-TTS-12Hz-1.7B-Base` / `0.6B-Base`."""

    def __init__(
        self,
        model_id: str | None = None,
        *,
        settings: MilixitaSettings | None = None,
        ref_bank: StyleRefBank | None = None,
        speaker_gate: SpeakerIdentityGate | None = None,
        device: str | None = None,
        dtype_name: str | None = None,
        attn_implementation: str = "sdpa",
        local_files_only: bool = True,
        identity_id: str | None = None,
        epoch_provider: Callable[[], int] | None = None,
        compile_model: bool | None = None,
        compile_mode: str | None = None,
        max_new_tokens: int | None = None,
    ) -> None:
        resolved = settings or MilixitaSettings()
        raw_model_id = model_id or resolved.tts_model_id
        self.model_id = _resolve_tts_model_id(raw_model_id)
        self.device = device or resolved.tts_device
        self.dtype_name = dtype_name or resolved.tts_dtype
        self.attn_implementation = attn_implementation
        self.local_files_only = local_files_only
        self.identity_id = identity_id or resolved.voice_identity
        self.compile_model = resolved.tts_compile if compile_model is None else bool(compile_model)
        self.compile_mode = compile_mode or resolved.tts_compile_mode
        self.max_new_tokens = int(
            resolved.tts_max_new_tokens if max_new_tokens is None else max_new_tokens
        )
        self.ref_bank = ref_bank or StyleRefBank(settings=resolved)
        self.speaker_gate = speaker_gate or SpeakerIdentityGate()
        self._epoch_provider = epoch_provider

        self._model: Any = None
        self._compiled: bool = False
        self._loaded_identity: str | None = None
        self._style_prompts: dict[VocalStyleId, Any] = {}
        self._anchor_embedding: np.ndarray | None = None
        self._cuda_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        """Indica si el modelo Qwen3-TTS ya fue cargado en memoria/GPU."""
        return self._model is not None

    @property
    def preloaded_styles(self) -> tuple[VocalStyleId, ...]:
        """Lista de estilos con `voice_clone_prompt` ya precalculado en RAM."""
        return tuple(self._style_prompts.keys())

    def _is_stale(self, epoch: int, cancel_event: asyncio.Event) -> bool:
        if cancel_event.is_set():
            return True
        if self._epoch_provider is not None and self._epoch_provider() != epoch:
            return True
        return False

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model

        import torch
        from qwen_tts import Qwen3TTSModel

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(self.dtype_name, torch.bfloat16)
        device_map = "cuda:0" if self.device == "cuda" else self.device

        logger.info(
            "Cargando %s (device=%s, dtype=%s, attn=%s)",
            self.model_id,
            device_map,
            self.dtype_name,
            self.attn_implementation,
        )
        self._model = Qwen3TTSModel.from_pretrained(
            self.model_id,
            device_map=device_map,
            dtype=torch_dtype,
            attn_implementation=self.attn_implementation,
            local_files_only=self.local_files_only,
        )
        if self.compile_model and device_map.startswith("cuda") and not self._compiled:
            try:
                talker = getattr(self._model.model, "talker", None)
                if talker is not None and hasattr(talker, "model"):
                    talker.model = torch.compile(
                        talker.model, mode=self.compile_mode, fullgraph=False
                    )
                    code_pred = getattr(talker, "code_predictor", None)
                    if code_pred is not None and hasattr(code_pred, "model"):
                        code_pred.model = torch.compile(
                            code_pred.model, mode=self.compile_mode, fullgraph=False
                        )
                    self._compiled = True
                    logger.info("Qwen3-TTS compilado con torch.compile(mode=%s)", self.compile_mode)
            except Exception as exc:
                logger.warning("torch.compile no disponible para Qwen3-TTS, usando eager: %s", exc)
        return self._model

    def preload_voice_identity(self, identity_id: str) -> None:
        """Precalcula en RAM los 10 `voice_clone_prompt` para 0 ms de cambio en caliente."""
        with self._cuda_lock:
            self._preload_voice_identity_locked(identity_id)

    def _preload_voice_identity_locked(self, identity_id: str) -> None:
        if self._loaded_identity == identity_id and len(self._style_prompts) == len(VocalStyleId):
            return

        model = self._ensure_model()
        anchor_entry = self.ref_bank.get(VocalStyleId.NORMAL)
        anchor_wav, anchor_sr = self.ref_bank.load_ref_audio(VocalStyleId.NORMAL)
        anchor_prompt = model.create_voice_clone_prompt(
            ref_audio=(anchor_wav, anchor_sr),
            ref_text=anchor_entry.ref_text,
            x_vector_only_mode=False,
        )

        anchor_emb = anchor_prompt[0].ref_spk_embedding.detach().float().cpu().numpy()
        self._anchor_embedding = anchor_emb

        prompt_cache: dict[tuple[Path, str], Any] = {
            (anchor_entry.ref_audio_path.resolve(), anchor_entry.ref_text): anchor_prompt
        }
        style_prompts: dict[VocalStyleId, Any] = {}

        for style_id in VocalStyleId:
            entry = self.ref_bank.get(style_id)
            cache_key = (entry.ref_audio_path.resolve(), entry.ref_text)
            if cache_key in prompt_cache:
                style_prompts[style_id] = prompt_cache[cache_key]
                continue

            cand_wav, cand_sr = self.ref_bank.load_ref_audio(style_id)
            cand_prompt = model.create_voice_clone_prompt(
                ref_audio=(cand_wav, cand_sr),
                ref_text=entry.ref_text,
                x_vector_only_mode=False,
            )
            cand_emb = cand_prompt[0].ref_spk_embedding.detach().float().cpu().numpy()
            verification = self.speaker_gate.verify_embedding(
                anchor_emb,
                cand_emb,
                style_id,
                native_whisper_verified=(not entry.is_anchor_fallback),
            )
            if not verification.passed:
                logger.warning(
                    "Estilo %s no superó gate de identidad (%s); usando ancla + post-DSP",
                    style_id.value,
                    verification.reason,
                )
                style_prompts[style_id] = anchor_prompt
                continue

            if verification.used_blend and verification.effective_embedding is not None:
                import torch

                target_emb_tensor = torch.as_tensor(
                    verification.effective_embedding,
                    dtype=cand_prompt[0].ref_spk_embedding.dtype,
                    device=cand_prompt[0].ref_spk_embedding.device,
                )
                cand_prompt[0].ref_spk_embedding = target_emb_tensor

            prompt_cache[cache_key] = cand_prompt
            style_prompts[style_id] = cand_prompt

        self._style_prompts = style_prompts
        self._loaded_identity = identity_id
        if self._compiled:
            try:
                model.generate_voice_clone(
                    text="Hola.",
                    language="Spanish",
                    voice_clone_prompt=anchor_prompt,
                    temperature=0.7,
                    top_p=0.9,
                    max_new_tokens=min(48, self.max_new_tokens),
                )
            except Exception as exc:
                logger.warning("Warmup compilado Qwen3-TTS falló: %s", exc)
        logger.info(
            "Identidad vocal '%s' precargada con %d estilos en RAM",
            identity_id,
            len(self._style_prompts),
        )

    def _generate_sync(self, text_es: str, style_id: VocalStyleId) -> np.ndarray:
        with self._cuda_lock:
            return self._generate_locked(text_es, style_id)

    def _generate_if_fresh(
        self,
        text_es: str,
        style_id: VocalStyleId,
        epoch: int,
        cancel_event: asyncio.Event,
    ) -> np.ndarray:
        with self._cuda_lock:
            if self._is_stale(epoch, cancel_event):
                return np.empty((0,), dtype=np.float32)
            return self._generate_locked(text_es, style_id)

    def _generate_locked(self, text_es: str, style_id: VocalStyleId) -> np.ndarray:
        self._preload_voice_identity_locked(self.identity_id)
        model = self._ensure_model()
        profile = get_style_profile(style_id)
        prompt = self._style_prompts[style_id]

        wavs, sr_out = model.generate_voice_clone(
            text=text_es,
            language="Spanish",
            voice_clone_prompt=prompt,
            temperature=profile.temperature,
            top_p=profile.top_p,
            max_new_tokens=self.max_new_tokens,
        )
        raw_wav = np.asarray(wavs[0], dtype=np.float32)
        wav_24k = _resample_if_needed(raw_wav, int(sr_out), TTS_SAMPLE_RATE)
        processed = apply_style_post_dsp(wav_24k, TTS_SAMPLE_RATE, style_id)
        return _append_trailing_pause(processed, text_es, profile, sr=TTS_SAMPLE_RATE)

    async def synthesize_clause(
        self,
        text_es: str,
        style_id: str,
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[bytes]:
        """Sintetiza una cláusula en español y emite paquetes `40 ms` (`960` muestras) `s16le`."""
        cleaned_text = text_es.strip()
        if not cleaned_text or self._is_stale(epoch, cancel_event):
            return

        resolved_style = resolve_style_id(style_id)
        audio_f32 = await asyncio.to_thread(
            self._generate_if_fresh, cleaned_text, resolved_style, epoch, cancel_event
        )
        if self._is_stale(epoch, cancel_event) or audio_f32.size == 0:
            return

        packets = float32_to_pcm_s16le_packets(
            audio_f32,
            packet_samples=TTS_PACKET_SAMPLES,
            pad_last=True,
        )
        for packet in packets:
            if self._is_stale(epoch, cancel_event):
                return
            yield packet
            await asyncio.sleep(0)


class DummyTTSEngine:
    """Motor TTS determinista en CPU (0 % GPU) para pruebas y modo `--mock-models`."""

    def __init__(
        self,
        *,
        ref_bank: StyleRefBank | None = None,
        packet_delay_s: float = 0.0,
        fixed_duration_s: float | None = None,
        epoch_provider: Callable[[], int] | None = None,
    ) -> None:
        self.ref_bank = ref_bank
        self.packet_delay_s = packet_delay_s
        self.fixed_duration_s = fixed_duration_s
        self._epoch_provider = epoch_provider
        self.preloaded_identities: list[str] = []

    def preload_voice_identity(self, identity_id: str) -> None:
        """Valida referencias de estilo en RAM sin usar GPU."""
        if self.ref_bank is not None:
            _ = self.ref_bank.entries()
        if identity_id not in self.preloaded_identities:
            self.preloaded_identities.append(identity_id)

    def _is_stale(self, epoch: int, cancel_event: asyncio.Event) -> bool:
        if cancel_event.is_set():
            return True
        if self._epoch_provider is not None and self._epoch_provider() != epoch:
            return True
        return False

    def _synthesize_dummy_wave(self, text_es: str, style_id: VocalStyleId) -> np.ndarray:
        profile = get_style_profile(style_id)
        if self.fixed_duration_s is not None:
            dur_s = max(0.04, self.fixed_duration_s)
        else:
            dur_s = min(1.6, max(0.24, len(text_es) * 0.025))
        n_samples = int(round(dur_s * TTS_SAMPLE_RATE))
        t = np.arange(n_samples, dtype=np.float64) / float(TTS_SAMPLE_RATE)

        # Señal multi-armónica sintética (110 Hz + 220 Hz + 440 Hz + brillo 4.5 kHz)
        # para ejercitar fielmente filtros HPF/shelf/presencia y limitadores DSP.
        wave = (
            0.35 * np.sin(2.0 * np.pi * 110.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.15 * np.sin(2.0 * np.pi * 440.0 * t)
            + 0.05 * np.sin(2.0 * np.pi * 4500.0 * t)
        )
        fade_samples = min(240, n_samples // 4)
        if fade_samples > 0:
            ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float64)
            wave[:fade_samples] *= ramp
            wave[-fade_samples:] *= ramp[::-1]

        styled = apply_style_post_dsp(wave.astype(np.float32), TTS_SAMPLE_RATE, style_id)
        return _append_trailing_pause(styled, text_es, profile, sr=TTS_SAMPLE_RATE)

    async def synthesize_clause(
        self,
        text_es: str,
        style_id: str,
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[bytes]:
        """Emite paquetes `40 ms` (`960` muestras = `1920` bytes) `PCM_S16LE` @ 24 kHz."""
        cleaned_text = text_es.strip()
        if not cleaned_text or self._is_stale(epoch, cancel_event):
            return

        resolved_style = resolve_style_id(style_id)
        audio_f32 = self._synthesize_dummy_wave(cleaned_text, resolved_style)
        packets = float32_to_pcm_s16le_packets(
            audio_f32,
            packet_samples=TTS_PACKET_SAMPLES,
            pad_last=True,
        )
        for packet in packets:
            if self._is_stale(epoch, cancel_event):
                return
            yield packet
            await asyncio.sleep(self.packet_delay_s)


__all__ = [
    "DummyTTSEngine",
    "Qwen3TTSEngine",
    "SUPPORTED_QWEN3_TTS_MODELS",
]
