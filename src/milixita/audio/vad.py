"""VAD en CPU (Silero ONNX), guardia de fuga acústica y máquina de eventos de voz."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Protocol

import numpy as np

from milixita.audio.ring_buffer import pcm16_rms_and_peak_db
from milixita.audio.types import (
    AudioFrame,
    AudioTurnBuffer,
    EchoMetrics,
    VADDecision,
    VADEvent,
    VADEventType,
)
from milixita.server.ws_protocol import VoiceState


VAD_SAMPLE_RATE: int = 16000
VAD_FRAME_SAMPLES: int = 512
VAD_FRAME_DURATION_MS: int = 32
DEFAULT_PRE_ROLL_FRAMES: int = 10  # 320 ms @ 32 ms/frame

DEFAULT_IDLE_SPEECH_PROB: float = 0.50
DEFAULT_IDLE_CONFIRM_FRAMES: int = 3  # 96 ms
DEFAULT_HANGOVER_PROB: float = 0.35
DEFAULT_HANGOVER_MS: int = 550
DEFAULT_SHORT_UTTERANCE_HANGOVER_MS: int = 850
DEFAULT_SHORT_UTTERANCE_THRESHOLD_MS: int = 1500
DEFAULT_MAX_TURN_MS: int = 30000

DEFAULT_SPEAKER_BARGE_IN_PROB: float = 0.78
DEFAULT_SPEAKER_CONFIRM_FRAMES: int = 5  # 160 ms
DEFAULT_SPEAKER_FAST_PROB: float = 0.88
DEFAULT_SPEAKER_FAST_SNR_DB: float = 12.0
DEFAULT_SPEAKER_FAST_CONFIRM_FRAMES: int = 3  # 96 ms
DEFAULT_HEADSET_BARGE_IN_PROB: float = 0.58
DEFAULT_HEADSET_CONFIRM_FRAMES: int = 3  # 96 ms

DEFAULT_ECHO_HOLDOFF_MS: float = 180.0
DEFAULT_RESIDUAL_ECHO_RATIO: float = 0.15


class VADModelProtocol(Protocol):
    """Contrato estructural de modelo VAD por frame de 512 muestras @ 16 kHz."""

    def predict(
        self,
        frame_or_pcm: AudioFrame | bytes | bytearray | memoryview | np.ndarray,
        sample_rate: int = VAD_SAMPLE_RATE,
    ) -> float:
        """Evalúa `AudioFrame`/PCM/`np.ndarray` de 512 muestras y devuelve probabilidad."""
        arr = _coerce_vad_frame_f32(frame_or_pcm, sample_rate=sample_rate)
        return self(arr, VAD_SAMPLE_RATE)

    def __call__(self, audio_f32: np.ndarray, sample_rate: int = VAD_SAMPLE_RATE) -> float: ...
    def reset_states(self) -> None: ...


class FakeVADModel:
    """Modelo VAD determinista inyectable para pruebas unitarias y de latencia."""

    def __init__(
        self,
        probs: Iterable[float] | None = None,
        *,
        default_prob: float = 0.0,
        fn: Callable[[np.ndarray, int], float] | None = None,
        energy_threshold_rms: float | None = None,
    ) -> None:
        self._queue: deque[float] = deque(float(p) for p in probs) if probs is not None else deque()
        self.default_prob = float(default_prob)
        self._fn = fn
        self.energy_threshold_rms = energy_threshold_rms
        self.reset_count: int = 0
        self.calls: int = 0

    def push_probs(self, probs: Iterable[float]) -> None:
        """Encola probabilidades adicionales para frames subsiguientes."""
        for p in probs:
            self._queue.append(float(p))

    def set_prob(self, prob: float) -> None:
        """Define la probabilidad por defecto cuando la cola esté vacía."""
        self.default_prob = float(prob)

    def clear_queue(self) -> None:
        """Limpia la cola programada de probabilidades."""
        self._queue.clear()

    def reset_states(self) -> None:
        """Contabiliza reinicios de estado sin destruir la secuencia de prueba programada."""
        self.reset_count += 1

    def predict(
        self,
        frame_or_pcm: AudioFrame | bytes | bytearray | memoryview | np.ndarray,
        sample_rate: int = VAD_SAMPLE_RATE,
    ) -> float:
        """Evalúa `AudioFrame`/PCM/`np.ndarray` de 512 muestras y devuelve probabilidad."""
        arr = _coerce_vad_frame_f32(frame_or_pcm, sample_rate=sample_rate)
        return self(arr, VAD_SAMPLE_RATE)

    def __call__(self, audio_f32: np.ndarray, sample_rate: int = VAD_SAMPLE_RATE) -> float:
        if sample_rate != VAD_SAMPLE_RATE:
            raise ValueError(f"FakeVADModel solo acepta {VAD_SAMPLE_RATE} Hz, recibido {sample_rate}")
        if audio_f32.shape != (VAD_FRAME_SAMPLES,):
            raise ValueError(
                f"Se requieren exactamente {VAD_FRAME_SAMPLES} muestras, recibido {audio_f32.shape}"
            )
        self.calls += 1

        if self._fn is not None:
            prob = float(self._fn(audio_f32, sample_rate))
        elif self._queue:
            prob = float(self._queue.popleft())
        elif self.energy_threshold_rms is not None:
            rms = float(np.sqrt(np.mean(np.square(audio_f32, dtype=np.float64))))
            prob = 0.90 if rms >= self.energy_threshold_rms else 0.05
        else:
            prob = self.default_prob

        return min(1.0, max(0.0, prob))


def _coerce_vad_frame_f32(
    frame_or_pcm: AudioFrame | bytes | bytearray | memoryview | np.ndarray,
    sample_rate: int = VAD_SAMPLE_RATE,
) -> np.ndarray:
    """Valida y normaliza un buffer exacto de `512` muestras @ `16 kHz` a `float32`."""
    if isinstance(frame_or_pcm, AudioFrame):
        if frame_or_pcm.sample_rate != VAD_SAMPLE_RATE:
            raise ValueError(
                f"SileroVADWrapper requiere {VAD_SAMPLE_RATE} Hz, recibido {frame_or_pcm.sample_rate}"
            )
        arr = frame_or_pcm.to_float32()
    elif isinstance(frame_or_pcm, (bytes, bytearray, memoryview)):
        if sample_rate != VAD_SAMPLE_RATE:
            raise ValueError(
                f"SileroVADWrapper requiere {VAD_SAMPLE_RATE} Hz, recibido {sample_rate}"
            )
        mv = memoryview(frame_or_pcm)
        if len(mv) % 2 != 0:
            raise ValueError(f"Buffer PCM s16le impar: {len(mv)} bytes")
        arr = np.frombuffer(mv, dtype="<i2").astype(np.float32) / 32768.0
    elif isinstance(frame_or_pcm, np.ndarray):
        if sample_rate != VAD_SAMPLE_RATE:
            raise ValueError(
                f"SileroVADWrapper requiere {VAD_SAMPLE_RATE} Hz, recibido {sample_rate}"
            )
        if frame_or_pcm.ndim != 1:
            raise ValueError(f"Se esperaba vector 1D, recibido shape={frame_or_pcm.shape}")
        if frame_or_pcm.dtype == np.int16:
            arr = frame_or_pcm.astype(np.float32) / 32768.0
        else:
            arr = np.asarray(frame_or_pcm, dtype=np.float32)
    else:
        raise TypeError(f"Tipo de entrada no soportado por SileroVADWrapper: {type(frame_or_pcm)!r}")

    if arr.shape != (VAD_FRAME_SAMPLES,):
        raise ValueError(
            f"SileroVADWrapper exige exactamente {VAD_FRAME_SAMPLES} muestras (32 ms @ 16 kHz), "
            f"recibidas {arr.shape[0]}"
        )
    return np.ascontiguousarray(arr, dtype=np.float32)


class SileroVADWrapper:
    """Wrapper lazy de Silero VAD (`onnx=True`, `CPUExecutionProvider`, 0 % GPU)."""

    def __init__(
        self,
        *,
        model: Any | None = None,
        sample_rate: int = VAD_SAMPLE_RATE,
        frame_samples: int = VAD_FRAME_SAMPLES,
    ) -> None:
        if sample_rate != VAD_SAMPLE_RATE:
            raise ValueError(f"SileroVADWrapper solo soporta {VAD_SAMPLE_RATE} Hz")
        if frame_samples != VAD_FRAME_SAMPLES:
            raise ValueError(f"SileroVADWrapper exige frame_samples={VAD_FRAME_SAMPLES}")

        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self._injected_model = model
        self._real_model: Any | None = None
        self._torch_from_numpy: Callable[[np.ndarray], Any] | None = None

    @property
    def is_loaded(self) -> bool:
        """Indica si el modelo real o inyectado ya está disponible en memoria."""
        return self._injected_model is not None or self._real_model is not None

    @property
    def provider(self) -> str:
        """Proveedor de ejecución activo (`CPUExecutionProvider` para ONNX real)."""
        if self._injected_model is not None:
            return type(self._injected_model).__name__
        if self._real_model is None:
            return "unloaded"
        session = getattr(self._real_model, "session", None)
        if session is not None and hasattr(session, "get_providers"):
            providers = list(session.get_providers())
            return providers[0] if providers else "unknown"
        return "CPUExecutionProvider"

    def load(self) -> None:
        """Carga explícita y perezosa de `silero_vad` (`onnx=True`) estrictamente en CPU."""
        if self._injected_model is not None or self._real_model is not None:
            return

        import torch
        from silero_vad import load_silero_vad

        vad_model = load_silero_vad(onnx=True)
        session = getattr(vad_model, "session", None)
        if session is not None and hasattr(session, "get_providers"):
            providers = list(session.get_providers())
            if providers != ["CPUExecutionProvider"]:
                raise RuntimeError(
                    f"Silero VAD debe usar exclusivamente CPUExecutionProvider, obtenido {providers}"
                )
        vad_model.reset_states()
        self._torch_from_numpy = torch.from_numpy
        self._real_model = vad_model

    def reset_states(self) -> None:
        """Reinicia estados ocultos LSTM/contexto del modelo VAD."""
        if self._injected_model is not None:
            reset_fn = getattr(self._injected_model, "reset_states", None)
            if callable(reset_fn):
                reset_fn()
            return
        if self._real_model is not None:
            self._real_model.reset_states()

    def predict(
        self,
        frame_or_pcm: AudioFrame | bytes | bytearray | memoryview | np.ndarray,
        sample_rate: int = VAD_SAMPLE_RATE,
    ) -> float:
        """Evalúa exactamente `512` muestras @ `16 kHz` y devuelve `p_speech` en `[0.0, 1.0]`."""
        arr = _coerce_vad_frame_f32(frame_or_pcm, sample_rate=sample_rate)

        if self._injected_model is not None:
            out = self._injected_model(arr, self.sample_rate)
            if hasattr(out, "item"):
                out = out.item()
            return min(1.0, max(0.0, float(out)))

        if self._real_model is None:
            self.load()
        assert self._real_model is not None
        assert self._torch_from_numpy is not None

        tensor = self._torch_from_numpy(arr)
        out = self._real_model(tensor, self.sample_rate)
        prob = float(out.item()) if hasattr(out, "item") else float(out)
        return min(1.0, max(0.0, prob))

    def __call__(
        self,
        frame_or_pcm: AudioFrame | bytes | bytearray | memoryview | np.ndarray,
        sample_rate: int = VAD_SAMPLE_RATE,
    ) -> float:
        return self.predict(frame_or_pcm, sample_rate=sample_rate)


class EchoTailHoldoff:
    """Holdoff de cola acústica tras salir de `SPEAKING` / `INTERRUPTED` (`180 ms` = ~6 frames)."""

    def __init__(
        self,
        *,
        holdoff_ms: float = DEFAULT_ECHO_HOLDOFF_MS,
        frame_ms: float = float(VAD_FRAME_DURATION_MS),
    ) -> None:
        if holdoff_ms < 0.0:
            raise ValueError(f"holdoff_ms no puede ser negativo: {holdoff_ms}")
        if frame_ms <= 0.0:
            raise ValueError(f"frame_ms debe ser positivo: {frame_ms}")
        self.holdoff_ms = float(holdoff_ms)
        self.frame_ms = float(frame_ms)
        self._total_frames = int(math.ceil(self.holdoff_ms / self.frame_ms)) if self.holdoff_ms > 0 else 0
        self._remaining_frames = 0

    @property
    def total_frames(self) -> int:
        return self._total_frames

    @property
    def remaining_frames(self) -> int:
        return self._remaining_frames

    @property
    def remaining_ms(self) -> float:
        return min(self.holdoff_ms, self._remaining_frames * self.frame_ms)

    @property
    def active(self) -> bool:
        return self._remaining_frames > 0

    def activate(self) -> None:
        """Activa el holdoff completo (`180 ms` = `6` frames de `32 ms`)."""
        self._remaining_frames = self._total_frames

    def clear(self) -> None:
        """Desactiva el holdoff de inmediato."""
        self._remaining_frames = 0

    def step(self, frames: int = 1) -> bool:
        """Consume `frames` del holdoff y devuelve si estaba activo para la trama actual."""
        if frames < 0:
            raise ValueError(f"frames no puede ser negativo: {frames}")
        was_active = self._remaining_frames > 0
        if was_active and frames > 0:
            self._remaining_frames = max(0, self._remaining_frames - frames)
        return was_active


class EchoLeakageGuard:
    """Guardia multicapa contra autodisparo por eco residual durante `SPEAKING` y holdoff."""

    def __init__(
        self,
        *,
        headset_profile: bool = False,
        initial_noise_floor_rms: float = 0.002,
        min_noise_floor_rms: float = 1e-4,
        initial_residual_echo_ratio: float = DEFAULT_RESIDUAL_ECHO_RATIO,
        min_residual_echo_ratio: float = 0.05,
        max_residual_echo_ratio: float = 0.60,
        tts_window_frames: int = 10,
        holdoff_ms: float = DEFAULT_ECHO_HOLDOFF_MS,
        speaker_prob_threshold: float = DEFAULT_SPEAKER_BARGE_IN_PROB,
        speaker_confirm_frames: int = DEFAULT_SPEAKER_CONFIRM_FRAMES,
        speaker_fast_prob_threshold: float = DEFAULT_SPEAKER_FAST_PROB,
        speaker_fast_snr_db: float = DEFAULT_SPEAKER_FAST_SNR_DB,
        speaker_fast_confirm_frames: int = DEFAULT_SPEAKER_FAST_CONFIRM_FRAMES,
        headset_prob_threshold: float = DEFAULT_HEADSET_BARGE_IN_PROB,
        headset_confirm_frames: int = DEFAULT_HEADSET_CONFIRM_FRAMES,
    ) -> None:
        self.headset_profile = bool(headset_profile)
        self.min_noise_floor_rms = float(min_noise_floor_rms)
        self.noise_floor_rms = max(self.min_noise_floor_rms, float(initial_noise_floor_rms))
        self.min_residual_echo_ratio = float(min_residual_echo_ratio)
        self.max_residual_echo_ratio = float(max_residual_echo_ratio)
        self.residual_echo_ratio = min(
            self.max_residual_echo_ratio,
            max(self.min_residual_echo_ratio, float(initial_residual_echo_ratio)),
        )

        self.speaker_prob_threshold = float(speaker_prob_threshold)
        self.speaker_confirm_frames = int(speaker_confirm_frames)
        self.speaker_fast_prob_threshold = float(speaker_fast_prob_threshold)
        self.speaker_fast_snr_db = float(speaker_fast_snr_db)
        self.speaker_fast_confirm_frames = int(speaker_fast_confirm_frames)
        self.headset_prob_threshold = float(headset_prob_threshold)
        self.headset_confirm_frames = int(headset_confirm_frames)

        self._tts_rms_history: deque[float] = deque(maxlen=max(1, tts_window_frames))
        self.holdoff = EchoTailHoldoff(holdoff_ms=holdoff_ms)

        self._speaker_std_streak = 0
        self._speaker_fast_streak = 0
        self._headset_streak = 0

    @property
    def tts_rms_window(self) -> float:
        """RMS representativo de la ventana reciente de salida TTS."""
        if not self._tts_rms_history:
            return 0.0
        return float(max(self._tts_rms_history))

    def dynamic_energy_threshold(self) -> float:
        """Calcula `max(noise_floor_rms * 2.5, tts_out_rms_window * residual_echo_ratio * 1.8)`."""
        return max(
            self.noise_floor_rms * 2.5,
            self.tts_rms_window * self.residual_echo_ratio * 1.8,
        )

    def compute_snr_db(self, mic_rms: float) -> float:
        """SNR respecto al piso combinado de ruido ambiente y fuga estimada de eco."""
        baseline = max(
            self.noise_floor_rms,
            self.tts_rms_window * self.residual_echo_ratio,
            1e-6,
        )
        return 20.0 * math.log10(max(mic_rms, 1e-9) / baseline)

    def update_tts_output(self, pcm_s16le: bytes | bytearray | memoryview) -> float:
        """Registra la energía RMS de un bloque PCM emitido hacia el altavoz."""
        if not pcm_s16le:
            return 0.0
        rms, _, _ = pcm16_rms_and_peak_db(pcm_s16le)
        self._tts_rms_history.append(rms)
        return rms

    def push_tts_rms(self, rms: float) -> None:
        """Registra directamente una medición RMS de salida TTS (útil en simulación/tests)."""
        self._tts_rms_history.append(max(0.0, float(rms)))

    def clear_tts_window(self) -> None:
        """Limpia la ventana histórica de energía TTS."""
        self._tts_rms_history.clear()

    def reset_streaks(self) -> None:
        """Reinicia contadores consecutivos de confirmación de barge-in."""
        self._speaker_std_streak = 0
        self._speaker_fast_streak = 0
        self._headset_streak = 0

    def update_noise_floor(self, mic_rms: float, p_speech: float) -> None:
        """Actualiza lentamente `noise_floor_rms` durante silencio ambiente en `IDLE`."""
        if p_speech < DEFAULT_HANGOVER_PROB:
            updated = 0.95 * self.noise_floor_rms + 0.05 * max(0.0, float(mic_rms))
            self.noise_floor_rms = max(self.min_noise_floor_rms, updated)

    def calibrate_residual_echo(self, mic_rms: float, p_speech: float) -> None:
        """Calibra adaptativamente `residual_echo_ratio` cuando hay TTS activo sin voz humana."""
        tts_rms = self.tts_rms_window
        if tts_rms <= 1e-3 or p_speech >= 0.50:
            return
        observed_ratio = max(0.0, float(mic_rms)) / tts_rms
        clamped_obs = min(self.max_residual_echo_ratio, max(self.min_residual_echo_ratio, observed_ratio))
        self.residual_echo_ratio = min(
            self.max_residual_echo_ratio,
            max(
                self.min_residual_echo_ratio,
                0.95 * self.residual_echo_ratio + 0.05 * clamped_obs,
            ),
        )

    def frame_passes_speaking_gate(
        self,
        p_speech: float,
        mic_rms: float,
        *,
        headset_profile: bool | None = None,
    ) -> tuple[bool, bool]:
        """Evalúa si un frame cumple las reglas de `SPEAKING`.

        Devuelve `(passes_standard_gate, passes_fast_high_snr_gate)`.
        """
        use_headset = self.headset_profile if headset_profile is None else bool(headset_profile)
        if use_headset:
            return (p_speech >= self.headset_prob_threshold, False)

        energy_thresh = self.dynamic_energy_threshold()
        energy_ok = mic_rms > energy_thresh
        std_ok = (p_speech >= self.speaker_prob_threshold) and energy_ok
        snr_db = self.compute_snr_db(mic_rms)
        fast_ok = (
            (p_speech >= self.speaker_fast_prob_threshold)
            and energy_ok
            and (snr_db > self.speaker_fast_snr_db)
        )
        return (std_ok, fast_ok)

    def evaluate_speaking_barge_in(
        self,
        p_speech: float,
        mic_rms: float,
        *,
        headset_profile: bool | None = None,
    ) -> tuple[bool, bool]:
        """Evalúa confirmación multi-frame de barge-in en `SPEAKING`.

        Devuelve `(is_speech_candidate, barge_in_confirmed)`.
        """
        use_headset = self.headset_profile if headset_profile is None else bool(headset_profile)
        std_ok, fast_ok = self.frame_passes_speaking_gate(
            p_speech,
            mic_rms,
            headset_profile=use_headset,
        )

        if use_headset:
            self._speaker_std_streak = 0
            self._speaker_fast_streak = 0
            if std_ok:
                self._headset_streak += 1
            else:
                self._headset_streak = 0
                self.calibrate_residual_echo(mic_rms, p_speech)
            confirmed = self._headset_streak >= self.headset_confirm_frames
            return (std_ok, confirmed)

        self._headset_streak = 0
        if std_ok:
            self._speaker_std_streak += 1
        else:
            self._speaker_std_streak = 0

        if fast_ok:
            self._speaker_fast_streak += 1
        else:
            self._speaker_fast_streak = 0

        if not std_ok and not fast_ok:
            self.calibrate_residual_echo(mic_rms, p_speech)

        confirmed = (
            self._speaker_std_streak >= self.speaker_confirm_frames
            or self._speaker_fast_streak >= self.speaker_fast_confirm_frames
        )
        return (std_ok or fast_ok, confirmed)

    def metrics(self) -> EchoMetrics:
        """Instantánea inmutable de métricas acústicas de eco y holdoff."""
        return EchoMetrics(
            noise_floor_rms=self.noise_floor_rms,
            tts_rms_window=self.tts_rms_window,
            residual_echo_ratio=self.residual_echo_ratio,
            holdoff_active=self.holdoff.active,
        )


class VoiceActivityPipeline:
    """Pipeline determinista VAD (`512` muestras @ `16 kHz`) + pre-roll + `EchoLeakageGuard`."""

    def __init__(
        self,
        *,
        vad: SileroVADWrapper | VADModelProtocol | Any | None = None,
        echo_guard: EchoLeakageGuard | None = None,
        headset_profile: bool = False,
        pre_roll_frames: int = DEFAULT_PRE_ROLL_FRAMES,
        idle_speech_prob: float = DEFAULT_IDLE_SPEECH_PROB,
        idle_confirm_frames: int = DEFAULT_IDLE_CONFIRM_FRAMES,
        hangover_prob: float = DEFAULT_HANGOVER_PROB,
        hangover_ms: int = DEFAULT_HANGOVER_MS,
        short_utterance_hangover_ms: int = DEFAULT_SHORT_UTTERANCE_HANGOVER_MS,
        short_utterance_limit_ms: int = DEFAULT_SHORT_UTTERANCE_THRESHOLD_MS,
        max_turn_ms: int = DEFAULT_MAX_TURN_MS,
    ) -> None:
        if pre_roll_frames < 1:
            raise ValueError(f"pre_roll_frames debe ser >= 1, recibido {pre_roll_frames}")
        if vad is None:
            self.vad = SileroVADWrapper()
        elif isinstance(vad, SileroVADWrapper):
            self.vad = vad
        else:
            self.vad = SileroVADWrapper(model=vad)
        self.echo_guard = echo_guard or EchoLeakageGuard(headset_profile=headset_profile)
        if echo_guard is not None:
            self.echo_guard.headset_profile = bool(headset_profile) or self.echo_guard.headset_profile

        self.pre_roll_frames_limit = int(pre_roll_frames)
        self.idle_speech_prob = float(idle_speech_prob)
        self.idle_confirm_frames = int(idle_confirm_frames)
        self.hangover_prob = float(hangover_prob)
        self.hangover_ms = int(hangover_ms)
        self.short_utterance_hangover_ms = int(short_utterance_hangover_ms)
        self.short_utterance_limit_ms = int(short_utterance_limit_ms)
        self.max_turn_ms = int(max_turn_ms)

        self._state: VoiceState = VoiceState.IDLE
        self._pre_roll: deque[AudioFrame] = deque(maxlen=self.pre_roll_frames_limit)

        self._idle_streak: int = 0
        self._turn_frames: list[AudioFrame] = []
        self._turn_id: int = 0
        self._turn_epoch: int = 0
        self._turn_pre_roll_ms: int = 0
        self._turn_speech_ms: int = 0
        self._utterance_elapsed_ms: int = 0
        self._silence_hangover_ms: int = 0

    @property
    def state(self) -> VoiceState:
        return self._state

    @property
    def pre_roll_snapshot(self) -> tuple[AudioFrame, ...]:
        return tuple(self._pre_roll)

    def set_headset_profile(self, enabled: bool) -> None:
        """Actualiza en caliente el perfil acústico (`headset_profile` vs `speaker_profile`)."""
        self.echo_guard.headset_profile = bool(enabled)

    def notify_tts_pcm(self, pcm_s16le: bytes | bytearray | memoryview) -> float:
        """Informa al `EchoLeakageGuard` el audio TTS enviado a salida para calibrar umbral."""
        return self.echo_guard.update_tts_output(pcm_s16le)

    def reset(self) -> None:
        """Reinicia completamente colas de pre-roll, turno activo, holdoff y estado VAD."""
        self._state = VoiceState.IDLE
        self._pre_roll.clear()
        self._idle_streak = 0
        self._turn_frames.clear()
        self._turn_pre_roll_ms = 0
        self._turn_speech_ms = 0
        self._utterance_elapsed_ms = 0
        self._silence_hangover_ms = 0
        self.echo_guard.reset_streaks()
        self.echo_guard.holdoff.clear()
        self.echo_guard.clear_tts_window()
        self.vad.reset_states()

    def _begin_turn_from_frames(
        self,
        seed_frames: Sequence[AudioFrame],
        *,
        turn_id: int,
        epoch: int,
        speech_ms: int,
    ) -> None:
        self._turn_frames = list(seed_frames)
        self._turn_id = int(turn_id)
        self._turn_epoch = int(epoch)
        self._turn_pre_roll_ms = len(self._turn_frames) * VAD_FRAME_DURATION_MS
        self._turn_speech_ms = max(0, int(speech_ms))
        self._utterance_elapsed_ms = max(self._turn_speech_ms, VAD_FRAME_DURATION_MS)
        self._silence_hangover_ms = 0
        self._idle_streak = 0

    def _seal_turn_buffer(self) -> AudioTurnBuffer:
        pcm = b"".join(f.pcm_s16le for f in self._turn_frames)
        duration_ms = len(self._turn_frames) * VAD_FRAME_DURATION_MS
        return AudioTurnBuffer(
            turn_id=self._turn_id,
            epoch=self._turn_epoch,
            sample_rate=VAD_SAMPLE_RATE,
            pcm_s16le=pcm,
            duration_ms=duration_ms,
            speech_ms=self._turn_speech_ms,
            pre_roll_ms=self._turn_pre_roll_ms,
        )

    def set_state(
        self,
        new_state: VoiceState,
        *,
        from_barge_in: bool = False,
        pre_roll_frames: Sequence[AudioFrame] | None = None,
        turn_id: int | None = None,
        epoch: int | None = None,
    ) -> None:
        """Sincroniza el estado de la FSM externa y gestiona `EchoTailHoldoff` / pre-roll."""
        prev = self._state
        self._state = new_state

        if new_state == VoiceState.SPEAKING:
            self.echo_guard.reset_streaks()
            self.echo_guard.holdoff.clear()
            self._idle_streak = 0
            return

        if new_state == VoiceState.IDLE:
            self._idle_streak = 0
            self._turn_frames.clear()
            self._turn_speech_ms = 0
            self._utterance_elapsed_ms = 0
            self._silence_hangover_ms = 0
            self.echo_guard.reset_streaks()
            if prev in (VoiceState.SPEAKING, VoiceState.INTERRUPTED):
                self.echo_guard.holdoff.activate()
            return

        if new_state == VoiceState.LISTENING:
            self.echo_guard.reset_streaks()
            if from_barge_in:
                # Barge-in activo: preservar pre-roll del usuario sin bloquear con holdoff.
                self.echo_guard.holdoff.clear()
                self.echo_guard.clear_tts_window()
                seed = list(pre_roll_frames) if pre_roll_frames is not None else list(self._pre_roll)
                resolved_turn_id = turn_id if turn_id is not None else (seed[-1].turn_id if seed else 0)
                resolved_epoch = epoch if epoch is not None else (seed[-1].epoch if seed else 0)
                confirm_count = (
                    self.echo_guard.headset_confirm_frames
                    if self.echo_guard.headset_profile
                    else self.echo_guard.speaker_fast_confirm_frames
                )
                self._begin_turn_from_frames(
                    seed,
                    turn_id=resolved_turn_id,
                    epoch=resolved_epoch,
                    speech_ms=confirm_count * VAD_FRAME_DURATION_MS,
                )
            else:
                if prev in (VoiceState.SPEAKING, VoiceState.INTERRUPTED):
                    self.echo_guard.holdoff.activate()
                if not self._turn_frames:
                    seed = list(pre_roll_frames) if pre_roll_frames is not None else list(self._pre_roll)
                    resolved_turn_id = turn_id if turn_id is not None else (seed[-1].turn_id if seed else 0)
                    resolved_epoch = epoch if epoch is not None else (seed[-1].epoch if seed else 0)
                    self._begin_turn_from_frames(
                        seed,
                        turn_id=resolved_turn_id,
                        epoch=resolved_epoch,
                        speech_ms=0,
                    )
            return

        if new_state in (VoiceState.TRANSCRIBING, VoiceState.THINKING, VoiceState.INTERRUPTED):
            self._idle_streak = 0
            self.echo_guard.reset_streaks()

    def force_end_turn(self, frame: AudioFrame | None = None) -> VADEvent | None:
        """Sella inmediatamente un turno activo en `LISTENING` (útil en PTT release / cierre)."""
        if self._state != VoiceState.LISTENING:
            return None
        last_frame = frame or (
            self._turn_frames[-1]
            if self._turn_frames
            else AudioFrame(pcm_s16le=b"\x00" * (VAD_FRAME_SAMPLES * 2), sample_rate=VAD_SAMPLE_RATE)
        )
        turn_buf = self._seal_turn_buffer()
        self._turn_frames.clear()
        self._state = VoiceState.IDLE
        decision = VADDecision(
            prob=0.0,
            rms=0.0,
            rms_db=-120.0,
            peak_db=-120.0,
            is_speech=False,
            barge_in_confirmed=False,
        )
        return VADEvent(
            event_type=VADEventType.SPEECH_END,
            frame=last_frame,
            decision=decision,
            echo_metrics=self.echo_guard.metrics(),
            turn_buffer=turn_buf,
        )

    def process_frame(
        self,
        frame: AudioFrame,
        *,
        state: VoiceState | None = None,
        headset_profile: bool | None = None,
    ) -> tuple[VADDecision, list[VADEvent]]:
        """Procesa un frame de `512` muestras @ `16 kHz` (`32 ms`) y emite eventos estructurados."""
        if frame.sample_rate != VAD_SAMPLE_RATE:
            raise ValueError(
                f"VoiceActivityPipeline requiere {VAD_SAMPLE_RATE} Hz, recibido {frame.sample_rate}"
            )
        if frame.num_samples != VAD_FRAME_SAMPLES:
            raise ValueError(
                f"VoiceActivityPipeline requiere {VAD_FRAME_SAMPLES} muestras (32 ms), "
                f"recibidas {frame.num_samples}"
            )

        active_state = self._state if state is None else state
        if state is not None and state != self._state:
            self.set_state(state)

        rms, rms_db, peak_db = pcm16_rms_and_peak_db(frame.pcm_s16le)
        prob = self.vad.predict(frame)
        self._pre_roll.append(frame)

        events: list[VADEvent] = []
        holdoff_was_active = False

        if active_state == VoiceState.IDLE:
            holdoff_was_active = self.echo_guard.holdoff.step(1)
            if not holdoff_was_active and not self.echo_guard.holdoff.active:
                self.echo_guard.clear_tts_window()

            if holdoff_was_active:
                std_ok, fast_ok = self.echo_guard.frame_passes_speaking_gate(
                    prob,
                    rms,
                    headset_profile=headset_profile,
                )
                is_speech_frame = std_ok or fast_ok
            else:
                is_speech_frame = prob >= self.idle_speech_prob
                self.echo_guard.update_noise_floor(rms, prob)

            if is_speech_frame:
                self._idle_streak += 1
            else:
                self._idle_streak = 0

            decision = VADDecision(
                prob=prob,
                rms=rms,
                rms_db=rms_db,
                peak_db=peak_db,
                is_speech=is_speech_frame,
                barge_in_confirmed=False,
            )
            metrics = EchoMetrics(
                noise_floor_rms=self.echo_guard.noise_floor_rms,
                tts_rms_window=self.echo_guard.tts_rms_window,
                residual_echo_ratio=self.echo_guard.residual_echo_ratio,
                holdoff_active=holdoff_was_active,
            )

            if self._idle_streak >= self.idle_confirm_frames:
                pre_roll_tuple = tuple(self._pre_roll)
                pre_roll_pcm = b"".join(f.pcm_s16le for f in pre_roll_tuple)
                self._begin_turn_from_frames(
                    pre_roll_tuple,
                    turn_id=frame.turn_id,
                    epoch=frame.epoch,
                    speech_ms=self._idle_streak * VAD_FRAME_DURATION_MS,
                )
                self._state = VoiceState.LISTENING
                events.append(
                    VADEvent(
                        event_type=VADEventType.SPEECH_START,
                        frame=frame,
                        decision=decision,
                        echo_metrics=metrics,
                        pre_roll_frames=pre_roll_tuple,
                        pre_roll_pcm=pre_roll_pcm,
                    )
                )
            return decision, events

        if active_state == VoiceState.LISTENING:
            holdoff_was_active = self.echo_guard.holdoff.step(1)
            if not self._turn_frames:
                self._begin_turn_from_frames(
                    (frame,),
                    turn_id=frame.turn_id,
                    epoch=frame.epoch,
                    speech_ms=0,
                )
            else:
                self._turn_frames.append(frame)

            is_speech_frame = prob >= self.hangover_prob
            if is_speech_frame:
                self._turn_speech_ms += VAD_FRAME_DURATION_MS
                self._utterance_elapsed_ms += self._silence_hangover_ms + VAD_FRAME_DURATION_MS
                self._silence_hangover_ms = 0
            else:
                self._silence_hangover_ms += VAD_FRAME_DURATION_MS

            decision = VADDecision(
                prob=prob,
                rms=rms,
                rms_db=rms_db,
                peak_db=peak_db,
                is_speech=is_speech_frame,
                barge_in_confirmed=False,
            )
            metrics = EchoMetrics(
                noise_floor_rms=self.echo_guard.noise_floor_rms,
                tts_rms_window=self.echo_guard.tts_rms_window,
                residual_echo_ratio=self.echo_guard.residual_echo_ratio,
                holdoff_active=holdoff_was_active,
            )

            events.append(
                VADEvent(
                    event_type=VADEventType.SPEECH_CHUNK,
                    frame=frame,
                    decision=decision,
                    echo_metrics=metrics,
                )
            )

            total_turn_ms = len(self._turn_frames) * VAD_FRAME_DURATION_MS
            hangover_target_ms = (
                self.short_utterance_hangover_ms
                if self._utterance_elapsed_ms < self.short_utterance_limit_ms
                else self.hangover_ms
            )

            if self._silence_hangover_ms >= hangover_target_ms or total_turn_ms >= self.max_turn_ms:
                turn_buf = self._seal_turn_buffer()
                self._turn_frames.clear()
                self._silence_hangover_ms = 0
                self._utterance_elapsed_ms = 0
                self._turn_speech_ms = 0
                self._state = VoiceState.IDLE
                events.append(
                    VADEvent(
                        event_type=VADEventType.SPEECH_END,
                        frame=frame,
                        decision=decision,
                        echo_metrics=metrics,
                        turn_buffer=turn_buf,
                    )
                )

            return decision, events

        if active_state == VoiceState.SPEAKING:
            is_candidate, confirmed = self.echo_guard.evaluate_speaking_barge_in(
                prob,
                rms,
                headset_profile=headset_profile,
            )
            decision = VADDecision(
                prob=prob,
                rms=rms,
                rms_db=rms_db,
                peak_db=peak_db,
                is_speech=is_candidate,
                barge_in_confirmed=confirmed,
            )
            metrics = self.echo_guard.metrics()
            if confirmed:
                pre_roll_tuple = tuple(self._pre_roll)
                pre_roll_pcm = b"".join(f.pcm_s16le for f in pre_roll_tuple)
                self.echo_guard.reset_streaks()
                events.append(
                    VADEvent(
                        event_type=VADEventType.BARGE_IN_CONFIRMED,
                        frame=frame,
                        decision=decision,
                        echo_metrics=metrics,
                        pre_roll_frames=pre_roll_tuple,
                        pre_roll_pcm=pre_roll_pcm,
                    )
                )
            return decision, events

        # TRANSCRIBING, THINKING, INTERRUPTED: mantener métricas/pre-roll sin autodisparo.
        holdoff_was_active = self.echo_guard.holdoff.step(1)
        is_speech_frame = prob >= self.idle_speech_prob
        decision = VADDecision(
            prob=prob,
            rms=rms,
            rms_db=rms_db,
            peak_db=peak_db,
            is_speech=is_speech_frame,
            barge_in_confirmed=False,
        )
        metrics = EchoMetrics(
            noise_floor_rms=self.echo_guard.noise_floor_rms,
            tts_rms_window=self.echo_guard.tts_rms_window,
            residual_echo_ratio=self.echo_guard.residual_echo_ratio,
            holdoff_active=holdoff_was_active,
        )
        return decision, events


__all__ = [
    "DEFAULT_ECHO_HOLDOFF_MS",
    "DEFAULT_HANGOVER_MS",
    "DEFAULT_HANGOVER_PROB",
    "DEFAULT_HEADSET_BARGE_IN_PROB",
    "DEFAULT_HEADSET_CONFIRM_FRAMES",
    "DEFAULT_IDLE_CONFIRM_FRAMES",
    "DEFAULT_IDLE_SPEECH_PROB",
    "DEFAULT_MAX_TURN_MS",
    "DEFAULT_PRE_ROLL_FRAMES",
    "DEFAULT_RESIDUAL_ECHO_RATIO",
    "DEFAULT_SHORT_UTTERANCE_HANGOVER_MS",
    "DEFAULT_SHORT_UTTERANCE_THRESHOLD_MS",
    "DEFAULT_SPEAKER_BARGE_IN_PROB",
    "DEFAULT_SPEAKER_CONFIRM_FRAMES",
    "DEFAULT_SPEAKER_FAST_CONFIRM_FRAMES",
    "DEFAULT_SPEAKER_FAST_PROB",
    "DEFAULT_SPEAKER_FAST_SNR_DB",
    "EchoLeakageGuard",
    "EchoTailHoldoff",
    "FakeVADModel",
    "SileroVADWrapper",
    "VADModelProtocol",
    "VAD_FRAME_DURATION_MS",
    "VAD_FRAME_SAMPLES",
    "VAD_SAMPLE_RATE",
    "VoiceActivityPipeline",
]
