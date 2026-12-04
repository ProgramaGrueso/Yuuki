"""Orquestador de turnos de voz (`TurnController`) con cancelación `< 120 ms` por epoch."""

from __future__ import annotations

import asyncio
import inspect
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from milixita.audio.ring_buffer import (
    DEFAULT_OUTPUT_SAMPLE_RATE,
    EpochAudioRingBuffer,
    pcm16_rms_and_peak_db,
)
from milixita.audio.types import AudioFrame, AudioTurnBuffer, VADDecision, VADEvent, VADEventType
from milixita.audio.vad import VoiceActivityPipeline
from milixita.fsm.machine import MIN_VALID_SPEECH_MS, VoiceStateMachine
from milixita.fsm.states import (
    BargeInTrigger,
    FSMTransitionEvent,
    VocalStyleId,
    VoiceState,
    normalize_barge_in_trigger,
)
from milixita.logging_setup import bind_turn_context, get_logger
from milixita.server.ws_protocol import (
    AudioLevelsPayload,
    ControlEnvelope,
    LlmTokenPayload,
    PrivacySetPayload,
    PrivacyState,
    SttTranscriptPayload,
    TtsCancelOutputPayload,
    TtsChunkMetaPayload,
    VoiceStyleChangedPayload,
    make_envelope,
)


_LOGGER = get_logger("fsm.turn_controller")

DEFAULT_TTS_PACKET_SAMPLES: int = 960  # 40 ms @ 24 kHz
DEFAULT_SYSTEM_PROMPT_ES: str = (
    "Eres Milixita, una asistente personal conversacional por voz en español puro. "
    "Responde de forma natural, clara, cercana y precisa sin inventar hechos."
)

_STYLE_PREFIX_MAX_BUFFER: int = 36
_STYLE_TAG_RE = re.compile(r"^\s*\[\[STYLE:([a-z0-9_]+)\]\]\s*", re.IGNORECASE)
_VALID_STYLE_VALUES: frozenset[str] = frozenset(style.value for style in VocalStyleId)


# ---------------------------------------------------------------------------
# Contratos estructurales locales (`ARCHITECTURE.md` §7.2, sin ciclos)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TranscriptResult:
    """Resultado tipado de transcripción STT en español."""

    text: str
    language: str = "es"
    confidence: float = 1.0
    no_speech_prob: float = 0.0
    duration_ms: int = 0
    is_hallucination: bool = False


@dataclass(frozen=True, slots=True)
class PromptBundle:
    """Paquete de contexto ensamblado para el LLM."""

    system_prompt: str
    messages: list[dict[str, str]]
    estimated_tokens: int
    budget_ratio: float
    should_trigger_consolidation: bool


@dataclass(frozen=True, slots=True)
class StyleDetectionResult:
    """Resultado de detección léxico-gramatical de cambio de estilo."""

    new_style: VocalStyleId | str
    confidence: float
    matched_phrase: str | None = None
    changed: bool = True
    directive: str | None = None


@dataclass(frozen=True, slots=True)
class ChunkPiece:
    """Cláusula lista para síntesis TTS emitida por `ClauseChunkerProtocol`."""

    text: str
    raw_text: str = ""
    chunk_index: int = 0
    style_tag: str | None = None
    is_final: bool = False


@runtime_checkable
class STTEngine(Protocol):
    async def transcribe(
        self,
        pcm_16k_f32: np.ndarray,
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
    ) -> TranscriptResult | Any: ...


@runtime_checkable
class LLMClient(Protocol):
    def stream_chat(
        self,
        messages: list[dict[str, str]],
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
        temperature: float = 0.7,
    ) -> AsyncIterator[str] | Awaitable[AsyncIterator[str]]: ...


@runtime_checkable
class TTSEngine(Protocol):
    def preload_voice_identity(self, identity_id: str) -> None: ...

    def synthesize_clause(
        self,
        text_es: str,
        style_id: str,
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[bytes] | Awaitable[AsyncIterator[bytes]]: ...


@runtime_checkable
class MemoryService(Protocol):
    async def build_prompt_bundle(
        self, session_id: str, user_text: str, vocal_style: str
    ) -> PromptBundle | Any: ...

    async def record_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        turn_id_runtime: int,
        vocal_style: str | None,
    ) -> int: ...

    def enqueue_consolidation_if_needed(self, session_id: str) -> None: ...


@runtime_checkable
class StyleDetectorProtocol(Protocol):
    def detect(
        self,
        text: str,
        current_style: VocalStyleId | str = VocalStyleId.NORMAL,
        previous_style: VocalStyleId | str = VocalStyleId.NORMAL,
    ) -> Any: ...


@runtime_checkable
class ClauseChunkerProtocol(Protocol):
    def feed(self, token: str) -> list[ChunkPiece] | list[Any]: ...
    def flush(self) -> list[ChunkPiece] | list[Any]: ...


@runtime_checkable
class PushClauseChunkerProtocol(Protocol):
    """Compatibilidad estructural con `SpanishClauseChunker.push(token)`."""

    def push(self, token: str) -> list[ChunkPiece] | list[Any]: ...
    def flush(self) -> list[ChunkPiece] | list[Any]: ...


# ---------------------------------------------------------------------------
# Utilidades internas de chunking y filtrado de etiqueta [[STYLE:...]]
# ---------------------------------------------------------------------------


def _parse_style_tag(text: str) -> tuple[VocalStyleId | None, str]:
    """Extrae `[[STYLE:<id>]]` al inicio de `text` si es válido y devuelve `(style, resto)`."""
    match = _STYLE_TAG_RE.match(text)
    if match is None:
        return None, text
    candidate = match.group(1).strip().lower()
    if candidate not in _VALID_STYLE_VALUES:
        return None, text
    return VocalStyleId(candidate), text[match.end() :]


class _StyleTagStreamFilter:
    """Filtro streaming que retiene <= 36 chars solo si el inicio comienza con `[`."""

    def __init__(self) -> None:
        self._resolved = False
        self._buffer = ""
        self.detected_style: VocalStyleId | None = None

    def feed(self, token: str) -> tuple[str, VocalStyleId | None]:
        if self._resolved:
            return token, None
        if not token:
            return "", None

        self._buffer += token
        stripped = self._buffer.lstrip()
        if not stripped:
            if len(self._buffer) >= _STYLE_PREFIX_MAX_BUFFER:
                self._resolved = True
                out = self._buffer
                self._buffer = ""
                return out, None
            return "", None

        # Sin retención si el primer carácter visible no es '['
        if not stripped.startswith("["):
            self._resolved = True
            out = self._buffer
            self._buffer = ""
            return out, None

        if "]]" in self._buffer or "\n" in self._buffer or len(self._buffer) >= _STYLE_PREFIX_MAX_BUFFER:
            style, remainder = _parse_style_tag(self._buffer)
            self._resolved = True
            self._buffer = ""
            if style is not None:
                self.detected_style = style
            return remainder, style

        return "", None

    def flush(self) -> tuple[str, VocalStyleId | None]:
        if self._resolved or not self._buffer:
            self._resolved = True
            self._buffer = ""
            return "", None
        style, remainder = _parse_style_tag(self._buffer)
        self._resolved = True
        self._buffer = ""
        if style is not None:
            self.detected_style = style
        return remainder, style


class BasicClauseChunker:
    """Chunker progresivo español de respaldo compatible con `ClauseChunkerProtocol`."""

    def __init__(self, *, min_first_chars: int = 16, max_chars: int = 240) -> None:
        self.min_first_chars = min_first_chars
        self.max_chars = max_chars
        self._stream_filter = _StyleTagStreamFilter()
        self._buf = ""
        self._chunk_index = 0
        self._pending_style: str | None = None

    def reset(self) -> None:
        self._stream_filter = _StyleTagStreamFilter()
        self._buf = ""
        self._chunk_index = 0
        self._pending_style = None

    @staticmethod
    def _sanitize_tts(text: str) -> str:
        clean = text.replace("**", "").replace("__", "").replace("`", "")
        clean = re.sub(r"^\s*#{1,6}\s+", "", clean, flags=re.MULTILINE)
        clean = re.sub(r"^\s*[-*]\s+", "", clean, flags=re.MULTILINE)
        clean = re.sub(r"https?://\S+", "un enlace", clean)
        return re.sub(r"\s+", " ", clean).strip()

    def _emit_piece(self, raw_segment: str, *, is_final: bool = False) -> list[ChunkPiece]:
        spoken = self._sanitize_tts(raw_segment)
        if not spoken:
            return []
        style = self._pending_style
        self._pending_style = None
        piece = ChunkPiece(
            text=spoken,
            raw_text=raw_segment.strip(),
            chunk_index=self._chunk_index,
            style_tag=style,
            is_final=is_final,
        )
        self._chunk_index += 1
        return [piece]

    def feed(self, token: str) -> list[ChunkPiece]:
        clean_delta, detected = self._stream_filter.feed(token)
        if detected is not None:
            self._pending_style = detected.value
        if not clean_delta:
            return []

        self._buf += clean_delta
        pieces: list[ChunkPiece] = []
        min_len = self.min_first_chars if self._chunk_index == 0 else 45

        while self._buf:
            cut_idx = -1
            for idx, ch in enumerate(self._buf):
                if ch in ".?!\n" and (idx + 1) >= min_len:
                    # Evitar cortar decimales simples \d.\d si ya llegó el siguiente carácter
                    if ch == "." and idx > 0 and self._buf[idx - 1].isdigit():
                        if idx + 1 >= len(self._buf) or self._buf[idx + 1].isdigit():
                            continue
                    cut_idx = idx + 1
                    break
            if cut_idx == -1 and len(self._buf) >= self.max_chars:
                space_idx = self._buf.rfind(" ", 0, self.max_chars)
                cut_idx = space_idx + 1 if space_idx > 0 else self.max_chars

            if cut_idx <= 0:
                break

            segment = self._buf[:cut_idx]
            self._buf = self._buf[cut_idx:]
            pieces.extend(self._emit_piece(segment, is_final=False))
            min_len = 45

        return pieces

    push = feed

    def flush(self) -> list[ChunkPiece]:
        rem, detected = self._stream_filter.flush()
        if detected is not None:
            self._pending_style = detected.value
        if rem:
            self._buf += rem
        if not self._buf.strip():
            self._buf = ""
            return []
        segment = self._buf
        self._buf = ""
        return self._emit_piece(segment, is_final=True)


def _feed_chunker(chunker: ClauseChunkerProtocol | PushClauseChunkerProtocol, token: str) -> list[Any]:
    feed_fn = getattr(chunker, "feed", None)
    if callable(feed_fn):
        return list(feed_fn(token))
    push_fn = getattr(chunker, "push", None)
    if callable(push_fn):
        return list(push_fn(token))
    raise TypeError(f"Chunker incompatible (sin feed ni push): {type(chunker)!r}")


def _extract_chunk_fields(piece: Any) -> tuple[str, str | None]:
    """Extrae `(texto_hablado, style_tag)` tolerando atributos alternativos entre módulos."""
    spoken = (
        getattr(piece, "text_spoken", None)
        or getattr(piece, "spoken_text", None)
        or getattr(piece, "text", None)
        or ""
    )
    style = (
        getattr(piece, "style_tag", None)
        or getattr(piece, "detected_style", None)
        or getattr(piece, "vocal_style", None)
        or getattr(piece, "style_id", None)
    )
    if style is not None:
        style = str(style)
    return str(spoken), style


def _extract_style_decision(
    result: Any,
    current_style: VocalStyleId,
) -> tuple[VocalStyleId | None, float, str | None]:
    """Interpreta el resultado de `StyleDetectorProtocol.detect(...)`."""
    if result is None:
        return None, 0.0, None
    raw_style = (
        getattr(result, "target_style", None)
        or getattr(result, "new_style", None)
        or getattr(result, "style_id", None)
        or getattr(result, "vocal_style", None)
        or getattr(result, "style", None)
    )
    if raw_style is None:
        return None, 0.0, None

    confidence = float(getattr(result, "confidence", 0.0))
    matched_phrase = getattr(result, "matched_phrase", None)
    explicit_changed = getattr(result, "changed", None)
    if explicit_changed is None:
        explicit_changed = getattr(result, "matched", None)

    try:
        resolved = VocalStyleId(str(raw_style))
    except ValueError:
        return None, confidence, matched_phrase

    if explicit_changed is False:
        return None, confidence, matched_phrase
    if confidence < 0.85 and explicit_changed is not True:
        return None, confidence, matched_phrase
    if resolved == current_style:
        return None, confidence, matched_phrase
    return resolved, confidence, matched_phrase


def _call_style_detector(
    detector: StyleDetectorProtocol,
    text_es: str,
    current_style: VocalStyleId,
    previous_style: VocalStyleId,
) -> Any:
    try:
        return detector.detect(
            text_es,
            current_style=current_style,
            previous_style=previous_style,
        )
    except TypeError:
        return detector.detect(text_es, current_style.value, previous_style.value)


def _map_trigger_to_cancel_reason(
    trigger: BargeInTrigger,
) -> Literal["barge_in", "user_stop", "mute", "error"]:
    if trigger is BargeInTrigger.MUTE:
        return "mute"
    if trigger is BargeInTrigger.UI_STOP:
        return "user_stop"
    if trigger is BargeInTrigger.ERROR:
        return "error"
    return "barge_in"


async def _resolve_async_iter(obj: AsyncIterator[Any] | Awaitable[AsyncIterator[Any]]) -> AsyncIterator[Any]:
    if inspect.isawaitable(obj):
        return await obj
    return obj


async def _maybe_await(res: Any) -> None:
    if inspect.isawaitable(res):
        await res


def _drain_queue_o1(queue: asyncio.Queue[Any]) -> int:
    """Vacía una `asyncio.Queue` sin bloqueos en $O(N)$ con `get_nowait`."""
    drained = 0
    while not queue.empty():
        try:
            queue.get_nowait()
            drained += 1
        except asyncio.QueueEmpty:
            break
    return drained


@dataclass(slots=True)
class _ActiveTurnContext:
    """Estado de concurrencia y tareas ligado estrictamente a un `(turn_id, epoch)`."""

    turn_id: int
    epoch: int
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    tts_text_queue: asyncio.Queue[tuple[int, int, str, str, str] | None] = field(
        default_factory=asyncio.Queue
    )
    tts_pcm_queue: asyncio.Queue[tuple[int, bytes, int] | None] = field(
        default_factory=asyncio.Queue
    )
    stt_task: asyncio.Task[Any] | None = None
    llm_task: asyncio.Task[Any] | None = None
    tts_task: asyncio.Task[Any] | None = None
    runner_task: asyncio.Task[Any] | None = None


class TurnController:
    """Coordina voz en tiempo real, FSM, pipeline STT/LLM/TTS, privacidad y barge-in `< 120 ms`."""

    def __init__(
        self,
        *,
        fsm: VoiceStateMachine | None = None,
        vad_pipeline: VoiceActivityPipeline | None = None,
        ring_buffer: EpochAudioRingBuffer | None = None,
        stt: STTEngine | None = None,
        llm: LLMClient | None = None,
        tts: TTSEngine | None = None,
        memory: MemoryService | None = None,
        style_detector: StyleDetectorProtocol | None = None,
        chunker: ClauseChunkerProtocol | PushClauseChunkerProtocol | None = None,
        chunker_factory: Callable[[], ClauseChunkerProtocol | PushClauseChunkerProtocol] | None = None,
        session_id: str = "default-session",
        voice_identity: str = "maple_es_v1",
        privacy: PrivacyState | None = None,
        system_prompt_base: str = DEFAULT_SYSTEM_PROMPT_ES,
        llm_temperature: float = 0.7,
        tts_packet_samples: int = DEFAULT_TTS_PACKET_SAMPLES,
        on_control_event: Callable[[ControlEnvelope], Any] | None = None,
        on_tts_audio: Callable[[AudioFrame], Any] | None = None,
        orchestrator: Any | None = None,
        emit_audio_levels: bool = False,
        audio_levels_interval_ms: float = 40.0,
        wait_for_playback_drain: bool = False,
    ) -> None:
        self.fsm = fsm or VoiceStateMachine()
        if privacy is not None:
            self.privacy = privacy.model_copy()
        elif vad_pipeline is not None:
            self.privacy = PrivacyState(headset_profile=vad_pipeline.echo_guard.headset_profile)
        else:
            self.privacy = PrivacyState()
        self.ring_buffer = ring_buffer or EpochAudioRingBuffer(
            sample_rate=DEFAULT_OUTPUT_SAMPLE_RATE,
            initial_epoch=self.fsm.epoch,
        )
        self.vad_pipeline = vad_pipeline or VoiceActivityPipeline(
            headset_profile=self.privacy.headset_profile
        )
        self.vad_pipeline.set_headset_profile(self.privacy.headset_profile)

        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.memory = memory
        self.style_detector = style_detector
        self._chunker_instance = chunker
        self._chunker_factory = chunker_factory

        self.session_id = session_id
        self.voice_identity = voice_identity
        self.system_prompt_base = system_prompt_base
        self.llm_temperature = float(llm_temperature)
        self.tts_packet_samples = max(1, int(tts_packet_samples))

        self._on_control_event = on_control_event
        self._on_tts_audio = on_tts_audio
        self.orchestrator = orchestrator
        self.emit_audio_levels = bool(emit_audio_levels)
        self.audio_levels_interval_ms = float(audio_levels_interval_ms)
        self.wait_for_playback_drain = bool(wait_for_playback_drain)
        self._last_levels_emit_ms: float = 0.0

        self._active_ctx: _ActiveTurnContext | None = None
        self._persistence_lock = asyncio.Lock()
        self._pending_persistence_tasks: set[asyncio.Task[Any]] = set()
        self._tts_seq: int = 0

        self._fsm_unsub = self.fsm.subscribe(self._on_fsm_transition)

    @property
    def state(self) -> VoiceState:
        return self.fsm.state

    @property
    def active_epoch(self) -> int:
        return self.fsm.epoch

    @property
    def active_turn_id(self) -> int:
        return self.fsm.turn_id

    @property
    def active_tasks(self) -> tuple[asyncio.Task[Any], ...]:
        """Tareas activas del turno en curso (`stt_task`, `llm_task`, `tts_task`, `runner_task`)."""
        ctx = self._active_ctx
        if ctx is None:
            return ()
        tasks = [ctx.stt_task, ctx.llm_task, ctx.tts_task, ctx.runner_task]
        return tuple(t for t in tasks if t is not None)

    def accepts_epoch(self, epoch: int) -> bool:
        """Comprueba en $O(1)$ si un trabajo/token/trama pertenece al epoch activo."""
        return self.fsm.is_valid_epoch(epoch)

    def write_tts_pcm(self, pcm_s16le: bytes, *, epoch: int) -> bool:
        """Escribe PCM TTS al `EpochAudioRingBuffer` descartando en $O(1)$ épocas obsoletas."""
        if not self.fsm.is_valid_epoch(epoch):
            return False
        return self.ring_buffer.write(pcm_s16le, epoch)

    def _make_chunker(self) -> ClauseChunkerProtocol | PushClauseChunkerProtocol:
        if self._chunker_factory is not None:
            return self._chunker_factory()
        if self._chunker_instance is not None:
            reset_fn = getattr(self._chunker_instance, "reset", None)
            if callable(reset_fn):
                reset_fn()
            return self._chunker_instance
        return BasicClauseChunker()

    def _on_fsm_transition(self, event: FSMTransitionEvent) -> None:
        if self._on_control_event is None:
            return
        env = event.to_envelope()
        res = self._on_control_event(env)
        if inspect.isawaitable(res):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                if inspect.iscoroutine(res):
                    res.close()
                return
            task = loop.create_task(res)
            self._pending_persistence_tasks.add(task)
            task.add_done_callback(self._pending_persistence_tasks.discard)

    async def _emit_control(
        self,
        msg_type: str,
        payload: Any,
        *,
        epoch: int,
        turn_id: int,
    ) -> None:
        if self._on_control_event is None:
            return
        env = make_envelope(msg_type, payload, epoch=epoch, turn_id=turn_id)
        await _maybe_await(self._on_control_event(env))

    async def _emit_tts_audio_packets(
        self,
        pcm_s16le: bytes,
        *,
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
    ) -> None:
        if self._on_tts_audio is None or not pcm_s16le:
            return
        packet_bytes = self.tts_packet_samples * 2
        mv = memoryview(pcm_s16le)
        for offset in range(0, len(mv), packet_bytes):
            if cancel_event.is_set() or not self.fsm.is_valid_epoch(epoch):
                return
            chunk = bytes(mv[offset : offset + packet_bytes])
            seq = self._tts_seq
            self._tts_seq += 1
            frame = AudioFrame(
                pcm_s16le=chunk,
                sample_rate=self.ring_buffer.sample_rate,
                turn_id=turn_id,
                epoch=epoch,
                seq=seq,
            )
            await _maybe_await(self._on_tts_audio(frame))

    async def set_vocal_style(
        self,
        style_id: VocalStyleId | str,
        *,
        trigger: Literal["ui_manual", "natural_intent", "llm_implicit", "session_restore"] = "ui_manual",
        confidence: float = 1.0,
        matched_phrase: str | None = None,
    ) -> VocalStyleId:
        """Cambia `vocal_style` en caliente y notifica `voice.style_changed`."""
        prev, new = self.fsm.set_vocal_style(style_id)
        if new != prev:
            await self._emit_control(
                "voice.style_changed",
                VoiceStyleChangedPayload(
                    voice_identity=self.voice_identity,
                    previous_style=prev,
                    new_style=new,
                    trigger=trigger,
                    confidence=min(1.0, max(0.0, float(confidence))),
                    matched_phrase=matched_phrase,
                ),
                epoch=self.fsm.epoch,
                turn_id=self.fsm.turn_id,
            )
        return new

    async def update_privacy(self, patch: PrivacySetPayload) -> PrivacyState:
        """Aplica cambios atómicos de privacidad, perfil acústico y mute inmediato."""
        data = patch.model_dump(exclude_none=True)
        for field_name, value in data.items():
            setattr(self.privacy, field_name, value)

        if "headset_profile" in data:
            self.vad_pipeline.set_headset_profile(self.privacy.headset_profile)

        if self.privacy.mic_muted and self.fsm.state == VoiceState.LISTENING:
            self.vad_pipeline.reset()
            self.fsm.transition(VoiceState.IDLE, reason="privacy:mic_muted")

        if self.privacy.speaker_muted and self.fsm.state == VoiceState.SPEAKING:
            await self.trigger_barge_in(BargeInTrigger.MUTE, preserve_listening=False)

        await self._emit_control(
            "privacy.state",
            self.privacy,
            epoch=self.fsm.epoch,
            turn_id=self.fsm.turn_id,
        )
        return self.privacy.model_copy()

    async def process_audio_frame(
        self,
        frame: AudioFrame,
    ) -> tuple[VADDecision | None, list[VADEvent]]:
        """Procesa un frame de entrada (`512` muestras @ `16 kHz`) conduciendo VAD + FSM."""
        if self.privacy.mic_muted:
            return None, []

        decision, events = self.vad_pipeline.process_frame(
            frame,
            state=self.fsm.state,
            headset_profile=self.privacy.headset_profile,
        )

        if self.emit_audio_levels and self._on_control_event is not None:
            now_ms = time.monotonic() * 1000.0
            if (now_ms - self._last_levels_emit_ms) >= self.audio_levels_interval_ms:
                self._last_levels_emit_ms = now_ms
                tts_rms = self.vad_pipeline.echo_guard.tts_rms_window
                tts_db = -120.0 if tts_rms <= 1e-6 else max(-120.0, 20.0 * float(np.log10(tts_rms)))
                await self._emit_control(
                    "audio.levels",
                    AudioLevelsPayload(
                        mic_rms_db=decision.rms_db,
                        mic_peak_db=decision.peak_db,
                        tts_rms_db=tts_db,
                        vad_prob=decision.prob,
                        aec_active=self.privacy.aec_node_active,
                        out_buffer_ms=self.ring_buffer.buffered_ms,
                    ),
                    epoch=self.fsm.epoch,
                    turn_id=self.fsm.turn_id,
                )

        for ev in events:
            if ev.event_type == VADEventType.SPEECH_START:
                if self.fsm.state == VoiceState.IDLE and not self.privacy.mic_muted:
                    self.fsm.on_speech_start(
                        mic_muted=self.privacy.mic_muted,
                        reason="vad_speech_start",
                    )
                    self.vad_pipeline.set_state(
                        VoiceState.LISTENING,
                        turn_id=self.fsm.turn_id,
                        epoch=self.fsm.epoch,
                    )
            elif ev.event_type == VADEventType.SPEECH_END and ev.turn_buffer is not None:
                if self.fsm.state == VoiceState.LISTENING:
                    if ev.turn_buffer.speech_ms < MIN_VALID_SPEECH_MS:
                        self.fsm.on_speech_end(
                            speech_ms=ev.turn_buffer.speech_ms,
                            reason="vad_speech_end",
                        )
                        self.vad_pipeline.set_state(VoiceState.IDLE)
                    else:
                        pinned_buf = AudioTurnBuffer(
                            turn_id=self.fsm.turn_id,
                            epoch=self.fsm.epoch,
                            sample_rate=ev.turn_buffer.sample_rate,
                            pcm_s16le=ev.turn_buffer.pcm_s16le,
                            duration_ms=ev.turn_buffer.duration_ms,
                            speech_ms=ev.turn_buffer.speech_ms,
                            pre_roll_ms=ev.turn_buffer.pre_roll_ms,
                        )
                        self.start_turn(pinned_buf)
            elif ev.event_type == VADEventType.BARGE_IN_CONFIRMED:
                if self.fsm.state == VoiceState.SPEAKING:
                    await self.trigger_barge_in(
                        BargeInTrigger.VOICE,
                        preserve_listening=True,
                        pre_roll_frames=ev.pre_roll_frames,
                    )

        return decision, events

    def start_turn(self, turn_buffer: AudioTurnBuffer) -> asyncio.Task[None]:
        """Inicia la ejecución asíncrona no bloqueante de un turno sellado."""
        if self.privacy.mic_muted:
            if self.fsm.state == VoiceState.LISTENING:
                self.fsm.transition(VoiceState.IDLE, reason="privacy:mic_muted")
                self.vad_pipeline.set_state(VoiceState.IDLE)
            noop = asyncio.create_task(asyncio.sleep(0))
            return noop

        if turn_buffer.speech_ms < MIN_VALID_SPEECH_MS:
            if self.fsm.state == VoiceState.LISTENING:
                self.fsm.on_speech_end(
                    speech_ms=turn_buffer.speech_ms,
                    reason="vad_speech_end",
                )
                self.vad_pipeline.set_state(VoiceState.IDLE)
            noop = asyncio.create_task(asyncio.sleep(0))
            return noop

        if self.fsm.state == VoiceState.IDLE:
            self.fsm.on_speech_start(mic_muted=self.privacy.mic_muted, reason="turn_buffer_start")
        if self.fsm.state == VoiceState.LISTENING:
            self.fsm.on_speech_end(
                speech_ms=turn_buffer.speech_ms,
                reason="vad_speech_end",
            )
            self.vad_pipeline.set_state(VoiceState.TRANSCRIBING)

        ctx = _ActiveTurnContext(
            turn_id=self.fsm.turn_id,
            epoch=self.fsm.epoch,
        )
        self._active_ctx = ctx
        ctx.runner_task = asyncio.create_task(
            self._execute_turn(ctx, turn_buffer),
            name=f"milixita-turn-{ctx.turn_id}-ep-{ctx.epoch}",
        )
        return ctx.runner_task

    async def run_turn(self, turn_buffer: AudioTurnBuffer) -> None:
        """Ejecuta un turno completo y espera su término o cancelación limpia por barge-in."""
        task = self.start_turn(turn_buffer)
        try:
            await task
        except asyncio.CancelledError:
            return

    async def _run_llm_producer(
        self,
        ctx: _ActiveTurnContext,
        messages: list[dict[str, str]],
        chunker: ClauseChunkerProtocol | PushClauseChunkerProtocol,
        speak_enabled: bool,
        assistant_parts: list[str],
    ) -> None:
        assert self.llm is not None
        stream_filter = _StyleTagStreamFilter()
        token_chunk_idx = 0
        t_start = time.perf_counter()
        first_visible_ms: float | None = None
        stream_iter: AsyncIterator[str] | None = None

        try:
            stream_iter = await _resolve_async_iter(
                self.llm.stream_chat(
                    messages,
                    ctx.turn_id,
                    ctx.epoch,
                    ctx.cancel_event,
                    self.llm_temperature,
                )
            )

            async for raw_token in stream_iter:
                if ctx.cancel_event.is_set() or not self.fsm.is_valid_epoch(ctx.epoch):
                    break
                if not raw_token:
                    continue

                display_delta, filter_style = stream_filter.feed(raw_token)
                if filter_style is not None and filter_style != self.fsm.vocal_style:
                    await self.set_vocal_style(filter_style, trigger="llm_implicit")

                if display_delta:
                    if first_visible_ms is None:
                        first_visible_ms = (time.perf_counter() - t_start) * 1000.0
                    assistant_parts.append(display_delta)
                    await self._emit_control(
                        "llm.token",
                        LlmTokenPayload(
                            delta=display_delta,
                            chunk_index=token_chunk_idx,
                            is_done=False,
                            ttft_ms=first_visible_ms if token_chunk_idx == 0 else None,
                        ),
                        epoch=ctx.epoch,
                        turn_id=ctx.turn_id,
                    )
                    token_chunk_idx += 1

                if speak_enabled:
                    pieces = _feed_chunker(chunker, raw_token)
                    for piece in pieces:
                        if ctx.cancel_event.is_set() or not self.fsm.is_valid_epoch(ctx.epoch):
                            break
                        spoken_text, piece_style = _extract_chunk_fields(piece)
                        if piece_style is not None:
                            try:
                                resolved_style = VocalStyleId(piece_style)
                            except ValueError:
                                resolved_style = None
                            if resolved_style is not None and resolved_style != self.fsm.vocal_style:
                                await self.set_vocal_style(resolved_style, trigger="llm_implicit")
                        if spoken_text.strip():
                            await ctx.tts_text_queue.put(
                                (
                                    ctx.epoch,
                                    getattr(piece, "chunk_index", token_chunk_idx),
                                    spoken_text,
                                    self.fsm.vocal_style.value,
                                    "llm_tag" if stream_filter.detected_style else "default",
                                )
                            )

            if not ctx.cancel_event.is_set() and self.fsm.is_valid_epoch(ctx.epoch):
                rem_delta, rem_style = stream_filter.flush()
                if rem_style is not None and rem_style != self.fsm.vocal_style:
                    await self.set_vocal_style(rem_style, trigger="llm_implicit")
                if rem_delta:
                    if first_visible_ms is None:
                        first_visible_ms = (time.perf_counter() - t_start) * 1000.0
                    assistant_parts.append(rem_delta)
                    await self._emit_control(
                        "llm.token",
                        LlmTokenPayload(
                            delta=rem_delta,
                            chunk_index=token_chunk_idx,
                            is_done=False,
                            ttft_ms=first_visible_ms if token_chunk_idx == 0 else None,
                        ),
                        epoch=ctx.epoch,
                        turn_id=ctx.turn_id,
                    )
                    token_chunk_idx += 1

                elapsed_s = max(time.perf_counter() - t_start, 1e-6)
                await self._emit_control(
                    "llm.token",
                    LlmTokenPayload(
                        delta="",
                        chunk_index=token_chunk_idx,
                        is_done=True,
                        finish_reason="stop",
                        tok_per_sec=round(token_chunk_idx / elapsed_s, 2),
                    ),
                    epoch=ctx.epoch,
                    turn_id=ctx.turn_id,
                )

                if speak_enabled:
                    for piece in chunker.flush():
                        if ctx.cancel_event.is_set() or not self.fsm.is_valid_epoch(ctx.epoch):
                            break
                        spoken_text, piece_style = _extract_chunk_fields(piece)
                        if piece_style is not None:
                            try:
                                resolved_style = VocalStyleId(piece_style)
                            except ValueError:
                                resolved_style = None
                            if resolved_style is not None and resolved_style != self.fsm.vocal_style:
                                await self.set_vocal_style(resolved_style, trigger="llm_implicit")
                        if spoken_text.strip():
                            await ctx.tts_text_queue.put(
                                (
                                    ctx.epoch,
                                    getattr(piece, "chunk_index", token_chunk_idx),
                                    spoken_text,
                                    self.fsm.vocal_style.value,
                                    "llm_tag" if stream_filter.detected_style else "default",
                                )
                            )
        finally:
            if stream_iter is not None:
                aclose = getattr(stream_iter, "aclose", None)
                if callable(aclose):
                    try:
                        await _maybe_await(aclose())
                    except asyncio.CancelledError:
                        if speak_enabled:
                            ctx.tts_text_queue.put_nowait(None)
                        raise
                    except Exception:
                        pass
            if speak_enabled:
                ctx.tts_text_queue.put_nowait(None)

    async def _run_tts_consumer(
        self,
        ctx: _ActiveTurnContext,
        *,
        initial_style_source: Literal["default", "intent", "llm_tag", "ui"],
    ) -> None:
        assert self.tts is not None
        meta_idx = 0
        playback_started_at: float | None = None
        emitted_audio_s: float = 0.0

        while True:
            if ctx.cancel_event.is_set() or not self.fsm.is_valid_epoch(ctx.epoch):
                break

            item = await ctx.tts_text_queue.get()
            if item is None:
                break

            item_epoch, _clause_idx, text_spoken, style_id, item_style_source = item
            if item_epoch != ctx.epoch or not self.fsm.is_valid_epoch(item_epoch):
                continue
            if ctx.cancel_event.is_set():
                break

            effective_source: Literal["default", "intent", "llm_tag", "ui"] = (
                "llm_tag"
                if item_style_source == "llm_tag"
                else initial_style_source
            )
            await self._emit_control(
                "tts.chunk_meta",
                TtsChunkMetaPayload(
                    chunk_index=meta_idx,
                    text_spoken=text_spoken,
                    vocal_style=VocalStyleId(style_id),
                    style_source=effective_source,
                    gain_db=0.0,
                    sample_rate=self.ring_buffer.sample_rate,
                ),
                epoch=ctx.epoch,
                turn_id=ctx.turn_id,
            )
            meta_idx += 1

            synth_iter: AsyncIterator[bytes] | None = None
            try:
                synth_iter = await _resolve_async_iter(
                    self.tts.synthesize_clause(
                        text_es=text_spoken,
                        style_id=style_id,
                        turn_id=ctx.turn_id,
                        epoch=ctx.epoch,
                        cancel_event=ctx.cancel_event,
                    )
                )
                async for pcm_bytes in synth_iter:
                    if ctx.cancel_event.is_set() or not self.fsm.is_valid_epoch(ctx.epoch):
                        break
                    if not pcm_bytes:
                        continue
                    if self.privacy.speaker_muted:
                        continue

                    self.vad_pipeline.notify_tts_pcm(pcm_bytes)

                    if self.fsm.state == VoiceState.THINKING:
                        self.fsm.on_first_tts_ready(epoch=ctx.epoch, reason="first_tts_audio_ready")
                        self.vad_pipeline.set_state(VoiceState.SPEAKING)

                    if not self.ring_buffer.write(pcm_bytes, ctx.epoch):
                        break

                    ctx.tts_pcm_queue.put_nowait((ctx.epoch, pcm_bytes, meta_idx - 1))
                    # Consumir inmediatamente al sink callback para mantener latencia mínima
                    try:
                        drained_item = ctx.tts_pcm_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        drained_item = None
                    if drained_item is not None and self.fsm.is_valid_epoch(drained_item[0]):
                        if playback_started_at is None:
                            playback_started_at = time.monotonic()
                        emitted_audio_s += len(drained_item[1]) / float(
                            2 * max(self.ring_buffer.sample_rate, 1)
                        )
                        await self._emit_tts_audio_packets(
                            drained_item[1],
                            turn_id=ctx.turn_id,
                            epoch=ctx.epoch,
                            cancel_event=ctx.cancel_event,
                        )
            finally:
                if synth_iter is not None:
                    aclose = getattr(synth_iter, "aclose", None)
                    if callable(aclose):
                        try:
                            await _maybe_await(aclose())
                        except asyncio.CancelledError:
                            raise
                        except Exception:
                            pass

        if (
            self.wait_for_playback_drain
            and playback_started_at is not None
            and not ctx.cancel_event.is_set()
            and self.fsm.is_valid_epoch(ctx.epoch)
        ):
            elapsed_s = time.monotonic() - playback_started_at
            remaining_s = emitted_audio_s - elapsed_s
            if remaining_s > 0.0:
                try:
                    await asyncio.wait_for(ctx.cancel_event.wait(), timeout=remaining_s)
                except TimeoutError:
                    pass

    async def _persist_turn_and_consolidate(
        self,
        *,
        user_text: str,
        assistant_text: str,
        turn_id: int,
        user_style: str,
        assistant_style: str,
    ) -> None:
        if self.memory is None or self.privacy.incognito_session:
            return
        async with self._persistence_lock:
            await self.memory.record_turn(
                self.session_id,
                "user",
                user_text,
                turn_id,
                user_style,
            )
            if assistant_text.strip():
                await self.memory.record_turn(
                    self.session_id,
                    "assistant",
                    assistant_text,
                    turn_id,
                    assistant_style,
                )
            if not self.privacy.memory_capture_paused:
                self.memory.enqueue_consolidation_if_needed(self.session_id)

    async def _execute_turn(self, ctx: _ActiveTurnContext, turn_buffer: AudioTurnBuffer) -> None:
        with bind_turn_context(turn_id=ctx.turn_id, epoch=ctx.epoch, component="turn_controller"):
            try:
                if self.stt is None:
                    if self.fsm.is_valid_epoch(ctx.epoch) and self.fsm.state == VoiceState.TRANSCRIBING:
                        self.fsm.transition(VoiceState.IDLE, reason="stt_unconfigured")
                        self.vad_pipeline.set_state(VoiceState.IDLE)
                    return

                # 1. STT
                ctx.stt_task = asyncio.create_task(
                    self.stt.transcribe(
                        turn_buffer.to_float32(),
                        ctx.turn_id,
                        ctx.epoch,
                        ctx.cancel_event,
                    ),
                    name=f"milixita-stt-{ctx.turn_id}-{ctx.epoch}",
                )
                transcript = await ctx.stt_task
                if ctx.cancel_event.is_set() or not self.fsm.is_valid_epoch(ctx.epoch):
                    return

                text_es = str(getattr(transcript, "text", "") or "").strip()
                language = str(getattr(transcript, "language", "es") or "es")
                confidence = float(getattr(transcript, "confidence", 1.0))
                no_speech_prob = float(getattr(transcript, "no_speech_prob", 0.0))
                duration_ms = int(getattr(transcript, "duration_ms", turn_buffer.duration_ms))
                is_hallucination = bool(getattr(transcript, "is_hallucination", False))

                await self._emit_control(
                    "stt.transcript",
                    SttTranscriptPayload(
                        is_final=True,
                        text=text_es,
                        language=language,
                        confidence=min(1.0, max(0.0, confidence)),
                        duration_ms=max(0, duration_ms),
                        no_speech_prob=min(1.0, max(0.0, no_speech_prob)),
                    ),
                    epoch=ctx.epoch,
                    turn_id=ctx.turn_id,
                )

                is_valid = bool(text_es) and not is_hallucination
                if self.fsm.state == VoiceState.TRANSCRIBING:
                    self.fsm.on_stt_completed(
                        text=text_es,
                        is_valid=is_valid,
                        reason="stt_completed",
                    )
                if not is_valid:
                    self.vad_pipeline.set_state(VoiceState.IDLE)
                    return
                self.vad_pipeline.set_state(VoiceState.THINKING)

                await self._execute_from_thinking(
                    ctx,
                    text_es=text_es,
                    speak_response=True,
                )
            except asyncio.CancelledError:
                _LOGGER.debug("Turno cancelado limpiamente por barge-in")
                raise
            finally:
                if self._active_ctx is ctx:
                    self._active_ctx = None

    async def _stream_static_response(
        self,
        ctx: _ActiveTurnContext,
        response_text: str,
        *,
        chunker: ClauseChunkerProtocol | PushClauseChunkerProtocol,
        speak_enabled: bool,
        initial_style_source: Literal["default", "intent", "llm_tag", "ui"],
    ) -> None:
        t_start = time.perf_counter()
        await self._emit_control(
            "llm.token",
            LlmTokenPayload(
                delta=response_text,
                chunk_index=0,
                is_done=False,
                ttft_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            ),
            epoch=ctx.epoch,
            turn_id=ctx.turn_id,
        )
        await self._emit_control(
            "llm.token",
            LlmTokenPayload(
                delta="",
                chunk_index=1,
                is_done=True,
                finish_reason="stop",
                tok_per_sec=None,
            ),
            epoch=ctx.epoch,
            turn_id=ctx.turn_id,
        )
        if not speak_enabled or self.tts is None:
            return

        ctx.tts_task = asyncio.create_task(
            self._run_tts_consumer(ctx, initial_style_source=initial_style_source),
            name=f"milixita-tts-{ctx.turn_id}-{ctx.epoch}",
        )
        try:
            pieces = _feed_chunker(chunker, response_text)
            pieces.extend(chunker.flush())
            for idx, piece in enumerate(pieces):
                if ctx.cancel_event.is_set() or not self.fsm.is_valid_epoch(ctx.epoch):
                    break
                spoken_text, _piece_style = _extract_chunk_fields(piece)
                if spoken_text.strip():
                    await ctx.tts_text_queue.put(
                        (
                            ctx.epoch,
                            getattr(piece, "chunk_index", idx),
                            spoken_text,
                            self.fsm.vocal_style.value,
                            "default",
                        )
                    )
        finally:
            ctx.tts_text_queue.put_nowait(None)

        await ctx.tts_task

    async def _execute_from_thinking(
        self,
        ctx: _ActiveTurnContext,
        *,
        text_es: str,
        speak_response: bool,
        persist_memory: bool = True,
    ) -> None:
        # 2. StyleIntentDetector pre-LLM (< 1 ms)
        initial_style_source: Literal["default", "intent", "llm_tag", "ui"] = "default"
        if self.style_detector is not None:
            raw_match = _call_style_detector(
                self.style_detector,
                text_es,
                self.fsm.vocal_style,
                self.fsm.previous_style,
            )
            new_style, det_conf, matched_phrase = _extract_style_decision(
                raw_match,
                self.fsm.vocal_style,
            )
            if new_style is not None:
                await self.set_vocal_style(
                    new_style,
                    trigger="natural_intent",
                    confidence=det_conf,
                    matched_phrase=matched_phrase,
                )
                initial_style_source = "intent"

        user_turn_style = self.fsm.vocal_style.value
        speak_enabled = bool(speak_response) and (self.tts is not None) and (not self.privacy.speaker_muted)

        # Fast-path < 1 ms para consultas/cancelaciones de tareas delegadas
        if self.orchestrator is not None:
            fast_handler = getattr(self.orchestrator, "handle_voice_fast_command", None)
            if callable(fast_handler):
                fast_result = await fast_handler(text_es)
                if fast_result is not None and getattr(fast_result, "matched", False):
                    fast_reply = str(getattr(fast_result, "response_es", "")).strip()
                    if fast_reply:
                        chunker = self._make_chunker()
                        await self._stream_static_response(
                            ctx,
                            fast_reply,
                            chunker=chunker,
                            speak_enabled=speak_enabled,
                            initial_style_source=initial_style_source,
                        )
                        if ctx.cancel_event.is_set() or not self.fsm.is_valid_epoch(ctx.epoch):
                            return
                        if self.fsm.state == VoiceState.SPEAKING:
                            self.fsm.on_playback_drained(epoch=ctx.epoch, reason="playback_drained")
                            self.vad_pipeline.set_state(VoiceState.IDLE)
                        elif self.fsm.state == VoiceState.THINKING:
                            self.fsm.transition(
                                VoiceState.IDLE,
                                reason="fast_command_complete",
                                expected_epoch=ctx.epoch,
                            )
                            self.vad_pipeline.set_state(VoiceState.IDLE)
                        if self._active_ctx is ctx:
                            self._active_ctx = None
                        if persist_memory:
                            await self._persist_turn_and_consolidate(
                                user_text=text_es,
                                assistant_text=fast_reply,
                                turn_id=ctx.turn_id,
                                user_style=user_turn_style,
                                assistant_style=self.fsm.vocal_style.value,
                            )
                        return

        # 3. MemoryService.build_prompt_bundle
        if self.memory is not None:
            bundle = await self.memory.build_prompt_bundle(
                self.session_id,
                text_es,
                user_turn_style,
            )
            messages = list(bundle.messages)
        else:
            messages = [
                {"role": "system", "content": self.system_prompt_base},
                {"role": "user", "content": text_es},
            ]

        if ctx.cancel_event.is_set() or not self.fsm.is_valid_epoch(ctx.epoch):
            return

        # 4. LLM stream SSE -> SpanishClauseChunker -> TTS synthesize_clause
        if self.llm is None:
            if self.fsm.state == VoiceState.THINKING:
                self.fsm.transition(VoiceState.IDLE, reason="llm_unconfigured", expected_epoch=ctx.epoch)
                self.vad_pipeline.set_state(VoiceState.IDLE)
            return

        chunker = self._make_chunker()
        assistant_parts: list[str] = []

        ctx.llm_task = asyncio.create_task(
            self._run_llm_producer(ctx, messages, chunker, speak_enabled, assistant_parts),
            name=f"milixita-llm-{ctx.turn_id}-{ctx.epoch}",
        )
        if speak_enabled:
            ctx.tts_task = asyncio.create_task(
                self._run_tts_consumer(ctx, initial_style_source=initial_style_source),
                name=f"milixita-tts-{ctx.turn_id}-{ctx.epoch}",
            )
            await asyncio.gather(ctx.llm_task, ctx.tts_task)
        else:
            await ctx.llm_task

        if ctx.cancel_event.is_set() or not self.fsm.is_valid_epoch(ctx.epoch):
            return

        assistant_text = "".join(assistant_parts)

        # 5. Cierre de turno en FSM antes de persistir memoria para no bloquear nuevo turno
        if self.fsm.state == VoiceState.SPEAKING:
            self.fsm.on_playback_drained(epoch=ctx.epoch, reason="playback_drained")
            self.vad_pipeline.set_state(VoiceState.IDLE)
        elif self.fsm.state == VoiceState.THINKING:
            self.fsm.transition(
                VoiceState.IDLE,
                reason="silent_response_complete",
                expected_epoch=ctx.epoch,
            )
            self.vad_pipeline.set_state(VoiceState.IDLE)

        if self._active_ctx is ctx:
            self._active_ctx = None

        if persist_memory:
            await self._persist_turn_and_consolidate(
                user_text=text_es,
                assistant_text=assistant_text,
                turn_id=ctx.turn_id,
                user_style=user_turn_style,
                assistant_style=self.fsm.vocal_style.value,
            )

    def _enter_thinking_from_idle(self, text_es: str, *, reason: str) -> _ActiveTurnContext:
        self.fsm.on_speech_start(mic_muted=False, reason=reason)
        self.fsm.on_speech_end(speech_ms=MIN_VALID_SPEECH_MS, reason=reason)
        self.fsm.on_stt_completed(text=text_es, is_valid=True, reason=reason)
        self.vad_pipeline.set_state(VoiceState.THINKING)
        ctx = _ActiveTurnContext(turn_id=self.fsm.turn_id, epoch=self.fsm.epoch)
        self._active_ctx = ctx
        return ctx

    def submit_text_turn(
        self,
        text_es: str,
        *,
        speak_response: bool = True,
    ) -> asyncio.Task[None]:
        """Inyecta un turno escrito desde `THINKING` sin pasar por STT."""
        cleaned = (text_es or "").strip()
        if not cleaned:
            return asyncio.create_task(asyncio.sleep(0))

        async def _run_text_pipeline(ctx: _ActiveTurnContext | None) -> None:
            active_ctx = ctx
            try:
                if active_ctx is None:
                    if self.fsm.state in (
                        VoiceState.TRANSCRIBING,
                        VoiceState.THINKING,
                        VoiceState.SPEAKING,
                        VoiceState.LISTENING,
                    ):
                        await self.trigger_barge_in(BargeInTrigger.UI_STOP, preserve_listening=False)
                    if self.fsm.state != VoiceState.IDLE:
                        return
                    active_ctx = self._enter_thinking_from_idle(cleaned, reason="chat_text_turn")
                    active_ctx.runner_task = asyncio.current_task()

                with bind_turn_context(
                    turn_id=active_ctx.turn_id,
                    epoch=active_ctx.epoch,
                    component="turn_controller",
                ):
                    await self._execute_from_thinking(
                        active_ctx,
                        text_es=cleaned,
                        speak_response=speak_response,
                        persist_memory=True,
                    )
            except asyncio.CancelledError:
                _LOGGER.debug("Turno de texto cancelado limpiamente por barge-in")
                raise
            finally:
                if active_ctx is not None and self._active_ctx is active_ctx:
                    self._active_ctx = None

        if self.fsm.state == VoiceState.IDLE:
            ctx = self._enter_thinking_from_idle(cleaned, reason="chat_text_turn")
            ctx.runner_task = asyncio.create_task(
                _run_text_pipeline(ctx),
                name=f"milixita-text-turn-{ctx.turn_id}-ep-{ctx.epoch}",
            )
            return ctx.runner_task

        return asyncio.create_task(
            _run_text_pipeline(None),
            name="milixita-text-turn-deferred",
        )

    async def handle_ptt_action(self, action: Literal["press", "release"]) -> VoiceState:
        """Maneja `voice.ptt_action` (`press` / `release`) respetando `mic_muted` y `epoch`."""
        if action == "press":
            if self.privacy.mic_muted:
                return self.fsm.state
            if self.fsm.state in (
                VoiceState.TRANSCRIBING,
                VoiceState.THINKING,
                VoiceState.SPEAKING,
            ):
                await self.trigger_barge_in(BargeInTrigger.PTT, preserve_listening=False)
            if self.fsm.state == VoiceState.IDLE and not self.privacy.mic_muted:
                ev = self.fsm.on_speech_start(
                    mic_muted=self.privacy.mic_muted,
                    reason="ptt_press",
                )
                self.vad_pipeline.set_state(
                    VoiceState.LISTENING,
                    turn_id=ev.turn_id,
                    epoch=ev.epoch,
                )
            return self.fsm.state

        if action == "release":
            if self.fsm.state == VoiceState.LISTENING:
                ev = self.vad_pipeline.force_end_turn()
                if (
                    ev is not None
                    and ev.turn_buffer is not None
                    and ev.turn_buffer.speech_ms >= MIN_VALID_SPEECH_MS
                ):
                    pinned_buf = AudioTurnBuffer(
                        turn_id=self.fsm.turn_id,
                        epoch=self.fsm.epoch,
                        sample_rate=ev.turn_buffer.sample_rate,
                        pcm_s16le=ev.turn_buffer.pcm_s16le,
                        duration_ms=ev.turn_buffer.duration_ms,
                        speech_ms=ev.turn_buffer.speech_ms,
                        pre_roll_ms=ev.turn_buffer.pre_roll_ms,
                    )
                    self.start_turn(pinned_buf)
                else:
                    self.fsm.on_speech_end(speech_ms=0, reason="ptt_release_short")
                    self.vad_pipeline.set_state(VoiceState.IDLE)
            return self.fsm.state

        raise ValueError(f"Acción PTT inválida: {action!r}")

    def speak_notice(self, text_es: str) -> asyncio.Task[None]:
        """Pronuncia un aviso breve del sistema si la FSM está en `IDLE` (sujeto a barge-in)."""
        cleaned = (text_es or "").strip()
        if (
            not cleaned
            or self.fsm.state != VoiceState.IDLE
            or self.tts is None
            or self.privacy.speaker_muted
        ):
            return asyncio.create_task(asyncio.sleep(0))

        ctx = self._enter_thinking_from_idle(cleaned, reason="agent_voice_notice")

        async def _run_notice() -> None:
            with bind_turn_context(
                turn_id=ctx.turn_id,
                epoch=ctx.epoch,
                component="turn_controller",
            ):
                try:
                    chunker = self._make_chunker()
                    await self._stream_static_response(
                        ctx,
                        cleaned,
                        chunker=chunker,
                        speak_enabled=True,
                        initial_style_source="default",
                    )
                    if ctx.cancel_event.is_set() or not self.fsm.is_valid_epoch(ctx.epoch):
                        return
                    if self.fsm.state == VoiceState.SPEAKING:
                        self.fsm.on_playback_drained(epoch=ctx.epoch, reason="playback_drained")
                        self.vad_pipeline.set_state(VoiceState.IDLE)
                    elif self.fsm.state == VoiceState.THINKING:
                        self.fsm.transition(
                            VoiceState.IDLE,
                            reason="notice_complete",
                            expected_epoch=ctx.epoch,
                        )
                        self.vad_pipeline.set_state(VoiceState.IDLE)
                except asyncio.CancelledError:
                    _LOGGER.debug("Aviso de voz cancelado por barge-in")
                    raise
                finally:
                    if self._active_ctx is ctx:
                        self._active_ctx = None

        ctx.runner_task = asyncio.create_task(
            _run_notice(),
            name=f"milixita-notice-{ctx.turn_id}-ep-{ctx.epoch}",
        )
        return ctx.runner_task

    async def trigger_barge_in(
        self,
        trigger: BargeInTrigger | str,
        preserve_listening: bool = True,
        *,
        pre_roll_frames: tuple[AudioFrame, ...] | None = None,
    ) -> float:
        """Ejecuta corte atómico de barge-in y devuelve la latencia medida en ms (`< 120 ms`)."""
        t0 = time.perf_counter()
        trig = normalize_barge_in_trigger(trigger)
        old_epoch = self.fsm.epoch
        target_turn_id = self.fsm.turn_id

        ctx = self._active_ctx
        if ctx is not None:
            ctx.cancel_event.set()

        if self.fsm.state in (VoiceState.TRANSCRIBING, VoiceState.THINKING, VoiceState.SPEAKING):
            self.fsm.interrupt(trig, reason=f"barge_in:{trig.value}")
            new_epoch = self.fsm.epoch
        elif self.fsm.state == VoiceState.LISTENING:
            new_epoch = self.fsm.bump_epoch(reason=f"barge_in:{trig.value}")
            if not (trig == BargeInTrigger.VOICE and preserve_listening and not self.privacy.mic_muted):
                self.fsm.transition(VoiceState.IDLE, reason=f"barge_in:{trig.value}")
        else:
            new_epoch = (
                self.fsm.bump_epoch(reason=f"barge_in:{trig.value}")
                if self.fsm.state == VoiceState.IDLE
                else self.fsm.epoch
            )

        # Silenciamiento físico del buffer de salida con fade-out lineal de 5 ms
        self.ring_buffer.interrupt(new_epoch, fade_out=True)

        # Vaciado O(1) de colas de texto/PCM y cancelación inmediata de tareas activas
        tasks_to_cancel: list[asyncio.Task[Any]] = []
        current_task = asyncio.current_task()
        if ctx is not None:
            _drain_queue_o1(ctx.tts_text_queue)
            _drain_queue_o1(ctx.tts_pcm_queue)
            for candidate in (ctx.stt_task, ctx.llm_task, ctx.tts_task, ctx.runner_task):
                if candidate is not None and not candidate.done() and candidate is not current_task:
                    candidate.cancel()
                    tasks_to_cancel.append(candidate)

        if tasks_to_cancel:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks_to_cancel, return_exceptions=True),
                    timeout=0.08,
                )
            except TimeoutError:
                _LOGGER.warning("Timeout esperando cancelación cooperativa de tareas en barge-in")

        if self._active_ctx is ctx:
            self._active_ctx = None

        await self._emit_control(
            "tts.cancel_output",
            TtsCancelOutputPayload(
                target_epoch=old_epoch,
                target_turn_id=target_turn_id,
                reason=_map_trigger_to_cancel_reason(trig),
            ),
            epoch=new_epoch,
            turn_id=target_turn_id,
        )

        if self.fsm.state == VoiceState.INTERRUPTED:
            ev = self.fsm.complete_interrupt(
                trigger=trig,
                mic_muted=self.privacy.mic_muted,
                preserve_listening=preserve_listening,
                reason="drain_complete",
            )
            enter_listening = ev.to_state == VoiceState.LISTENING
            self.vad_pipeline.set_state(
                ev.to_state,
                from_barge_in=enter_listening,
                pre_roll_frames=pre_roll_frames,
                turn_id=ev.turn_id,
                epoch=ev.epoch,
            )

        return (time.perf_counter() - t0) * 1000.0

    async def close(self) -> None:
        """Cancela cualquier turno activo y limpia suscripciones."""
        if self.fsm.state in (
            VoiceState.LISTENING,
            VoiceState.TRANSCRIBING,
            VoiceState.THINKING,
            VoiceState.SPEAKING,
        ):
            await self.trigger_barge_in(BargeInTrigger.UI_STOP, preserve_listening=False)
        if self._pending_persistence_tasks:
            await asyncio.gather(*list(self._pending_persistence_tasks), return_exceptions=True)
        self._fsm_unsub()


__all__ = [
    "BasicClauseChunker",
    "ChunkPiece",
    "ClauseChunkerProtocol",
    "DEFAULT_SYSTEM_PROMPT_ES",
    "DEFAULT_TTS_PACKET_SAMPLES",
    "LLMClient",
    "MemoryService",
    "PromptBundle",
    "PushClauseChunkerProtocol",
    "STTEngine",
    "StyleDetectionResult",
    "StyleDetectorProtocol",
    "TTSEngine",
    "TranscriptResult",
    "TurnController",
]
