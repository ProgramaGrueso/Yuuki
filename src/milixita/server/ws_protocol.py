"""Contratos tipados JSON y códec binario MLX1 para el protocolo WebSocket de Milixita."""

from __future__ import annotations

import struct
import time
import uuid
from dataclasses import dataclass
from enum import IntEnum, IntFlag, StrEnum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


AUDIO_MAGIC: bytes = b"MLX1"
AUDIO_HEADER_STRUCT = struct.Struct("<4sBBBBIIII")
AUDIO_HEADER_SIZE: int = AUDIO_HEADER_STRUCT.size  # 24 bytes exactos

_U32_MAX = 0xFFFFFFFF


class AudioFrameError(ValueError):
    """Error de validación o deserialización de trama binaria `MLX1`."""


class VoiceState(StrEnum):
    """Estados deterministas de la máquina de estados de voz."""

    IDLE = "IDLE"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"


class VocalStyleId(StrEnum):
    """Los 10 estilos interpretativos sobre la identidad vocal constante de Maple."""

    NORMAL = "normal"
    CALIDA_CERCANA = "calida_cercana"
    SENSUAL = "sensual"
    SUSURRO = "susurro"
    SERIA = "seria"
    PROFESIONAL = "profesional"
    ALEGRE = "alegre"
    TRANQUILA = "tranquila"
    PREOCUPACION = "preocupacion"
    EXPLICATIVA_DIDACTICA = "explicativa_didactica"


class FactCategory(StrEnum):
    """Categorías válidas de hechos en memoria persistente."""

    IDENTIDAD = "identidad"
    PREFERENCIA = "preferencia"
    RELACION = "relacion"
    TRABAJO_PROYECTO = "trabajo_proyecto"
    RUTINA_HORARIO = "rutina_horario"
    SALUD_CONTEXTO = "salud_contexto"
    INSTRUCCION_PERMANENTE = "instruccion_permanente"
    OTRO = "otro"


class AudioStreamType(IntEnum):
    """Identificadores de flujo de audio en `/ws/v1/audio`."""

    MIC_PCM_IN = 0x01
    TTS_PCM_OUT = 0x02
    EARCON_OUT = 0x03


class AudioSampleFormat(IntEnum):
    """Formatos PCM soportados en trama binaria `MLX1`."""

    PCM_S16LE = 0x01
    PCM_F32LE = 0x02

    @property
    def sample_width_bytes(self) -> int:
        """Tamaño en bytes por muestra mono."""
        return 2 if self is AudioSampleFormat.PCM_S16LE else 4


class AudioFlags(IntFlag):
    """Banderas de cabecera binaria `MLX1`."""

    NONE = 0
    END_OF_STREAM = 1 << 0
    LOCAL_VAD_SPEECH = 1 << 1
    FIRST_CHUNK = 1 << 2


@dataclass(frozen=True, slots=True)
class AudioFrameHeader:
    """Cabecera decodificada de 24 bytes de una trama `MLX1`."""

    stream_type: AudioStreamType
    sample_format: AudioSampleFormat
    channels: int
    flags: AudioFlags
    epoch: int
    turn_id: int
    seq: int
    sample_rate: int


def _validate_u32(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value <= _U32_MAX):
        raise AudioFrameError(f"Campo {name} fuera de rango uint32: {value!r}")
    return value


def _validate_pcm_alignment(sample_format: AudioSampleFormat, payload_len: int) -> None:
    width = sample_format.sample_width_bytes
    if payload_len % width != 0:
        raise AudioFrameError(
            f"Payload PCM desalineado: {payload_len} bytes no es múltiplo de {width} "
            f"para formato {sample_format.name}"
        )


def pack_audio_frame(
    stream_type: AudioStreamType | int,
    sample_format: AudioSampleFormat | int,
    pcm_payload: bytes | bytearray | memoryview,
    *,
    epoch: int = 0,
    turn_id: int = 0,
    seq: int = 0,
    sample_rate: int = 16000,
    channels: int = 1,
    flags: AudioFlags | int = AudioFlags.NONE,
) -> bytes:
    """Empaqueta una trama binaria `MLX1` con cabecera fija de 24 bytes little-endian."""
    try:
        resolved_stream = AudioStreamType(stream_type)
    except ValueError as exc:
        raise AudioFrameError(f"stream_type inválido: {stream_type!r}") from exc

    try:
        resolved_format = AudioSampleFormat(sample_format)
    except ValueError as exc:
        raise AudioFrameError(f"sample_format inválido: {sample_format!r}") from exc

    if channels != 1:
        raise AudioFrameError(f"Solo se soporta audio mono (channels=1), recibido: {channels}")

    raw_flags = int(flags)
    if not (0 <= raw_flags <= 0xFF):
        raise AudioFrameError(f"flags fuera de rango uint8: {flags!r}")

    _validate_u32("epoch", epoch)
    _validate_u32("turn_id", turn_id)
    _validate_u32("seq", seq)
    _validate_u32("sample_rate", sample_rate)
    if sample_rate == 0:
        raise AudioFrameError("sample_rate debe ser mayor que 0")

    payload_mv = memoryview(pcm_payload)
    _validate_pcm_alignment(resolved_format, len(payload_mv))

    header_bytes = AUDIO_HEADER_STRUCT.pack(
        AUDIO_MAGIC,
        int(resolved_stream),
        int(resolved_format),
        channels,
        raw_flags,
        epoch,
        turn_id,
        seq,
        sample_rate,
    )
    return header_bytes + payload_mv.tobytes()


def unpack_audio_frame(
    data: bytes | bytearray | memoryview,
) -> tuple[AudioFrameHeader, memoryview]:
    """Valida y decodifica una trama binaria `MLX1`, devolviendo cabecera y `memoryview` PCM."""
    mv = memoryview(data)
    if len(mv) < AUDIO_HEADER_SIZE:
        raise AudioFrameError(
            f"Trama MLX1 truncada: se esperaban al menos {AUDIO_HEADER_SIZE} bytes, "
            f"recibidos {len(mv)}"
        )

    (
        magic,
        raw_stream_type,
        raw_sample_format,
        channels,
        raw_flags,
        epoch,
        turn_id,
        seq,
        sample_rate,
    ) = AUDIO_HEADER_STRUCT.unpack_from(mv, 0)

    if magic != AUDIO_MAGIC:
        raise AudioFrameError(f"Magic MLX1 inválido: {magic!r}")

    try:
        stream_type = AudioStreamType(raw_stream_type)
    except ValueError as exc:
        raise AudioFrameError(f"stream_type desconocido: 0x{raw_stream_type:02x}") from exc

    try:
        sample_format = AudioSampleFormat(raw_sample_format)
    except ValueError as exc:
        raise AudioFrameError(f"sample_format desconocido: 0x{raw_sample_format:02x}") from exc

    if channels != 1:
        raise AudioFrameError(f"channels inválido: se esperaba 1 (mono), recibido {channels}")

    if sample_rate == 0:
        raise AudioFrameError("sample_rate inválido: 0")

    payload = mv[AUDIO_HEADER_SIZE:]
    _validate_pcm_alignment(sample_format, len(payload))

    header = AudioFrameHeader(
        stream_type=stream_type,
        sample_format=sample_format,
        channels=channels,
        flags=AudioFlags(raw_flags),
        epoch=epoch,
        turn_id=turn_id,
        seq=seq,
        sample_rate=sample_rate,
    )
    return header, payload


# ---------------------------------------------------------------------------
# DTOs de dominio y estado compartido
# ---------------------------------------------------------------------------


class MemoryFactDTO(BaseModel):
    """DTO de hecho persistente en memoria."""

    id: int
    fact_key: str
    category: FactCategory
    subject: str
    content: str
    confidence: float = Field(ge=0.0, le=1.0)
    valid_from: int
    valid_until: Optional[int] = None
    superseded_by: Optional[int] = None
    is_deleted: bool = False
    created_at: int
    updated_at: int
    score: Optional[float] = None


class SummaryDTO(BaseModel):
    """DTO de resumen episódico consolidado."""

    id: int
    session_id: str
    level: Literal["rolling_window", "session_final", "periodic_digest"] = "rolling_window"
    start_turn_index: int = Field(ge=0)
    end_turn_index: int = Field(ge=0)
    summary_text: str
    token_count_est: int = Field(ge=0)
    superseded_by: Optional[int] = None
    created_at: int
    score: Optional[float] = None


class PrivacyState(BaseModel):
    """Estado de controles de privacidad y ruteo de audio."""

    mic_muted: bool = False
    speaker_muted: bool = False
    ptt_mode: bool = False
    headset_profile: bool = False
    memory_capture_paused: bool = False
    incognito_session: bool = False
    aec_node_active: bool = False


class AgentTaskDTO(BaseModel):
    """DTO de tarea delegada en segundo plano (`agent.task_update`)."""

    task_id: str
    agent_role: str
    title: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    progress_pct: int = Field(ge=0, le=100)
    step_es: str
    summary_es: Optional[str] = None
    created_at_ms: int
    updated_at_ms: int
    estimated_cost_units: float = 0.0


# ---------------------------------------------------------------------------
# Payloads Backend -> UI
# ---------------------------------------------------------------------------


class SessionHelloAckPayload(BaseModel):
    """Respuesta inicial del backend al conectar (`/ws/v1/control`)."""

    session_id: str
    audio_mode: Literal["backend_owns", "ui_owns"]
    voice_identity: str
    vocal_style: VocalStyleId
    fsm_state: VoiceState
    privacy: PrivacyState
    vram_profile: str


class FsmStateChangedPayload(BaseModel):
    """Notificación de transición determinista en la FSM."""

    from_state: VoiceState
    to_state: VoiceState
    reason: str
    transition_ms: float = Field(ge=0.0)


class AudioLevelsPayload(BaseModel):
    """Métricas instantáneas de audio para medidores UI (25 Hz)."""

    mic_rms_db: float
    mic_peak_db: float
    tts_rms_db: float
    vad_prob: float = Field(ge=0.0, le=1.0)
    aec_active: bool
    out_buffer_ms: int = Field(ge=0)


class SttTranscriptPayload(BaseModel):
    """Resultado de transcripción parcial o final en español."""

    is_final: bool
    text: str
    language: str = "es"
    confidence: float = Field(ge=0.0, le=1.0)
    duration_ms: int = Field(ge=0)
    no_speech_prob: float = Field(ge=0.0, le=1.0)


class LlmTokenPayload(BaseModel):
    """Delta de texto en streaming del LLM hacia la UI."""

    delta: str
    chunk_index: int = Field(ge=0)
    is_done: bool
    finish_reason: Optional[str] = None
    ttft_ms: Optional[float] = None
    tok_per_sec: Optional[float] = None


class TtsChunkMetaPayload(BaseModel):
    """Metadatos de cada cláusula sintetizada hacia TTS."""

    chunk_index: int = Field(ge=0)
    text_spoken: str
    vocal_style: VocalStyleId
    style_source: Literal["default", "intent", "llm_tag", "ui"]
    gain_db: float
    sample_rate: int = 24000


class TtsCancelOutputPayload(BaseModel):
    """Orden inmediata de vaciar el ring buffer de reproducción."""

    target_epoch: int = Field(ge=0)
    target_turn_id: int = Field(ge=0)
    reason: Literal["barge_in", "user_stop", "mute", "error"]


class VoiceStyleChangedPayload(BaseModel):
    """Confirmación de cambio de estilo interpretativo."""

    voice_identity: str
    previous_style: VocalStyleId
    new_style: VocalStyleId
    trigger: Literal["ui_manual", "natural_intent", "llm_implicit", "session_restore"]
    confidence: float = Field(ge=0.0, le=1.0)
    matched_phrase: Optional[str] = None


class MemoryListResultPayload(BaseModel):
    """Resultado paginado o búsqueda híbrida para el visor de memoria."""

    request_id: str
    items: list[MemoryFactDTO]
    summaries: list[SummaryDTO]
    total: int = Field(ge=0)
    has_more: bool


class MemoryMutatedPayload(BaseModel):
    """Evento reactivo tras inserción, corrección o borrado de un hecho."""

    action: Literal["inserted", "superseded", "updated", "deleted"]
    fact: Optional[MemoryFactDTO] = None
    fact_id: int
    superseded_fact_id: Optional[int] = None


class SystemHealthPayload(BaseModel):
    """Heartbeat de salud de componentes y uso de memoria."""

    llama_server_ok: bool
    stt_ok: bool
    tts_ok: bool
    vram_used_mib: Optional[int] = None
    vram_total_mib: int = Field(ge=0)
    ram_used_mib: int = Field(ge=0)
    context_usage_ratio: float = Field(ge=0.0)


class SystemErrorPayload(BaseModel):
    """Error tipado en español emitido hacia la UI."""

    code: str
    severity: Literal["warn", "error", "fatal"]
    message_es: str
    recoverable: bool


# ---------------------------------------------------------------------------
# Payloads UI -> Backend
# ---------------------------------------------------------------------------


class SessionHelloPayload(BaseModel):
    """Handshake inicial enviado por el cliente UI."""

    client_name: str
    client_version: str
    audio_mode: Literal["backend_owns", "ui_owns"]
    preferred_in_rate: int = 16000
    preferred_out_rate: int = 24000


class VoiceBargeInPayload(BaseModel):
    """Solicitud explícita de corte/interrupción desde la UI."""

    reason: Literal["ui_stop", "local_vad", "hotkey"]
    preserve_listening: bool = True


class VoiceSetStylePayload(BaseModel):
    """Solicitud manual de cambio de estilo vocal."""

    style_id: VocalStyleId
    persist_default: bool = False


class VoicePttActionPayload(BaseModel):
    """Acción Push-to-Talk desde UI o atajo global."""

    action: Literal["press", "release"]


class ChatSendTextPayload(BaseModel):
    """Inyección de turno escrito en español al pipeline conversacional."""

    text: str
    speak_response: bool = True


class PrivacySetPayload(BaseModel):
    """Mutación parcial atómica de controles de privacidad y perfil acústico."""

    mic_muted: Optional[bool] = None
    speaker_muted: Optional[bool] = None
    ptt_mode: Optional[bool] = None
    headset_profile: Optional[bool] = None
    memory_capture_paused: Optional[bool] = None
    incognito_session: Optional[bool] = None


class MemoryQueryPayload(BaseModel):
    """Consulta o listado paginado de hechos de memoria."""

    request_id: str
    query: Optional[str] = None
    category: Optional[str] = None
    include_superseded: bool = False
    include_deleted: bool = False
    limit: int = Field(default=50, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class MemoryUpsertFactPayload(BaseModel):
    """Creación o actualización manual de un hecho de memoria."""

    request_id: str
    fact_key: str
    category: FactCategory
    content: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class MemoryCorrectFactPayload(BaseModel):
    """Corrección versionada (`superseded_by`) de un hecho existente."""

    request_id: str
    fact_id: int
    new_content: str
    new_category: Optional[FactCategory] = None


class MemoryDeleteFactPayload(BaseModel):
    """Borrado lógico y purga física de índices FTS5/vec."""

    request_id: str
    fact_id: int
    hard_purge_index: bool = True


class MemoryForgetTopicPayload(BaseModel):
    """Olvido de hechos asociados a un tema tras confirmación."""

    request_id: str
    topic_query: str


class AgentQueryTasksPayload(BaseModel):
    """Consulta de instantánea del registro de tareas delegadas."""

    include_finished: bool = False
    limit: int = Field(default=50, ge=1, le=500)


class AgentCancelTaskPayload(BaseModel):
    """Cancelación de tarea en segundo plano."""

    task_id: str


class AgentDispatchTaskPayload(BaseModel):
    """Solicitud UI -> Backend para despachar una tarea delegada (`agent.dispatch_task`)."""

    title: str
    spec_json: str | dict[str, Any] = "{}"
    agent_role: str = "worker"
    model_target: str = "cpu_io"
    priority: int = 5
    notify_by_voice: bool = True
    request_id: str | None = None


# ---------------------------------------------------------------------------
# Envelope v1 y helpers
# ---------------------------------------------------------------------------


class ControlEnvelope(BaseModel):
    """Envelope estándar v1 compartido por todas las tramas `/ws/v1/control`."""

    v: int = 1
    type: str
    msg_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    ts_ms: int = Field(default_factory=lambda: time.time_ns() // 1_000_000)
    epoch: int = Field(default=0, ge=0)
    turn_id: int = Field(default=0, ge=0)
    payload: dict[str, Any] = Field(default_factory=dict)


PAYLOAD_MODELS: dict[str, type[BaseModel]] = {
    "session.hello": SessionHelloPayload,
    "session.hello_ack": SessionHelloAckPayload,
    "fsm.state_changed": FsmStateChangedPayload,
    "audio.levels": AudioLevelsPayload,
    "stt.transcript": SttTranscriptPayload,
    "llm.token": LlmTokenPayload,
    "tts.chunk_meta": TtsChunkMetaPayload,
    "tts.cancel_output": TtsCancelOutputPayload,
    "voice.style_changed": VoiceStyleChangedPayload,
    "voice.barge_in": VoiceBargeInPayload,
    "voice.set_style": VoiceSetStylePayload,
    "voice.ptt_action": VoicePttActionPayload,
    "chat.send_text": ChatSendTextPayload,
    "privacy.state": PrivacyState,
    "privacy.set": PrivacySetPayload,
    "memory.list_result": MemoryListResultPayload,
    "memory.mutated": MemoryMutatedPayload,
    "memory.query": MemoryQueryPayload,
    "memory.upsert_fact": MemoryUpsertFactPayload,
    "memory.correct_fact": MemoryCorrectFactPayload,
    "memory.delete_fact": MemoryDeleteFactPayload,
    "memory.forget_topic": MemoryForgetTopicPayload,
    "agent.task_update": AgentTaskDTO,
    "agent.query_tasks": AgentQueryTasksPayload,
    "agent.cancel_task": AgentCancelTaskPayload,
    "agent.dispatch_task": AgentDispatchTaskPayload,
    "system.health": SystemHealthPayload,
    "system.error": SystemErrorPayload,
}


def make_envelope(
    msg_type: str,
    payload: BaseModel | dict[str, Any] | None = None,
    *,
    epoch: int = 0,
    turn_id: int = 0,
    msg_id: str | None = None,
    ts_ms: int | None = None,
) -> ControlEnvelope:
    """Construye un `ControlEnvelope` v1 serializando payloads Pydantic o diccionarios."""
    if payload is None:
        payload_dict: dict[str, Any] = {}
    elif isinstance(payload, BaseModel):
        payload_dict = payload.model_dump(mode="json")
    else:
        payload_dict = dict(payload)

    kwargs: dict[str, Any] = {
        "type": msg_type,
        "epoch": epoch,
        "turn_id": turn_id,
        "payload": payload_dict,
    }
    if msg_id is not None:
        kwargs["msg_id"] = msg_id
    if ts_ms is not None:
        kwargs["ts_ms"] = ts_ms
    return ControlEnvelope(**kwargs)


def parse_envelope_payload(envelope: ControlEnvelope) -> BaseModel:
    """Valida el `payload` de un `ControlEnvelope` contra su modelo Pydantic registrado."""
    model_cls = PAYLOAD_MODELS.get(envelope.type)
    if model_cls is None:
        raise ValueError(f"Tipo de mensaje no registrado en PAYLOAD_MODELS: {envelope.type!r}")
    return model_cls.model_validate(envelope.payload)


__all__ = [
    "AUDIO_HEADER_SIZE",
    "AUDIO_HEADER_STRUCT",
    "AUDIO_MAGIC",
    "AgentCancelTaskPayload",
    "AgentDispatchTaskPayload",
    "AgentQueryTasksPayload",
    "AgentTaskDTO",
    "AudioFlags",
    "AudioFrameError",
    "AudioFrameHeader",
    "AudioLevelsPayload",
    "AudioSampleFormat",
    "AudioStreamType",
    "ChatSendTextPayload",
    "ControlEnvelope",
    "FactCategory",
    "FsmStateChangedPayload",
    "LlmTokenPayload",
    "MemoryCorrectFactPayload",
    "MemoryDeleteFactPayload",
    "MemoryFactDTO",
    "MemoryForgetTopicPayload",
    "MemoryListResultPayload",
    "MemoryMutatedPayload",
    "MemoryQueryPayload",
    "MemoryUpsertFactPayload",
    "PAYLOAD_MODELS",
    "PrivacySetPayload",
    "PrivacyState",
    "SessionHelloAckPayload",
    "SessionHelloPayload",
    "SttTranscriptPayload",
    "SummaryDTO",
    "SystemErrorPayload",
    "SystemHealthPayload",
    "TtsCancelOutputPayload",
    "TtsChunkMetaPayload",
    "VocalStyleId",
    "VoiceBargeInPayload",
    "VoicePttActionPayload",
    "VoiceSetStylePayload",
    "VoiceState",
    "VoiceStyleChangedPayload",
    "make_envelope",
    "pack_audio_frame",
    "parse_envelope_payload",
    "unpack_audio_frame",
]
