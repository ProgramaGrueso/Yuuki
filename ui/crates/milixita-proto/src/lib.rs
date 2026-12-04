//! Contratos tipados JSON y códec binario `MLX1` para el protocolo WebSocket de Milixita.
//!
//! Espejo 1:1 de `src/milixita/server/ws_protocol.py`.

use std::fmt;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, Not};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

/// Versión actual del envelope de control `/ws/v1/control`.
pub const PROTOCOL_VERSION: u32 = 1;

/// Magic de 4 bytes para tramas binarias en `/ws/v1/audio`.
pub const AUDIO_MAGIC: [u8; 4] = *b"MLX1";

/// Tamaño fijo de la cabecera binaria `MLX1` en bytes (`<4sBBBBIIII`).
pub const AUDIO_HEADER_LEN: usize = 24;

/// Errores de validación, empaquetado o deserialización del protocolo Milixita.
#[derive(Debug, Error)]
pub enum ProtoError {
    #[error("trama MLX1 truncada: se esperaban al menos {expected} bytes, recibidos {actual}")]
    TruncatedFrame { expected: usize, actual: usize },

    #[error("magic MLX1 inválido: {0:?}")]
    InvalidMagic([u8; 4]),

    #[error("stream_type desconocido: 0x{0:02x}")]
    UnknownStreamType(u8),

    #[error("sample_format desconocido: 0x{0:02x}")]
    UnknownSampleFormat(u8),

    #[error("channels inválido: solo se soporta audio mono (1), recibido {0}")]
    InvalidChannels(u8),

    #[error("sample_rate inválido: debe ser mayor que 0")]
    InvalidSampleRate(u32),

    #[error(
        "payload PCM desalineado: {payload_len} bytes no es múltiplo de {sample_width} para formato {format:?}"
    )]
    UnalignedPcmPayload {
        payload_len: usize,
        sample_width: usize,
        format: AudioSampleFormat,
    },

    #[error("error de serialización JSON: {0}")]
    Json(#[from] serde_json::Error),
}

// ---------------------------------------------------------------------------
// Códec binario MLX1 (24 bytes exactos, little-endian)
// ---------------------------------------------------------------------------

/// Identificadores de flujo de audio en `/ws/v1/audio`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioStreamType {
    MicPcmIn = 0x01,
    TtsPcmOut = 0x02,
    EarconOut = 0x03,
}

impl AudioStreamType {
    /// Convierte el identificador a su byte en el formato de red.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

impl TryFrom<u8> for AudioStreamType {
    type Error = ProtoError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0x01 => Ok(Self::MicPcmIn),
            0x02 => Ok(Self::TtsPcmOut),
            0x03 => Ok(Self::EarconOut),
            other => Err(ProtoError::UnknownStreamType(other)),
        }
    }
}

/// Formatos PCM soportados en trama binaria `MLX1`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioSampleFormat {
    PcmS16le = 0x01,
    PcmF32le = 0x02,
}

impl AudioSampleFormat {
    /// Convierte el formato a su byte en el formato de red.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Tamaño en bytes por muestra mono (`2` para `PcmS16le`, `4` para `PcmF32le`).
    #[must_use]
    pub const fn sample_width_bytes(self) -> usize {
        match self {
            Self::PcmS16le => 2,
            Self::PcmF32le => 4,
        }
    }
}

impl TryFrom<u8> for AudioSampleFormat {
    type Error = ProtoError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0x01 => Ok(Self::PcmS16le),
            0x02 => Ok(Self::PcmF32le),
            other => Err(ProtoError::UnknownSampleFormat(other)),
        }
    }
}

/// Banderas de cabecera binaria `MLX1` (`u8`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct AudioFlags(pub u8);

impl AudioFlags {
    pub const NONE: Self = Self(0);
    pub const END_OF_STREAM: Self = Self(1 << 0);
    pub const LOCAL_VAD_SPEECH: Self = Self(1 << 1);
    pub const FIRST_CHUNK: Self = Self(1 << 2);

    /// Crea un conjunto de banderas conservando todos los bits recibidos.
    #[must_use]
    pub const fn from_bits_retain(bits: u8) -> Self {
        Self(bits)
    }

    /// Devuelve el valor entero sin signo de las banderas.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Indica si todas las banderas de `other` están activas en `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Indica si no hay ninguna bandera activa.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl BitOr for AudioFlags {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for AudioFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for AudioFlags {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for AudioFlags {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl Not for AudioFlags {
    type Output = Self;

    fn not(self) -> Self::Output {
        Self(!self.0)
    }
}

/// Cabecera decodificada de 24 bytes de una trama `MLX1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioFrameHeader {
    pub stream_type: AudioStreamType,
    pub sample_format: AudioSampleFormat,
    pub channels: u8,
    pub flags: AudioFlags,
    pub epoch: u32,
    pub turn_id: u32,
    pub seq: u32,
    pub sample_rate: u32,
}

impl AudioFrameHeader {
    /// Construye una cabecera mono (`channels = 1`) lista para empaquetar.
    #[must_use]
    pub const fn new(
        stream_type: AudioStreamType,
        sample_format: AudioSampleFormat,
        flags: AudioFlags,
        epoch: u32,
        turn_id: u32,
        seq: u32,
        sample_rate: u32,
    ) -> Self {
        Self {
            stream_type,
            sample_format,
            channels: 1,
            flags,
            epoch,
            turn_id,
            seq,
            sample_rate,
        }
    }
}

fn validate_frame_params(
    channels: u8,
    sample_rate: u32,
    sample_format: AudioSampleFormat,
    payload_len: usize,
) -> Result<(), ProtoError> {
    if channels != 1 {
        return Err(ProtoError::InvalidChannels(channels));
    }
    if sample_rate == 0 {
        return Err(ProtoError::InvalidSampleRate(sample_rate));
    }
    let sample_width = sample_format.sample_width_bytes();
    if !payload_len.is_multiple_of(sample_width) {
        return Err(ProtoError::UnalignedPcmPayload {
            payload_len,
            sample_width,
            format: sample_format,
        });
    }
    Ok(())
}

/// Empaqueta una trama binaria `MLX1` con cabecera fija de 24 bytes little-endian.
pub fn pack_audio_frame(
    header: &AudioFrameHeader,
    pcm_payload: &[u8],
) -> Result<Vec<u8>, ProtoError> {
    validate_frame_params(
        header.channels,
        header.sample_rate,
        header.sample_format,
        pcm_payload.len(),
    )?;

    let mut out = Vec::with_capacity(AUDIO_HEADER_LEN + pcm_payload.len());
    out.extend_from_slice(&AUDIO_MAGIC);
    out.push(header.stream_type.as_u8());
    out.push(header.sample_format.as_u8());
    out.push(header.channels);
    out.push(header.flags.bits());
    out.extend_from_slice(&header.epoch.to_le_bytes());
    out.extend_from_slice(&header.turn_id.to_le_bytes());
    out.extend_from_slice(&header.seq.to_le_bytes());
    out.extend_from_slice(&header.sample_rate.to_le_bytes());
    out.extend_from_slice(pcm_payload);
    Ok(out)
}

/// Valida y decodifica una trama binaria `MLX1`, devolviendo cabecera y slice PCM sin copia.
pub fn unpack_audio_frame(bytes: &[u8]) -> Result<(AudioFrameHeader, &[u8]), ProtoError> {
    if bytes.len() < AUDIO_HEADER_LEN {
        return Err(ProtoError::TruncatedFrame {
            expected: AUDIO_HEADER_LEN,
            actual: bytes.len(),
        });
    }

    let magic: [u8; 4] = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if magic != AUDIO_MAGIC {
        return Err(ProtoError::InvalidMagic(magic));
    }

    let stream_type = AudioStreamType::try_from(bytes[4])?;
    let sample_format = AudioSampleFormat::try_from(bytes[5])?;
    let channels = bytes[6];
    let flags = AudioFlags::from_bits_retain(bytes[7]);
    let epoch = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let turn_id = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let seq = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let sample_rate = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    let payload = &bytes[AUDIO_HEADER_LEN..];

    validate_frame_params(channels, sample_rate, sample_format, payload.len())?;

    let header = AudioFrameHeader {
        stream_type,
        sample_format,
        channels,
        flags,
        epoch,
        turn_id,
        seq,
        sample_rate,
    };
    Ok((header, payload))
}

// ---------------------------------------------------------------------------
// Enums JSON 1:1 con ws_protocol.py
// ---------------------------------------------------------------------------

/// Estados deterministas de la máquina de estados de voz.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum VoiceState {
    #[default]
    Idle,
    Listening,
    Transcribing,
    Thinking,
    Speaking,
    Interrupted,
}

impl VoiceState {
    /// Etiqueta descriptiva en español del estado actual.
    #[must_use]
    pub const fn display_name_es(&self) -> &'static str {
        match self {
            Self::Idle => "En reposo",
            Self::Listening => "Escuchando",
            Self::Transcribing => "Transcribiendo",
            Self::Thinking => "Pensando",
            Self::Speaking => "Hablando",
            Self::Interrupted => "Interrumpida",
        }
    }
}

/// Los 10 estilos interpretativos sobre la identidad vocal constante de Maple.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocalStyleId {
    #[default]
    Normal,
    CalidaCercana,
    Sensual,
    Susurro,
    Seria,
    Profesional,
    Alegre,
    Tranquila,
    Preocupacion,
    ExplicativaDidactica,
}

impl VocalStyleId {
    /// Arreglo constante con los 10 estilos en orden canónico.
    pub const ALL: [Self; 10] = [
        Self::Normal,
        Self::CalidaCercana,
        Self::Sensual,
        Self::Susurro,
        Self::Seria,
        Self::Profesional,
        Self::Alegre,
        Self::Tranquila,
        Self::Preocupacion,
        Self::ExplicativaDidactica,
    ];

    /// Identificador `snake_case` exacto del protocolo JSON.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::CalidaCercana => "calida_cercana",
            Self::Sensual => "sensual",
            Self::Susurro => "susurro",
            Self::Seria => "seria",
            Self::Profesional => "profesional",
            Self::Alegre => "alegre",
            Self::Tranquila => "tranquila",
            Self::Preocupacion => "preocupacion",
            Self::ExplicativaDidactica => "explicativa_didactica",
        }
    }

    /// Nombre legible en español para controles de la interfaz.
    #[must_use]
    pub const fn display_name_es(&self) -> &'static str {
        match self {
            Self::Normal => "Normal",
            Self::CalidaCercana => "Cálida y cercana",
            Self::Sensual => "Sensual",
            Self::Susurro => "Susurro",
            Self::Seria => "Seria",
            Self::Profesional => "Profesional",
            Self::Alegre => "Alegre",
            Self::Tranquila => "Tranquila",
            Self::Preocupacion => "Preocupación",
            Self::ExplicativaDidactica => "Explicativa y didáctica",
        }
    }
}

impl fmt::Display for VocalStyleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name_es())
    }
}

/// Categorías válidas de hechos en memoria persistente.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactCategory {
    Identidad,
    Preferencia,
    Relacion,
    TrabajoProyecto,
    RutinaHorario,
    SaludContexto,
    InstruccionPermanente,
    #[default]
    Otro,
}

impl FactCategory {
    /// Arreglo constante con las 8 categorías válidas de memoria.
    pub const ALL: [Self; 8] = [
        Self::Identidad,
        Self::Preferencia,
        Self::Relacion,
        Self::TrabajoProyecto,
        Self::RutinaHorario,
        Self::SaludContexto,
        Self::InstruccionPermanente,
        Self::Otro,
    ];

    /// Identificador `snake_case` exacto del protocolo JSON.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Identidad => "identidad",
            Self::Preferencia => "preferencia",
            Self::Relacion => "relacion",
            Self::TrabajoProyecto => "trabajo_proyecto",
            Self::RutinaHorario => "rutina_horario",
            Self::SaludContexto => "salud_contexto",
            Self::InstruccionPermanente => "instruccion_permanente",
            Self::Otro => "otro",
        }
    }

    /// Etiqueta legible en español.
    #[must_use]
    pub const fn display_name_es(&self) -> &'static str {
        match self {
            Self::Identidad => "Identidad",
            Self::Preferencia => "Preferencia",
            Self::Relacion => "Relación",
            Self::TrabajoProyecto => "Trabajo / Proyecto",
            Self::RutinaHorario => "Rutina / Horario",
            Self::SaludContexto => "Salud / Contexto",
            Self::InstruccionPermanente => "Instrucción permanente",
            Self::Otro => "Otro",
        }
    }
}

impl fmt::Display for FactCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name_es())
    }
}

// ---------------------------------------------------------------------------
// Constantes de tipos de mensaje (/ws/v1/control)
// ---------------------------------------------------------------------------

/// Nombres canónicos del campo `type` en `ControlEnvelope`.
pub mod msg_types {
    pub const SESSION_HELLO: &str = "session.hello";
    pub const SESSION_HELLO_ACK: &str = "session.hello_ack";
    pub const FSM_STATE_CHANGED: &str = "fsm.state_changed";
    pub const AUDIO_LEVELS: &str = "audio.levels";
    pub const STT_TRANSCRIPT: &str = "stt.transcript";
    pub const LLM_TOKEN: &str = "llm.token";
    pub const TTS_CHUNK_META: &str = "tts.chunk_meta";
    pub const TTS_CANCEL_OUTPUT: &str = "tts.cancel_output";
    pub const VOICE_STYLE_CHANGED: &str = "voice.style_changed";
    pub const VOICE_BARGE_IN: &str = "voice.barge_in";
    pub const VOICE_SET_STYLE: &str = "voice.set_style";
    pub const VOICE_PTT_ACTION: &str = "voice.ptt_action";
    pub const CHAT_SEND_TEXT: &str = "chat.send_text";
    pub const PRIVACY_STATE: &str = "privacy.state";
    pub const PRIVACY_SET: &str = "privacy.set";
    pub const MEMORY_LIST_RESULT: &str = "memory.list_result";
    pub const MEMORY_MUTATED: &str = "memory.mutated";
    pub const MEMORY_QUERY: &str = "memory.query";
    pub const MEMORY_UPSERT_FACT: &str = "memory.upsert_fact";
    pub const MEMORY_CORRECT_FACT: &str = "memory.correct_fact";
    pub const MEMORY_DELETE_FACT: &str = "memory.delete_fact";
    pub const MEMORY_FORGET_TOPIC: &str = "memory.forget_topic";
    pub const AGENT_TASK_UPDATE: &str = "agent.task_update";
    pub const AGENT_QUERY_TASKS: &str = "agent.query_tasks";
    pub const AGENT_CANCEL_TASK: &str = "agent.cancel_task";
    pub const AGENT_DISPATCH_TASK: &str = "agent.dispatch_task";
    pub const SYSTEM_HEALTH: &str = "system.health";
    pub const SYSTEM_ERROR: &str = "system.error";
}

// ---------------------------------------------------------------------------
// Helpers de valores por defecto para serde
// ---------------------------------------------------------------------------

const fn default_protocol_version() -> u32 {
    PROTOCOL_VERSION
}

fn default_msg_id() -> String {
    Uuid::new_v4().to_string()
}

fn current_ts_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

fn default_empty_object() -> serde_json::Value {
    serde_json::Value::Object(serde_json::Map::new())
}

fn default_summary_level() -> String {
    "rolling_window".to_owned()
}

fn default_language_es() -> String {
    "es".to_owned()
}

const fn default_tts_sample_rate() -> u32 {
    24_000
}

const fn default_preferred_in_rate() -> u32 {
    16_000
}

const fn default_preferred_out_rate() -> u32 {
    24_000
}

const fn default_true() -> bool {
    true
}

const fn default_query_limit() -> u32 {
    50
}

const fn default_confidence() -> f64 {
    1.0
}

// ---------------------------------------------------------------------------
// DTOs de dominio y estado compartido
// ---------------------------------------------------------------------------

/// DTO de hecho persistente en memoria.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryFactDTO {
    pub id: i64,
    pub fact_key: String,
    pub category: FactCategory,
    pub subject: String,
    pub content: String,
    pub confidence: f64,
    pub valid_from: i64,
    #[serde(default)]
    pub valid_until: Option<i64>,
    #[serde(default)]
    pub superseded_by: Option<i64>,
    #[serde(default)]
    pub is_deleted: bool,
    pub created_at: i64,
    pub updated_at: i64,
    #[serde(default)]
    pub score: Option<f64>,
}

/// DTO de resumen episódico consolidado.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SummaryDTO {
    pub id: i64,
    pub session_id: String,
    #[serde(default = "default_summary_level")]
    pub level: String,
    pub start_turn_index: u32,
    pub end_turn_index: u32,
    pub summary_text: String,
    pub token_count_est: u32,
    #[serde(default)]
    pub superseded_by: Option<i64>,
    pub created_at: i64,
    #[serde(default)]
    pub score: Option<f64>,
}

/// Estado de controles de privacidad y ruteo de audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PrivacyState {
    #[serde(default)]
    pub mic_muted: bool,
    #[serde(default)]
    pub speaker_muted: bool,
    #[serde(default)]
    pub ptt_mode: bool,
    #[serde(default)]
    pub headset_profile: bool,
    #[serde(default)]
    pub memory_capture_paused: bool,
    #[serde(default)]
    pub incognito_session: bool,
    #[serde(default)]
    pub aec_node_active: bool,
}

/// DTO de tarea delegada en segundo plano (`agent.task_update`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentTaskDTO {
    pub task_id: String,
    pub agent_role: String,
    pub title: String,
    pub status: String,
    pub progress_pct: u8,
    pub step_es: String,
    #[serde(default)]
    pub summary_es: Option<String>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    #[serde(default)]
    pub estimated_cost_units: f64,
}

// ---------------------------------------------------------------------------
// Payloads Backend -> UI
// ---------------------------------------------------------------------------

/// Respuesta inicial del backend al conectar (`/ws/v1/control`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionHelloAckPayload {
    pub session_id: String,
    pub audio_mode: String,
    pub voice_identity: String,
    pub vocal_style: VocalStyleId,
    pub fsm_state: VoiceState,
    pub privacy: PrivacyState,
    pub vram_profile: String,
}

/// Notificación de transición determinista en la FSM.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FsmStateChangedPayload {
    pub from_state: VoiceState,
    pub to_state: VoiceState,
    pub reason: String,
    pub transition_ms: f64,
}

/// Métricas instantáneas de audio para medidores UI (25 Hz).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AudioLevelsPayload {
    pub mic_rms_db: f64,
    pub mic_peak_db: f64,
    pub tts_rms_db: f64,
    pub vad_prob: f64,
    pub aec_active: bool,
    pub out_buffer_ms: u32,
}

/// Resultado de transcripción parcial o final en español.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SttTranscriptPayload {
    pub is_final: bool,
    pub text: String,
    #[serde(default = "default_language_es")]
    pub language: String,
    pub confidence: f64,
    pub duration_ms: u32,
    pub no_speech_prob: f64,
}

/// Delta de texto en streaming del LLM hacia la UI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmTokenPayload {
    pub delta: String,
    pub chunk_index: u32,
    pub is_done: bool,
    #[serde(default)]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub ttft_ms: Option<f64>,
    #[serde(default)]
    pub tok_per_sec: Option<f64>,
}

/// Metadatos de cada cláusula sintetizada hacia TTS.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TtsChunkMetaPayload {
    pub chunk_index: u32,
    pub text_spoken: String,
    pub vocal_style: VocalStyleId,
    pub style_source: String,
    pub gain_db: f64,
    #[serde(default = "default_tts_sample_rate")]
    pub sample_rate: u32,
}

/// Orden inmediata de vaciar el ring buffer de reproducción.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsCancelOutputPayload {
    pub target_epoch: u32,
    pub target_turn_id: u32,
    pub reason: String,
}

/// Confirmación de cambio de estilo interpretativo.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceStyleChangedPayload {
    pub voice_identity: String,
    pub previous_style: VocalStyleId,
    pub new_style: VocalStyleId,
    pub trigger: String,
    pub confidence: f64,
    #[serde(default)]
    pub matched_phrase: Option<String>,
}

/// Resultado paginado o búsqueda híbrida para el visor de memoria.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryListResultPayload {
    pub request_id: String,
    pub items: Vec<MemoryFactDTO>,
    pub summaries: Vec<SummaryDTO>,
    pub total: u64,
    pub has_more: bool,
}

/// Evento reactivo tras inserción, corrección o borrado de un hecho.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryMutatedPayload {
    pub action: String,
    #[serde(default)]
    pub fact: Option<MemoryFactDTO>,
    pub fact_id: i64,
    #[serde(default)]
    pub superseded_fact_id: Option<i64>,
}

/// Heartbeat de salud de componentes y uso de memoria.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SystemHealthPayload {
    pub llama_server_ok: bool,
    pub stt_ok: bool,
    pub tts_ok: bool,
    #[serde(default)]
    pub vram_used_mib: Option<u64>,
    pub vram_total_mib: u64,
    pub ram_used_mib: u64,
    pub context_usage_ratio: f64,
}

/// Error tipado en español emitido hacia la UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemErrorPayload {
    pub code: String,
    pub severity: String,
    pub message_es: String,
    pub recoverable: bool,
}

// ---------------------------------------------------------------------------
// Payloads UI -> Backend
// ---------------------------------------------------------------------------

/// Handshake inicial enviado por el cliente UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionHelloPayload {
    pub client_name: String,
    pub client_version: String,
    pub audio_mode: String,
    #[serde(default = "default_preferred_in_rate")]
    pub preferred_in_rate: u32,
    #[serde(default = "default_preferred_out_rate")]
    pub preferred_out_rate: u32,
}

/// Solicitud explícita de corte/interrupción desde la UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceBargeInPayload {
    pub reason: String,
    #[serde(default = "default_true")]
    pub preserve_listening: bool,
}

/// Solicitud manual de cambio de estilo vocal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceSetStylePayload {
    pub style_id: VocalStyleId,
    #[serde(default)]
    pub persist_default: bool,
}

/// Acción Push-to-Talk desde UI o atajo global.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoicePttActionPayload {
    pub action: String,
}

/// Inyección de turno escrito en español al pipeline conversacional.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatSendTextPayload {
    pub text: String,
    #[serde(default = "default_true")]
    pub speak_response: bool,
}

/// Mutación parcial atómica de controles de privacidad y perfil acústico.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PrivacySetPayload {
    #[serde(default)]
    pub mic_muted: Option<bool>,
    #[serde(default)]
    pub speaker_muted: Option<bool>,
    #[serde(default)]
    pub ptt_mode: Option<bool>,
    #[serde(default)]
    pub headset_profile: Option<bool>,
    #[serde(default)]
    pub memory_capture_paused: Option<bool>,
    #[serde(default)]
    pub incognito_session: Option<bool>,
}

/// Consulta o listado paginado de hechos de memoria.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryQueryPayload {
    pub request_id: String,
    #[serde(default)]
    pub query: Option<String>,
    #[serde(default)]
    pub category: Option<String>,
    #[serde(default)]
    pub include_superseded: bool,
    #[serde(default)]
    pub include_deleted: bool,
    #[serde(default = "default_query_limit")]
    pub limit: u32,
    #[serde(default)]
    pub offset: u32,
}

/// Creación o actualización manual de un hecho de memoria.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryUpsertFactPayload {
    pub request_id: String,
    pub fact_key: String,
    pub category: FactCategory,
    pub content: String,
    #[serde(default = "default_confidence")]
    pub confidence: f64,
}

/// Corrección versionada (`superseded_by`) de un hecho existente.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryCorrectFactPayload {
    pub request_id: String,
    pub fact_id: i64,
    pub new_content: String,
    #[serde(default)]
    pub new_category: Option<FactCategory>,
}

/// Borrado lógico y purga física de índices FTS5/vec.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryDeleteFactPayload {
    pub request_id: String,
    pub fact_id: i64,
    #[serde(default = "default_true")]
    pub hard_purge_index: bool,
}

/// Olvido de hechos asociados a un tema tras confirmación.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryForgetTopicPayload {
    pub request_id: String,
    pub topic_query: String,
}

/// Consulta de instantánea del registro de tareas delegadas.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentQueryTasksPayload {
    #[serde(default)]
    pub include_finished: bool,
    #[serde(default = "default_query_limit")]
    pub limit: u32,
}

/// Cancelación de tarea en segundo plano.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentCancelTaskPayload {
    pub task_id: String,
}

const fn default_dispatch_priority() -> u32 {
    5
}

fn default_dispatch_role() -> String {
    "worker".to_owned()
}

fn default_dispatch_target() -> String {
    "cpu_io".to_owned()
}

fn default_spec_json() -> serde_json::Value {
    serde_json::Value::String("{}".to_owned())
}

/// Despacho de tarea delegada (`agent.dispatch_task`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentDispatchTaskPayload {
    pub title: String,
    #[serde(default = "default_spec_json")]
    pub spec_json: serde_json::Value,
    #[serde(default = "default_dispatch_role")]
    pub agent_role: String,
    #[serde(default = "default_dispatch_target")]
    pub model_target: String,
    #[serde(default = "default_dispatch_priority")]
    pub priority: u32,
    #[serde(default = "default_true")]
    pub notify_by_voice: bool,
    #[serde(default)]
    pub request_id: Option<String>,
}

// ---------------------------------------------------------------------------
// Envelope v1
// ---------------------------------------------------------------------------

/// Envelope estándar v1 compartido por todas las tramas `/ws/v1/control`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlEnvelope {
    #[serde(default = "default_protocol_version")]
    pub v: u32,
    #[serde(rename = "type")]
    pub msg_type: String,
    #[serde(default = "default_msg_id")]
    pub msg_id: String,
    #[serde(default = "current_ts_ms")]
    pub ts_ms: u64,
    #[serde(default)]
    pub epoch: u32,
    #[serde(default)]
    pub turn_id: u32,
    #[serde(default = "default_empty_object")]
    pub payload: serde_json::Value,
}

impl ControlEnvelope {
    /// Construye un `ControlEnvelope` v1 serializando el payload tipado dado.
    pub fn new<P: Serialize>(
        msg_type: impl Into<String>,
        epoch: u32,
        turn_id: u32,
        payload: &P,
    ) -> Result<Self, ProtoError> {
        Ok(Self {
            v: PROTOCOL_VERSION,
            msg_type: msg_type.into(),
            msg_id: default_msg_id(),
            ts_ms: current_ts_ms(),
            epoch,
            turn_id,
            payload: serde_json::to_value(payload)?,
        })
    }

    /// Construye un `ControlEnvelope` v1 con `payload` objeto vacío (`{}`).
    #[must_use]
    pub fn empty(msg_type: impl Into<String>, epoch: u32, turn_id: u32) -> Self {
        Self {
            v: PROTOCOL_VERSION,
            msg_type: msg_type.into(),
            msg_id: default_msg_id(),
            ts_ms: current_ts_ms(),
            epoch,
            turn_id,
            payload: default_empty_object(),
        }
    }

    /// Deserializa el campo `payload` al tipo de contrato esperado.
    pub fn parse_payload<T: serde::de::DeserializeOwned>(&self) -> Result<T, ProtoError> {
        Ok(serde_json::from_value(self.payload.clone())?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlx1_header_matches_python_struct_pack_byte_for_byte() {
        // Equivalente Python:
        // struct.pack("<4sBBBBIIII", b"MLX1", 1, 1, 1, 2, 7, 3, 42, 16000)
        let expected_header: [u8; 24] = [
            b'M', b'L', b'X', b'1', // magic
            0x01, // stream_type: MicPcmIn
            0x01, // sample_format: PcmS16le
            0x01, // channels: 1
            0x02, // flags: LOCAL_VAD_SPEECH (1 << 1)
            0x07, 0x00, 0x00, 0x00, // epoch = 7 (u32 LE)
            0x03, 0x00, 0x00, 0x00, // turn_id = 3 (u32 LE)
            0x2a, 0x00, 0x00, 0x00, // seq = 42 (u32 LE)
            0x80, 0x3e, 0x00, 0x00, // sample_rate = 16000 (u32 LE)
        ];

        let pcm = [0x11_u8, 0x22, 0x33, 0x44];
        let header = AudioFrameHeader::new(
            AudioStreamType::MicPcmIn,
            AudioSampleFormat::PcmS16le,
            AudioFlags::LOCAL_VAD_SPEECH,
            7,
            3,
            42,
            16_000,
        );

        let packed = pack_audio_frame(&header, &pcm).expect("empaquetado MLX1 válido");
        assert_eq!(packed.len(), AUDIO_HEADER_LEN + pcm.len());
        assert_eq!(&packed[..AUDIO_HEADER_LEN], &expected_header);
        assert_eq!(&packed[AUDIO_HEADER_LEN..], &pcm);

        let (decoded, decoded_pcm) =
            unpack_audio_frame(&packed).expect("decodificación MLX1 válida");
        assert_eq!(decoded, header);
        assert_eq!(decoded_pcm, &pcm);
    }

    #[test]
    fn mlx1_roundtrip_f32le_and_combined_flags() {
        let flags = AudioFlags::FIRST_CHUNK | AudioFlags::END_OF_STREAM;
        assert!(flags.contains(AudioFlags::FIRST_CHUNK));
        assert!(flags.contains(AudioFlags::END_OF_STREAM));
        assert!(!flags.contains(AudioFlags::LOCAL_VAD_SPEECH));

        let header = AudioFrameHeader::new(
            AudioStreamType::TtsPcmOut,
            AudioSampleFormat::PcmF32le,
            flags,
            12,
            99,
            5,
            24_000,
        );
        let samples: Vec<u8> = [0.25_f32, -0.5_f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();

        let packed = pack_audio_frame(&header, &samples).expect("pack f32le");
        let (unpacked, payload) = unpack_audio_frame(&packed).expect("unpack f32le");
        assert_eq!(unpacked, header);
        assert_eq!(payload, samples.as_slice());

        let earcon_header = AudioFrameHeader::new(
            AudioStreamType::EarconOut,
            AudioSampleFormat::PcmS16le,
            AudioFlags::NONE,
            0,
            0,
            0,
            48_000,
        );
        let packed_empty = pack_audio_frame(&earcon_header, &[]).expect("pack vacío válido");
        let (unpacked_empty, payload_empty) =
            unpack_audio_frame(&packed_empty).expect("unpack vacío");
        assert_eq!(unpacked_empty, earcon_header);
        assert!(payload_empty.is_empty());
    }

    #[test]
    fn mlx1_rejects_invalid_magic_truncated_and_unaligned_frames() {
        // Truncada (< 24 bytes)
        assert!(matches!(
            unpack_audio_frame(&[]),
            Err(ProtoError::TruncatedFrame {
                expected: 24,
                actual: 0
            })
        ));
        assert!(matches!(
            unpack_audio_frame(&[0_u8; 23]),
            Err(ProtoError::TruncatedFrame {
                expected: 24,
                actual: 23
            })
        ));

        let base_header = AudioFrameHeader::new(
            AudioStreamType::MicPcmIn,
            AudioSampleFormat::PcmS16le,
            AudioFlags::NONE,
            1,
            1,
            1,
            16_000,
        );
        let mut frame = pack_audio_frame(&base_header, &[0_u8; 4]).unwrap();

        // Magic inválido
        let mut bad_magic = frame.clone();
        bad_magic[0..4].copy_from_slice(b"BAD!");
        assert!(matches!(
            unpack_audio_frame(&bad_magic),
            Err(ProtoError::InvalidMagic([b'B', b'A', b'D', b'!']))
        ));

        // stream_type inválido
        let mut bad_stream = frame.clone();
        bad_stream[4] = 0x7f;
        assert!(matches!(
            unpack_audio_frame(&bad_stream),
            Err(ProtoError::UnknownStreamType(0x7f))
        ));

        // sample_format inválido
        let mut bad_format = frame.clone();
        bad_format[5] = 0x99;
        assert!(matches!(
            unpack_audio_frame(&bad_format),
            Err(ProtoError::UnknownSampleFormat(0x99))
        ));

        // channels != 1
        let mut bad_channels = frame.clone();
        bad_channels[6] = 2;
        assert!(matches!(
            unpack_audio_frame(&bad_channels),
            Err(ProtoError::InvalidChannels(2))
        ));

        // sample_rate == 0
        let mut bad_rate = frame.clone();
        bad_rate[20..24].copy_from_slice(&0_u32.to_le_bytes());
        assert!(matches!(
            unpack_audio_frame(&bad_rate),
            Err(ProtoError::InvalidSampleRate(0))
        ));

        // Payload desalineado para PcmS16le (1 byte extra -> 5 bytes)
        frame.push(0xaa);
        assert!(matches!(
            unpack_audio_frame(&frame),
            Err(ProtoError::UnalignedPcmPayload {
                payload_len: 5,
                sample_width: 2,
                format: AudioSampleFormat::PcmS16le
            })
        ));

        // Validación en pack_audio_frame para PcmF32le desalineado (6 bytes)
        let f32_header = AudioFrameHeader::new(
            AudioStreamType::TtsPcmOut,
            AudioSampleFormat::PcmF32le,
            AudioFlags::NONE,
            1,
            1,
            1,
            24_000,
        );
        assert!(matches!(
            pack_audio_frame(&f32_header, &[0_u8; 6]),
            Err(ProtoError::UnalignedPcmPayload {
                payload_len: 6,
                sample_width: 4,
                format: AudioSampleFormat::PcmF32le
            })
        ));

        // Validación en pack_audio_frame para channels != 1 y sample_rate == 0
        let mut invalid_pack_header = base_header;
        invalid_pack_header.channels = 2;
        assert!(matches!(
            pack_audio_frame(&invalid_pack_header, &[0_u8; 4]),
            Err(ProtoError::InvalidChannels(2))
        ));
        invalid_pack_header.channels = 1;
        invalid_pack_header.sample_rate = 0;
        assert!(matches!(
            pack_audio_frame(&invalid_pack_header, &[0_u8; 4]),
            Err(ProtoError::InvalidSampleRate(0))
        ));
    }

    #[test]
    fn vocal_style_id_all_10_roundtrip_and_display_names() {
        let expected_wire = [
            (VocalStyleId::Normal, "normal"),
            (VocalStyleId::CalidaCercana, "calida_cercana"),
            (VocalStyleId::Sensual, "sensual"),
            (VocalStyleId::Susurro, "susurro"),
            (VocalStyleId::Seria, "seria"),
            (VocalStyleId::Profesional, "profesional"),
            (VocalStyleId::Alegre, "alegre"),
            (VocalStyleId::Tranquila, "tranquila"),
            (VocalStyleId::Preocupacion, "preocupacion"),
            (VocalStyleId::ExplicativaDidactica, "explicativa_didactica"),
        ];

        assert_eq!(VocalStyleId::ALL.len(), 10);
        for (idx, (style, wire)) in expected_wire.iter().enumerate() {
            assert_eq!(VocalStyleId::ALL[idx], *style);
            assert_eq!(style.as_str(), *wire);
            assert!(!style.display_name_es().is_empty());

            let serialized = serde_json::to_string(style).unwrap();
            assert_eq!(serialized, format!("\"{wire}\""));
            let deserialized: VocalStyleId = serde_json::from_str(&serialized).unwrap();
            assert_eq!(deserialized, *style);
        }
    }

    #[test]
    fn voice_state_and_fact_category_roundtrip() {
        let states = [
            (VoiceState::Idle, "\"IDLE\""),
            (VoiceState::Listening, "\"LISTENING\""),
            (VoiceState::Transcribing, "\"TRANSCRIBING\""),
            (VoiceState::Thinking, "\"THINKING\""),
            (VoiceState::Speaking, "\"SPEAKING\""),
            (VoiceState::Interrupted, "\"INTERRUPTED\""),
        ];
        for (state, expected_json) in states {
            let encoded = serde_json::to_string(&state).unwrap();
            assert_eq!(encoded, expected_json);
            let decoded: VoiceState = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, state);
        }

        let categories = [
            (FactCategory::Identidad, "identidad"),
            (FactCategory::Preferencia, "preferencia"),
            (FactCategory::Relacion, "relacion"),
            (FactCategory::TrabajoProyecto, "trabajo_proyecto"),
            (FactCategory::RutinaHorario, "rutina_horario"),
            (FactCategory::SaludContexto, "salud_contexto"),
            (
                FactCategory::InstruccionPermanente,
                "instruccion_permanente",
            ),
            (FactCategory::Otro, "otro"),
        ];
        assert_eq!(FactCategory::ALL.len(), 8);
        for (cat, wire) in categories {
            assert_eq!(cat.as_str(), wire);
            let encoded = serde_json::to_string(&cat).unwrap();
            assert_eq!(encoded, format!("\"{wire}\""));
            let decoded: FactCategory = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, cat);
        }
    }

    #[test]
    fn control_envelope_and_dtos_roundtrip() {
        let fact = MemoryFactDTO {
            id: 42,
            fact_key: "usuario.nombre".to_owned(),
            category: FactCategory::Identidad,
            subject: "Juan".to_owned(),
            content: "El usuario se llama Juan".to_owned(),
            confidence: 0.98,
            valid_from: 1_796_399_000,
            valid_until: None,
            superseded_by: None,
            is_deleted: false,
            created_at: 1_796_399_000,
            updated_at: 1_796_399_000,
            score: Some(0.91),
        };
        let fact_json = serde_json::to_string(&fact).unwrap();
        let fact_back: MemoryFactDTO = serde_json::from_str(&fact_json).unwrap();
        assert_eq!(fact_back, fact);

        let task = AgentTaskDTO {
            task_id: "task-001".to_owned(),
            agent_role: "researcher".to_owned(),
            title: "Resumen técnico".to_owned(),
            status: "running".to_owned(),
            progress_pct: 65,
            step_es: "Analizando documentos".to_owned(),
            summary_es: None,
            created_at_ms: 1_796_399_000_000,
            updated_at_ms: 1_796_399_010_000,
            estimated_cost_units: 0.15,
        };
        let env = ControlEnvelope::new(msg_types::AGENT_TASK_UPDATE, 4, 12, &task).unwrap();
        assert_eq!(env.v, 1);
        assert_eq!(env.msg_type, "agent.task_update");
        assert_eq!(env.epoch, 4);
        assert_eq!(env.turn_id, 12);
        assert!(!env.msg_id.is_empty());
        assert!(env.ts_ms > 0);

        let raw_json = serde_json::to_string(&env).unwrap();
        let raw_value: serde_json::Value = serde_json::from_str(&raw_json).unwrap();
        assert_eq!(raw_value["type"], "agent.task_update");
        assert_eq!(raw_value["v"], 1);

        let decoded_env: ControlEnvelope = serde_json::from_str(&raw_json).unwrap();
        assert_eq!(decoded_env, env);
        let decoded_task: AgentTaskDTO = decoded_env.parse_payload().unwrap();
        assert_eq!(decoded_task, task);
    }

    #[test]
    fn all_backend_and_ui_payloads_roundtrip_and_defaults() {
        let ack = SessionHelloAckPayload {
            session_id: "sess-1".to_owned(),
            audio_mode: "ui_owns".to_owned(),
            voice_identity: "maple_es_v1".to_owned(),
            vocal_style: VocalStyleId::CalidaCercana,
            fsm_state: VoiceState::Idle,
            privacy: PrivacyState::default(),
            vram_profile: "8gb".to_owned(),
        };
        let ack_env = ControlEnvelope::new(msg_types::SESSION_HELLO_ACK, 1, 0, &ack).unwrap();
        assert_eq!(
            ack_env.parse_payload::<SessionHelloAckPayload>().unwrap(),
            ack
        );

        let fsm = FsmStateChangedPayload {
            from_state: VoiceState::Idle,
            to_state: VoiceState::Listening,
            reason: "wake_word".to_owned(),
            transition_ms: 3.2,
        };
        assert_eq!(
            serde_json::from_str::<FsmStateChangedPayload>(&serde_json::to_string(&fsm).unwrap())
                .unwrap(),
            fsm
        );

        let levels = AudioLevelsPayload {
            mic_rms_db: -22.5,
            mic_peak_db: -12.0,
            tts_rms_db: -60.0,
            vad_prob: 0.87,
            aec_active: true,
            out_buffer_ms: 120,
        };
        assert_eq!(
            serde_json::from_str::<AudioLevelsPayload>(&serde_json::to_string(&levels).unwrap())
                .unwrap(),
            levels
        );

        // Verifica defaults desde JSON mínimo (como lo emitiría Pydantic con omisiones)
        let stt: SttTranscriptPayload = serde_json::from_str(
            r#"{"is_final":true,"text":"Hola Maple","confidence":0.95,"duration_ms":850,"no_speech_prob":0.02}"#,
        )
        .unwrap();
        assert_eq!(stt.language, "es");

        let llm = LlmTokenPayload {
            delta: "Hola".to_owned(),
            chunk_index: 0,
            is_done: false,
            finish_reason: None,
            ttft_ms: Some(140.5),
            tok_per_sec: None,
        };
        assert_eq!(
            serde_json::from_str::<LlmTokenPayload>(&serde_json::to_string(&llm).unwrap()).unwrap(),
            llm
        );

        let tts_meta: TtsChunkMetaPayload = serde_json::from_str(
            r#"{"chunk_index":1,"text_spoken":"Buenos días","vocal_style":"explicativa_didactica","style_source":"llm_tag","gain_db":0.0}"#,
        )
        .unwrap();
        assert_eq!(tts_meta.sample_rate, 24_000);
        assert_eq!(tts_meta.vocal_style, VocalStyleId::ExplicativaDidactica);

        let cancel = TtsCancelOutputPayload {
            target_epoch: 5,
            target_turn_id: 2,
            reason: "barge_in".to_owned(),
        };
        assert_eq!(
            serde_json::from_str::<TtsCancelOutputPayload>(
                &serde_json::to_string(&cancel).unwrap()
            )
            .unwrap(),
            cancel
        );

        let style_changed = VoiceStyleChangedPayload {
            voice_identity: "maple_es_v1".to_owned(),
            previous_style: VocalStyleId::Normal,
            new_style: VocalStyleId::Susurro,
            trigger: "natural_intent".to_owned(),
            confidence: 0.92,
            matched_phrase: Some("susúrrame".to_owned()),
        };
        assert_eq!(
            serde_json::from_str::<VoiceStyleChangedPayload>(
                &serde_json::to_string(&style_changed).unwrap()
            )
            .unwrap(),
            style_changed
        );

        let list_res = MemoryListResultPayload {
            request_id: "req-1".to_owned(),
            items: vec![],
            summaries: vec![SummaryDTO {
                id: 1,
                session_id: "sess-1".to_owned(),
                level: "rolling_window".to_owned(),
                start_turn_index: 0,
                end_turn_index: 5,
                summary_text: "Conversación inicial".to_owned(),
                token_count_est: 64,
                superseded_by: None,
                created_at: 1_796_399_000,
                score: None,
            }],
            total: 1,
            has_more: false,
        };
        assert_eq!(
            serde_json::from_str::<MemoryListResultPayload>(
                &serde_json::to_string(&list_res).unwrap()
            )
            .unwrap(),
            list_res
        );

        let mutated = MemoryMutatedPayload {
            action: "deleted".to_owned(),
            fact: None,
            fact_id: 42,
            superseded_fact_id: None,
        };
        assert_eq!(
            serde_json::from_str::<MemoryMutatedPayload>(&serde_json::to_string(&mutated).unwrap())
                .unwrap(),
            mutated
        );

        let health = SystemHealthPayload {
            llama_server_ok: true,
            stt_ok: true,
            tts_ok: true,
            vram_used_mib: Some(4200),
            vram_total_mib: 8192,
            ram_used_mib: 6144,
            context_usage_ratio: 0.25,
        };
        assert_eq!(
            serde_json::from_str::<SystemHealthPayload>(&serde_json::to_string(&health).unwrap())
                .unwrap(),
            health
        );

        let err = SystemErrorPayload {
            code: "TTS_TIMEOUT".to_owned(),
            severity: "warn".to_owned(),
            message_es: "Tiempo de espera agotado en síntesis".to_owned(),
            recoverable: true,
        };
        assert_eq!(
            serde_json::from_str::<SystemErrorPayload>(&serde_json::to_string(&err).unwrap())
                .unwrap(),
            err
        );

        // Payloads UI -> Backend
        let hello: SessionHelloPayload = serde_json::from_str(
            r#"{"client_name":"milixita-ui","client_version":"0.1.0","audio_mode":"ui_owns"}"#,
        )
        .unwrap();
        assert_eq!(hello.preferred_in_rate, 16_000);
        assert_eq!(hello.preferred_out_rate, 24_000);

        let barge_in: VoiceBargeInPayload =
            serde_json::from_str(r#"{"reason":"ui_stop"}"#).unwrap();
        assert!(barge_in.preserve_listening);

        let set_style: VoiceSetStylePayload =
            serde_json::from_str(r#"{"style_id":"seria"}"#).unwrap();
        assert_eq!(set_style.style_id, VocalStyleId::Seria);
        assert!(!set_style.persist_default);

        let ptt = VoicePttActionPayload {
            action: "press".to_owned(),
        };
        assert_eq!(
            serde_json::from_str::<VoicePttActionPayload>(&serde_json::to_string(&ptt).unwrap())
                .unwrap(),
            ptt
        );

        let chat: ChatSendTextPayload = serde_json::from_str(r#"{"text":"Hola"}"#).unwrap();
        assert!(chat.speak_response);

        let priv_set = PrivacySetPayload {
            mic_muted: Some(true),
            ..PrivacySetPayload::default()
        };
        assert_eq!(
            serde_json::from_str::<PrivacySetPayload>(&serde_json::to_string(&priv_set).unwrap())
                .unwrap(),
            priv_set
        );

        let mem_q: MemoryQueryPayload = serde_json::from_str(r#"{"request_id":"q1"}"#).unwrap();
        assert_eq!(mem_q.limit, 50);
        assert_eq!(mem_q.offset, 0);

        let mem_upsert: MemoryUpsertFactPayload = serde_json::from_str(
            r#"{"request_id":"u1","fact_key":"k","category":"preferencia","content":"café"}"#,
        )
        .unwrap();
        assert!((mem_upsert.confidence - 1.0).abs() < f64::EPSILON);

        let mem_correct = MemoryCorrectFactPayload {
            request_id: "c1".to_owned(),
            fact_id: 7,
            new_content: "té verde".to_owned(),
            new_category: Some(FactCategory::Preferencia),
        };
        assert_eq!(
            serde_json::from_str::<MemoryCorrectFactPayload>(
                &serde_json::to_string(&mem_correct).unwrap()
            )
            .unwrap(),
            mem_correct
        );

        let mem_del: MemoryDeleteFactPayload =
            serde_json::from_str(r#"{"request_id":"d1","fact_id":7}"#).unwrap();
        assert!(mem_del.hard_purge_index);

        let mem_forget = MemoryForgetTopicPayload {
            request_id: "f1".to_owned(),
            topic_query: "café".to_owned(),
        };
        assert_eq!(
            serde_json::from_str::<MemoryForgetTopicPayload>(
                &serde_json::to_string(&mem_forget).unwrap()
            )
            .unwrap(),
            mem_forget
        );

        let agent_q: AgentQueryTasksPayload = serde_json::from_str("{}").unwrap();
        assert!(!agent_q.include_finished);
        assert_eq!(agent_q.limit, 50);

        let agent_cancel = AgentCancelTaskPayload {
            task_id: "task-001".to_owned(),
        };
        assert_eq!(
            serde_json::from_str::<AgentCancelTaskPayload>(
                &serde_json::to_string(&agent_cancel).unwrap()
            )
            .unwrap(),
            agent_cancel
        );
    }
}
