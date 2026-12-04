//! Estado puro y máquina de actualización reactiva para `milixita-ui`.

use std::fmt;

use milixita_audio::{AudioLevelsSnapshot, MIN_DB};
use milixita_proto::{
    AgentTaskDTO, AudioLevelsPayload, ControlEnvelope, FactCategory, FsmStateChangedPayload,
    LlmTokenPayload, MemoryFactDTO, MemoryListResultPayload, MemoryMutatedPayload, PrivacyState,
    SessionHelloAckPayload, SttTranscriptPayload, SummaryDTO, SystemErrorPayload,
    SystemHealthPayload, TtsCancelOutputPayload, TtsChunkMetaPayload, VocalStyleId, VoiceState,
    VoiceStyleChangedPayload, msg_types,
};

/// Pestañas principales del panel central.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TabId {
    #[default]
    Conversacion,
    Memoria,
    Tareas,
}

impl TabId {
    /// Etiqueta en español para la pestaña.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Conversacion => "Conversación",
            Self::Memoria => "Memoria",
            Self::Tareas => "Tareas",
        }
    }
}

/// Autor de un mensaje en el historial conversacional.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatAuthor {
    Usuario,
    Asistente,
    Sistema,
}

impl ChatAuthor {
    /// Etiqueta legible en español.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Usuario => "Tú",
            Self::Asistente => "Yuuki",
            Self::Sistema => "Sistema",
        }
    }
}

/// Entrada del historial conversacional en tiempo real.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub id: u64,
    pub author: ChatAuthor,
    pub text: String,
    pub style: Option<VocalStyleId>,
    pub meta: Option<String>,
}

/// Estado de la conexión WebSocket doble hacia `milixita-server`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum WsConnectionStatus {
    #[default]
    Desconectado,
    Conectando,
    Conectado,
    Reconectando {
        intento: u32,
        motivo: String,
    },
}

impl WsConnectionStatus {
    /// Texto compacto en español para la barra superior.
    #[must_use]
    pub fn label_es(&self) -> String {
        match self {
            Self::Desconectado => "Desconectado".to_owned(),
            Self::Conectando => "Conectando...".to_owned(),
            Self::Conectado => "Conectado".to_owned(),
            Self::Reconectando { intento, .. } => format!("Reconectando (#{intento})"),
        }
    }
}

/// Estado del subsistema de audio local en la UI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioSubsystemStatus {
    PipeWireActivo { aec_active: bool },
    BackendOwnsFallback(String),
    ModoTextoSinAudio,
}

impl Default for AudioSubsystemStatus {
    fn default() -> Self {
        Self::ModoTextoSinAudio
    }
}

impl AudioSubsystemStatus {
    /// Etiqueta en español para la barra superior.
    #[must_use]
    pub fn label_es(&self) -> &'static str {
        match self {
            Self::PipeWireActivo { aec_active: true } => "PipeWire AEC: Activo",
            Self::PipeWireActivo { aec_active: false } => "PipeWire: Sin AEC (defecto)",
            Self::BackendOwnsFallback(_) => "Audio: Fallback texto (backend_owns)",
            Self::ModoTextoSinAudio => "Audio: Modo texto (--no-audio)",
        }
    }
}

/// Opción de filtro de categoría en el selector de memoria.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CategoryFilterOption {
    #[default]
    Todas,
    Categoria(FactCategory),
}

impl CategoryFilterOption {
    /// Lista estática de opciones para `pick_list`.
    pub const ALL: [Self; 9] = [
        Self::Todas,
        Self::Categoria(FactCategory::Identidad),
        Self::Categoria(FactCategory::Preferencia),
        Self::Categoria(FactCategory::Relacion),
        Self::Categoria(FactCategory::TrabajoProyecto),
        Self::Categoria(FactCategory::RutinaHorario),
        Self::Categoria(FactCategory::SaludContexto),
        Self::Categoria(FactCategory::InstruccionPermanente),
        Self::Categoria(FactCategory::Otro),
    ];

    /// Devuelve el código `snake_case` del protocolo o `None` si es `Todas`.
    #[must_use]
    pub const fn as_protocol_str(self) -> Option<&'static str> {
        match self {
            Self::Todas => None,
            Self::Categoria(cat) => Some(cat.as_str()),
        }
    }
}

impl fmt::Display for CategoryFilterOption {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Todas => f.write_str("Todas las categorías"),
            Self::Categoria(cat) => f.write_str(cat.display_name_es()),
        }
    }
}

/// Filtros activos en la pestaña Memoria.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MemoryFilterState {
    pub query: String,
    pub category: CategoryFilterOption,
    pub include_superseded: bool,
    pub include_deleted: bool,
}

/// Estado de edición inline de un hecho existente.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryEditState {
    pub fact_id: i64,
    pub content: String,
    pub category: FactCategory,
}

/// Formulario para crear o actualizar manualmente un hecho de memoria.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewFactFormState {
    pub fact_key: String,
    pub category: FactCategory,
    pub content: String,
}

impl Default for NewFactFormState {
    fn default() -> Self {
        Self {
            fact_key: String::new(),
            category: FactCategory::Otro,
            content: String::new(),
        }
    }
}

/// Aviso no bloqueante mostrado en la interfaz.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UiNotice {
    pub is_error: bool,
    pub message: String,
}

/// Efecto lateral solicitado tras procesar un `ControlEnvelope`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateSideEffect {
    InterruptAudioOutput {
        target_epoch: u32,
    },
    SyncAudioMutes {
        mic_muted: bool,
        speaker_muted: bool,
    },
}

/// Estado integral de la aplicación `milixita-ui`.
#[derive(Debug, Clone)]
pub struct AppState {
    // Conexión y sesión
    pub ws_status: WsConnectionStatus,
    pub session_id: Option<String>,
    pub vram_profile: String,
    pub voice_identity: String,
    pub vocal_style: VocalStyleId,
    pub fsm_state: VoiceState,
    pub fsm_reason: String,
    pub active_epoch: u32,
    pub active_turn_id: u32,
    pub privacy: PrivacyState,
    pub audio_status: AudioSubsystemStatus,
    pub ptt_pressed: bool,

    // Métricas instantáneas de audio
    pub mic_rms_db: f64,
    pub mic_peak_db: f64,
    pub tts_rms_db: f64,
    pub vad_prob: f64,
    pub out_buffer_ms: u32,
    pub aec_active: bool,

    // Salud del runtime
    pub health: Option<SystemHealthPayload>,

    // Conversación
    pub active_tab: TabId,
    pub messages: Vec<ChatMessage>,
    pub next_msg_id: u64,
    pub streaming_assistant_text: String,
    pub streaming_ttft_ms: Option<f64>,
    pub streaming_tok_per_sec: Option<f64>,
    pub partial_transcript: String,
    pub chat_input: String,
    pub speak_response: bool,

    // Memoria persistente
    pub memory_facts: Vec<MemoryFactDTO>,
    pub memory_summaries: Vec<SummaryDTO>,
    pub memory_total: u64,
    pub memory_filter: MemoryFilterState,
    pub memory_edit: Option<MemoryEditState>,
    pub new_fact: NewFactFormState,

    // Tareas en segundo plano
    pub tasks: Vec<AgentTaskDTO>,
    pub include_finished_tasks: bool,

    // Aviso no bloqueante
    pub notice: Option<UiNotice>,
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            ws_status: WsConnectionStatus::Desconectado,
            session_id: None,
            vram_profile: "completo".to_owned(),
            voice_identity: "maple_es_v1".to_owned(),
            vocal_style: VocalStyleId::Normal,
            fsm_state: VoiceState::Idle,
            fsm_reason: "inicio".to_owned(),
            active_epoch: 0,
            active_turn_id: 0,
            privacy: PrivacyState::default(),
            audio_status: AudioSubsystemStatus::default(),
            ptt_pressed: false,
            mic_rms_db: MIN_DB,
            mic_peak_db: MIN_DB,
            tts_rms_db: MIN_DB,
            vad_prob: 0.0,
            out_buffer_ms: 0,
            aec_active: false,
            health: None,
            active_tab: TabId::Conversacion,
            messages: Vec::new(),
            next_msg_id: 1,
            streaming_assistant_text: String::new(),
            streaming_ttft_ms: None,
            streaming_tok_per_sec: None,
            partial_transcript: String::new(),
            chat_input: String::new(),
            speak_response: true,
            memory_facts: Vec::new(),
            memory_summaries: Vec::new(),
            memory_total: 0,
            memory_filter: MemoryFilterState::default(),
            memory_edit: None,
            new_fact: NewFactFormState::default(),
            tasks: Vec::new(),
            include_finished_tasks: false,
            notice: None,
        }
    }
}

impl AppState {
    /// Crea un estado inicial con el estado del subsistema de audio resuelto al arrancar.
    #[must_use]
    pub fn new(audio_status: AudioSubsystemStatus) -> Self {
        let notice = match &audio_status {
            AudioSubsystemStatus::BackendOwnsFallback(reason) => Some(UiNotice {
                is_error: false,
                message: format!(
                    "PipeWire no disponible ({reason}). Continuando en modo texto (backend_owns)."
                ),
            }),
            _ => None,
        };
        let aec_active = matches!(
            audio_status,
            AudioSubsystemStatus::PipeWireActivo { aec_active: true }
        );
        Self {
            audio_status,
            aec_active,
            notice,
            ..Self::default()
        }
    }

    /// Añade un mensaje al historial conversacional asignando un ID monotónico.
    pub fn push_message(
        &mut self,
        author: ChatAuthor,
        text: impl Into<String>,
        style: Option<VocalStyleId>,
        meta: Option<String>,
    ) {
        let content = text.into();
        if content.trim().is_empty() {
            return;
        }
        let id = self.next_msg_id;
        self.next_msg_id += 1;
        self.messages.push(ChatMessage {
            id,
            author,
            text: content,
            style,
            meta,
        });
    }

    /// Consolida el texto en streaming del asistente como mensaje terminado en el historial.
    pub fn finalize_streaming_assistant(&mut self, meta: Option<String>) {
        if self.streaming_assistant_text.trim().is_empty() {
            self.streaming_assistant_text.clear();
            self.streaming_ttft_ms = None;
            self.streaming_tok_per_sec = None;
            return;
        }
        let text = std::mem::take(&mut self.streaming_assistant_text);
        let style = Some(self.vocal_style);
        let computed_meta =
            meta.or_else(
                || match (self.streaming_ttft_ms, self.streaming_tok_per_sec) {
                    (Some(ttft), Some(tps)) => Some(format!("TTFT {ttft:.0} ms · {tps:.1} tok/s")),
                    (Some(ttft), None) => Some(format!("TTFT {ttft:.0} ms")),
                    (None, Some(tps)) => Some(format!("{tps:.1} tok/s")),
                    (None, None) => None,
                },
            );
        self.streaming_ttft_ms = None;
        self.streaming_tok_per_sec = None;
        self.push_message(ChatAuthor::Asistente, text, style, computed_meta);
    }

    /// Actualiza los medidores locales directamente desde el `AudioHandle` de PipeWire.
    pub fn apply_local_audio_levels(&mut self, snap: AudioLevelsSnapshot) {
        self.mic_rms_db = snap.mic_rms_db;
        self.mic_peak_db = snap.mic_peak_db;
        self.tts_rms_db = snap.tts_rms_db;
        self.out_buffer_ms = snap.out_buffer_ms;
        self.aec_active = snap.aec_active;
        if let AudioSubsystemStatus::PipeWireActivo { aec_active } = &mut self.audio_status {
            *aec_active = snap.aec_active;
        }
    }

    /// Aplica un `ControlEnvelope` entrante de `/ws/v1/control` sobre el estado de la UI.
    pub fn apply_control_envelope(&mut self, env: &ControlEnvelope) -> Vec<StateSideEffect> {
        let mut effects = Vec::new();
        self.active_epoch = self.active_epoch.max(env.epoch);
        self.active_turn_id = self.active_turn_id.max(env.turn_id);

        match env.msg_type.as_str() {
            msg_types::SESSION_HELLO_ACK => {
                if let Ok(payload) = env.parse_payload::<SessionHelloAckPayload>() {
                    effects.extend(self.handle_session_hello_ack(payload, env.epoch, env.turn_id));
                }
            }
            msg_types::FSM_STATE_CHANGED => {
                if let Ok(payload) = env.parse_payload::<FsmStateChangedPayload>() {
                    self.handle_fsm_state_changed(payload, env.epoch, env.turn_id);
                }
            }
            msg_types::AUDIO_LEVELS => {
                if let Ok(payload) = env.parse_payload::<AudioLevelsPayload>() {
                    self.handle_audio_levels(payload);
                }
            }
            msg_types::STT_TRANSCRIPT => {
                if let Ok(payload) = env.parse_payload::<SttTranscriptPayload>() {
                    self.handle_stt_transcript(payload);
                }
            }
            msg_types::LLM_TOKEN => {
                if let Ok(payload) = env.parse_payload::<LlmTokenPayload>() {
                    self.handle_llm_token(payload);
                }
            }
            msg_types::TTS_CHUNK_META => {
                if let Ok(payload) = env.parse_payload::<TtsChunkMetaPayload>() {
                    self.handle_tts_chunk_meta(payload);
                }
            }
            msg_types::TTS_CANCEL_OUTPUT => {
                if let Ok(payload) = env.parse_payload::<TtsCancelOutputPayload>() {
                    effects.push(self.handle_tts_cancel_output(env.epoch, payload));
                }
            }
            msg_types::VOICE_STYLE_CHANGED => {
                if let Ok(payload) = env.parse_payload::<VoiceStyleChangedPayload>() {
                    self.handle_voice_style_changed(payload);
                }
            }
            msg_types::PRIVACY_STATE => {
                if let Ok(payload) = env.parse_payload::<PrivacyState>() {
                    effects.push(self.handle_privacy_state(payload));
                }
            }
            msg_types::MEMORY_LIST_RESULT => {
                if let Ok(payload) = env.parse_payload::<MemoryListResultPayload>() {
                    self.handle_memory_list_result(payload);
                }
            }
            msg_types::MEMORY_MUTATED => {
                if let Ok(payload) = env.parse_payload::<MemoryMutatedPayload>() {
                    self.handle_memory_mutated(payload);
                }
            }
            msg_types::AGENT_TASK_UPDATE => {
                if let Ok(payload) = env.parse_payload::<AgentTaskDTO>() {
                    self.handle_agent_task_update(payload);
                }
            }
            msg_types::SYSTEM_HEALTH => {
                if let Ok(payload) = env.parse_payload::<SystemHealthPayload>() {
                    self.handle_system_health(payload);
                }
            }
            msg_types::SYSTEM_ERROR => {
                if let Ok(payload) = env.parse_payload::<SystemErrorPayload>() {
                    self.handle_system_error(payload);
                }
            }
            _ => {}
        }

        effects
    }

    pub fn handle_session_hello_ack(
        &mut self,
        payload: SessionHelloAckPayload,
        epoch: u32,
        turn_id: u32,
    ) -> Vec<StateSideEffect> {
        self.session_id = Some(payload.session_id);
        self.voice_identity = payload.voice_identity;
        self.vocal_style = payload.vocal_style;
        self.fsm_state = payload.fsm_state;
        self.privacy = payload.privacy;
        self.vram_profile = payload.vram_profile;
        self.active_epoch = epoch;
        self.active_turn_id = turn_id;
        self.ws_status = WsConnectionStatus::Conectado;
        vec![StateSideEffect::SyncAudioMutes {
            mic_muted: payload.privacy.mic_muted,
            speaker_muted: payload.privacy.speaker_muted,
        }]
    }

    pub fn handle_fsm_state_changed(
        &mut self,
        payload: FsmStateChangedPayload,
        epoch: u32,
        turn_id: u32,
    ) {
        self.fsm_state = payload.to_state;
        self.fsm_reason = payload.reason;
        self.active_epoch = epoch;
        self.active_turn_id = turn_id;
        if payload.to_state != VoiceState::Listening {
            self.ptt_pressed = false;
        }
    }

    pub fn handle_audio_levels(&mut self, payload: AudioLevelsPayload) {
        self.vad_prob = payload.vad_prob.clamp(0.0, 1.0);
        // En modo ui_owns, los niveles locales de PipeWire prevalecen para evitar sobrescrituras.
        if !matches!(
            self.audio_status,
            AudioSubsystemStatus::PipeWireActivo { .. }
        ) {
            self.mic_rms_db = payload.mic_rms_db;
            self.mic_peak_db = payload.mic_peak_db;
            self.tts_rms_db = payload.tts_rms_db;
            self.out_buffer_ms = payload.out_buffer_ms;
            self.aec_active = payload.aec_active;
        }
    }

    pub fn handle_stt_transcript(&mut self, payload: SttTranscriptPayload) {
        if payload.is_final {
            self.partial_transcript.clear();
            let meta = format!(
                "STT {} ms · conf {:.0}%",
                payload.duration_ms,
                payload.confidence * 100.0
            );
            self.push_message(ChatAuthor::Usuario, payload.text, None, Some(meta));
        } else {
            self.partial_transcript = payload.text;
        }
    }

    pub fn handle_llm_token(&mut self, payload: LlmTokenPayload) {
        if !payload.delta.is_empty() {
            self.streaming_assistant_text.push_str(&payload.delta);
        }
        if payload.ttft_ms.is_some() {
            self.streaming_ttft_ms = payload.ttft_ms;
        }
        if payload.tok_per_sec.is_some() {
            self.streaming_tok_per_sec = payload.tok_per_sec;
        }
        if payload.is_done {
            let reason_meta = payload.finish_reason.as_deref().and_then(|r| {
                if r == "interrupted" || r == "cancelled" {
                    Some("interrumpido".to_owned())
                } else {
                    None
                }
            });
            self.finalize_streaming_assistant(reason_meta);
        }
    }

    pub fn handle_tts_chunk_meta(&mut self, payload: TtsChunkMetaPayload) {
        self.vocal_style = payload.vocal_style;
    }

    pub fn handle_tts_cancel_output(
        &mut self,
        env_epoch: u32,
        payload: TtsCancelOutputPayload,
    ) -> StateSideEffect {
        let next_epoch = self.active_epoch.max(env_epoch).max(payload.target_epoch);
        self.active_epoch = next_epoch;
        self.active_turn_id = payload.target_turn_id;
        self.fsm_state = VoiceState::Interrupted;
        self.fsm_reason = payload.reason.clone();
        self.finalize_streaming_assistant(Some(format!("interrumpido ({})", payload.reason)));
        StateSideEffect::InterruptAudioOutput {
            target_epoch: next_epoch,
        }
    }

    pub fn handle_voice_style_changed(&mut self, payload: VoiceStyleChangedPayload) {
        if !payload.voice_identity.is_empty() {
            self.voice_identity = payload.voice_identity;
        }
        self.vocal_style = payload.new_style;
    }

    pub fn handle_privacy_state(&mut self, payload: PrivacyState) -> StateSideEffect {
        self.privacy = payload;
        if !payload.ptt_mode {
            self.ptt_pressed = false;
        }
        StateSideEffect::SyncAudioMutes {
            mic_muted: payload.mic_muted,
            speaker_muted: payload.speaker_muted,
        }
    }

    pub fn handle_memory_list_result(&mut self, payload: MemoryListResultPayload) {
        self.memory_facts = payload.items;
        self.memory_summaries = payload.summaries;
        self.memory_total = payload.total;
    }

    pub fn handle_memory_mutated(&mut self, payload: MemoryMutatedPayload) {
        if let Some(sup_id) = payload.superseded_fact_id {
            if self.memory_filter.include_superseded {
                if let Some(existing) = self.memory_facts.iter_mut().find(|f| f.id == sup_id) {
                    existing.superseded_by = Some(payload.fact_id);
                }
            } else {
                let prev_len = self.memory_facts.len();
                self.memory_facts.retain(|f| f.id != sup_id);
                if self.memory_facts.len() < prev_len {
                    self.memory_total = self.memory_total.saturating_sub(1);
                }
            }
        }

        if payload.action == "deleted" {
            if self.memory_filter.include_deleted {
                if let Some(existing) = self
                    .memory_facts
                    .iter_mut()
                    .find(|f| f.id == payload.fact_id)
                {
                    existing.is_deleted = true;
                }
            } else {
                let prev_len = self.memory_facts.len();
                self.memory_facts.retain(|f| f.id != payload.fact_id);
                if self.memory_facts.len() < prev_len {
                    self.memory_total = self.memory_total.saturating_sub(1);
                }
            }
            if let Some(edit) = &self.memory_edit
                && edit.fact_id == payload.fact_id
            {
                self.memory_edit = None;
            }
            return;
        }

        if let Some(fact) = payload.fact {
            if let Some(existing) = self.memory_facts.iter_mut().find(|f| f.id == fact.id) {
                *existing = fact;
            } else {
                self.memory_facts.insert(0, fact);
                self.memory_total = self.memory_total.saturating_add(1);
            }
        }
    }

    pub fn handle_agent_task_update(&mut self, payload: AgentTaskDTO) {
        if let Some(existing) = self
            .tasks
            .iter_mut()
            .find(|task| task.task_id == payload.task_id)
        {
            *existing = payload;
        } else {
            self.tasks.insert(0, payload);
        }
        self.tasks
            .sort_by(|a, b| b.updated_at_ms.cmp(&a.updated_at_ms));
    }

    pub fn handle_system_health(&mut self, payload: SystemHealthPayload) {
        self.health = Some(payload);
    }

    pub fn handle_system_error(&mut self, payload: SystemErrorPayload) {
        let is_error = payload.severity.eq_ignore_ascii_case("error")
            || payload.severity.eq_ignore_ascii_case("critical")
            || payload.severity.eq_ignore_ascii_case("fatal");
        self.notice = Some(UiNotice {
            is_error,
            message: format!("[{}] {}", payload.code, payload.message_es),
        });
    }
}

/// Normaliza un nivel dBFS (`-60..0`) al rango `0.0..=1.0` para barras de nivel.
#[must_use]
pub fn db_to_meter_ratio(db: f64) -> f32 {
    if !db.is_finite() || db <= -60.0 {
        return 0.0;
    }
    if db >= 0.0 {
        return 1.0;
    }
    ((db + 60.0) / 60.0) as f32
}

/// Código corto canónico para mostrar en el indicador FSM.
#[must_use]
pub const fn fsm_code(state: VoiceState) -> &'static str {
    match state {
        VoiceState::Idle => "IDLE",
        VoiceState::Listening => "LISTENING",
        VoiceState::Transcribing => "TRANSCRIBING",
        VoiceState::Thinking => "THINKING",
        VoiceState::Speaking => "SPEAKING",
        VoiceState::Interrupted => "INTERRUPTED",
    }
}

/// Traduce estados internos de tareas de agente a etiquetas legibles en español.
#[must_use]
pub fn task_status_label_es(status: &str) -> &'static str {
    match status {
        "queued" => "En cola",
        "running" => "En ejecución",
        "completed" => "Completada",
        "failed" => "Fallida",
        "cancelled" => "Cancelada",
        _ => "Desconocido",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_fact(id: i64, key: &str, content: &str) -> MemoryFactDTO {
        MemoryFactDTO {
            id,
            fact_key: key.to_owned(),
            category: FactCategory::Preferencia,
            subject: "usuario".to_owned(),
            content: content.to_owned(),
            confidence: 0.95,
            valid_from: 1_700_000_000,
            valid_until: None,
            superseded_by: None,
            is_deleted: false,
            created_at: 1_700_000_000,
            updated_at: 1_700_000_000,
            score: Some(0.88),
        }
    }

    #[test]
    fn llm_token_streams_and_finalizes_message() {
        let mut state = AppState::default();
        state.vocal_style = VocalStyleId::CalidaCercana;

        let tok1 = ControlEnvelope::new(
            msg_types::LLM_TOKEN,
            1,
            3,
            &LlmTokenPayload {
                delta: "Hola".to_owned(),
                chunk_index: 0,
                is_done: false,
                finish_reason: None,
                ttft_ms: Some(125.0),
                tok_per_sec: None,
            },
        )
        .unwrap();
        state.apply_control_envelope(&tok1);
        assert_eq!(state.streaming_assistant_text, "Hola");
        assert!(state.messages.is_empty());

        let tok2 = ControlEnvelope::new(
            msg_types::LLM_TOKEN,
            1,
            3,
            &LlmTokenPayload {
                delta: " Juan.".to_owned(),
                chunk_index: 1,
                is_done: true,
                finish_reason: Some("stop".to_owned()),
                ttft_ms: None,
                tok_per_sec: Some(42.5),
            },
        )
        .unwrap();
        state.apply_control_envelope(&tok2);

        assert!(state.streaming_assistant_text.is_empty());
        assert_eq!(state.messages.len(), 1);
        assert_eq!(state.messages[0].author, ChatAuthor::Asistente);
        assert_eq!(state.messages[0].text, "Hola Juan.");
        assert_eq!(state.messages[0].style, Some(VocalStyleId::CalidaCercana));
        assert_eq!(
            state.messages[0].meta.as_deref(),
            Some("TTFT 125 ms · 42.5 tok/s")
        );
    }

    #[test]
    fn voice_style_changed_updates_style_preserving_identity() {
        let mut state = AppState::default();
        let env = ControlEnvelope::new(
            msg_types::VOICE_STYLE_CHANGED,
            2,
            4,
            &VoiceStyleChangedPayload {
                voice_identity: "maple_es_v1".to_owned(),
                previous_style: VocalStyleId::Normal,
                new_style: VocalStyleId::Susurro,
                trigger: "ui_manual".to_owned(),
                confidence: 1.0,
                matched_phrase: None,
            },
        )
        .unwrap();

        state.apply_control_envelope(&env);
        assert_eq!(state.voice_identity, "maple_es_v1");
        assert_eq!(state.vocal_style, VocalStyleId::Susurro);
    }

    #[test]
    fn memory_list_and_mutated_update_facts_reactively() {
        let mut state = AppState::default();
        let list_env = ControlEnvelope::new(
            msg_types::MEMORY_LIST_RESULT,
            1,
            1,
            &MemoryListResultPayload {
                request_id: "req-1".to_owned(),
                items: vec![sample_fact(10, "bebida", "Prefiere café solo")],
                summaries: vec![],
                total: 1,
                has_more: false,
            },
        )
        .unwrap();
        state.apply_control_envelope(&list_env);
        assert_eq!(state.memory_facts.len(), 1);
        assert_eq!(state.memory_total, 1);

        // Corrección versionada: reemplaza id 10 por id 11
        let superseded_env = ControlEnvelope::new(
            msg_types::MEMORY_MUTATED,
            1,
            2,
            &MemoryMutatedPayload {
                action: "superseded".to_owned(),
                fact: Some(sample_fact(11, "bebida", "Prefiere té verde")),
                fact_id: 11,
                superseded_fact_id: Some(10),
            },
        )
        .unwrap();
        state.apply_control_envelope(&superseded_env);
        assert_eq!(state.memory_facts.len(), 1);
        assert_eq!(state.memory_facts[0].id, 11);
        assert_eq!(state.memory_facts[0].content, "Prefiere té verde");

        // Borrado lógico
        let deleted_env = ControlEnvelope::new(
            msg_types::MEMORY_MUTATED,
            1,
            3,
            &MemoryMutatedPayload {
                action: "deleted".to_owned(),
                fact: None,
                fact_id: 11,
                superseded_fact_id: None,
            },
        )
        .unwrap();
        state.apply_control_envelope(&deleted_env);
        assert!(state.memory_facts.is_empty());
        assert_eq!(state.memory_total, 0);
    }

    #[test]
    fn agent_task_update_inserts_updates_and_sorts_by_recency() {
        let mut state = AppState::default();

        let task_a = AgentTaskDTO {
            task_id: "t-1".to_owned(),
            agent_role: "researcher".to_owned(),
            title: "Buscar documentación".to_owned(),
            status: "running".to_owned(),
            progress_pct: 30,
            step_es: "Leyendo índice".to_owned(),
            summary_es: None,
            created_at_ms: 1000,
            updated_at_ms: 1500,
            estimated_cost_units: 0.1,
        };
        state.apply_control_envelope(
            &ControlEnvelope::new(msg_types::AGENT_TASK_UPDATE, 1, 1, &task_a).unwrap(),
        );
        assert_eq!(state.tasks.len(), 1);

        let task_b = AgentTaskDTO {
            task_id: "t-2".to_owned(),
            agent_role: "coder".to_owned(),
            title: "Ejecutar pruebas".to_owned(),
            status: "queued".to_owned(),
            progress_pct: 0,
            step_es: "En cola".to_owned(),
            summary_es: None,
            created_at_ms: 2000,
            updated_at_ms: 2500,
            estimated_cost_units: 0.2,
        };
        state.apply_control_envelope(
            &ControlEnvelope::new(msg_types::AGENT_TASK_UPDATE, 1, 1, &task_b).unwrap(),
        );
        assert_eq!(state.tasks.len(), 2);
        assert_eq!(state.tasks[0].task_id, "t-2");

        let task_a_done = AgentTaskDTO {
            status: "completed".to_owned(),
            progress_pct: 100,
            step_es: "Completada".to_owned(),
            summary_es: Some("Documentación resumida correctamente".to_owned()),
            updated_at_ms: 3000,
            ..task_a
        };
        state.apply_control_envelope(
            &ControlEnvelope::new(msg_types::AGENT_TASK_UPDATE, 1, 1, &task_a_done).unwrap(),
        );
        assert_eq!(state.tasks.len(), 2);
        assert_eq!(state.tasks[0].task_id, "t-1");
        assert_eq!(state.tasks[0].progress_pct, 100);
        assert_eq!(
            state.tasks[0].summary_es.as_deref(),
            Some("Documentación resumida correctamente")
        );
    }

    #[test]
    fn system_health_updates_metrics() {
        let mut state = AppState::default();
        let health_env = ControlEnvelope::new(
            msg_types::SYSTEM_HEALTH,
            1,
            1,
            &SystemHealthPayload {
                llama_server_ok: true,
                stt_ok: true,
                tts_ok: true,
                vram_used_mib: Some(4350),
                vram_total_mib: 8192,
                ram_used_mib: 5120,
                context_usage_ratio: 0.35,
            },
        )
        .unwrap();

        state.apply_control_envelope(&health_env);
        let h = state.health.as_ref().expect("health cargado");
        assert!(h.llama_server_ok);
        assert_eq!(h.vram_used_mib, Some(4350));
        assert_eq!(h.vram_total_mib, 8192);
        assert_eq!(h.ram_used_mib, 5120);
    }

    #[test]
    fn tts_cancel_output_flushes_streaming_text_and_emits_interrupt_effect() {
        let mut state = AppState::default();
        state.streaming_assistant_text = "Respuesta parcial antes del corte".to_owned();
        state.fsm_state = VoiceState::Speaking;

        let cancel_env = ControlEnvelope::new(
            msg_types::TTS_CANCEL_OUTPUT,
            7,
            9,
            &TtsCancelOutputPayload {
                target_epoch: 8,
                target_turn_id: 9,
                reason: "ui_stop".to_owned(),
            },
        )
        .unwrap();

        let effects = state.apply_control_envelope(&cancel_env);
        assert_eq!(state.active_epoch, 8);
        assert_eq!(state.active_turn_id, 9);
        assert_eq!(state.fsm_state, VoiceState::Interrupted);
        assert!(state.streaming_assistant_text.is_empty());
        assert_eq!(state.messages.len(), 1);
        assert_eq!(
            state.messages[0].meta.as_deref(),
            Some("interrumpido (ui_stop)")
        );
        assert_eq!(
            effects,
            vec![StateSideEffect::InterruptAudioOutput { target_epoch: 8 }]
        );
    }

    #[test]
    fn tts_cancel_output_uses_monotonic_envelope_epoch_and_fatal_is_error() {
        let mut state = AppState::default();
        let fsm_env = ControlEnvelope::new(
            msg_types::FSM_STATE_CHANGED,
            2,
            5,
            &FsmStateChangedPayload {
                from_state: VoiceState::Speaking,
                to_state: VoiceState::Interrupted,
                reason: "barge_in:voice".to_owned(),
                transition_ms: 0.4,
            },
        )
        .unwrap();
        state.apply_control_envelope(&fsm_env);
        assert_eq!(state.active_epoch, 2);

        // Backend real envía env.epoch = new_epoch (2) y payload.target_epoch = old_epoch (1).
        let cancel_env = ControlEnvelope::new(
            msg_types::TTS_CANCEL_OUTPUT,
            2,
            5,
            &TtsCancelOutputPayload {
                target_epoch: 1,
                target_turn_id: 5,
                reason: "barge_in".to_owned(),
            },
        )
        .unwrap();
        let effects = state.apply_control_envelope(&cancel_env);
        assert_eq!(state.active_epoch, 2);
        assert_eq!(
            effects,
            vec![StateSideEffect::InterruptAudioOutput { target_epoch: 2 }]
        );

        let err_env = ControlEnvelope::new(
            msg_types::SYSTEM_ERROR,
            2,
            5,
            &SystemErrorPayload {
                code: "cuda_oom".to_owned(),
                severity: "fatal".to_owned(),
                message_es: "Sin memoria GPU".to_owned(),
                recoverable: false,
            },
        )
        .unwrap();
        state.apply_control_envelope(&err_env);
        assert!(state.notice.as_ref().expect("notice").is_error);
    }
}
