//! Punto de entrada de la aplicación de escritorio Linux `milixita-ui` (`iced 0.14`).

mod state;
mod view;
mod ws_client;

use std::env;
use std::process;
use std::time::Duration;

use iced::futures::channel::mpsc as iced_mpsc;
use iced::keyboard::{self, Key, key::Named};
use iced::{Element, Subscription, Task, Theme};
use milixita_audio::{AudioConfig, AudioHandle, PipeWireAudioEngine};
use milixita_proto::{
    AgentCancelTaskPayload, AgentQueryTasksPayload, ChatSendTextPayload, ControlEnvelope,
    FactCategory, MemoryCorrectFactPayload, MemoryDeleteFactPayload, MemoryQueryPayload,
    MemoryUpsertFactPayload, PrivacySetPayload, VocalStyleId, VoiceBargeInPayload,
    VoicePttActionPayload, VoiceSetStylePayload, msg_types,
};
use tracing::{info, warn};

use crate::state::{
    AppState, AudioSubsystemStatus, CategoryFilterOption, ChatAuthor, MemoryEditState,
    StateSideEffect, TabId, UiNotice, WsConnectionStatus, fsm_code,
};
use crate::ws_client::{WsCommand, WsEvent, WsWorkerConfig, ws_subscription_worker};

const DEFAULT_WS_URL: &str = "ws://127.0.0.1:8765";

/// Argumentos CLI soportados por `milixita-ui`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliArgs {
    pub ws_url: String,
    pub token: Option<String>,
    pub no_audio: bool,
    pub help: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            ws_url: DEFAULT_WS_URL.to_owned(),
            token: None,
            no_audio: false,
            help: false,
        }
    }
}

/// Parsea argumentos CLI sin dependencias externas.
pub fn parse_cli_args<I, S>(args: I) -> Result<CliArgs, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut parsed = CliArgs::default();
    let mut iter = args.into_iter().map(Into::into);
    // Salta argv[0]
    let _ = iter.next();

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                parsed.help = true;
                return Ok(parsed);
            }
            "--no-audio" => {
                parsed.no_audio = true;
            }
            "--ws-url" => {
                let value = iter
                    .next()
                    .ok_or_else(|| "Falta el valor para --ws-url".to_owned())?;
                parsed.ws_url = value;
            }
            "--token" => {
                let value = iter
                    .next()
                    .ok_or_else(|| "Falta el valor para --token".to_owned())?;
                parsed.token = Some(value);
            }
            other if other.starts_with("--ws-url=") => {
                parsed.ws_url = other["--ws-url=".len()..].to_owned();
            }
            other if other.starts_with("--token=") => {
                parsed.token = Some(other["--token=".len()..].to_owned());
            }
            other => {
                return Err(format!("Argumento desconocido: {other}"));
            }
        }
    }

    Ok(parsed)
}

fn print_help() {
    println!(
        "milixita-ui - Interfaz de escritorio en español para Milixita (Maple)\n\n\
         Uso:\n  milixita-ui [OPCIONES]\n\n\
         Opciones:\n\
           --ws-url <URL>   URL base del servidor (por defecto: {DEFAULT_WS_URL})\n\
           --token <TOKEN>  Token de sesión (alternativa a MILIXITA_SESSION_TOKEN o session.token)\n\
           --no-audio       Desactiva PipeWire local y usa modo texto (backend_owns)\n\
           --help, -h       Muestra esta ayuda y finaliza"
    );
}

/// Mensajes de la aplicación `iced`.
#[derive(Debug, Clone)]
pub enum Message {
    Ws(WsEvent),
    KeyboardEvent(keyboard::Event),
    PollLocalAudio,
    DismissNotice,
    SelectTab(TabId),
    BargeInPressed,
    PttPressed,
    PttReleased,
    PttCancelled,

    // Conversación
    ChatInputChanged(String),
    ToggleSpeakResponse(bool),
    SendChatText,

    // Estilo vocal y privacidad
    SelectVocalStyle(VocalStyleId),
    ToggleMicMuted(bool),
    ToggleSpeakerMuted(bool),
    TogglePttMode(bool),
    ToggleHeadsetProfile(bool),
    ToggleMemoryCapturePaused(bool),
    ToggleIncognitoSession(bool),

    // Memoria
    MemoryQueryInputChanged(String),
    MemoryCategorySelected(CategoryFilterOption),
    MemoryIncludeSupersededToggled(bool),
    RefreshMemory,
    StartMemoryEdit(i64),
    MemoryEditContentChanged(String),
    MemoryEditCategoryChanged(FactCategory),
    SaveMemoryEdit,
    CancelMemoryEdit,
    DeleteMemoryFact(i64),
    NewFactKeyChanged(String),
    NewFactCategoryChanged(FactCategory),
    NewFactContentChanged(String),
    SubmitNewFact,

    // Tareas
    ToggleIncludeFinishedTasks(bool),
    RefreshTasks,
    CancelTask(String),
}

/// Contenedor de estado runtime y UI para `iced::application`.
pub struct MilixitaUi {
    pub state: AppState,
    ws_config: WsWorkerConfig,
    ws_tx: Option<iced_mpsc::Sender<WsCommand>>,
    audio_handle: Option<AudioHandle>,
    next_request_seq: u64,
}

impl MilixitaUi {
    fn boot_with(cli: &CliArgs) -> (Self, Task<Message>) {
        let (audio_handle, audio_mode, audio_status) = if cli.no_audio {
            info!("Arranque de milixita-ui en modo --no-audio (backend_owns)");
            (
                None,
                "backend_owns".to_owned(),
                AudioSubsystemStatus::ModoTextoSinAudio,
            )
        } else {
            match PipeWireAudioEngine::start(AudioConfig::default()) {
                Ok(handle) => {
                    let aec_active = handle.is_aec_active();
                    info!(aec_active, "Motor PipeWireAudioEngine iniciado en ui_owns");
                    (
                        Some(handle),
                        "ui_owns".to_owned(),
                        AudioSubsystemStatus::PipeWireActivo { aec_active },
                    )
                }
                Err(err) => {
                    warn!("No se pudo inicializar PipeWire ({err}); usando fallback backend_owns");
                    (
                        None,
                        "backend_owns".to_owned(),
                        AudioSubsystemStatus::BackendOwnsFallback(err.to_string()),
                    )
                }
            }
        };

        let ws_config = WsWorkerConfig {
            base_ws_url: cli.ws_url.clone(),
            token_override: cli.token.clone(),
            audio_mode,
            audio_handle: audio_handle.clone(),
        };

        let ui = Self {
            state: AppState::new(audio_status),
            ws_config,
            ws_tx: None,
            audio_handle,
            next_request_seq: 1,
        };

        (ui, Task::none())
    }

    fn next_request_id(&mut self, prefix: &str) -> String {
        let seq = self.next_request_seq;
        self.next_request_seq += 1;
        format!("{prefix}-{seq}")
    }

    fn send_envelope<P: serde::Serialize>(&mut self, msg_type: &str, payload: &P) {
        let Ok(env) = ControlEnvelope::new(
            msg_type,
            self.state.active_epoch,
            self.state.active_turn_id,
            payload,
        ) else {
            return;
        };
        if let Some(tx) = &mut self.ws_tx {
            let _ = tx.try_send(WsCommand::SendControl(env));
        }
    }

    fn trigger_barge_in(&mut self, reason: &str) {
        if let Some(handle) = &self.audio_handle {
            let next_epoch = handle.active_epoch().wrapping_add(1);
            handle.interrupt_output(next_epoch);
        }
        self.state.ptt_pressed = false;
        self.send_envelope(
            msg_types::VOICE_BARGE_IN,
            &VoiceBargeInPayload {
                reason: reason.to_owned(),
                preserve_listening: true,
            },
        );
    }

    fn query_memory(&mut self) {
        let req_id = self.next_request_id("mem-q");
        let query = self.state.memory_filter.query.trim();
        let payload = MemoryQueryPayload {
            request_id: req_id,
            query: (!query.is_empty()).then(|| query.to_owned()),
            category: self
                .state
                .memory_filter
                .category
                .as_protocol_str()
                .map(str::to_owned),
            include_superseded: self.state.memory_filter.include_superseded,
            include_deleted: self.state.memory_filter.include_deleted,
            limit: 100,
            offset: 0,
        };
        self.send_envelope(msg_types::MEMORY_QUERY, &payload);
    }

    fn query_tasks(&mut self) {
        let payload = AgentQueryTasksPayload {
            include_finished: self.state.include_finished_tasks,
            limit: 50,
        };
        self.send_envelope(msg_types::AGENT_QUERY_TASKS, &payload);
    }

    fn apply_side_effects(&self, effects: Vec<StateSideEffect>) {
        let Some(handle) = &self.audio_handle else {
            return;
        };
        for effect in effects {
            match effect {
                StateSideEffect::InterruptAudioOutput { target_epoch } => {
                    handle.interrupt_output(target_epoch);
                }
                StateSideEffect::SyncAudioMutes {
                    mic_muted,
                    speaker_muted,
                } => {
                    handle.set_mic_muted(mic_muted);
                    handle.set_speaker_muted(speaker_muted);
                }
            }
        }
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Ws(event) => match event {
                WsEvent::Ready(tx) => {
                    self.ws_tx = Some(tx);
                }
                WsEvent::StatusChanged(status) => {
                    self.state.ws_status = status;
                }
                WsEvent::Warning(msg) => {
                    if !matches!(self.state.ws_status, WsConnectionStatus::Conectado) {
                        self.state.notice = Some(UiNotice {
                            is_error: false,
                            message: msg,
                        });
                    }
                }
                WsEvent::ControlReceived(env) => {
                    let is_hello_ack = env.msg_type == msg_types::SESSION_HELLO_ACK;
                    let effects = self.state.apply_control_envelope(&env);
                    self.apply_side_effects(effects);
                    if is_hello_ack {
                        if matches!(
                            self.state.audio_status,
                            AudioSubsystemStatus::PipeWireActivo { .. }
                        ) {
                            self.state.notice = None;
                        }
                        self.query_memory();
                        self.query_tasks();
                    }
                }
            },
            Message::KeyboardEvent(kb_event) => {
                if let keyboard::Event::KeyPressed {
                    key: Key::Named(Named::Escape),
                    repeat: false,
                    ..
                } = kb_event
                {
                    self.trigger_barge_in("hotkey");
                }
            }
            Message::PollLocalAudio => {
                if let Some(handle) = &self.audio_handle {
                    self.state
                        .apply_local_audio_levels(handle.levels_snapshot());
                }
            }
            Message::DismissNotice => {
                self.state.notice = None;
            }
            Message::SelectTab(tab) => {
                self.state.active_tab = tab;
                match tab {
                    TabId::Memoria => self.query_memory(),
                    TabId::Tareas => self.query_tasks(),
                    TabId::Conversacion => {}
                }
            }
            Message::BargeInPressed => {
                self.trigger_barge_in("ui_stop");
            }
            Message::PttPressed => {
                if self.state.privacy.ptt_mode && !self.state.ptt_pressed {
                    self.state.ptt_pressed = true;
                    self.send_envelope(
                        msg_types::VOICE_PTT_ACTION,
                        &VoicePttActionPayload {
                            action: "press".to_owned(),
                        },
                    );
                }
            }
            Message::PttReleased | Message::PttCancelled => {
                if self.state.ptt_pressed {
                    self.state.ptt_pressed = false;
                    self.send_envelope(
                        msg_types::VOICE_PTT_ACTION,
                        &VoicePttActionPayload {
                            action: "release".to_owned(),
                        },
                    );
                }
            }
            Message::ChatInputChanged(val) => {
                self.state.chat_input = val;
            }
            Message::ToggleSpeakResponse(val) => {
                self.state.speak_response = val;
            }
            Message::SendChatText => {
                let text = self.state.chat_input.trim().to_owned();
                if !text.is_empty() {
                    self.state.chat_input.clear();
                    self.state
                        .push_message(ChatAuthor::Usuario, text.clone(), None, None);
                    let speak = self.state.speak_response;
                    self.send_envelope(
                        msg_types::CHAT_SEND_TEXT,
                        &ChatSendTextPayload {
                            text,
                            speak_response: speak,
                        },
                    );
                }
            }
            Message::SelectVocalStyle(style) => {
                self.state.vocal_style = style;
                self.send_envelope(
                    msg_types::VOICE_SET_STYLE,
                    &VoiceSetStylePayload {
                        style_id: style,
                        persist_default: false,
                    },
                );
            }
            Message::ToggleMicMuted(muted) => {
                self.state.privacy.mic_muted = muted;
                if let Some(handle) = &self.audio_handle {
                    handle.set_mic_muted(muted);
                }
                self.send_envelope(
                    msg_types::PRIVACY_SET,
                    &PrivacySetPayload {
                        mic_muted: Some(muted),
                        ..PrivacySetPayload::default()
                    },
                );
            }
            Message::ToggleSpeakerMuted(muted) => {
                self.state.privacy.speaker_muted = muted;
                if let Some(handle) = &self.audio_handle {
                    handle.set_speaker_muted(muted);
                }
                self.send_envelope(
                    msg_types::PRIVACY_SET,
                    &PrivacySetPayload {
                        speaker_muted: Some(muted),
                        ..PrivacySetPayload::default()
                    },
                );
            }
            Message::TogglePttMode(enabled) => {
                self.state.privacy.ptt_mode = enabled;
                if !enabled {
                    self.state.ptt_pressed = false;
                }
                self.send_envelope(
                    msg_types::PRIVACY_SET,
                    &PrivacySetPayload {
                        ptt_mode: Some(enabled),
                        ..PrivacySetPayload::default()
                    },
                );
            }
            Message::ToggleHeadsetProfile(enabled) => {
                self.state.privacy.headset_profile = enabled;
                self.send_envelope(
                    msg_types::PRIVACY_SET,
                    &PrivacySetPayload {
                        headset_profile: Some(enabled),
                        ..PrivacySetPayload::default()
                    },
                );
            }
            Message::ToggleMemoryCapturePaused(paused) => {
                self.state.privacy.memory_capture_paused = paused;
                self.send_envelope(
                    msg_types::PRIVACY_SET,
                    &PrivacySetPayload {
                        memory_capture_paused: Some(paused),
                        ..PrivacySetPayload::default()
                    },
                );
            }
            Message::ToggleIncognitoSession(incognito) => {
                self.state.privacy.incognito_session = incognito;
                self.send_envelope(
                    msg_types::PRIVACY_SET,
                    &PrivacySetPayload {
                        incognito_session: Some(incognito),
                        ..PrivacySetPayload::default()
                    },
                );
            }
            Message::MemoryQueryInputChanged(q) => {
                self.state.memory_filter.query = q;
            }
            Message::MemoryCategorySelected(cat) => {
                self.state.memory_filter.category = cat;
                self.query_memory();
            }
            Message::MemoryIncludeSupersededToggled(val) => {
                self.state.memory_filter.include_superseded = val;
                self.query_memory();
            }
            Message::RefreshMemory => {
                self.query_memory();
            }
            Message::StartMemoryEdit(fact_id) => {
                if let Some(fact) = self.state.memory_facts.iter().find(|f| f.id == fact_id) {
                    self.state.memory_edit = Some(MemoryEditState {
                        fact_id,
                        content: fact.content.clone(),
                        category: fact.category,
                    });
                }
            }
            Message::MemoryEditContentChanged(text) => {
                if let Some(edit) = &mut self.state.memory_edit {
                    edit.content = text;
                }
            }
            Message::MemoryEditCategoryChanged(cat) => {
                if let Some(edit) = &mut self.state.memory_edit {
                    edit.category = cat;
                }
            }
            Message::SaveMemoryEdit => {
                if let Some(edit) = self.state.memory_edit.take() {
                    let trimmed = edit.content.trim().to_owned();
                    if !trimmed.is_empty() {
                        let req_id = self.next_request_id("mem-corr");
                        self.send_envelope(
                            msg_types::MEMORY_CORRECT_FACT,
                            &MemoryCorrectFactPayload {
                                request_id: req_id,
                                fact_id: edit.fact_id,
                                new_content: trimmed,
                                new_category: Some(edit.category),
                            },
                        );
                    }
                }
            }
            Message::CancelMemoryEdit => {
                self.state.memory_edit = None;
            }
            Message::DeleteMemoryFact(fact_id) => {
                let req_id = self.next_request_id("mem-del");
                self.send_envelope(
                    msg_types::MEMORY_DELETE_FACT,
                    &MemoryDeleteFactPayload {
                        request_id: req_id,
                        fact_id,
                        hard_purge_index: true,
                    },
                );
            }
            Message::NewFactKeyChanged(key) => {
                self.state.new_fact.fact_key = key;
            }
            Message::NewFactCategoryChanged(cat) => {
                self.state.new_fact.category = cat;
            }
            Message::NewFactContentChanged(content) => {
                self.state.new_fact.content = content;
            }
            Message::SubmitNewFact => {
                let key = self.state.new_fact.fact_key.trim().to_owned();
                let content = self.state.new_fact.content.trim().to_owned();
                if key.is_empty() || content.is_empty() {
                    self.state.notice = Some(UiNotice {
                        is_error: false,
                        message: "Ingresa una clave y contenido para guardar el hecho.".to_owned(),
                    });
                } else {
                    let category = self.state.new_fact.category;
                    self.state.new_fact.fact_key.clear();
                    self.state.new_fact.content.clear();
                    let req_id = self.next_request_id("mem-up");
                    self.send_envelope(
                        msg_types::MEMORY_UPSERT_FACT,
                        &MemoryUpsertFactPayload {
                            request_id: req_id,
                            fact_key: key,
                            category,
                            content,
                            confidence: 1.0,
                        },
                    );
                }
            }
            Message::ToggleIncludeFinishedTasks(include) => {
                self.state.include_finished_tasks = include;
                self.query_tasks();
            }
            Message::RefreshTasks => {
                self.query_tasks();
            }
            Message::CancelTask(task_id) => {
                self.send_envelope(
                    msg_types::AGENT_CANCEL_TASK,
                    &AgentCancelTaskPayload { task_id },
                );
            }
        }

        Task::none()
    }

    fn view(&self) -> Element<'_, Message> {
        view::render(&self.state)
    }

    fn title(&self) -> String {
        format!("Milixita · Maple ({})", fsm_code(self.state.fsm_state))
    }

    fn subscription(&self) -> Subscription<Message> {
        let kb_sub = keyboard::listen().map(Message::KeyboardEvent);
        let ws_sub =
            Subscription::run_with(self.ws_config.clone(), ws_subscription_worker).map(Message::Ws);

        if self.audio_handle.is_some() {
            let audio_sub =
                iced::time::every(Duration::from_millis(40)).map(|_| Message::PollLocalAudio);
            Subscription::batch([kb_sub, ws_sub, audio_sub])
        } else {
            Subscription::batch([kb_sub, ws_sub])
        }
    }

    fn theme(&self) -> Theme {
        Theme::TokyoNight
    }
}

impl Drop for MilixitaUi {
    fn drop(&mut self) {
        if let Some(handle) = &self.audio_handle {
            handle.stop();
        }
    }
}

fn main() -> iced::Result {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .init();

    let cli = match parse_cli_args(env::args()) {
        Ok(args) => args,
        Err(err) => {
            eprintln!("Error: {err}\nUsa --help para ver las opciones disponibles.");
            process::exit(2);
        }
    };

    if cli.help {
        print_help();
        return Ok(());
    }

    iced::application(
        move || MilixitaUi::boot_with(&cli),
        MilixitaUi::update,
        MilixitaUi::view,
    )
    .title(MilixitaUi::title)
    .theme(MilixitaUi::theme)
    .subscription(MilixitaUi::subscription)
    .window_size((1180.0, 760.0))
    .centered()
    .run()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cli_args_defaults_and_flags() {
        let def = parse_cli_args(["milixita-ui"]).unwrap();
        assert_eq!(def.ws_url, DEFAULT_WS_URL);
        assert_eq!(def.token, None);
        assert!(!def.no_audio);
        assert!(!def.help);

        let custom = parse_cli_args([
            "milixita-ui",
            "--ws-url",
            "ws://127.0.0.1:9999",
            "--token=abc",
            "--no-audio",
        ])
        .unwrap();
        assert_eq!(custom.ws_url, "ws://127.0.0.1:9999");
        assert_eq!(custom.token.as_deref(), Some("abc"));
        assert!(custom.no_audio);

        let help = parse_cli_args(["milixita-ui", "--help"]).unwrap();
        assert!(help.help);

        assert!(parse_cli_args(["milixita-ui", "--unknown"]).is_err());
        assert!(parse_cli_args(["milixita-ui", "--ws-url"]).is_err());
    }
}
