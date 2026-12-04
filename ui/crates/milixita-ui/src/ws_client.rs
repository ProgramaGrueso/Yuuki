//! Cliente WebSocket doble (`/ws/v1/control` y `/ws/v1/audio`) con reconexión y bombeo `MLX1`.

use std::env;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use futures_util::stream::StreamExt as FuturesStreamExt;
use futures_util::{SinkExt, Stream};
use iced::futures::channel::mpsc as iced_mpsc;
use iced::stream;
use milixita_audio::{AudioHandle, CAPTURE_SAMPLE_RATE, PLAYBACK_SAMPLE_RATE};
use milixita_proto::{
    AudioFlags, AudioFrameHeader, AudioSampleFormat, AudioStreamType, ControlEnvelope,
    SessionHelloPayload, TtsCancelOutputPayload, msg_types, pack_audio_frame, unpack_audio_frame,
};
use tokio::sync::mpsc as tokio_mpsc;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tracing::{debug, info, warn};

use crate::state::WsConnectionStatus;

/// Configuración inmutable del worker WebSocket para `iced::Subscription::run_with`.
#[derive(Debug, Clone)]
pub struct WsWorkerConfig {
    pub base_ws_url: String,
    pub token_override: Option<String>,
    pub audio_mode: String,
    pub audio_handle: Option<AudioHandle>,
}

impl Hash for WsWorkerConfig {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.base_ws_url.hash(state);
        self.token_override.hash(state);
        self.audio_mode.hash(state);
        self.audio_handle.is_some().hash(state);
    }
}

/// Comandos enviados desde la UI hacia el worker WebSocket.
#[derive(Debug, Clone)]
pub enum WsCommand {
    SendControl(ControlEnvelope),
}

/// Eventos emitidos desde el worker WebSocket hacia `AppState::update`.
#[derive(Debug, Clone)]
pub enum WsEvent {
    Ready(iced_mpsc::Sender<WsCommand>),
    StatusChanged(WsConnectionStatus),
    ControlReceived(ControlEnvelope),
    Warning(String),
}

/// Resuelve el token de sesión siguiendo el orden contractual:
/// `--token` -> `MILIXITA_SESSION_TOKEN` -> `$XDG_RUNTIME_DIR/milixita/session.token` -> fallback local.
pub fn resolve_session_token(token_override: Option<&str>) -> Result<String, String> {
    if let Some(tok) = token_override.map(str::trim).filter(|t| !t.is_empty()) {
        return Ok(tok.to_owned());
    }

    if let Ok(env_tok) = env::var("MILIXITA_SESSION_TOKEN") {
        let trimmed = env_tok.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_owned());
        }
    }

    for candidate in candidate_token_paths() {
        if let Ok(content) = fs::read_to_string(&candidate) {
            let trimmed = content.trim();
            if !trimmed.is_empty() {
                return Ok(trimmed.to_owned());
            }
        }
    }

    Err(
        "No se encontró token de sesión (--token, MILIXITA_SESSION_TOKEN o session.token)"
            .to_owned(),
    )
}

fn candidate_token_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(runtime_dir) = env::var("XDG_RUNTIME_DIR") {
        let trimmed = runtime_dir.trim();
        if !trimmed.is_empty() {
            paths.push(Path::new(trimmed).join("milixita").join("session.token"));
        }
    }
    if let Ok(home) = env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            paths.push(
                Path::new(trimmed)
                    .join(".local")
                    .join("share")
                    .join("milixita")
                    .join("run")
                    .join("milixita")
                    .join("session.token"),
            );
        }
    }
    paths
}

/// Construye las URLs completas para `/ws/v1/control?token=...` y `/ws/v1/audio?token=...`.
#[must_use]
pub fn build_ws_urls(base_ws_url: &str, token: &str) -> (String, String) {
    let normalized = normalize_ws_base(base_ws_url);
    let encoded_token = url_query_escape(token);
    (
        format!("{normalized}/ws/v1/control?token={encoded_token}"),
        format!("{normalized}/ws/v1/audio?token={encoded_token}"),
    )
}

fn normalize_ws_base(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if let Some(rest) = trimmed.strip_prefix("http://") {
        format!("ws://{rest}")
    } else if let Some(rest) = trimmed.strip_prefix("https://") {
        format!("wss://{rest}")
    } else if trimmed.starts_with("ws://") || trimmed.starts_with("wss://") {
        trimmed.to_owned()
    } else {
        format!("ws://{trimmed}")
    }
}

fn url_query_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for byte in raw.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char);
            }
            _ => {
                out.push('%');
                out.push_str(&format!("{byte:02X}"));
            }
        }
    }
    out
}

/// Crea el `Stream` persistente usado por `Subscription::run_with` para mantener ambas conexiones WS.
pub fn ws_subscription_worker(
    config: &WsWorkerConfig,
) -> Pin<Box<dyn Stream<Item = WsEvent> + Send>> {
    let cfg = config.clone();
    Box::pin(stream::channel(128, async move |mut ui_tx| {
        let (cmd_tx, mut cmd_rx) = iced_mpsc::channel::<WsCommand>(64);
        let _ = ui_tx.try_send(WsEvent::Ready(cmd_tx));

        let mut attempt: u32 = 0;
        let mut backoff_ms: u64 = 500;
        let mut pending_cmds: Vec<ControlEnvelope> = Vec::new();

        loop {
            // Drena comandos encolados antes de conectar sin bloquear.
            while let Ok(cmd) = cmd_rx.try_recv() {
                match cmd {
                    WsCommand::SendControl(env) => pending_cmds.push(env),
                }
            }

            let token = match resolve_session_token(cfg.token_override.as_deref()) {
                Ok(tok) => tok,
                Err(err) => {
                    attempt = attempt.saturating_add(1);
                    let _ =
                        ui_tx.try_send(WsEvent::StatusChanged(WsConnectionStatus::Reconectando {
                            intento: attempt,
                            motivo: err.clone(),
                        }));
                    let _ = ui_tx.try_send(WsEvent::Warning(err));
                    tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
                    backoff_ms = (backoff_ms * 2).min(5_000);
                    continue;
                }
            };

            let _ = ui_tx.try_send(WsEvent::StatusChanged(WsConnectionStatus::Conectando));
            let (control_url, audio_url) = build_ws_urls(&cfg.base_ws_url, &token);

            match run_connected_session(
                &control_url,
                &audio_url,
                &cfg.audio_mode,
                cfg.audio_handle.as_ref(),
                &mut cmd_rx,
                &mut pending_cmds,
                &mut ui_tx,
            )
            .await
            {
                Ok(()) => {
                    info!("Sesión WebSocket cerrada limpiamente; reconectando...");
                    attempt = attempt.saturating_add(1);
                    backoff_ms = 500;
                }
                Err(reason) => {
                    attempt = attempt.saturating_add(1);
                    warn!("Conexión WebSocket interrumpida ({reason}); reintento #{attempt}");
                    let _ =
                        ui_tx.try_send(WsEvent::StatusChanged(WsConnectionStatus::Reconectando {
                            intento: attempt,
                            motivo: reason,
                        }));
                }
            }

            tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
            backoff_ms = (backoff_ms * 2).min(5_000);
        }
    }))
}

async fn run_connected_session(
    control_url: &str,
    audio_url: &str,
    audio_mode: &str,
    audio_handle: Option<&AudioHandle>,
    cmd_rx: &mut iced_mpsc::Receiver<WsCommand>,
    pending_cmds: &mut Vec<ControlEnvelope>,
    ui_tx: &mut iced_mpsc::Sender<WsEvent>,
) -> Result<(), String> {
    let (ctrl_ws, _) = connect_async(control_url)
        .await
        .map_err(|e| format!("fallo conectando a /ws/v1/control: {e}"))?;
    let (audio_ws, _) = connect_async(audio_url)
        .await
        .map_err(|e| format!("fallo conectando a /ws/v1/audio: {e}"))?;

    let (mut ctrl_sink, mut ctrl_stream) = ctrl_ws.split();
    let (mut audio_sink, mut audio_stream) = audio_ws.split();

    let hello = ControlEnvelope::new(
        msg_types::SESSION_HELLO,
        0,
        0,
        &SessionHelloPayload {
            client_name: "milixita-ui".to_owned(),
            client_version: env!("CARGO_PKG_VERSION").to_owned(),
            audio_mode: audio_mode.to_owned(),
            preferred_in_rate: CAPTURE_SAMPLE_RATE,
            preferred_out_rate: PLAYBACK_SAMPLE_RATE,
        },
    )
    .map_err(|e| format!("error serializando session.hello: {e}"))?;

    let hello_json =
        serde_json::to_string(&hello).map_err(|e| format!("error JSON session.hello: {e}"))?;
    ctrl_sink
        .send(WsMessage::text(hello_json))
        .await
        .map_err(|e| format!("error enviando session.hello: {e}"))?;

    for env in pending_cmds.drain(..) {
        if let Ok(raw) = serde_json::to_string(&env) {
            ctrl_sink
                .send(WsMessage::text(raw))
                .await
                .map_err(|e| format!("error enviando comando pendiente: {e}"))?;
        }
    }

    let (ctrl_out_tx, mut ctrl_out_rx) = tokio_mpsc::channel::<WsMessage>(64);
    let shared_turn_id = Arc::new(AtomicU32::new(0));
    let shared_server_epoch = Arc::new(AtomicU32::new(0));

    let ctrl_writer = tokio::spawn(async move {
        while let Some(msg) = ctrl_out_rx.recv().await {
            if ctrl_sink.send(msg).await.is_err() {
                break;
            }
        }
    });

    let audio_handle_in = audio_handle.cloned();
    let audio_reader = tokio::spawn(async move {
        while let Some(next_msg) = audio_stream.next().await {
            match next_msg {
                Ok(WsMessage::Binary(bytes)) => {
                    if let Some(handle) = audio_handle_in.as_ref() {
                        push_incoming_audio_frame(handle, bytes.as_ref()).await;
                    }
                }
                Ok(WsMessage::Close(_)) => break,
                Ok(WsMessage::Ping(_)) | Ok(WsMessage::Pong(_)) | Ok(WsMessage::Text(_)) => {}
                Ok(WsMessage::Frame(_)) => {}
                Err(err) => {
                    debug!("Error leyendo /ws/v1/audio: {err}");
                    break;
                }
            }
        }
    });

    let audio_handle_out = audio_handle.cloned();
    let turn_id_for_audio = Arc::clone(&shared_turn_id);
    let epoch_for_audio = Arc::clone(&shared_server_epoch);
    let audio_writer = tokio::spawn(async move {
        let Some(handle) = audio_handle_out.as_ref() else {
            // Mantiene vivo el canal de audio en modo texto sin despertar cada 8 ms.
            std::future::pending::<()>().await;
            return;
        };
        let mut seq: u32 = 0;
        let mut interval = tokio::time::interval(Duration::from_millis(8));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            interval.tick().await;
            while let Some(frame_bytes) = handle.pop_mic_frame_512() {
                let server_epoch = epoch_for_audio.load(Ordering::Acquire);
                let frame_epoch = server_epoch.max(handle.active_epoch());
                let header = AudioFrameHeader::new(
                    AudioStreamType::MicPcmIn,
                    AudioSampleFormat::PcmS16le,
                    AudioFlags::NONE,
                    frame_epoch,
                    turn_id_for_audio.load(Ordering::Acquire),
                    seq,
                    CAPTURE_SAMPLE_RATE,
                );
                seq = seq.wrapping_add(1);
                if let Ok(packet) = pack_audio_frame(&header, &frame_bytes)
                    && audio_sink.send(WsMessage::binary(packet)).await.is_err()
                {
                    return;
                }
            }
        }
    });

    let audio_handle_ctrl = audio_handle.cloned();
    let session_result = loop {
        tokio::select! {
            cmd = cmd_rx.next() => {
                match cmd {
                    Some(WsCommand::SendControl(env)) => {
                        match serde_json::to_string(&env) {
                            Ok(raw) => {
                                if ctrl_out_tx.send(WsMessage::text(raw)).await.is_err() {
                                    break Err("canal de escritura de control cerrado".to_owned());
                                }
                            }
                            Err(err) => {
                                warn!("No se pudo serializar ControlEnvelope saliente: {err}");
                            }
                        }
                    }
                    None => break Ok(()),
                }
            }
            incoming = ctrl_stream.next() => {
                match incoming {
                    Some(Ok(WsMessage::Text(text))) => {
                        match serde_json::from_str::<ControlEnvelope>(&text) {
                            Ok(env) => {
                                sync_audio_on_control(
                                    &env,
                                    audio_handle_ctrl.as_ref(),
                                    &shared_turn_id,
                                    &shared_server_epoch,
                                );
                                let _ = ui_tx.try_send(WsEvent::ControlReceived(env));
                            }
                            Err(err) => {
                                debug!("Envelope JSON inválido recibido: {err}");
                            }
                        }
                    }
                    Some(Ok(WsMessage::Ping(payload))) => {
                        let _ = ctrl_out_tx.send(WsMessage::Pong(payload)).await;
                    }
                    Some(Ok(WsMessage::Close(_))) => {
                        break Err("servidor cerró /ws/v1/control".to_owned());
                    }
                    Some(Ok(_)) => {}
                    Some(Err(err)) => {
                        break Err(format!("error en /ws/v1/control: {err}"));
                    }
                    None => {
                        break Err("stream /ws/v1/control finalizado".to_owned());
                    }
                }
            }
        }
    };

    ctrl_writer.abort();
    audio_reader.abort();
    audio_writer.abort();
    session_result
}

fn sync_audio_on_control(
    env: &ControlEnvelope,
    audio_handle: Option<&AudioHandle>,
    shared_turn_id: &AtomicU32,
    shared_server_epoch: &AtomicU32,
) {
    if matches!(
        env.msg_type.as_str(),
        msg_types::SESSION_HELLO_ACK
            | msg_types::FSM_STATE_CHANGED
            | msg_types::STT_TRANSCRIPT
            | msg_types::TTS_CHUNK_META
            | msg_types::TTS_CANCEL_OUTPUT
    ) {
        shared_turn_id.store(env.turn_id, Ordering::Release);
    }

    let Some(handle) = audio_handle else {
        return;
    };

    match env.msg_type.as_str() {
        msg_types::SESSION_HELLO_ACK => {
            shared_server_epoch.store(env.epoch, Ordering::Release);
            if handle.active_epoch() != env.epoch {
                handle.interrupt_output(env.epoch);
            }
        }
        msg_types::TTS_CANCEL_OUTPUT => {
            if let Ok(payload) = env.parse_payload::<TtsCancelOutputPayload>() {
                let next_epoch = env.epoch.max(payload.target_epoch);
                let prev = shared_server_epoch.load(Ordering::Acquire);
                if next_epoch >= prev {
                    shared_server_epoch.store(next_epoch, Ordering::Release);
                    handle.interrupt_output(next_epoch);
                }
            }
        }
        msg_types::FSM_STATE_CHANGED => {
            let prev = shared_server_epoch.load(Ordering::Acquire);
            if env.epoch > prev {
                shared_server_epoch.store(env.epoch, Ordering::Release);
                handle.interrupt_output(env.epoch);
            }
        }
        _ => {}
    }
}

async fn push_incoming_audio_frame(handle: &AudioHandle, raw_bytes: &[u8]) {
    let Ok((header, payload)) = unpack_audio_frame(raw_bytes) else {
        return;
    };
    if header.stream_type != AudioStreamType::TtsPcmOut {
        return;
    }

    let converted: Vec<u8>;
    let pcm_bytes: &[u8] = match header.sample_format {
        AudioSampleFormat::PcmS16le => payload,
        AudioSampleFormat::PcmF32le => {
            let mut s16_bytes = Vec::with_capacity(payload.len() / 2);
            for chunk in payload.chunks_exact(4) {
                let sample = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let clamped = sample.clamp(-1.0, 1.0);
                let i16_val = (clamped * 32767.0).round() as i16;
                s16_bytes.extend_from_slice(&i16_val.to_le_bytes());
            }
            converted = s16_bytes;
            &converted
        }
    };

    let mut offset = 0usize;
    while offset < pcm_bytes.len() {
        if handle.active_epoch() != header.epoch || !handle.is_running() {
            break;
        }
        match handle.push_tts_pcm(header.epoch, &pcm_bytes[offset..]) {
            Ok(written_samples) if written_samples > 0 => {
                offset = offset.saturating_add(written_samples * 2);
            }
            Ok(_) => {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            Err(_) => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_ws_urls_normalizes_schemes_and_trailing_slashes() {
        let (ctrl, audio) = build_ws_urls("http://127.0.0.1:8765/", "abc+123=");
        assert_eq!(ctrl, "ws://127.0.0.1:8765/ws/v1/control?token=abc%2B123%3D");
        assert_eq!(audio, "ws://127.0.0.1:8765/ws/v1/audio?token=abc%2B123%3D");

        let (ctrl2, audio2) = build_ws_urls("wss://localhost:9000", "tok_1");
        assert_eq!(ctrl2, "wss://localhost:9000/ws/v1/control?token=tok_1");
        assert_eq!(audio2, "wss://localhost:9000/ws/v1/audio?token=tok_1");
    }

    #[test]
    fn resolve_session_token_prefers_cli_override() {
        let resolved = resolve_session_token(Some("  cli-token-xyz \n")).unwrap();
        assert_eq!(resolved, "cli-token-xyz");
    }
}
