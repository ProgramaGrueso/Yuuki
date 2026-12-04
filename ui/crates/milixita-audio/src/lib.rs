//! Subsistema de audio nativo en tiempo real de Milixita sobre PipeWire + `rtrb`.
//!
//! Diseñado conforme a `docs/ARCHITECTURE.md` (§1.2, §2.2, §6.2):
//! - Captura a `16,000 Hz` mono `S16LE` en bloques exactos de `512` muestras (`32 ms` = `1024` bytes)
//!   listos para empaquetarse en tramas binarias `MLX1`.
//! - Reproducción TTS a `24,000 Hz` mono `S16LE` respaldada por un ring buffer SPSC lock-free
//!   (`rtrb`) con capacidad acotada de `400 ms` (`9,600` muestras), rechazo $O(1)$ de épocas
//!   obsoletas y fade-out lineal determinista de `5 ms` (`120` muestras @ `24 kHz`) ante `barge-in`.
//! - Motor PipeWire dedicado (`PipeWireAudioEngine`) que negocia `target.object` hacia
//!   `milixita_aec_source` / `milixita_aec_sink` si están presentes en el registro PipeWire, o
//!   realiza fallback limpio al nodo por defecto del escritorio sin bloquear ni asignar memoria
//!   en los callbacks RT.

pub mod pw_engine;
pub mod ring;

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
};
use thiserror::Error;

pub use pw_engine::{
    AudioHandle, PipeWireAudioEngine, ResolvedStreamTargets, resolve_stream_targets,
};
pub use ring::{
    AudioMetrics, CaptureConsumer, CaptureProducer, CaptureRing, EpochSample, PlaybackConsumer,
    PlaybackProducer, PlaybackRing, ReadStats, pcm_i16_rms_and_peak_db,
};

/// Frecuencia de muestreo de captura hacia Silero VAD / `faster-whisper` (`16 kHz`).
pub const CAPTURE_SAMPLE_RATE: u32 = 16_000;
/// Canales de captura (`1` = mono).
pub const CAPTURE_CHANNELS: u32 = 1;
/// Muestras por frame de captura (`512` muestras = `32 ms` @ `16 kHz`, alineado 1:1 con Silero VAD).
pub const CAPTURE_FRAME_SAMPLES: usize = 512;
/// Bytes por frame PCM `s16le` de captura (`512 * 2 = 1024` bytes).
pub const CAPTURE_FRAME_BYTES: usize = CAPTURE_FRAME_SAMPLES * std::mem::size_of::<i16>();
/// Capacidad predeterminada del ring de captura (`16,384` muestras = `1,024 ms` @ `16 kHz`).
pub const DEFAULT_CAPTURE_CAPACITY_SAMPLES: usize = CAPTURE_FRAME_SAMPLES * 32;

/// Frecuencia de muestreo nativa de salida TTS (`24 kHz` de `Qwen3-TTS`).
pub const PLAYBACK_SAMPLE_RATE: u32 = 24_000;
/// Canales de reproducción (`1` = mono; PipeWire convierte/mezcla hacia el sink AEC estéreo).
pub const PLAYBACK_CHANNELS: u32 = 1;
/// Capacidad máxima del ring de salida en milisegundos (`30 s` para cláusulas completas sin truncamiento).
pub const PLAYBACK_CAPACITY_MS: u32 = 30_000;
/// Capacidad del ring de salida en muestras (`30,000 ms` @ `24 kHz` = `720,000` muestras).
pub const PLAYBACK_CAPACITY_SAMPLES: usize =
    (PLAYBACK_SAMPLE_RATE as usize * PLAYBACK_CAPACITY_MS as usize) / 1000;

/// Duración del fade-out lineal anti-chasquido al interrumpir reproducción (`5 ms`).
pub const FADE_OUT_MS: u32 = 5;
/// Muestras del fade-out lineal (`5 ms` @ `24 kHz` = `120` muestras).
pub const FADE_OUT_SAMPLES: usize = (PLAYBACK_SAMPLE_RATE as usize * FADE_OUT_MS as usize) / 1000;

/// Nombre del nodo fuente PipeWire generado por `libpipewire-module-echo-cancel`.
pub const AEC_SOURCE_NODE: &str = "milixita_aec_source";
/// Nombre del nodo sink PipeWire generado por `libpipewire-module-echo-cancel`.
pub const AEC_SINK_NODE: &str = "milixita_aec_sink";
/// Clave PipeWire `PW_KEY_TARGET_OBJECT` (`"target.object"`).
///
/// `pipewire::keys::TARGET_OBJECT` en `pipewire = "0.10"` requiere la feature `v0_3_44`;
/// usar el literal contractual de `libpipewire-0.3` mantiene compatibilidad exacta sin alterar
/// las features del workspace.
pub const KEY_TARGET_OBJECT: &str = "target.object";

/// Piso mínimo de nivel en dBFS para silencio absoluto (evita `-inf` / `NaN`).
pub const MIN_DB: f64 = -120.0;
/// Umbral lineal bajo el cual el nivel se acota a `MIN_DB`.
pub const DB_FLOOR: f64 = 1e-6;

/// Errores del subsistema de audio nativo.
#[derive(Debug, Error)]
pub enum AudioError {
    #[error("el motor de audio PipeWire ya está en ejecución")]
    AlreadyRunning,

    #[error("PCM s16le desalineado: {byte_len} bytes no es múltiplo de 2")]
    UnalignedPcm { byte_len: usize },

    #[error("configuración de audio inválida: {0}")]
    InvalidConfig(String),

    #[error("fallo al inicializar el grafo de audio PipeWire: {0}")]
    PipeWireInit(String),

    #[error("error interno de PipeWire: {0}")]
    PipeWire(#[from] pipewire::Error),

    #[error("no se pudo crear el hilo dedicado de PipeWire: {0}")]
    ThreadSpawn(#[from] std::io::Error),
}

/// Configuración de arranque para `PipeWireAudioEngine` y ring buffers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioConfig {
    /// Nombre del cliente registrado en PipeWire.
    pub client_name: String,
    /// Nombre del stream de captura (`pw_stream`).
    pub capture_stream_name: String,
    /// Nombre del stream de reproducción (`pw_stream`).
    pub playback_stream_name: String,
    /// Nodo fuente AEC preferido (`milixita_aec_source`).
    pub preferred_aec_source: String,
    /// Nodo sink AEC preferido (`milixita_aec_sink`).
    pub preferred_aec_sink: String,
    /// Si es `true`, apunta a los nodos AEC cuando existen en el registro PipeWire.
    pub prefer_aec_nodes: bool,
    /// Frecuencia de muestreo de captura (`16,000 Hz` por defecto).
    pub capture_sample_rate: u32,
    /// Frecuencia de muestreo de salida (`24,000 Hz` por defecto).
    pub playback_sample_rate: u32,
    /// Capacidad del ring de salida (`9,600` muestras = `400 ms` @ `24 kHz` por defecto).
    pub playback_capacity_samples: usize,
    /// Capacidad del ring de captura (`16,384` muestras por defecto).
    pub capture_capacity_samples: usize,
    /// Muestras del fade-out lineal al interrumpir (`120` = `5 ms` @ `24 kHz` por defecto).
    pub fade_out_samples: usize,
    /// Latencia objetivo solicitada al nodo PipeWire en ms (`10 ms` por defecto).
    pub node_latency_ms: u32,
    /// Época inicial del controlador.
    pub initial_epoch: u32,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            client_name: "milixita-ui".to_owned(),
            capture_stream_name: "milixita-capture".to_owned(),
            playback_stream_name: "milixita-playback".to_owned(),
            preferred_aec_source: AEC_SOURCE_NODE.to_owned(),
            preferred_aec_sink: AEC_SINK_NODE.to_owned(),
            prefer_aec_nodes: true,
            capture_sample_rate: CAPTURE_SAMPLE_RATE,
            playback_sample_rate: PLAYBACK_SAMPLE_RATE,
            playback_capacity_samples: PLAYBACK_CAPACITY_SAMPLES,
            capture_capacity_samples: DEFAULT_CAPTURE_CAPACITY_SAMPLES,
            fade_out_samples: FADE_OUT_SAMPLES,
            node_latency_ms: 10,
            initial_epoch: 0,
        }
    }
}

impl AudioConfig {
    /// Valida invariantes básicos de frecuencia y capacidad antes de reservar buffers.
    pub fn validate(&self) -> Result<(), AudioError> {
        if self.client_name.trim().is_empty() {
            return Err(AudioError::InvalidConfig(
                "client_name no puede estar vacío".to_owned(),
            ));
        }
        if self.capture_stream_name.trim().is_empty() || self.playback_stream_name.trim().is_empty()
        {
            return Err(AudioError::InvalidConfig(
                "los nombres de stream no pueden estar vacíos".to_owned(),
            ));
        }
        if self.capture_sample_rate == 0 || self.playback_sample_rate == 0 {
            return Err(AudioError::InvalidConfig(
                "las frecuencias de muestreo deben ser mayores que 0".to_owned(),
            ));
        }
        if self.playback_capacity_samples == 0 {
            return Err(AudioError::InvalidConfig(
                "playback_capacity_samples debe ser mayor que 0".to_owned(),
            ));
        }
        if self.capture_capacity_samples < CAPTURE_FRAME_SAMPLES {
            return Err(AudioError::InvalidConfig(format!(
                "capture_capacity_samples ({}) debe ser >= {CAPTURE_FRAME_SAMPLES}",
                self.capture_capacity_samples
            )));
        }
        if self.node_latency_ms == 0 {
            return Err(AudioError::InvalidConfig(
                "node_latency_ms debe ser mayor que 0".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Controlador atómico lock-free de época de reproducción, mute y ciclo de vida.
///
/// Envuelve `Arc<AtomicU32>` (`active_epoch`) + `Arc<AtomicBool>` (`mic_muted`,
/// `speaker_muted`, `running`) más un empaquetado atómico `(generation, active_epoch)`
/// de 64 bits para garantizar lectura sin *tearing* en los hilos RT.
#[derive(Debug, Clone)]
pub struct AudioEpochController {
    active_epoch: Arc<AtomicU32>,
    mic_muted: Arc<AtomicBool>,
    speaker_muted: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    epoch_and_gen: Arc<AtomicU64>,
}

impl AudioEpochController {
    /// Crea un controlador con la época inicial dada y mute desactivado.
    #[must_use]
    pub fn new(initial_epoch: u32) -> Self {
        Self {
            active_epoch: Arc::new(AtomicU32::new(initial_epoch)),
            mic_muted: Arc::new(AtomicBool::new(false)),
            speaker_muted: Arc::new(AtomicBool::new(false)),
            running: Arc::new(AtomicBool::new(false)),
            epoch_and_gen: Arc::new(AtomicU64::new(u64::from(initial_epoch))),
        }
    }

    /// Construye un controlador envolviendo atomics preexistentes compartidos.
    #[must_use]
    pub fn with_parts(
        active_epoch: Arc<AtomicU32>,
        mic_muted: Arc<AtomicBool>,
        speaker_muted: Arc<AtomicBool>,
        running: Arc<AtomicBool>,
    ) -> Self {
        let current = active_epoch.load(Ordering::Acquire);
        Self {
            active_epoch,
            mic_muted,
            speaker_muted,
            running,
            epoch_and_gen: Arc::new(AtomicU64::new(u64::from(current))),
        }
    }

    /// Devuelve la época activa (`Ordering::Acquire`).
    #[must_use]
    pub fn active_epoch(&self) -> u32 {
        self.active_epoch.load(Ordering::Acquire)
    }

    /// Lee atómicamente `(active_epoch, interrupt_generation)` sin *tearing* entre ambos campos.
    #[must_use]
    pub fn epoch_and_generation(&self) -> (u32, u32) {
        let packed = self.epoch_and_gen.load(Ordering::Acquire);
        let epoch = packed as u32;
        let generation = (packed >> 32) as u32;
        (epoch, generation)
    }

    /// Cambia atómicamente `active_epoch = new_epoch` e incrementa el contador de interrupción.
    ///
    /// Devuelve el valor previo de `active_epoch`.
    pub fn interrupt_output(&self, new_epoch: u32) -> u32 {
        let prev = self.active_epoch.swap(new_epoch, Ordering::AcqRel);
        let _ = self
            .epoch_and_gen
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let next_gen = ((cur >> 32) as u32).wrapping_add(1);
                Some((u64::from(next_gen) << 32) | u64::from(new_epoch))
            });
        prev
    }

    /// Indica si la captura de micrófono está silenciada por privacidad.
    #[must_use]
    pub fn is_mic_muted(&self) -> bool {
        self.mic_muted.load(Ordering::Acquire)
    }

    /// Activa o desactiva el silencio de micrófono.
    pub fn set_mic_muted(&self, muted: bool) {
        self.mic_muted.store(muted, Ordering::Release);
    }

    /// Indica si la salida de altavoz está silenciada.
    #[must_use]
    pub fn is_speaker_muted(&self) -> bool {
        self.speaker_muted.load(Ordering::Acquire)
    }

    /// Activa o desactiva el silencio de altavoz.
    pub fn set_speaker_muted(&self, muted: bool) {
        self.speaker_muted.store(muted, Ordering::Release);
    }

    /// Indica si el motor de audio está en ejecución.
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    /// Actualiza la bandera atómica `running`.
    pub fn set_running(&self, running: bool) {
        self.running.store(running, Ordering::Release);
    }

    /// Referencia compartida al `AtomicU32` subyacente de `active_epoch`.
    #[must_use]
    pub fn active_epoch_arc(&self) -> &Arc<AtomicU32> {
        &self.active_epoch
    }

    /// Referencia compartida al `AtomicBool` subyacente de `mic_muted`.
    #[must_use]
    pub fn mic_muted_arc(&self) -> &Arc<AtomicBool> {
        &self.mic_muted
    }

    /// Referencia compartida al `AtomicBool` subyacente de `speaker_muted`.
    #[must_use]
    pub fn speaker_muted_arc(&self) -> &Arc<AtomicBool> {
        &self.speaker_muted
    }

    /// Referencia compartida al `AtomicBool` subyacente de `running`.
    #[must_use]
    pub fn running_arc(&self) -> &Arc<AtomicBool> {
        &self.running
    }
}

/// Instantánea atómica de niveles y estado del subsistema de audio para telemetría UI (`25 Hz`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioLevelsSnapshot {
    pub out_buffer_ms: u32,
    pub tts_rms_db: f64,
    pub mic_rms_db: f64,
    pub mic_peak_db: f64,
    pub aec_active: bool,
    pub active_epoch: u32,
    pub mic_muted: bool,
    pub speaker_muted: bool,
    pub running: bool,
    pub capture_overruns: u64,
    pub playback_overruns: u64,
}
