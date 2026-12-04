//! Motor PipeWire (`1.6.12`) con hilo dedicado de `MainLoop` y dos `pw_stream` RT.

use std::{
    cell::{Cell, RefCell},
    collections::HashSet,
    ptr::NonNull,
    rc::Rc,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU32, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use pipewire as pw;
use pw::{
    properties::properties,
    spa::{
        self,
        param::{
            ParamType,
            audio::{AudioFormat, AudioInfoRaw},
            format::{MediaSubtype, MediaType},
            format_utils,
        },
        pod::Pod,
        utils::Direction,
    },
};

use crate::{
    AudioConfig, AudioEpochController, AudioError, AudioLevelsSnapshot, CAPTURE_FRAME_BYTES,
    CAPTURE_FRAME_SAMPLES, KEY_TARGET_OBJECT,
    ring::{
        AudioMetrics, CaptureConsumer, CaptureProducer, CaptureRing, PlaybackConsumer,
        PlaybackProducer, PlaybackRing,
    },
};

/// Resultado puro de resolución de nodos objetivo en el registro PipeWire.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedStreamTargets {
    /// Valor para `target.object` en captura (`Some("milixita_aec_source")` o `None` si fallback).
    pub capture_target: Option<String>,
    /// Valor para `target.object` en reproducción (`Some("milixita_aec_sink")` o `None` si fallback).
    pub playback_target: Option<String>,
    /// `true` únicamente cuando ambos nodos AEC existen y `prefer_aec_nodes` está habilitado.
    pub aec_active: bool,
}

/// Determina de forma pura si los streams deben apuntar a los nodos AEC o hacer fallback al nodo por defecto.
#[must_use]
pub fn resolve_stream_targets<'a, I>(
    config: &AudioConfig,
    available_nodes: I,
) -> ResolvedStreamTargets
where
    I: IntoIterator<Item = &'a str>,
{
    if !config.prefer_aec_nodes {
        return ResolvedStreamTargets {
            capture_target: None,
            playback_target: None,
            aec_active: false,
        };
    }

    let mut has_source = false;
    let mut has_sink = false;
    for node_name in available_nodes {
        if node_name == config.preferred_aec_source {
            has_source = true;
        }
        if node_name == config.preferred_aec_sink {
            has_sink = true;
        }
        if has_source && has_sink {
            break;
        }
    }

    ResolvedStreamTargets {
        capture_target: has_source.then(|| config.preferred_aec_source.clone()),
        playback_target: has_sink.then(|| config.preferred_aec_sink.clone()),
        aec_active: has_source && has_sink,
    }
}

/// Construye un SPA `Pod` de formato `EnumFormat` mono `S16LE` a `sample_rate` Hz.
pub fn build_mono_s16le_format_pod(sample_rate: u32) -> Result<Vec<u8>, AudioError> {
    if sample_rate == 0 {
        return Err(AudioError::InvalidConfig(
            "sample_rate debe ser mayor que 0 para construir formato SPA".to_owned(),
        ));
    }

    let mut audio_info = AudioInfoRaw::new();
    audio_info.set_format(AudioFormat::S16LE);
    audio_info.set_rate(sample_rate);
    audio_info.set_channels(1);
    let mut position = [0u32; spa::param::audio::MAX_CHANNELS];
    position[0] = spa::sys::SPA_AUDIO_CHANNEL_MONO;
    audio_info.set_position(position);

    let obj = spa::pod::Object {
        type_: spa::utils::SpaTypes::ObjectParamFormat.as_raw(),
        id: ParamType::EnumFormat.as_raw(),
        properties: audio_info.into(),
    };

    let (cursor, _) = spa::pod::serialize::PodSerializer::serialize(
        std::io::Cursor::new(Vec::new()),
        &spa::pod::Value::Object(obj),
    )
    .map_err(|err| {
        AudioError::PipeWireInit(format!("error serializando SPA format pod: {err:?}"))
    })?;

    Ok(cursor.into_inner())
}

#[derive(Debug, Clone, Copy)]
enum PwControlMsg {
    Stop,
}

struct AudioHandleInner {
    epoch: AudioEpochController,
    metrics: Arc<AudioMetrics>,
    playback_producer: Mutex<PlaybackProducer>,
    capture_consumer: Mutex<CaptureConsumer>,
    pw_tx: Option<pw::channel::Sender<PwControlMsg>>,
    thread_handle: Mutex<Option<JoinHandle<()>>>,
}

impl std::fmt::Debug for AudioHandleInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioHandleInner")
            .field("epoch", &self.epoch)
            .field("metrics", &self.metrics)
            .field("has_pw_tx", &self.pw_tx.is_some())
            .finish_non_exhaustive()
    }
}

impl AudioHandleInner {
    fn stop_inner(&self) {
        self.epoch.set_running(false);
        if let Some(tx) = &self.pw_tx {
            let _ = tx.send(PwControlMsg::Stop);
        }
        if let Ok(mut guard) = self.thread_handle.lock()
            && let Some(handle) = guard.take()
            && handle.thread().id() != thread::current().id()
        {
            let _ = handle.join();
        }
    }
}

impl Drop for AudioHandleInner {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

/// Handle `Send + Sync + Clone` hacia el motor de audio en tiempo real.
///
/// La ruta RT de PipeWire es 100 % lock-free sobre `rtrb`; los mutexes internos aquí solo
/// arbitran llamadas desde tareas no-RT (receptor WS `/ws/v1/audio` y lector de frames `512`).
#[derive(Debug, Clone)]
pub struct AudioHandle {
    inner: Arc<AudioHandleInner>,
}

impl AudioHandle {
    /// Crea un `AudioHandle` en modo *headless* (sin demonio PipeWire) para pruebas unitarias e integración.
    ///
    /// Devuelve `(handle, capture_producer, playback_consumer)` para simular los callbacks RT en tests.
    pub fn new_headless(
        config: AudioConfig,
    ) -> Result<(Self, CaptureProducer, PlaybackConsumer), AudioError> {
        config.validate()?;
        let epoch = AudioEpochController::new(config.initial_epoch);
        epoch.set_running(true);
        let metrics = Arc::new(AudioMetrics::new(
            config.playback_capacity_samples,
            config.playback_sample_rate,
        ));
        let playback_ring = PlaybackRing::with_config(
            epoch.clone(),
            Arc::clone(&metrics),
            config.playback_capacity_samples,
            config.fade_out_samples,
        )?;
        let capture_ring = CaptureRing::with_config(
            epoch.clone(),
            Arc::clone(&metrics),
            config.capture_capacity_samples,
        )?;
        let (playback_producer, playback_consumer) = playback_ring.split();
        let (capture_producer, capture_consumer) = capture_ring.split();

        let handle = Self {
            inner: Arc::new(AudioHandleInner {
                epoch,
                metrics,
                playback_producer: Mutex::new(playback_producer),
                capture_consumer: Mutex::new(capture_consumer),
                pw_tx: None,
                thread_handle: Mutex::new(None),
            }),
        };

        Ok((handle, capture_producer, playback_consumer))
    }

    /// Encola audio TTS `s16le` @ `24 kHz` mono etiquetado con `epoch`.
    ///
    /// Descarta en $O(1)$ sin bloquear si `epoch != active_epoch`.
    pub fn push_tts_pcm(&self, epoch: u32, pcm_s16le: &[u8]) -> Result<usize, AudioError> {
        if !pcm_s16le.len().is_multiple_of(2) {
            return Err(AudioError::UnalignedPcm {
                byte_len: pcm_s16le.len(),
            });
        }
        // Rechazo O(1) lock-free antes de tomar el mutex del productor no-RT.
        if epoch != self.inner.epoch.active_epoch() {
            return Ok(0);
        }
        let mut prod = self.inner.playback_producer.lock().map_err(|_| {
            AudioError::PipeWireInit("mutex playback_producer envenenado".to_owned())
        })?;
        prod.push_tts_pcm(epoch, pcm_s16le)
    }

    /// Interrumpe atómicamente la reproducción actual cambiando a `new_epoch`.
    ///
    /// El callback RT detecta el cambio en `<= 1` quantum, aplica fade-out lineal de `5 ms`
    /// (`120` muestras @ `24 kHz`) y descarta el remanente de la época anterior en $O(1)$.
    pub fn interrupt_output(&self, new_epoch: u32) -> u32 {
        self.inner.epoch.interrupt_output(new_epoch)
    }

    /// Extrae un frame exacto de `512` muestras (`32 ms` @ `16 kHz` = `1024` bytes `s16le`)
    /// listo para empaquetarse en cabecera binaria `MLX1`.
    #[must_use]
    pub fn pop_mic_frame_512(&self) -> Option<Vec<u8>> {
        let mut cons = self.inner.capture_consumer.lock().ok()?;
        cons.pop_frame_512()
    }

    /// Variante sin asignación de heap que llena `dst` (`1024` bytes `s16le`) cuando hay 512 muestras.
    #[must_use]
    pub fn pop_mic_frame_512_into(&self, dst: &mut [u8; CAPTURE_FRAME_BYTES]) -> bool {
        let Ok(mut cons) = self.inner.capture_consumer.lock() else {
            return false;
        };
        cons.pop_frame_bytes_512_into(dst)
    }

    /// Obtiene una instantánea lock-free de niveles, llenado de buffer y estado actual.
    #[must_use]
    pub fn levels_snapshot(&self) -> AudioLevelsSnapshot {
        AudioLevelsSnapshot {
            out_buffer_ms: self.inner.metrics.out_buffer_ms(),
            tts_rms_db: self.inner.metrics.tts_rms_db(),
            mic_rms_db: self.inner.metrics.mic_rms_db(),
            mic_peak_db: self.inner.metrics.mic_peak_db(),
            aec_active: self.inner.metrics.aec_active(),
            active_epoch: self.inner.epoch.active_epoch(),
            mic_muted: self.inner.epoch.is_mic_muted(),
            speaker_muted: self.inner.epoch.is_speaker_muted(),
            running: self.inner.epoch.is_running(),
            capture_overruns: self.inner.metrics.capture_overruns(),
            playback_overruns: self.inner.metrics.playback_overruns(),
        }
    }

    /// Activa o desactiva el silencio de micrófono.
    pub fn set_mic_muted(&self, muted: bool) {
        self.inner.epoch.set_mic_muted(muted);
    }

    /// Activa o desactiva el silencio de altavoz.
    pub fn set_speaker_muted(&self, muted: bool) {
        self.inner.epoch.set_speaker_muted(muted);
    }

    /// Indica si el micrófono está silenciado.
    #[must_use]
    pub fn is_mic_muted(&self) -> bool {
        self.inner.epoch.is_mic_muted()
    }

    /// Indica si el altavoz está silenciado.
    #[must_use]
    pub fn is_speaker_muted(&self) -> bool {
        self.inner.epoch.is_speaker_muted()
    }

    /// Indica si el motor de audio está en ejecución.
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.inner.epoch.is_running()
    }

    /// Indica si ambos nodos PipeWire WebRTC AEC (`milixita_aec_source`/`sink`) están activos.
    #[must_use]
    pub fn is_aec_active(&self) -> bool {
        self.inner.metrics.aec_active()
    }

    /// Devuelve la época activa actual.
    #[must_use]
    pub fn active_epoch(&self) -> u32 {
        self.inner.epoch.active_epoch()
    }

    /// Referencia al controlador de época compartido.
    #[must_use]
    pub fn epoch_controller(&self) -> &AudioEpochController {
        &self.inner.epoch
    }

    /// Referencia a las métricas atómicas compartidas.
    #[must_use]
    pub fn metrics(&self) -> &Arc<AudioMetrics> {
        &self.inner.metrics
    }

    /// Detiene de forma segura e idempotente el `MainLoop` y los streams de PipeWire.
    pub fn stop(&self) {
        self.inner.stop_inner();
    }
}

/// Orquestador de arranque del motor PipeWire en hilo dedicado.
#[derive(Debug, Default, Clone, Copy)]
pub struct PipeWireAudioEngine;

impl PipeWireAudioEngine {
    /// Arranca con `AudioConfig::default()`.
    pub fn start_default() -> Result<AudioHandle, AudioError> {
        Self::start(AudioConfig::default())
    }

    /// Inicia un hilo dedicado con `MainLoopRc` + dos `pw_stream` (captura `16 kHz` y reproducción `24 kHz`).
    ///
    /// Si `milixita_aec_source` / `milixita_aec_sink` están presentes en el registro PipeWire,
    /// enlaza `target.object` hacia ellos; si aún no están instalados, hace fallback limpio al
    /// dispositivo por defecto sin fallar.
    pub fn start(config: AudioConfig) -> Result<AudioHandle, AudioError> {
        config.validate()?;

        let epoch = AudioEpochController::new(config.initial_epoch);
        let metrics = Arc::new(AudioMetrics::new(
            config.playback_capacity_samples,
            config.playback_sample_rate,
        ));
        let playback_ring = PlaybackRing::with_config(
            epoch.clone(),
            Arc::clone(&metrics),
            config.playback_capacity_samples,
            config.fade_out_samples,
        )?;
        let capture_ring = CaptureRing::with_config(
            epoch.clone(),
            Arc::clone(&metrics),
            config.capture_capacity_samples,
        )?;
        let (playback_producer, playback_consumer) = playback_ring.split();
        let (capture_producer, capture_consumer) = capture_ring.split();

        let (pw_tx, pw_rx) = pw::channel::channel::<PwControlMsg>();
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(), AudioError>>(1);

        let thread_config = config.clone();
        let thread_epoch = epoch.clone();
        let thread_metrics = Arc::clone(&metrics);

        let join_handle = thread::Builder::new()
            .name("milixita-pw-audio".to_owned())
            .spawn(move || {
                run_pipewire_thread(
                    thread_config,
                    thread_epoch,
                    thread_metrics,
                    capture_producer,
                    playback_consumer,
                    pw_rx,
                    init_tx,
                );
            })?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(AudioHandle {
                inner: Arc::new(AudioHandleInner {
                    epoch,
                    metrics,
                    playback_producer: Mutex::new(playback_producer),
                    capture_consumer: Mutex::new(capture_consumer),
                    pw_tx: Some(pw_tx),
                    thread_handle: Mutex::new(Some(join_handle)),
                }),
            }),
            Ok(Err(err)) => {
                let _ = join_handle.join();
                Err(err)
            }
            Err(_) => {
                let _ = join_handle.join();
                Err(AudioError::PipeWireInit(
                    "el hilo de PipeWire terminó antes de completar el arranque".to_owned(),
                ))
            }
        }
    }

    /// Instancia el motor en modo lógico/ring-buffers *headless* sin requerir demonio PipeWire en CI.
    pub fn headless(
        config: AudioConfig,
    ) -> Result<(AudioHandle, CaptureProducer, PlaybackConsumer), AudioError> {
        AudioHandle::new_headless(config)
    }
}

struct AecRegistryState {
    preferred_source: String,
    preferred_sink: String,
    prefer_aec: bool,
    source_ids: HashSet<u32>,
    sink_ids: HashSet<u32>,
    all_node_names: HashSet<String>,
    id_to_name: std::collections::HashMap<u32, String>,
    metrics: Arc<AudioMetrics>,
}

impl AecRegistryState {
    fn new(config: &AudioConfig, metrics: Arc<AudioMetrics>) -> Self {
        Self {
            preferred_source: config.preferred_aec_source.clone(),
            preferred_sink: config.preferred_aec_sink.clone(),
            prefer_aec: config.prefer_aec_nodes,
            source_ids: HashSet::new(),
            sink_ids: HashSet::new(),
            all_node_names: HashSet::new(),
            id_to_name: std::collections::HashMap::new(),
            metrics,
        }
    }

    fn on_node_added(&mut self, id: u32, node_name: &str) {
        self.id_to_name.insert(id, node_name.to_owned());
        self.all_node_names.insert(node_name.to_owned());
        if node_name == self.preferred_source {
            self.source_ids.insert(id);
        }
        if node_name == self.preferred_sink {
            self.sink_ids.insert(id);
        }
        self.refresh_aec_metric();
    }

    fn on_global_removed(&mut self, id: u32) {
        self.source_ids.remove(&id);
        self.sink_ids.remove(&id);
        if let Some(name) = self.id_to_name.remove(&id)
            && !self.id_to_name.values().any(|n| n == &name)
        {
            self.all_node_names.remove(&name);
        }
        self.refresh_aec_metric();
    }

    fn refresh_aec_metric(&self) {
        let active = self.prefer_aec && !self.source_ids.is_empty() && !self.sink_ids.is_empty();
        self.metrics.set_aec_active(active);
    }

    fn resolve(&self, config: &AudioConfig) -> ResolvedStreamTargets {
        resolve_stream_targets(config, self.all_node_names.iter().map(String::as_str))
    }
}

struct CaptureCallbackState {
    producer: CaptureProducer,
    format_raw: AtomicU32,
    channels: AtomicU32,
}

struct PlaybackCallbackState {
    consumer: PlaybackConsumer,
    format_raw: AtomicU32,
    channels: AtomicU32,
    default_quantum_frames: usize,
}

/// Guarda RAII sobre `*mut pw_sys::pw_buffer` para acceder a `requested`/`size` y re-encolar siempre.
struct PwRawBufferGuard<'s> {
    ptr: NonNull<pw::sys::pw_buffer>,
    stream: &'s pw::stream::Stream,
}

impl<'s> PwRawBufferGuard<'s> {
    fn dequeue(stream: &'s pw::stream::Stream) -> Option<Self> {
        let raw = unsafe { stream.dequeue_raw_buffer() };
        NonNull::new(raw).map(|ptr| Self { ptr, stream })
    }

    fn requested(&self) -> u64 {
        unsafe { self.ptr.as_ref().requested }
    }

    fn set_size(&mut self, frames: u64) {
        unsafe {
            self.ptr.as_mut().size = frames;
        }
    }

    fn datas_mut(&mut self) -> &mut [spa::buffer::Data] {
        let buffer: *mut spa::sys::spa_buffer = unsafe { self.ptr.as_ref().buffer };
        if !buffer.is_null() && unsafe { (*buffer).n_datas > 0 && !(*buffer).datas.is_null() } {
            unsafe {
                let datas = (*buffer).datas as *mut spa::buffer::Data;
                std::slice::from_raw_parts_mut(
                    datas,
                    usize::try_from((*buffer).n_datas).unwrap_or(0),
                )
            }
        } else {
            &mut []
        }
    }
}

impl Drop for PwRawBufferGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            self.stream.queue_raw_buffer(self.ptr.as_ptr());
        }
    }
}

fn push_interleaved_s16le_ch0_rt(producer: &mut CaptureProducer, payload: &[u8], channels: usize) {
    let frame_bytes = channels.saturating_mul(2);
    if frame_bytes == 0 {
        return;
    }
    let total_frames = payload.len() / frame_bytes;
    let mut scratch = [0i16; CAPTURE_FRAME_SAMPLES];
    let mut offset = 0usize;
    while offset < total_frames {
        let count = (total_frames - offset).min(scratch.len());
        for (i, slot) in scratch[..count].iter_mut().enumerate() {
            let b = (offset + i) * frame_bytes;
            *slot = i16::from_le_bytes([payload[b], payload[b + 1]]);
        }
        producer.push_i16(&scratch[..count]);
        offset += count;
    }
}

fn push_interleaved_f32le_ch0_rt(producer: &mut CaptureProducer, payload: &[u8], channels: usize) {
    let frame_bytes = channels.saturating_mul(4);
    if frame_bytes == 0 {
        return;
    }
    let total_frames = payload.len() / frame_bytes;
    let mut scratch = [0i16; CAPTURE_FRAME_SAMPLES];
    let mut offset = 0usize;
    while offset < total_frames {
        let count = (total_frames - offset).min(scratch.len());
        for (i, slot) in scratch[..count].iter_mut().enumerate() {
            let b = (offset + i) * frame_bytes;
            let f =
                f32::from_le_bytes([payload[b], payload[b + 1], payload[b + 2], payload[b + 3]]);
            *slot = (f.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        }
        producer.push_i16(&scratch[..count]);
        offset += count;
    }
}

fn write_playback_buffer_rt(
    consumer: &mut PlaybackConsumer,
    dst: &mut [u8],
    n_frames: usize,
    channels: usize,
    is_f32: bool,
) {
    if channels == 1 && !is_f32 {
        let byte_len = n_frames * 2;
        let _ = consumer.read_s16le_into(&mut dst[..byte_len]);
        return;
    }

    if channels == 1 && is_f32 {
        let mut f32_scratch = [0.0f32; 512];
        let mut frame_offset = 0usize;
        while frame_offset < n_frames {
            let chunk = (n_frames - frame_offset).min(f32_scratch.len());
            let _ = consumer.read_f32(&mut f32_scratch[..chunk]);
            for (i, &val) in f32_scratch[..chunk].iter().enumerate() {
                let b = (frame_offset + i) * 4;
                dst[b..b + 4].copy_from_slice(&val.to_le_bytes());
            }
            frame_offset += chunk;
        }
        return;
    }

    // Fallback multicanal (duplica canal mono sobre todos los canales sin allocs)
    let mut i16_scratch = [0i16; 512];
    let mut frame_offset = 0usize;
    while frame_offset < n_frames {
        let chunk = (n_frames - frame_offset).min(i16_scratch.len());
        let _ = consumer.read_i16(&mut i16_scratch[..chunk]);
        for (i, &sample) in i16_scratch[..chunk].iter().enumerate() {
            let frame_idx = frame_offset + i;
            if is_f32 {
                let f_bytes = (f32::from(sample) / 32_768.0).to_le_bytes();
                for ch in 0..channels {
                    let b = (frame_idx * channels + ch) * 4;
                    dst[b..b + 4].copy_from_slice(&f_bytes);
                }
            } else {
                let s_bytes = sample.to_le_bytes();
                for ch in 0..channels {
                    let b = (frame_idx * channels + ch) * 2;
                    dst[b..b + 2].copy_from_slice(&s_bytes);
                }
            }
        }
        frame_offset += chunk;
    }
}

fn run_pipewire_thread(
    config: AudioConfig,
    epoch: AudioEpochController,
    metrics: Arc<AudioMetrics>,
    capture_producer: CaptureProducer,
    playback_consumer: PlaybackConsumer,
    pw_rx: pw::channel::Receiver<PwControlMsg>,
    init_tx: mpsc::SyncSender<Result<(), AudioError>>,
) {
    pw::init();

    let res = run_pipewire_loop(
        &config,
        &epoch,
        metrics,
        capture_producer,
        playback_consumer,
        pw_rx,
        &init_tx,
    );

    epoch.set_running(false);
    if let Err(err) = res {
        tracing::error!(error = %err, "fallo en hilo PipeWire de milixita-audio");
        let _ = init_tx.send(Err(err));
    }
}

fn run_pipewire_loop(
    config: &AudioConfig,
    epoch: &AudioEpochController,
    metrics: Arc<AudioMetrics>,
    capture_producer: CaptureProducer,
    playback_consumer: PlaybackConsumer,
    pw_rx: pw::channel::Receiver<PwControlMsg>,
    init_tx: &mpsc::SyncSender<Result<(), AudioError>>,
) -> Result<(), AudioError> {
    let mainloop = pw::main_loop::MainLoopRc::new(None)?;
    let context = pw::context::ContextRc::new(&mainloop, None)?;
    let core = context.connect_rc(None)?;
    let registry = core.get_registry_rc()?;

    let registry_state = Rc::new(RefCell::new(AecRegistryState::new(
        config,
        Arc::clone(&metrics),
    )));
    let reg_state_add = Rc::clone(&registry_state);
    let reg_state_rem = Rc::clone(&registry_state);

    let _registry_listener = registry
        .add_listener_local()
        .global(move |obj| {
            if obj.type_ == pw::types::ObjectType::Node
                && let Some(props) = obj.props.as_ref()
                && let Some(node_name) = props.get(*pw::keys::NODE_NAME)
            {
                reg_state_add.borrow_mut().on_node_added(obj.id, node_name);
            }
        })
        .global_remove(move |id| {
            reg_state_rem.borrow_mut().on_global_removed(id);
        })
        .register();

    // Roundtrip inicial para descubrir nodos `milixita_aec_source` / `milixita_aec_sink` existentes.
    {
        let sync_done = Rc::new(Cell::new(false));
        let sync_error: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
        let pending = core.sync(0)?;

        let done_flag = Rc::clone(&sync_done);
        let err_ref = Rc::clone(&sync_error);
        let ml_done = mainloop.downgrade();
        let ml_err = mainloop.downgrade();

        let _sync_listener = core
            .add_listener_local()
            .done(move |id, seq| {
                if id == pw::core::PW_ID_CORE && seq == pending {
                    done_flag.set(true);
                    if let Some(ml) = ml_done.upgrade() {
                        ml.quit();
                    }
                }
            })
            .error(move |id, _seq, res, msg| {
                if id == pw::core::PW_ID_CORE {
                    *err_ref.borrow_mut() = Some(format!("core sync error ({res}): {msg}"));
                    if let Some(ml) = ml_err.upgrade() {
                        ml.quit();
                    }
                }
            })
            .register();

        let timed_out = Rc::new(Cell::new(false));
        let timed_out_clone = Rc::clone(&timed_out);
        let ml_timer = mainloop.downgrade();
        let timer = mainloop.loop_().add_timer(move |_| {
            timed_out_clone.set(true);
            if let Some(ml) = ml_timer.upgrade() {
                ml.quit();
            }
        });
        let _ = timer.update_timer(Some(Duration::from_millis(2000)), None);

        while !sync_done.get() && sync_error.borrow().is_none() && !timed_out.get() {
            mainloop.run();
        }

        if let Some(err_msg) = sync_error.borrow().as_ref() {
            return Err(AudioError::PipeWireInit(err_msg.clone()));
        }
        if timed_out.get() && !sync_done.get() {
            tracing::warn!(
                "timeout en roundtrip inicial de registro PipeWire; continuando con fallback"
            );
        }
    }

    let targets = registry_state.borrow().resolve(config);
    metrics.set_aec_active(targets.aec_active);

    if let Some(ref src) = targets.capture_target {
        tracing::info!(target = %src, "stream captura PipeWire apuntando a nodo AEC");
    } else {
        tracing::info!("milixita_aec_source no presente; captura PipeWire usando nodo por defecto");
    }
    if let Some(ref snk) = targets.playback_target {
        tracing::info!(target = %snk, "stream reproducción PipeWire apuntando a nodo AEC");
    } else {
        tracing::info!(
            "milixita_aec_sink no presente; reproducción PipeWire usando nodo por defecto"
        );
    }

    // Listener persistente de errores fatales en Core.
    let ml_core_err = mainloop.downgrade();
    let epoch_core_err = epoch.clone();
    let _core_listener = core
        .add_listener_local()
        .error(move |id, seq, res, msg| {
            tracing::error!(id, ?seq, res, msg, "error reportado por PipeWire core");
            if id == pw::core::PW_ID_CORE {
                epoch_core_err.set_running(false);
                if let Some(ml) = ml_core_err.upgrade() {
                    ml.quit();
                }
            }
        })
        .register();

    // Stream 1: Captura 16 kHz mono S16LE.
    let capture_latency = format!(
        "{}/{}",
        (u64::from(config.capture_sample_rate) * u64::from(config.node_latency_ms) / 1000).max(1),
        config.capture_sample_rate
    );
    let mut capture_props = properties! {
        *pw::keys::MEDIA_TYPE => "Audio",
        *pw::keys::MEDIA_CATEGORY => "Capture",
        *pw::keys::MEDIA_ROLE => "Communication",
        *pw::keys::APP_NAME => config.client_name.as_str(),
        *pw::keys::NODE_NAME => config.capture_stream_name.as_str(),
        *pw::keys::NODE_LATENCY => capture_latency.as_str(),
        *pw::keys::AUDIO_CHANNELS => "1",
    };
    if let Some(ref target) = targets.capture_target {
        capture_props.insert(KEY_TARGET_OBJECT, target.as_str());
    }

    let capture_stream =
        pw::stream::StreamRc::new(core.clone(), &config.capture_stream_name, capture_props)?;

    let capture_state = CaptureCallbackState {
        producer: capture_producer,
        format_raw: AtomicU32::new(AudioFormat::S16LE.as_raw()),
        channels: AtomicU32::new(1),
    };

    let _capture_listener = capture_stream
        .add_local_listener_with_user_data(capture_state)
        .state_changed(|_, _, old, new| {
            tracing::debug!(?old, ?new, "estado stream captura PipeWire");
        })
        .param_changed(|_, state, id, param| {
            let Some(param) = param else {
                return;
            };
            if id != ParamType::Format.as_raw() {
                return;
            }
            let Ok((media_type, media_subtype)) = format_utils::parse_format(param) else {
                return;
            };
            if media_type != MediaType::Audio || media_subtype != MediaSubtype::Raw {
                return;
            }
            let mut info = AudioInfoRaw::new();
            if info.parse(param).is_ok() {
                state
                    .format_raw
                    .store(info.format().as_raw(), Ordering::Release);
                state
                    .channels
                    .store(info.channels().max(1), Ordering::Release);
                tracing::debug!(
                    rate = info.rate(),
                    channels = info.channels(),
                    format = ?info.format(),
                    "formato captura PipeWire negociado"
                );
            }
        })
        .process(|stream, state| {
            let Some(mut buffer) = stream.dequeue_buffer() else {
                return;
            };
            let datas = buffer.datas_mut();
            if datas.is_empty() {
                return;
            }
            let data = &mut datas[0];
            let offset = data.chunk().offset() as usize;
            let size = data.chunk().size() as usize;
            let fmt_raw = state.format_raw.load(Ordering::Acquire);
            let channels = state.channels.load(Ordering::Acquire).max(1) as usize;

            if let Some(raw_bytes) = data.data() {
                let end = offset.saturating_add(size).min(raw_bytes.len());
                if offset < end {
                    let payload = &raw_bytes[offset..end];
                    if fmt_raw == AudioFormat::F32LE.as_raw() {
                        if channels == 1 {
                            state.producer.push_f32le_rt(payload);
                        } else {
                            push_interleaved_f32le_ch0_rt(&mut state.producer, payload, channels);
                        }
                    } else if channels == 1 {
                        state.producer.push_s16le_rt(payload);
                    } else {
                        push_interleaved_s16le_ch0_rt(&mut state.producer, payload, channels);
                    }
                }
            }
        })
        .register()?;

    let capture_pod_bytes = build_mono_s16le_format_pod(config.capture_sample_rate)?;
    let capture_pod = Pod::from_bytes(&capture_pod_bytes)
        .ok_or_else(|| AudioError::PipeWireInit("pod SPA de captura inválido".to_owned()))?;
    let mut capture_params = [capture_pod];
    capture_stream.connect(
        Direction::Input,
        None,
        pw::stream::StreamFlags::AUTOCONNECT
            | pw::stream::StreamFlags::MAP_BUFFERS
            | pw::stream::StreamFlags::RT_PROCESS,
        &mut capture_params,
    )?;

    // Stream 2: Reproducción 24 kHz mono S16LE.
    let playback_quantum = ((u64::from(config.playback_sample_rate)
        * u64::from(config.node_latency_ms))
        / 1000)
        .max(1) as usize;
    let playback_latency = format!("{playback_quantum}/{}", config.playback_sample_rate);
    let mut playback_props = properties! {
        *pw::keys::MEDIA_TYPE => "Audio",
        *pw::keys::MEDIA_CATEGORY => "Playback",
        *pw::keys::MEDIA_ROLE => "Communication",
        *pw::keys::APP_NAME => config.client_name.as_str(),
        *pw::keys::NODE_NAME => config.playback_stream_name.as_str(),
        *pw::keys::NODE_LATENCY => playback_latency.as_str(),
        *pw::keys::AUDIO_CHANNELS => "1",
    };
    if let Some(ref target) = targets.playback_target {
        playback_props.insert(KEY_TARGET_OBJECT, target.as_str());
    }

    let playback_stream =
        pw::stream::StreamRc::new(core.clone(), &config.playback_stream_name, playback_props)?;

    let playback_state = PlaybackCallbackState {
        consumer: playback_consumer,
        format_raw: AtomicU32::new(AudioFormat::S16LE.as_raw()),
        channels: AtomicU32::new(1),
        default_quantum_frames: playback_quantum,
    };

    let _playback_listener = playback_stream
        .add_local_listener_with_user_data(playback_state)
        .state_changed(|_, _, old, new| {
            tracing::debug!(?old, ?new, "estado stream reproducción PipeWire");
        })
        .param_changed(|_, state, id, param| {
            let Some(param) = param else {
                return;
            };
            if id != ParamType::Format.as_raw() {
                return;
            }
            let Ok((media_type, media_subtype)) = format_utils::parse_format(param) else {
                return;
            };
            if media_type != MediaType::Audio || media_subtype != MediaSubtype::Raw {
                return;
            }
            let mut info = AudioInfoRaw::new();
            if info.parse(param).is_ok() {
                state
                    .format_raw
                    .store(info.format().as_raw(), Ordering::Release);
                state
                    .channels
                    .store(info.channels().max(1), Ordering::Release);
                tracing::debug!(
                    rate = info.rate(),
                    channels = info.channels(),
                    format = ?info.format(),
                    "formato reproducción PipeWire negociado"
                );
            }
        })
        .process(|stream, state| {
            let Some(mut guard) = PwRawBufferGuard::dequeue(stream) else {
                return;
            };
            let requested = guard.requested() as usize;
            let fmt_raw = state.format_raw.load(Ordering::Acquire);
            let is_f32 = fmt_raw == AudioFormat::F32LE.as_raw();
            let channels = state.channels.load(Ordering::Acquire).max(1) as usize;
            let sample_bytes = if is_f32 { 4 } else { 2 };
            let stride = sample_bytes * channels;

            let datas = guard.datas_mut();
            if datas.is_empty() {
                return;
            }
            let data = &mut datas[0];
            let n_frames = if let Some(slice) = data.data() {
                let max_frames = slice.len() / stride;
                let target_frames = if requested > 0 {
                    requested.min(max_frames)
                } else {
                    state.default_quantum_frames.min(max_frames)
                };
                if target_frames > 0 {
                    write_playback_buffer_rt(
                        &mut state.consumer,
                        slice,
                        target_frames,
                        channels,
                        is_f32,
                    );
                }
                target_frames
            } else {
                0
            };

            let chunk = data.chunk_mut();
            *chunk.offset_mut() = 0;
            *chunk.stride_mut() = stride as i32;
            *chunk.size_mut() = (n_frames * stride) as u32;
            guard.set_size(n_frames as u64);
        })
        .register()?;

    let playback_pod_bytes = build_mono_s16le_format_pod(config.playback_sample_rate)?;
    let playback_pod = Pod::from_bytes(&playback_pod_bytes)
        .ok_or_else(|| AudioError::PipeWireInit("pod SPA de reproducción inválido".to_owned()))?;
    let mut playback_params = [playback_pod];
    playback_stream.connect(
        Direction::Output,
        None,
        pw::stream::StreamFlags::AUTOCONNECT
            | pw::stream::StreamFlags::MAP_BUFFERS
            | pw::stream::StreamFlags::RT_PROCESS,
        &mut playback_params,
    )?;

    // Canal de parada desde `AudioHandle::stop()`.
    let ml_stop = mainloop.downgrade();
    let cap_stop = capture_stream.clone();
    let play_stop = playback_stream.clone();
    let _attached_rx = pw_rx.attach(mainloop.loop_(), move |msg| match msg {
        PwControlMsg::Stop => {
            let _ = cap_stop.disconnect();
            let _ = play_stop.disconnect();
            if let Some(ml) = ml_stop.upgrade() {
                ml.quit();
            }
        }
    });

    epoch.set_running(true);
    let _ = init_tx.send(Ok(()));

    mainloop.run();

    let _ = capture_stream.disconnect();
    let _ = playback_stream.disconnect();
    epoch.set_running(false);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AEC_SINK_NODE, AEC_SOURCE_NODE, FADE_OUT_SAMPLES, MIN_DB};

    #[test]
    fn resolve_stream_targets_negotiates_aec_only_when_nodes_exist() {
        let cfg = AudioConfig::default();

        let both = resolve_stream_targets(&cfg, ["alsa_input.usb", AEC_SOURCE_NODE, AEC_SINK_NODE]);
        assert_eq!(both.capture_target.as_deref(), Some(AEC_SOURCE_NODE));
        assert_eq!(both.playback_target.as_deref(), Some(AEC_SINK_NODE));
        assert!(both.aec_active);

        let only_source = resolve_stream_targets(&cfg, ["alsa_input.usb", AEC_SOURCE_NODE]);
        assert_eq!(only_source.capture_target.as_deref(), Some(AEC_SOURCE_NODE));
        assert_eq!(only_source.playback_target, None);
        assert!(!only_source.aec_active);

        let none = resolve_stream_targets(&cfg, ["alsa_input.usb", "alsa_output.usb"]);
        assert_eq!(none.capture_target, None);
        assert_eq!(none.playback_target, None);
        assert!(!none.aec_active);

        let no_aec_cfg = AudioConfig {
            prefer_aec_nodes: false,
            ..cfg
        };
        let disabled = resolve_stream_targets(&no_aec_cfg, [AEC_SOURCE_NODE, AEC_SINK_NODE]);
        assert_eq!(disabled.capture_target, None);
        assert_eq!(disabled.playback_target, None);
        assert!(!disabled.aec_active);
    }

    #[test]
    fn spa_format_pods_compile_and_roundtrip_parse() {
        for rate in [16_000u32, 24_000u32] {
            let bytes = build_mono_s16le_format_pod(rate).unwrap();
            let pod = Pod::from_bytes(&bytes).expect("pod SPA válido");
            let (mtype, msub) = format_utils::parse_format(pod).unwrap();
            assert_eq!(mtype, MediaType::Audio);
            assert_eq!(msub, MediaSubtype::Raw);

            let mut info = AudioInfoRaw::new();
            info.parse(pod).unwrap();
            assert_eq!(info.format(), AudioFormat::S16LE);
            assert_eq!(info.rate(), rate);
            assert_eq!(info.channels(), 1);
            assert_eq!(info.position()[0], spa::sys::SPA_AUDIO_CHANNEL_MONO);
        }
    }

    #[test]
    fn headless_engine_handle_works_without_pipewire_daemon() {
        let cfg = AudioConfig {
            initial_epoch: 1,
            ..AudioConfig::default()
        };

        let (handle, mut cap_prod, mut play_cons) =
            PipeWireAudioEngine::headless(cfg).expect("arranque headless sin PipeWire");
        assert!(handle.is_running());
        assert_eq!(handle.active_epoch(), 1);

        // Captura simulada RT -> pop_mic_frame_512() exacto de 1024 bytes.
        let mic_samples = [4_096i16; 512];
        assert_eq!(cap_prod.push_i16(&mic_samples), 512);
        let frame = handle
            .pop_mic_frame_512()
            .expect("debe haber un frame de 512 muestras");
        assert_eq!(frame.len(), CAPTURE_FRAME_BYTES);

        // Salida TTS + interrupt_output(2) con fade-out lineal de 120 muestras.
        let mut tts_bytes = Vec::with_capacity(480 * 2);
        for _ in 0..480 {
            tts_bytes.extend_from_slice(&10_000i16.to_le_bytes());
        }
        assert_eq!(handle.push_tts_pcm(1, &tts_bytes).unwrap(), 480);
        assert_eq!(handle.levels_snapshot().out_buffer_ms, 20);

        assert_eq!(handle.interrupt_output(2), 1);
        assert_eq!(handle.push_tts_pcm(1, &tts_bytes).unwrap(), 0);

        let mut rt_out = [0i16; 240];
        let stats = play_cons.read_i16(&mut rt_out);
        assert_eq!(stats.fade_samples, FADE_OUT_SAMPLES);
        assert_eq!(stats.discarded_stale_samples, 480);
        assert_eq!(rt_out[0], 10_000);
        assert_eq!(rt_out[FADE_OUT_SAMPLES - 1], 0);
        assert!(rt_out[FADE_OUT_SAMPLES..].iter().all(|&s| s == 0));

        let snap = handle.levels_snapshot();
        assert_eq!(snap.active_epoch, 2);
        assert_eq!(snap.out_buffer_ms, 0);
        assert!(snap.mic_rms_db > MIN_DB);

        handle.stop();
        assert!(!handle.is_running());
    }

    #[test]
    fn audio_config_validation_and_epoch_controller_with_parts() {
        let bad_rate = AudioConfig {
            capture_sample_rate: 0,
            ..AudioConfig::default()
        };
        assert!(matches!(
            bad_rate.validate(),
            Err(AudioError::InvalidConfig(_))
        ));

        let bad_cap = AudioConfig {
            capture_capacity_samples: 256,
            ..AudioConfig::default()
        };
        assert!(matches!(
            bad_cap.validate(),
            Err(AudioError::InvalidConfig(_))
        ));

        let epoch = Arc::new(AtomicU32::new(7));
        let mic_m = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let spk_m = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let run = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let ctrl = AudioEpochController::with_parts(
            Arc::clone(&epoch),
            Arc::clone(&mic_m),
            Arc::clone(&spk_m),
            Arc::clone(&run),
        );
        assert_eq!(ctrl.active_epoch(), 7);
        assert!(ctrl.is_running());
        ctrl.set_mic_muted(true);
        assert!(mic_m.load(Ordering::Acquire));
        assert_eq!(ctrl.interrupt_output(8), 7);
        assert_eq!(epoch.load(Ordering::Acquire), 8);
    }

    #[test]
    fn multichannel_fallbacks_work_without_allocs() {
        let cfg = AudioConfig::default();
        let (handle, mut cap_prod, mut play_cons) = PipeWireAudioEngine::headless(cfg).unwrap();

        // Captura estéreo entrelazada -> extrae canal 0 (512 frames).
        let mut stereo_s16 = Vec::with_capacity(512 * 4);
        for _ in 0..512 {
            stereo_s16.extend_from_slice(&3_000i16.to_le_bytes());
            stereo_s16.extend_from_slice(&(-9_000i16).to_le_bytes());
        }
        push_interleaved_s16le_ch0_rt(&mut cap_prod, &stereo_s16, 2);
        let frame = handle.pop_mic_frame_512().unwrap();
        for chunk in frame.as_chunks::<2>().0 {
            assert_eq!(i16::from_le_bytes(*chunk), 3_000);
        }

        // Reproducción estéreo F32LE fallback -> duplica mono en ambos canales.
        let mut tts_in = Vec::with_capacity(16 * 2);
        for _ in 0..16 {
            tts_in.extend_from_slice(&16_384i16.to_le_bytes());
        }
        handle.push_tts_pcm(0, &tts_in).unwrap();
        let mut dst = vec![0u8; 16 * 2 * 4];
        write_playback_buffer_rt(&mut play_cons, &mut dst, 16, 2, true);
        for chunk in dst.as_chunks::<4>().0 {
            let val = f32::from_le_bytes(*chunk);
            assert!((val - 0.5).abs() < 1e-6);
        }
    }

    /// Prueba de integración viva opcional contra demonio PipeWire del sistema (ignorar en CI sin audio).
    #[test]
    #[ignore = "requiere demonio PipeWire activo en la sesión"]
    fn live_pipewire_engine_start_and_stop() {
        let handle = PipeWireAudioEngine::start_default().expect("PipeWire activo en sesión");
        assert!(handle.is_running());
        std::thread::sleep(Duration::from_millis(80));
        let snap = handle.levels_snapshot();
        assert!(snap.running);
        handle.stop();
        assert!(!handle.is_running());
    }
}
