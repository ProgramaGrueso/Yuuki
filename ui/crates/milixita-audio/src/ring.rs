//! Ring buffers SPSC lock-free sobre `rtrb` para captura (`16 kHz`) y salida TTS (`24 kHz`).

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use rtrb::{Consumer, Producer, RingBuffer};

use crate::{
    AudioEpochController, AudioError, CAPTURE_FRAME_BYTES, CAPTURE_FRAME_SAMPLES, DB_FLOOR,
    DEFAULT_CAPTURE_CAPACITY_SAMPLES, FADE_OUT_SAMPLES, MIN_DB, PLAYBACK_CAPACITY_SAMPLES,
    PLAYBACK_SAMPLE_RATE,
};

/// Alinea atómicos en líneas de caché de 64 bytes para evitar *false sharing* entre productor y consumidor.
#[repr(align(64))]
#[derive(Debug, Default)]
struct CacheAligned<T>(T);

/// Acumulador sin asignaciones para calcular RMS y pico en dBFS en una sola pasada.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct RmsPeakAccumulator {
    sum_sq: f64,
    peak: f64,
    count: usize,
}

impl RmsPeakAccumulator {
    #[inline]
    pub(crate) fn push(&mut self, sample: i16) {
        let norm = f64::from(sample) / 32_768.0;
        self.sum_sq += norm * norm;
        let abs = norm.abs();
        if abs > self.peak {
            self.peak = abs;
        }
        self.count += 1;
    }

    #[inline]
    pub(crate) fn finish(self) -> (f64, f64) {
        if self.count == 0 {
            return (MIN_DB, MIN_DB);
        }
        let rms = (self.sum_sq / (self.count as f64)).sqrt();
        let rms_db = if rms <= DB_FLOOR {
            MIN_DB
        } else {
            (20.0 * rms.log10()).max(MIN_DB)
        };
        let peak_db = if self.peak <= DB_FLOOR {
            MIN_DB
        } else {
            (20.0 * self.peak.log10()).max(MIN_DB)
        };
        (rms_db, peak_db)
    }
}

/// Calcula `(rms_db, peak_db)` en dBFS sobre muestras mono `i16` (`MIN_DB = -120.0` en silencio).
#[must_use]
pub fn pcm_i16_rms_and_peak_db(samples: &[i16]) -> (f64, f64) {
    let mut acc = RmsPeakAccumulator::default();
    for &sample in samples {
        acc.push(sample);
    }
    acc.finish()
}

/// Métricas atómicas lock-free compartidas entre los hilos RT de PipeWire y la UI/Tokio.
#[derive(Debug)]
pub struct AudioMetrics {
    playback_pushed: CacheAligned<AtomicU64>,
    playback_popped: CacheAligned<AtomicU64>,
    playback_capacity_samples: usize,
    playback_sample_rate: u32,
    tts_rms_db_bits: AtomicU64,
    mic_rms_db_bits: AtomicU64,
    mic_peak_db_bits: AtomicU64,
    capture_overruns: AtomicU64,
    playback_overruns: AtomicU64,
    aec_active: AtomicBool,
}

impl AudioMetrics {
    /// Crea un contenedor de métricas atómicas inicializado en silencio (`-120.0 dBFS`).
    #[must_use]
    pub fn new(playback_capacity_samples: usize, playback_sample_rate: u32) -> Self {
        let min_bits = MIN_DB.to_bits();
        Self {
            playback_pushed: CacheAligned(AtomicU64::new(0)),
            playback_popped: CacheAligned(AtomicU64::new(0)),
            playback_capacity_samples: playback_capacity_samples.max(1),
            playback_sample_rate: playback_sample_rate.max(1),
            tts_rms_db_bits: AtomicU64::new(min_bits),
            mic_rms_db_bits: AtomicU64::new(min_bits),
            mic_peak_db_bits: AtomicU64::new(min_bits),
            capture_overruns: AtomicU64::new(0),
            playback_overruns: AtomicU64::new(0),
            aec_active: AtomicBool::new(false),
        }
    }

    #[inline]
    pub(crate) fn add_playback_pushed(&self, samples: usize) {
        if samples > 0 {
            self.playback_pushed
                .0
                .fetch_add(samples as u64, Ordering::Release);
        }
    }

    #[inline]
    pub(crate) fn add_playback_popped(&self, samples: usize) {
        if samples > 0 {
            self.playback_popped
                .0
                .fetch_add(samples as u64, Ordering::Release);
        }
    }

    #[inline]
    pub(crate) fn set_tts_rms_db(&self, rms_db: f64) {
        self.tts_rms_db_bits
            .store(rms_db.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn set_mic_levels(&self, rms_db: f64, peak_db: f64) {
        self.mic_rms_db_bits
            .store(rms_db.to_bits(), Ordering::Relaxed);
        self.mic_peak_db_bits
            .store(peak_db.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn add_capture_overruns(&self, dropped: u64) {
        if dropped > 0 {
            self.capture_overruns.fetch_add(dropped, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn add_playback_overruns(&self, dropped: u64) {
        if dropped > 0 {
            self.playback_overruns.fetch_add(dropped, Ordering::Relaxed);
        }
    }

    /// Actualiza si los nodos WebRTC AEC están activos en el grafo PipeWire.
    pub fn set_aec_active(&self, active: bool) {
        self.aec_active.store(active, Ordering::Release);
    }

    /// Muestras actualmente en cola en el ring buffer de reproducción.
    #[must_use]
    pub fn out_buffered_samples(&self) -> usize {
        // Cargar `popped` primero y `pushed` después garantiza consistencia `pushed >= popped`.
        let popped = self.playback_popped.0.load(Ordering::Acquire);
        let pushed = self.playback_pushed.0.load(Ordering::Acquire);
        pushed
            .saturating_sub(popped)
            .min(self.playback_capacity_samples as u64) as usize
    }

    /// Milisegundos pendientes de audio TTS en el ring buffer de salida (`0 ..= 400`).
    #[must_use]
    pub fn out_buffer_ms(&self) -> u32 {
        let buffered = self.out_buffered_samples();
        ((buffered as u64 * 1000) / u64::from(self.playback_sample_rate)) as u32
    }

    /// Nivel RMS instantáneo de salida TTS en dBFS (`-120.0 ..= 0.0`).
    #[must_use]
    pub fn tts_rms_db(&self) -> f64 {
        f64::from_bits(self.tts_rms_db_bits.load(Ordering::Relaxed))
    }

    /// Nivel RMS instantáneo del micrófono en dBFS (`-120.0 ..= 0.0`).
    #[must_use]
    pub fn mic_rms_db(&self) -> f64 {
        f64::from_bits(self.mic_rms_db_bits.load(Ordering::Relaxed))
    }

    /// Nivel pico instantáneo del micrófono en dBFS (`-120.0 ..= 0.0`).
    #[must_use]
    pub fn mic_peak_db(&self) -> f64 {
        f64::from_bits(self.mic_peak_db_bits.load(Ordering::Relaxed))
    }

    /// Indica si ambos nodos PipeWire AEC están activos.
    #[must_use]
    pub fn aec_active(&self) -> bool {
        self.aec_active.load(Ordering::Acquire)
    }

    /// Total de muestras descartadas por overrun en captura.
    #[must_use]
    pub fn capture_overruns(&self) -> u64 {
        self.capture_overruns.load(Ordering::Relaxed)
    }

    /// Total de muestras descartadas por saturación de capacidad (`> 400 ms`) en salida TTS.
    #[must_use]
    pub fn playback_overruns(&self) -> u64 {
        self.playback_overruns.load(Ordering::Relaxed)
    }
}

/// Muestra etiquetada con `(epoch, generation)` para descarte lock-free $O(1)$ sin riesgo ABA.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpochSample {
    pub epoch: u32,
    pub generation: u32,
    pub sample: i16,
}

/// Resumen estadístico de una lectura en el callback RT de salida.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ReadStats {
    pub fade_samples: usize,
    pub played_samples: usize,
    pub discarded_stale_samples: usize,
    pub silence_samples: usize,
}

impl ReadStats {
    #[inline]
    fn accumulate(&mut self, other: Self) {
        self.fade_samples += other.fade_samples;
        self.played_samples += other.played_samples;
        self.discarded_stale_samples += other.discarded_stale_samples;
        self.silence_samples += other.silence_samples;
    }
}

/// Extremo productor (no-RT) de `PlaybackRing` para encolar PCM `s16le` @ `24 kHz`.
#[derive(Debug)]
pub struct PlaybackProducer {
    producer: Producer<EpochSample>,
    epoch: AudioEpochController,
    metrics: Arc<AudioMetrics>,
}

impl PlaybackProducer {
    /// Encola PCM mono `s16le` etiquetado con `epoch`.
    ///
    /// Si `epoch != active_epoch`, descarta toda la trama en $O(1)$ y devuelve `Ok(0)`.
    /// Si el buffer supera su capacidad máxima (`400 ms`), encola hasta los slots libres y
    /// contabiliza el excedente en `playback_overruns` sin bloquear.
    pub fn push_tts_pcm(&mut self, epoch: u32, pcm_s16le: &[u8]) -> Result<usize, AudioError> {
        if !pcm_s16le.len().is_multiple_of(2) {
            return Err(AudioError::UnalignedPcm {
                byte_len: pcm_s16le.len(),
            });
        }
        if pcm_s16le.is_empty() {
            return Ok(0);
        }

        let (active_epoch, active_gen) = self.epoch.epoch_and_generation();
        if epoch != active_epoch {
            return Ok(0);
        }

        let total_samples = pcm_s16le.len() / 2;
        let avail = self.producer.slots();
        let to_write = total_samples.min(avail);
        let dropped = total_samples - to_write;
        if dropped > 0 {
            self.metrics.add_playback_overruns(dropped as u64);
        }
        if to_write == 0 {
            return Ok(0);
        }

        let chunk = self.producer.write_chunk_uninit(to_write).map_err(|_| {
            AudioError::InvalidConfig("fallo inesperado de capacidad rtrb".to_owned())
        })?;
        let mut chunk = chunk;
        let (one, two) = chunk.as_mut_slices();
        let mut byte_idx = 0usize;
        for slot in one.iter_mut() {
            let sample = i16::from_le_bytes([pcm_s16le[byte_idx], pcm_s16le[byte_idx + 1]]);
            slot.write(EpochSample {
                epoch,
                generation: active_gen,
                sample,
            });
            byte_idx += 2;
        }
        for slot in two.iter_mut() {
            let sample = i16::from_le_bytes([pcm_s16le[byte_idx], pcm_s16le[byte_idx + 1]]);
            slot.write(EpochSample {
                epoch,
                generation: active_gen,
                sample,
            });
            byte_idx += 2;
        }

        // Revalidar época y generación antes de publicar `tail` al hilo RT.
        let (recheck_epoch, recheck_gen) = self.epoch.epoch_and_generation();
        if recheck_epoch != epoch || recheck_gen != active_gen {
            return Ok(0);
        }

        self.metrics.add_playback_pushed(to_write);
        // SAFETY: Todos los `to_write` slots en `one` y `two` fueron inicializados arriba.
        unsafe { chunk.commit_all() };
        Ok(to_write)
    }

    /// Variante directa sobre muestras `i16` mono para tests o generadores internos sin copia previa.
    pub fn push_tts_i16(&mut self, epoch: u32, samples: &[i16]) -> usize {
        if samples.is_empty() {
            return 0;
        }
        let (active_epoch, active_gen) = self.epoch.epoch_and_generation();
        if epoch != active_epoch {
            return 0;
        }

        let avail = self.producer.slots();
        let to_write = samples.len().min(avail);
        let dropped = samples.len() - to_write;
        if dropped > 0 {
            self.metrics.add_playback_overruns(dropped as u64);
        }
        if to_write == 0 {
            return 0;
        }

        let Ok(mut chunk) = self.producer.write_chunk_uninit(to_write) else {
            return 0;
        };
        let (one, two) = chunk.as_mut_slices();
        let mut idx = 0usize;
        for slot in one.iter_mut() {
            slot.write(EpochSample {
                epoch,
                generation: active_gen,
                sample: samples[idx],
            });
            idx += 1;
        }
        for slot in two.iter_mut() {
            slot.write(EpochSample {
                epoch,
                generation: active_gen,
                sample: samples[idx],
            });
            idx += 1;
        }

        let (recheck_epoch, recheck_gen) = self.epoch.epoch_and_generation();
        if recheck_epoch != epoch || recheck_gen != active_gen {
            return 0;
        }

        self.metrics.add_playback_pushed(to_write);
        // SAFETY: Todos los `to_write` slots en `one` y `two` fueron inicializados arriba.
        unsafe { chunk.commit_all() };
        to_write
    }

    /// Slots libres actualmente en el ring buffer de salida.
    #[must_use]
    pub fn free_slots(&self) -> usize {
        self.producer.slots()
    }
}

/// Extremo consumidor (hilo RT PipeWire) de `PlaybackRing` con fade-out lineal de `5 ms` sin locks ni allocs.
#[derive(Debug)]
pub struct PlaybackConsumer {
    consumer: Consumer<EpochSample>,
    epoch: AudioEpochController,
    metrics: Arc<AudioMetrics>,
    fade_len_target: usize,
    seen_epoch: u32,
    seen_generation: u32,
    was_playing: bool,
    last_sample: i16,
    fade_buf: Vec<i16>,
    fade_active_len: usize,
    fade_pos: usize,
}

impl PlaybackConsumer {
    /// Detecta cambio de `(active_epoch, generation)`, genera rampa lineal de `fade_len_target`
    /// muestras (`120` = `5 ms` @ `24 kHz`) y descarta todo el remanente obsoleto en $O(1)$.
    fn handle_epoch_transition(&mut self, active_epoch: u32, active_gen: u32) -> usize {
        let mut discarded_stale = 0usize;
        let mut captured = 0usize;
        let mut last_stale_val = self.last_sample;

        let avail = self.consumer.slots();
        if avail > 0
            && let Ok(chunk) = self.consumer.read_chunk(avail)
        {
            let (s1, s2) = chunk.as_slices();
            for item in s1.iter().chain(s2.iter()) {
                if item.epoch == active_epoch && item.generation == active_gen {
                    break;
                }
                if captured < self.fade_len_target {
                    self.fade_buf[captured] = item.sample;
                    captured += 1;
                }
                last_stale_val = item.sample;
                discarded_stale += 1;
            }
            if discarded_stale > 0 {
                chunk.commit(discarded_stale);
                self.metrics.add_playback_popped(discarded_stale);
            }
        }

        let target_n = self.fade_len_target;
        if target_n > 0 {
            if captured > 0 {
                for slot in &mut self.fade_buf[captured..target_n] {
                    *slot = last_stale_val;
                }
                self.apply_linear_fade_ramp(target_n);
                self.fade_active_len = target_n;
                self.fade_pos = 0;
            } else if self.fade_pos < self.fade_active_len {
                // Mantiene el fade-out ya en curso para evitar discontinuidades si llegan dos
                // interrupciones seguidas sin muestras intermedias.
            } else if self.was_playing && self.last_sample != 0 {
                // La cola acababa de vaciarse justo después de entregar muestras no nulas al DAC:
                // atenúa suavemente desde `last_sample` hasta `0` en 120 muestras.
                self.fade_buf[0..target_n].fill(self.last_sample);
                self.apply_linear_fade_ramp(target_n);
                self.fade_active_len = target_n;
                self.fade_pos = 0;
            } else {
                self.fade_active_len = 0;
                self.fade_pos = 0;
            }
        } else {
            self.fade_active_len = 0;
            self.fade_pos = 0;
        }

        self.seen_epoch = active_epoch;
        self.seen_generation = active_gen;
        self.was_playing = false;

        discarded_stale
    }

    #[inline]
    fn apply_linear_fade_ramp(&mut self, len: usize) {
        if len == 0 {
            return;
        }
        if len == 1 {
            self.fade_buf[0] = 0;
            return;
        }
        let denom = (len - 1) as f32;
        for i in 0..len {
            let gain = (len - 1 - i) as f32 / denom;
            self.fade_buf[i] = ((f32::from(self.fade_buf[i])) * gain).round() as i16;
        }
    }

    /// Lee exactamente `out.len()` muestras `i16` sin actualizar aún `tts_rms_db`.
    ///
    /// Nunca bloquea ni realiza asignaciones en el heap.
    fn read_i16_inner(&mut self, out: &mut [i16]) -> ReadStats {
        let mut stats = ReadStats::default();
        if out.is_empty() {
            return stats;
        }

        let (active_epoch, active_gen) = self.epoch.epoch_and_generation();
        let speaker_muted = self.epoch.is_speaker_muted();

        if active_epoch != self.seen_epoch || active_gen != self.seen_generation {
            stats.discarded_stale_samples += self.handle_epoch_transition(active_epoch, active_gen);
        }

        let mut written = 0usize;

        // 1. Drenar primero cualquier fade-out lineal pendiente de la época interrumpida.
        if self.fade_pos < self.fade_active_len {
            let avail_fade = self.fade_active_len - self.fade_pos;
            let take = avail_fade.min(out.len() - written);
            if speaker_muted {
                out[written..written + take].fill(0);
                self.last_sample = 0;
            } else {
                out[written..written + take]
                    .copy_from_slice(&self.fade_buf[self.fade_pos..self.fade_pos + take]);
                self.last_sample = out[written + take - 1];
            }
            self.fade_pos += take;
            if self.fade_pos >= self.fade_active_len {
                self.fade_active_len = 0;
                self.fade_pos = 0;
                self.last_sample = 0;
            }
            written += take;
            stats.fade_samples += take;
        }

        // 2. Leer muestras válidas de la época activa desde `rtrb`.
        while written < out.len() {
            let avail = self.consumer.slots();
            if avail == 0 {
                break;
            }
            let Ok(chunk) = self.consumer.read_chunk(avail) else {
                break;
            };
            let mut consumed_from_ring = 0usize;
            {
                let (s1, s2) = chunk.as_slices();
                for item in s1.iter().chain(s2.iter()) {
                    if written >= out.len() {
                        break;
                    }
                    consumed_from_ring += 1;
                    if item.epoch != active_epoch || item.generation != active_gen {
                        stats.discarded_stale_samples += 1;
                        continue;
                    }
                    let sample = if speaker_muted { 0 } else { item.sample };
                    out[written] = sample;
                    written += 1;
                    stats.played_samples += 1;
                    self.last_sample = sample;
                    self.was_playing = !speaker_muted;
                }
            }
            chunk.commit(consumed_from_ring);
            self.metrics.add_playback_popped(consumed_from_ring);
            if consumed_from_ring == 0 {
                break;
            }
        }

        // 3. Rellenar con silencio cualquier underrun o tramo inactivo.
        if written < out.len() {
            let sil = out.len() - written;
            out[written..].fill(0);
            stats.silence_samples += sil;
            self.last_sample = 0;
            self.was_playing = false;
        }

        stats
    }

    /// Rellena `out` con muestras `i16` @ `24 kHz` (fade-out + época activa + silencio) y
    /// actualiza la métrica atómica `tts_rms_db`.
    pub fn read_i16(&mut self, out: &mut [i16]) -> ReadStats {
        let stats = self.read_i16_inner(out);
        if stats.fade_samples == 0 && stats.played_samples == 0 {
            self.metrics.set_tts_rms_db(MIN_DB);
        } else {
            let (rms_db, _) = pcm_i16_rms_and_peak_db(out);
            self.metrics.set_tts_rms_db(rms_db);
        }
        stats
    }

    /// Rellena `out` convirtiendo muestras `i16` a `f32` normalizado (`[-1.0, 1.0)`) sin allocs.
    pub fn read_f32(&mut self, out: &mut [f32]) -> ReadStats {
        let mut total = ReadStats::default();
        let mut scratch = [0i16; 512];
        let mut acc = RmsPeakAccumulator::default();
        let mut offset = 0usize;

        while offset < out.len() {
            let chunk_len = (out.len() - offset).min(scratch.len());
            let stats = self.read_i16_inner(&mut scratch[..chunk_len]);
            for (dst, &src) in out[offset..offset + chunk_len]
                .iter_mut()
                .zip(&scratch[..chunk_len])
            {
                *dst = f32::from(src) / 32_768.0;
                acc.push(src);
            }
            total.accumulate(stats);
            offset += chunk_len;
        }

        if total.fade_samples == 0 && total.played_samples == 0 {
            self.metrics.set_tts_rms_db(MIN_DB);
        } else {
            let (rms_db, _) = acc.finish();
            self.metrics.set_tts_rms_db(rms_db);
        }
        total
    }

    /// Escribe `n_frames` muestras mono `S16LE` en un slice de bytes crudos sin allocs.
    ///
    /// Si `dst.len()` no es múltiplo de `2`, ignora el byte sobrante final de forma segura.
    pub fn read_s16le_into(&mut self, dst: &mut [u8]) -> ReadStats {
        let total_frames = dst.len() / 2;
        let mut total = ReadStats::default();
        let mut scratch = [0i16; 512];
        let mut acc = RmsPeakAccumulator::default();
        let mut frame_offset = 0usize;

        while frame_offset < total_frames {
            let chunk_frames = (total_frames - frame_offset).min(scratch.len());
            let stats = self.read_i16_inner(&mut scratch[..chunk_frames]);
            for (i, &src) in scratch[..chunk_frames].iter().enumerate() {
                let byte_idx = (frame_offset + i) * 2;
                let le = src.to_le_bytes();
                dst[byte_idx] = le[0];
                dst[byte_idx + 1] = le[1];
                acc.push(src);
            }
            total.accumulate(stats);
            frame_offset += chunk_frames;
        }

        if total.fade_samples == 0 && total.played_samples == 0 {
            self.metrics.set_tts_rms_db(MIN_DB);
        } else {
            let (rms_db, _) = acc.finish();
            self.metrics.set_tts_rms_db(rms_db);
        }
        total
    }

    /// Muestras actualmente disponibles para lectura en `rtrb`.
    #[must_use]
    pub fn available_slots(&self) -> usize {
        self.consumer.slots()
    }
}

/// Par SPSC lock-free completo de reproducción TTS (`400 ms` @ `24 kHz` + fade-out `5 ms`).
#[derive(Debug)]
pub struct PlaybackRing {
    producer: PlaybackProducer,
    consumer: PlaybackConsumer,
    epoch: AudioEpochController,
    metrics: Arc<AudioMetrics>,
}

impl PlaybackRing {
    /// Crea un `PlaybackRing` estándar (`24,000 Hz`, capacidad `9,600` muestras = `400 ms`,
    /// fade-out `120` muestras = `5 ms`).
    #[must_use]
    pub fn new(epoch: AudioEpochController) -> Self {
        let metrics = Arc::new(AudioMetrics::new(
            PLAYBACK_CAPACITY_SAMPLES,
            PLAYBACK_SAMPLE_RATE,
        ));
        Self::with_config(epoch, metrics, PLAYBACK_CAPACITY_SAMPLES, FADE_OUT_SAMPLES)
            .expect("los parámetros por defecto de PlaybackRing son válidos")
    }

    /// Crea un `PlaybackRing` con capacidad y fade configurables compartiendo `metrics`.
    pub fn with_config(
        epoch: AudioEpochController,
        metrics: Arc<AudioMetrics>,
        capacity_samples: usize,
        fade_out_samples: usize,
    ) -> Result<Self, AudioError> {
        if capacity_samples == 0 {
            return Err(AudioError::InvalidConfig(
                "la capacidad de PlaybackRing debe ser > 0".to_owned(),
            ));
        }
        let (producer, consumer) = RingBuffer::new(capacity_samples);
        let (seen_epoch, seen_generation) = epoch.epoch_and_generation();

        Ok(Self {
            producer: PlaybackProducer {
                producer,
                epoch: epoch.clone(),
                metrics: Arc::clone(&metrics),
            },
            consumer: PlaybackConsumer {
                consumer,
                epoch: epoch.clone(),
                metrics: Arc::clone(&metrics),
                fade_len_target: fade_out_samples,
                seen_epoch,
                seen_generation,
                was_playing: false,
                last_sample: 0,
                fade_buf: vec![0i16; fade_out_samples],
                fade_active_len: 0,
                fade_pos: 0,
            },
            epoch,
            metrics,
        })
    }

    /// Divide el ring buffer en extremos independientes `Send` para productor y consumidor RT.
    #[must_use]
    pub fn split(self) -> (PlaybackProducer, PlaybackConsumer) {
        (self.producer, self.consumer)
    }

    /// Encola PCM `s16le` etiquetado con `epoch` ($O(1)$ de rechazo si `epoch != active_epoch`).
    pub fn push_tts_pcm(&mut self, epoch: u32, pcm_s16le: &[u8]) -> Result<usize, AudioError> {
        self.producer.push_tts_pcm(epoch, pcm_s16le)
    }

    /// Encola muestras `i16` etiquetadas con `epoch`.
    pub fn push_tts_i16(&mut self, epoch: u32, samples: &[i16]) -> usize {
        self.producer.push_tts_i16(epoch, samples)
    }

    /// Cambia atómicamente la época activa para disparar fade-out y descarte de la época previa.
    pub fn interrupt_output(&self, new_epoch: u32) -> u32 {
        self.epoch.interrupt_output(new_epoch)
    }

    /// Lee muestras `i16` desde el extremo consumidor.
    pub fn read_i16(&mut self, out: &mut [i16]) -> ReadStats {
        self.consumer.read_i16(out)
    }

    /// Lee muestras `f32` desde el extremo consumidor.
    pub fn read_f32(&mut self, out: &mut [f32]) -> ReadStats {
        self.consumer.read_f32(out)
    }

    /// Lee muestras `s16le` desde el extremo consumidor.
    pub fn read_s16le_into(&mut self, out: &mut [u8]) -> ReadStats {
        self.consumer.read_s16le_into(out)
    }

    /// Milisegundos pendientes en el buffer de salida.
    #[must_use]
    pub fn out_buffer_ms(&self) -> u32 {
        self.metrics.out_buffer_ms()
    }

    /// Muestras pendientes en el buffer de salida.
    #[must_use]
    pub fn out_buffered_samples(&self) -> usize {
        self.metrics.out_buffered_samples()
    }

    /// Nivel RMS actual de salida TTS en dBFS.
    #[must_use]
    pub fn tts_rms_db(&self) -> f64 {
        self.metrics.tts_rms_db()
    }

    /// Métricas compartidas.
    #[must_use]
    pub fn metrics(&self) -> &Arc<AudioMetrics> {
        &self.metrics
    }

    /// Controlador de época compartido.
    #[must_use]
    pub fn epoch_controller(&self) -> &AudioEpochController {
        &self.epoch
    }
}

/// Extremo productor (hilo RT PipeWire) de `CaptureRing` @ `16 kHz` mono `i16`.
#[derive(Debug)]
pub struct CaptureProducer {
    producer: Producer<i16>,
    epoch: AudioEpochController,
    metrics: Arc<AudioMetrics>,
}

impl CaptureProducer {
    /// Escribe muestras `i16` en el ring sin bloqueos ni asignaciones de memoria.
    pub fn push_i16(&mut self, samples: &[i16]) -> usize {
        if samples.is_empty() {
            return 0;
        }
        if self.epoch.is_mic_muted() {
            self.metrics.set_mic_levels(MIN_DB, MIN_DB);
            return 0;
        }

        let (rms_db, peak_db) = pcm_i16_rms_and_peak_db(samples);
        self.metrics.set_mic_levels(rms_db, peak_db);

        let (pushed, remainder) = self.producer.push_partial_slice(samples);
        if !remainder.is_empty() {
            self.metrics.add_capture_overruns(remainder.len() as u64);
        }
        pushed.len()
    }

    /// Ingiere bytes `S16LE` en el callback RT usando un buffer en pila sin asignaciones.
    pub fn push_s16le_rt(&mut self, bytes: &[u8]) -> usize {
        let total_samples = bytes.len() / 2;
        if total_samples == 0 {
            return 0;
        }
        if self.epoch.is_mic_muted() {
            self.metrics.set_mic_levels(MIN_DB, MIN_DB);
            return 0;
        }

        let mut scratch = [0i16; CAPTURE_FRAME_SAMPLES];
        let mut acc = RmsPeakAccumulator::default();
        let mut sample_idx = 0usize;
        let mut total_pushed = 0usize;

        while sample_idx < total_samples {
            let chunk_len = (total_samples - sample_idx).min(scratch.len());
            for (i, dst) in scratch[..chunk_len].iter_mut().enumerate() {
                let b = (sample_idx + i) * 2;
                let sample = i16::from_le_bytes([bytes[b], bytes[b + 1]]);
                *dst = sample;
                acc.push(sample);
            }
            let (pushed, remainder) = self.producer.push_partial_slice(&scratch[..chunk_len]);
            total_pushed += pushed.len();
            if !remainder.is_empty() {
                self.metrics.add_capture_overruns(remainder.len() as u64);
            }
            sample_idx += chunk_len;
        }

        let (rms_db, peak_db) = acc.finish();
        self.metrics.set_mic_levels(rms_db, peak_db);
        total_pushed
    }

    /// Ingiere bytes `F32LE` (fallback defensivo si PipeWire negociase `F32LE`) sin allocs.
    pub fn push_f32le_rt(&mut self, bytes: &[u8]) -> usize {
        let total_samples = bytes.len() / 4;
        if total_samples == 0 {
            return 0;
        }
        if self.epoch.is_mic_muted() {
            self.metrics.set_mic_levels(MIN_DB, MIN_DB);
            return 0;
        }

        let mut scratch = [0i16; CAPTURE_FRAME_SAMPLES];
        let mut acc = RmsPeakAccumulator::default();
        let mut sample_idx = 0usize;
        let mut total_pushed = 0usize;

        while sample_idx < total_samples {
            let chunk_len = (total_samples - sample_idx).min(scratch.len());
            for (i, dst) in scratch[..chunk_len].iter_mut().enumerate() {
                let b = (sample_idx + i) * 4;
                let f = f32::from_le_bytes([bytes[b], bytes[b + 1], bytes[b + 2], bytes[b + 3]]);
                let sample = (f.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
                *dst = sample;
                acc.push(sample);
            }
            let (pushed, remainder) = self.producer.push_partial_slice(&scratch[..chunk_len]);
            total_pushed += pushed.len();
            if !remainder.is_empty() {
                self.metrics.add_capture_overruns(remainder.len() as u64);
            }
            sample_idx += chunk_len;
        }

        let (rms_db, peak_db) = acc.finish();
        self.metrics.set_mic_levels(rms_db, peak_db);
        total_pushed
    }
}

/// Extremo consumidor (hilo/tarea Tokio) de `CaptureRing` que extrae bloques exactos de `512` muestras (`1024` bytes `s16le`).
#[derive(Debug)]
pub struct CaptureConsumer {
    consumer: Consumer<i16>,
}

impl CaptureConsumer {
    /// Número de muestras disponibles actualmente en el ring de captura.
    #[must_use]
    pub fn available_samples(&self) -> usize {
        self.consumer.slots()
    }

    /// Extrae un frame exacto de `512` muestras (`32 ms` @ `16 kHz`) como `Vec<u8>` de `1024` bytes `s16le`.
    pub fn pop_frame_512(&mut self) -> Option<Vec<u8>> {
        if self.consumer.slots() < CAPTURE_FRAME_SAMPLES {
            return None;
        }
        let chunk = self.consumer.read_chunk(CAPTURE_FRAME_SAMPLES).ok()?;
        let mut out = Vec::with_capacity(CAPTURE_FRAME_BYTES);
        {
            let (s1, s2) = chunk.as_slices();
            for &sample in s1.iter().chain(s2.iter()) {
                out.extend_from_slice(&sample.to_le_bytes());
            }
        }
        chunk.commit_all();
        Some(out)
    }

    /// Extrae un frame exacto de `512` muestras `i16` en un arreglo prealojado sin asignaciones.
    pub fn pop_frame_512_into(&mut self, dst: &mut [i16; CAPTURE_FRAME_SAMPLES]) -> bool {
        self.consumer.pop_entire_slice(dst).is_ok()
    }

    /// Extrae un frame exacto de `512` muestras en bytes `s16le` (`1024` bytes) sin asignaciones.
    pub fn pop_frame_bytes_512_into(&mut self, dst: &mut [u8; CAPTURE_FRAME_BYTES]) -> bool {
        if self.consumer.slots() < CAPTURE_FRAME_SAMPLES {
            return false;
        }
        let Ok(chunk) = self.consumer.read_chunk(CAPTURE_FRAME_SAMPLES) else {
            return false;
        };
        {
            let (s1, s2) = chunk.as_slices();
            let mut idx = 0usize;
            for &sample in s1.iter().chain(s2.iter()) {
                let le = sample.to_le_bytes();
                dst[idx] = le[0];
                dst[idx + 1] = le[1];
                idx += 2;
            }
        }
        chunk.commit_all();
        true
    }

    /// Descarta todas las muestras pendientes en el ring de captura y devuelve cuántas se limpiaron.
    pub fn clear(&mut self) -> usize {
        let avail = self.consumer.slots();
        if avail == 0 {
            return 0;
        }
        if let Ok(chunk) = self.consumer.read_chunk(avail) {
            chunk.commit_all();
            avail
        } else {
            0
        }
    }
}

/// Par SPSC lock-free completo de captura de micrófono (`16 kHz` mono `i16` -> frames `512` muestras).
#[derive(Debug)]
pub struct CaptureRing {
    producer: CaptureProducer,
    consumer: CaptureConsumer,
    metrics: Arc<AudioMetrics>,
}

impl CaptureRing {
    /// Crea un `CaptureRing` con capacidad por defecto (`16,384` muestras = `1,024 ms` @ `16 kHz`).
    #[must_use]
    pub fn new(epoch: AudioEpochController) -> Self {
        let metrics = Arc::new(AudioMetrics::new(
            PLAYBACK_CAPACITY_SAMPLES,
            PLAYBACK_SAMPLE_RATE,
        ));
        Self::with_config(epoch, metrics, DEFAULT_CAPTURE_CAPACITY_SAMPLES)
            .expect("los parámetros por defecto de CaptureRing son válidos")
    }

    /// Crea un `CaptureRing` con capacidad personalizada compartiendo `metrics`.
    pub fn with_config(
        epoch: AudioEpochController,
        metrics: Arc<AudioMetrics>,
        capacity_samples: usize,
    ) -> Result<Self, AudioError> {
        if capacity_samples < CAPTURE_FRAME_SAMPLES {
            return Err(AudioError::InvalidConfig(format!(
                "capacity_samples ({capacity_samples}) debe ser >= {CAPTURE_FRAME_SAMPLES}"
            )));
        }
        let (producer, consumer) = RingBuffer::new(capacity_samples);
        Ok(Self {
            producer: CaptureProducer {
                producer,
                epoch,
                metrics: Arc::clone(&metrics),
            },
            consumer: CaptureConsumer { consumer },
            metrics,
        })
    }

    /// Divide el ring buffer en extremos independientes `Send` para RT PipeWire y lector Tokio.
    #[must_use]
    pub fn split(self) -> (CaptureProducer, CaptureConsumer) {
        (self.producer, self.consumer)
    }

    /// Escribe muestras `i16` en el extremo productor.
    pub fn push_i16(&mut self, samples: &[i16]) -> usize {
        self.producer.push_i16(samples)
    }

    /// Escribe bytes `s16le` en el extremo productor.
    pub fn push_s16le_rt(&mut self, bytes: &[u8]) -> usize {
        self.producer.push_s16le_rt(bytes)
    }

    /// Extrae un bloque exacto de `512` muestras (`1024` bytes `s16le`) si hay suficientes.
    pub fn pop_frame_512(&mut self) -> Option<Vec<u8>> {
        self.consumer.pop_frame_512()
    }

    /// Muestras actualmente disponibles en el ring.
    #[must_use]
    pub fn available_samples(&self) -> usize {
        self.consumer.available_samples()
    }

    /// Nivel RMS actual del micrófono en dBFS.
    #[must_use]
    pub fn mic_rms_db(&self) -> f64 {
        self.metrics.mic_rms_db()
    }

    /// Nivel pico actual del micrófono en dBFS.
    #[must_use]
    pub fn mic_peak_db(&self) -> f64 {
        self.metrics.mic_peak_db()
    }

    /// Referencia a métricas compartidas.
    #[must_use]
    pub fn metrics(&self) -> &Arc<AudioMetrics> {
        &self.metrics
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_s16le(samples: &[i16]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn playback_ring_discards_stale_epoch_in_o1_and_bounds_capacity_to_400ms() {
        let epoch_ctrl = AudioEpochController::new(1);
        let bounded_cap = 9_600; // 400 ms @ 24 kHz explícitos
        let metrics = Arc::new(AudioMetrics::new(bounded_cap, PLAYBACK_SAMPLE_RATE));
        let mut ring =
            PlaybackRing::with_config(epoch_ctrl.clone(), metrics, bounded_cap, FADE_OUT_SAMPLES)
                .expect("config válida");

        // Rechazo O(1) de época antigua (0) y futura no activa (2).
        let stale_pcm = encode_s16le(&[1_500i16; 480]);
        assert_eq!(ring.push_tts_pcm(0, &stale_pcm).unwrap(), 0);
        assert_eq!(ring.push_tts_pcm(2, &stale_pcm).unwrap(), 0);
        assert_eq!(ring.out_buffered_samples(), 0);
        assert_eq!(ring.out_buffer_ms(), 0);

        // Longitud de bytes impar debe devolver AudioError::UnalignedPcm.
        assert!(matches!(
            ring.push_tts_pcm(1, &[0x01, 0x02, 0x03]),
            Err(AudioError::UnalignedPcm { byte_len: 3 })
        ));

        // Capacidad máxima acotada a 400 ms @ 24 kHz = 9,600 muestras.
        let oversized = encode_s16le(&vec![4_000i16; bounded_cap + 1_200]);
        let accepted = ring.push_tts_pcm(1, &oversized).unwrap();
        assert_eq!(accepted, bounded_cap);
        assert_eq!(ring.out_buffered_samples(), bounded_cap);
        assert_eq!(ring.out_buffer_ms(), 400);
        assert_eq!(ring.metrics().playback_overruns(), 1_200);

        // Un nuevo push con buffer lleno no sobrepasa 400 ms.
        assert_eq!(ring.push_tts_pcm(1, &stale_pcm).unwrap(), 0);
        assert_eq!(ring.out_buffered_samples(), bounded_cap);
        assert_eq!(ring.metrics().playback_overruns(), 1_680);
    }

    #[test]
    fn playback_ring_accepts_full_5s_clause_without_overrun_and_interrupts_cleanly() {
        let epoch_ctrl = AudioEpochController::new(1);
        let mut ring = PlaybackRing::new(epoch_ctrl.clone());
        let five_seconds = vec![2_500i16; 120_000]; // 5 s @ 24 kHz
        let pcm = encode_s16le(&five_seconds);

        let accepted = ring.push_tts_pcm(1, &pcm).unwrap();
        assert_eq!(accepted, 120_000);
        assert_eq!(ring.metrics().playback_overruns(), 0);
        assert_eq!(ring.out_buffer_ms(), 5_000);

        // Barge-in descarta el remanente y aplica fade-out lineal de 120 muestras.
        let mut head = [0i16; 240];
        ring.read_i16(&mut head);
        epoch_ctrl.interrupt_output(2);
        let mut tail = [0i16; 480];
        let stats = ring.read_i16(&mut tail);
        assert_eq!(stats.fade_samples, FADE_OUT_SAMPLES);
        assert_eq!(stats.discarded_stale_samples, 120_000 - 240);
    }

    #[test]
    fn playback_ring_applies_exact_120_sample_linear_fade_out_on_interrupt_and_discards_rest() {
        let epoch_ctrl = AudioEpochController::new(1);
        let mut ring = PlaybackRing::new(epoch_ctrl);

        // Empuja 2,400 muestras constantes (100 ms @ 24 kHz) en epoch = 1.
        let amplitude: i16 = 12_000;
        let pcm_epoch_1 = encode_s16le(&[amplitude; 2_400]);
        assert_eq!(ring.push_tts_pcm(1, &pcm_epoch_1).unwrap(), 2_400);
        assert_eq!(ring.out_buffer_ms(), 100);

        // Reproduce un bloque inicial de 240 muestras (10 ms) para verificar continuidad previa al corte.
        let mut pre = [0i16; 240];
        let pre_stats = ring.read_i16(&mut pre);
        assert_eq!(pre_stats.played_samples, 240);
        assert!(pre.iter().all(|&s| s == amplitude));
        assert_eq!(ring.out_buffered_samples(), 2_160);

        // Interrumpe a epoch = 2 y también inyecta audio nuevo de epoch = 2 justo después.
        assert_eq!(ring.interrupt_output(2), 1);
        let new_epoch_val: i16 = -5_000;
        let pcm_epoch_2 = encode_s16le(&[new_epoch_val; 120]);
        assert_eq!(ring.push_tts_pcm(2, &pcm_epoch_2).unwrap(), 120);

        // Lee 240 muestras en el siguiente quantum:
        // - [0..120]: fade-out lineal exacto de 12,000 -> 0 sin salto abrupto respecto a `pre[239]`.
        // - [120..240]: muestras intactas de epoch = 2 (-5,000), tras descartar las 2,040 sobrantes de epoch 1.
        let mut out = [0i16; 240];
        let stats = ring.read_i16(&mut out);
        assert_eq!(stats.fade_samples, FADE_OUT_SAMPLES);
        assert_eq!(stats.discarded_stale_samples, 2_160);
        assert_eq!(stats.played_samples, 120);
        assert_eq!(ring.out_buffered_samples(), 0);
        assert_eq!(ring.out_buffer_ms(), 0);

        // Continuidad exacta en el borde del corte: out[0] == amplitude (sin salto vs pre[239]).
        assert_eq!(out[0], amplitude);
        // Al terminar las 120 muestras (5 ms), el último sample del fade es exactamente 0.
        assert_eq!(out[FADE_OUT_SAMPLES - 1], 0);

        // Verifica monotonicidad estricta lineal y ausencia de saltos bruscos entre muestras adyacentes.
        for i in 1..FADE_OUT_SAMPLES {
            let expected = ((f32::from(amplitude))
                * ((FADE_OUT_SAMPLES - 1 - i) as f32 / (FADE_OUT_SAMPLES - 1) as f32))
                .round() as i16;
            assert_eq!(out[i], expected, "muestra fade[{i}] esperada {expected}");
            assert!(out[i] <= out[i - 1]);
            let delta = (i32::from(out[i - 1]) - i32::from(out[i])).abs();
            assert!(delta <= 105, "salto demasiado grande en fade[{i}]: {delta}");
        }

        // Tras las 120 muestras de fade, arrancan limpiamente las muestras de epoch = 2.
        assert!(out[FADE_OUT_SAMPLES..].iter().all(|&s| s == new_epoch_val));
    }

    #[test]
    fn playback_ring_fades_across_small_reads_and_after_empty_ring_tail() {
        let epoch_ctrl = AudioEpochController::new(1);
        let mut ring = PlaybackRing::new(epoch_ctrl);

        // Caso A: se reproducen 240 muestras y el ring queda vacío justo antes de interrumpir.
        let pcm = encode_s16le(&[10_000i16; 240]);
        assert_eq!(ring.push_tts_pcm(1, &pcm).unwrap(), 240);
        let mut first = [0i16; 240];
        ring.read_i16(&mut first);
        assert_eq!(ring.out_buffered_samples(), 0);

        // Al interrumpir con ring vacío pero último sample emitido = 10,000, debe aplicar fade de 120 muestras.
        ring.interrupt_output(2);
        let mut chunk_a = [0i16; 60];
        let mut chunk_b = [0i16; 60];
        let mut chunk_c = [0i16; 60];

        let s_a = ring.read_i16(&mut chunk_a);
        let s_b = ring.read_i16(&mut chunk_b);
        let s_c = ring.read_i16(&mut chunk_c);

        assert_eq!(s_a.fade_samples, 60);
        assert_eq!(s_b.fade_samples, 60);
        assert_eq!(s_c.fade_samples, 0);
        assert_eq!(s_c.silence_samples, 60);

        assert_eq!(chunk_a[0], 10_000);
        assert!(chunk_a[59] > chunk_b[0]);
        assert_eq!(chunk_b[59], 0);
        assert!(chunk_c.iter().all(|&s| s == 0));
    }

    #[test]
    fn playback_ring_f32_conversion_and_rms_metric() {
        let epoch_ctrl = AudioEpochController::new(1);
        let mut ring = PlaybackRing::new(epoch_ctrl);

        // Silencio -> -120 dBFS
        let mut f32_buf = [0.0f32; 240];
        ring.read_f32(&mut f32_buf);
        assert!((ring.tts_rms_db() - MIN_DB).abs() < 1e-6);

        // Media escala constante (16384 = 0.5 full-scale -> -6.0206 dBFS)
        let pcm = encode_s16le(&[16_384i16; 240]);
        ring.push_tts_pcm(1, &pcm).unwrap();
        let stats = ring.read_f32(&mut f32_buf);
        assert_eq!(stats.played_samples, 240);
        assert!((f32_buf[0] - 0.5).abs() < 1e-6);
        assert!((ring.tts_rms_db() - (-6.020_599_913_279_624)).abs() < 1e-4);
    }

    #[test]
    fn capture_ring_extracts_exact_512_sample_frames_and_computes_levels() {
        let epoch_ctrl = AudioEpochController::new(0);
        let mut capture = CaptureRing::new(epoch_ctrl.clone());

        // Empujar menos de 512 muestras no libera ningún frame.
        let part1: Vec<i16> = (0..300).map(|i| ((i % 100) as i16) * 50).collect();
        assert_eq!(capture.push_i16(&part1), 300);
        assert!(capture.pop_frame_512().is_none());
        assert_eq!(capture.available_samples(), 300);

        // Empujar 300 muestras más completa el primer frame de 512 y deja 88 muestras.
        let part2: Vec<i16> = (300..600).map(|i| ((i % 100) as i16) * 50).collect();
        assert_eq!(capture.push_i16(&part2), 300);
        let frame1 = capture
            .pop_frame_512()
            .expect("debe emitir primer frame exacto de 512 muestras");
        assert_eq!(frame1.len(), CAPTURE_FRAME_BYTES);
        assert_eq!(frame1.len(), 1024);
        assert_eq!(capture.available_samples(), 88);
        assert!(capture.pop_frame_512().is_none());

        // Verificar contenido exacto s16le de las primeras 512 muestras.
        for (idx, chunk) in frame1.as_chunks::<2>().0.iter().enumerate() {
            let decoded = i16::from_le_bytes(*chunk);
            let expected = ((idx % 100) as i16) * 50;
            assert_eq!(decoded, expected);
        }

        // Ingesta RT s16le con señal sinusoidal ~full-scale para verificar mic_rms_db / mic_peak_db.
        let sine: Vec<i16> = (0..424)
            .map(|n| {
                let phase = 2.0 * std::f64::consts::PI * 1000.0 * (n as f64) / 16_000.0;
                (phase.sin() * 16_384.0).round() as i16
            })
            .collect();
        let sine_bytes = encode_s16le(&sine);
        assert_eq!(capture.push_s16le_rt(&sine_bytes), 424);

        let rms_db = capture.mic_rms_db();
        let peak_db = capture.mic_peak_db();
        // Senoide de amplitud 0.5: peak ≈ -6.02 dBFS, rms ≈ -9.03 dBFS.
        assert!((peak_db - (-6.0206)).abs() < 0.05, "peak_db={peak_db}");
        assert!((rms_db - (-9.0309)).abs() < 0.15, "rms_db={rms_db}");

        // Segundo frame exacto de 1024 bytes disponible (88 + 424 = 512).
        let frame2 = capture.pop_frame_512().unwrap();
        assert_eq!(frame2.len(), 1024);
        assert_eq!(capture.available_samples(), 0);

        // Mute de micrófono descarta entrada y lleva niveles a -120.0 dBFS.
        epoch_ctrl.set_mic_muted(true);
        assert_eq!(capture.push_i16(&[12_000i16; 512]), 0);
        assert!(capture.pop_frame_512().is_none());
        assert!((capture.mic_rms_db() - MIN_DB).abs() < 1e-6);
        assert!((capture.mic_peak_db() - MIN_DB).abs() < 1e-6);
    }

    #[test]
    fn lock_free_spsc_concurrent_threads_stress() {
        let epoch_ctrl = AudioEpochController::new(1);
        let playback = PlaybackRing::new(epoch_ctrl.clone());
        let metrics = Arc::clone(playback.metrics());
        let (mut prod, mut cons) = playback.split();

        let prod_epoch = epoch_ctrl.clone();
        let writer = std::thread::spawn(move || {
            let payload = encode_s16le(&[8_000i16; 240]);
            for iter in 0..40 {
                if iter == 20 {
                    prod_epoch.interrupt_output(2);
                }
                let ep = prod_epoch.active_epoch();
                let _ = prod.push_tts_pcm(ep, &payload).unwrap();
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        });

        let reader = std::thread::spawn(move || {
            let mut buf = [0i16; 240];
            for _ in 0..60 {
                let _ = cons.read_i16(&mut buf);
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        });

        writer.join().unwrap();
        reader.join().unwrap();
        assert!(metrics.out_buffer_ms() <= 400);
        assert_eq!(epoch_ctrl.active_epoch(), 2);
    }

    #[test]
    fn playback_ring_partial_tail_aba_same_epoch_and_speaker_mute() {
        let epoch_ctrl = AudioEpochController::new(5);
        let mut ring = PlaybackRing::new(epoch_ctrl.clone());

        // Solo 40 muestras en cola (< 120): fade-out debe completar las 120 muestras sin saltos.
        let pcm = encode_s16le(&[9_000i16; 40]);
        assert_eq!(ring.push_tts_pcm(5, &pcm).unwrap(), 40);

        // Prueba anti-ABA: interrupción conservando el mismo número de época (5 -> 5).
        ring.interrupt_output(5);
        let mut fade_out = [0i16; 160];
        let stats = ring.read_i16(&mut fade_out);
        assert_eq!(stats.fade_samples, 120);
        assert_eq!(stats.discarded_stale_samples, 40);
        assert_eq!(stats.silence_samples, 40);
        assert_eq!(fade_out[0], 9_000);
        assert_eq!(fade_out[119], 0);
        assert!(fade_out[120..].iter().all(|&s| s == 0));

        // Speaker mute drena la cola manteniendo silencio y -120 dBFS.
        let pcm_s16le_test = encode_s16le(&[12_000i16; 240]);
        assert_eq!(ring.push_tts_pcm(5, &pcm_s16le_test).unwrap(), 240);
        epoch_ctrl.set_speaker_muted(true);
        let mut out_bytes = vec![0xAAu8; 480];
        let mute_stats = ring.read_s16le_into(&mut out_bytes);
        assert_eq!(mute_stats.played_samples, 240);
        assert!(out_bytes.iter().all(|&b| b == 0));
        assert_eq!(ring.out_buffered_samples(), 0);
        assert!((ring.tts_rms_db() - MIN_DB).abs() < 1e-6);
    }

    #[test]
    fn capture_ring_overrun_f32le_and_zero_alloc_pop() {
        let epoch_ctrl = AudioEpochController::new(0);
        let metrics = Arc::new(AudioMetrics::new(
            PLAYBACK_CAPACITY_SAMPLES,
            PLAYBACK_SAMPLE_RATE,
        ));
        let ring = CaptureRing::with_config(epoch_ctrl, Arc::clone(&metrics), 512).unwrap();
        let (mut prod, mut cons) = ring.split();

        // F32LE de amplitud 0.5 -> ~16384 en i16, y overrun controlado más allá de 512 muestras.
        let mut f32_bytes = Vec::with_capacity(600 * 4);
        for _ in 0..600 {
            f32_bytes.extend_from_slice(&0.5f32.to_le_bytes());
        }
        assert_eq!(prod.push_f32le_rt(&f32_bytes), 512);
        assert_eq!(metrics.capture_overruns(), 88);

        let mut dst = [0u8; CAPTURE_FRAME_BYTES];
        assert!(cons.pop_frame_bytes_512_into(&mut dst));
        assert!(!cons.pop_frame_bytes_512_into(&mut dst));

        for chunk in dst.as_chunks::<2>().0 {
            let s = i16::from_le_bytes(*chunk);
            assert!((i32::from(s) - 16_384).abs() <= 1);
        }

        // Verificar clear() tras nueva escritura parcial.
        assert_eq!(prod.push_i16(&[100i16; 100]), 100);
        assert_eq!(cons.clear(), 100);
        assert_eq!(cons.available_samples(), 0);
    }
}
