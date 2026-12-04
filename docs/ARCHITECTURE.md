# Arquitectura Maestra del Proyecto Milixita (`ARCHITECTURE.md`)

**Estado:** Arquitectura de Fase 0 consolidada con mediciones reales de F0.2 y F0.3 ([`docs/BENCHMARKS.md`](BENCHMARKS.md)).  
**Ámbito:** Asistente conversacional local por voz en **español puro**, con identidad vocal constante ("Maple" adaptada al español), memoria multicapa persistente, orquestación multiagente no bloqueante en tiempo de ejecución e interfaz de escritorio Linux en Rust.

---

## 0. Línea Base de Hardware, Entorno Verificado y Presupuesto de VRAM

### 0.1 Entorno de ejecución verificado
Valores inspeccionados directamente en la máquina objetivo:

| Componente | Especificación verificada | Implicación arquitectónica |
|---|---|---|
| **SO / Sesión gráfica** | CachyOS Linux, Wayland (`WAYLAND_DISPLAY=wayland-1`, `XDG_CURRENT_DESKTOP=Hyprland`) | UI debe ser nativa Wayland/Vulkan para evitar fallos EGL/DMA-BUF de XWayland o WebKitGTK en NVIDIA. |
| **CPU** | AMD Ryzen 7 5700X3D (8 núcleos / 16 hilos, 96 MiB L3) | Soportar carga de expertos MoE offloaded en RAM, Silero VAD, `paraphrase-multilingual-MiniLM-L12-v2` y SQLite/FTS5/vec sin bloquear el bucle `asyncio`. |
| **RAM** | 64 GiB DDR4 (`64,199 MiB` totales) | Amplio margen para expertos MoE híbridos (`llama-server`), caches de referencias TTS y worker pool. |
| **GPU** | NVIDIA GeForce RTX 4070 Ti SUPER (`16,376 MiB` VRAM, driver `620.85.02`, CUDA `13.5`) | **Recurso cuello de botella crítico.** Exige presupuesto estricto compartido entre `llama-server`, STT y TTS. |
| **Audio / PipeWire** | PipeWire `1.6.12`, `/usr/lib/pipewire-0.3/libpipewire-module-echo-cancel.so`, `/usr/lib/spa-0.2/aec/libspa-aec-webrtc.so` | AEC por módulo SPA WebRTC; `aec.method` está obsoleto en esta versión y debe usarse `library.name = aec/libspa-aec-webrtc`. |
| **Hardware audio** | Fifine USB (`alsa_input.usb-MV-SILICON_fifine_Microphone_20190808-00.mono-fallback`, `alsa_output.usb-MV-SILICON_fifine_Microphone_20190808-00.analog-stereo`) + `filter-chain` usuario (`eq_input`/`eq_output`) | El AEC debe tomar la referencia limpia sin distorsión de fase variable del ecualizador del usuario. |
| **Runtime Python** | Python `3.12.13` (`.venv`), SQLite `3.53.1` (`ENABLE_FTS5`, `THREADSAFE=1`, `enable_load_extension=True`) | `FTS5` + `sqlite-vec` operan nativamente en el mismo archivo SQLite WAL sin servidor externo. |
| **Toolchain Rust** | `rustc 1.98.1`, `cargo 1.98.1`, `libpipewire-0.3`, `wayland-client`, `vulkan` disponibles vía `pkg-config` | Compilación nativa de cliente de escritorio + cliente PipeWire directo en Fase 6. |
| **Modelos locales en caché y binarios** | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (`enc_dim=2048`, `sample_rate=24000`), `faster-whisper-large-v3-turbo` / `large-v3` / `medium` / `small`, `paraphrase-multilingual-MiniLM-L12-v2` (`458 MiB` en `blobs/`), `/mnt/Datos/llama-qwen4/build/bin/llama-server` (`1.1.1-dev`, build `366`), `Qwen4-35B-A3B-UD-Q4_K_XL.gguf` (`~33.76 GiB`) | `/usr/bin/llama-server` (`1.0.0-dev`) falla cargando `qwen4`; es obligatorio usar el binario `1.1.1-dev`. TTS `base` usa referencia de audio (sin prompt instruct). |

### 0.2 Política de presupuesto de VRAM (`16,376 MiB` totales)

El presupuesto se diseña con aislamiento estricto de memoria GPU. Ningún componente auxiliar (VAD, embeddings de memoria, similitud de hablante post-arranque, SQLite) se coloca en VRAM.

| Consumidor | Ubicación | Presupuesto / Medición real (F0.2 + F0.3) | Estado |
|---|---|---|---|
| **Compositor Wayland (Hyprland) + escritorio + driver CUDA** | VRAM | Baseline medido: `861 – 1,249 MiB` | Medido (F0.2 / F0.3) |
| **LLM (`llama-server` Perfil E: `--cpu-moe --moe-cache-mib 4096 --reasoning off -c 16384 -ctk q8_0 -ctv q8_0`)** | VRAM (atención, KV cache, caché MoE `4096 MiB`) + RAM (expertos fríos `~24.11 GiB` RSS / `+1,327 MiB` netos `free -m`) | Delta pico aislado: `+7,681 MiB` (`8,544 MiB` totales con escritorio) · `55.3–58.0 tok/s` · TTFT `1,400 ms` (T1) / `418 ms` (T2) | Medido (F0.2) |
| **STT (`faster-whisper-large-v3-turbo`, `cuda`, `int8_float16`)** | VRAM | Delta pico aislado: `+1,287 MiB` (`2,536 MiB` con escritorio) · latencia media `147.58 ms` (`p95 = 152.18 ms`, 25.9× más rápido que CPU) | Medido (F0.3) |
| **TTS (`Qwen3-TTS-12Hz-1.7B-Base`, `bfloat16`, `sdpa`)** | VRAM | Delta pico aislado: `+5,826 MiB` (`+4,381 MiB` tras carga; `7,004 MiB` con escritorio) | Medido (F0.3) |
| **VAD (`silero-vad==6.3` ONNX) + Embeddings (`MiniLM-L12-v2`) + FTS5/vec** | CPU + RAM | `0 MiB` VRAM · `+46.5 MiB` (VAD) + `+413.2 MiB` (MiniLM) · VAD `0.20 ms` p95 · MiniLM `11.45 ms` media | Medido (F0.3) |
| **Coexistencia simultánea real (LLM E + STT GPU + TTS + MiniLM + VAD)** | VRAM + RAM | **`14,792 MiB` VRAM usados / `1,181 MiB` libres** (`< 15,000 MiB`); **`15.43 GiB` RAM / `62.7 GiB` totales**, `0` swap thrashing | Medido (F0.3) |

**Modos operativos calibrados por medición real (no confundir con Perfiles LLM A–E de F0.2):**
1. **Modo Residente Completo (viabilidad técnica verificada en turno corto; NO apto para fluidez conversacional hasta bajar TTS a `RTF < 0.5` en Fase 3):** LLM Perfil E (`--moe-cache-mib 4096 --reasoning off`) + STT `large-v3-turbo` GPU + `Qwen3-TTS-1.7B-Base` GPU. Ocupa `14,792 MiB` VRAM tras turno corto (`1,181 MiB` libres totales), margen estrecho si crece el KV cache hacia `16k` o el allocator de PyTorch.
2. **Modo Margen Ampliado (+`~2 GiB` VRAM libre sin cambiar modelos):** LLM Perfil B (`--moe-cache-mib 2048 --reasoning off`: `6,554 MiB` pico LLM, `~37.7 tok/s`) + STT GPU + TTS GPU. Libera `~2 GiB` VRAM adicionales para KV cache largo y aplicaciones gráficas.
3. **Modo Degradación de Emergencia:** Evaluar `faster-whisper-medium` (`int8_float16`) en GPU o `faster-whisper-large-v3-turbo` en CPU (`3.82 s` en 8 hilos, solo como último recurso ya que degrada fluidez conversacional y compite con `--cpu-moe`). Además, en Fase 2/7 debe probarse `-t 6` frente a `-t 8` en `llama-server` para dejar 2 núcleos físicos libres a MiniLM/VAD/asyncio (`MiniLM` subió de `11.45 ms` aislado a `49.36 ms` bajo contención en coexistencia).

---

## 1. Pipeline de Voz en Tiempo Real y Máquina de Estados

### 1.1 Integración exacta con PipeWire (`1.6.12`) y WebRTC AEC

#### Descubrimientos críticos de compatibilidad en este sistema
1. La inspección binaria de `/usr/lib/pipewire-0.3/libpipewire-module-echo-cancel.so` confirma que `aec.method` fue removido (`"aec.method is not supported anymore use library.name"`). Debe configurarse **`library.name = aec/libspa-aec-webrtc`**.
2. La inspección de `/usr/lib/spa-0.2/aec/libspa-aec-webrtc.so` confirma que está enlazado contra `libwebrtc-audio-processing-1.so.3` y únicamente expone seis argumentos válidos en `aec.args`:
   - `webrtc.high_pass_filter`
   - `webrtc.noise_suppression`
   - `webrtc.voice_detection`
   - `webrtc.transient_suppression`
   - `webrtc.mobile_mode`
   - `webrtc.gain_control`
   *(Claves heredadas de WebRTC 0.3 como `webrtc.extended_filter` o `webrtc.delay_agnostic` no existen en esta biblioteca y no deben incluirse).*
3. El usuario ya mantiene un `filter-chain` activo en `/home/juang/.config/pipewire/pipewire.conf.d/eq.conf` (`eq_input` -> `eq_output` -> `alsa_output.usb-MV-SILICON_fifine_Microphone_20190808-00.analog-stereo`) con filtros bicuadráticos IIR variables en caliente. Si la referencia del AEC se tomara antes de un ecualizador cuya fase y ganancia cambian en tiempo real, la función de transferencia cambia y degrada la cancelación de eco.

#### Topología recomendada en PipeWire

```text
[Fifine Mic Mono (48 kHz)] ──► [capture: milixita_aec_capture] ──┐
                                                                 ├──► [SPA WebRTC AEC (10 ms / 480f)] ──► [source: milixita_aec_source] ──► [Milixita Backend/UI]
[Milixita TTS Output] ──────► [sink: milixita_aec_sink] ─────────┼──► [playback: milixita_aec_playback] ─► [Fifine Analog Stereo DAC]
                                                                 ▲
                                              (Referencia limpia pre-DAC sin pasar por eq_input)
```

Configuración declarativa para `~/.config/pipewire/pipewire.conf.d/50-milixita-aec.conf` (modo dedicado `monitor.mode = false` por defecto, con variante `monitor.mode = true` documentada para altavoces externos con audio de escritorio simultáneo):

```conf
# ~/.config/pipewire/pipewire.conf.d/50-milixita-aec.conf
context.modules = [
  { name = libpipewire-module-echo-cancel
    args = {
      library.name     = "aec/libspa-aec-webrtc"
      node.latency     = "480/48000"
      audio.rate       = 48000
      buffer.max_size  = 40
      buffer.play_delay = "480/48000"
      monitor.mode     = false
      aec.args = "webrtc.high_pass_filter=true webrtc.noise_suppression=true webrtc.voice_detection=false webrtc.transient_suppression=true webrtc.mobile_mode=false webrtc.gain_control=false"

      capture.props = {
        node.name        = "milixita_aec_capture"
        node.description = "Milixita AEC Capture (Fifine)"
        target.object    = "alsa_input.usb-MV-SILICON_fifine_Microphone_20190808-00.mono-fallback"
        audio.channels   = 1
        audio.position   = [ MONO ]
        node.passive     = true
      }
      source.props = {
        node.name        = "milixita_aec_source"
        node.description = "Milixita Micrófono Limpio (AEC)"
        media.class      = "Audio/Source"
        audio.channels   = 1
        audio.position   = [ MONO ]
      }
      sink.props = {
        node.name        = "milixita_aec_sink"
        node.description = "Milixita Salida Voz (Referencia AEC)"
        media.class      = "Audio/Sink"
        audio.channels   = 2
        audio.position   = [ FL FR ]
      }
      playback.props = {
        node.name        = "milixita_aec_playback"
        node.description = "Milixita AEC Playback (Fifine)"
        target.object    = "alsa_output.usb-MV-SILICON_fifine_Microphone_20190808-00.analog-stereo"
        audio.channels   = 2
        audio.position   = [ FL FR ]
        node.passive     = true
      }
    }
  }
]
```

**Justificación de cada parámetro clave:**
- `webrtc.gain_control = false`: el AGC destruye la relación energética necesaria para que el VAD distinga un susurro del usuario de ruido de fondo y distorsiona el piso de ruido estimado.
- `webrtc.voice_detection = false`: evita que el filtro de PipeWire corte o atenúe sílabas iniciales débiles antes de que nuestro Silero VAD aplique su propia histéresis con *pre-roll*.
- `node.latency = "480/48000"`: 10 ms exactos, coincidente con la trama interna nativa de `webrtc::AudioProcessing` (`10 ms`).
- **Variante de altavoces con audio externo (`monitor.mode = true`)**: si el usuario reproduce música/videos por `eq_input` en altavoces abiertos mientras habla con Milixita, se activa la variante `monitor.mode = true` capturando del monitor de `alsa_output.usb-MV-SILICON_fifine_Microphone_20190808-00.analog-stereo` (que ya contiene la mezcla post-EQ de sistema + Milixita). *Trade-off:* los cambios de volumen del sistema o preset EQ obligan al filtro adaptativo a reconverger (~250–400 ms).

#### Protección multicapa anti-autodisparo (Defense-in-Depth)
Ningún AEC de software cancela el 100 % de eco no lineal cuando hay saturación de altavoz o latencia USB variable. Se combinan tres capas:
1. **Capa 1 — WebRTC AEC en PipeWire (`48 kHz`)**: elimina el componente lineal del eco de Milixita antes de entregar PCM al backend/UI.
2. **Capa 2 — Doble umbral VAD + Guardia de Fuga Acústica (`EchoLeakageGuard`)**:
   - Ventana de análisis VAD: **Silero VAD** en bloques de `512` muestras @ `16 kHz` (`32 ms`).
   - En `IDLE` / `LISTENING`:
     - Inicio de voz: `p_speech >= 0.50` durante `3` frames consecutivos (`96 ms`).
     - Fin de voz (*hangover*): `p_speech < 0.35` continuo durante `550 ms` (extendido a `850 ms` si la duración acumulada es `< 1.5 s` para no cortar pausas naturales al pensar en español; límite máximo de turno `30 s`).
   - En `SPEAKING` (protección estricta contra autodisparo):
     - En **modo altavoz (`speaker_profile`)**: se exige `p_speech >= 0.78` durante `5` frames consecutivos (`160 ms`) **Y** que el RMS de entrada en `milixita_aec_source` supere el umbral dinámico `max(noise_floor_rms * 2.5, tts_out_rms_window * residual_echo_ratio * 1.8)`, donde `residual_echo_ratio` (por defecto `0.15`) se calibra adaptativamente cuando hay TTS activo sin voz humana. Si el usuario habla con energía claramente alta (`p_speech >= 0.88` y SNR > `12 dB`), se reduce la confirmación a `3` frames (`96 ms`).
     - En **modo audífonos (`headset_profile`)** (ej. auriculares conectados al jack del Fifine): la fuga acústica es prácticamente nula; se permite bajar el umbral de barge-in a `p_speech >= 0.58` durante `3` frames (`96 ms`) para interrumpir incluso hablando suave.
3. **Capa 3 — Holdoff de cola acústica (`EchoTailHoldoff`)**: al pasar de `SPEAKING` o `INTERRUPTED` a `IDLE`/`LISTENING`, durante `180 ms` se mantiene el umbral elevado de `SPEAKING` antes de restaurar el umbral normal de `IDLE` (salvo que la transición a `LISTENING` venga de un barge-in activo, en cuyo caso se conserva el *pre-roll* del usuario).

---

### 1.2 Máquina de estados determinista y protocolo de Barge-in (`< 120 ms`)

#### Estados obligatorios e invariantes
Estados exactos de `VoiceState`:
- `IDLE`: esperando inicio de voz o comando UI/PTT.
- `LISTENING`: acumulando PCM de habla del usuario (`pre_roll` de `320 ms` = `10` frames + habla activa).
- `TRANSCRIBING`: ejecutando STT (`faster-whisper` en español) sobre el segmento sellado.
- `THINKING`: ejecutando detección de intención, recuperación de memoria, `ContextBudgetGuard` y stream SSE inicial de `llama-server` hasta disponer de la primera cláusula sintetizable.
- `SPEAKING`: sintetizando cláusulas TTS en cola y reproduciendo PCM `24 kHz` mientras se mantiene escucha activa con `EchoLeakageGuard`.
- `INTERRUPTED`: estado transicional atómico (`< 20 ms`) donde se incrementa `epoch`, se cancelan tareas pendientes, se vacía el ring buffer y se decide paso a `LISTENING` (si interrupción por voz) o `IDLE` (si interrupción por UI/mute/escape).

**Invariante de concurrencia (`turn_id` y `epoch` monotónicos):**
- `epoch: uint32` se incrementa atómicamente (`epoch += 1`) en **toda** interrupción, aborto manual, cambio de dispositivo o reset.
- `turn_id: uint32` se incrementa atómicamente al entrar en `LISTENING` para un turno nuevo.
- Todo trabajo asíncrono (`stt_task`, `llm_sse_task`, `tts_task`, envío de tramas binarias `TTS_PCM_OUT` y drenaje en el hilo RT de audio) porta su tupla `(turn_id, epoch)`.
- Cualquier callback, token SSE, tensor o trama PCM cuyo `epoch != fsm.current_epoch` se descarta en $O(1)$ sin efectos secundarios.

#### Diagrama de transiciones

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> LISTENING : "VAD speech_start (3f>=0.50) / PTT press"
    LISTENING --> IDLE : "Silencio < 250ms / cancel / mute"
    LISTENING --> TRANSCRIBING : "VAD hangover (550-850ms) / PTT release / max 30s"
    TRANSCRIBING --> IDLE : "Texto vacío / ruido / filtro alucinación"
    TRANSCRIBING --> INTERRUPTED : "Barge-in manual / abort"
    TRANSCRIBING --> THINKING : "Texto final ES válido"
    THINKING --> SPEAKING : "Primera cláusula TTS lista + PCM emitido"
    THINKING --> IDLE : "Solo acción silenciosa / error recuperable"
    THINKING --> INTERRUPTED : "Barge-in voz / stop UI"
    SPEAKING --> IDLE : "Cola TTS vacía + playback_drained(epoch)"
    SPEAKING --> INTERRUPTED : "VAD barge-in confirmado / UI stop_speaking"
    INTERRUPTED --> LISTENING : "Origen=voz (preserva pre-roll audio)"
    INTERRUPTED --> IDLE : "Origen=UI stop / mute / timeout"
```

#### Tabla formal de transiciones críticas

| Estado origen | Evento | Guarda | Acción atómica | Estado destino |
|---|---|---|---|---|
| `IDLE` | `vad_speech_start` / `ptt_press` | `!mic_muted` | `turn_id += 1`; copiar `pre_roll` (320 ms) al buffer de turno | `LISTENING` |
| `LISTENING` | `vad_speech_end` / `ptt_release` | `speech_ms >= 250` | Sellar `AudioTurnBuffer(turn_id, epoch)`; emitir `stt_job` | `TRANSCRIBING` |
| `LISTENING` | `vad_speech_end` | `speech_ms < 250` | Descartar buffer corto; sin escritura en memoria | `IDLE` |
| `TRANSCRIBING` | `stt_completed` | `valid_spanish_text` | Lanzar `StyleIntentDetector` + `HybridRetriever` + stream SSE LLM | `THINKING` |
| `TRANSCRIBING` | `stt_completed` | vacío / alucinación | Emitir notificación descartada si aplica | `IDLE` |
| `THINKING` | `first_tts_audio_ready` | `job.epoch == current_epoch` | Iniciar streaming `TTS_PCM_OUT` con `(turn_id, epoch)` | `SPEAKING` |
| `THINKING` | `barge_in` / `stop` | cualquier | `epoch += 1`; `cancel_event.set()`; cerrar socket HTTP SSE | `INTERRUPTED` |
| `SPEAKING` | `barge_in_confirmed` | VAD barge-in o UI `stop` | `epoch += 1`; flush ring buffer con fade 5 ms; cerrar SSE + vaciar cola TTS | `INTERRUPTED` |
| `SPEAKING` | `playback_drained` | `ev.epoch == current_epoch` y cola TTS vacía | Persistir turno asistente en SQLite; evaluar `ContextBudgetGuard` | `IDLE` |
| `INTERRUPTED` | `drain_complete` | `trigger == 'voice'` y `!mic_muted` | Conservar los últimos `320 ms` del audio causante de interrupción | `LISTENING` |
| `INTERRUPTED` | `drain_complete` | `trigger != 'voice'` o `mic_muted` | Limpiar buffers de entrada/salida | `IDLE` |

#### Presupuesto temporal determinista de Barge-in (`< 120 ms`)

El objetivo `< 120 ms` mide la **latencia de cancelación post-confirmación** desde el instante $t_0$ en que se confirma el barge-in (por ventana VAD o botón UI) hasta que cesa el sonido en la salida física y el pipeline está limpio aceptando la nueva entrada en `LISTENING` *(nota: la confirmación previa en VAD añade `96 ms` en `headset_profile` o `160 ms` en `speaker_profile` desde el primer fonema; y en `TRANSCRIBING` la interrupción actual del diagrama solo es manual/botón)*:

1. **$t = 0\text{ ms}$ — Detección y disparo atómico**:
   - Si el corte lo dispara UI Rust (botón `Detener`, tecla `Esc`, PTT o detector de energía local) o backend VAD: `epoch` se incrementa atómicamente.
2. **$t \le 8\text{ ms}$ — Silenciamiento físico del audio de salida**:
   - El hilo de reproducción (en `milixita-audio` Rust o callback Python PortAudio/PipeWire) detecta `active_epoch != expected_epoch` en su variable atómica `AtomicU32` (sin mutexes).
   - Aplica un **fade-out lineal de `5 ms` (`120` muestras @ `24 kHz`)** sobre la señal restante en curso para eliminar chasquidos en el DAC Fifine, y ejecuta inmediatamente `ring_buffer.clear()`.
   - Latencia residual del grafo PipeWire (`10 ms` quantum) + buffer USB DAC Fifine (`~10–15 ms`): el audio cesa acústicamente en **`20 – 35 ms`**.
3. **$t \le 12\text{ ms}$ — Cancelación en cascada de backend (`asyncio`)**:
   - Se activa `turn_cancel_event.set()`.
   - **Cancelación inmediata del stream HTTP SSE de `llama-server`**: la tarea de lectura SSE invoca `await sse_response.aclose()` y `llm_task.cancel()`. Cerrar el descriptor TCP provoca que `llama-server` aborte el slot de decodificación al detectar `socket write/poll` cerrado en la siguiente iteración de token sin esperar al resto de la generación.
   - **Vaciado de cola TTS**: `tts_text_queue` y `tts_pcm_queue` se vacían en $O(1)$ (`while not q.empty(): q.get_nowait()`). El worker `Qwen3-TTS` verifica `abort_epoch.load() != job_epoch` entre cláusulas y en los hooks de generación. **Limitación medida en F0.3:** `qwen-tts==0.1.1` no expone streaming nativo chunk-a-chunk en `generate_voice_clone` (`RTF = 1.73–1.84`, `6.77 s` para `3.68 s` de audio en cláusula corta). Por tanto, el silenciamiento físico del audio ya emitido en `ring_buffer` ocurre en `20–35 ms` (`< 120 ms`), pero si una llamada bloqueante `generate_voice_clone` en GPU ya fue lanzada para una cláusula, su cómputo residual puede tardar hasta terminar o debe aislarse/interrumpirse en Fase 3 mediante un motor streaming o fork con cancelación por paso de decodificador.
4. **$t \le 35\text{ – }50\text{ ms}$ (típico) / $< 120\text{ ms}$ (cota dura de arquitectura)** — Transición `INTERRUPTED -> LISTENING` con los frames de voz de la interrupción preservados para transcripción íntegra.

---

### 1.3 Chunking progresivo de texto en español (`SpanishClauseChunker`)

El stream de tokens de `llama-server` llega por fragmentos sub-palabra en UTF-8. El *chunker* convierte ese flujo en unidades prosódicamente naturales para `Qwen3-TTS` sin fragmentar abreviaturas, decimales ni enumeraciones.

#### Reglas formales de segmentación
1. **Sanitización y normalización previa al TTS (solo para la copia hablada, conservando intacto el texto enviado a la UI y guardado en SQLite):**
   - Eliminar marcadores Markdown que el TTS leería literalmente o deformaría: `**`, `__`, `` ` ``, encabezados `### `, viñetas iniciales `- ` / `* `.
   - Reemplazar URLs largas (`https://...`) por `"un enlace"` o el dominio base; reemplazar rutas técnicas con muchas barras por nombre legible si aparecen en habla.
   - Extraer prefijo de estilo `[[STYLE:<id>]]` si aparece al inicio del stream (ver Sección 3.2).
2. **Lista blanca de NO-CORTE (Lookback `>= 10` caracteres + Lookahead `4` caracteres):**
   - **Abreviaturas españolas protegidas** (case-insensitive al evaluar fin en `.`):
     `sr.`, `sra.`, `srta.`, `dr.`, `dra.`, `prof.`, `ing.`, `lic.`, `arq.`, `ud.`, `uds.`, `vd.`, `vds.`, `etc.`, `ej.`, `p. ej.`, `aprox.`, `máx.`, `mín.`, `núm.`, `pág.`, `págs.`, `cap.`, `vol.`, `art.`, `tel.`, `av.`, `d.`, `dña.`, `sto.`, `sta.`, `fr.`, `ee. uu.`, `s. a.`, `s. l.`, e iniciales aisladas de persona (`\b[A-ZÁÉÍÓÚÑ]\.`).
   - **Decimales, miles, versiones e IPs:** nunca cortar en `.` si el carácter previo es dígito y el siguiente (una vez llegado en el stream) es dígito (`\d\.\d`, ej. `3.14`, `1.250`, `192.168.0.1`, `v1.0.2`). Por esto, tras un `.` precedido de dígito se retiene la decisión hasta leer `1` token/carácter adicional o cierre de stream.
   - **Enumeraciones:** no cortar tras `\b\d{1,3}\.` o `\b[a-zA-Z]\.` al principio de línea o precedido por salto de línea/dos espacios (`1. Primero...`, `2. Segundo...`). Se emite junto con su elemento (`"1. Primero revisamos..."`).
   - **Puntos suspensivos y signos dobles:** al llegar `.` seguido de `.`, esperar hasta confirmar `...` y el espacio/letra siguiente; no cortar en `..` intermedio.
   - **Signos de apertura españoles (`¿`, `¡`)**: si el buffer actual contiene un `¿` o `¡` sin su pareja de cierre `?` / `!`, bloquear cortes en `,` hasta alcanzar `?`/`!` o el tope de seguridad (`240` caracteres).
3. **Política dual de longitud (Latencia vs Prosodia):**
   - **Primer chunk (`chunk_index == 0`, optimizado para TTFA):**
     - Cortar en frontera fuerte (`.`, `?`, `!`, `\n`) si `len(clean) >= 16` caracteres.
     - Cortar en frontera media (`;`, `:`, `—`, `,`) solo si `len(clean) >= 34` caracteres, el balance `¿`/`¡` está cerrado y el texto previo no es un marcador discursivo corto (`"Bueno,"`, `"Claro,"`, `"Sí,"`, `"Mira,"`, `"Oye,"`).
   - **Chunks siguientes (`chunk_index > 0`, optimizado para naturalidad):**
     - Ventana objetivo: **`45` a `180` caracteres**.
     - Entre `45` y `180`: cortar en frontera fuerte (`.`, `?`, `!`, `\n`) o en `;` / `:` si `len >= 75`.
     - Entre `180` y `220`: aceptar también coma `,` o conjunción larga para liberar al TTS sin generar latencia de oración excesiva.
     - Tope duro `240` caracteres: corte en último espacio válido antes de `240` para no exceder límites cómodos de síntesis por segmento.

---

## 2. Protocolo de Comunicación Backend Python 3.12 ↔ UI Rust

### 2.1 Topología de transporte y seguridad local

Se utiliza **FastAPI + Uvicorn (`asyncio`)** escuchando exclusivamente en loopback (`127.0.0.1:<puerto>`, por defecto `8765`), autenticado mediante un **token efímero de sesión de 256 bits** (`MILIXITA_SESSION_TOKEN`) generado al arranque del supervisor/backend y pasado a la UI por entorno o archivo `0600` en `$XDG_RUNTIME_DIR/milixita/session.token`.

**Decisión de canales:** **Doble WebSocket dedicado + REST auxiliar** en el mismo servidor HTTP:
1. `ws://127.0.0.1:8765/ws/v1/audio` — **Solo tramas binarias PCM** (`MLX1`).
2. `ws://127.0.0.1:8765/ws/v1/control` — **Solo tramas JSON tipadas** (FSM, STT, LLM, estilo, memoria, agentes, privacidad).
3. `http://127.0.0.1:8765/api/v1/*` — Endpoints REST puntuales para `/health`, diagnóstico y exportación/importación masiva de memoria JSON.

*Por qué 2 WebSockets en vez de multiplexar binario+JSON en uno solo:* evita el bloqueo *head-of-line* a nivel de mensaje de aplicación cuando el usuario consulta o exporta decenas de registros de memoria o resúmenes extensos en JSON mientras fluyen paquetes PCM de `32 ms` / `40 ms` en paralelo.

### 2.2 Especificación exacta de trama binaria (`/ws/v1/audio`)

Toda trama binaria comienza con una **cabecera fija de 24 bytes (little-endian)** seguida del payload PCM crudo:

```text
Offset  Tamaño  Campo          Tipo     Descripción
0       4       magic          [u8; 4]  Constante ASCII "MLX1" (0x4D, 0x4C, 0x58, 0x31)
4       1       stream_type    u8       0x01=MIC_PCM_IN, 0x02=TTS_PCM_OUT, 0x03=EARCON_OUT
5       1       sample_format  u8       0x01=PCM_S16LE, 0x02=PCM_F32LE
6       1       channels       u8       1 (mono)
7       1       flags          u8       bit0=END_OF_STREAM, bit1=LOCAL_VAD_SPEECH, bit2=FIRST_CHUNK
8       4       epoch          u32      Epoch monotónico activo (para descarte O(1))
12      4       turn_id        u32      Identificador del turno conversacional
16      4       seq            u32      Número de secuencia incremental por stream
20      4       sample_rate    u32      16000 (MIC_PCM_IN) o 24000 (TTS_PCM_OUT)
24      N       pcm_payload    [u8]     Muestras PCM (múltiplo exacto de 2 o 4 bytes según formato)
```

**Tamaños de trama estándar, struct y backpressure:**
- Empaquetado exacto en Python: `struct.Struct("<4sBBBBIIII")` (`24` bytes exactos little-endian).
- **Entrada (`MIC_PCM_IN`)**: `16,000 Hz`, `s16le`, `mono`, **`512` muestras = `32 ms` (`1024` bytes de payload + `24` bytes de cabecera = `1048` bytes/frame)**. Alinea 1:1 con Silero VAD sin re-segmentación extra.
- **Salida (`TTS_PCM_OUT`)**: `24,000 Hz` (tasa nativa de `Qwen3-TTS-12Hz-1.7B-Base`), `s16le`, `mono`, paquetes de `960` muestras = `40 ms` (`1920` bytes payload + `24` bytes cabecera).
- **Política de backpressure en `/ws/v1/audio`**: si la cola de envío de `MIC_PCM_IN` en UI supera `10` frames (`320 ms`) por congestión anormal, se descartan los frames intermedios más antiguos y se emite `system.health` warn; en salida `TTS_PCM_OUT`, el ring buffer de UI mantiene como máximo `400 ms` en cola local y reporta flujo por `audio.levels`.

### 2.3 Contrato de tramas JSON tipadas (`/ws/v1/control`)

Todas las tramas JSON comparten el *envelope* v1:

```json
{
  "v": 1,
  "type": "fsm.state_changed",
  "msg_id": "0193a8f2-7c10-7a2e-9c12-112233445566",
  "ts_ms": 1796399000123,
  "epoch": 4,
  "turn_id": 12,
  "payload": {}
}
```

#### Catálogo completo Backend → UI

| `type` | Payload exacto | Frecuencia / Uso |
|---|---|---|
| `session.hello_ack` | `{"session_id": str, "audio_mode": "backend_owns"\|"ui_owns", "voice_identity": str, "vocal_style": VocalStyleId, "fsm_state": VoiceState, "privacy": PrivacyState, "vram_profile": str}` | Respuesta inicial al conectar |
| `fsm.state_changed` | `{"from_state": VoiceState, "to_state": VoiceState, "reason": str, "transition_ms": float}` | Cada transición de la FSM |
| `audio.levels` | `{"mic_rms_db": float, "mic_peak_db": float, "tts_rms_db": float, "vad_prob": float, "aec_active": bool, "out_buffer_ms": int}` | Throttled a `25 Hz` (cada 40 ms); droppable si hay congestión |
| `stt.transcript` | `{"is_final": bool, "text": str, "language": "es", "confidence": float, "duration_ms": int, "no_speech_prob": float}` | Parciales (si aplica) y final del turno |
| `llm.token` | `{"delta": str, "chunk_index": int, "is_done": bool, "finish_reason": str\|null, "ttft_ms": float\|null, "tok_per_sec": float\|null}` | Stream de texto al visor conversacional |
| `tts.chunk_meta` | `{"chunk_index": int, "text_spoken": str, "vocal_style": VocalStyleId, "style_source": "default"\|"intent"\|"llm_tag"\|"ui", "gain_db": float, "sample_rate": 24000}` | Metadatos por cláusula sintetizada |
| `tts.cancel_output` | `{"target_epoch": int, "target_turn_id": int, "reason": "barge_in"\|"user_stop"\|"mute"\|"error"}` | Orden dura de drenar ring buffer en UI |
| `voice.style_changed` | `{"voice_identity": str, "previous_style": VocalStyleId, "new_style": VocalStyleId, "trigger": "ui_manual"\|"natural_intent"\|"llm_implicit"\|"session_restore", "confidence": float, "matched_phrase": str\|null}` | Confirmación de estilo en caliente |
| `memory.list_result` | `{"request_id": str, "items": [MemoryFactDTO], "summaries": [SummaryDTO], "total": int, "has_more": bool}` | Resultado de consulta / visor de memoria |
| `memory.mutated` | `{"action": "inserted"\|"superseded"\|"updated"\|"deleted", "fact": MemoryFactDTO\|null, "fact_id": int, "superseded_fact_id": int\|null}` | Refresco reactivo del visor en UI |
| `agent.task_update` | `{"task_id": str, "agent_role": str, "title": str, "status": "queued"\|"running"\|"completed"\|"failed"\|"cancelled", "progress_pct": int, "step_es": str, "summary_es": str\|null, "created_at_ms": int, "updated_at_ms": int, "estimated_cost_units": float}` | Estado en tiempo real de tareas background |
| `privacy.state` | `{"mic_muted": bool, "speaker_muted": bool, "ptt_mode": bool, "headset_profile": bool, "memory_capture_paused": bool, "incognito_session": bool, "aec_node_active": bool}` | Confirmación de estado de privacidad |
| `system.health` | `{"llama_server_ok": bool, "stt_ok": bool, "tts_ok": bool, "vram_used_mib": int\|null, "vram_total_mib": int, "ram_used_mib": int, "context_usage_ratio": float}` | Heartbeat cada `5 s` o bajo alerta |
| `system.error` | `{"code": str, "severity": "warn"\|"error"\|"fatal", "message_es": str, "recoverable": bool}` | Errores tipados en español |

#### Catálogo completo UI → Backend

| `type` | Payload exacto | Efecto en el backend |
|---|---|---|
| `session.hello` | `{"client_name": str, "client_version": str, "audio_mode": "backend_owns"\|"ui_owns", "preferred_in_rate": 16000, "preferred_out_rate": 24000}` | Negocia quién posee captura/reproducción PipeWire |
| `voice.barge_in` | `{"reason": "ui_stop"\|"local_vad"\|"hotkey", "preserve_listening": bool}` | Incrementa `epoch`, cancela SSE/TTS y transiciona a `INTERRUPTED` |
| `voice.set_style` | `{"style_id": VocalStyleId, "persist_default": bool}` | Cambia `vocal_style` en caliente (y opcionalmente en SQLite `voice_profile`) |
| `voice.ptt_action` | `{"action": "press"\|"release"}` | Control Push-to-Talk |
| `chat.send_text` | `{"text": str, "speak_response": bool}` | Inyecta turno escrito en español al mismo pipeline |
| `privacy.set` | `{"mic_muted": bool\|null, "speaker_muted": bool\|null, "ptt_mode": bool\|null, "headset_profile": bool\|null, "memory_capture_paused": bool\|null, "incognito_session": bool\|null}` | Mutación atómica de controles de privacidad/audio (solo aplica campos no nulos) |
| `memory.query` | `{"request_id": str, "query": str\|null, "category": str\|null, "include_superseded": bool, "include_deleted": bool, "limit": int, "offset": int}` | Ejecuta búsqueda híbrida o listado paginado para el visor |
| `memory.upsert_fact` | `{"request_id": str, "fact_key": str, "category": FactCategory, "content": str, "confidence": float}` | Crea o reemplaza (`superseded_by`) un hecho manual con embedding CPU |
| `memory.correct_fact` | `{"request_id": str, "fact_id": int, "new_content": str, "new_category": FactCategory\|null}` | Versiona hecho anterior (`valid_until`, `superseded_by`) e inserta corrección |
| `memory.delete_fact` | `{"request_id": str, "fact_id": int, "hard_purge_index": true}` | Soft-delete en `facts` + borrado físico en `facts_vec` y `facts_fts` |
| `memory.forget_topic` | `{"request_id": str, "topic_query": str}` | Busca hechos por tema y los marca eliminados tras confirmación UI |
| `agent.query_tasks` | `{"include_finished": bool, "limit": int}` | Devuelve snapshot de `TaskRegistry` / `delegation_log` |
| `agent.cancel_task` | `{"task_id": str}` | Cancela tarea background en curso y registra estado `cancelled` |

#### Definición espejo exacta de contratos (Python Pydantic v2 y Rust `serde`)

```python
# src/milixita/server/ws_protocol.py (extracto contractual completo de tipos base)
from enum import StrEnum
from typing import Literal, Optional
from pydantic import BaseModel, Field

class VoiceState(StrEnum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"

class VocalStyleId(StrEnum):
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
    IDENTIDAD = "identidad"
    PREFERENCIA = "preferencia"
    RELACION = "relacion"
    TRABAJO_PROYECTO = "trabajo_proyecto"
    RUTINA_HORARIO = "rutina_horario"
    SALUD_CONTEXTO = "salud_contexto"
    INSTRUCCION_PERMANENTE = "instruccion_permanente"
    OTRO = "otro"

class MemoryFactDTO(BaseModel):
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
```

```rust
// ui/crates/milixita-proto/src/lib.rs (espejo estricto de tipos y cabecera binaria)
use serde::{Deserialize, Serialize};

pub const AUDIO_MAGIC: [u8; 4] = *b"MLX1";
pub const AUDIO_HEADER_LEN: usize = 24;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioStreamType {
    MicPcmIn = 0x01,
    TtsPcmOut = 0x02,
    EarconOut = 0x03,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum VoiceState {
    Idle,
    Listening,
    Transcribing,
    Thinking,
    Speaking,
    Interrupted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocalStyleId {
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
```

---

## 3. Arquitectura de Identidad Vocal Constante ("Maple" en Español Puro) + 10 Estilos

### 3.1 Separación explícita `voice_identity` vs `vocal_style`

- **`voice_identity` (`maple_es_v1`)**: parámetro **inmutable entre sesiones** almacenado en la tabla `voice_profile`. Define *quién* habla: su timbre laríngeo, formantes y perfil espectral medio capturados en un **embedding ancla de `2048` dimensiones** (`speaker_encoder_config.enc_dim = 2048` @ `24 kHz` en `Qwen3-TTS-12Hz-1.7B-Base`) calculado sobre el clip ancla maestro (`docs/samples/ref_maple_es.wav`, `6.75 s` @ `24 kHz` en Fase 0; ampliable/reemplazable en Fase 3 si el usuario aporta otra referencia limpia).
- **`vocal_style` (10 estilos mutables en caliente)**: define *cómo* habla en un instante dado dentro de la misma identidad:

| # | `style_id` | Caracterización prosódica objetivo | Parámetros objetivo de estilo (a calibrar por motor Fase 3) | Post-DSP / Ganancia |
|---|---|---|---|---|
| 1 | `normal` | Conversacional claro, ritmo natural español | `temp=0.70, top_p=0.90, speed=1.00` | `0.0 dB` (referencia) |
| 2 | `calida_cercana` | Afectuosa, amable, inflexión acogedora | `temp=0.78, top_p=0.92, speed=0.97` | `-0.5 dB`, suave calidez `250 Hz +1.5 dB` |
| 3 | `sensual` | Cadencia lenta, grave sutil, pausas íntimas | `temp=0.75, top_p=0.88, speed=0.90` | `-2.5 dB`, shelf cálido + aire suave |
| 4 | `susurro` | Baja energía, timbre aspirado/cercano al oído | `temp=0.68, top_p=0.85, speed=0.92` | `-9.5 dB`, HPF `180 Hz`, presencia `+2.5 dB @ 4.5 kHz`, limitador `-14 dBFS` |
| 5 | `seria` | Firme, contenida, poca varianza de F0 | `temp=0.55, top_p=0.82, speed=0.98` | `0.0 dB`, sin realce de agudos |
| 6 | `profesional` | Articulación precisa, ritmo ordenado | `temp=0.58, top_p=0.85, speed=1.02` | `0.0 dB`, claridad `3 kHz +1.0 dB` |
| 7 | `alegre` | Entusiasta, entonación dinámica y viva | `temp=0.85, top_p=0.94, speed=1.05` | `+0.5 dB` (limitado `-1.5 dBFS`) |
| 8 | `tranquila` | Pausada, respiración calma, baja tensión | `temp=0.65, top_p=0.88, speed=0.91` | `-1.5 dB`, pausas `+120 ms` entre cláusulas |
| 9 | `preocupacion` | Empática, cautelosa, entonación atenta | `temp=0.72, top_p=0.88, speed=0.95` | `-1.0 dB` |
| 10 | `explicativa_didactica` | Clara, énfasis en conectores, pausas pedagógicas | `temp=0.62, top_p=0.88, speed=0.96` | `0.0 dB`, pausa extra `+150 ms` tras `:` y `.` |

### 3.2 Realidad técnica zero-shot y estrategia de Banco de Referencias Multi-Estilo

**Limitación verificada de `Qwen3-TTS-12Hz-1.7B-Base`:**
En `/home/juang/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-1.7B-Base/snapshots/*/config.json`, el modelo está declarado como `"tts_model_type": "base"` con `"speaker_encoder_config": {"enc_dim": 2048, "sample_rate": 24000}`. Este modelo **no implementa control de estilo por texto (*instruct*)**: la expresividad generada replica casi exclusivamente el estilo prosódico, ritmo e intención presentes en el `ref_audio` (más su transcripción `ref_text`) pasados al prompt vocal.

**Comparativa técnica de motores:**
- **`Qwen3-TTS-1.7B-Base` (validado en F0.3)**: soporta español multilingüe (`ASR = 1.0000`, similitud de hablante `0.95–0.96` en `2048-d`) y está disponible localmente. **Hallazgo crítico medido en F0.3:** en `qwen-tts==0.1.1` (`bfloat16` + `sdpa`, sin `flash-attn` ni CUDA Graphs) presenta `RTF = 1.73–1.84` (más lento que tiempo real; `6.77 s` para `3.68 s` de audio) y carece de streaming de audio nativo, además de no generar susurro glótico real desde una referencia modal (`voiced_frac = 0.694`) y degradarse si la referencia se distorsiona con ruido/HPF sintético.
- **`Qwen3-TTS-VoiceDesign` / `CustomVoice`**: `VoiceDesign` permite describir estilos por texto ("voz femenina susurrada en español"), pero **inventa un timbre distinto en cada descripción**, rompiendo `voice_identity` (útil como paso *offline* intermedio para producir un clip susurrado real convertido luego a la identidad de Maple). `CustomVoice` usa locutores cerrados preentrenados, no a Maple.
- **`CosyVoice2-0.5B` y optimización en Fase 3**: dado el `RTF = 1.73–1.84` medido en `qwen-tts==0.1.1`, en Fase 3 es obligatorio evaluar aceleración (`Qwen3-TTS-0.6B-Base`, `flash-attn`, `torch.compile` / `faster-qwen3-tts`) o comparar `CosyVoice2-0.5B` (que admite *zero-shot + instruct* y streaming) detrás del contrato `TTSEngine` para lograr `RTF < 0.5` y `TTFA < 500 ms`.
- **`ResembleAI/chatterbox` (descartado en F0.3):** conflicto irresoluble de `transformers` en el mismo `.venv` Python 3.12 (`qwen-tts==0.1.1` exige `4.57.3`, `chatterbox-tts` exige `4.46.3` o `5.2.0`), caché local incompleta y menor calidad en español reportada.

**Construcción y validación matemática del `StyleRefBank` (`scripts/build_voice_bank.py`):**
1. **Generación de clips candidatos (proceso offline de preparación único):**
   - Partiendo de `docs/samples/ref_maple_es.wav` (voz femenina en español claro sin ruido, `6.75 s` @ `24 kHz` validados en F0.3), se obtienen `10` referencias de estilo (`6–12 s`, `24 kHz`, mono, normalizadas a `-20 LUFS` excepto `susurro`) usando conversión de timbre preservadora de prosodia (ej. locución prosódica en español convertida al timbre ancla mediante pipeline VC/clonación offline + revisión auditiva en `docs/samples/`).
2. **Gate obligatorio de similitud de identidad (`SpeakerIdentityGate`):**
   - Cada clip candidato $r_s$ se proyecta con el `speaker_encoder` (`2048-d`, normalizado L2) obteniendo $\mathbf{e}_s$, y se compara con el ancla $\mathbf{e}_{\text{anchor}}$:
     $$\text{sim}(s) = \mathbf{e}_s \cdot \mathbf{e}_{\text{anchor}}$$
   - **Regla de aceptación:**
     - Estilos modales (`normal`, `calida_cercana`, `seria`, `profesional`, `alegre`, `tranquila`, `preocupacion`, `explicativa_didactica`, `sensual`): exigir $\text{sim}(s) \ge 0.82$ (en F0.3, `normal = 0.9586` y `sensual = 0.9511` respecto al ancla sintética `ref_maple_es.wav` medidos con el propio `speaker_encoder` 2048-d de Qwen3-TTS; `sensual` validado solo con post-DSP, pendiente clip nativamente sensual y validación con encoder independiente).
     - Caso especial **`susurro`**: el habla susurrada carece de armónicos periódicos de F0. En F0.3 se verificó empíricamente que: (a) usar referencia modal no produce susurro real (`voiced_frac = 0.694`), y (b) aplicar DSP sintético sobre el audio de referencia (`sim = 0.8613`, que superaba `0.74`) aun así rompió la alineación ICL (`regurgitación` de `ref_text`). Por tanto, en Fase 3 el clip de referencia de `susurro` debe obtenerse mediante grabación/síntesis **nativamente susurrada** convertida a la identidad de Maple (calibrando un nuevo umbral real sobre clip nativo + mezcla `0.70/0.30` o fallback DSP `HPF 180 Hz`, presencia `4.5 kHz`, `-9.5 dB`, limitador `-14 dBFS`). *(Nota: en `qwen-tts==0.1.1`, `speed` de la tabla de estilos no es parámetro directo de `generate_voice_clone` y requiere post-procesado o motor alternativo en Fase 3).*
3. **Cero latencia al cambiar de estilo en tiempo real:**
   - Al arrancar el servicio TTS, se precomputan y mantienen en memoria los `10` pares `(speaker_embedding_2048, ref_audio_codes, ref_text)` (`< 15 MiB` totales). Cambiar entre cualquiera de los 10 estilos cuesta **`0 ms` de recarga** y se aplica inmediatamente al siguiente chunk del `SpanishClauseChunker`.

### 3.3 Detector de intención de cambio de estilo en lenguaje natural (`StyleIntentDetector`)

Debe responder de inmediato a frases como *"háblame más sensualmente"*, *"susúrrame"*, *"ponte más seria"*, *"explícamelo de forma didáctica"*, *"vuelve a hablar normal"* sin romper el flujo ni cambiar la identidad.

**Arquitectura híbrida en dos etapas (latencia total añadida `< 2 ms`):**
1. **Etapa 1 — Detector léxico-gramatical determinista Pre-LLM (`< 1 ms`, en Python tras STT):**
   - Analiza la transcripción final antes de invocar el LLM usando dos componentes:
     - **Detección de marco de petición de estilo** (reduce falsos positivos como *"esa película estuvo muy seria"*): verifica presencia de verbos/locuciones directivas hacia la asistente (`háblame`, `habla`, `dime`, `ponte`, `cambia a`, `en tono`, `con voz`, `modo`, `más`, `menos`, `deja de`, `vuelve a`, `como antes`, o imperativos directos enclíticos `susúrrame`, `explícame`, `tranquilízate`).
     - **Manejo de negación y reversión**: *"no me hables así"*, *"no seas tan seria"*, *"deja de susurrar"*, *"vuelve a tu tono normal"* revierte a `normal` o al estilo previo (`previous_style`).
     - **Diccionario ponderado de lexemas españoles por estilo**:
       - `susurro`: `susurra`, `susúrrame`, `en voz baja`, `bajito`, `al oído`, `casi sin voz`.
       - `sensual`: `sensual`, `sensualmente`, `seductora`, `coqueta`, `íntima`.
       - `calida_cercana`: `cálida`, `cercana`, `cariñosa`, `tierna`, `amigable`, `dulce`.
       - `seria`: `seria`, `seriamente`, `firme`, `sin bromas`, `directa`.
       - `profesional`: `profesional`, `formal`, `ejecutiva`, `técnica`, `neutra formal`.
       - `alegre`: `alegre`, `animada`, `entusiasta`, `contenta`, `con energía`.
       - `tranquila`: `tranquila`, `calmada`, `con calma`, `relajada`, `suave`, `pausada`.
       - `preocupacion`: `preocupada`, `empática`, `con cuidado`.
       - `explicativa_didactica`: `didáctica`, `explicativa`, `como profe`, `paso a paso`, `despacio para entender`.
       - `normal`: `normal`, `natural`, `como siempre`, `tono base`.
   - Si `confidence >= 0.85`: cambia `fsm.vocal_style` **antes** del primer chunk TTS, emite `voice.style_changed` a la UI, e inyecta en el prompt de sistema del turno:
     `[Directiva de estilo: adopta el estilo '<style_id>' en tu redacción y ritmo. Mantén la misma identidad Milixita; no menciones cambios de modelo ni etiquetas internas.]`
2. **Etapa 2 — Señalización implícita desde el LLM (`[[STYLE:<id>]]`, `0 ms` extra):**
   - Si no hubo orden explícita pero el contexto emocional lo amerita (*"mi perro está muy enfermo"*, *"hay alguien durmiendo a mi lado, no hagas ruido"*), el *system prompt* permite al LLM emitir opcionalmente como primer token lógico `[[STYLE:<style_id>]] `.
   - `SpanishClauseChunker` retiene únicamente los primeros `<= 36` caracteres si el primer carácter recibido es `[` (suficiente para cubrir la etiqueta más larga `[[STYLE:explicativa_didactica]] ` de `32` caracteres), hasta confirmar el cierre `]]` o salto de línea `\n`. En cuanto confirma `[[STYLE:...]]`, actualiza el estilo de voz en caliente y **descarta la etiqueta antes de enviarla a la UI y al TTS**. Si el primer carácter no es `[`, emite tokens en streaming sin ninguna retención.

---

## 4. Memoria Persistente Multicapa desde Día Cero

### 4.1 Esquema SQLite completo (WAL + FTS5 + `sqlite-vec`)

Toda conexión SQLite ejecuta obligatoriamente al abrirse:

```sql
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 5000;
PRAGMA temp_store = MEMORY;
PRAGMA cache_size = -32768;
```

Y carga la extensión `sqlite-vec` vía `conn.enable_load_extension(True)` -> `sqlite_vec.load(conn)` -> `conn.enable_load_extension(False)`.

```sql
-- src/milixita/memory/schema.sql

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    started_at INTEGER NOT NULL,
    ended_at INTEGER,
    title TEXT,
    active_voice_identity TEXT NOT NULL,
    active_vocal_style TEXT NOT NULL,
    incognito INTEGER NOT NULL DEFAULT 0 CHECK (incognito IN (0, 1)),
    summary_status TEXT NOT NULL DEFAULT 'open'
        CHECK (summary_status IN ('open', 'consolidated', 'archived')),
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL,
    turn_id_runtime INTEGER NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    content_normalized TEXT NOT NULL,
    vocal_style TEXT,
    stt_confidence REAL,
    audio_duration_ms INTEGER,
    token_count_est INTEGER NOT NULL,
    is_consolidated INTEGER NOT NULL DEFAULT 0 CHECK (is_consolidated IN (0, 1)),
    created_at INTEGER NOT NULL,
    UNIQUE (session_id, turn_index)
);

CREATE INDEX IF NOT EXISTS idx_turns_session_unconsolidated
    ON turns(session_id, is_consolidated, turn_index);

CREATE TABLE IF NOT EXISTS summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    level TEXT NOT NULL CHECK (level IN ('rolling_window', 'session_final', 'periodic_digest')),
    start_turn_index INTEGER NOT NULL,
    end_turn_index INTEGER NOT NULL,
    summary_text TEXT NOT NULL,
    summary_normalized TEXT NOT NULL,
    token_count_est INTEGER NOT NULL,
    superseded_by INTEGER REFERENCES summaries(id) ON DELETE SET NULL,
    created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_summaries_active
    ON summaries(session_id, level, created_at)
    WHERE superseded_by IS NULL;

CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_key TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN (
        'identidad', 'preferencia', 'relacion', 'trabajo_proyecto',
        'rutina_horario', 'salud_contexto', 'instruccion_permanente', 'otro'
    )),
    subject TEXT NOT NULL DEFAULT 'usuario',
    content TEXT NOT NULL,
    content_normalized TEXT NOT NULL,
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    source_session_id TEXT REFERENCES sessions(id) ON DELETE SET NULL,
    source_turn_id INTEGER REFERENCES turns(id) ON DELETE SET NULL,
    valid_from INTEGER NOT NULL,
    valid_until INTEGER,
    superseded_by INTEGER REFERENCES facts(id) ON DELETE SET NULL,
    is_deleted INTEGER NOT NULL DEFAULT 0 CHECK (is_deleted IN (0, 1)),
    access_count INTEGER NOT NULL DEFAULT 0,
    last_accessed_at INTEGER,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_facts_active
    ON facts(category, fact_key, updated_at DESC)
    WHERE is_deleted = 0 AND superseded_by IS NULL AND valid_until IS NULL;

CREATE INDEX IF NOT EXISTS idx_facts_key
    ON facts(fact_key, valid_from DESC);

CREATE TABLE IF NOT EXISTS voice_profile (
    identity_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT 'es',
    anchor_wav_path TEXT NOT NULL,
    anchor_embedding_blob BLOB NOT NULL, -- 2048 float32 = 8192 bytes
    default_style TEXT NOT NULL,
    current_style TEXT NOT NULL,
    style_bank_json TEXT NOT NULL,
    min_similarity_threshold REAL NOT NULL DEFAULT 0.82,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS delegation_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT UNIQUE NOT NULL,
    session_id TEXT REFERENCES sessions(id) ON DELETE SET NULL,
    origin_turn_id INTEGER REFERENCES turns(id) ON DELETE SET NULL,
    agent_role TEXT NOT NULL,
    model_target TEXT NOT NULL,
    title TEXT NOT NULL,
    input_payload_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
    progress_pct INTEGER NOT NULL DEFAULT 0 CHECK (progress_pct >= 0 AND progress_pct <= 100),
    result_summary_es TEXT,
    error_message TEXT,
    estimated_cost_units REAL NOT NULL DEFAULT 0.0,
    actual_tokens_in INTEGER NOT NULL DEFAULT 0,
    actual_tokens_out INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    started_at INTEGER,
    finished_at INTEGER
);

CREATE INDEX IF NOT EXISTS idx_delegation_status_created
    ON delegation_log(status, created_at DESC);

-- Tablas FTS5 en español (unicode61 + plegado de diacríticos)
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
    content_normalized,
    category,
    fact_key,
    content='facts',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS trg_facts_ai AFTER INSERT ON facts
WHEN new.is_deleted = 0
BEGIN
    INSERT INTO facts_fts(rowid, content_normalized, category, fact_key)
    VALUES (new.id, new.content_normalized, new.category, new.fact_key);
END;

CREATE TRIGGER IF NOT EXISTS trg_facts_ad AFTER DELETE ON facts
WHEN old.is_deleted = 0
BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, content_normalized, category, fact_key)
    VALUES ('delete', old.id, old.content_normalized, old.category, old.fact_key);
END;

CREATE TRIGGER IF NOT EXISTS trg_facts_au AFTER UPDATE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, content_normalized, category, fact_key)
    SELECT 'delete', old.id, old.content_normalized, old.category, old.fact_key
    WHERE old.is_deleted = 0;
    INSERT INTO facts_fts(rowid, content_normalized, category, fact_key)
    SELECT new.id, new.content_normalized, new.category, new.fact_key
    WHERE new.is_deleted = 0;
END;

CREATE VIRTUAL TABLE IF NOT EXISTS summaries_fts USING fts5(
    summary_normalized,
    content='summaries',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS trg_summaries_ai AFTER INSERT ON summaries BEGIN
    INSERT INTO summaries_fts(rowid, summary_normalized)
    VALUES (new.id, new.summary_normalized);
END;

CREATE TRIGGER IF NOT EXISTS trg_summaries_ad AFTER DELETE ON summaries BEGIN
    INSERT INTO summaries_fts(summaries_fts, rowid, summary_normalized)
    VALUES ('delete', old.id, old.summary_normalized);
END;

CREATE TRIGGER IF NOT EXISTS trg_summaries_au AFTER UPDATE ON summaries BEGIN
    INSERT INTO summaries_fts(summaries_fts, rowid, summary_normalized)
    VALUES ('delete', old.id, old.summary_normalized);
    INSERT INTO summaries_fts(rowid, summary_normalized)
    VALUES (new.id, new.summary_normalized);
END;

CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
    content_normalized,
    content='turns',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS trg_turns_ai AFTER INSERT ON turns BEGIN
    INSERT INTO turns_fts(rowid, content_normalized)
    VALUES (new.id, new.content_normalized);
END;

CREATE TRIGGER IF NOT EXISTS trg_turns_ad AFTER DELETE ON turns BEGIN
    INSERT INTO turns_fts(turns_fts, rowid, content_normalized)
    VALUES ('delete', old.id, old.content_normalized);
END;

CREATE TRIGGER IF NOT EXISTS trg_turns_au AFTER UPDATE ON turns BEGIN
    INSERT INTO turns_fts(turns_fts, rowid, content_normalized)
    VALUES ('delete', old.id, old.content_normalized);
    INSERT INTO turns_fts(rowid, content_normalized)
    VALUES (new.id, new.content_normalized);
END;

-- Tablas vectoriales sqlite-vec (384 dims, paraphrase-multilingual-MiniLM-L12-v2 en CPU)
CREATE VIRTUAL TABLE IF NOT EXISTS facts_vec USING vec0(
    fact_id INTEGER PRIMARY KEY,
    embedding float[384] distance_metric=cosine
);

CREATE VIRTUAL TABLE IF NOT EXISTS summaries_vec USING vec0(
    summary_id INTEGER PRIMARY KEY,
    embedding float[384] distance_metric=cosine
);
```

### 4.2 Índice híbrido español (`FTS5` + `sqlite-vec`) y fusión de relevancia

#### Normalización y consultas en español puro
Dado que SQLite estándar no incluye un *stemmer* Snowball de español compilado en `FTS5`, la capa `spanish_text.py` aplica:
1. En escritura (`*_normalized`): minúsculas (`casefold`), preservación de `ñ`, normalización Unicode NFC, eliminación de signos de puntuación redundantes; `unicode61 remove_diacritics 2` permite encontrar *"médico"* buscando *"medico"* y viceversa.
2. En consulta `FTS5`: filtrado de *stopwords* funcionales españolas (`el`, `la`, `los`, `las`, `un`, `una`, `de`, `del`, `que`, `en`, `y`, `a`, `por`, `para`, `con`, `mi`, `tu`, `su`), truncamiento de prefijo seguro en palabras de `>= 5` letras (`token*` usando las primeras `max(4, len-2)` letras para cubrir flexiones plural/género/conjugación simple sin generar explosión de ruido) unido con `OR` para BM25.

#### Embeddings en CPU
- Modelo: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (`384` dimensiones, normalización L2 unitaria).
- Ejecución: **100 % en CPU** (`device="cpu"`, `local_files_only=True`, caché local `458 MiB`) para no tocar ni fragmentar la VRAM. Latencia real medida en F0.3 sobre Ryzen 7 5700X3D: **`11.45 ms` media / `16.34 ms` p95** por consulta (`+413.24 MiB` RSS), cumpliendo ampliamente la meta `< 20 ms`.

#### Fórmula de fusión híbrida (RRF + Decaimiento temporal + Vigencia)

Para una consulta de usuario $q$:
1. **Filtrado duro de vigencia (por defecto):** únicamente participan hechos $f$ tales que:
   $$f.\text{is\_deleted} = 0 \;\land\; f.\text{superseded\_by} \text{ IS NULL} \;\land\; (f.\text{valid\_until IS NULL} \lor f.\text{valid\_until} > t_{\text{now}})$$
   *(Nota: los `facts` de categoría `instruccion_permanente` con `confidence >= 0.80` se inyectan siempre como base fija hasta tope de presupuesto antes de competir por top-K).*
2. **Listas candidatas ($N = 25$ cada una):**
   - Ranking vectorial $\text{rank}_{\text{vec}}(f) \in \{1..25\}$ desde `facts_vec` filtrado contra `facts` vigentes (evitando que un hecho obsoleto desplace candidatos vigentes: se recuperan $N_{raw} = 60$ en `facts_vec` y luego se filtra por `facts` vigentes hasta tomar $25$).
   - Ranking léxico $\text{rank}_{\text{fts}}(f) \in \{1..25\}$ por `bm25(facts_fts)`.
3. **Reciprocal Rank Fusion (RRF):**
   $$\text{RRF}(f) = \frac{0.60}{60 + \text{rank}_{\text{vec}}(f)} + \frac{0.40}{60 + \text{rank}_{\text{fts}}(f)}$$
   Normalizado por el máximo posible $S_{\max} = \frac{1.0}{61}$: $\text{RRF}_{\text{norm}}(f) = \text{RRF}(f) / S_{\max}$.
4. **Decaimiento temporal por categoría:**
   Sea $\Delta d = \max(0, (t_{\text{now}} - f.\text{updated\_at}) / 86400000)$.
   - Para `identidad`, `relacion`, `instruccion_permanente`: piso $\beta = 0.85$, vida media $\tau = 365\text{ días}$.
   - Para `preferencia`, `trabajo_proyecto`: piso $\beta = 0.45$, vida media $\tau = 90\text{ días}$.
   - Para `rutina_horario`, `salud_contexto`, `otro`: piso $\beta = 0.25$, vida media $\tau = 45\text{ días}$.
   $$T(f) = \beta_{\text{cat}} + (1 - \beta_{\text{cat}}) \cdot \exp\left(-\frac{\Delta d \cdot \ln 2}{\tau_{\text{cat}}}\right)$$
5. **Score final:**
   $$S(f) = \text{RRF}_{\text{norm}}(f) \cdot (0.50 + 0.50 \cdot f.\text{confidence}) \cdot T(f)$$

### 4.3 Algoritmo `ContextBudgetGuard`, consolidación en background y obsolescencia

#### Distribución de presupuesto por bloques
Sea `N_ctx = 16384` tokens el tamaño de ventana validado en `llama-server` durante F0.2 (`-c 16384 -ctk q8_0 -ctv q8_0`, dentro de `8,544 MiB` VRAM). Se define:
$$\text{budget}_{\text{in}} = \lfloor N_{\text{ctx}} \cdot 0.85 \rfloor \quad (\text{15\% reservado para respuesta generada y tolerancia de tokenizador})$$

Reparto por bloque sobre $\text{budget}_{\text{in}}$ **preservando el prefijo KV cache de `llama-server`:**
> *Invariante de caché de prefijo:* Todo bloque volátil por turno (hechos recuperados dinámicamente, resúmenes variables y directiva temporal de estilo) se inyecta **al final del contexto** (en un mensaje contextual justo antes del turno del usuario o al final del historial) y **nunca** dentro del `system_prompt` fijo inicial. De lo contrario, el prefijo KV se invalida en cada turno y `TTFT_content` regresa de `~418 ms` a `~1,400 ms`.

1. **Bloque 1 — Prefijo estable: System Prompt base + Instrucciones Permanentes (`12%`)**: inmutable durante la sesión; nunca se trunca y mantiene `cache_n` estable.
2. **Bloque 2 — Resúmenes de Memoria Episódica (`20%`)**: `rolling_window` activa de la sesión actual + hasta 2 `session_final` relevantes por `summaries_vec`.
3. **Bloque 3 — Ventana de Turnos Recientes (`50%`)**: todos los turnos no consolidados de la sesión actual en orden cronológico, garantizando un mínimo invariable de los últimos `4` turnos (`2` pares usuario/asistente).
4. **Bloque 4 — Sufijo dinámico por turno: Hechos Recuperados Top-K + Directiva de Estilo + Turno Actual (`18%`)**: empaquetado codicioso por orden decreciente de $S(f)$ justo antes de la petición actual para no invalidar el prefijo KV previo.

#### Disparo de consolidación en background (`>= 65%`)
1. En cada ensamblado de prompt, `ContextBudgetGuard` computa:
   $$\text{ratio} = \frac{\text{tokens\_totales\_ensamblados}}{N_{\text{ctx}}}$$
   *(Para el cálculo rápido en tiempo real antes de llamar al LLM se usa el contador exacto de `/tokenize` en `llama-server` si latencia `< 5 ms`, o estimador calibrado por caracteres españoles `ceil(len(text) / 3.6)` + recuento exacto posterior con `usage.prompt_tokens` devuelto por `llama-server`).*
2. **Si $\text{ratio} \ge 0.65$** y hay al menos `6` turnos sin consolidar anteriores a los últimos `4` turnos protegidos:
   - Se encola un `ConsolidationJob(session_id, start_turn_index, end_turn_index)` en `background_queue` **sin `await` en el turno de voz**.
   - El worker background espera a que la FSM esté en `IDLE` (`VoicePriorityGate`) para no competir por `llama-server`, solicita extracción JSON estricta (resumen actualizado + lista de hechos candidatos con acción `upsert` | `supersede` | `retract`), aplica las mutaciones en SQLite dentro de `BEGIN IMMEDIATE` y marca `is_consolidated = 1` en esos turnos.
3. **Si $\text{ratio} \ge 0.85$** (saturación antes de terminar la consolidación background):
   - El guard aplica poda de emergencia *en memoria* (sin borrar la BD): comprime turnos antiguos fuera de los últimos 4 protegidos, luego recorta resúmenes previos antiguos y finalmente limita hechos de menor score hasta bajar de `0.85`.

#### Detección de obsolescencia, corrección y eliminación de recuerdos
- **Obsolescencia automática (`superseded_by`)**:
  - Al consolidar un hecho nuevo `f_new`, se buscan hechos vigentes con mismo `fact_key` **o** distancia coseno `< 0.22` (similitud `>= 0.78`) dentro de la misma `category`.
  - Un segundo chequeo determinista/LLM confirma si `f_new` reemplaza o contradice al hecho previo (ej. *"ahora trabajo en X"*, *"ya no vivo en Y"*).
  - En una sola transacción: se inserta `f_new`, se inserta su vector en `facts_vec`, y en el hecho antiguo `f_old` se escribe `valid_until = now_ms`, `superseded_by = f_new.id` y se borra `f_old.id` de `facts_vec` para mantener el índice vectorial limpio y compacto (si el usuario pregunta explícitamente por historial pasado, se consulta la tabla `facts` por SQL / `facts_fts`).
- **Corrección y borrado explícito (por voz o UI Rust)**:
  - Comandos por voz (*"olvida que dije eso"*, *"corrige mi horario, ya no entreno los martes"*, *"borra todo lo de mi ex-trabajo"*) o acciones en el visor Rust (`memory.correct_fact`, `memory.delete_fact`):
    - **Corrección:** versiona `f_old` (`valid_until = now_ms`, `superseded_by = f_new.id`), inserta `f_new` (`confidence = 1.0`, origen manual) y actualiza `facts_vec`.
    - **Eliminación:** actualiza `is_deleted = 1, valid_until = now_ms, updated_at = now_ms` (lo que dispara el trigger que lo elimina de `facts_fts`) **y ejecuta `DELETE FROM facts_vec WHERE fact_id = ?`**. Así el recuerdo eliminado desaparece de forma inmediata de toda recuperación semántica y léxica.
  - En modo **`incognito_session = true`** (privacidad), ningún turno ni hecho se persiste en SQLite.

---

## 5. Orquestador Multiagente en Tiempo de Ejecución (Fase 5)

### 5.1 Principio de no-bloqueo del bucle conversacional

El pipeline de voz **nunca** ejecuta `await` sobre operaciones de larga duración (lectura profunda de archivos, investigación web, resúmenes extensos, tareas multi-paso o consolidación de memoria). Toda operación estimada en `> 1,200 ms` se delega al `DelegationBroker`.

```text
[Turno Voz THINKING] ──► ¿Operación rápida (<800ms)? ──SÍ──► Ejecución inline (ej. leer TaskRegistry, consultar hora/hecho)
                              │
                             NO
                              ▼
                     [DelegationBroker.enqueue()] ──► (< 5 ms) Retorna task_id + ACK hablado inmediato
                              │
                              ▼
                  [asyncio.PriorityQueue + WorkerPool]
                     ├── cpu_io_workers (max=2)
                     └── llm_bg_slot (max=1, gated por VoicePriorityGate: solo avanza en IDLE)
                              │
                              ▼
                  [TaskRegistry + SQLite delegation_log] ──► Notificación WS (agent.task_update) + anuncio en IDLE
```

### 5.2 Componentes y contratos operativos

1. **`DelegationBroker` y `TaskRegistry`**:
   - Asigna `task_id` único, registra inmediatamente fila en `delegation_log` con estado `queued`, emite `agent.task_update` a la UI Rust y devuelve al LLM/voz una confirmación inmediata en español.
   - `TaskRegistry` mantiene estado en memoria consultable en `< 1 ms` sin acceder a disco bajo bloqueo.
2. **Consulta por voz en tiempo real y anuncios no intrusivos**:
   - Si el usuario pregunta *"¿cómo van las tareas?"*, *"¿ya terminaste el informe?"* o dice *"cancela la tarea de investigación"*, un *fast-path* consulta `TaskRegistry` directamente e inyecta el estado real al turno activo (o dispara `cancel_task(task_id)`).
   - Al finalizar una tarea en segundo plano:
     - Siempre actualiza la UI Rust vía `agent.task_update` al instante.
     - Si la tarea tiene `notify_by_voice = True`: si la FSM lleva en `IDLE >= 2,000 ms`, Milixita inicia un breve aviso hablado (sujeto a barge-in normal). Si el usuario está hablando/escuchando (`LISTENING`, `TRANSCRIBING`, `THINKING`, `SPEAKING`), el aviso queda en cola de espera y se entrega cuando el canal vuelva a quedar libre.
3. **Aislamiento de GPU y control de contención (`VoicePriorityGate`)**:
   - El slot LLM de background (`llm_bg_slot`, concurrencia `1`) usa un **slot dedicado distinto al slot conversacional** en `llama-server` (`-np 2`, dividiendo KV por slot o asignando `slot_id=1` explícito para background y `slot_id=0` exclusivo para voz) de modo que las tareas de consolidación o resumen nunca desalojen el prefijo KV cache de la conversación principal. Solicita acceso cooperativo únicamente cuando `fsm.state == VoiceState.IDLE`. Si entra un turno de voz en mitad de una tarea multi-paso, el worker espera entre pasos hasta que la conversación vuelva a `IDLE` (y si un request HTTP largo de background está en curso al empezar un turno crítico, puede abortarse o reanudarse por checkpoint según prioridad).
4. **Control de costos, cuotas y seguridad**:
   - Cada tarea recibe un `TaskQuota` inmutable:
     - `max_wall_time_s`: `120 s` por defecto (configurable hasta `300 s`).
     - `max_tokens_budget`: límite de tokens LLM acumulados en la tarea (ej. `16,000` tokens).
     - `max_steps`: máximo `10` iteraciones de herramienta.
     - `max_active_tasks`: `4` simultáneas globales para evitar saturación de RAM/CPU.
   - Circuit breaker: `2` errores consecutivos de herramienta o exceso de cuota marcan la tarea como `failed` en `delegation_log` con resumen claro en español sin colgar el bucle principal.

---

## 6. Evaluación y Recomendación de UI de Escritorio Linux en Rust (Fase 6)

### 6.1 Comparativa técnica concreta en CachyOS / Wayland (Hyprland) + RTX 4070 Ti SUPER

Se evalúan **Tauri 2 (Rust + WebKitGTK `4.1`)** frente a **Rust puro (`iced`, `egui`, `slint`)** en los cuatro criterios críticos del sistema verificado:

| Criterio | Tauri 2 (Rust + `webkit2gtk-4.1`) | `iced` (Rust puro + `wgpu`/Vulkan) | `egui` / `eframe` (Rust puro + `wgpu`) | `slint` (Rust puro + Skia/FemtoVG) |
|---|---|---|---|---|
| **Latencia visual indicadores audio (60–120 Hz en Wayland/NVIDIA)** | **Media/Irregular:** puente IPC Rust↔JS + ciclo layout DOM/Canvas. En Wayland+NVIDIA `webkit2gtk-4.1` suele requerir `WEBKIT_DISABLE_DMABUF_RENDERER=1`, degradando canvas a CPU y añadiendo jitter. | **Óptima (`< 4 ms`):** render GPU directo vía `wgpu`/Vulkan en Wayland; solo redibuja regiones activas al llegar `audio.levels` (0 % GPU/CPU en reposo). | **Óptima (`< 3 ms`):** immediate-mode en GPU, ideal para waveforms/espectro en tiempo real, pero tiende a redibujar continuamente si no se programa *reactive repaint*. | **Muy buena (`< 5 ms`):** render retenido ligero, buena fluidez en animaciones declarativas. |
| **Consumo de RAM (y VRAM compositor)** | **Alto (~180–350 MiB RSS):** procesos múltiples WebKitGTK (`WebKitWebProcess`, `NetworkProcess`, JS heap) + superficie extra en VRAM. | **Bajo (~35–75 MiB RSS):** un único proceso nativo Rust sin runtime JS ni motor de navegador. | **Muy bajo (~25–55 MiB RSS):** huella mínima, un único binario nativo. | **Muy bajo (~25–50 MiB RSS):** binario compacto. |
| **Visor/editor de memoria (tablas, búsqueda, diff obsoletos, CRUD)** | **Muy alta:** HTML/CSS permite tablas complejas y estilos con mínima fricción. | **Alta (con algo más de código):** listas filtrables, tarjetas editables, modales, pestañas de historial `superseded` e inspector limpios con estética moderna nativa. | **Alta para uso técnico (`TableBuilder`):** tablas rápidas de programar, pero estética visual menos refinada para asistente personal salvo mucho styling manual. | **Media-Alta:** bueno para listas/formularios; tablas dinámicas con edición inline y scroll virtual requieren más boilerplate; licencia debe revisarse. |
| **Audio nativo (`cpal` vs `pipewire-rs`)** | Desacoplado (corre en hilo Rust aparte), pero carga el peso de WebKit encima. | **Integración directa en Rust** compartiendo canales lock-free (`rtrb` / `crossbeam`) entre el hilo PipeWire y la interfaz sin serialización IPC interna. | Igual integración nativa en Rust. | Igual integración nativa en Rust. |

### 6.2 Captura y reproducción de audio en Rust: `pipewire-rs` vs `cpal`

- **`cpal` en Linux:** su backend estándar usa **ALSA (`pipewire-alsa`)**. Esto impide fijar propiedades nativas de grafo PipeWire (`target.object = "milixita_aec_source"` / `"milixita_aec_sink"`), dificulta fijar el *quantum* exacto de `10 ms` (`480/48000`) y no recibe eventos nativos del grafo PipeWire al reconectar el micrófono Fifine USB.
- **`pipewire` (`pipewire-rs` sobre `libpipewire-0.3` ya instalado):**
  - Se conecta directamente como cliente PipeWire con dos `pw_stream` dedicados apuntando por nombre exacto a `milixita_aec_source` (`16 kHz` o `48 kHz` downsampled) y `milixita_aec_sink` (`24 kHz` mono -> PipeWire resampled a `48 kHz` estéreo).
  - Usa dos ring buffers SPSC lock-free (`rtrb`):
    1. `mic_ring`: el callback RT de PipeWire escribe PCM sin allocaciones ni locks; un worker ligero empaqueta frames de `32 ms` en tramas binarias `MLX1` y los envía por `/ws/v1/audio` (y opcionalmente calcula RMS/VAD local para detección de barge-in instantáneo en UI).
    2. `tts_ring`: el receptor de `/ws/v1/audio` escribe PCM `24 kHz` etiquetado con `epoch`; el callback RT de PipeWire lee de `tts_ring` mientras `frame_epoch == active_epoch.load(Acquire)`. Al ocurrir barge-in local o llegar `tts.cancel_output`, un **atomic swap** de `active_epoch` dispara el fade-out de `5 ms` y limpia la reproducción en el siguiente callback (`<= 10 ms`) sin esperar al backend Python.

### 6.3 Recomendación definitiva

**Elegir Rust puro con `iced` (`wgpu`/Vulkan + `iced_layershell` opcional para overlay en Hyprland) + `pipewire-rs` + `rtrb`.**

**Justificación técnica:**
1. En CachyOS + Hyprland + NVIDIA RTX 4070 Ti SUPER, `iced` sobre Vulkan evita por completo los conocidos problemas de `webkit2gtk-4.1` con DMA-BUF/NVIDIA en Wayland, garantiza indicadores de voz fluidos a tasa de monitor con latencia determinista y mantiene la huella de RAM/VRAM mínima para no restar margen a `llama-server` y `Qwen3-TTS`.
2. La funcionalidad del visor de memoria (buscador híbrido en español, tarjetas/lista por categoría, ver hechos obsoletos `superseded_by`, editar/corregir, botón olvidar, selector de 10 estilos, panel de tareas en segundo plano y toggles de privacidad) encaja limpiamente en la arquitectura Elm de `iced`.
3. Dado que toda la lógica crítica vive detrás de `/ws/v1/control` y `/ws/v1/audio`, la elección de toolkit en Fase 6 queda completamente encapsulada en `ui/crates/milixita-ui`.

---

## 7. Estructura Exacta del Repositorio y Contratos entre Módulos

### 7.1 Árbol completo del repositorio (`/home/juang/projects/Milixita`)

```text
Milixita/
├── pyproject.toml
├── docs/
│   ├── ARCHITECTURE.md                 # Arquitectura maestra consolidada (Fase 0)
│   ├── BENCHMARKS.md                   # Resultados medidos consolidados (F0.2 + F0.3)
│   ├── DELEGATIONS.md
│   └── samples/                        # Muestras ancla/estilos (24 kHz mono) y sonda STT (16 kHz mono)
├── scripts/
│   ├── bench_llm_moe.py                # F0.2: benchmark real llama-server MoE VRAM+RAM
│   ├── bench_audio_stack.py            # F0.3: benchmark real VAD + faster-whisper + Qwen3-TTS + MiniLM + coexistencia
│   ├── setup_pipewire_aec.py           # Genera e instala ~/.config/pipewire/pipewire.conf.d/50-milixita-aec.conf
│   ├── build_voice_bank.py             # Construye y valida similitud >= 0.82 de los 10 estilos de Maple
│   └── verify_memory_db.py             # Valida integridad WAL + FTS5 + sqlite-vec
├── src/
│   └── milixita/
│       ├── __init__.py
│       ├── config.py                   # Configuración tipada (perfiles VRAM, rutas, umbrales)
│       ├── logging_setup.py            # Logging estructurado con correlación (turn_id, epoch)
│       ├── app.py                      # Supervisor lifecycle FastAPI + FSM + workers
│       ├── audio/
│       │   ├── __init__.py
│       │   ├── types.py                # AudioFrame, VADDecision, EchoMetrics
│       │   ├── pipewire_aec.py         # Verificación de nodos milixita_aec_source/sink vía pw-dump/wpctl
│       │   ├── capture_local.py        # Backend audio Fases 1-5 (antes de UI Rust)
│       │   ├── vad.py                  # Silero VAD + EchoLeakageGuard + EchoTailHoldoff
│       │   └── ring_buffer.py          # Ring buffer con atomic epoch y fade-out 5 ms
│       ├── fsm/
│       │   ├── __init__.py
│       │   ├── states.py               # VoiceState, EpochContext, BargeInTrigger
│       │   ├── machine.py              # VoiceStateMachine determinista con tabla de transiciones
│       │   └── turn_controller.py      # Orquestación turno voz + cancelación < 120 ms
│       ├── stt/
│       │   ├── __init__.py
│       │   ├── base.py                 # Protocol STTEngine
│       │   └── faster_whisper_engine.py # Español forzado language="es" + filtro alucinaciones
│       ├── llm/
│       │   ├── __init__.py
│       │   ├── base.py                 # Protocol LLMClient
│       │   ├── llama_server_client.py  # httpx AsyncClient SSE con aclose() inmediato
│       │   ├── chunker.py              # SpanishClauseChunker + extractor [[STYLE:...]] + normalizador TTS
│       │   └── prompts.py              # System prompts español puro y prompts de consolidación
│       ├── tts/
│       │   ├── __init__.py
│       │   ├── base.py                 # Protocol TTSEngine
│       │   ├── styles.py               # Catálogo 10 estilos, StyleRefBank y DSP susurro/ganancia
│       │   ├── intent_detector.py      # StyleIntentDetector español (< 1 ms)
│       │   ├── speaker_verify.py       # Gate coseno sobre speaker_encoder 2048-d
│       │   └── qwen3_tts_engine.py     # Wrapper Qwen3-TTS-12Hz-1.7B-Base con abort por epoch
│       ├── memory/
│       │   ├── __init__.py
│       │   ├── schema.sql              # DDL SQLite WAL + FTS5 + triggers + sqlite-vec
│       │   ├── db.py                   # Pool/conexión segura WAL + carga sqlite-vec
│       │   ├── spanish_text.py         # Normalización español, stopwords y query FTS5
│       │   ├── embeddings.py           # MiniLM-L12-v2 en CPU (384 dims)
│       │   ├── retriever.py            # HybridRetriever (RRF + decaimiento + vigencia)
│       │   ├── budget_guard.py         # ContextBudgetGuard (reparto 12/18/20/50 + umbral 65%)
│       │   ├── consolidator.py         # Worker background: resumen, extracción y superseded_by
│       │   └── crud.py                 # API lectura, corrección versionada y borrado físico de índices
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── registry.py             # TaskRegistry en RAM + persistencia SQLite delegation_log
│       │   ├── broker.py               # DelegationBroker no bloqueante + VoicePriorityGate
│       │   ├── cost_guard.py           # TaskQuota y circuit breaker
│       │   └── workers.py              # Workers CPU/IO y slot LLM cooperativo
│       └── server/
│           ├── __init__.py
│           ├── ws_protocol.py          # DTOs Pydantic v2 + codec binario MLX1 (24 bytes)
│           └── api.py                  # FastAPI /ws/v1/control, /ws/v1/audio, /api/v1/*
├── tests/
│   ├── unit/
│   │   ├── test_spanish_chunker.py
│   │   ├── test_style_intent_detector.py
│   │   ├── test_fsm_epoch_bargein.py
│   │   ├── test_hybrid_retriever_rrf.py
│   │   ├── test_context_budget_guard.py
│   │   └── test_ws_binary_codec.py
│   ├── integration/
│   │   ├── test_sqlite_memory_lifecycle.py
│   │   ├── test_sse_abort_latency.py
│   │   └── test_delegation_nonblocking.py
│   └── latency/
│       └── test_bargein_budget.py
└── ui/                                 # Workspace Rust (Fase 6)
    ├── Cargo.toml
    └── crates/
        ├── milixita-proto/             # Estructuras serde + parser binario MLX1
        ├── milixita-audio/             # pipewire-rs + rtrb lock-free + fade 5 ms local
        └── milixita-ui/                # Aplicación iced (indicador audio, 10 estilos, visor memoria, tareas, privacidad)
```

### 7.2 Contratos explícitos entre módulos (Python `Protocol`)

```python
# Contratos inter-módulo de cumplimiento estricto (sin dependencias circulares)
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol
import asyncio
import numpy as np

@dataclass(frozen=True, slots=True)
class TranscriptResult:
    text: str
    language: str
    confidence: float
    no_speech_prob: float
    duration_ms: int

@dataclass(frozen=True, slots=True)
class PromptBundle:
    system_prompt: str
    messages: list[dict[str, str]]
    estimated_tokens: int
    budget_ratio: float
    should_trigger_consolidation: bool

class STTEngine(Protocol):
    async def transcribe(
        self,
        pcm_16k_f32: np.ndarray,
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
    ) -> TranscriptResult: ...

class LLMClient(Protocol):
    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
        temperature: float = 0.7,
    ) -> AsyncIterator[str]: ...

class TTSEngine(Protocol):
    def preload_voice_identity(self, identity_id: str) -> None: ...
    async def synthesize_clause(
        self,
        text_es: str,
        style_id: str,
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[bytes]: ...  # Emite PCM s16le @ 24000 Hz mono

class MemoryService(Protocol):
    async def build_prompt_bundle(
        self, session_id: str, user_text: str, vocal_style: str
    ) -> PromptBundle: ...
    async def record_turn(
        self, session_id: str, role: str, content: str, turn_id_runtime: int, vocal_style: str | None
    ) -> int: ...
    def enqueue_consolidation_if_needed(self, session_id: str) -> None: ...

class RuntimeOrchestrator(Protocol):
    async def dispatch_task(
        self, session_id: str, origin_turn_id: int, title: str, spec_json: str
    ) -> str: ...  # Retorna task_id en < 5 ms
    def query_tasks_snapshot(self, include_finished: bool = False) -> list[dict]: ...
    async def cancel_task(self, task_id: str) -> bool: ...
```

---

## 8. Hallazgos Empíricos Clave, Riesgos Críticos y Hoja de Optimización

### 8.1 Parámetros calibrados en Fase 0 (F0.2 + F0.3)
1. **Binario y perfil `llama-server` MoE (`Qwen4-35B-A3B-UD-Q4_K_XL`):** usar `/mnt/Datos/llama-qwen4/build/bin/llama-server` (`1.1.1-dev`) con `-ngl 999 --cpu-moe --moe-cache-mib 4096 --reasoning off -fa on -c 16384 -ctk q8_0 -ctv q8_0 -t 8` (y evaluar `-t 6` en Fase 2 para reducir contención CPU con MiniLM/VAD). Alcanza `55.34–57.95 tok/s` gracias a `--moe-cache-mib 4096` (vs `37.64–37.79 tok/s` con `2048`), y `TTFT_content = 1,399.61 ms` en aislado (`1,488.61 ms` en coexistencia) en Turno 1 / `417.74 ms` en Turno 2 (`cache_n=276`) gracias a `--reasoning off`, con `8,544 MiB` VRAM pico y `0 MiB` swap thrashing. Perfil de respaldo con `+2 GiB` VRAM libre: Perfil B de F0.2 (`--moe-cache-mib 2048 --reasoning off`: `6,554 MiB` pico, `~37.7 tok/s`). *(Nota: Perfil C `--n-cpu-moe 32` registró `8,926 MiB` tras carga y `8,966 MiB` en pico de generación).*
2. **STT (`faster-whisper-large-v3-turbo`):** corre en **GPU (`cuda`, `int8_float16`)** con `+1,287 MiB` VRAM y `147.58 ms` media (`p95 = 152.18 ms`), frente a `3,820.14 ms` en CPU. Requiere `nvidia-cublas-cu12` precargado vía `RTLD_GLOBAL` y `av<19` (`18.1.1`).
3. **Silero VAD (`silero-vad==6.3` ONNX CPU):** requiere bloques exactos de `512` muestras (`32 ms` @ `16 kHz`); latencia `0.18 ms` media / `0.20 ms` p95 y `+46.5 MiB` RSS.
4. **Embeddings CPU (`paraphrase-multilingual-MiniLM-L12-v2`):** `11.45 ms` media / `16.34 ms` p95 en aislado (`49.36 ms` bajo contención en coexistencia; `0 MiB` VRAM, `+413.2 MiB` RSS).
5. **TTS (`Qwen3-TTS-12Hz-1.7B-Base`) — Bloqueante actual para fluidez en tiempo real:** `+5,826 MiB` VRAM pico, excelente inteligibilidad (`ASR = 1.0000`) y similitud (`0.95–0.96` en su propio encoder), pero en `qwen-tts==0.1.1` sin `flash-attn`/`torch.compile` tiene `RTF = 1.73–1.84` y no streamea audio (`6.77 s` de espera en la 1.ª cláusula, 72.3 % del turno E2E de `9.36 s`, causando pausas entre cláusulas). Resolver `RTF < 0.5` con streaming real (evaluando `0.6B`, `flash-attn`, `torch.compile`, `faster-qwen3-tts` o `CosyVoice2-0.5B`) y obtener referencias nativas de susurro/sensual es **requisito habilitante** antes de considerar usable la voz en Fase 2/3.
6. **Coexistencia real:** LLM Perfil E + STT GPU + TTS GPU + VAD + MiniLM operaron simultáneamente en turno corto con **`14,792 MiB` VRAM usados / `1,181 MiB` libres** (`< 15,000 MiB`) y **`15.43 GiB` RAM / `62.7 GiB`** (`+18 MiB` swap al cargar, `0` thrashing en inferencia).

### 8.2 Riesgos técnicos detectados y mitigaciones
1. **Latencia bloqueante de TTS (`RTF = 1.73–1.84`) y cancelación intra-cláusula:** `generate_voice_clone` en `qwen-tts==0.1.1` rompe el streaming entre cláusulas y no es cancelable a mitad de paso GPU. El draining de audio en `20–35 ms` silencia el audio ya generado, pero lograr conversación fluida y cancelación completa requiere migrar/acelerar el motor detrás del `Protocol TTSEngine` en Fase 2/3 (`RTF < 0.5`).
2. **Margen estrecho de VRAM (`1,181 MiB` libres en turno corto con contexto casi vacío):** si el KV cache crece hacia `16k` o el allocator de PyTorch fragmenta, puede ocurrir OOM. Mitigado usando el **Modo Margen Ampliado** (`--moe-cache-mib 2048`, libera `~2 GiB` medidos) o evaluando `Qwen3-TTS-0.6B` / `-np 2` con KV acotado en Fase 2/3.
3. **Eco residual en el micrófono Fifine con altavoces si el usuario cambia el volumen físico o usa `eq_input`:** mitigado mediante ruta directa `milixita_aec_playback -> DAC Fifine`, desactivación de `webrtc.gain_control`, doble umbral VAD + `EchoLeakageGuard` en `SPEAKING`, y perfil conmutable `headset_profile`.
4. **Degradación de `susurro` en `Qwen3-TTS-1.7B-Base`:** validado en F0.3 que una referencia modal no susurra ni se debe distorsionar sintéticamente con HPF/ruido. Mitigado en Fase 3 generando/grabando un clip susurrado real convertido a la identidad de Maple más post-DSP de ganancia/presencia.
5. **Bloqueo de base SQLite durante consolidación background:** mitigado con `PRAGMA journal_mode = WAL`, `busy_timeout = 5000`, ejecución de consolidación fuera del turno de voz (`VoicePriorityGate` en `IDLE`), y transacciones cortas `BEGIN IMMEDIATE` solo al escribir el resultado final.
6. **Múltiples procesos/herramientas intentando escribir simultáneamente en audio ALSA:** mitigado operando exclusivamente sobre nodos virtuales PipeWire (`milixita_aec_source`, `milixita_aec_sink`) y usando `pipewire-rs` en Fase 6 en lugar de `cpal`/ALSA.
