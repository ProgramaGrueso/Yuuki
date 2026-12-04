# Benchmark de Stack de Audio y Coexistencia Real — Milixita (Fase 0 / F0.3)

- **Fecha de ejecución:** 2026-12-04 (`2026-12-04T16:22:20Z`)
- **Entorno Python:** `/home/juang/projects/Milixita/.venv/bin/python` (`Python 3.12.13`)
- **Script reproducible:** [`scripts/bench_audio_stack.py`](../scripts/bench_audio_stack.py)
- **Datos crudos medidos:** [`docs/bench_audio.json`](bench_audio.json)
- **Muestras generadas:** [`docs/samples/`](samples/)

---

## 1. Entorno, Dependencias CUDA y Hallazgos de Compatibilidad

### Hardware y sistema base
- **GPU:** NVIDIA GeForce RTX 4070 Ti SUPER (`16376 MiB` VRAM total; driver `620.85.02`, CUDA UMD `13.5`; ~`1178–1249 MiB` ocupados en reposo por Hyprland, `qs`, Telegram, Antigravity IDE y Zen Browser).
- **CPU / RAM:** AMD Ryzen 7 5700X3D (8 núcleos / 16 hilos) · `64199 MiB` RAM total · `64198 MiB` Swap total.

### Resolución de paquetes en `.venv` (Python 3.12)
1. **PyTorch + CUDA 13.x en driver 620.85.02:** `uv pip install` desde PyPI instaló `torch==2.15.0+cu132`, `torchaudio==2.11.1`, `nvidia-cudnn-cu13==9.26.0.51`, `nvidia-cublas==13.4.1.3` (`torch.cuda.is_available() == True`).
2. **Incompatibilidad `faster-whisper` (`ctranslate2==4.9.1`) con CUDA 13 puro y `av==19.0.2`:**
   - `ctranslate2==4.9.1` busca por `dlopen` `libcublas.so.12` (CUDA 12), ausente si solo está `nvidia-cublas` 13.x. Se resolvió limpiamente instalando `nvidia-cublas-cu12==12.9.3.13` (se instala en `nvidia/cublas/lib/` sin colisionar con `nvidia/cu13/lib/`) y precargando `libcublasLt.so.12`, `libcublas.so.12` y `libcudnn*.so.9` con `ctypes.CDLL(..., mode=ctypes.RTLD_GLOBAL)` antes de importar `faster_whisper`.
   - `av==19.0.2` rompe `faster_whisper.audio.decode_audio()` (`TypeError: open() got an unexpected keyword argument 'metadata_errors'`). Se fijó `av<19` (`av==18.1.1`), tras lo cual `faster-whisper==1.2.1` funcionó sin errores.
3. **`ResembleAI/chatterbox` (conflicto de dependencias + caché incompleta):**
   - Prueba real de resolución (`uv pip install --dry-run qwen-tts chatterbox-tts`): **incompatible en el mismo venv Python 3.12**. `qwen-tts==0.1.1` exige `transformers==4.57.3`, mientras que `chatterbox-tts<=0.1.6` exige `transformers==4.46.3` y `chatterbox-tts>=0.1.7` exige `transformers==5.2.0` (además de fijar `torch==2.6.0`).
   - Estado de caché local (`/home/juang/.cache/huggingface/hub/models--ResembleAI--chatterbox`): **incompleta** (`1008 MiB`); solo contiene `conds.pt` (`105 KB`) y `s3gen.safetensors` (`1008 MB`), faltando `ve.safetensors`, `t3_cfg.safetensors`, `tokenizer.json` y `t3_mtl23ls_v2.safetensors` (necesario para español en Chatterbox Multilingual). Se documenta y continúa con `Qwen/Qwen3-TTS-12Hz-1.7B-Base`.
4. **Caché de `paraphrase-multilingual-MiniLM-L12-v2`:**
   - Aunque `du -sh` sobre la carpeta del modelo reportó `84 KB`, los enlaces simbólicos de `snapshots/` apuntan al almacén global `/home/juang/.cache/huggingface/hub/blobs/`, sumando **`458 MiB` reales** (`model.safetensors` `449 MiB`, `tokenizer.json` `8.7 MiB`). Cargó **100% offline** con `local_files_only=True` sin descargas adicionales.

---

## 2. Silero VAD v5/v6 (CPU ONNX)

- **Paquete / Modelo:** `silero-vad==6.3` (`silero_vad.onnx`, `CPUExecutionProvider`, `intra_op_num_threads=1`, `inter_op_num_threads=1`).
- **Hallazgo de contrato de ventana (`480` vs `512` muestras @ 16 kHz):**
  - Al pasar directamente `480` muestras (`30 ms` @ 16 kHz) a `OnnxWrapper`, Silero VAD v5/v6 ONNX lanza `ValueError: Input audio chunk is too short` (exige exactamente `512` muestras = `32 ms` @ 16 kHz).
  - Por ello se midieron tanto el **flujo de chunks de `30 ms` (`480` muestras) re-encuadrado mediante ring-buffer FIFO a `512` muestras** (`1000` chunks = `30 s` de audio mixto silencio + habla) como la **llamada directa de `512` muestras (`32 ms`)**.

| Métrica Silero VAD ONNX (CPU) | Chunks 30 ms (`480->512` amortizado, `n=1000`) | Chunks 30 ms que disparan paso ONNX (`n=937`) | Llamada directa 32 ms (`512`, `n=937`) |
|---|---:|---:|---:|
| **Latencia media (ms)** | `0.1764` | `0.1879` | `0.1791` |
| **Latencia mediana (ms)** | `0.1856` | `0.1859` | `0.1768` |
| **Latencia p95 (ms)** | **`0.2001`** | **`0.2002`** | **`0.1900`** |
| **Latencia p99 / máx (ms)** | `0.2166` / `0.2515` | `0.2185` / `0.2515` | `0.1933` / `0.2211` |

- **Tiempo de carga:** `50.64 ms`
- **Consumo de RAM (proceso aislado):** RSS antes `803.42 MiB` → después de carga `842.51 MiB` → pico `849.94 MiB` (**delta `+46.52 MiB`**, incluyendo `onnxruntime` + sesión VAD).
- **VRAM propia:** `0 MiB` (`CPUExecutionProvider`; la variación `-248 MiB` leída en `nvidia-smi` durante el worker provino de liberación de VRAM de aplicaciones gráficas de escritorio).
- **Validación funcional:** `525` de `937` tramas detectadas con probabilidad `> 0.5` (`max=1.0000`, `min=0.0002`). Con `p95 = 0.20 ms` (< `0.7%` del presupuesto de `30 ms`), el impacto en CPU es despreciable.

---

## 3. STT (`faster-whisper-large-v3-turbo`) — GPU vs CPU

- **Audio de prueba generado:** [`docs/samples/stt_probe_es.wav`](samples/stt_probe_es.wav) (`6.24 s`, `16 kHz`, PCM_16 mono, sintetizado con `Qwen3-TTS-12Hz-1.7B-Base`).
- **Texto real de referencia:** *"Hola Milixita, necesito revisar las notas de la reunión de mañana y confirmar el horario antes de las diez."*
- **Parámetros medidos (`1` warmup + `5` pasadas estacionarias):** `language="es"`, `beam_size=1`, `local_files_only=True`.

| Modo | Carga (ms) | VRAM antes / carga / pico (MiB) | Delta VRAM pico (MiB) | RSS antes / pico (MiB) | Delta RSS (MiB) | Warmup (ms) | Media estac. (ms) | p95 estac. (ms) | Similitud texto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GPU** (`cuda`, `int8_float16`) | `1796.33` | `1249 / 2454 / 2536` | **`+1287`** (`+1205` carga) | `350.90 / 1066.96` | `+716.06` | `345.74` | **`147.58`** | **`152.18`** | `0.9712` (`10` vs `diez`) |
| **CPU** (`cpu`, `int8`, `8` hilos) | `1578.00` | `1249 / 1249 / 1249` | **`0`** | `140.25 / 1191.38` | **`+1051.13`** | `3952.76` | **`3820.14`** | **`3933.96`** | `0.9712` (`10` vs `diez`) |

- **Transcripción real obtenida (idéntica en ambos modos):**
  > *"Hola Milixita, necesito revisar las notas de la reunión de mañana y confirmar el horario antes de las 10."* (`language_probability = 1.0`).
- **Conclusión objetiva basada en datos:**
  - **Conviene GPU (`cuda`, `int8_float16`)** como configuración principal: es **25.9× más rápida** (`147.58 ms` vs `3820.14 ms` en CPU) por solo `+1287 MiB` de VRAM aislada (aún menor al compartir proceso CUDA con TTS) y evita competir con los 8 hilos de `llama-server --cpu-moe -t 8`.
  - **CPU (`3.82 s` para un clip de `6.24 s`) rompe el objetivo de respuesta conversacional en tiempo real**; debe quedar únicamente como fallback de emergencia o reemplazarse por `faster-whisper-medium` / `small` en GPU si la VRAM se saturara.

---

## 4. TTS Expresivo en Español (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`)

### Origen de la voz de referencia femenina
- **Archivo:** [`docs/samples/ref_maple_es.wav`](samples/ref_maple_es.wav) (`6.75 s`, `24 kHz`, PCM_16 mono, `rms = -18.71 dBFS`, `f0_med = 226.0 Hz`).
- **Origen exacto:** Primeros `6.75 s` de `/home/juang/.local/share/sh.voicebox.app/profiles/83ecfa00-8207-43db-b321-59ae63eb5635/30bf011c-3555-49c7-8115-1843ecf1efc6.wav` (perfil sintético *"Narradora Documental — Voz mujer peruana sintética"* en Voicebox local).
- **Transcripción de referencia (`ref_text`):** *"¿Me puedes explicar un poquito? Eso es para el trabajo, estoy perdida, ¿me puede decir qué trabajos quedan?"*

### Rendimiento y memoria en GPU (`bfloat16`, `sdpa`, `local_files_only=True`)
- **Tiempo de carga del modelo:** `3.105 s`
- **Construcción de `voice_clone_prompt` (ICL):** `1107.81 ms`
- **VRAM (`nvidia-smi`):** antes `1178 MiB` → tras carga `5559 MiB` (**`+4381 MiB`**) → pico `7004 MiB` (**`+5826 MiB`**; nota: `torch.cuda.memory_allocated` = `4038.8 MiB`, `max_allocated` = `4641.8 MiB`, diferencia debida al cache allocator de PyTorch y contexto CUDA).
- **RSS del proceso:** antes `1103.86 MiB` → tras carga `1518.43 MiB` → pico `2731.96 MiB`.
- **Streaming / TTFA:** `qwen-tts==0.1.1` (`generate_voice_clone`) **no soporta streaming nativo por chunks de audio** (`non_streaming_mode=False` solo simula texto). La latencia mínima hasta el primer audio equivale a la síntesis de una cláusula corta (`"Claro, dame un segundo para revisarlo."` → `6339.91 ms` para `3.60 s` de audio, `RTF = 1.7611`).

### Muestras generadas, calidad acústica e inteligibilidad ASR

| Estilo / Archivo | Síntesis (ms) | Duración audio (s) | RTF | Similitud hablante (2048-d) | `voiced_frac` | `f0_med` (Hz) | `rms` (dBFS) | Centroide (Hz) | Similitud ASR (`faster-whisper`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sample_normal.wav`** | `12313.79` | `7.12` | `1.7295` | `0.9586` | `0.731` | `192.8` | `-20.63` | `1564.9` | **`1.0000`** (`lang_prob=1.0`) |
| **`sample_susurro_raw.wav`** *(Base + ref modal)* | `10312.39` | `5.92` | `1.7420` | `0.9799` | **`0.694`** | **`215.8`** | `-22.99` | `1465.9` | **`1.0000`** (`lang_prob=1.0`) |
| **`sample_susurro_from_whisper_ref.wav`** *(ref DSP susurrada)* | `24349.86` | `13.68` | `1.7800` | `0.9191` | `0.618` | `236.7` | `-38.02` | `3162.1` | `0.6434` *(regurgitó `ref_text`)* |
| **`sample_susurro.wav`** *(Base + DSP susurro)* | `10312.39` *(+DSP <1 ms)* | `5.92` | `1.7420` | `0.9612` | `0.701` | `215.8` | **`-32.68`** | `1583.8` | **`1.0000`** (`lang_prob=1.0`) |
| **`sample_sensual.wav`** *(Base + DSP calidez)* | `11663.56` | `6.64` | `1.7566` | `0.9511` | `0.875` | `193.4` | `-36.28` | `1297.3` | **`1.0000`** (`lang_prob=1.0`) |

### Análisis honesto de expresividad, susurro y RTF
1. **Pronunciación en español:** Sobresaliente. Las 3 muestras principales (`normal`, `susurro`, `sensual`) obtuvieron **`1.0000`** de similitud en transcripción inversa con `faster-whisper-large-v3-turbo` (`lang_prob=1.0`) y alta preservación de identidad (`0.9511–0.9612` en el encoder 2048-d).
2. **Limitación real del susurro en `Qwen3-TTS-12Hz-1.7B-Base`:**
   - Al ser modelo `base` sin `instruct` textual, **`sample_susurro_raw.wav` NO produce susurro verdadero** a partir de una referencia modal: mantiene `voiced_fraction = 0.694` y `f0_median = 215.8 Hz` (incluso más agudo que `normal` `192.8 Hz`), sonando como habla normal ligeramente suave.
   - Si se altera artificialmente la referencia con DSP de aspiración/filtro pasa-alto (`ref_maple_susurro_dsp.wav`, similitud `0.8613` con el ancla), la alineación ICL se degrada y el modelo **repitió el `ref_text` antes de la frase solicitada** (`13.68 s`, similitud ASR `0.6434`).
   - Aplicando **post-DSP de susurro** (`sample_susurro.wav`: HPF `180 Hz`, presencia `+2.5 dB @ 4.5 kHz`, `-9.5 dB`, limitador `-14 dBFS`) se logra baja energía controlada (`-32.68 dBFS`) e inteligibilidad perfecta (`1.0000`), pero el timbre glótico base sigue siendo modal (`voiced_fraction = 0.701`). Para un susurro aspirado genuino con `Qwen3-TTS-Base`, se requiere un clip de referencia **grabado o generado nativamente en susurro** (ej. mediante `Qwen3-TTS-VoiceDesign` convertido luego a la identidad ancla, o `CosyVoice2-0.5B` si su español resulta natural en evaluación adicional).
3. **Cuello de botella de RTF (`1.73–1.76` > `1.0`):** En `qwen-tts==0.1.1` PyTorch `bfloat16` + `sdpa` (sin `flash-attn` ni compilación CUDA Graphs), el modelo sintetiza **más lento que el tiempo real** (`12.31 s` para `7.12 s` de audio). Para conversación fluida en Fase 3 habrá que evaluar `Qwen3-TTS-12Hz-0.6B-Base`, aceleración `torch.compile` / `faster-qwen3-tts` / `flash-attn` o un motor streaming `RTF < 0.5`.

---

## 5. Embeddings CPU (`paraphrase-multilingual-MiniLM-L12-v2`)

- **Modo:** `device="cpu"`, `local_files_only=True`, dimensión `384` (normalización L2).
- **Tiempo de carga:** `1329.82 ms`
- **RAM (`RSS`):** antes `1027.47 MiB` → tras carga `1341.37 MiB` → pico `1440.71 MiB` (**delta `+413.24 MiB`**); **`0 MiB` VRAM**.
- **Latencia de inferencia (`50` frases individuales en español):**
  - Media: **`11.45 ms`** | Mediana: `10.34 ms` | **p95: `16.34 ms`** | p99: `29.84 ms` | mín/máx: `8.93 / 39.36 ms`.
  - Batch de `10` frases: `27.80 ms` (`2.78 ms/frase`).
- **Sanity check semántico en español:** par relacionado (*"junta técnica mañana a las nueve"* vs *"mañana a las 9:00 AM hay una reunión de ingeniería"*) = **`0.5745`** vs par no relacionado (*"ceviche con limón fresco"*) = **`0.2154`**. Cumple holgadamente la meta `< 20 ms` en `THINKING`.

---

## 6. Prueba de Coexistencia Real (LLM Perfil E + STT GPU + TTS + Embeddings + VAD)

- **Comando `llama-server` en `127.0.0.1:18081`:**
  ```bash
  /mnt/Datos/llama-qwen4/build/bin/llama-server \
    -m /home/juang/llm/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    --host 127.0.0.1 --port 18081 -ngl 999 --cpu-moe --moe-cache-mib 4096 \
    -fa on -c 16384 -ctk q8_0 -ctv q8_0 -t 8 --reasoning off
  ```
- **Tiempos de arranque:** `llama-server` `/health` en `5.662 s`; stack Python simultáneo (Silero VAD + MiniLM + Faster-Whisper GPU + Qwen3-TTS GPU + prompt ancla) en `7.829 s`.

### Recursos medidos en coexistencia simultánea

| Instante | `nvidia-smi` VRAM usada (MiB) | VRAM libre (MiB) | `free -m` RAM usada (MiB) | `free -m` Swap usada (MiB) | RSS `llama-server` (MiB) | RSS Python solo (MiB)* |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (antes de lanzar)** | `1212` | `14761` | `12839` (`12.54 GiB`) | `1706` | — | — |
| **Tras cargar `llama-server` Perfil E** | `8839` | `7134` | `13122` (`12.81 GiB`) | `1706` | `23909.97` | — |
| **Todos los modelos cargados** | `14270` | `1703` | `15012` (`14.66 GiB`) | `1720` | `23909.97` | `3313.99` |
| **Pico monitor (`150 ms`, `55` muestras)** | `14686` | `1287` | **`15804` (`15.43 GiB`)** | `1724` (`+18`) | — | — |
| **Tras turno E2E completo** | **`14792`** | **`1181`** | `15794` (`15.42 GiB`) | `1724` (`+18`) | `24467.42` | `3776.69` |

*\*Nota: en `bench_audio.json`, `python_rss_mib` (`27223.96` / `28244.11 MiB`) incluye el proceso hijo `llama-server` (`psutil.children`); restando `llama_rss_mib`, el proceso Python de audio consume `3314–3777 MiB` de RSS.*

- **Metas de capacidad:**
  - **VRAM `< 15000 MiB`:** **Cumplida (`14792 MiB` usados / `1181 MiB` libres tras el turno, `14686 MiB` en muestreo continuo)**, aunque con margen estrecho (`208 MiB` debajo de `15000 MiB`).
  - **RAM `< 48 GiB` y 0 swap thrashing:** **Cumplida con holgura (`15.43 GiB` / `62.7 GiB` totales; `+18 MiB` delta swap al cargar, `0 MiB` durante la inferencia E2E)**.

### Latencia extremo a extremo del turno real en coexistencia (`VAD -> STT -> Embeddings -> LLM -> TTS`)

| Etapa | Resultado medido | Latencia real (ms) |
|---|---|---:|
| **1. Silero VAD ONNX** (`6.24 s` audio) | `max_prob = 1.0000` | `35.20` |
| **2. STT `faster-whisper-large-v3-turbo` (GPU)** | *"Hola Milixita, necesito revisar las notas de la reunión de mañana y confirmar el horario antes de las 10."* | **`276.96`** |
| **3. Embeddings CPU (`MiniLM-L12-v2`)** | Vector `(1, 384)` L2-normalizado | `49.36` |
| **4. LLM `llama-server` Perfil E (`--reasoning off`)** | *"¡Hola! Claro, te ayudo con eso. Pero no tengo acceso a tus notas ni calendario, así que necesitaría que me compartas la info. ¿Me pasas los detalles? 😊"* (`pp=56.94 tok/s`, `gen=55.53 tok/s`, `42` tokens) | `TTFT = 1488.61` · `Total = 2226.15` |
| **5. TTS `Qwen3-TTS-1.7B-Base` (1.ª cláusula)** | *"¡Hola! Claro, te ayudo con eso."* (`3.68 s` audio, `RTF = 1.8394`) | **`6768.96`** |
| **Total pared E2E (`STT + Emb + LLM + TTS 1.ª cláusula`)** | Pipeline completo ejecutado en vivo | **`9357.49`** (`9.36 s`) |

### Verificación de limpieza post-prueba
- Tras finalizar `try/finally`, `pgrep -af llama-server` no devolvió ningún proceso activo.
- `nvidia-smi` regresó exactamente al estado inicial: **`1212 MiB` usados / `14761 MiB` libres**.

---

## 7. Recomendaciones Accionables para Fase 1–3

1. **Presupuesto de VRAM en coexistencia:** Mantener STT en GPU (`int8_float16`, `~277 ms`) es viable (`14792 MiB < 15000 MiB`), pero deja solo `~1.18 GiB` libres con aplicaciones de escritorio abiertas. Para ganar `~1.0–1.5 GiB` de margen de seguridad sin perder velocidad, considerar en Fase 2/3 reducir `--moe-cache-mib` a `3072` o evaluar `faster-whisper-medium` (`int8_float16`) en GPU.
2. **Optimización obligatoria de TTS en Fase 3:** `Qwen3-TTS-12Hz-1.7B-Base` en `qwen-tts==0.1.1` tiene `RTF ~1.73–1.84` y carece de streaming nativo por chunk, aportando el **72% de la latencia total del turno (`6.77 s` de `9.36 s`)**. En Fase 3 se debe probar `torch.compile` / `Qwen3-TTS-0.6B-Base` / `flash-attn` o motor streaming alternativo para bajar de `RTF < 0.5` y `TTFA < 500 ms`.
3. **Banco de susurro:** Para `susurro`, no usar `Base` con referencia modal esperando cambio de fonación ni distorsionar artificialmente la referencia con ruido blanco (rompe la alineación ICL); usar un clip de referencia susurrado natural convertido a la identidad de Maple + cadena DSP de atenuación/presencia.
