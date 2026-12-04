# Benchmarks Consolidados — Proyecto Milixita (Fase 0)

- **Fecha:** 2026-12-04
- **Entorno Python:** `/home/juang/projects/Milixita/.venv/bin/python` (`Python 3.12.13`)
- **Scripts reproducibles:** [`scripts/bench_llm_moe.py`](../scripts/bench_llm_moe.py), [`scripts/bench_audio_stack.py`](../scripts/bench_audio_stack.py)
- **Reportes detallados y datos crudos:** [`docs/bench_llm.md`](bench_llm.md) ([`bench_llm.json`](bench_llm.json)), [`docs/bench_audio.md`](bench_audio.md) ([`bench_audio.json`](bench_audio.json))
- **Muestras de audio generadas:** [`docs/samples/`](samples/)

---

## 1. Línea Base de Hardware y Entorno Verificado

| Componente | Especificación / Hallazgo real |
|---|---|
| **SO / Sesión gráfica** | CachyOS Linux (`7.3.7-2-cachyos-eac`), Wayland (`Hyprland`) |
| **CPU** | AMD Ryzen 7 5700X3D (8 núcleos físicos / 16 hilos, 96 MiB caché L3) |
| **RAM / Swap** | `64,199 MiB` DDR4 (`~53.53 GiB` disponibles en reposo); Swap `64,198 MiB` |
| **GPU** | NVIDIA GeForce RTX 4070 Ti SUPER (`16,376 MiB` VRAM, driver `620.85.02`, CUDA UMD `13.5`, CC `8.9`) |
| **Audio** | PipeWire `1.6.12`, `libpipewire-module-echo-cancel.so` + `libspa-aec-webrtc.so`, micrófono/salida USB Fifine |
| **Binario `llama-server` válido** | `/mnt/Datos/llama-qwen4/build/bin/llama-server` (`1.1.1-dev`, build `366`, commit `7a7142b`). El binario `/usr/bin/llama-server` (`1.0.0-dev`, build `12359`) falla cargando Qwen4 (`unknown pre-tokenizer type: 'qwen4'`). |
| **Stack Python ML/Audio** | `torch==2.15.0+cu132`, `faster-whisper==1.2.1` (`ctranslate2==4.9.1` + `nvidia-cublas-cu12==12.9.3.13` precargada vía `RTLD_GLOBAL` + `av==18.1.1`), `silero-vad==6.3`, `qwen-tts==0.1.1`. `chatterbox-tts` resultó incompatible en el mismo `.venv` (`transformers` conflictivo) y su caché HF local está incompleta. |

---

## 2. Benchmark LLM MoE (`llama-server` + `Qwen4-35B-A3B-UD-Q4_K_XL`)

- **Modelo:** `/home/juang/llm/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (`~33.76 GiB` en disco, `40` capas activas `blk.0..blk.39`).
- **Base común:** `--host 127.0.0.1 --port 18081 -ngl 999 -fa on -c 16384 -ctk q8_0 -ctv q8_0 -t 8`.
- **Calibración `--n-cpu-moe` (sondeo interactivo previo en arranque para fijar Perfil C; en `bench_llm.json` quedó registrado Perfil C `--n-cpu-moe 32` con `8,926 MiB` tras carga):** `N=34` → `7,800 MiB`; `N=32` → `8,924 MiB`; `N=31` → `9,486 MiB`; `N=30` → `10,048 MiB`; `N=29` → `10,612 MiB`.

### 2.1 Recursos, latencia y velocidad (español puro, Turno 1 y Turno 2)

| Perfil | Flags específicos | Arranque (s) | VRAM antes → pico (MiB) | RSS pico (MiB) | Delta RAM / Swap (MiB) | T1 `TTFT_content` (ms) | T2 `TTFT_content` (ms) | `cache_n` T2 | Gen T1 / T2 (`tok/s`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** | `--cpu-moe` | `2.615` | `904 → 4482` | `24773.11` | `+1346 / 0` | `12455.70` | `8072.92` | `102` | `33.15 / 33.74` |
| **B** | `--cpu-moe --moe-cache-mib 2048` | `2.769` | `899 → 6554` | `24792.34` | `+1361 / 0` | `10015.56` | `6746.33` | `102` | `37.79 / 37.64` |
| **C** | `--n-cpu-moe 32` | `3.280` | `899 → 8966` | `24761.41` | `+1372 / 0` | `4994.65` | `7743.48` | `102` | `39.52 / 39.58` |
| **D** | `--cpu-moe --moe-cache-mib 4096` | `2.798` | `861 → 8569` | `24786.86` | `+1329 / 0` | `5814.81` | `5792.73` | `102` | `54.69 / 58.42` |
| **E (Ganador)** | `--cpu-moe --moe-cache-mib 4096 --reasoning off` | `2.786` | `863 → 8544` | `24693.50` | `+1327 / 0` | **`1399.61`** | **`417.74`** | **`276`** | **`55.34 / 57.95`** |

**Conclusiones LLM:**
1. `--moe-cache-mib 4096` supera a `--n-cpu-moe 32` tanto en rendimiento (`54.7–58.4 tok/s` vs `39.5 tok/s`) como en menor VRAM (`8,569` vs `8,966 MiB`).
2. `--reasoning off` elimina los `5–12.5 s` de pensamiento interno bloqueante previo al primer token hablado y eleva el cache hit de Turno 2 a `276` tokens (`TTFT_content = 417.74 ms`).

---

## 3. Benchmark de Voz, Audio y Embeddings (F0.3)

### 3.1 Silero VAD v5/v6 (`silero-vad==6.3`, CPU ONNX)
- **Restricción de ventana verificada:** `OnnxWrapper` exige `512` muestras (`32 ms` @ `16 kHz`); pasar `480` muestras (`30 ms`) lanza `ValueError: Input audio chunk is too short`.
- **Re-encuadre `480 -> 512` (`n=1000`):** media `0.1764 ms`, p95 **`0.2001 ms`** (`n=937` pasos activos: media `0.1879 ms`, p95 `0.2002 ms`).
- **Llamada directa `512` (`32 ms`):** media `0.1791 ms`, p95 **`0.1900 ms`**.
- **Recursos:** carga `50.64 ms`, delta RSS `+46.52 MiB`, **`0 MiB` VRAM**.

### 3.2 STT (`faster-whisper-large-v3-turbo`, español, `beam_size=1`, audio `6.24 s`)

| Modo | Carga (ms) | Delta VRAM pico (MiB) | Delta RSS (MiB) | Warmup (ms) | Media estac. (ms) | p95 estac. (ms) | Similitud texto |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GPU (`cuda`, `int8_float16`) — Ganador** | `1796.33` | **`+1287`** (`1249 → 2536`) | `+716.06` | `345.74` | **`147.58`** | **`152.18`** | `0.9712` |
| **CPU (`cpu`, `int8`, `8` hilos)** | `1578.00` | `0` | `+1051.13` | `3952.76` | `3820.14` | `3933.96` | `0.9712` |

GPU es **25.9× más rápida** y no compite por los 8 hilos CPU con `llama-server --cpu-moe -t 8`.

### 3.3 TTS Expresivo en Español (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`, `bfloat16`, `sdpa`)
- **Clip de referencia (`maple_es`):** [`docs/samples/ref_maple_es.wav`](samples/ref_maple_es.wav) (`6.75 s`, `24 kHz`, proveniente del perfil sintético femenino en Voicebox local).
- **Carga / ICL:** `3.105 s` carga, `1107.81 ms` para `voice_clone_prompt`; VRAM `1178 → 5559 MiB` carga (`+4381 MiB`), pico `7004 MiB` (`+5826 MiB`).
- **Streaming:** `qwen-tts==0.1.1` **no emite chunks de audio progresivo en `generate_voice_clone`** (cláusula corta `3.60 s` tardó `6339.91 ms`, `RTF = 1.7611`).

| Muestra (`.wav`) | Síntesis (ms) | Audio (s) | RTF | Sim. hablante (2048-d) | `voiced_frac` | `f0_med` (Hz) | `rms` (dBFS) | Sim. ASR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [`sample_normal.wav`](samples/sample_normal.wav) | `12313.79` | `7.12` | `1.7295` | `0.9586` | `0.731` | `192.8` | `-20.63` | `1.0000` |
| [`sample_susurro_raw.wav`](samples/sample_susurro_raw.wav) *(Base + ref modal)* | `10312.39` | `5.92` | `1.7420` | `0.9799` | `0.694` | `215.8` | `-22.99` | `1.0000` |
| [`sample_susurro_from_whisper_ref.wav`](samples/sample_susurro_from_whisper_ref.wav) *(ref DSP)* | `24349.86` | `13.68` | `1.7800` | `0.9191` | `0.618` | `236.7` | `-38.02` | `0.6434` *(regurgitó `ref_text`)* |
| [`sample_susurro.wav`](samples/sample_susurro.wav) *(Base + DSP susurro)* | `10312.39` | `5.92` | `1.7420` | `0.9612` | `0.701` | `215.8` | `-32.68` | `1.0000` |
| [`sample_sensual.wav`](samples/sample_sensual.wav) *(Base + DSP calidez)* | `11663.56` | `6.64` | `1.7566` | `0.9511` | `0.875` | `193.4` | `-36.28` | `1.0000` |

**Hallazgos críticos TTS:**
1. La inteligibilidad y preservación de identidad en español son muy altas (`ASR = 1.0000`, similitud `0.95–0.96`).
2. `Qwen3-TTS-12Hz-1.7B-Base` con referencia modal **no susurra por sí solo** (`voiced_frac = 0.694`), y deformar la referencia con ruido/HPF rompe la alineación ICL. Para susurro glótico real en Fase 3 se requiere referencia grabada/sintetizada nativamente en susurro (`VoiceDesign` -> conversión de timbre, o motor alternativo).
3. `RTF ~1.73–1.84` sin streaming supone el **72 % de la latencia del turno**; optimizarlo (`0.6B` / `torch.compile` / `flash-attn` / motor streaming) es prioritario en Fase 3.

### 3.4 Embeddings CPU (`paraphrase-multilingual-MiniLM-L12-v2`)
- **Carga 100 % offline (`458 MiB` en `blobs/`):** `1329.82 ms`, delta RSS `+413.24 MiB`, `0 MiB` VRAM, dim `384`.
- **Latencia por frase (`n=50`):** media **`11.45 ms`**, p95 **`16.34 ms`** (batch-10: `27.80 ms`).

---

## 4. Prueba de Coexistencia Real (LLM Perfil E + STT GPU + TTS + Embeddings + VAD)

| Instante medido | `nvidia-smi` VRAM usada (MiB) | VRAM libre (MiB) | `free -m` RAM usada (MiB) | `free -m` Swap usada (MiB) |
|---|---:|---:|---:|---:|
| Baseline (escritorio gráfico activo) | `1212` | `14761` | `12839` (`12.54 GiB`) | `1706` |
| Tras cargar `llama-server` Perfil E | `8839` | `7134` | `13122` (`12.81 GiB`) | `1706` |
| Todos los modelos cargados en RAM/VRAM | `14270` | `1703` | `15012` (`14.66 GiB`) | `1720` |
| Pico monitor (`150 ms`) | `14686` | `1287` | **`15804` (`15.43 GiB`)** | `1724` (`+18`) |
| **Tras turno E2E completo** | **`14792`** | **`1181`** | `15794` (`15.42 GiB`) | `1724` (`+18`) |

- **Desglose de latencia del turno E2E en vivo:** VAD `35.20 ms` + STT GPU `276.96 ms` + Embeddings `49.36 ms` + LLM (`TTFT 1488.61 ms`, total `2226.15 ms` @ `55.53 tok/s`) + TTS 1.ª cláusula (`3.68 s` audio) `6768.96 ms` = **`9357.49 ms` totales**.
- **Balance de capacidad:** RAM (`15.43 GiB < 48 GiB`) y Swap (`0` thrashing en inferencia) cumplen con amplia holgura. VRAM (`14,792 MiB < 15,000 MiB`) cumple el límite de `15.0 GB`, pero deja margen estrecho (`1,181 MiB` libres totales), por lo que en Fase 2/3 se contempla `--moe-cache-mib 3072` (o `2048` del Perfil B) y optimización TTS para recuperar `>= 1.5–2.0 GiB` de colchón.

---

## 5. Optimización TTS en GPU (`scripts/bench_tts_optim.py`, Fase 3-GPU)

- **Datos crudos:** [`docs/bench_tts_optim.json`](bench_tts_optim.json)
- **Tope de seguridad descubierto:** El `generate_config.json` de `Qwen3-TTS` fija `max_new_tokens: 8192`, lo que ante ausencia de EOS provoca generación desbocada (`> 9 min`). Se añadió tope `max_new_tokens = 360` en [`config.py`](../src/milixita/config.py) y [`qwen3_tts_engine.py`](../src/milixita/tts/qwen3_tts_engine.py).

| Variante evaluada (`bfloat16`, `sdpa`) | Carga (s) | VRAM pico (MiB) | RTF cláusula corta | RTF cláusula media | Similitud hablante (espacio 1.7B) | ASR (`char_sim`) |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-TTS-12Hz-1.7B-Base` (baseline) | `3.091` | `5781` | `1.7788` | `1.7667` | `0.9810` | `1.0000` |
| **`Qwen3-TTS-12Hz-1.7B-Base` + `torch.compile(mode="default")`** *(Ganador)* | `3.091` *(warmup `31.2 s`)* | **`5825`** | **`0.6868`** (`+61.4%`) | **`0.6801`** (`+61.5%`) | `0.9743` | `1.0000` |
| `Qwen3-TTS-12Hz-0.6B-Base` (sin compilar) | `2.716` | `5243` | `1.7440` | `1.7437` | `0.9793` | `1.0000` |
| `Qwen3-TTS-12Hz-1.7B-VoiceDesign` (susurro nativo [`sample_susurro_v2.wav`](samples/sample_susurro_v2.wav)) | `43.773` | `5238` | `1.7766` *(susurro)* | — | `0.9146` | `1.0000` |

**Conclusión Fase 3-GPU:** Activar `tts_compile = True` (`torch.compile(mode="default")`) sobre `Qwen3-TTS-12Hz-1.7B-Base` lleva la síntesis de voz por debajo de tiempo real (`RTF ~0.68`) con solo `+44 MiB` extra de VRAM y preservando `ASR = 1.0`.

---

## 6. Validación E2E Real en GPU sobre `MilixitaApp` (Fase 7)

- **Script / Datos crudos:** [`scripts/verify_e2e_gpu.py`](../scripts/verify_e2e_gpu.py) · [`docs/verify_e2e_gpu.json`](verify_e2e_gpu.json)
- **Configuración real:** `MilixitaApp` (`mock_models=False`), `llama-server` (`1.1.1-dev`) en `:18082` con `--vram-mode completo` (`--moe-cache-mib 4096 -np 2 -t 6 --reasoning off`), STT GPU (`int8_float16`), `Qwen3-TTS-12Hz-1.7B-Base` compilado, `MiniLMEmbedder` CPU y SQLite WAL.
- **Telemetría continua (`866` muestras):**
  - Baseline GPU: `696 MiB` usados / `15,277 MiB` libres → **Pico GPU E2E: `14,473 MiB` usados / `1,501 MiB` libres** (`0` OOM CUDA).
  - Baseline RAM: `8,431 MiB` → **Pico RAM: `14,759 MiB` (`+6,328 MiB` sobre `64,199 MiB`)**, Swap pico `1,914 MiB` (`+141 MiB`, `0` thrashing).
- **Resultados funcionales verificados:**
  - **6 turnos conversacionales (Turno 1 audio `MLX1` 246 frames + Turnos 2–6 texto):** STT `confidence = 0.9407` (`"Hola Milixita, necesito revisar las notas de la reunión de mañana y confirmar el horario antes de las 10."`); cambios en vivo a `susurro` (`Turn 3`, `6.73 s` para `7.16 s` de audio), `seria` (`Turn 4`, `8.33 s` para `9.44 s` de audio) y `normal` (`Turn 5`, `6.08 s` para `6.32 s` de audio).
  - **Barge-in en vivo (`voice.barge_in` en `THINKING`):** `cancel_output_latency_ms = 40.9 ms`, `return_to_idle_ms = 40.94 ms`, `sse_stream_cancelled = true`, recuperación exitosa en el turno siguiente.
  - **Consolidación + Reinicio completo de `MilixitaApp`:** consolidó `14` turnos con extractor LLM (`used_fallback = false`, `summary_id = 1`, `3` hechos persistidos); tras reiniciar `MilixitaApp` sobre la misma DB SQLite (`PRAGMA integrity_check = ok`), recuperó con exactitud `"azul cobalto"` y `"Cusco"`.
- **Limpieza verificada:** `pgrep -af llama-server` vacío; en `verify_e2e_gpu.json` la lectura `post_cleanup` (`978 MiB` usados / `14,996 MiB` libres) se toma antes de cerrar el proceso Python de prueba, y tras finalizar el proceso la GPU vuelve a **`713 MiB` usados / `15,261 MiB` libres**.
