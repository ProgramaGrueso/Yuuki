# Entrega Final — Proyecto Yuuki (Milixita, Fases 0 a 7 + Publicación)

- **Fecha:** 2026-12-04
- **Repositorio:** `ProgramaGrueso/Yuuki` (rama `main`)
- **Estado:** Fases 0 a 7, corrección de truncado TTS en ring buffer/WS, identidad visible **Yuuki**, portabilidad de configuración (`.env.example`), soporte opcional de proveedores externos (`deepseek` / `openai_compat`) y `README.md` completados y verificados.

---

## 1. Resumen de lo construido por fase

| Fase | Entregables implementados | Estado |
|---|---|---|
| **Fase 0 — Investigación y Diseño** | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), [`docs/bench_llm.md`](docs/bench_llm.md), [`docs/bench_audio.md`](docs/bench_audio.md), [`docs/DELEGATIONS.md`](docs/DELEGATIONS.md) | Completada |
| **Fase 1 — Infraestructura** | [`pyproject.toml`](pyproject.toml), `.venv` (Python `3.12.13`), [`src/milixita/config.py`](src/milixita/config.py), [`logging_setup.py`](src/milixita/logging_setup.py), [`server/ws_protocol.py`](src/milixita/server/ws_protocol.py) (`MLX1` 24 bytes + DTOs), [`llm/supervisor.py`](src/milixita/llm/supervisor.py), [`audio/pipewire_aec.py`](src/milixita/audio/pipewire_aec.py), [`scripts/setup_pipewire_aec.py`](scripts/setup_pipewire_aec.py), [`scripts/check_gpu_free.py`](scripts/check_gpu_free.py) | Completada |
| **Fase 2 — Conversación por Voz** | [`src/milixita/audio/`](src/milixita/audio/) (`types.py`, `ring_buffer.py`, `vad.py` Silero `512` muestras + `EchoLeakageGuard` + `EchoTailHoldoff`, `capture_local.py`), [`src/milixita/fsm/`](src/milixita/fsm/) (`states.py`, `machine.py`, `turn_controller.py`), [`src/milixita/stt/faster_whisper_engine.py`](src/milixita/stt/faster_whisper_engine.py), [`src/milixita/llm/llama_server_client.py`](src/milixita/llm/llama_server_client.py) | Completada |
| **Fase 3 — Naturalidad y Expresividad** | [`src/milixita/llm/chunker.py`](src/milixita/llm/chunker.py) (`SpanishClauseChunker` + extractor `[[STYLE:...]]`), [`src/milixita/tts/`](src/milixita/tts/) (`styles.py` 10 estilos + DSP, `intent_detector.py`, `speaker_verify.py`, `qwen3_tts_engine.py` con `torch.compile(mode="default")` bajando RTF de `1.78` a **`0.68`** y tope `max_new_tokens=360`), referencia susurrada nativa [`docs/samples/sample_susurro_v2.wav`](docs/samples/sample_susurro_v2.wav) | Completada |
| **Fase 4 — Memoria Persistente Día Cero** | [`src/milixita/memory/`](src/milixita/memory/) (`schema.sql` SQLite WAL + FTS5 + `sqlite-vec`, `db.py`, `spanish_text.py`, `embeddings.py` CPU `MiniLM-L12-v2`, `retriever.py` RRF + decaimiento, `budget_guard.py` 12/20/50/18 preservando prefijo KV, `crud.py` con `superseded_by` y borrado físico, `consolidator.py`, `service.py`) | Completada |
| **Fase 5 — Orquestación y Agentes Runtime** | [`src/milixita/agents/`](src/milixita/agents/) (`cost_guard.py`, `registry.py`, `workers.py` con `VoicePriorityGate` en `IDLE`, `broker.py` con `Semaphore` de concurrencia y avisos hablados no intrusivos), [`src/milixita/server/api.py`](src/milixita/server/api.py) (FastAPI auth token + `Origin` loopback + doble WS), [`src/milixita/app.py`](src/milixita/app.py) (`MilixitaApp` + `milixita-server`) | Completada |
| **Fase 6 — Interfaz de Escritorio Linux (Rust)** | Workspace [`ui/`](ui/Cargo.toml): [`milixita-proto`](ui/crates/milixita-proto/src/lib.rs), [`milixita-audio`](ui/crates/milixita-audio/src/lib.rs) (`pipewire 0.10.1` + `rtrb` + `AtomicU32` epoch + fade `5 ms`), [`milixita-ui`](ui/crates/milixita-ui/src/main.rs) (`iced 0.14` en español puro: chat, 10 estilos sobre identidad Maple, visor/editor de memoria, tareas background, controles de privacidad, Esc/PTT) y [`scripts/milixita-start.sh`](scripts/milixita-start.sh) | Completada |
| **Fase 7 — Optimización, Estabilidad y Cierre** | [`scripts/bench_tts_optim.py`](scripts/bench_tts_optim.py), [`scripts/verify_e2e_gpu.py`](scripts/verify_e2e_gpu.py), [`scripts/run_gpu_validation.sh`](scripts/run_gpu_validation.sh), auditoría QA (`F7.4`), revisión cruzada externa (`F7.5`) y correcciones verificadas (`F7.6`) | Completada |

---

## 2. Evidencia de pruebas y comandos ejecutados (después de las últimas ediciones)

### 2.1 Suite Python completa (`0 % GPU`)
Comando: `.venv/bin/pytest -v`
```text
============================= 105 passed in 10.17s ==============================
```
Incluye pruebas unitarias de códec `MLX1`, configuración portable y proveedores LLM (`test_config.py`, `test_external_llm_provider.py`), FSM/epoch/barge-in (`< 120 ms` asyncio, fade `5 ms`), Silero VAD ONNX real en CPU (`512` muestras), `SpanishClauseChunker`, los 10 estilos de `StyleIntentDetector` y DSP, `HybridRetriever` RRF, `ContextBudgetGuard`, persistencia SQLite WAL + `MiniLMEmbedder` real offline en CPU, delegación no bloqueante, WebSockets reales con Uvicorn (`test_full_pipeline_ws.py`), y regresiones de QA (`test_qa_regressions.py`: lock CUDA en TTS, semáforo del broker, escape `LIKE`, rechazo `Origin` externo `1008` y rate-limit de errores `MLX1`).

### 2.2 Workspace Rust (`milixita-audio`, `milixita-proto`, `milixita-ui`)
Comandos ejecutados tras las últimas ediciones en Rust:
1. `CARGO_BUILD_JOBS=6 cargo test --workspace --manifest-path ui/Cargo.toml`
   - `milixita_audio`: **`14 passed; 0 failed; 1 ignored`** (incluye `playback_ring_accepts_full_5s_clause_without_overrun_and_interrupts_cleanly`; `live_pipewire_engine_start_and_stop` probado adicionalmente con `-- --ignored` contra el demonio PipeWire `1.6.12` activo en sesión).
   - `milixita_proto`: **`7 passed; 0 failed; 0 ignored`**.
   - `milixita_ui`: **`10 passed; 0 failed; 0 ignored`** (incluye test de regresión `tts_cancel_output_uses_monotonic_envelope_epoch_and_fatal_is_error`).
   - Total workspace: **31 passed, 0 failed**.
2. `CARGO_BUILD_JOBS=6 cargo build --release --manifest-path ui/Cargo.toml`
   - Resultado: **`Finished release profile [optimized] target(s) in 6.88s`** (`0` errores).

### 2.3 Validación real en GPU (Fase 3-GPU y Fase 7)
1. **`scripts/bench_tts_optim.py --try-voice-design`** ([`docs/bench_tts_optim.json`](docs/bench_tts_optim.json)):
   - `Qwen3-TTS-12Hz-1.7B-Base` baseline: VRAM pico `5,781 MiB`, RTF corto `1.7788`, medio `1.7667`.
   - **`Qwen3-TTS-12Hz-1.7B-Base` + `torch.compile(mode="default")`:** VRAM pico `5,825 MiB`, **RTF corto `0.6868` / medio `0.6801`** (`+61.5%` más rápido, tiempo real `< 1.0x`), similitud `0.9743`, `ASR = 1.0`.
   - `Qwen3-TTS-12Hz-0.6B-Base` sin compilar: VRAM pico `5,243 MiB`, RTF `1.7440`.
   - `Qwen3-TTS-12Hz-1.7B-VoiceDesign` (susurro nativo [`docs/samples/sample_susurro_v2.wav`](docs/samples/sample_susurro_v2.wav)): `ASR = 1.0`, similitud `0.9146`, RMS `-30.61 dBFS`.
2. **`scripts/verify_e2e_gpu.py --llama-threads 6 --vram-mode completo`** ([`docs/verify_e2e_gpu.json`](docs/verify_e2e_gpu.json)):
   - `llama-server` (`1.1.1-dev`) con `Qwen4-35B-A3B-UD-Q4_K_XL` (`-np 2 -t 6 --cpu-moe --moe-cache-mib 4096 --reasoning off`) + STT GPU + TTS GPU compilado + MiniLM CPU + SQLite WAL:
   - **Pico VRAM:** `14,473 MiB` usados / `1,501 MiB` libres (`0` OOM CUDA en `866` muestras).
   - **Pico RAM / Swap:** `14,759 MiB` RAM (`+6,328 MiB` sobre `64,199 MiB`), Swap `+141 MiB` en carga (`0` thrashing).
   - **Turnos 1–6 (incluye audio `MLX1` + cambios a `susurro`, `seria`, `normal`):** `confidence = 0.9407` en STT; cambios de estilo `true`.
   - **Barge-in en vivo:** `cancel_output_latency_ms = 40.9 ms`, `return_to_idle_ms = 40.94 ms`, `sse_stream_cancelled = true`, recuperación exitosa.
   - **Consolidación y reinicio completo de `MilixitaApp`:** `14` turnos consolidados vía LLM (`used_fallback = false`, `3` hechos); tras reiniciar sobre la misma DB SQLite (`PRAGMA integrity_check = ok`), recuperó `"azul cobalto"` y `"Cusco"`.

---

## 3. Correcciones aplicadas tras QA interna (`F7.4`) y revisión cruzada (`F7.5`)

- **Sincronización monotónica de `epoch` y `turn_id` en UI Rust:** corregida regresión crítica en `state.rs` y `ws_client.rs` donde `tts.cancel_output` podía revertir `AudioHandle` al `old_epoch` y `system.health` pisaba `turn_id` con `0`.
- **Exclusión mutua CUDA en `Qwen3TTSEngine`:** añadido `threading.Lock` y chequeo `_is_stale` tras adquirir el lock antes de lanzar `generate_voice_clone`, evitando carreras concurrentes tras barge-in sobre el modelo compilado.
- **Propagación de `CancelledError`:** corregidos los `finally` de `_run_llm_producer` y `_run_tts_consumer` en `turn_controller.py`.
- **Control de concurrencia en `DelegationBroker`:** añadido `asyncio.Semaphore` alineado con `max_active_tasks` y guarda para no sobrescribir tareas `cancelled`.
- **Seguridad y resiliencia:** escritura atómica `0o600` del token de sesión, validación de `Origin` loopback en WebSockets, límite de tamaño en `/ws/v1/control` y `POST /api/v1/memory/import`, rate-limit de errores `MLX1` en `/ws/v1/audio`, escape `LIKE ... ESCAPE '\'` en `crud.py`, registro 1:1 de `agent.dispatch_task`, `severity="fatal"` rojo en UI, y conexión de `llm_extractor` + `emit_audio_levels=True` en `MilixitaApp`.

---

## 4. Criterios de aceptación y limitaciones conocidas

- **Criterios cumplidos:** voz bidireccional en español puro con barge-in determinista (`40.9 ms`), 10 estilos sobre identidad constante con susurro validado, memoria persistente multicapa Día Cero (SQLite WAL + FTS5 + `sqlite-vec` + `ContextBudgetGuard`), orquestación runtime no bloqueante, UI nativa Rust (`iced 0.14` + `pipewire 0.10.1` + `rtrb`), y coexistencia estable en `16 GB VRAM` / `64 GB RAM` (`14,473 MiB` pico).
- **Limitaciones conocidas:**
  1. `qwen-tts==0.1.1` no soporta streaming intra-cláusula nativo ni cancelación en mitad de una llamada CUDA `generate_voice_clone` ya iniciada; `torch.compile` acelera la síntesis por debajo del tiempo real (`RTF ~0.68`, tras ~31 s de warmup único en arranque), y la cancelación acústica del audio ya enviado ocurre en `20–40 ms` vía fade `5 ms` + `rtrb`.
  2. La ventana de escritorio gráfica de `milixita-ui` se verificó mediante compilación `--release`, pruebas unitarias de estado/codec/audio y `--help`, sin sesión humana interactiva con ventana Wayland abierta (lista para que Juan la pruebe en pantalla).
  3. El modo `completo` (`--moe-cache-mib 4096`) deja `~1.5 GiB` libres en GPU; si corres otras aplicaciones pesadas en VRAM, usa `--vram-mode margen_ampliado` (`--moe-cache-mib 2048`, deja `~3.5 GiB` libres).

---

## 5. Cómo arrancarla y probarla

1. *(Opcional recomendado para altavoces sin eco, una sola vez):* instalar y activar la configuración PipeWire WebRTC AEC:
   ```bash
   .venv/bin/python scripts/setup_pipewire_aec.py --install --restart-pipewire
   ```
2. **Arrancar Yuuki 100 % local (backend + `llama-server` + STT + TTS + UI Rust):**
   ```bash
   ./scripts/milixita-start.sh
   ```
   - Si deseas más margen libre de VRAM: `./scripts/milixita-start.sh --vram-mode margen_ampliado`
   - Para pruebas externas con DeepSeek sin `llama-server` local: `DEEPSEEK_API_KEY="sk-..." ./scripts/milixita-start.sh --llm-provider deepseek`
   - Si quieres probar primero la UI/memoria sin cargar GPU (ej. con un juego abierto): `./scripts/milixita-start.sh --mock-models`
3. **Re-ejecutar validación GPU completa en cualquier momento (con guardia anti-juegos):**
   ```bash
   ./scripts/run_gpu_validation.sh
   ```
