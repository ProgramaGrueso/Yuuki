# Entrega — Fase 0: Investigación y Diseño (Proyecto Milixita)

- **Fecha:** 2026-12-04
- **Repositorio:** `/home/juang/projects/Milixita` (rama `main`)
- **Alcance:** Fase 0 completa (sin comenzar implementación de Fase 1 hasta aprobación explícita de Juan).

---

## 1. Qué se hizo

1. **Inicialización del repositorio y entorno Python 3.12 (`uv`):**
   - Creación de `/home/juang/projects/Milixita` en Git (`main`), [`.gitignore`](.gitignore), [`pyproject.toml`](pyproject.toml) y entorno virtual `.venv` con Python `3.12.13`.
2. **Diseño de arquitectura crítica (Carbon + consolidación Neon):**
   - [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) (derivado de [`docs/arch_draft.md`](docs/arch_draft.md) e integrado con los resultados empíricos de F0.2 y F0.3):
     - Integración verificada de PipeWire `1.6.12` (`library.name = aec/libspa-aec-webrtc` + las 6 claves reales de `libspa-aec-webrtc.so`, ruta limpia hacia el DAC Fifine evitando distorsión del EQ).
     - FSM determinista (`IDLE`, `LISTENING`, `TRANSCRIBING`, `THINKING`, `SPEAKING`, `INTERRUPTED`) con `(turn_id, epoch)` y protocolo de cancelación post-confirmación `< 120 ms`.
     - Protocolo doble WebSocket (`/ws/v1/audio` con cabecera binaria `MLX1` de 24 bytes + `/ws/v1/control` JSON tipado) + REST `/api/v1/*`.
     - Arquitectura vocal separando identidad inmutable (`maple_es_v1`) y 10 estilos interpretativos, detector léxico-gramatical `< 1 ms` + etiqueta `[[STYLE:<id>]]`.
     - Memoria persistente Día Cero: esquema SQLite WAL + FTS5 español + `sqlite-vec` (CPU `MiniLM-L12-v2`), `ContextBudgetGuard` con preservación de prefijo KV cache y versionado `superseded_by` / borrado físico de índices.
     - Orquestación runtime no bloqueante (Fase 5) con slot LLM dedicado para background y `VoicePriorityGate`.
     - Evaluación de UI en Rust (Fase 6): recomendación de Rust puro con `iced` (`wgpu`/Vulkan) + `pipewire-rs` + `rtrb` frente a Tauri 2 (`webkit2gtk-4.1` en Wayland+NVIDIA).
3. **Benchmarks reales en hardware objetivo (Hydrogen F0.2 y F0.3):**
   - [`scripts/bench_llm_moe.py`](scripts/bench_llm_moe.py) → [`docs/bench_llm.md`](docs/bench_llm.md) / [`docs/bench_llm.json`](docs/bench_llm.json): 5 perfiles de `Qwen4-35B-A3B-UD-Q4_K_XL` en español puro (`--cpu-moe`, `--moe-cache-mib`, `--n-cpu-moe`, `--reasoning off`).
   - [`scripts/bench_audio_stack.py`](scripts/bench_audio_stack.py) → [`docs/bench_audio.md`](docs/bench_audio.md) / [`docs/bench_audio.json`](docs/bench_audio.json): Silero VAD v5/v6 ONNX, `faster-whisper-large-v3-turbo` (GPU vs CPU), `Qwen3-TTS-12Hz-1.7B-Base` (normal, susurro, sensual, con muestras `.wav` en [`docs/samples/`](docs/samples/)), `paraphrase-multilingual-MiniLM-L12-v2` en CPU y prueba real de coexistencia simultánea.
   - [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md): consolidado técnico de todas las mediciones.
4. **Trazabilidad, QA interna y revisión cruzada externa:**
   - [`docs/DELEGATIONS.md`](docs/DELEGATIONS.md): registro completo de delegaciones (Neon / Carbon / Hydrogen / Claude Code).
   - **QA interna (`qa-hydrogen`, F0.5):** detectó 3 errores críticos (`trg_facts_ad`/`trg_facts_au` fallando en SQLite 3.53.1 tras soft-delete, búfer `<= 22` caracteres truncando `[[STYLE:explicativa_didactica]]`, y referencia residual `maple_es_anchor_24k.wav`) y 5 menores. Todos corregidos y verificados en ejecución.
   - **Revisión cruzada externa (`claude -p`, F0.6):** señaló la latencia bloqueante del TTS (`RTF 1.73–1.84`), la invalidación del KV prefix cache por bloques dinámicos en el prompt de sistema, la contención CPU (`-t 8` vs `-t 6`), el margen estrecho de VRAM (`1,181 MiB` libres en coexistencia) y la diferencia entre latencia de confirmación VAD y cancelación post-confirmación. Todos integrados en [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## 2. Evidencia de comandos y resultados reales verificados

1. **Benchmark LLM MoE (`scripts/bench_llm_moe.py`):**
   - `/usr/bin/llama-server` (`1.0.0-dev`) falló con `unknown pre-tokenizer type: 'qwen4'`.
   - `/mnt/Datos/llama-qwen4/build/bin/llama-server` (`1.1.1-dev`, build `366`) cargó `Qwen4-35B-A3B-UD-Q4_K_XL` correctamente.
   - **Perfil E (`--cpu-moe --moe-cache-mib 4096 --reasoning off -fa on -c 16384 -ctk q8_0 -ctv q8_0 -t 8`):**
     - Arranque: `2.786 s` | VRAM pico: `8,544 MiB` (`+7,681 MiB`) | RSS pico: `24,693.50 MiB` | RAM delta `free -m`: `+1,327 MiB` | Swap delta: `0 MiB`.
     - Turno 1: `TTFT_content = 1,399.61 ms`, `gen = 55.34 tok/s`. Turno 2 (`cache_n = 276`): `TTFT_content = 417.74 ms`, `gen = 57.95 tok/s`.
   - **Perfil B (`--cpu-moe --moe-cache-mib 2048`):** VRAM pico `6,554 MiB` (`37.79 / 37.64 tok/s`).
2. **Benchmark Audio y Coexistencia (`scripts/bench_audio_stack.py`):**
   - **Silero VAD (`silero-vad==6.3`, CPU ONNX):** exige `512` muestras (`32 ms`); re-encuadre `480->512` media `0.1764 ms`, `p95 = 0.2001 ms`, `+46.52 MiB` RSS, `0 MiB` VRAM.
   - **STT (`faster-whisper-large-v3-turbo`, `language="es"`, `beam_size=1`):** GPU (`int8_float16`) `147.58 ms` media (`p95 = 152.18 ms`, `+1,287 MiB` VRAM) vs CPU (`int8`, 8 hilos) `3,820.14 ms` media (`0 MiB` VRAM). Requiere `nvidia-cublas-cu12` precargado vía `RTLD_GLOBAL` y `av==18.1.1`.
   - **Embeddings (`MiniLM-L12-v2`, CPU, offline):** `11.45 ms` media / `16.34 ms` p95 aislado (`49.36 ms` en coexistencia bajo contención `-t 8`), `+413.24 MiB` RSS, `0 MiB` VRAM.
   - **TTS (`Qwen3-TTS-12Hz-1.7B-Base`, `bfloat16`, `sdpa`):** `+5,826 MiB` VRAM pico (`7,004 MiB` con escritorio), `ASR = 1.0000`, similitud `0.9511–0.9612` (medida con su propio encoder 2048-d), pero **`RTF = 1.7295–1.8394`** y sin streaming nativo (`6,768.96 ms` en 1.ª cláusula). `sample_susurro_raw.wav` demostró que el modelo `base` con referencia modal no susurra (`voiced_frac = 0.694`).
   - **Coexistencia real (LLM Perfil E + STT GPU + TTS GPU + VAD + MiniLM):** `14,792 MiB` VRAM usados / `1,181 MiB` libres (`< 15,000 MiB`), RAM pico `15,804 MiB` (`15.43 GiB` / `62.7 GiB`), Swap `+18 MiB` en carga / `0` thrashing en inferencia, turno E2E pared `9,357.49 ms`.
3. **Validación final de esquema SQLite, triggers FTS5, struct binario y estado GPU (`.venv/bin/python` tras la última edición de `ARCHITECTURE.md`):**
   - Salida real: `FINAL_CHECK: SQLite DDL+triggers OK | MLX1 struct=24 bytes OK | Zero PENDIENTE OK`
   - Verificación post-cierre: `pgrep -af llama-server` vacío (`0` procesos residuales), `nvidia-smi` en `1,063 MiB` usados / `14,910 MiB` libres.

---

## 3. Criterios de aceptación de Fase 0

| Criterio de aceptación | Estado | Evidencia / Matiz honesto |
|---|---|---|
| **1. Presupuesto de recursos medido (`< 15.0 GB VRAM`, `< 48 GB RAM`, sin swapping)** | **Cumplido** | Medido en coexistencia real: `14,792 MiB` VRAM usados / `1,181 MiB` libres y `15.43 GiB` RAM, `0` thrashing swap. *(Matiz: margen estrecho en VRAM para contexto 16k lleno; mitigado con Perfil B `--moe-cache-mib 2048`).* |
| **2. Viabilidad vocal comprobada en español (identidad fija + susurro/sensual)** | **Cumplido con limitación documentada** | Muestras `.wav` reales generadas en [`docs/samples/`](docs/samples/). Español impecable (`ASR = 1.0`), pero se comprobó que `Qwen3-TTS-1.7B-Base` en `qwen-tts==0.1.1` tiene `RTF 1.73–1.84` (no tiempo real) y no susurra desde referencia modal. Queda definido el plan técnico para resolverlo en Fase 3 (`0.6B`/`torch.compile`/`flash-attn`/`CosyVoice2-0.5B` + clip nativo en susurro). |
| **3. Contrato de arquitectura cerrado** | **Cumplido** | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) completo (FSM/barge-in/PipeWire AEC, WebSocket binario+JSON, memoria SQLite+FTS5+vec, orquestador runtime, evaluación Rust `iced` + `pipewire-rs`). |
| **4. Trazabilidad de jerarquía y revisión cruzada** | **Cumplido** | [`docs/DELEGATIONS.md`](docs/DELEGATIONS.md) + auditoría interna `qa-hydrogen` + revisión cruzada externa `claude -p`. |
| **5. Evidencia completa en `ENTREGA.md`** | **Cumplido** | Este documento. |

---

## 4. Dudas abiertas y decisiones requeridas antes de Fase 1 / Fase 3

1. **Referencia vocal base ("Maple" en español):** en F0.3 se usó el perfil sintético femenino local (`docs/samples/ref_maple_es.wav`, `6.75 s`). ¿Te gusta ese timbre base (escuchando `docs/samples/sample_normal.wav`) o prefieres aportar tus propios clips limpios (normal, susurro real, sensual) antes de Fase 3?
2. **Estrategia TTS para bajar de `RTF 1.73` a `< 0.5` con streaming y susurro real:** cuando lleguemos a Fase 2/3, ¿autorizas descargar `Qwen3-TTS-12Hz-0.6B-Base` / `VoiceDesign` o `CosyVoice2-0.5B` (y compilar `flash-attn`) si las optimizaciones sobre `1.7B-Base` (`torch.compile`) no bajan el RTF de `0.5`?
3. **Aprobación para iniciar Fase 1 (Infraestructura):** confirma si procedemos a crear el esqueleto `src/milixita/`, configurar PipeWire AEC (`50-milixita-aec.conf`), levantar el supervisor `llama-server` y construir el servidor FastAPI + WebSocket asíncrono.
