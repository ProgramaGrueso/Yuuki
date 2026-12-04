# Yuuki

**Tu asistente empática y calurosa, 100 % local (conversa contigo por voz).**

Yuuki es una asistente personal conversacional en español para escritorio Linux, diseñada para priorizar privacidad, baja latencia y naturalidad al hablar. Combina detección de actividad de voz en tiempo real, interrupción inmediata (*barge-in*), síntesis de voz con identidad constante y 10 estilos expresivos, memoria persistente en SQLite y una interfaz nativa en Rust sobre PipeWire.

---

## Características principales

- **Conversación por voz bidireccional 100 % local:** captura y reproducción de audio en tiempo real mediante PipeWire (`rtrb` lock-free en Rust), Silero VAD local en CPU, STT con `faster-whisper-large-v3-turbo` y LLM local vía `llama.cpp` (`llama-server`).
- **Interrupción instantánea (*barge-in*):** cancelación determinista del audio de salida (`fade-out` de 5 ms por `epoch`) y cierre inmediato del stream SSE del LLM cuando hablas o pulsas `Esc`.
- **Identidad vocal constante y 10 estilos expresivos:** voz femenina cálida en español sobre `Qwen3-TTS-12Hz-1.7B-Base` (acelerada con `torch.compile`) con cambio en caliente entre `normal`, `calida_cercana`, `sensual`, `susurro`, `seria`, `profesional`, `alegre`, `tranquila`, `preocupacion` y `explicativa_didactica`.
- **Memoria persistente multicapa desde el día cero:** SQLite en modo WAL con índice léxico FTS5 para español, búsqueda vectorial con `sqlite-vec` + embeddings CPU (`paraphrase-multilingual-MiniLM-L12-v2`), fusión híbrida RRF, consolidación automática de hechos con versionado (`superseded_by`) y modo incógnito.
- **Orquestación asíncrona no bloqueante:** ejecución de tareas en segundo plano con prioridad absoluta para la conversación de voz (`VoicePriorityGate`).
- **Interfaz nativa Linux en Rust:** aplicación de escritorio en `iced 0.14` con protocolo binario `MLX1` de baja sobrecarga y WebSockets autenticados en loopback (`127.0.0.1`).

---

## Arquitectura resumida

```text
Micrófono / Altavoz (PipeWire, Rust milixita-audio + rtrb)
        │  Frames binarios MLX1 + control JSON (/ws/v1/audio, /ws/v1/control)
        ▼
Backend FastAPI / TurnController (Python 3.12)
  ├── VAD: Silero VAD ONNX (CPU, 512 muestras / 32 ms)
  ├── STT: faster-whisper-large-v3-turbo (CUDA int8_float16)
  ├── LLM: llama-server local (por defecto) o API OpenAI-compatible opcional
  ├── TTS: Qwen3-TTS-12Hz-1.7B-Base (CUDA bfloat16 + torch.compile)
  └── Memoria: SQLite WAL + FTS5 + sqlite-vec (CPU MiniLM-L12-v2)
```

Documentación técnica detallada:
- [Arquitectura del sistema](docs/ARCHITECTURE.md)
- [Benchmarks reales de LLM, STT y TTS](docs/BENCHMARKS.md)

---

## Requisitos

- **Sistema operativo:** Linux con PipeWire (probado en CachyOS / Wayland).
- **Para modo 100 % local con GPU:**
  - GPU NVIDIA (hardware de referencia: RTX 4070 Ti SUPER 16 GB VRAM) + 64 GB RAM + `llama-server` (`llama.cpp` compilado con soporte CUDA y modelo GGUF).
- **Dependencias de compilación y entorno:**
  - Python `3.12` (recomendado [`uv`](https://docs.astral.sh/uv/)).
  - Toolchain de Rust (`cargo`, `rustc`) y cabeceras de desarrollo de PipeWire / `clang` para compilar `milixita-audio`.

---

## Instalación

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/ProgramaGrueso/Yuuki.git
   cd Yuuki
   ```

2. **Crear el entorno Python e instalar el paquete:**
   ```bash
   uv venv .venv --python 3.12
   uv pip install --python .venv/bin/python -e ".[dev]"
   ```
   *(Para inferencia local en GPU añade en `.venv` los motores de audio y embeddings: `faster-whisper`, `qwen-tts`, `torch`, `sentence-transformers`, `onnxruntime`, `nvidia-cublas-cu12`.)*

3. **Compilar la interfaz de escritorio Rust (`--release`):**
   ```bash
   CARGO_BUILD_JOBS=6 cargo build --release --manifest-path ui/Cargo.toml
   ```

4. **Configurar variables de entorno:**
   ```bash
   cp .env.example .env
   ```
   Edita `.env` con la ruta a tu binario `llama-server` y tu modelo `.gguf`. El script `./scripts/milixita-start.sh` carga `.env` automáticamente al arrancar (si ejecutas `milixita-server` directamente sin el script, exporta antes esas variables en tu shell). El archivo `.env` está incluido en `.gitignore` para evitar subir rutas locales o claves API.

---

## Formas de ejecución

### 1. Modo 100 % local (por defecto, privacidad total)

Arranca el servidor local (`llama-server` + STT + TTS + memoria) junto con la interfaz gráfica Rust:

```bash
./scripts/milixita-start.sh
```

Si necesitas dejar más margen libre de VRAM para otras aplicaciones gráficas:

```bash
./scripts/milixita-start.sh --vram-mode margen_ampliado
```

### 2. Modo de prueba con DeepSeek u otro proveedor OpenAI-compatible (opcional)

Para personas que quieran probar Yuuki sin descargar un modelo LLM grande ni levantar `llama-server` localmente, puedes delegar únicamente la generación de texto a DeepSeek o a cualquier endpoint compatible con `/v1/chat/completions`:

```bash
DEEPSEEK_API_KEY="sk-tu-clave" ./scripts/milixita-start.sh --llm-provider deepseek
```

O con un proveedor OpenAI-compatible genérico:

```bash
MILIXITA_LLM_API_KEY="sk-tu-clave" ./scripts/milixita-start.sh \
  --llm-provider openai_compat \
  --llm-base-url "https://api.tu-proveedor.com/v1" \
  --llm-model "nombre-del-modelo"
```

> **Nota sobre privacidad y latencia:** en modo externo, tus transcripciones y los recuerdos recuperados de la memoria se envían a la API configurada (deja de ser 100 % local para el LLM, aunque STT, TTS y SQLite siguen ejecutándose localmente). Para conversar por voz con baja latencia se recomienda `deepseek-chat` frente a modelos *reasoner*.

### 3. Modo demostración sin GPU (`0 % GPU`)

Permite probar la interfaz, la base de memoria, los WebSockets y el flujo conversacional sin modelos pesados en GPU:

```bash
./scripts/milixita-start.sh --mock-models
```

Añade `--no-audio` si ejecutas en un entorno sin demonio PipeWire activo (solo chat de texto).

---

## Configuración de audio (auriculares vs altavoces)

- **Con auriculares (recomendado):** activa `MILIXITA_HEADSET_PROFILE=true` en `.env` para evitar supresiones innecesarias por eco acústico.
- **Con altavoces:** instala el filtro de cancelación de eco WebRTC de PipeWire incluido:
  ```bash
  .venv/bin/python scripts/setup_pipewire_aec.py --install --restart-pipewire
  ```

---

## Pruebas automatizadas

- **Suite Python completa (CPU / mock, `0 % GPU`):**
  ```bash
  .venv/bin/pytest -v
  ```
- **Workspace Rust (`milixita-proto`, `milixita-audio`, `milixita-ui`):**
  ```bash
  CARGO_BUILD_JOBS=6 cargo test --workspace --manifest-path ui/Cargo.toml
  ```

---

## Licencia

Este proyecto se distribuye bajo la licencia [MIT](LICENSE).
