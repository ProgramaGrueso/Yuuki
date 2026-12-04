# Registro de Delegaciones — Proyecto Milixita

Toda delegación sigue la matriz obligatoria de enrutamiento:
- **Neon** (Orquestador principal): coordinación, división de tareas, integración, validación final y comunicación directa con el usuario.
- **Carbon** (`specialist-carbon`, modelo `pro`): arquitectura compleja, concurrencia crítica, depuración difícil, refactorización extensa.
- **Hydrogen** (`research-hydrogen`, `impl-hydrogen`, `qa-hydrogen`, modelo `flash`): investigación, pruebas de modelos, implementación delimitada, revisión independiente y validación.

> **Nota de mapeo de modelos:** La jerarquía sigue la nomenclatura del proyecto (**Neon / Carbon / Hydrogen**). En la plataforma `invoke_subagent`, `Carbon` se ejecuta sobre `pro` y `Hydrogen` sobre `flash`. La revisión interna de coherencia (`F0.5`) fue realizada por `qa-hydrogen` (`flash`), y la **revisión cruzada externa obligatoria (`F0.6`)** por **Claude Code** (`claude -p`), cumpliendo la regla global de no depender únicamente del modelo productor.

| Fecha | ID Tarea | Rol | Subagente | Modelo real | Rama / Workspace | Motivo de asignación | Estado / Resultado |
|---|---|---|---|---|---|---|---|
| 2026-12-04 | F0.1 | Neon (Orquestador) | Principal | Neon | `main` | Inicialización del repositorio, coordinación de Fase 0, integración y entrega | Completada |
| 2026-12-04 | F0.4 | Carbon (Especialista) | `specialist-carbon` | `pro` | `main` (`docs/arch_draft.md`) | Diseño crítico: máquina de estados/barge-in/AEC, WebSocket, identidad vocal + 10 estilos, memoria SQLite+vec+FTS5, orquestador runtime y UI Rust | Completada (`docs/arch_draft.md`, 1053 líneas, DDL y struct validados) |
| 2026-12-04 | F0.2 | Hydrogen (Investigación) | `research-hydrogen` | `flash` | `main` (`scripts/bench_llm_moe.py`, `docs/bench_llm.md`) | Benchmark real de `llama-server` MoE (`Qwen4-35B-A3B`) midiendo VRAM, RAM, TTFT y tok/s en español puro | Completada (Perfil E ganador: 8544 MiB VRAM, 55-58 tok/s, TTFT T2 418 ms) |
| 2026-12-04 | F0.3 | Hydrogen (Investigación) | `research-hydrogen` | `flash` | `main` (`scripts/bench_audio_stack.py`, `docs/bench_audio.md`, `docs/samples/`) | Benchmark real de Silero VAD, Faster-Whisper (GPU vs CPU), TTS expresivo en español (normal/susurro/sensual) y prueba de coexistencia real LLM+STT+TTS+Embeddings | Completada (coexistencia 14,792 MiB VRAM; TTS RTF ~1.73-1.84 sin streaming nativo; `chatterbox` incompatible en mismo venv) |
| 2026-12-04 | F0.5 | Hydrogen (QA/Validación) | `qa-hydrogen` | `flash` | `main` | Revisión interna independiente de coherencia numérica, DDL, contratos y criterios de aceptación | Completada (3 hallazgos críticos detectados y corregidos por Neon en `ARCHITECTURE.md`) |
| 2026-12-04 | F0.6 | Revisor Cruzado Externo | `claude` CLI | Claude Code | `main` (solo lectura) | Auditoría externa independiente de `ARCHITECTURE.md`, `BENCHMARKS.md` y `DELEGATIONS.md` | Completada (8 observaciones integradas en `ARCHITECTURE.md` y `ENTREGA.md`) |
| 2026-12-04 | F1.1 | Hydrogen (Implementación) | `impl-hydrogen` | `flash` | `main` (`src/milixita/*`, `scripts/setup_pipewire_aec.py`, `scripts/check_gpu_free.py`, `tests/unit/*`) | Fase 1: `config.py`, `logging_setup.py`, `ws_protocol.py` (`MLX1` + sobres JSON), `supervisor.py`, `pipewire_aec.py`, guardia GPU y pruebas unitarias | Completada (`23 passed` en `pytest`) |
| 2026-12-04 | F4.1 | Hydrogen (Implementación) | `impl-hydrogen` | `flash` | `main` (`src/milixita/memory/*`, `tests/...`) | Fase 4: memoria persistente multicapa SQLite WAL + FTS5 + `sqlite-vec` (MiniLM CPU), `HybridRetriever`, `ContextBudgetGuard`, obsolescencia y consolidación | En progreso |
