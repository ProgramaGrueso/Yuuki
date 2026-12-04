"""Ensamblador principal (`MilixitaApp`) y punto de entrada CLI (`milixita-server`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI

from milixita.agents.broker import DEFAULT_VOICE_IDLE_NOTIFY_DELAY_S, DelegationBroker
from milixita.agents.cost_guard import TaskQuota
from milixita.agents.registry import TaskRegistry
from milixita.agents.workers import VoicePriorityGate
from milixita.audio.ring_buffer import EpochAudioRingBuffer
from milixita.audio.vad import FakeVADModel, SileroVADWrapper, VoiceActivityPipeline
from milixita.config import LLMProvider, MilixitaSettings, VRAMMode
from milixita.fsm.machine import VoiceStateMachine
from milixita.fsm.turn_controller import TurnController
from milixita.llm.chunker import SpanishClauseChunker
from milixita.llm.llama_server_client import LlamaServerClient
from milixita.llm.prompts import MILIXITA_BASE_SYSTEM_PROMPT
from milixita.llm.supervisor import LlamaServerSupervisor
from milixita.logging_setup import configure_logging, get_logger
from milixita.memory.db import DatabaseManager
from milixita.memory.embeddings import DeterministicHashEmbedder, MiniLMEmbedder
from milixita.memory.service import SQLiteMemoryService
from milixita.server.api import AppRuntime, DEFAULT_HEALTH_INTERVAL_S, create_app
from milixita.server.ws_protocol import PrivacyState, VocalStyleId
from milixita.stt.faster_whisper_engine import DummySTTEngine, FasterWhisperEngine
from milixita.tts.intent_detector import StyleIntentDetector
from milixita.tts.qwen3_tts_engine import DummyTTSEngine, Qwen3TTSEngine


logger = get_logger("app")


class MockLLMClient:
    """Cliente LLM determinista en CPU (0 % GPU) para `--mock-models` y pruebas E2E."""

    def __init__(
        self,
        *,
        response_prefix: str = "Claro, ",
        token_delay_s: float = 0.002,
    ) -> None:
        self.response_prefix = response_prefix
        self.token_delay_s = max(0.0, float(token_delay_s))

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
        temperature: float = 0.7,
    ) -> AsyncIterator[str]:
        del turn_id, epoch, temperature
        user_msg = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_msg = str(msg.get("content", "")).strip()
                break
        reply = (
            f"{self.response_prefix}recibí tu mensaje: {user_msg}."
            if user_msg
            else f"{self.response_prefix}estoy lista para ayudarte en español."
        )
        words = reply.split(" ")
        for idx, word in enumerate(words):
            if cancel_event.is_set():
                return
            tok = word if idx == 0 else f" {word}"
            yield tok
            if self.token_delay_s > 0.0:
                await asyncio.sleep(self.token_delay_s)

    async def complete_once(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        slot_id: int = 1,
        max_tokens: int | None = 512,
        cancel_event: asyncio.Event | None = None,
        response_format: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str:
        del temperature, slot_id, max_tokens, kwargs
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Completación mock cancelada.")
        if response_format is not None:
            return json.dumps(
                {
                    "summary_text": "Resumen consolidado de la sesión en español.",
                    "facts": [],
                },
                ensure_ascii=False,
            )
        last_user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user = str(msg.get("content", "")).strip()
                break
        return f"Resumen en español: {last_user[:160]}"


class MilixitaApp:
    """Orquestador completo del ciclo de vida de servidor, FSM, memoria y agentes."""

    def __init__(
        self,
        settings: MilixitaSettings | None = None,
        *,
        no_llama_supervisor: bool = False,
        session_id: str | None = None,
        stt: Any | None = None,
        llm: Any | None = None,
        tts: Any | None = None,
        embedder: Any | None = None,
        vad_model: Any | None = None,
        health_interval_s: float = DEFAULT_HEALTH_INTERVAL_S,
        voice_idle_notify_delay_s: float = DEFAULT_VOICE_IDLE_NOTIFY_DELAY_S,
        default_quota: TaskQuota | None = None,
    ) -> None:
        self.settings = settings or MilixitaSettings()
        self.no_llama_supervisor = bool(no_llama_supervisor)
        self.session_id = session_id or f"sess-{uuid.uuid4().hex[:10]}"

        self.db = DatabaseManager(self.settings.db_path)
        self.fsm = VoiceStateMachine(initial_style=VocalStyleId(self.settings.default_vocal_style))
        self.gate = VoicePriorityGate(fsm=self.fsm)
        self.registry = TaskRegistry(self.db)

        if embedder is not None:
            resolved_embedder = embedder
        elif self.settings.mock_models:
            resolved_embedder = DeterministicHashEmbedder()
        else:
            resolved_embedder = MiniLMEmbedder(
                model_id=self.settings.embed_model_id,
                local_files_only=True,
            )

        if llm is not None:
            resolved_llm = llm
        elif self.settings.mock_models:
            resolved_llm = MockLLMClient()
        else:
            if (
                self.settings.is_local_llm
                and self.settings.llm_base_url
                and self.settings.llm_base_url.strip()
                and not self.no_llama_supervisor
            ):
                raise ValueError(
                    "En modo local no combines MILIXITA_LLM_BASE_URL con el supervisor automático; "
                    "usa --llm-provider openai_compat o --no-llama-supervisor."
                )
            if self.settings.llm_provider == "deepseek" and not self.settings.effective_llm_api_key:
                raise ValueError(
                    "Falta la clave API para DeepSeek. Exporta DEEPSEEK_API_KEY o "
                    "MILIXITA_LLM_API_KEY antes de iniciar."
                )
            if self.settings.llm_provider == "openai_compat" and not (
                self.settings.llm_base_url and self.settings.llm_base_url.strip()
            ):
                raise ValueError(
                    "Falta la URL base para openai_compat. Configura MILIXITA_LLM_BASE_URL o "
                    "--llm-base-url."
                )
            resolved_llm = LlamaServerClient(settings=self.settings)

        async def _llm_consolidation_extract(prompt: str) -> str:
            return await resolved_llm.complete_once(
                [{"role": "user", "content": prompt}],
                slot_id=1,
                temperature=0.1,
                max_tokens=768,
                response_format={"type": "json_object"},
            )

        self.memory = SQLiteMemoryService(
            self.db,
            embedder=resolved_embedder,
            system_prompt_base=MILIXITA_BASE_SYSTEM_PROMPT,
            n_ctx=self.settings.llama_ctx_size,
            llm_extractor=_llm_consolidation_extract,
            voice_priority_gate=self.gate,
        )

        if stt is not None:
            resolved_stt = stt
        elif self.settings.mock_models:
            resolved_stt = DummySTTEngine()
        else:
            resolved_stt = FasterWhisperEngine(settings=self.settings)

        if tts is not None:
            resolved_tts = tts
        elif self.settings.mock_models:
            resolved_tts = DummyTTSEngine()
        else:
            resolved_tts = Qwen3TTSEngine(settings=self.settings)

        if vad_model is not None:
            resolved_vad = vad_model
        elif self.settings.mock_models:
            resolved_vad = FakeVADModel()
        else:
            resolved_vad = SileroVADWrapper()

        self.vad_pipeline = VoiceActivityPipeline(
            vad=resolved_vad,
            headset_profile=self.settings.headset_profile,
        )
        self.ring_buffer = EpochAudioRingBuffer(initial_epoch=self.fsm.epoch)
        self.style_detector = StyleIntentDetector()

        self.supervisor: LlamaServerSupervisor | None = None
        if not self.settings.mock_models and not self.no_llama_supervisor and self.settings.is_local_llm:
            self.supervisor = LlamaServerSupervisor(settings=self.settings)

        self.broker = DelegationBroker(
            self.db,
            fsm=self.fsm,
            registry=self.registry,
            gate=self.gate,
            allowed_roots=[self.settings.project_root, self.settings.data_dir],
            memory_service=self.memory,
            llm_client=resolved_llm,
            default_quota=default_quota,
            voice_idle_notify_delay_s=voice_idle_notify_delay_s,
        )

        self.turn_controller = TurnController(
            fsm=self.fsm,
            vad_pipeline=self.vad_pipeline,
            ring_buffer=self.ring_buffer,
            stt=resolved_stt,
            llm=resolved_llm,
            tts=resolved_tts,
            memory=self.memory,
            style_detector=self.style_detector,
            chunker_factory=SpanishClauseChunker,
            session_id=self.session_id,
            voice_identity=self.settings.voice_identity,
            privacy=PrivacyState(
                headset_profile=self.settings.headset_profile,
                incognito_session=self.settings.incognito_session,
            ),
            system_prompt_base=MILIXITA_BASE_SYSTEM_PROMPT,
            orchestrator=self.broker,
            emit_audio_levels=True,
            wait_for_playback_drain=not self.settings.mock_models,
        )

        self.runtime = AppRuntime(
            settings=self.settings,
            db=self.db,
            memory=self.memory,
            turn_controller=self.turn_controller,
            broker=self.broker,
            supervisor=self.supervisor,
            health_interval_s=health_interval_s,
            llama_ok_override=(
                True if (self.settings.mock_models or not self.settings.is_local_llm) else None
            ),
        )
        self.app: FastAPI = create_app(self.runtime)
        self.token_path: Path | None = None

    def write_session_token(self) -> Path:
        """Persiste `MILIXITA_SESSION_TOKEN` en `$XDG_RUNTIME_DIR/milixita/session.token` (`0o600`)."""
        self.token_path = self.settings.write_session_token()
        return self.token_path

    async def start(self) -> None:
        """Escribe token efímero, inicia `llama-server` (si aplica) y arranca el runtime."""
        self.write_session_token()
        if self.supervisor is not None:
            await self.supervisor.start()
        logger.info(
            "Sirviendo Yuuki en http://%s:%s (mock_models=%s, llm_provider=%s, llm_model=%s, "
            "session_id=%s, token_file=%s)",
            self.settings.ws_host,
            self.settings.ws_port,
            self.settings.mock_models,
            self.settings.llm_provider,
            self.settings.effective_llm_model,
            self.session_id,
            self.token_path,
        )
        await self.runtime.startup()
        logger.info(
            "Yuuki iniciada en http://%s:%s (mock_models=%s, llm_provider=%s, llm_model=%s, "
            "session_id=%s, token_file=%s)",
            self.settings.ws_host,
            self.settings.ws_port,
            self.settings.mock_models,
            self.settings.llm_provider,
            self.settings.effective_llm_model,
            self.session_id,
            self.token_path,
        )

    async def stop(self) -> None:
        """Detiene limpiamente runtime, cliente LLM, gate y `llama-server`."""
        await self.runtime.shutdown()
        self.gate.close()
        aclose_llm = getattr(self.turn_controller.llm, "aclose", None)
        if callable(aclose_llm):
            await aclose_llm()
        if self.supervisor is not None:
            await self.supervisor.stop()

    async def serve(self) -> None:
        """Ejecuta el servidor Uvicorn sobre loopback hasta recibir señal de apagado."""
        self.write_session_token()
        if self.supervisor is not None:
            await self.supervisor.start()
        logger.info(
            "Sirviendo Yuuki en http://%s:%s (mock_models=%s, llm_provider=%s, llm_model=%s, "
            "session_id=%s, token_file=%s)",
            self.settings.ws_host,
            self.settings.ws_port,
            self.settings.mock_models,
            self.settings.llm_provider,
            self.settings.effective_llm_model,
            self.session_id,
            self.token_path,
        )

        config = uvicorn.Config(
            self.app,
            host=self.settings.ws_host,
            port=self.settings.ws_port,
            log_level="info",
            ws="websockets-sansio",
        )
        server = uvicorn.Server(config)
        try:
            await server.serve()
        finally:
            await self.stop()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parsea argumentos CLI para `milixita-server`."""
    parser = argparse.ArgumentParser(
        prog="milixita-server",
        description="Servidor FastAPI/WebSocket y orquestador runtime de Milixita.",
    )
    parser.add_argument(
        "--mock-models",
        action="store_true",
        help="Usa motores STT/LLM/TTS/Embeddings mock en CPU (0 %% GPU).",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Host de escucha HTTP/WS (por defecto MILIXITA_WS_HOST o 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Puerto de escucha HTTP/WS (por defecto MILIXITA_WS_PORT o 8765).",
    )
    parser.add_argument(
        "--vram-mode",
        choices=("completo", "margen_ampliado", "emergencia"),
        default=None,
        help="Perfil de presupuesto VRAM para llama-server.",
    )
    parser.add_argument(
        "--no-llama-supervisor",
        action="store_true",
        help="No lanza ni gestiona el subproceso llama-server automáticamente.",
    )
    parser.add_argument(
        "--llm-provider",
        choices=("local", "deepseek", "openai_compat"),
        default=None,
        help="Proveedor LLM: local (llama-server), deepseek u openai_compat.",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="Nombre de modelo para peticiones /chat/completions.",
    )
    parser.add_argument(
        "--llm-base-url",
        default=None,
        help="URL base HTTP para proveedores OpenAI-compatible.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Ruta personalizada a la base SQLite WAL.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Nivel de logging estructurado (DEBUG, INFO, WARNING, ERROR).",
    )
    return parser.parse_args(argv)


def build_settings_from_args(args: argparse.Namespace) -> MilixitaSettings:
    """Construye `MilixitaSettings` aplicando overrides CLI sobre variables de entorno."""
    overrides: dict[str, Any] = {}
    if args.mock_models:
        overrides["mock_models"] = True
    if args.host is not None:
        overrides["ws_host"] = args.host
    if args.port is not None:
        overrides["ws_port"] = args.port
    if args.vram_mode is not None:
        vram_mode: VRAMMode = args.vram_mode
        overrides["vram_mode"] = vram_mode
    if args.llm_provider is not None:
        llm_provider: LLMProvider = args.llm_provider
        overrides["llm_provider"] = llm_provider
    if args.llm_model is not None:
        overrides["llm_model"] = args.llm_model
    if args.llm_base_url is not None:
        overrides["llm_base_url"] = args.llm_base_url
    if args.db_path is not None:
        overrides["db_path"] = args.db_path
    return MilixitaSettings(**overrides)


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada CLI `milixita-server`."""
    args = parse_args(argv)
    configure_logging(args.log_level)
    settings = build_settings_from_args(args)
    runner = MilixitaApp(
        settings=settings,
        no_llama_supervisor=bool(args.no_llama_supervisor),
    )
    try:
        asyncio.run(runner.serve())
    except KeyboardInterrupt:
        return 0
    return 0


__all__ = [
    "MilixitaApp",
    "MockLLMClient",
    "build_settings_from_args",
    "main",
    "parse_args",
]


if __name__ == "__main__":
    sys.exit(main())
