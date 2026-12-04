"""Servidor FastAPI + doble WebSocket (`/ws/v1/audio`, `/ws/v1/control`) + REST `/api/v1/*`."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import inspect
import json
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlparse

import numpy as np
import psutil
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from milixita.agents.broker import DelegationBroker
from milixita.audio.types import AudioFrame
from milixita.audio.vad import VAD_FRAME_SAMPLES, VAD_SAMPLE_RATE
from milixita.config import MilixitaSettings
from milixita.fsm.states import BargeInTrigger
from milixita.fsm.turn_controller import TurnController
from milixita.logging_setup import get_logger
from milixita.memory.db import DatabaseManager
from milixita.memory.embeddings import DeterministicHashEmbedder
from milixita.memory.service import SQLiteMemoryService
from milixita.server.ws_protocol import (
    AgentCancelTaskPayload,
    AgentDispatchTaskPayload,
    AgentQueryTasksPayload,
    AudioFlags,
    AudioFrameError,
    AudioSampleFormat,
    AudioStreamType,
    ChatSendTextPayload,
    ControlEnvelope,
    FactCategory,
    MemoryCorrectFactPayload,
    MemoryDeleteFactPayload,
    MemoryForgetTopicPayload,
    MemoryMutatedPayload,
    MemoryQueryPayload,
    MemoryUpsertFactPayload,
    PrivacySetPayload,
    SessionHelloAckPayload,
    SessionHelloPayload,
    SystemErrorPayload,
    SystemHealthPayload,
    VoiceBargeInPayload,
    VoicePttActionPayload,
    VoiceSetStylePayload,
    make_envelope,
    pack_audio_frame,
    unpack_audio_frame,
)


logger = get_logger("server.api")

DEFAULT_HEALTH_INTERVAL_S: float = 5.0
MAX_CONTROL_MESSAGE_BYTES: int = 262_144
AUDIO_ERROR_RATE_LIMIT_S: float = 1.0
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_allowed_ws_origin(origin: str | None) -> bool:
    """Permite clientes nativos sin cabecera `Origin` o orígenes loopback locales."""
    if origin is None or not origin.strip():
        return True
    parsed = urlparse(origin.strip())
    host = (parsed.hostname or "").casefold()
    return host in _LOOPBACK_HOSTS


class MemoryImportFactItem(BaseModel):
    """Elemento individual de hecho para `POST /api/v1/memory/import`."""

    fact_key: str
    category: FactCategory = FactCategory.OTRO
    content: str
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    subject: str = "usuario"


class MemoryImportPayload(BaseModel):
    """Carga JSON aceptada por `POST /api/v1/memory/import`."""

    facts: list[MemoryImportFactItem] = Field(default_factory=list, max_length=500)


def _extract_token(
    authorization: str | None,
    x_milixita_token: str | None,
    query_token: str | None,
) -> str | None:
    if authorization:
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].casefold() == "bearer" and parts[1].strip():
            return parts[1].strip()
    if x_milixita_token and x_milixita_token.strip():
        return x_milixita_token.strip()
    if query_token and query_token.strip():
        return query_token.strip()
    return None


def _tokens_match(provided: str | None, expected: str) -> bool:
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _map_barge_in_reason(reason: str) -> BargeInTrigger:
    if reason == "local_vad":
        return BargeInTrigger.VOICE
    if reason == "hotkey":
        return BargeInTrigger.HOTKEY
    return BargeInTrigger.UI_STOP


def _f32_to_s16le(payload: memoryview) -> bytes:
    arr = np.frombuffer(payload, dtype="<f4")
    clipped = np.clip(arr, -1.0, 1.0)
    return np.rint(clipped * 32767.0).astype("<i2").tobytes()


@dataclass(slots=True)
class AppRuntime:
    """Estado compartido del servidor FastAPI, FSM, memoria y orquestación multiagente."""

    settings: MilixitaSettings
    db: DatabaseManager
    memory: SQLiteMemoryService
    turn_controller: TurnController
    broker: DelegationBroker
    supervisor: Any | None = None
    audio_mode: Literal["backend_owns", "ui_owns"] = "ui_owns"
    health_interval_s: float = DEFAULT_HEALTH_INTERVAL_S
    llama_ok_override: bool | None = None
    stt_ok: bool = True
    tts_ok: bool = True
    context_usage_ratio: float = 0.0
    control_clients: set[WebSocket] = field(default_factory=set)
    audio_clients: set[WebSocket] = field(default_factory=set)
    _health_task: asyncio.Task[None] | None = None
    _started: bool = False
    _callbacks_attached: bool = False

    @property
    def session_token(self) -> str:
        """Token efímero de sesión (`MILIXITA_SESSION_TOKEN`)."""
        return self.settings.session_token

    def attach_callbacks(self) -> None:
        """Conecta callbacks de `TurnController` y `DelegationBroker` hacia WebSockets."""
        if self._callbacks_attached:
            return

        prev_ctrl = self.turn_controller._on_control_event
        prev_audio = self.turn_controller._on_tts_audio
        prev_task_update = self.broker.on_task_update
        prev_voice_notify = self.broker.on_voice_notify

        async def _control_dispatch(env: ControlEnvelope) -> None:
            if prev_ctrl is not None:
                res = prev_ctrl(env)
                if inspect.isawaitable(res):
                    await res
            await self.broadcast_control(env)

        async def _audio_dispatch(frame: AudioFrame) -> None:
            if prev_audio is not None:
                res = prev_audio(frame)
                if inspect.isawaitable(res):
                    await res
            await self.broadcast_tts_audio(frame)

        async def _broker_task_update(env: ControlEnvelope) -> None:
            if prev_task_update is not None:
                res = prev_task_update(env)
                if inspect.isawaitable(res):
                    await res
            await self.broadcast_control(env)

        def _broker_voice_notify(notice_es: str) -> None:
            if prev_voice_notify is not None:
                prev_voice_notify(notice_es)
            self.turn_controller.speak_notice(notice_es)

        self.turn_controller._on_control_event = _control_dispatch
        self.turn_controller._on_tts_audio = _audio_dispatch
        if self.turn_controller.orchestrator is None:
            self.turn_controller.orchestrator = self.broker
        self.broker.on_task_update = _broker_task_update
        if prev_voice_notify is None:
            self.broker.on_voice_notify = _broker_voice_notify

        self._callbacks_attached = True

    async def startup(self) -> None:
        """Inicializa SQLite, sesión, broker, worker de consolidación y heartbeat."""
        if self._started:
            return
        self.attach_callbacks()
        await self.memory.initialize_async()

        existing = await self.memory.get_session(self.turn_controller.session_id)
        if existing is None:
            await self.memory.create_session(
                self.turn_controller.session_id,
                active_voice_identity=self.turn_controller.voice_identity,
                active_vocal_style=self.turn_controller.fsm.vocal_style.value,
                incognito=self.turn_controller.privacy.incognito_session,
            )

        await self.broker.registry.load_from_db(mark_stale_failed=True)
        self.memory.start_background_worker()
        self.broker.start()

        if self.health_interval_s > 0.0:
            self._health_task = asyncio.create_task(
                self._health_heartbeat_loop(),
                name="milixita-health-heartbeat",
            )
        self._started = True

    async def shutdown(self) -> None:
        """Apaga limpiamente heartbeat, broker, turno activo, consolidación y BD."""
        if not self._started:
            return
        self._started = False

        if self._health_task is not None:
            self._health_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._health_task
            self._health_task = None

        await self.broker.stop()
        await self.turn_controller.close()
        await self.memory.close()

    async def broadcast_control(self, envelope: ControlEnvelope) -> None:
        """Difunde un `ControlEnvelope` JSON a todos los clientes de `/ws/v1/control`."""
        if not self.control_clients:
            return
        raw = envelope.model_dump_json()
        stale: list[WebSocket] = []
        for ws in list(self.control_clients):
            try:
                await ws.send_text(raw)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.control_clients.discard(ws)

    async def send_control_to(self, ws: WebSocket, envelope: ControlEnvelope) -> None:
        """Envía un `ControlEnvelope` JSON a un cliente WebSocket específico."""
        await ws.send_text(envelope.model_dump_json())

    async def broadcast_tts_audio(self, frame: AudioFrame) -> None:
        """Empaqueta `TTS_PCM_OUT` (`MLX1`) y lo difunde por `/ws/v1/audio`."""
        if not self.audio_clients:
            return
        if not self.turn_controller.accepts_epoch(frame.epoch):
            return
        flags = AudioFlags.FIRST_CHUNK if frame.seq == 0 else AudioFlags.NONE
        packet = pack_audio_frame(
            AudioStreamType.TTS_PCM_OUT,
            AudioSampleFormat.PCM_S16LE,
            frame.pcm_s16le,
            epoch=frame.epoch,
            turn_id=frame.turn_id,
            seq=frame.seq,
            sample_rate=frame.sample_rate,
            channels=1,
            flags=flags,
        )
        stale: list[WebSocket] = []
        for ws in list(self.audio_clients):
            try:
                await ws.send_bytes(packet)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.audio_clients.discard(ws)

    async def build_system_health(self) -> SystemHealthPayload:
        """Recopila estado de servicios y uso de RAM (`psutil`, 0 % GPU)."""
        ram_used_mib = int(psutil.virtual_memory().used // (1024 * 1024))
        if self.llama_ok_override is not None:
            llama_ok = bool(self.llama_ok_override)
        elif self.supervisor is not None:
            try:
                health = await self.supervisor.health()
                llama_ok = bool(health.get("ok", False))
            except Exception:
                llama_ok = False
        else:
            llama_ok = self.turn_controller.llm is not None

        return SystemHealthPayload(
            llama_server_ok=llama_ok,
            stt_ok=bool(self.stt_ok and self.turn_controller.stt is not None),
            tts_ok=bool(self.tts_ok and self.turn_controller.tts is not None),
            vram_used_mib=None,
            vram_total_mib=0,
            ram_used_mib=max(0, ram_used_mib),
            context_usage_ratio=max(0.0, float(self.context_usage_ratio)),
        )

    async def _health_heartbeat_loop(self) -> None:
        while True:
            await asyncio.sleep(self.health_interval_s)
            if not self.control_clients:
                continue
            try:
                health = await self.build_system_health()
                env = make_envelope(
                    "system.health",
                    health,
                    epoch=self.turn_controller.active_epoch,
                    turn_id=self.turn_controller.active_turn_id,
                )
                await self.broadcast_control(env)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Error emitiendo heartbeat system.health: %s", exc)


async def _handle_control_message(
    runtime: AppRuntime,
    websocket: WebSocket,
    envelope: ControlEnvelope,
) -> None:
    msg_type = envelope.type
    tc = runtime.turn_controller
    epoch = tc.active_epoch
    turn_id = tc.active_turn_id

    if msg_type == "session.hello":
        payload = SessionHelloPayload.model_validate(envelope.payload)
        runtime.audio_mode = payload.audio_mode
        ack = SessionHelloAckPayload(
            session_id=tc.session_id,
            audio_mode=runtime.audio_mode,
            voice_identity=tc.voice_identity,
            vocal_style=tc.fsm.vocal_style,
            fsm_state=tc.state,
            privacy=tc.privacy.model_copy(),
            vram_profile=runtime.settings.vram_mode,
        )
        await runtime.send_control_to(
            websocket,
            make_envelope("session.hello_ack", ack, epoch=epoch, turn_id=turn_id),
        )
        return

    if msg_type == "voice.barge_in":
        payload = VoiceBargeInPayload.model_validate(envelope.payload)
        await tc.trigger_barge_in(
            _map_barge_in_reason(payload.reason),
            preserve_listening=payload.preserve_listening,
        )
        return

    if msg_type == "voice.set_style":
        payload = VoiceSetStylePayload.model_validate(envelope.payload)
        await tc.set_vocal_style(payload.style_id, trigger="ui_manual")
        if payload.persist_default:
            await runtime.memory.update_vocal_style(
                tc.voice_identity,
                payload.style_id.value,
                persist_default=True,
            )
        return

    if msg_type == "voice.ptt_action":
        payload = VoicePttActionPayload.model_validate(envelope.payload)
        await tc.handle_ptt_action(payload.action)
        return

    if msg_type == "chat.send_text":
        payload = ChatSendTextPayload.model_validate(envelope.payload)
        tc.submit_text_turn(payload.text, speak_response=payload.speak_response)
        return

    if msg_type == "privacy.set":
        payload = PrivacySetPayload.model_validate(envelope.payload)
        updated = await tc.update_privacy(payload)
        if payload.incognito_session is not None:
            await runtime.memory.set_incognito(tc.session_id, updated.incognito_session)
        return

    if msg_type == "memory.query":
        payload = MemoryQueryPayload.model_validate(envelope.payload)
        result = await runtime.memory.handle_memory_query(payload)
        await runtime.send_control_to(
            websocket,
            make_envelope("memory.list_result", result, epoch=epoch, turn_id=turn_id),
        )
        return

    if msg_type == "memory.upsert_fact":
        payload = MemoryUpsertFactPayload.model_validate(envelope.payload)
        upsert_res = await runtime.memory.upsert_fact_detailed(
            payload.fact_key,
            payload.category,
            payload.content,
            confidence=payload.confidence,
            source_session_id=tc.session_id,
        )
        if upsert_res.fact is not None:
            action: Literal["inserted", "superseded"] = (
                "superseded" if upsert_res.superseded_fact_ids else "inserted"
            )
            sup_id = (
                upsert_res.superseded_fact_ids[0]
                if upsert_res.superseded_fact_ids
                else None
            )
            await runtime.broadcast_control(
                make_envelope(
                    "memory.mutated",
                    MemoryMutatedPayload(
                        action=action,
                        fact=upsert_res.fact,
                        fact_id=upsert_res.fact.id,
                        superseded_fact_id=sup_id,
                    ),
                    epoch=epoch,
                    turn_id=turn_id,
                )
            )
        return

    if msg_type == "memory.correct_fact":
        payload = MemoryCorrectFactPayload.model_validate(envelope.payload)
        corrected = await runtime.memory.correct_fact(
            payload.fact_id,
            payload.new_content,
            payload.new_category,
        )
        await runtime.broadcast_control(
            make_envelope(
                "memory.mutated",
                MemoryMutatedPayload(
                    action="superseded",
                    fact=corrected,
                    fact_id=corrected.id,
                    superseded_fact_id=payload.fact_id,
                ),
                epoch=epoch,
                turn_id=turn_id,
            )
        )
        return

    if msg_type == "memory.delete_fact":
        payload = MemoryDeleteFactPayload.model_validate(envelope.payload)
        deleted = await runtime.memory.delete_fact(
            payload.fact_id,
            hard_purge_index=payload.hard_purge_index,
        )
        if deleted:
            await runtime.broadcast_control(
                make_envelope(
                    "memory.mutated",
                    MemoryMutatedPayload(
                        action="deleted",
                        fact=None,
                        fact_id=payload.fact_id,
                    ),
                    epoch=epoch,
                    turn_id=turn_id,
                )
            )
        return

    if msg_type == "memory.forget_topic":
        payload = MemoryForgetTopicPayload.model_validate(envelope.payload)
        deleted_ids = await runtime.memory.forget_topic(payload.topic_query)
        for fid in deleted_ids:
            await runtime.broadcast_control(
                make_envelope(
                    "memory.mutated",
                    MemoryMutatedPayload(
                        action="deleted",
                        fact=None,
                        fact_id=fid,
                    ),
                    epoch=epoch,
                    turn_id=turn_id,
                )
            )
        return

    if msg_type == "agent.query_tasks":
        payload = AgentQueryTasksPayload.model_validate(envelope.payload)
        dtos = runtime.broker.registry.query_dtos(
            include_finished=payload.include_finished,
            limit=payload.limit,
        )
        for dto in dtos:
            await runtime.send_control_to(
                websocket,
                make_envelope("agent.task_update", dto, epoch=epoch, turn_id=turn_id),
            )
        return

    if msg_type == "agent.cancel_task":
        payload = AgentCancelTaskPayload.model_validate(envelope.payload)
        cancelled = await runtime.broker.cancel_task(payload.task_id)
        if not cancelled:
            await runtime.send_control_to(
                websocket,
                make_envelope(
                    "system.error",
                    SystemErrorPayload(
                        code="task_not_cancellable",
                        severity="warn",
                        message_es=f"No se pudo cancelar la tarea '{payload.task_id}' (inexistente o ya finalizada).",
                        recoverable=True,
                    ),
                    epoch=epoch,
                    turn_id=turn_id,
                ),
            )
        return

    if msg_type == "agent.dispatch_task":
        payload = AgentDispatchTaskPayload.model_validate(envelope.payload)
        spec_str = (
            json.dumps(payload.spec_json, ensure_ascii=False)
            if isinstance(payload.spec_json, dict)
            else payload.spec_json
        )
        await runtime.broker.dispatch_task(
            tc.session_id,
            tc.active_turn_id,
            payload.title,
            spec_str,
            agent_role=payload.agent_role,
            model_target=payload.model_target,
            priority=payload.priority,
            notify_by_voice=payload.notify_by_voice,
        )
        return

    await runtime.send_control_to(
        websocket,
        make_envelope(
            "system.error",
            SystemErrorPayload(
                code="unknown_message_type",
                severity="warn",
                message_es=f"Tipo de mensaje no soportado: '{msg_type}'.",
                recoverable=True,
            ),
            epoch=epoch,
            turn_id=turn_id,
        ),
    )


def create_app(
    runtime: AppRuntime | None = None,
    *,
    settings: MilixitaSettings | None = None,
    db: DatabaseManager | None = None,
    memory: SQLiteMemoryService | None = None,
    turn_controller: TurnController | None = None,
    broker: DelegationBroker | None = None,
    supervisor: Any | None = None,
    health_interval_s: float = DEFAULT_HEALTH_INTERVAL_S,
    llama_ok_override: bool | None = None,
) -> FastAPI:
    """Construye la aplicación FastAPI completa con `/ws/v1/audio`, `/ws/v1/control` y `/api/v1/*`."""
    if runtime is None:
        resolved_settings = settings or MilixitaSettings()
        resolved_db = db or DatabaseManager(resolved_settings.db_path)
        resolved_memory = memory or SQLiteMemoryService(
            resolved_db,
            embedder=DeterministicHashEmbedder(),
            n_ctx=resolved_settings.llama_ctx_size,
        )
        resolved_tc = turn_controller or TurnController(
            memory=resolved_memory,
            voice_identity=resolved_settings.voice_identity,
        )
        resolved_broker = broker or DelegationBroker(
            resolved_db,
            fsm=resolved_tc.fsm,
            allowed_roots=[resolved_settings.project_root, resolved_settings.data_dir],
            memory_service=resolved_memory,
            llm_client=resolved_tc.llm,
        )
        runtime = AppRuntime(
            settings=resolved_settings,
            db=resolved_db,
            memory=resolved_memory,
            turn_controller=resolved_tc,
            broker=resolved_broker,
            supervisor=supervisor,
            health_interval_s=health_interval_s,
            llama_ok_override=llama_ok_override,
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await runtime.startup()
        try:
            yield
        finally:
            await runtime.shutdown()

    app = FastAPI(
        title="Milixita Runtime API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.runtime = runtime

    async def _require_rest_auth(
        request: Request,
        authorization: str | None = Header(default=None),
        x_milixita_token: str | None = Header(default=None, alias="X-Milixita-Token"),
        token: str | None = Query(default=None),
    ) -> None:
        del request
        provided = _extract_token(authorization, x_milixita_token, token)
        if provided is None:
            raise HTTPException(
                status_code=401,
                detail="Autenticación requerida: falta MILIXITA_SESSION_TOKEN.",
            )
        if not _tokens_match(provided, runtime.session_token):
            raise HTTPException(
                status_code=403,
                detail="Token de sesión inválido.",
            )

    @app.websocket("/ws/v1/audio")
    async def ws_audio(websocket: WebSocket) -> None:
        if not _is_allowed_ws_origin(websocket.headers.get("origin")):
            await websocket.accept()
            await websocket.close(code=1008, reason="Origen WebSocket no permitido")
            return
        provided = _extract_token(
            websocket.headers.get("authorization"),
            websocket.headers.get("x-milixita-token"),
            websocket.query_params.get("token"),
        )
        if not _tokens_match(provided, runtime.session_token):
            await websocket.accept()
            await websocket.close(code=1008, reason="Token de sesión inválido")
            return

        await websocket.accept()
        runtime.audio_clients.add(websocket)
        last_audio_error_at = 0.0

        async def _send_audio_error_rate_limited(code: str, message_es: str) -> None:
            nonlocal last_audio_error_at
            now = time.monotonic()
            if (now - last_audio_error_at) < AUDIO_ERROR_RATE_LIMIT_S:
                return
            last_audio_error_at = now
            await runtime.broadcast_control(
                make_envelope(
                    "system.error",
                    SystemErrorPayload(
                        code=code,
                        severity="warn",
                        message_es=message_es,
                        recoverable=True,
                    ),
                    epoch=runtime.turn_controller.active_epoch,
                    turn_id=runtime.turn_controller.active_turn_id,
                )
            )

        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                raw_bytes = msg.get("bytes")
                if raw_bytes is None:
                    await _send_audio_error_rate_limited(
                        "audio_binary_only",
                        "El canal /ws/v1/audio solo acepta tramas binarias MLX1.",
                    )
                    continue

                try:
                    header, payload = unpack_audio_frame(raw_bytes)
                except AudioFrameError as exc:
                    await _send_audio_error_rate_limited(
                        "invalid_mlx1_frame",
                        f"Trama binaria MLX1 inválida: {exc}",
                    )
                    continue

                if header.stream_type is not AudioStreamType.MIC_PCM_IN:
                    continue

                if header.sample_format is AudioSampleFormat.PCM_F32LE:
                    pcm_s16le = _f32_to_s16le(payload)
                else:
                    pcm_s16le = payload.tobytes()

                chunk_bytes = VAD_FRAME_SAMPLES * 2
                if header.sample_rate == VAD_SAMPLE_RATE and len(pcm_s16le) % chunk_bytes == 0 and len(pcm_s16le) > 0:
                    seq = header.seq
                    for offset in range(0, len(pcm_s16le), chunk_bytes):
                        frame = AudioFrame(
                            pcm_s16le=pcm_s16le[offset : offset + chunk_bytes],
                            sample_rate=header.sample_rate,
                            turn_id=header.turn_id,
                            epoch=header.epoch,
                            seq=seq,
                        )
                        seq += 1
                        await runtime.turn_controller.process_audio_frame(frame)
                elif pcm_s16le:
                    await _send_audio_error_rate_limited(
                        "invalid_mic_frame_size",
                        (
                            f"MIC_PCM_IN debe alinearse a {VAD_FRAME_SAMPLES} muestras @ "
                            f"{VAD_SAMPLE_RATE} Hz."
                        ),
                    )
        except WebSocketDisconnect:
            pass
        finally:
            runtime.audio_clients.discard(websocket)

    @app.websocket("/ws/v1/control")
    async def ws_control(websocket: WebSocket) -> None:
        if not _is_allowed_ws_origin(websocket.headers.get("origin")):
            await websocket.accept()
            await websocket.close(code=1008, reason="Origen WebSocket no permitido")
            return
        provided = _extract_token(
            websocket.headers.get("authorization"),
            websocket.headers.get("x-milixita-token"),
            websocket.query_params.get("token"),
        )
        if not _tokens_match(provided, runtime.session_token):
            await websocket.accept()
            await websocket.close(code=1008, reason="Token de sesión inválido")
            return

        await websocket.accept()
        runtime.control_clients.add(websocket)
        try:
            while True:
                raw_text = await websocket.receive_text()
                if len(raw_text.encode("utf-8")) > MAX_CONTROL_MESSAGE_BYTES:
                    await runtime.send_control_to(
                        websocket,
                        make_envelope(
                            "system.error",
                            SystemErrorPayload(
                                code="control_message_too_large",
                                severity="warn",
                                message_es=(
                                    f"Mensaje de control excede el límite de {MAX_CONTROL_MESSAGE_BYTES} bytes."
                                ),
                                recoverable=True,
                            ),
                            epoch=runtime.turn_controller.active_epoch,
                            turn_id=runtime.turn_controller.active_turn_id,
                        ),
                    )
                    continue
                try:
                    envelope = ControlEnvelope.model_validate_json(raw_text)
                except Exception as exc:
                    await runtime.send_control_to(
                        websocket,
                        make_envelope(
                            "system.error",
                            SystemErrorPayload(
                                code="invalid_control_envelope",
                                severity="warn",
                                message_es=f"Envelope JSON inválido: {exc}",
                                recoverable=True,
                            ),
                            epoch=runtime.turn_controller.active_epoch,
                            turn_id=runtime.turn_controller.active_turn_id,
                        ),
                    )
                    continue

                try:
                    await _handle_control_message(runtime, websocket, envelope)
                except Exception as exc:
                    logger.warning("Error procesando %s: %s", envelope.type, exc)
                    await runtime.send_control_to(
                        websocket,
                        make_envelope(
                            "system.error",
                            SystemErrorPayload(
                                code="control_handler_error",
                                severity="error",
                                message_es=f"Error procesando '{envelope.type}': {exc}",
                                recoverable=True,
                            ),
                            epoch=runtime.turn_controller.active_epoch,
                            turn_id=runtime.turn_controller.active_turn_id,
                        ),
                    )
        except WebSocketDisconnect:
            pass
        finally:
            runtime.control_clients.discard(websocket)

    @app.get("/api/v1/health", dependencies=[Depends(_require_rest_auth)])
    async def get_health() -> dict[str, Any]:
        health = await runtime.build_system_health()
        return {
            "status": "ok",
            "session_id": runtime.turn_controller.session_id,
            "fsm_state": runtime.turn_controller.state.value,
            "vocal_style": runtime.turn_controller.fsm.vocal_style.value,
            "active_tasks": runtime.broker.registry.count_active(),
            "privacy": runtime.turn_controller.privacy.model_dump(mode="json"),
            **health.model_dump(mode="json"),
        }

    @app.get("/api/v1/memory/export", dependencies=[Depends(_require_rest_auth)])
    async def export_memory(
        include_superseded: bool = False,
        include_deleted: bool = False,
        limit: int = Query(default=500, ge=1, le=5000),
    ) -> dict[str, Any]:
        facts, total = await runtime.memory.query_facts(
            include_superseded=include_superseded,
            include_deleted=include_deleted,
            limit=limit,
            offset=0,
        )
        summaries = await asyncio.to_thread(
            runtime.memory.repository.get_session_summaries,
            runtime.turn_controller.session_id,
            include_superseded=include_superseded,
        )
        return {
            "version": 1,
            "exported_at_ms": int(time.time() * 1000),
            "session_id": runtime.turn_controller.session_id,
            "total_facts": total,
            "facts": [f.model_dump(mode="json") for f in facts],
            "summaries": [s.model_dump(mode="json") for s in summaries],
        }

    @app.post("/api/v1/memory/import", dependencies=[Depends(_require_rest_auth)])
    async def import_memory(payload: MemoryImportPayload) -> dict[str, Any]:
        imported_ids: list[int] = []
        for item in payload.facts:
            res = await runtime.memory.upsert_fact_detailed(
                item.fact_key,
                item.category,
                item.content,
                confidence=item.confidence,
                subject=item.subject,
                source_session_id=runtime.turn_controller.session_id,
            )
            if res.fact is not None:
                imported_ids.append(res.fact.id)
                await runtime.broadcast_control(
                    make_envelope(
                        "memory.mutated",
                        MemoryMutatedPayload(
                            action="superseded" if res.superseded_fact_ids else "inserted",
                            fact=res.fact,
                            fact_id=res.fact.id,
                            superseded_fact_id=(
                                res.superseded_fact_ids[0]
                                if res.superseded_fact_ids
                                else None
                            ),
                        ),
                        epoch=runtime.turn_controller.active_epoch,
                        turn_id=runtime.turn_controller.active_turn_id,
                    )
                )
        return {
            "imported_facts": len(imported_ids),
            "fact_ids": imported_ids,
        }

    return app


__all__ = [
    "AgentDispatchTaskPayload",
    "AppRuntime",
    "DEFAULT_HEALTH_INTERVAL_S",
    "MemoryImportFactItem",
    "MemoryImportPayload",
    "create_app",
]
