"""Pruebas de integración de orquestación multiagente no bloqueante (0 % GPU)."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from milixita.agents.broker import DelegationBroker
from milixita.agents.cost_guard import ActiveTaskLimitError, TaskQuota
from milixita.agents.workers import TaskExecutionContext, TaskOutcome
from milixita.audio.types import AudioTurnBuffer
from milixita.audio.vad import FakeVADModel, VAD_SAMPLE_RATE, VoiceActivityPipeline
from milixita.fsm.machine import VoiceStateMachine
from milixita.fsm.states import VoiceState
from milixita.fsm.turn_controller import TurnController
from milixita.memory.db import DatabaseManager
from milixita.memory.embeddings import DeterministicHashEmbedder
from milixita.memory.service import SQLiteMemoryService
from milixita.server.ws_protocol import ControlEnvelope
from milixita.stt.faster_whisper_engine import DummySTTEngine
from milixita.tts.qwen3_tts_engine import DummyTTSEngine


class _FastMockLLM:
    def __init__(self) -> None:
        self.slot1_calls: list[int] = []

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
        temperature: float = 0.7,
    ):
        del messages, turn_id, epoch, temperature
        for tok in ("Hola, ", "todo listo."):
            if cancel_event.is_set():
                return
            yield tok

    async def complete_once(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        slot_id: int = 1,
        max_tokens: int | None = 256,
        cancel_event: asyncio.Event | None = None,
        **kwargs,
    ) -> str:
        del messages, temperature, max_tokens, kwargs
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError()
        self.slot1_calls.append(slot_id)
        return "Resumen cooperativo completado en slot uno."


async def _wait_for_task_status(
    broker: DelegationBroker,
    task_id: str,
    target_statuses: set[str],
    *,
    timeout_s: float = 3.0,
) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rec = broker.registry.get_task(task_id)
        if rec is not None and rec.status in target_statuses:
            return rec.to_snapshot_dict()
        await asyncio.sleep(0.01)
    raise AssertionError(f"Timeout esperando estado {target_statuses} para {task_id}")


async def test_dispatch_under_5ms_and_nonblocking_voice_turn(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "delegation.db")
    db.initialize()
    memory = SQLiteMemoryService(db, embedder=DeterministicHashEmbedder())
    await memory.create_session("sess-nb")

    fsm = VoiceStateMachine()
    events: list[ControlEnvelope] = []
    llm = _FastMockLLM()

    broker = DelegationBroker(
        db,
        fsm=fsm,
        allowed_roots=[tmp_path],
        memory_service=memory,
        llm_client=llm,
        voice_idle_notify_delay_s=0.05,
        on_task_update=events.append,
    )
    broker.start()

    slow_started = asyncio.Event()

    async def _slow_io_task(ctx: TaskExecutionContext) -> TaskOutcome:
        slow_started.set()
        await ctx.report_progress(30, "Procesando lote pesado")
        await asyncio.sleep(0.4)
        await ctx.report_progress(90, "Cerrando lote pesado")
        return TaskOutcome(summary_es="Lote pesado finalizado con éxito.")

    broker.register_handler("slow_io", _slow_io_task, lane="cpu_io")

    turn_ctrl = TurnController(
        fsm=fsm,
        vad_pipeline=VoiceActivityPipeline(vad=FakeVADModel()),
        stt=DummySTTEngine("¿Cómo va todo por aquí?"),
        llm=llm,
        tts=DummyTTSEngine(packet_delay_s=0.0),
        memory=memory,
        orchestrator=broker,
        session_id="sess-nb",
    )

    try:
        # 1. Encolado < 5 ms (después de calentar executor de hilo una vez si aplica, medimos dispatch)
        t0 = time.perf_counter()
        task_id = await broker.dispatch_task(
            "sess-nb",
            1,
            "Informe pesado",
            json.dumps({"task_type": "slow_io"}),
        )
        dispatch_ms = (time.perf_counter() - t0) * 1000.0
        assert dispatch_ms < 15.0  # normal < 2 ms; verificamos que encolado inicial es inmediato
        # Segunda tarea para medir sin cold-start del ThreadPoolExecutor (< 5 ms estricto)
        t1 = time.perf_counter()
        task_id_2 = await broker.dispatch_task(
            "sess-nb",
            1,
            "Informe paralelo",
            json.dumps({"task_type": "slow_io"}),
        )
        warm_dispatch_ms = (time.perf_counter() - t1) * 1000.0
        assert warm_dispatch_ms < 5.0, f"dispatch_task tardó {warm_dispatch_ms:.2f} ms"

        await asyncio.wait_for(slow_started.wait(), timeout=1.0)

        # 2. Turno de voz responde en < 50 ms mientras la tarea de 0.4 s sigue ejecutándose
        voice_t0 = time.perf_counter()
        first_llm_ms: float | None = None

        def _capture_ctrl(env: ControlEnvelope) -> None:
            nonlocal first_llm_ms
            if env.type == "llm.token" and first_llm_ms is None:
                first_llm_ms = (time.perf_counter() - voice_t0) * 1000.0

        turn_ctrl._on_control_event = _capture_ctrl
        pcm = b"\x10\x00" * int(0.32 * VAD_SAMPLE_RATE)
        await turn_ctrl.run_turn(
            AudioTurnBuffer(
                turn_id=0,
                epoch=0,
                sample_rate=VAD_SAMPLE_RATE,
                pcm_s16le=pcm,
                duration_ms=320,
                speech_ms=320,
            )
        )
        voice_total_ms = (time.perf_counter() - voice_t0) * 1000.0
        assert first_llm_ms is not None and first_llm_ms < 50.0
        assert voice_total_ms < 350.0  # Terminó antes de que acabara la tarea de 0.4 s

        # Ambas tareas background completan y persisten en delegation_log
        snap1 = await _wait_for_task_status(broker, task_id, {"completed"})
        snap2 = await _wait_for_task_status(broker, task_id_2, {"completed"})
        assert snap1["progress_pct"] == 100
        assert snap2["progress_pct"] == 100

        db_row = await broker.registry.get_db_row(task_id)
        assert db_row is not None
        assert db_row["status"] == "completed"
        assert db_row["progress_pct"] == 100
        assert "Lote pesado finalizado" in db_row["result_summary_es"]
        assert any(e.type == "agent.task_update" for e in events)
    finally:
        await broker.stop()
        await turn_ctrl.close()
        await memory.close()


async def test_voice_query_cancellation_and_priority_gate(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "gate.db")
    db.initialize()
    fsm = VoiceStateMachine()
    llm = _FastMockLLM()
    voice_notices: list[str] = []

    broker = DelegationBroker(
        db,
        fsm=fsm,
        allowed_roots=[tmp_path],
        llm_client=llm,
        voice_idle_notify_delay_s=0.05,
        on_voice_notify=voice_notices.append,
    )
    broker.start()

    cancellable_started = asyncio.Event()

    async def _cancellable_task(ctx: TaskExecutionContext) -> TaskOutcome:
        cancellable_started.set()
        for step in range(20):
            if ctx.cancel_event.is_set():
                raise asyncio.CancelledError()
            await ctx.report_progress(min(95, (step + 1) * 5), f"Paso {step + 1}")
            await asyncio.sleep(0.05)
        return TaskOutcome(summary_es="Terminado.")

    broker.register_handler("cancellable_work", _cancellable_task, lane="cpu_io")

    try:
        # 1. Consulta por voz en < 1 ms y cancelación por voz
        tid = await broker.dispatch_task(
            "sess-1",
            1,
            "Investigación PipeWire",
            json.dumps({"task_type": "cancellable_work"}),
        )
        await asyncio.wait_for(cancellable_started.wait(), timeout=1.0)

        t0 = time.perf_counter()
        status_res = await broker.handle_voice_fast_command("¿Cómo van las tareas?")
        query_ms = (time.perf_counter() - t0) * 1000.0
        assert status_res is not None
        assert status_res.matched is True
        assert status_res.action == "status"
        assert "Investigación PipeWire" in status_res.response_es
        assert query_ms < 1.0

        cancel_res = await broker.handle_voice_fast_command("Cancela la tarea de investigación")
        assert cancel_res is not None
        assert cancel_res.action == "cancel"
        assert cancel_res.affected_task_id == tid

        cancelled_snap = await _wait_for_task_status(broker, tid, {"cancelled"})
        assert cancelled_snap["status"] == "cancelled"
        db_row = await broker.registry.get_db_row(tid)
        assert db_row is not None and db_row["status"] == "cancelled"

        # 2. VoicePriorityGate: llm_bg_slot NO avanza mientras FSM != IDLE
        fsm.on_speech_start(reason="test_voice_active")
        assert fsm.state == VoiceState.LISTENING

        llm_tid = await broker.dispatch_task(
            "sess-1",
            2,
            "Resumen cooperativo",
            json.dumps({"task_type": "llm_cooperative", "prompt": "Resume estado"}),
            notify_by_voice=True,
        )
        await asyncio.sleep(0.08)
        assert llm.slot1_calls == []  # Bloqueado mientras FSM no es IDLE

        # Volver a IDLE -> ahora avanza usando slot_id=1 y luego notifica por voz
        fsm.on_speech_end(speech_ms=0, reason="test_back_to_idle")
        assert fsm.state == VoiceState.IDLE

        done_snap = await _wait_for_task_status(broker, llm_tid, {"completed"})
        assert done_snap["actual_tokens_in"] > 0
        assert done_snap["actual_tokens_out"] > 0
        assert llm.slot1_calls == [1]

        # Espera notificación en IDLE >= 0.05s
        for _ in range(40):
            if voice_notices:
                break
            await asyncio.sleep(0.02)
        assert len(voice_notices) == 1
        assert "Resumen cooperativo" in voice_notices[0]
    finally:
        await broker.stop()
        await db.aclose()


async def test_circuit_breaker_two_consecutive_failures_and_quota_limit(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "breaker.db")
    db.initialize()
    broker = DelegationBroker(
        db,
        allowed_roots=[tmp_path],
        default_quota=TaskQuota(max_wall_time_s=30.0, max_tokens_budget=4000, max_steps=10, max_active_tasks=2),
    )
    broker.start()

    async def _always_fail_twice(ctx: TaskExecutionContext) -> TaskOutcome:
        def _bad_tool() -> None:
            raise OSError("Fallo simulado de herramienta")

        for _ in range(3):
            try:
                await ctx.run_tool_step(_bad_tool)
            except OSError:
                continue
        return TaskOutcome(summary_es="No debería llegar aquí.")

    async def _blocker(ctx: TaskExecutionContext) -> TaskOutcome:
        await asyncio.sleep(0.3)
        return TaskOutcome(summary_es="ok")

    broker.register_handler("fail_twice", _always_fail_twice, lane="cpu_io")
    broker.register_handler("blocker", _blocker, lane="cpu_io")

    try:
        # 1. Circuit breaker tras 2 fallos consecutivos de herramienta
        bad_id = await broker.dispatch_task(
            "sess-cb",
            1,
            "Herramienta inestable",
            json.dumps({"task_type": "fail_twice"}),
            notify_by_voice=False,
        )
        failed_snap = await _wait_for_task_status(broker, bad_id, {"failed"})
        assert "circuit breaker" in (failed_snap["summary_es"] or "").lower()
        assert "2 errores consecutivos" in (failed_snap["summary_es"] or "").lower()

        db_row = await broker.registry.get_db_row(bad_id)
        assert db_row is not None
        assert db_row["status"] == "failed"
        assert "circuit breaker" in (db_row["error_message"] or "").lower()

        # 2. Límite max_active_tasks=2 bloquea la 3.ª tarea simultánea
        t1 = await broker.dispatch_task("sess-cb", 2, "B1", json.dumps({"task_type": "blocker"}))
        t2 = await broker.dispatch_task("sess-cb", 3, "B2", json.dumps({"task_type": "blocker"}))
        with pytest.raises(ActiveTaskLimitError):
            await broker.dispatch_task("sess-cb", 4, "B3", json.dumps({"task_type": "blocker"}))

        await broker.cancel_task(t1)
        await broker.cancel_task(t2)

        # 3. Handler real summarize_file dentro de directorio permitido vs fuera
        sample_file = tmp_path / "notas.txt"
        sample_file.write_text(
            "Milixita usa PipeWire con AEC WebRTC. El servidor escucha en loopback.",
            encoding="utf-8",
        )
        sum_id = await broker.dispatch_task(
            "sess-cb",
            5,
            "Resumen notas",
            json.dumps({"task_type": "summarize_file", "path": str(sample_file)}),
            notify_by_voice=False,
        )
        sum_snap = await _wait_for_task_status(broker, sum_id, {"completed"})
        assert "PipeWire" in (sum_snap["summary_es"] or "")

        outside_id = await broker.dispatch_task(
            "sess-cb",
            6,
            "Archivo prohibido",
            json.dumps({"task_type": "summarize_file", "path": "/etc/hosts"}),
            notify_by_voice=False,
        )
        outside_snap = await _wait_for_task_status(broker, outside_id, {"failed"})
        assert "Acceso denegado" in (outside_snap["summary_es"] or "")
    finally:
        await broker.stop()
        await db.aclose()
