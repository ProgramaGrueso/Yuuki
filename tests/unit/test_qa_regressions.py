"""Pruebas de regresión para hallazgos críticos de QA (F7.4) y revisión cruzada (F7.5)."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import websockets

from milixita.agents.broker import DelegationBroker
from milixita.agents.cost_guard import TaskQuota
from milixita.agents.workers import TaskExecutionContext, TaskOutcome
from milixita.app import MilixitaApp
from milixita.config import MilixitaSettings
from milixita.memory.db import DatabaseManager
from milixita.memory.embeddings import DeterministicHashEmbedder
from milixita.memory.service import SQLiteMemoryService
from milixita.server.ws_protocol import FactCategory
from milixita.tts.qwen3_tts_engine import Qwen3TTSEngine


async def test_tts_cuda_lock_serializes_calls_and_skips_stale_epoch(tmp_path: Path) -> None:
    """Verifica exclusión mutua en `Qwen3TTSEngine` y descarte si el turno se volvió obsoleto."""
    settings = MilixitaSettings(data_dir=tmp_path / "data")
    engine = Qwen3TTSEngine(settings=settings, compile_model=False)

    active_calls = 0
    max_concurrent_calls = 0
    call_count = 0
    guard = threading.Lock()

    def _fake_generate_locked(text_es: str, style_id: object) -> np.ndarray:
        nonlocal active_calls, max_concurrent_calls, call_count
        del text_es, style_id
        with guard:
            active_calls += 1
            max_concurrent_calls = max(max_concurrent_calls, active_calls)
            call_count += 1
        time.sleep(0.04)
        with guard:
            active_calls -= 1
        return np.zeros((960,), dtype=np.float32)

    engine._generate_locked = _fake_generate_locked  # type: ignore[method-assign]

    cancel_a = asyncio.Event()
    cancel_b = asyncio.Event()

    async def _consume(cancel_ev: asyncio.Event, epoch: int) -> int:
        chunks = 0
        async for pkt in engine.synthesize_clause(
            "Hola mundo.",
            "normal",
            turn_id=1,
            epoch=epoch,
            cancel_event=cancel_ev,
        ):
            chunks += len(pkt)
        return chunks

    task_a = asyncio.create_task(_consume(cancel_a, 1))
    await asyncio.sleep(0.01)
    # Turno B arranca y se cancela mientras espera el lock de CUDA
    task_b = asyncio.create_task(_consume(cancel_b, 2))
    await asyncio.sleep(0.005)
    cancel_b.set()

    res_a, res_b = await asyncio.gather(task_a, task_b)
    assert res_a > 0
    assert res_b == 0
    assert max_concurrent_calls == 1
    assert call_count == 1


async def test_broker_concurrency_semaphore_and_cancel_preserves_state(tmp_path: Path) -> None:
    """El semáforo acota concurrencia real y `cancel_task` no es sobrescrito por el worker."""
    db = DatabaseManager(tmp_path / "broker.db")
    db.initialize()
    quota = TaskQuota(max_active_tasks=2, max_wall_time_s=10.0)
    broker = DelegationBroker(db, default_quota=quota, auto_start=False)

    running_now = 0
    peak_running = 0
    started_first = asyncio.Event()

    async def _slow_handler(ctx: TaskExecutionContext) -> TaskOutcome:
        nonlocal running_now, peak_running
        running_now += 1
        peak_running = max(peak_running, running_now)
        started_first.set()
        try:
            await asyncio.sleep(0.08)
            return TaskOutcome(summary_es="ok", step_es="listo")
        finally:
            running_now -= 1

    broker.register_handler("slow_job", _slow_handler, lane="cpu_io")
    broker.start()
    try:
        t1 = await broker.dispatch_task(
            "s1",
            1,
            "Tarea uno",
            '{"task_type": "slow_job"}',
            quota=TaskQuota(max_active_tasks=4, max_wall_time_s=10.0),
            notify_by_voice=False,
        )
        t2 = await broker.dispatch_task(
            "s1",
            2,
            "Tarea dos",
            '{"task_type": "slow_job"}',
            quota=TaskQuota(max_active_tasks=4, max_wall_time_s=10.0),
            notify_by_voice=False,
        )
        t3 = await broker.dispatch_task(
            "s1",
            3,
            "Tarea tres",
            '{"task_type": "slow_job"}',
            quota=TaskQuota(max_active_tasks=4, max_wall_time_s=10.0),
            notify_by_voice=False,
        )
        await asyncio.wait_for(started_first.wait(), timeout=1.0)
        assert await broker.cancel_task(t1) is True
        await asyncio.sleep(0.25)

        rec1 = broker.registry.get_task(t1)
        rec2 = broker.registry.get_task(t2)
        rec3 = broker.registry.get_task(t3)
        assert rec1 is not None and rec1.status == "cancelled"
        assert rec2 is not None and rec2.status == "completed"
        assert rec3 is not None and rec3.status == "completed"
        assert peak_running <= 2
    finally:
        await broker.stop()
        await db.aclose()


def test_like_wildcard_escape_in_query_facts(tmp_path: Path) -> None:
    """El comodín `_` en `query_facts(..., include_superseded=True)` se busca literalmente en `fact_key`."""
    db = DatabaseManager(tmp_path / "mem.db")
    svc = SQLiteMemoryService(db, embedder=DeterministicHashEmbedder())
    svc.initialize()
    try:
        svc.repository.upsert_fact("meta_azul", FactCategory.PREFERENCIA, "Color favorito azul")
        svc.repository.upsert_fact("metaazul", FactCategory.PREFERENCIA, "Color favorito verde")

        items, total = svc.repository.query_facts(query="meta_azul", include_superseded=True)
        assert total == 1
        assert len(items) == 1
        assert items[0].fact_key == "meta_azul"
    finally:
        db.close()


async def test_ws_origin_rejection_and_audio_error_rate_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rechaza `Origin` externo en WS y limita `system.error` ante frames `MLX1` inválidos."""
    import uvicorn

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    settings = MilixitaSettings(
        data_dir=tmp_path / "data",
        mock_models=True,
        ws_host="127.0.0.1",
        ws_port=8765,
        session_token="qa-reg-token",
    )
    app_runner = MilixitaApp(settings=settings, no_llama_supervisor=True, health_interval_s=60.0)
    await app_runner.start()
    config = uvicorn.Config(app_runner.app, host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config)
    server_task = asyncio.create_task(server.serve())

    try:
        while not server.started:
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]

        # 1. Origin externo rechazado con cierre 1008
        with pytest.raises(websockets.exceptions.ConnectionClosedError) as exc_info:
            async with websockets.connect(
                f"ws://127.0.0.1:{port}/ws/v1/control?token=qa-reg-token",
                origin=websockets.Origin("https://evil.example"),
            ) as bad_ws:
                await bad_ws.recv()
        assert exc_info.value.rcvd is not None
        assert exc_info.value.rcvd.code == 1008

        # 2. Múltiples tramas inválidas en /ws/v1/audio producen máx 1 system.error en < 1s
        async with websockets.connect(
            f"ws://127.0.0.1:{port}/ws/v1/control?token=qa-reg-token"
        ) as ctrl_ws, websockets.connect(
            f"ws://127.0.0.1:{port}/ws/v1/audio?token=qa-reg-token"
        ) as audio_ws:
            for _ in range(10):
                await audio_ws.send(b"INVALID_FRAME")
            await asyncio.sleep(0.15)

            errors: list[str] = []
            while True:
                try:
                    raw = await asyncio.wait_for(ctrl_ws.recv(), timeout=0.05)
                    if isinstance(raw, str) and "invalid_mlx1_frame" in raw:
                        errors.append(raw)
                except TimeoutError:
                    break
            assert len(errors) == 1
    finally:
        server.should_exit = True
        await server_task
        await app_runner.stop()


async def test_wait_for_playback_drain_keeps_speaking_and_interrupts_cleanly() -> None:
    """Con `wait_for_playback_drain=True`, la FSM sigue en SPEAKING mientras drena y corta rápido."""
    from milixita.fsm.states import BargeInTrigger, VoiceState
    from milixita.fsm.turn_controller import TurnController
    from milixita.tts.qwen3_tts_engine import DummyTTSEngine

    class _SimpleLLM:
        async def stream_chat(
            self,
            messages: list[dict[str, str]],
            turn_id: int,
            epoch: int,
            cancel_event: asyncio.Event,
            temperature: float = 0.7,
        ):
            del messages, turn_id, epoch, cancel_event, temperature
            yield "Hola."

    tts = DummyTTSEngine(fixed_duration_s=0.45)
    ctrl = TurnController(
        llm=_SimpleLLM(),
        tts=tts,
        wait_for_playback_drain=True,
    )
    try:
        turn_task = ctrl.submit_text_turn("Hola", speak_response=True)
        await asyncio.sleep(0.12)
        assert ctrl.state == VoiceState.SPEAKING

        t0 = time.perf_counter()
        latency_ms = await ctrl.trigger_barge_in(BargeInTrigger.UI_STOP, preserve_listening=False)
        try:
            await asyncio.wait_for(turn_task, timeout=0.2)
        except asyncio.CancelledError:
            pass
        assert latency_ms < 50.0
        assert (time.perf_counter() - t0) < 0.15
        assert ctrl.state == VoiceState.IDLE
    finally:
        await ctrl.close()
