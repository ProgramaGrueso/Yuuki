"""Prueba E2E real sobre `create_app` / `MilixitaApp` con WebSockets reales (0 % GPU)."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import stat
import time
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
import uvicorn
import websockets
from websockets.exceptions import ConnectionClosed

from milixita.agents.broker import DelegationBroker
from milixita.agents.workers import TaskExecutionContext, TaskOutcome
from milixita.app import MilixitaApp
from milixita.audio.vad import FakeVADModel, VAD_FRAME_SAMPLES, VAD_SAMPLE_RATE
from milixita.config import MilixitaSettings
from milixita.server.ws_protocol import (
    AudioSampleFormat,
    AudioStreamType,
    ControlEnvelope,
    FactCategory,
    MemoryListResultPayload,
    MemoryMutatedPayload,
    PrivacyState,
    SessionHelloAckPayload,
    SystemHealthPayload,
    TtsCancelOutputPayload,
    VocalStyleId,
    VoiceState,
    VoiceStyleChangedPayload,
    make_envelope,
    pack_audio_frame,
    parse_envelope_payload,
    unpack_audio_frame,
)
from milixita.stt.faster_whisper_engine import DummySTTEngine
from milixita.tts.qwen3_tts_engine import DummyTTSEngine


class _ControllableMockLLM:
    """LLM mock determinista que permite simular tanto turnos rápidos como streams largos."""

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
                user_msg = str(msg.get("content", ""))
                break

        if "respuesta larga" in user_msg.lower():
            for tok in ("Primera cláusula de prueba. ", "Segunda cláusula lenta. "):
                if cancel_event.is_set():
                    return
                yield tok
            idx = 0
            while not cancel_event.is_set():
                await asyncio.sleep(0.03)
                idx += 1
                yield f"Segmento adicional número {idx}. "
            return

        for tok in ("Hola, ", "recibí tu mensaje correctamente. ", "Todo listo."):
            if cancel_event.is_set():
                return
            await asyncio.sleep(0.002)
            yield tok

    async def complete_once(self, messages, **kwargs) -> str:
        del messages, kwargs
        return "Resumen de prueba en español."


def _bind_free_loopback_socket() -> tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    sock.setblocking(False)
    port = sock.getsockname()[1]
    return sock, port


async def _recv_until(
    ws: Any,
    predicate,
    *,
    collected: list[ControlEnvelope] | None = None,
    timeout_s: float = 4.0,
) -> ControlEnvelope:
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            seen = [e.type for e in (collected or [])]
            raise AssertionError(f"Timeout esperando mensaje WS esperado. Recibidos: {seen}")
        raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
        env = ControlEnvelope.model_validate_json(raw)
        if collected is not None:
            collected.append(env)
        if predicate(env):
            return env


async def test_full_pipeline_ws_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime_dir = tmp_path / "xdg_runtime"
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime_dir))

    sock, port = _bind_free_loopback_socket()
    token = "milixita-e2e-secret-token-256bit"
    settings = MilixitaSettings(
        project_root=Path("/home/juang/projects/Milixita"),
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "milixita_e2e.db",
        ws_host="127.0.0.1",
        ws_port=port,
        session_token=token,
        mock_models=True,
    )

    fake_vad = FakeVADModel(default_prob=0.0)
    app_runner = MilixitaApp(
        settings=settings,
        no_llama_supervisor=True,
        session_id="sess-e2e",
        stt=DummySTTEngine(default_text="Prueba de voz por binario"),
        llm=_ControllableMockLLM(),
        tts=DummyTTSEngine(packet_delay_s=0.005, fixed_duration_s=0.16),
        vad_model=fake_vad,
        health_interval_s=0.2,
    )

    async def _slow_bg(ctx: TaskExecutionContext) -> TaskOutcome:
        await ctx.report_progress(40, "Trabajando en segundo plano")
        await asyncio.sleep(0.5)
        return TaskOutcome(summary_es="Completado")

    app_runner.broker.register_handler("slow_e2e", _slow_bg, lane="cpu_io")

    # Verifica escritura de token 0o600 en $XDG_RUNTIME_DIR/milixita/session.token
    token_file = app_runner.write_session_token()
    assert token_file == runtime_dir / "milixita" / "session.token"
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
    assert MilixitaSettings.read_session_token(token_file) == token

    config = uvicorn.Config(
        app_runner.app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        ws="websockets-sansio",
    )
    server = uvicorn.Server(config)
    server_task = asyncio.create_task(server.serve(sockets=[sock]))

    base_http = f"http://127.0.0.1:{port}"
    base_ws = f"ws://127.0.0.1:{port}"

    try:
        # Esperar arranque de Uvicorn
        async with httpx.AsyncClient(base_url=base_http, timeout=2.0) as client:
            for _ in range(50):
                if server.started:
                    break
                await asyncio.sleep(0.02)

            # 1. Autenticación REST: 401 sin token, 403 con token inválido, 200 con Bearer
            r_missing = await client.get("/api/v1/health")
            assert r_missing.status_code == 401

            r_bad = await client.get(
                "/api/v1/health",
                headers={"Authorization": "Bearer incorrecto"},
            )
            assert r_bad.status_code == 403

            r_ok = await client.get(
                "/api/v1/health",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert r_ok.status_code == 200
            health_data = r_ok.json()
            assert health_data["status"] == "ok"
            assert health_data["session_id"] == "sess-e2e"
            assert health_data["llama_server_ok"] is True

        # 2. Autenticación WebSocket: cierre 1008 con token inválido en ambos sockets
        for path in ("/ws/v1/control", "/ws/v1/audio"):
            with pytest.raises(ConnectionClosed) as exc_info:
                async with websockets.connect(f"{base_ws}{path}?token=invalido") as ws_bad:
                    await ws_bad.recv()
            assert exc_info.value.rcvd is not None
            assert exc_info.value.rcvd.code == 1008

        # 3. Conexión real simultánea a /ws/v1/control y /ws/v1/audio
        ctrl_url = f"{base_ws}/ws/v1/control?token={token}"
        audio_url = f"{base_ws}/ws/v1/audio?token={token}"

        async with (
            websockets.connect(ctrl_url) as ws_ctrl,
            websockets.connect(audio_url) as ws_audio,
        ):
            received: list[ControlEnvelope] = []

            # 3a. session.hello -> session.hello_ack
            await ws_ctrl.send(
                make_envelope(
                    "session.hello",
                    {
                        "client_name": "milixita-test-ui",
                        "client_version": "0.1.0",
                        "audio_mode": "ui_owns",
                        "preferred_in_rate": 16000,
                        "preferred_out_rate": 24000,
                    },
                ).model_dump_json()
            )
            ack_env = await _recv_until(
                ws_ctrl,
                lambda e: e.type == "session.hello_ack",
                collected=received,
            )
            ack = parse_envelope_payload(ack_env)
            assert isinstance(ack, SessionHelloAckPayload)
            assert ack.session_id == "sess-e2e"
            assert ack.audio_mode == "ui_owns"
            assert ack.fsm_state == VoiceState.IDLE

            # 3b. Heartbeat periódico system.health
            health_env = await _recv_until(
                ws_ctrl,
                lambda e: e.type == "system.health",
                collected=received,
                timeout_s=2.0,
            )
            assert isinstance(parse_envelope_payload(health_env), SystemHealthPayload)

            # 3c. chat.send_text -> streaming llm.token + fsm.state_changed + tramas MLX1 en /ws/v1/audio
            await ws_ctrl.send(
                make_envelope(
                    "chat.send_text",
                    {"text": "Hola Milixita, ¿qué tal?", "speak_response": True},
                ).model_dump_json()
            )

            done_tok = await _recv_until(
                ws_ctrl,
                lambda e: e.type == "llm.token" and e.payload.get("is_done") is True,
                collected=received,
            )
            assert done_tok.payload["finish_reason"] == "stop"

            # Esperar vuelta a IDLE tras TTS
            await _recv_until(
                ws_ctrl,
                lambda e: e.type == "fsm.state_changed" and e.payload.get("to_state") == "IDLE",
                collected=received,
            )
            assert any(e.type == "tts.chunk_meta" for e in received)
            assert any(
                e.type == "llm.token" and e.payload.get("delta") for e in received
            )

            # Leer paquetes binarios TTS_PCM_OUT en /ws/v1/audio
            audio_packets: list[bytes] = []
            for _ in range(30):
                try:
                    pkt = await asyncio.wait_for(ws_audio.recv(), timeout=0.15)
                except TimeoutError:
                    break
                assert isinstance(pkt, bytes)
                hdr, pcm_view = unpack_audio_frame(pkt)
                assert hdr.stream_type is AudioStreamType.TTS_PCM_OUT
                assert hdr.sample_format is AudioSampleFormat.PCM_S16LE
                assert hdr.sample_rate == 24000
                assert len(pcm_view) > 0
                audio_packets.append(pkt)
            assert len(audio_packets) >= 2

            # 3d. voice.set_style -> voice.style_changed
            await ws_ctrl.send(
                make_envelope(
                    "voice.set_style",
                    {"style_id": "susurro", "persist_default": False},
                ).model_dump_json()
            )
            style_env = await _recv_until(
                ws_ctrl,
                lambda e: e.type == "voice.style_changed",
                collected=received,
            )
            style_payload = parse_envelope_payload(style_env)
            assert isinstance(style_payload, VoiceStyleChangedPayload)
            assert style_payload.new_style is VocalStyleId.SUSURRO

            # 3e. voice.ptt_action (press -> LISTENING, release -> IDLE por segmento corto)
            await ws_ctrl.send(
                make_envelope("voice.ptt_action", {"action": "press"}).model_dump_json()
            )
            await _recv_until(
                ws_ctrl,
                lambda e: e.type == "fsm.state_changed" and e.payload.get("to_state") == "LISTENING",
                collected=received,
            )
            await ws_ctrl.send(
                make_envelope("voice.ptt_action", {"action": "release"}).model_dump_json()
            )
            await _recv_until(
                ws_ctrl,
                lambda e: e.type == "fsm.state_changed" and e.payload.get("to_state") == "IDLE",
                collected=received,
            )

            # 3f. voice.barge_in durante generación larga -> tts.cancel_output + vuelta a IDLE
            await ws_ctrl.send(
                make_envelope(
                    "chat.send_text",
                    {"text": "Dame una respuesta larga por favor", "speak_response": True},
                ).model_dump_json()
            )
            await _recv_until(
                ws_ctrl,
                lambda e: e.type == "fsm.state_changed" and e.payload.get("to_state") == "SPEAKING",
                collected=received,
            )
            await ws_ctrl.send(
                make_envelope(
                    "voice.barge_in",
                    {"reason": "ui_stop", "preserve_listening": False},
                ).model_dump_json()
            )
            cancel_env = await _recv_until(
                ws_ctrl,
                lambda e: e.type == "tts.cancel_output",
                collected=received,
            )
            assert isinstance(parse_envelope_payload(cancel_env), TtsCancelOutputPayload)
            await _recv_until(
                ws_ctrl,
                lambda e: e.type == "fsm.state_changed" and e.payload.get("to_state") == "IDLE",
                collected=received,
            )
            # Drenar cualquier audio remanente del turno cancelado
            while True:
                try:
                    await asyncio.wait_for(ws_audio.recv(), timeout=0.05)
                except TimeoutError:
                    break

            # 3g. Enviar audio binario MIC_PCM_IN por /ws/v1/audio -> VAD -> STT -> stt.transcript
            # 6 frames para agotar holdoff post-barge-in, 12 de habla (384 ms >= 250 ms), 30 de silencio (960 ms >= 850 ms)
            fake_vad.push_probs([0.05] * 6 + [0.95] * 12 + [0.05] * 30)
            silence_pcm = b"\x00\x00" * VAD_FRAME_SAMPLES
            mic_pcm = b"\x00\x40" * VAD_FRAME_SAMPLES  # 1024 bytes = 512 muestras s16le (amplitud clara)
            for seq in range(48):
                frame_bytes = pack_audio_frame(
                    AudioStreamType.MIC_PCM_IN,
                    AudioSampleFormat.PCM_S16LE,
                    silence_pcm if (seq < 6 or seq >= 18) else mic_pcm,
                    epoch=app_runner.turn_controller.active_epoch,
                    turn_id=app_runner.turn_controller.active_turn_id,
                    seq=seq,
                    sample_rate=VAD_SAMPLE_RATE,
                )
                await ws_audio.send(frame_bytes)
                await asyncio.sleep(0.002)

            stt_env = await _recv_until(
                ws_ctrl,
                lambda e: e.type == "stt.transcript",
                collected=received,
            )
            assert stt_env.payload["text"] == "Prueba de voz por binario"
            await _recv_until(
                ws_ctrl,
                lambda e: e.type == "fsm.state_changed" and e.payload.get("to_state") == "IDLE",
                collected=received,
            )

            # 3h. privacy.set -> privacy.state
            await ws_ctrl.send(
                make_envelope(
                    "privacy.set",
                    {"headset_profile": True, "memory_capture_paused": True},
                ).model_dump_json()
            )
            priv_env = await _recv_until(
                ws_ctrl,
                lambda e: e.type == "privacy.state",
                collected=received,
            )
            priv = parse_envelope_payload(priv_env)
            assert isinstance(priv, PrivacyState)
            assert priv.headset_profile is True
            assert priv.memory_capture_paused is True

            # 3i. memory.upsert_fact / memory.query / memory.correct_fact / memory.delete_fact
            await ws_ctrl.send(
                make_envelope(
                    "memory.upsert_fact",
                    {
                        "request_id": "req-up-1",
                        "fact_key": "usuario.bebida",
                        "category": "preferencia",
                        "content": "Prefiere café americano sin azúcar.",
                        "confidence": 0.95,
                    },
                ).model_dump_json()
            )
            mut_ins = await _recv_until(
                ws_ctrl,
                lambda e: e.type == "memory.mutated" and e.payload.get("action") == "inserted",
                collected=received,
            )
            mut_ins_payload = parse_envelope_payload(mut_ins)
            assert isinstance(mut_ins_payload, MemoryMutatedPayload)
            fact_id = mut_ins_payload.fact_id

            await ws_ctrl.send(
                make_envelope(
                    "memory.query",
                    {
                        "request_id": "req-q-1",
                        "query": "café americano",
                        "limit": 10,
                        "offset": 0,
                    },
                ).model_dump_json()
            )
            list_env = await _recv_until(
                ws_ctrl,
                lambda e: e.type == "memory.list_result" and e.payload.get("request_id") == "req-q-1",
                collected=received,
            )
            list_payload = parse_envelope_payload(list_env)
            assert isinstance(list_payload, MemoryListResultPayload)
            assert any(item.id == fact_id for item in list_payload.items)

            await ws_ctrl.send(
                make_envelope(
                    "memory.correct_fact",
                    {
                        "request_id": "req-cor-1",
                        "fact_id": fact_id,
                        "new_content": "Ahora prefiere té verde frío.",
                    },
                ).model_dump_json()
            )
            mut_sup = await _recv_until(
                ws_ctrl,
                lambda e: e.type == "memory.mutated" and e.payload.get("action") == "superseded",
                collected=received,
            )
            corrected_id = mut_sup.payload["fact_id"]
            assert mut_sup.payload["superseded_fact_id"] == fact_id

            # Export / Import REST antes de borrar
            async with httpx.AsyncClient(base_url=base_http, timeout=2.0) as client:
                exp_res = await client.get(
                    "/api/v1/memory/export",
                    headers={"X-Milixita-Token": token},
                )
                assert exp_res.status_code == 200
                exported = exp_res.json()
                assert exported["total_facts"] >= 1

                imp_res = await client.post(
                    "/api/v1/memory/import",
                    headers={"Authorization": f"Bearer {token}"},
                    json={
                        "facts": [
                            {
                                "fact_key": "usuario.ciudad",
                                "category": "identidad",
                                "content": "Vive en Madrid.",
                                "confidence": 0.9,
                            }
                        ]
                    },
                )
                assert imp_res.status_code == 200
                assert imp_res.json()["imported_facts"] == 1

            await ws_ctrl.send(
                make_envelope(
                    "memory.delete_fact",
                    {
                        "request_id": "req-del-1",
                        "fact_id": corrected_id,
                        "hard_purge_index": True,
                    },
                ).model_dump_json()
            )
            mut_del = await _recv_until(
                ws_ctrl,
                lambda e: e.type == "memory.mutated"
                and e.payload.get("action") == "deleted"
                and e.payload.get("fact_id") == corrected_id,
                collected=received,
            )
            assert mut_del.payload["fact_id"] == corrected_id

            # 3j. agent.dispatch_task / agent.query_tasks / agent.cancel_task
            await ws_ctrl.send(
                make_envelope(
                    "agent.dispatch_task",
                    {
                        "title": "Tarea E2E lenta",
                        "spec_json": {"task_type": "slow_e2e"},
                        "notify_by_voice": False,
                    },
                ).model_dump_json()
            )
            queued_env = await _recv_until(
                ws_ctrl,
                lambda e: e.type == "agent.task_update" and e.payload.get("title") == "Tarea E2E lenta",
                collected=received,
            )
            dispatched_task_id = queued_env.payload["task_id"]

            await ws_ctrl.send(
                make_envelope(
                    "agent.query_tasks",
                    {"include_finished": False, "limit": 20},
                ).model_dump_json()
            )
            await _recv_until(
                ws_ctrl,
                lambda e: e.type == "agent.task_update"
                and e.payload.get("task_id") == dispatched_task_id,
                collected=received,
            )

            await ws_ctrl.send(
                make_envelope(
                    "agent.cancel_task",
                    {"task_id": dispatched_task_id},
                ).model_dump_json()
            )
            cancelled_env = await _recv_until(
                ws_ctrl,
                lambda e: e.type == "agent.task_update"
                and e.payload.get("task_id") == dispatched_task_id
                and e.payload.get("status") == "cancelled",
                collected=received,
            )
            assert cancelled_env.payload["status"] == "cancelled"
    finally:
        server.should_exit = True
        await asyncio.wait_for(server_task, timeout=5.0)
        sock.close()
        await app_runner.stop()
