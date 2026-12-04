"""Prueba de integración: latencia de aborto SSE (< 50 ms) y `slot_id` en `LlamaServerClient`."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time

import pytest

from milixita.llm.llama_server_client import LlamaServerClient


class _MockSlowSSEServer:
    """Servidor HTTP/1.1 SSE local que detecta al instante el cierre del socket cliente."""

    def __init__(self) -> None:
        self.server: asyncio.AbstractServer | None = None
        self.port: int = 0
        self.received_bodies: list[dict] = []
        self.client_disconnected = asyncio.Event()
        self.first_chunk_sent = asyncio.Event()
        self.disconnect_detected_at: float | None = None

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._handle_conn, "127.0.0.1", 0)
        sock = self.server.sockets[0]
        self.port = int(sock.getsockname()[1])

    async def stop(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
            self.server = None

    async def _handle_conn(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            raw_head = await reader.readuntil(b"\r\n\r\n")
            head_text = raw_head.decode("utf-8", errors="replace")
            content_length = 0
            for line in head_text.split("\r\n")[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    if k.strip().lower() == "content-length":
                        content_length = int(v.strip())
            body_bytes = await reader.readexactly(content_length) if content_length > 0 else b"{}"
            body = json.loads(body_bytes.decode("utf-8"))
            self.received_bodies.append(body)

            if not body.get("stream", False):
                resp_obj = {
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": '{"summary_text":"ok","facts":[]}',
                            },
                            "finish_reason": "stop",
                        }
                    ]
                }
                resp_bytes = json.dumps(resp_obj).encode("utf-8")
                headers = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(resp_bytes)}\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("utf-8")
                writer.write(headers + resp_bytes)
                await writer.drain()
                return

            sse_headers = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n\r\n"
            ).encode("utf-8")
            writer.write(sse_headers)

            first_event = 'data: {"choices":[{"delta":{"content":"Hola "}}]}\n\n'.encode("utf-8")
            writer.write(first_event)
            await writer.drain()
            self.first_chunk_sent.set()

            # Esperar desconexión del cliente mientras el stream lento está pausado
            read_eof_task = asyncio.create_task(reader.read(1024))
            try:
                await asyncio.wait_for(read_eof_task, timeout=5.0)
                self.disconnect_detected_at = time.perf_counter()
                self.client_disconnected.set()
            except TimeoutError:
                read_eof_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await read_eof_task
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
            self.disconnect_detected_at = time.perf_counter()
            self.client_disconnected.set()
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()


@pytest.mark.asyncio
async def test_sse_abort_closes_socket_under_50ms() -> None:
    server = _MockSlowSSEServer()
    await server.start()

    try:
        async with LlamaServerClient(base_url=f"http://127.0.0.1:{server.port}") as client:
            cancel_event = asyncio.Event()
            received: list[str] = []

            async def _consume() -> None:
                async for token in client.stream_chat(
                    messages=[{"role": "user", "content": "Hola"}],
                    turn_id=7,
                    epoch=3,
                    cancel_event=cancel_event,
                    temperature=0.7,
                    slot_id=0,
                ):
                    received.append(token)

            consumer_task = asyncio.create_task(_consume())
            await asyncio.wait_for(server.first_chunk_sent.wait(), timeout=2.0)

            # Asegurar que el primer chunk ya fue recibido por el consumidor
            while not received:
                await asyncio.sleep(0.001)

            t_cancel = time.perf_counter()
            cancel_event.set()

            await asyncio.wait_for(consumer_task, timeout=1.0)
            client_exit_ms = (time.perf_counter() - t_cancel) * 1000.0

            await asyncio.wait_for(server.client_disconnected.wait(), timeout=1.0)
            assert server.disconnect_detected_at is not None
            server_disconnect_ms = (server.disconnect_detected_at - t_cancel) * 1000.0

            assert received == ["Hola "]
            assert client.last_stream_stats is not None
            assert client.last_stream_stats.cancelled is True
            assert client.last_stream_stats.slot_id == 0
            assert server.received_bodies[0]["id_slot"] == 0
            assert client_exit_ms < 50.0, f"Salida cliente tardó {client_exit_ms:.2f} ms"
            assert (
                server_disconnect_ms < 50.0
            ), f"Cierre de socket en servidor tardó {server_disconnect_ms:.2f} ms"
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_complete_once_uses_slot_1() -> None:
    server = _MockSlowSSEServer()
    await server.start()
    try:
        async with LlamaServerClient(base_url=f"http://127.0.0.1:{server.port}") as client:
            out = await client.complete_once(
                messages=[{"role": "user", "content": "Consolida"}],
                slot_id=1,
                response_format={"type": "json_object"},
            )
            assert out == '{"summary_text":"ok","facts":[]}'
            assert server.received_bodies[-1]["id_slot"] == 1
            assert server.received_bodies[-1]["stream"] is False
    finally:
        await server.stop()
