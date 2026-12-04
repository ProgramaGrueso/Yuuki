"""Pruebas unitarias para proveedores LLM externos (DeepSeek / OpenAI-compatible) y CLI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from milixita.app import MilixitaApp, build_settings_from_args, parse_args
from milixita.config import MilixitaSettings
from milixita.llm.llama_server_client import LlamaServerClient
from milixita.llm.prompts import YUUKI_BASE_SYSTEM_PROMPT
from milixita.memory.embeddings import DeterministicHashEmbedder
from milixita.stt.faster_whisper_engine import DummySTTEngine
from milixita.tts.qwen3_tts_engine import DummyTTSEngine


class _SSEAsyncStream(httpx.AsyncByteStream):
    """Stream SSE cancelable que implementa `httpx.AsyncByteStream`."""

    def __init__(self, *, hang_second_sse: bool, closed_evt: asyncio.Event) -> None:
        self._hang_second = hang_second_sse
        self._closed_evt = closed_evt

    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"content":"Hola "}}]}\n\n'
        if self._hang_second:
            await asyncio.sleep(5.0)
        yield b'data: {"choices":[{"delta":{"content":"soy Yuuki."}}]}\n\n'
        yield b"data: [DONE]\n\n"

    async def aclose(self) -> None:
        self._closed_evt.set()


class _RecordingAsyncTransport(httpx.AsyncBaseTransport):
    """Transporte HTTP mock que captura URL, cabeceras y cuerpo JSON sin red real."""

    def __init__(self, *, hang_second_sse: bool = False) -> None:
        self.requests: list[dict[str, Any]] = []
        self.hang_second_sse = hang_second_sse
        self.stream_closed = asyncio.Event()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        raw_body = await request.aread()
        body = json.loads(raw_body.decode("utf-8"))
        self.requests.append(
            {
                "url": str(request.url),
                "headers": {k.lower(): v for k, v in request.headers.items()},
                "body": body,
            }
        )

        if not body.get("stream", False):
            return httpx.Response(
                200,
                json={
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
                },
            )

        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            stream=_SSEAsyncStream(
                hang_second_sse=self.hang_second_sse,
                closed_evt=self.stream_closed,
            ),
        )


@pytest.mark.asyncio
async def test_deepseek_mode_headers_url_and_payload_without_llama_extras(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-fake-secret")
    transport = _RecordingAsyncTransport()
    async with httpx.AsyncClient(transport=transport) as http_client:
        settings = MilixitaSettings(llm_provider="deepseek")
        client = LlamaServerClient(settings=settings, client=http_client)

        chunks: list[str] = []
        async for tok in client.stream_chat(
            [{"role": "user", "content": "Hola Yuuki"}],
            turn_id=1,
            epoch=1,
            cancel_event=asyncio.Event(),
        ):
            chunks.append(tok)

        assert "".join(chunks) == "Hola soy Yuuki."

        reply = await client.complete_once(
            [{"role": "user", "content": "Resume esto"}],
            response_format={"type": "json_object"},
        )
        assert '"summary_text"' in reply

    assert len(transport.requests) == 2
    for req in transport.requests:
        assert req["url"] == "https://api.deepseek.com/v1/chat/completions"
        assert req["headers"].get("authorization") == "Bearer sk-ds-fake-secret"
        assert req["body"]["model"] == "deepseek-chat"
        assert "id_slot" not in req["body"]
        assert "cache_prompt" not in req["body"]


@pytest.mark.asyncio
async def test_openai_compat_v1_url_does_not_duplicate_v1_and_supports_cancel() -> None:
    transport = _RecordingAsyncTransport(hang_second_sse=True)
    async with httpx.AsyncClient(transport=transport) as http_client:
        settings = MilixitaSettings(
            llm_provider="openai_compat",
            llm_base_url="https://api.ejemplo.test/v1/",
            llm_model="mi-modelo-chat",
            llm_api_key="sk-compat-123",
        )
        client = LlamaServerClient(settings=settings, client=http_client)
        cancel_event = asyncio.Event()

        chunks: list[str] = []
        async for tok in client.stream_chat(
            [{"role": "user", "content": "Prueba"}],
            turn_id=2,
            epoch=2,
            cancel_event=cancel_event,
        ):
            chunks.append(tok)
            cancel_event.set()

        await asyncio.wait_for(transport.stream_closed.wait(), timeout=1.0)

    assert chunks == ["Hola "]
    assert client.last_stream_stats is not None
    assert client.last_stream_stats.cancelled is True
    assert transport.requests[0]["url"] == "https://api.ejemplo.test/v1/chat/completions"
    assert transport.requests[0]["headers"].get("authorization") == "Bearer sk-compat-123"
    assert transport.requests[0]["body"]["model"] == "mi-modelo-chat"
    assert "id_slot" not in transport.requests[0]["body"]


@pytest.mark.asyncio
async def test_local_mode_keeps_llama_extras_and_omits_auth_header() -> None:
    transport = _RecordingAsyncTransport()
    async with httpx.AsyncClient(transport=transport) as http_client:
        settings = MilixitaSettings(llm_provider="local")
        client = LlamaServerClient(settings=settings, client=http_client)

        chunks: list[str] = []
        async for tok in client.stream_chat(
            [{"role": "user", "content": "Hola local"}],
            turn_id=3,
            epoch=1,
            cancel_event=asyncio.Event(),
            slot_id=0,
        ):
            chunks.append(tok)

        await client.complete_once([{"role": "user", "content": "Consolida"}], slot_id=1)

    assert len(transport.requests) == 2
    assert "authorization" not in transport.requests[0]["headers"]
    assert transport.requests[0]["body"]["id_slot"] == 0
    assert transport.requests[0]["body"]["cache_prompt"] is True
    assert transport.requests[1]["body"]["id_slot"] == 1
    assert transport.requests[1]["body"]["cache_prompt"] is False


def test_app_deepseek_disables_supervisor_and_validates_missing_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("MILIXITA_LLM_API_KEY", raising=False)

    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        MilixitaApp(
            settings=MilixitaSettings(
                data_dir=tmp_path / "ds_missing",
                llm_provider="deepseek",
            ),
            stt=DummySTTEngine(),
            tts=DummyTTSEngine(),
            embedder=DeterministicHashEmbedder(),
            vad_model=object(),
        )

    with pytest.raises(ValueError, match="MILIXITA_LLM_BASE_URL"):
        MilixitaApp(
            settings=MilixitaSettings(
                data_dir=tmp_path / "compat_missing",
                llm_provider="openai_compat",
            ),
            stt=DummySTTEngine(),
            tts=DummyTTSEngine(),
            embedder=DeterministicHashEmbedder(),
            vad_model=object(),
        )

    with pytest.raises(ValueError, match="supervisor automático"):
        MilixitaApp(
            settings=MilixitaSettings(
                data_dir=tmp_path / "local_conflict",
                llm_provider="local",
                llm_base_url="http://127.0.0.1:9999/v1",
            ),
            stt=DummySTTEngine(),
            tts=DummyTTSEngine(),
            embedder=DeterministicHashEmbedder(),
            vad_model=object(),
        )

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-valid")
    app = MilixitaApp(
        settings=MilixitaSettings(
            data_dir=tmp_path / "ds_ok",
            llm_provider="deepseek",
        ),
        stt=DummySTTEngine(),
        tts=DummyTTSEngine(),
        embedder=DeterministicHashEmbedder(),
        vad_model=object(),
    )
    assert app.supervisor is None
    assert app.runtime.llama_ok_override is True
    assert isinstance(app.turn_controller.llm, LlamaServerClient)
    assert app.turn_controller.llm.send_llama_extras is False
    assert app.turn_controller.llm.model_name == "deepseek-chat"
    assert "Yuuki" in YUUKI_BASE_SYSTEM_PROMPT


def test_cli_args_support_external_llm_provider() -> None:
    args = parse_args(
        [
            "--llm-provider",
            "deepseek",
            "--llm-model",
            "deepseek-chat",
            "--llm-base-url",
            "https://api.deepseek.com",
        ]
    )
    settings = build_settings_from_args(args)
    assert settings.llm_provider == "deepseek"
    assert settings.llm_model == "deepseek-chat"
    assert settings.llm_base_url == "https://api.deepseek.com"


@pytest.mark.asyncio
async def test_extra_headers_and_incognito_session_propagation(tmp_path: Path) -> None:
    transport = _RecordingAsyncTransport()
    settings = MilixitaSettings(
        data_dir=tmp_path / "hermes_mode",
        llm_provider="openai_compat",
        llm_base_url="http://127.0.0.1:8642/p/intimo/v1",
        llm_model="hermes-agent",
        llm_api_key="sk-hermes-secret",
        llm_extra_headers={
            "X-Hermes-Session-Id": "yuuki-voice-intimo",
            "X-Hermes-Session-Key": "yuuki-voice-intimo",
        },
        incognito_session=True,
    )
    assert "sk-hermes-secret" not in repr(settings)
    assert "yuuki-voice-intimo" not in repr(settings)

    async with httpx.AsyncClient(transport=transport) as http_client:
        client = LlamaServerClient(settings=settings, client=http_client)
        await client.complete_once([{"role": "user", "content": "Hola"}])

    req_headers = transport.requests[0]["headers"]
    assert req_headers["authorization"] == "Bearer sk-hermes-secret"
    assert req_headers["x-hermes-session-id"] == "yuuki-voice-intimo"
    assert req_headers["x-hermes-session-key"] == "yuuki-voice-intimo"

    app = MilixitaApp(
        settings=settings,
        stt=DummySTTEngine(),
        tts=DummyTTSEngine(),
        embedder=DeterministicHashEmbedder(),
        vad_model=object(),
    )
    assert app.turn_controller.privacy.incognito_session is True

