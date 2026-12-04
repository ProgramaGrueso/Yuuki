"""Cliente HTTP/SSE asíncrono para `llama-server` con cancelación inmediata de socket."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx

from milixita.config import MilixitaSettings
from milixita.logging_setup import get_logger


logger = get_logger("llm.client")


@dataclass(frozen=True, slots=True)
class StreamStats:
    """Métricas opcionales capturadas al finalizar un stream SSE."""

    turn_id: int
    epoch: int
    slot_id: int
    cancelled: bool
    chunks_emitted: int
    timings: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None


class LlamaServerClient:
    """Cliente `httpx.AsyncClient` para `llama-server` (`/v1/chat/completions`).

    Soporta streaming SSE abortable en < 50 ms mediante cierre inmediato de la
    respuesta (`await response.aclose()`) y llamadas no-streaming (`complete_once`)
    aisladas en `slot_id=1` para consolidación JSON o tareas en segundo plano.
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        settings: MilixitaSettings | None = None,
        model_name: str | None = None,
        api_key: str | None = None,
        extra_headers: dict[str, str] | None = None,
        send_llama_extras: bool | None = None,
        timeout_s: float = 120.0,
        connect_timeout_s: float = 5.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        resolved_settings = settings or MilixitaSettings()
        self.base_url = (base_url or resolved_settings.effective_llm_base_url).rstrip("/")
        resolved_model = model_name.strip() if isinstance(model_name, str) and model_name.strip() else None
        self.model_name = resolved_model or resolved_settings.effective_llm_model
        resolved_api_key = api_key if api_key is not None else resolved_settings.effective_llm_api_key
        self._api_key: str | None = (
            resolved_api_key.strip()
            if isinstance(resolved_api_key, str) and resolved_api_key.strip()
            else None
        )
        raw_headers = (
            extra_headers if extra_headers is not None else resolved_settings.llm_extra_headers
        )
        self._extra_headers: dict[str, str] = {
            str(k).strip(): str(v).strip()
            for k, v in (raw_headers or {}).items()
            if str(k).strip() and str(v).strip()
        }
        self.send_llama_extras: bool = (
            resolved_settings.is_local_llm
            if send_llama_extras is None
            else bool(send_llama_extras)
        )
        self.timeout = httpx.Timeout(
            timeout=timeout_s,
            connect=connect_timeout_s,
            read=timeout_s,
            write=10.0,
            pool=5.0,
        )
        self._external_client = client
        self._owned_client: httpx.AsyncClient | None = None
        self.last_stream_stats: StreamStats | None = None

    def _chat_completions_url(self) -> str:
        """Devuelve la URL de chat completions evitando duplicar `/v1`."""
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    def _request_headers(self) -> dict[str, str]:
        """Construye cabeceras HTTP opcionales sin exponer credenciales en logs."""
        headers = dict(self._extra_headers)
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None or self._owned_client.is_closed:
            self._owned_client = httpx.AsyncClient(timeout=self.timeout)
        return self._owned_client

    async def aclose(self) -> None:
        """Cierra el cliente HTTP interno si es propiedad de esta instancia."""
        if self._owned_client is not None and not self._owned_client.is_closed:
            await self._owned_client.aclose()
        self._owned_client = None

    async def __aenter__(self) -> LlamaServerClient:
        self._get_client()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    @staticmethod
    def _extract_delta_content(payload_obj: dict[str, Any]) -> str | None:
        choices = payload_obj.get("choices")
        if not isinstance(choices, list) or not choices:
            return None
        first = choices[0]
        if not isinstance(first, dict):
            return None
        delta = first.get("delta")
        if not isinstance(delta, dict):
            return None
        content = delta.get("content")
        if isinstance(content, str) and content != "":
            return content
        return None

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
        temperature: float = 0.7,
        slot_id: int = 0,
        *,
        max_tokens: int | None = None,
        top_p: float | None = None,
        cache_prompt: bool = True,
        extra_body: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        """Realiza `POST /v1/chat/completions` SSE y emite `choices[0].delta.content`.

        Si `cancel_event` se activa antes o durante el streaming (incluso mientras
        se espera el siguiente evento SSE), aborta la lectura y ejecuta
        `await response.aclose()` inmediatamente en `finally` para liberar el slot.
        """
        if cancel_event.is_set():
            self.last_stream_stats = StreamStats(
                turn_id=turn_id,
                epoch=epoch,
                slot_id=slot_id,
                cancelled=True,
                chunks_emitted=0,
            )
            return

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": True,
            "temperature": temperature,
        }
        if self.send_llama_extras:
            payload["id_slot"] = slot_id
            payload["cache_prompt"] = cache_prompt
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if top_p is not None:
            payload["top_p"] = top_p
        if extra_body:
            payload.update(extra_body)

        client = self._get_client()
        url = self._chat_completions_url()
        headers = self._request_headers()
        request = client.build_request("POST", url, json=payload, headers=headers)

        response: httpx.Response | None = None
        cancel_wait_task: asyncio.Task[bool] | None = None
        line_task: asyncio.Task[str] | None = None
        chunks_emitted = 0
        cancelled = False
        timings: dict[str, Any] | None = None
        usage: dict[str, Any] | None = None

        try:
            send_task = asyncio.create_task(client.send(request, stream=True))
            cancel_wait_task = asyncio.create_task(cancel_event.wait())
            done, _ = await asyncio.wait(
                {send_task, cancel_wait_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_wait_task in done or cancel_event.is_set():
                cancelled = True
                if not send_task.done():
                    send_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, httpx.HTTPError, Exception):
                        maybe_resp = await send_task
                        if isinstance(maybe_resp, httpx.Response):
                            await maybe_resp.aclose()
                else:
                    with contextlib.suppress(httpx.HTTPError, Exception):
                        maybe_resp = send_task.result()
                        if isinstance(maybe_resp, httpx.Response):
                            await maybe_resp.aclose()
                return

            response = await send_task
            response.raise_for_status()

            lines_iter = response.aiter_lines()
            while True:
                if cancel_event.is_set():
                    cancelled = True
                    break

                line_task = asyncio.create_task(lines_iter.__anext__())
                done, _ = await asyncio.wait(
                    {line_task, cancel_wait_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if cancel_wait_task in done or cancel_event.is_set():
                    cancelled = True
                    if not line_task.done():
                        line_task.cancel()
                        with contextlib.suppress(
                            asyncio.CancelledError, StopAsyncIteration, httpx.HTTPError, Exception
                        ):
                            await line_task
                    line_task = None
                    break

                try:
                    raw_line = await line_task
                except StopAsyncIteration:
                    break
                finally:
                    line_task = None

                line = raw_line.strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue

                data_str = line[5:].strip()
                if not data_str:
                    continue
                if data_str == "[DONE]":
                    break

                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    logger.warning(
                        "Línea SSE no JSON ignorada (turn_id=%s, epoch=%s): %r",
                        turn_id,
                        epoch,
                        data_str[:120],
                    )
                    continue

                if isinstance(obj, dict):
                    if isinstance(obj.get("timings"), dict):
                        timings = obj["timings"]
                    if isinstance(obj.get("usage"), dict):
                        usage = obj["usage"]
                    content = self._extract_delta_content(obj)
                    if content is not None:
                        if cancel_event.is_set():
                            cancelled = True
                            break
                        chunks_emitted += 1
                        yield content
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            if line_task is not None and not line_task.done():
                line_task.cancel()
                with contextlib.suppress(
                    asyncio.CancelledError, StopAsyncIteration, httpx.HTTPError, Exception
                ):
                    await line_task
            if cancel_wait_task is not None and not cancel_wait_task.done():
                cancel_wait_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await cancel_wait_task
            if response is not None:
                with contextlib.suppress(httpx.HTTPError, Exception):
                    await response.aclose()

            self.last_stream_stats = StreamStats(
                turn_id=turn_id,
                epoch=epoch,
                slot_id=slot_id,
                cancelled=cancelled or cancel_event.is_set(),
                chunks_emitted=chunks_emitted,
                timings=timings,
                usage=usage,
            )

    async def complete_once(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        slot_id: int = 1,
        max_tokens: int | None = 1024,
        top_p: float | None = None,
        response_format: dict[str, Any] | None = None,
        cancel_event: asyncio.Event | None = None,
        cache_prompt: bool = False,
        extra_body: dict[str, Any] | None = None,
    ) -> str:
        """Ejecuta una completación no-streaming en `slot_id=1` (consolidación/agentes)."""
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Completación cancelada antes de iniciar.")

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "temperature": temperature,
        }
        if self.send_llama_extras:
            payload["id_slot"] = slot_id
            payload["cache_prompt"] = cache_prompt
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if top_p is not None:
            payload["top_p"] = top_p
        if response_format is not None:
            payload["response_format"] = response_format
        if extra_body:
            payload.update(extra_body)

        client = self._get_client()
        url = self._chat_completions_url()
        headers = self._request_headers()

        if cancel_event is None:
            response = await client.post(url, json=payload, headers=headers)
        else:
            post_task = asyncio.create_task(client.post(url, json=payload, headers=headers))
            cancel_task = asyncio.create_task(cancel_event.wait())
            try:
                done, _ = await asyncio.wait(
                    {post_task, cancel_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if cancel_task in done or cancel_event.is_set():
                    post_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, httpx.HTTPError, Exception):
                        await post_task
                    raise asyncio.CancelledError("Completación cancelada durante ejecución.")
                response = await post_task
            finally:
                if not cancel_task.done():
                    cancel_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await cancel_task

        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        content = message.get("content")
        return content if isinstance(content, str) else ""


__all__ = ["LlamaServerClient", "StreamStats"]
