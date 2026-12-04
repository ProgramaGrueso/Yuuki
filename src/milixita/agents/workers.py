"""Compuerta de prioridad de voz (`VoicePriorityGate`) y workers CPU/IO + slot LLM."""

from __future__ import annotations

import asyncio
import inspect
import math
import re
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from milixita.agents.cost_guard import CircuitBreakerOpenError, TaskCostTracker
from milixita.agents.registry import TaskRegistry
from milixita.fsm.machine import VoiceStateMachine
from milixita.fsm.states import FSMTransitionEvent, VoiceState
from milixita.logging_setup import get_logger


logger = get_logger("agents.workers")

LaneType = Literal["cpu_io", "llm_bg"]
MAX_CPU_IO_WORKERS: int = 2
MAX_LLM_BG_WORKERS: int = 1
LLM_BG_SLOT_ID: int = 1
DEFAULT_MAX_FILE_BYTES: int = 2 * 1024 * 1024


class VoicePriorityGate:
    """Compuerta cooperativa: permite avanzar a tareas LLM background solo en `VoiceState.IDLE`."""

    def __init__(
        self,
        fsm: VoiceStateMachine | None = None,
        *,
        is_idle: Callable[[], bool] | None = None,
        poll_interval_s: float = 0.02,
    ) -> None:
        if fsm is None and is_idle is None:
            raise ValueError("VoicePriorityGate requiere `fsm` o callback `is_idle`.")
        self._fsm = fsm
        self._is_idle_cb = is_idle
        self._poll_interval_s = max(0.005, float(poll_interval_s))
        self._lock = threading.RLock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._idle_event: asyncio.Event | None = None
        self._non_idle_event: asyncio.Event | None = None
        self._idle_since_mono: float | None = (
            time.monotonic() if self.is_voice_idle() else None
        )
        self._unsub: Callable[[], None] | None = None
        if self._fsm is not None:
            self._unsub = self._fsm.subscribe(self._on_fsm_transition)

    def is_voice_idle(self) -> bool:
        """Consulta en $O(1)$ si el canal de voz está actualmente en `IDLE`."""
        if self._fsm is not None:
            return self._fsm.state == VoiceState.IDLE
        assert self._is_idle_cb is not None
        return bool(self._is_idle_cb())

    def idle_duration_s(self) -> float:
        """Segundos continuos que la FSM lleva en `IDLE` (`0.0` si no está en `IDLE`)."""
        with self._lock:
            if not self.is_voice_idle():
                self._idle_since_mono = None
                return 0.0
            if self._idle_since_mono is None:
                self._idle_since_mono = time.monotonic()
            return max(0.0, time.monotonic() - self._idle_since_mono)

    def _ensure_loop_events(self) -> tuple[asyncio.Event, asyncio.Event]:
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._loop is not loop or self._idle_event is None or self._non_idle_event is None:
                self._loop = loop
                self._idle_event = asyncio.Event()
                self._non_idle_event = asyncio.Event()
                if self.is_voice_idle():
                    self._idle_event.set()
                    self._non_idle_event.clear()
                else:
                    self._idle_event.clear()
                    self._non_idle_event.set()
            return self._idle_event, self._non_idle_event

    def _sync_events_on_loop(self, is_idle_now: bool) -> None:
        if self._idle_event is None or self._non_idle_event is None:
            return
        if is_idle_now:
            self._non_idle_event.clear()
            self._idle_event.set()
        else:
            self._idle_event.clear()
            self._non_idle_event.set()

    def notify_state_changed(self) -> None:
        """Notifica un cambio externo de estado cuando se usa `is_idle` sin `fsm`."""
        is_idle_now = self.is_voice_idle()
        with self._lock:
            if is_idle_now:
                if self._idle_since_mono is None:
                    self._idle_since_mono = time.monotonic()
            else:
                self._idle_since_mono = None
            loop = self._loop

        if loop is not None and not loop.is_closed():
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is loop:
                self._sync_events_on_loop(is_idle_now)
            else:
                loop.call_soon_threadsafe(self._sync_events_on_loop, is_idle_now)

    def _on_fsm_transition(self, event: FSMTransitionEvent) -> None:
        is_idle_now = event.to_state == VoiceState.IDLE
        with self._lock:
            if is_idle_now:
                self._idle_since_mono = time.monotonic()
            else:
                self._idle_since_mono = None
            loop = self._loop

        if loop is not None and not loop.is_closed():
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is loop:
                self._sync_events_on_loop(is_idle_now)
            else:
                loop.call_soon_threadsafe(self._sync_events_on_loop, is_idle_now)

    async def wait_until_idle(
        self,
        cancel_event: asyncio.Event | None = None,
        *,
        min_idle_s: float = 0.0,
    ) -> bool:
        """Espera hasta que voz esté en `IDLE` (y opcionalmente `>= min_idle_s` continuos).

        Retorna `False` si se activó `cancel_event`; `True` cuando el acceso es concedido.
        """
        idle_ev, non_idle_ev = self._ensure_loop_events()
        required_idle = max(0.0, float(min_idle_s))

        while True:
            if cancel_event is not None and cancel_event.is_set():
                return False

            if not self.is_voice_idle():
                if self._fsm is None:
                    # Sin suscripción FSM, sondeo cooperativo ligero
                    if cancel_event is None:
                        await asyncio.sleep(self._poll_interval_s)
                    else:
                        try:
                            await asyncio.wait_for(
                                cancel_event.wait(),
                                timeout=self._poll_interval_s,
                            )
                            return False
                        except TimeoutError:
                            pass
                    self.notify_state_changed()
                    continue

                idle_ev.clear()
                if self.is_voice_idle():
                    idle_ev.set()
                else:
                    if cancel_event is None:
                        await idle_ev.wait()
                    else:
                        idle_task = asyncio.create_task(idle_ev.wait())
                        cancel_task = asyncio.create_task(cancel_event.wait())
                        try:
                            done, pending = await asyncio.wait(
                                {idle_task, cancel_task},
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            for p in pending:
                                p.cancel()
                            if cancel_task in done or cancel_event.is_set():
                                return False
                        finally:
                            for t in (idle_task, cancel_task):
                                if not t.done():
                                    t.cancel()
                                try:
                                    await t
                                except (asyncio.CancelledError, Exception):
                                    pass
                    continue

            if required_idle <= 0.0:
                return True

            elapsed_idle = self.idle_duration_s()
            remaining = required_idle - elapsed_idle
            if remaining <= 0.0:
                return True

            # Esperar el remanente de gracia; si sale de IDLE o se cancela, reevaluar.
            if self._fsm is None:
                step = min(remaining, self._poll_interval_s)
                if cancel_event is None:
                    await asyncio.sleep(step)
                else:
                    try:
                        await asyncio.wait_for(cancel_event.wait(), timeout=step)
                        return False
                    except TimeoutError:
                        pass
                self.notify_state_changed()
                continue

            non_idle_task = asyncio.create_task(non_idle_ev.wait())
            wait_tasks: set[asyncio.Task[Any]] = {non_idle_task}
            cancel_task_g: asyncio.Task[Any] | None = None
            if cancel_event is not None:
                cancel_task_g = asyncio.create_task(cancel_event.wait())
                wait_tasks.add(cancel_task_g)

            try:
                done, pending = await asyncio.wait(
                    wait_tasks,
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                if cancel_task_g is not None and (
                    cancel_task_g in done or cancel_event.is_set()  # type: ignore[union-attr]
                ):
                    return False
                if not done and self.is_voice_idle() and self.idle_duration_s() >= required_idle:
                    return True
            finally:
                for t in wait_tasks:
                    if not t.done():
                        t.cancel()
                    try:
                        await t
                    except (asyncio.CancelledError, Exception):
                        pass

    async def __call__(self) -> None:
        """Compatibilidad directa con `SQLiteMemoryService(voice_priority_gate=...)`."""
        await self.wait_until_idle()

    def close(self) -> None:
        """Libera la suscripción en `VoiceStateMachine`."""
        if self._unsub is not None:
            self._unsub()
            self._unsub = None


@dataclass(frozen=True, slots=True)
class TaskOutcome:
    """Resultado estructurado devuelto por un handler de tarea en segundo plano."""

    summary_es: str
    step_es: str = "Tarea finalizada"
    tokens_in: int = 0
    tokens_out: int = 0


ProgressCallback = Callable[[int, str], Awaitable[None]]


@dataclass(slots=True)
class TaskExecutionContext:
    """Contexto inyectado a cada handler ejecutado por `WorkerPool`."""

    task_id: str
    session_id: str
    origin_turn_id: int
    title: str
    spec: dict[str, Any]
    cancel_event: asyncio.Event
    tracker: TaskCostTracker
    gate: VoicePriorityGate
    registry: TaskRegistry
    allowed_roots: tuple[Path, ...]
    memory_service: Any | None
    llm_client: Any | None
    _progress_cb: ProgressCallback

    async def report_progress(self, progress_pct: int, step_es: str) -> None:
        """Actualiza porcentaje y paso actual en RAM, SQLite y WS."""
        self.tracker.check_wall_time()
        await self._progress_cb(max(0, min(100, int(progress_pct))), step_es)

    async def wait_for_voice_idle(self) -> None:
        """Bloquea cooperativamente hasta que la voz esté en `IDLE` o se cancele la tarea."""
        ok = await self.gate.wait_until_idle(self.cancel_event)
        if not ok or self.cancel_event.is_set():
            raise asyncio.CancelledError("Tarea cancelada mientras esperaba turno libre de voz.")

    async def run_tool_step(
        self,
        fn: Callable[[], Any],
        *,
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> Any:
        """Ejecuta un paso de herramienta bajo control de tiempo, tokens y circuit breaker."""
        if self.cancel_event.is_set():
            raise asyncio.CancelledError("Tarea cancelada antes de ejecutar herramienta.")
        self.tracker.check_wall_time()

        try:
            res = fn()
            if inspect.isawaitable(res):
                res = await res
        except asyncio.CancelledError:
            raise
        except CircuitBreakerOpenError:
            raise
        except Exception as exc:
            self.tracker.record_step(
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                tool_error=str(exc) or type(exc).__name__,
            )
            raise

        self.tracker.record_step(
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            tool_error=None,
        )
        return res


BackgroundTaskHandler = Callable[[TaskExecutionContext], Awaitable[TaskOutcome | str]]


def _estimate_tokens(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 3.6))


def _resolve_allowed_file(raw_path: str, allowed_roots: tuple[Path, ...]) -> Path:
    if not raw_path or not str(raw_path).strip():
        raise ValueError("Falta la ruta del archivo local en `path`.")
    candidate = Path(str(raw_path)).expanduser().resolve(strict=True)
    if not candidate.is_file():
        raise FileNotFoundError(f"La ruta no corresponde a un archivo regular: {candidate}")
    if not allowed_roots:
        raise PermissionError("No hay directorios permitidos configurados para lectura de archivos.")
    for root in allowed_roots:
        resolved_root = root.expanduser().resolve()
        if candidate.is_relative_to(resolved_root):
            return candidate
    raise PermissionError(
        f"Acceso denegado: '{candidate}' está fuera de los directorios permitidos."
    )


def _extractive_spanish_summary(text: str, *, max_sentences: int = 3) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return "El contenido está vacío y no tiene texto analizable."
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    words = cleaned.split(" ")
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", cleaned)
        if s.strip()
    ]
    excerpt = " ".join(sentences[:max_sentences]) if sentences else cleaned[:280]
    if len(excerpt) > 320:
        excerpt = excerpt[:317].rstrip() + "..."
    return (
        f"Análisis completado ({len(lines)} líneas, {len(words)} palabras). "
        f"Síntesis: {excerpt}"
    )


async def _run_llm_slot1(
    ctx: TaskExecutionContext,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 512,
) -> tuple[str, int, int]:
    """Ejecuta una llamada LLM cooperativa en `slot_id=1` esperando a `VoiceState.IDLE`."""
    if ctx.llm_client is None:
        raise RuntimeError("No hay cliente LLM configurado para la tarea en segundo plano.")

    await ctx.wait_for_voice_idle()
    tokens_in = sum(_estimate_tokens(m.get("content", "")) for m in messages)

    complete_fn = getattr(ctx.llm_client, "complete_once", None)
    if callable(complete_fn):
        reply = await complete_fn(
            messages,
            temperature=temperature,
            slot_id=LLM_BG_SLOT_ID,
            max_tokens=max_tokens,
            cancel_event=ctx.cancel_event,
        )
        reply_text = str(reply or "").strip()
        return reply_text, tokens_in, _estimate_tokens(reply_text)

    stream_fn = getattr(ctx.llm_client, "stream_chat", None)
    if callable(stream_fn):
        parts: list[str] = []
        stream_obj = stream_fn(
            messages,
            ctx.origin_turn_id,
            0,
            ctx.cancel_event,
            temperature,
        )
        if inspect.isawaitable(stream_obj):
            stream_obj = await stream_obj
        async for tok in stream_obj:
            if ctx.cancel_event.is_set():
                raise asyncio.CancelledError("Stream LLM background cancelado.")
            parts.append(str(tok))
        reply_text = "".join(parts).strip()
        return reply_text, tokens_in, _estimate_tokens(reply_text)

    raise TypeError("El cliente LLM configurado no implementa `complete_once` ni `stream_chat`.")


async def handle_summarize_file(ctx: TaskExecutionContext) -> TaskOutcome:
    """Resume o analiza un archivo local dentro de los directorios permitidos."""
    raw_path = str(ctx.spec.get("path", ""))
    await ctx.report_progress(15, "Validando ruta permitida del archivo")

    def _read_checked() -> str:
        target = _resolve_allowed_file(raw_path, ctx.allowed_roots)
        size = target.stat().st_size
        if size > DEFAULT_MAX_FILE_BYTES:
            raise ValueError(
                f"El archivo excede el límite seguro ({size} > {DEFAULT_MAX_FILE_BYTES} bytes)."
            )
        return target.read_text(encoding="utf-8", errors="replace")

    content = await ctx.run_tool_step(lambda: asyncio.to_thread(_read_checked))
    await ctx.report_progress(55, "Analizando contenido del archivo")

    use_llm = bool(ctx.spec.get("use_llm", False)) and ctx.llm_client is not None
    if use_llm:
        snippet = content[:6000]
        messages = [
            {
                "role": "system",
                "content": (
                    "Eres un asistente de análisis en español puro. Resume el texto de forma "
                    "clara, fiel y concisa en 2 o 3 oraciones sin inventar datos."
                ),
            },
            {
                "role": "user",
                "content": f"Resume este archivo ({Path(raw_path).name}):\n\n{snippet}",
            },
        ]
        summary_text, t_in, t_out = await ctx.run_tool_step(
            lambda: _run_llm_slot1(ctx, messages),
            tokens_in=_estimate_tokens(snippet),
            tokens_out=128,
        )
        ctx.tracker.tokens_in = max(ctx.tracker.tokens_in, t_in)
        ctx.tracker.tokens_out = max(ctx.tracker.tokens_out, t_out)
        final_summary = summary_text or _extractive_spanish_summary(content)
    else:
        final_summary = _extractive_spanish_summary(content)

    await ctx.report_progress(95, "Preparando resumen final")
    return TaskOutcome(
        summary_es=final_summary,
        step_es="Resumen de archivo completado",
        tokens_in=ctx.tracker.tokens_in,
        tokens_out=ctx.tracker.tokens_out,
    )


async def handle_analyze_text(ctx: TaskExecutionContext) -> TaskOutcome:
    """Analiza y resume texto en español de forma no bloqueante."""
    text = str(ctx.spec.get("text", "") or "")
    if not text.strip():
        raise ValueError("El campo `text` no puede estar vacío.")

    await ctx.report_progress(25, "Procesando texto en segundo plano")

    async def _analyze() -> tuple[str, int, int]:
        use_llm = bool(ctx.spec.get("use_llm", False)) and ctx.llm_client is not None
        if use_llm:
            messages = [
                {
                    "role": "system",
                    "content": "Resume en español claro y directo el siguiente texto en máximo 3 oraciones.",
                },
                {"role": "user", "content": text[:6000]},
            ]
            return await _run_llm_slot1(ctx, messages)
        return _extractive_spanish_summary(text), 0, 0

    summary_text, t_in, t_out = await ctx.run_tool_step(_analyze)
    if t_in or t_out:
        ctx.tracker.tokens_in += t_in
        ctx.tracker.tokens_out += t_out
    await ctx.report_progress(90, "Consolidando análisis de texto")
    return TaskOutcome(
        summary_es=summary_text,
        step_es="Análisis de texto completado",
        tokens_in=ctx.tracker.tokens_in,
        tokens_out=ctx.tracker.tokens_out,
    )


async def handle_memory_report(ctx: TaskExecutionContext) -> TaskOutcome:
    """Genera un reporte instantáneo del estado de memoria persistente y tareas."""
    await ctx.report_progress(25, "Consultando hechos almacenados en memoria")
    query = ctx.spec.get("query")
    limit = max(1, min(50, int(ctx.spec.get("limit", 10))))

    total_facts = 0
    facts_preview: list[str] = []
    if ctx.memory_service is not None:
        items, total_facts = await ctx.run_tool_step(
            lambda: ctx.memory_service.query_facts(
                query=str(query) if query else None,
                limit=limit,
            )
        )
        facts_preview = [f"{it.fact_key}: {it.content}" for it in items[:3]]

    await ctx.report_progress(75, "Compilando estado del registro de tareas")
    active_tasks = ctx.registry.query_snapshot(include_finished=False)
    all_tasks = ctx.registry.query_snapshot(include_finished=True, limit=20)

    if facts_preview:
        facts_desc = " Ejemplos: " + "; ".join(facts_preview) + "."
    else:
        facts_desc = ""

    summary = (
        f"Memoria: {total_facts} hechos vigentes encontrados.{facts_desc} "
        f"Tareas activas: {len(active_tasks)} (registradas recientes: {len(all_tasks)})."
    )
    return TaskOutcome(
        summary_es=summary,
        step_es="Reporte de memoria y estado completado",
    )


async def handle_llm_cooperative(ctx: TaskExecutionContext) -> TaskOutcome:
    """Ejecuta una tarea multi-paso cooperativa en `slot_id=1` cediendo paso a la voz."""
    raw_prompts = ctx.spec.get("prompts")
    if isinstance(raw_prompts, list) and raw_prompts:
        prompts = [str(p) for p in raw_prompts if str(p).strip()]
    else:
        single = str(ctx.spec.get("prompt", "") or ctx.title).strip()
        prompts = [single] if single else ["Resume el estado actual de la sesión en español."]

    system_msg = str(
        ctx.spec.get(
            "system_prompt",
            "Eres un agente auxiliar en español puro. Responde de forma concisa y precisa.",
        )
    )

    outputs: list[str] = []
    total_steps = len(prompts)
    for idx, prompt_text in enumerate(prompts, start=1):
        if ctx.cancel_event.is_set():
            raise asyncio.CancelledError("Tarea LLM cooperativa cancelada.")

        pct = min(90, int((idx - 1) * 80 / max(1, total_steps)) + 10)
        await ctx.report_progress(pct, f"Esperando canal de voz libre (paso {idx}/{total_steps})")

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt_text},
        ]

        async def _step_call(msgs: list[dict[str, str]] = messages) -> tuple[str, int, int]:
            return await _run_llm_slot1(
                ctx,
                msgs,
                temperature=float(ctx.spec.get("temperature", 0.2)),
                max_tokens=int(ctx.spec.get("max_tokens", 384)),
            )

        reply_text, t_in, t_out = await ctx.run_tool_step(_step_call)
        ctx.tracker.tokens_in += t_in
        ctx.tracker.tokens_out += t_out
        if reply_text:
            outputs.append(reply_text)

    summary = outputs[-1] if outputs else "Tarea LLM cooperativa completada sin salida."
    await ctx.report_progress(98, "Finalizando tarea LLM cooperativa")
    return TaskOutcome(
        summary_es=summary,
        step_es="Tarea LLM cooperativa completada",
        tokens_in=ctx.tracker.tokens_in,
        tokens_out=ctx.tracker.tokens_out,
    )


class WorkerPool:
    """Pool de ejecución aislado: `cpu_io_workers` (`max=2`) + `llm_bg_slot` (`max=1`)."""

    def __init__(
        self,
        *,
        gate: VoicePriorityGate,
        registry: TaskRegistry,
        allowed_roots: Sequence[Path] | None = None,
        memory_service: Any | None = None,
        llm_client: Any | None = None,
        max_cpu_io_workers: int = MAX_CPU_IO_WORKERS,
        max_llm_bg_workers: int = MAX_LLM_BG_WORKERS,
    ) -> None:
        self.gate = gate
        self.registry = registry
        self.allowed_roots: tuple[Path, ...] = tuple(
            Path(p).expanduser().resolve() for p in (allowed_roots or ())
        )
        self.memory_service = memory_service
        self.llm_client = llm_client

        self._cpu_io_sem = asyncio.Semaphore(max(1, int(max_cpu_io_workers)))
        self._llm_bg_sem = asyncio.Semaphore(max(1, int(max_llm_bg_workers)))
        self._handlers: dict[str, tuple[LaneType, BackgroundTaskHandler]] = {}

        self.register_handler("summarize_file", handle_summarize_file, lane="cpu_io")
        self.register_handler("analyze_text", handle_analyze_text, lane="cpu_io")
        self.register_handler("memory_report", handle_memory_report, lane="cpu_io")
        self.register_handler("llm_cooperative", handle_llm_cooperative, lane="llm_bg")

    def register_handler(
        self,
        task_type: str,
        handler: BackgroundTaskHandler,
        *,
        lane: LaneType = "cpu_io",
    ) -> None:
        """Registra un handler de tarea en segundo plano asociado a un carril de concurrencia."""
        key = task_type.strip().lower()
        if not key:
            raise ValueError("task_type no puede estar vacío.")
        if lane not in ("cpu_io", "llm_bg"):
            raise ValueError(f"Carril inválido: {lane!r}")
        self._handlers[key] = (lane, handler)

    def resolve_handler(
        self,
        spec: dict[str, Any],
        *,
        model_target: str = "cpu_io",
    ) -> tuple[LaneType, BackgroundTaskHandler]:
        """Resuelve carril y handler a partir de `spec['task_type']` o heurística segura."""
        explicit = str(spec.get("task_type", "") or "").strip().lower()
        if explicit:
            entry = self._handlers.get(explicit)
            if entry is None:
                raise ValueError(f"Tipo de tarea background no registrado: {explicit!r}")
            lane, handler = entry
            if spec.get("lane") in ("cpu_io", "llm_bg"):
                lane = spec["lane"]
            elif spec.get("use_llm") is True:
                lane = "llm_bg"
            return lane, handler

        if "path" in spec:
            lane, handler = self._handlers["summarize_file"]
            if bool(spec.get("use_llm", False)):
                lane = "llm_bg"
            return lane, handler
        if "text" in spec:
            lane, handler = self._handlers["analyze_text"]
            if bool(spec.get("use_llm", False)):
                lane = "llm_bg"
            return lane, handler
        if "prompt" in spec or "prompts" in spec or model_target in ("llm", "llm_bg", "slot_1"):
            return self._handlers["llm_cooperative"]
        return self._handlers["memory_report"]

    def lane_semaphore(self, lane: LaneType) -> asyncio.Semaphore:
        """Devuelve el semáforo correspondiente al carril (`cpu_io` max=2, `llm_bg` max=1)."""
        return self._llm_bg_sem if lane == "llm_bg" else self._cpu_io_sem

    async def execute(self, ctx: TaskExecutionContext, *, model_target: str = "cpu_io") -> TaskOutcome:
        """Ejecuta la tarea bajo el semáforo de su carril y compuerta de voz si es `llm_bg`."""
        lane, handler = self.resolve_handler(ctx.spec, model_target=model_target)
        sem = self.lane_semaphore(lane)
        async with sem:
            if ctx.cancel_event.is_set():
                raise asyncio.CancelledError("Tarea cancelada antes de iniciar ejecución.")
            if lane == "llm_bg":
                await ctx.wait_for_voice_idle()
            raw = await handler(ctx)
            if isinstance(raw, TaskOutcome):
                return raw
            return TaskOutcome(
                summary_es=str(raw),
                step_es="Tarea finalizada",
                tokens_in=ctx.tracker.tokens_in,
                tokens_out=ctx.tracker.tokens_out,
            )


__all__ = [
    "BackgroundTaskHandler",
    "DEFAULT_MAX_FILE_BYTES",
    "LLM_BG_SLOT_ID",
    "LaneType",
    "MAX_CPU_IO_WORKERS",
    "MAX_LLM_BG_WORKERS",
    "TaskExecutionContext",
    "TaskOutcome",
    "VoicePriorityGate",
    "WorkerPool",
    "handle_analyze_text",
    "handle_llm_cooperative",
    "handle_memory_report",
    "handle_summarize_file",
]
