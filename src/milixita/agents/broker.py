"""Orquestador multiagente no bloqueante (`DelegationBroker`) con cola de prioridad."""

from __future__ import annotations

import asyncio
import inspect
import itertools
import json
import re
import time
import unicodedata
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from milixita.agents.cost_guard import (
    CircuitBreakerOpenError,
    CostGuard,
    TaskCostTracker,
    TaskQuota,
    TaskQuotaError,
    TaskWallTimeoutError,
)
from milixita.agents.registry import ACTIVE_TASK_STATUSES, TaskRecord, TaskRegistry
from milixita.agents.workers import (
    BackgroundTaskHandler,
    LaneType,
    TaskExecutionContext,
    VoicePriorityGate,
    WorkerPool,
)
from milixita.fsm.machine import VoiceStateMachine
from milixita.fsm.states import VoiceState
from milixita.logging_setup import get_logger
from milixita.memory.db import DatabaseManager
from milixita.server.ws_protocol import ControlEnvelope, make_envelope


logger = get_logger("agents.broker")

DEFAULT_VOICE_IDLE_NOTIFY_DELAY_S: float = 2.0


@runtime_checkable
class RuntimeOrchestrator(Protocol):
    """Contrato estructural `RuntimeOrchestrator` (`ARCHITECTURE.md` §7.2)."""

    async def dispatch_task(
        self,
        session_id: str,
        origin_turn_id: int,
        title: str,
        spec_json: str,
    ) -> str: ...

    def query_tasks_snapshot(self, include_finished: bool = False) -> list[dict[str, Any]]: ...

    async def cancel_task(self, task_id: str) -> bool: ...


@dataclass(frozen=True, slots=True)
class VoiceTaskCommandResult:
    """Resultado de evaluación rápida (`< 1 ms`) de comandos de voz sobre tareas."""

    matched: bool
    action: str  # "status" | "cancel"
    response_es: str
    affected_task_id: str | None = None


@dataclass(slots=True)
class _ScheduledTaskItem:
    task_id: str
    session_id: str
    origin_turn_id: int
    title: str
    model_target: str
    spec: dict[str, Any]
    quota: TaskQuota
    notify_by_voice: bool
    cancel_event: asyncio.Event
    tracker: TaskCostTracker
    running_task: asyncio.Task[None] | None = None


def _strip_accents_lower(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text.casefold())
    no_acc = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s-]", " ", no_acc)).strip()


_STATUS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bcomo\s+van\s+las\s+tareas\b"),
    re.compile(r"\bcomo\s+va\s+la\s+tarea\b"),
    re.compile(r"\bque\s+tareas\s+(?:hay|tienes|estan|quedan|activas)\b"),
    re.compile(r"\bestado\s+de\s+(?:las\s+)?tareas\b"),
    re.compile(r"\btareas\s+(?:pendientes|activas|en\s+curso|en\s+segundo\s+plano)\b"),
    re.compile(r"\bya\s+terminaste\b"),
    re.compile(r"\bque\s+estas\s+haciendo\s+en\s+segundo\s+plano\b"),
)

_CANCEL_RE = re.compile(
    r"\b(?:cancela|cancelar|deten|detener|para|parar|aborta|abortar)\s+"
    r"(?:la\s+tarea|tarea)(?:\s+(?:de\s+|del\s+|sobre\s+|llamada\s+)?(?P<target>.+))?$"
)


def _parse_spec_json(spec_json: str | dict[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(spec_json, dict):
        return dict(spec_json), json.dumps(spec_json, ensure_ascii=False)
    raw = str(spec_json or "").strip()
    if not raw:
        return {}, "{}"
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed, raw
        return {"value": parsed}, json.dumps({"value": parsed}, ensure_ascii=False)
    except json.JSONDecodeError:
        wrapped = {"text": raw}
        return wrapped, json.dumps(wrapped, ensure_ascii=False)


class DelegationBroker:
    """Broker no bloqueante de tareas delegadas con prioridad, cuotas y avisos en IDLE."""

    def __init__(
        self,
        db: DatabaseManager,
        *,
        fsm: VoiceStateMachine | None = None,
        is_voice_idle: Callable[[], bool] | None = None,
        registry: TaskRegistry | None = None,
        cost_guard: CostGuard | None = None,
        gate: VoicePriorityGate | None = None,
        worker_pool: WorkerPool | None = None,
        allowed_roots: Sequence[Path] | None = None,
        memory_service: Any | None = None,
        llm_client: Any | None = None,
        default_quota: TaskQuota | None = None,
        voice_idle_notify_delay_s: float = DEFAULT_VOICE_IDLE_NOTIFY_DELAY_S,
        on_task_update: Callable[[ControlEnvelope], Any] | None = None,
        on_voice_notify: Callable[[str], Any] | None = None,
        auto_start: bool = True,
    ) -> None:
        self.db = db
        self.fsm = fsm
        self.registry = registry or TaskRegistry(db)
        self.cost_guard = cost_guard or CostGuard(default_quota=default_quota)

        if gate is not None:
            self.gate = gate
            self._owns_gate = False
        elif fsm is not None or is_voice_idle is not None:
            self.gate = VoicePriorityGate(fsm=fsm, is_idle=is_voice_idle)
            self._owns_gate = True
        else:
            self.gate = VoicePriorityGate(is_idle=lambda: True)
            self._owns_gate = True

        self.worker_pool = worker_pool or WorkerPool(
            gate=self.gate,
            registry=self.registry,
            allowed_roots=allowed_roots,
            memory_service=memory_service,
            llm_client=llm_client,
        )
        self.voice_idle_notify_delay_s = max(0.0, float(voice_idle_notify_delay_s))
        self.on_task_update = on_task_update
        self.on_voice_notify = on_voice_notify
        self.auto_start = bool(auto_start)

        self._queue: asyncio.PriorityQueue[tuple[int, int, str] | None] | None = None
        self._seq_counter = itertools.count(1)
        self._items: dict[str, _ScheduledTaskItem] = {}
        self._dispatcher_task: asyncio.Task[None] | None = None
        self._active_worker_tasks: set[asyncio.Task[None]] = set()
        self._notify_tasks: set[asyncio.Task[None]] = set()
        self._stop_event: asyncio.Event | None = None
        self._concurrency_sem = asyncio.Semaphore(max(1, int(self.cost_guard.default_quota.max_active_tasks)))
        self._running = False

    @property
    def is_running(self) -> bool:
        """Indica si el bucle despachador de prioridad está activo."""
        return self._running

    def register_handler(
        self,
        task_type: str,
        handler: BackgroundTaskHandler,
        *,
        lane: LaneType = "cpu_io",
    ) -> None:
        """Registra un handler personalizado (CPU/IO o `llm_bg`) en el `WorkerPool`."""
        self.worker_pool.register_handler(task_type, handler, lane=lane)

    def start(self) -> None:
        """Inicia el despachador de `asyncio.PriorityQueue` sin bloquear."""
        if self._running and self._dispatcher_task is not None and not self._dispatcher_task.done():
            return
        self._queue = asyncio.PriorityQueue()
        self._stop_event = asyncio.Event()
        self._running = True
        self._dispatcher_task = asyncio.create_task(
            self._dispatch_loop(),
            name="milixita-delegation-dispatcher",
        )

    async def stop(self) -> None:
        """Detiene el despachador y cancela limpiamente tareas/notificadores en curso."""
        self._running = False
        if self._stop_event is not None:
            self._stop_event.set()
        for item in list(self._items.values()):
            item.cancel_event.set()
        if self._queue is not None:
            self._queue.put_nowait(None)

        if self._dispatcher_task is not None:
            try:
                await self._dispatcher_task
            except asyncio.CancelledError:
                pass
            finally:
                self._dispatcher_task = None

        pending_workers = [t for t in self._active_worker_tasks if not t.done()]
        for task in pending_workers:
            task.cancel()
        if pending_workers:
            await asyncio.gather(*pending_workers, return_exceptions=True)

        pending_notifies = [t for t in self._notify_tasks if not t.done()]
        for task in pending_notifies:
            task.cancel()
        if pending_notifies:
            await asyncio.gather(*pending_notifies, return_exceptions=True)

        if self._owns_gate:
            self.gate.close()

    async def _emit_task_update(self, record: TaskRecord) -> None:
        if self.on_task_update is None:
            return
        env = make_envelope(
            "agent.task_update",
            record.to_dto(),
            epoch=self.fsm.epoch if self.fsm is not None else 0,
            turn_id=record.origin_turn_id or 0,
        )
        res = self.on_task_update(env)
        if inspect.isawaitable(res):
            await res

    def query_tasks_snapshot(
        self,
        include_finished: bool = False,
        *,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Consulta el registro en RAM en `< 1 ms` cumpliendo `RuntimeOrchestrator`."""
        return self.registry.query_snapshot(include_finished=include_finished, limit=limit)

    async def dispatch_task(
        self,
        session_id: str,
        origin_turn_id: int,
        title: str,
        spec_json: str,
        *,
        agent_role: str = "worker",
        model_target: str | None = None,
        priority: int | None = None,
        notify_by_voice: bool | None = None,
        quota: TaskQuota | None = None,
    ) -> str:
        """Encola una tarea en `PriorityQueue`, persiste `queued` y retorna `task_id` en `< 5 ms`."""
        if not self._running and self.auto_start:
            self.start()

        spec, normalized_spec_json = _parse_spec_json(spec_json)
        resolved_quota = quota or self.cost_guard.default_quota
        self.cost_guard.check_can_enqueue(self.registry.count_active(), resolved_quota)

        resolved_role = str(spec.get("agent_role") or agent_role or "worker")
        resolved_target = str(
            model_target
            or spec.get("model_target")
            or spec.get("lane")
            or ("llm_bg" if spec.get("use_llm") is True else "cpu_io")
        )
        resolved_priority = int(
            priority if priority is not None else spec.get("priority", 5)
        )
        resolved_notify = (
            bool(notify_by_voice)
            if notify_by_voice is not None
            else bool(spec.get("notify_by_voice", True))
        )

        # Valida que exista handler compatible antes de encolar
        self.worker_pool.resolve_handler(spec, model_target=resolved_target)

        task_id = f"tsk_{uuid.uuid4().hex[:12]}"
        tracker = self.cost_guard.create_tracker(task_id, quota=resolved_quota)
        cancel_event = asyncio.Event()

        item = _ScheduledTaskItem(
            task_id=task_id,
            session_id=session_id,
            origin_turn_id=origin_turn_id,
            title=title,
            model_target=resolved_target,
            spec=spec,
            quota=resolved_quota,
            notify_by_voice=resolved_notify,
            cancel_event=cancel_event,
            tracker=tracker,
        )
        self._items[task_id] = item

        record = await self.registry.register_queued(
            task_id=task_id,
            session_id=session_id,
            origin_turn_id=origin_turn_id,
            agent_role=resolved_role,
            model_target=resolved_target,
            title=title,
            input_payload_json=normalized_spec_json,
            step_es="En cola para ejecución en segundo plano",
            notify_by_voice=resolved_notify,
        )

        assert self._queue is not None
        seq = next(self._seq_counter)
        self._queue.put_nowait((resolved_priority, seq, task_id))
        await self._emit_task_update(record)
        return task_id

    async def cancel_task(self, task_id: str) -> bool:
        """Cancela una tarea `queued` o `running`, actualiza `delegation_log` y emite WS."""
        rec = self.registry.get_task(task_id)
        if rec is None or rec.status not in ACTIVE_TASK_STATUSES:
            return False

        item = self._items.get(task_id)
        if item is not None:
            item.cancel_event.set()
            if item.running_task is not None and not item.running_task.done():
                item.running_task.cancel()

        updated = await self.registry.update_task(
            task_id,
            status="cancelled",
            step_es="Cancelada por el usuario",
            result_summary_es=f"La tarea «{rec.title}» fue cancelada por el usuario.",
        )
        if updated is not None:
            await self._emit_task_update(updated)
        return True

    async def _dispatch_loop(self) -> None:
        assert self._queue is not None
        while self._running:
            entry = await self._queue.get()
            if entry is None:
                break
            _priority, _seq, task_id = entry
            item = self._items.get(task_id)
            if item is None:
                continue
            current = self.registry.get_task(task_id)
            if current is None or current.status == "cancelled" or item.cancel_event.is_set():
                continue

            await self._concurrency_sem.acquire()
            if not self._running:
                self._concurrency_sem.release()
                break
            current = self.registry.get_task(task_id)
            if current is None or current.status == "cancelled" or item.cancel_event.is_set():
                self._concurrency_sem.release()
                continue

            worker_task = asyncio.create_task(
                self._run_scheduled_item(item),
                name=f"milixita-agent-{task_id}",
            )
            item.running_task = worker_task
            self._active_worker_tasks.add(worker_task)
            worker_task.add_done_callback(self._active_worker_tasks.discard)

    async def _run_scheduled_item(self, item: _ScheduledTaskItem) -> None:
        async def _on_progress(pct: int, step_es: str) -> None:
            if item.cancel_event.is_set():
                return
            current = self.registry.get_task(item.task_id)
            if current is None or current.status == "cancelled":
                return
            updated = await self.registry.update_task(
                item.task_id,
                progress_pct=pct,
                step_es=step_es,
                estimated_cost_units=item.tracker.estimated_cost_units,
                actual_tokens_in=item.tracker.tokens_in,
                actual_tokens_out=item.tracker.tokens_out,
            )
            if updated is not None:
                await self._emit_task_update(updated)

        final_rec: TaskRecord | None = None
        try:
            current = self.registry.get_task(item.task_id)
            if current is None or current.status == "cancelled" or item.cancel_event.is_set():
                return

            running_rec = await self.registry.update_task(
                item.task_id,
                status="running",
                progress_pct=5,
                step_es="Iniciando ejecución en segundo plano",
            )
            if running_rec is not None:
                await self._emit_task_update(running_rec)

            ctx = TaskExecutionContext(
                task_id=item.task_id,
                session_id=item.session_id,
                origin_turn_id=item.origin_turn_id,
                title=item.title,
                spec=item.spec,
                cancel_event=item.cancel_event,
                tracker=item.tracker,
                gate=self.gate,
                registry=self.registry,
                allowed_roots=self.worker_pool.allowed_roots,
                memory_service=self.worker_pool.memory_service,
                llm_client=self.worker_pool.llm_client,
                _progress_cb=_on_progress,
            )

            outcome = await asyncio.wait_for(
                self.worker_pool.execute(ctx, model_target=item.model_target),
                timeout=item.tracker.remaining_wall_time_s(),
            )
            current_after = self.registry.get_task(item.task_id)
            if item.cancel_event.is_set() or (
                current_after is not None and current_after.status == "cancelled"
            ):
                raise asyncio.CancelledError("Tarea cancelada antes de confirmar finalización.")

            tokens_in = max(item.tracker.tokens_in, outcome.tokens_in)
            tokens_out = max(item.tracker.tokens_out, outcome.tokens_out)
            item.tracker.tokens_in = tokens_in
            item.tracker.tokens_out = tokens_out

            final_rec = await self.registry.update_task(
                item.task_id,
                status="completed",
                progress_pct=100,
                step_es=outcome.step_es,
                result_summary_es=outcome.summary_es,
                estimated_cost_units=item.tracker.estimated_cost_units,
                actual_tokens_in=tokens_in,
                actual_tokens_out=tokens_out,
            )
        except asyncio.CancelledError:
            current = self.registry.get_task(item.task_id)
            if current is None or current.status != "cancelled":
                final_rec = await self.registry.update_task(
                    item.task_id,
                    status="cancelled",
                    step_es="Tarea cancelada",
                    result_summary_es=f"La tarea «{item.title}» fue cancelada.",
                    estimated_cost_units=item.tracker.estimated_cost_units,
                    actual_tokens_in=item.tracker.tokens_in,
                    actual_tokens_out=item.tracker.tokens_out,
                )
        except TimeoutError:
            err = TaskWallTimeoutError(
                f"La tarea excedió el tiempo máximo de pared ({item.quota.max_wall_time_s:.1f} s)."
            )
            final_rec = await self.registry.update_task(
                item.task_id,
                status="failed",
                step_es="Tiempo máximo excedido",
                result_summary_es=f"La tarea «{item.title}» falló: {err}",
                error_message=str(err),
                estimated_cost_units=item.tracker.estimated_cost_units,
                actual_tokens_in=item.tracker.tokens_in,
                actual_tokens_out=item.tracker.tokens_out,
            )
        except CircuitBreakerOpenError as exc:
            final_rec = await self.registry.update_task(
                item.task_id,
                status="failed",
                step_es="Circuit breaker activado",
                result_summary_es=str(exc),
                error_message=str(exc),
                estimated_cost_units=item.tracker.estimated_cost_units,
                actual_tokens_in=item.tracker.tokens_in,
                actual_tokens_out=item.tracker.tokens_out,
            )
        except (TaskQuotaError, Exception) as exc:
            logger.warning("Fallo en tarea delegada %s: %s", item.task_id, exc)
            msg = str(exc).strip() or type(exc).__name__
            final_rec = await self.registry.update_task(
                item.task_id,
                status="failed",
                step_es="Error en ejecución",
                result_summary_es=f"No se pudo completar «{item.title}»: {msg}",
                error_message=msg,
                estimated_cost_units=item.tracker.estimated_cost_units,
                actual_tokens_in=item.tracker.tokens_in,
                actual_tokens_out=item.tracker.tokens_out,
            )
        finally:
            self._items.pop(item.task_id, None)
            self._concurrency_sem.release()

        if final_rec is not None:
            await self._emit_task_update(final_rec)
            if item.notify_by_voice and final_rec.status in ("completed", "failed"):
                self._schedule_voice_notification(final_rec)

    def _schedule_voice_notification(self, record: TaskRecord) -> None:
        if self.on_voice_notify is None or not self._running:
            return
        task = asyncio.create_task(
            self._deliver_voice_notification(record),
            name=f"milixita-notify-{record.task_id}",
        )
        self._notify_tasks.add(task)
        task.add_done_callback(self._notify_tasks.discard)

    async def _deliver_voice_notification(self, record: TaskRecord) -> None:
        ok = await self.gate.wait_until_idle(
            cancel_event=self._stop_event,
            min_idle_s=self.voice_idle_notify_delay_s,
        )
        if not ok or not self._running:
            return
        if self.fsm is not None and self.fsm.state != VoiceState.IDLE:
            return
        if self.on_voice_notify is None:
            return

        if record.status == "completed":
            detail = (record.result_summary_es or "Listo.").strip()
            notice = f"Ya terminé la tarea «{record.title}». {detail}"
        else:
            detail = (record.result_summary_es or record.error_message or "Ocurrió un error.").strip()
            notice = f"La tarea «{record.title}» no pudo completarse. {detail}"

        res = self.on_voice_notify(notice)
        if inspect.isawaitable(res):
            await res

    def _format_status_response_es(self) -> str:
        active = self.registry.query_snapshot(include_finished=False, limit=10)
        if active:
            parts = [
                f"«{item['title']}» ({item['status']}, {item['progress_pct']} por ciento)"
                for item in active[:3]
            ]
            joined = "; ".join(parts)
            plural = "tarea activa" if len(active) == 1 else "tareas activas"
            return f"Tienes {len(active)} {plural}: {joined}."

        recent = self.registry.query_snapshot(include_finished=True, limit=3)
        if recent:
            latest = recent[0]
            return (
                f"No hay tareas activas ahora mismo. La última fue «{latest['title']}», "
                f"estado {latest['status']}."
            )
        return "No hay tareas en segundo plano registradas en este momento."

    def _match_active_task_for_cancel(self, target_hint: str | None) -> TaskRecord | None:
        active_dtos = self.registry.query_dtos(include_finished=False, limit=50)
        if not active_dtos:
            return None
        if not target_hint or not target_hint.strip():
            return self.registry.get_task(active_dtos[0].task_id) if len(active_dtos) == 1 else None

        norm_hint = _strip_accents_lower(target_hint)
        for dto in active_dtos:
            if dto.task_id.casefold() in norm_hint or norm_hint in dto.task_id.casefold():
                return self.registry.get_task(dto.task_id)

        hint_tokens = {tok for tok in norm_hint.split(" ") if len(tok) >= 3}
        best_score = 0
        best_id: str | None = None
        for dto in active_dtos:
            title_norm = _strip_accents_lower(dto.title)
            if norm_hint in title_norm or title_norm in norm_hint:
                return self.registry.get_task(dto.task_id)
            title_tokens = {tok for tok in title_norm.split(" ") if len(tok) >= 3}
            score = len(hint_tokens & title_tokens)
            if score > best_score:
                best_score = score
                best_id = dto.task_id

        if best_id is not None and best_score > 0:
            return self.registry.get_task(best_id)
        if len(active_dtos) == 1:
            return self.registry.get_task(active_dtos[0].task_id)
        return None

    async def handle_voice_fast_command(self, text_es: str) -> VoiceTaskCommandResult | None:
        """Detecta en `< 1 ms` consultas/cancelaciones de tareas por voz usando RAM."""
        norm = _strip_accents_lower(text_es)
        if not norm:
            return None

        cancel_match = _CANCEL_RE.search(norm)
        if cancel_match is not None:
            target_hint = cancel_match.group("target")
            rec = self._match_active_task_for_cancel(target_hint)
            if rec is None:
                active_count = self.registry.count_active()
                if active_count == 0:
                    msg = "No hay ninguna tarea activa que cancelar."
                else:
                    msg = "Tengo varias tareas activas; dime el nombre o identificador de la que quieres cancelar."
                return VoiceTaskCommandResult(
                    matched=True,
                    action="cancel",
                    response_es=msg,
                    affected_task_id=None,
                )
            cancelled = await self.cancel_task(rec.task_id)
            msg = (
                f"Listo, cancelé la tarea «{rec.title}»."
                if cancelled
                else f"La tarea «{rec.title}» ya había terminado."
            )
            return VoiceTaskCommandResult(
                matched=True,
                action="cancel",
                response_es=msg,
                affected_task_id=rec.task_id if cancelled else None,
            )

        for pat in _STATUS_PATTERNS:
            if pat.search(norm) is not None:
                return VoiceTaskCommandResult(
                    matched=True,
                    action="status",
                    response_es=self._format_status_response_es(),
                    affected_task_id=None,
                )

        return None


__all__ = [
    "DEFAULT_VOICE_IDLE_NOTIFY_DELAY_S",
    "DelegationBroker",
    "RuntimeOrchestrator",
    "VoiceTaskCommandResult",
]
