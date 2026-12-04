"""Registro en RAM (`< 1 ms`) y persistencia SQLite (`delegation_log`) de tareas delegadas."""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Literal

from milixita.memory.db import DatabaseManager
from milixita.server.ws_protocol import AgentTaskDTO


TaskStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
ACTIVE_TASK_STATUSES: frozenset[str] = frozenset({"queued", "running"})
TERMINAL_TASK_STATUSES: frozenset[str] = frozenset({"completed", "failed", "cancelled"})


def _now_ms() -> int:
    return int(time.time() * 1000)


@dataclass(slots=True)
class TaskRecord:
    """Estado completo en RAM de una tarea delegada en segundo plano."""

    task_id: str
    session_id: str | None
    origin_turn_id: int | None
    agent_role: str
    model_target: str
    title: str
    input_payload_json: str
    status: TaskStatus
    progress_pct: int
    step_es: str
    result_summary_es: str | None
    error_message: str | None
    estimated_cost_units: float
    actual_tokens_in: int
    actual_tokens_out: int
    created_at_ms: int
    updated_at_ms: int
    started_at_ms: int | None = None
    finished_at_ms: int | None = None
    notify_by_voice: bool = True

    def to_dto(self) -> AgentTaskDTO:
        """Convierte el registro interno al DTO estándar `agent.task_update`."""
        return AgentTaskDTO(
            task_id=self.task_id,
            agent_role=self.agent_role,
            title=self.title,
            status=self.status,
            progress_pct=max(0, min(100, int(self.progress_pct))),
            step_es=self.step_es,
            summary_es=self.result_summary_es,
            created_at_ms=self.created_at_ms,
            updated_at_ms=self.updated_at_ms,
            estimated_cost_units=float(self.estimated_cost_units),
        )

    def to_snapshot_dict(self) -> dict[str, Any]:
        """Devuelve un diccionario listo para consulta rápida o serialización JSON."""
        data = self.to_dto().model_dump(mode="json")
        data["session_id"] = self.session_id
        data["origin_turn_id"] = self.origin_turn_id
        data["model_target"] = self.model_target
        data["error_message"] = self.error_message
        data["actual_tokens_in"] = self.actual_tokens_in
        data["actual_tokens_out"] = self.actual_tokens_out
        data["started_at_ms"] = self.started_at_ms
        data["finished_at_ms"] = self.finished_at_ms
        return data


class TaskRegistry:
    """Mantiene instantánea en RAM (`< 1 ms`) y sincroniza con SQLite `delegation_log`."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self._lock = threading.RLock()
        self._tasks: dict[str, TaskRecord] = {}

    def count_active(self) -> int:
        """Cuenta tareas activas (`queued` o `running`) en RAM en O(N)."""
        with self._lock:
            return sum(1 for rec in self._tasks.values() if rec.status in ACTIVE_TASK_STATUSES)

    def get_task(self, task_id: str) -> TaskRecord | None:
        """Obtiene una copia del registro en RAM por `task_id` sin tocar disco."""
        with self._lock:
            rec = self._tasks.get(task_id)
            return replace(rec) if rec is not None else None

    def query_snapshot(
        self,
        include_finished: bool = False,
        *,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Consulta la instantánea en RAM en `< 1 ms` sin bloqueos de SQLite."""
        cap = max(1, int(limit))
        with self._lock:
            items = list(reversed(self._tasks.values()))
            if not include_finished:
                items = [rec for rec in items if rec.status in ACTIVE_TASK_STATUSES]
            return [rec.to_snapshot_dict() for rec in items[:cap]]

    def query_dtos(
        self,
        include_finished: bool = False,
        *,
        limit: int = 50,
    ) -> list[AgentTaskDTO]:
        """Devuelve `AgentTaskDTO` desde RAM ordenados del más reciente al más antiguo."""
        cap = max(1, int(limit))
        with self._lock:
            items = list(reversed(self._tasks.values()))
            if not include_finished:
                items = [rec for rec in items if rec.status in ACTIVE_TASK_STATUSES]
            return [rec.to_dto() for rec in items[:cap]]

    def load_from_db_sync(
        self,
        *,
        mark_stale_failed: bool = True,
        limit: int = 200,
    ) -> int:
        """Carga historial reciente desde `delegation_log` a RAM al arranque."""
        now_ms = _now_ms()

        def _load(conn: sqlite3.Connection) -> list[TaskRecord]:
            if mark_stale_failed:
                conn.execute(
                    """
                    UPDATE delegation_log
                    SET status = 'failed',
                        error_message = COALESCE(error_message, 'Proceso interrumpido antes de completar la tarea.'),
                        result_summary_es = COALESCE(result_summary_es, 'La tarea quedó interrumpida al cerrar la sesión anterior.'),
                        finished_at = COALESCE(finished_at, ?)
                    WHERE status IN ('queued', 'running')
                    """,
                    (now_ms,),
                )
            rows = conn.execute(
                """
                SELECT task_id, session_id, origin_turn_id, agent_role, model_target,
                       title, input_payload_json, status, progress_pct,
                       result_summary_es, error_message, estimated_cost_units,
                       actual_tokens_in, actual_tokens_out, created_at, started_at, finished_at
                FROM delegation_log
                ORDER BY created_at ASC, id ASC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()

            loaded: list[TaskRecord] = []
            for row in rows:
                status_val = str(row["status"])
                finished_val = int(row["finished_at"]) if row["finished_at"] is not None else None
                started_val = int(row["started_at"]) if row["started_at"] is not None else None
                created_val = int(row["created_at"])
                updated_val = finished_val or started_val or created_val
                step_text = (
                    str(row["result_summary_es"])
                    if row["result_summary_es"] is not None
                    else ("En cola" if status_val == "queued" else f"Estado: {status_val}")
                )
                loaded.append(
                    TaskRecord(
                        task_id=str(row["task_id"]),
                        session_id=str(row["session_id"]) if row["session_id"] is not None else None,
                        origin_turn_id=(
                            int(row["origin_turn_id"])
                            if row["origin_turn_id"] is not None
                            else None
                        ),
                        agent_role=str(row["agent_role"]),
                        model_target=str(row["model_target"]),
                        title=str(row["title"]),
                        input_payload_json=str(row["input_payload_json"]),
                        status=status_val,  # type: ignore[arg-type]
                        progress_pct=int(row["progress_pct"]),
                        step_es=step_text,
                        result_summary_es=(
                            str(row["result_summary_es"])
                            if row["result_summary_es"] is not None
                            else None
                        ),
                        error_message=(
                            str(row["error_message"])
                            if row["error_message"] is not None
                            else None
                        ),
                        estimated_cost_units=float(row["estimated_cost_units"]),
                        actual_tokens_in=int(row["actual_tokens_in"]),
                        actual_tokens_out=int(row["actual_tokens_out"]),
                        created_at_ms=created_val,
                        updated_at_ms=updated_val,
                        started_at_ms=started_val,
                        finished_at_ms=finished_val,
                    )
                )
            return loaded

        with self.db.transaction() as conn:
            records = _load(conn)

        with self._lock:
            self._tasks.clear()
            for rec in records:
                self._tasks[rec.task_id] = rec
        return len(records)

    async def load_from_db(
        self,
        *,
        mark_stale_failed: bool = True,
        limit: int = 200,
    ) -> int:
        """Versión asíncrona no bloqueante de `load_from_db_sync`."""
        import asyncio

        return await asyncio.to_thread(
            self.load_from_db_sync,
            mark_stale_failed=mark_stale_failed,
            limit=limit,
        )

    @staticmethod
    def _resolve_foreign_keys(
        conn: sqlite3.Connection,
        session_id: str | None,
        origin_turn_id: int | None,
    ) -> tuple[str | None, int | None]:
        db_session_id: str | None = None
        if session_id:
            row = conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if row is not None:
                db_session_id = session_id

        db_turn_id: int | None = None
        if origin_turn_id is not None:
            row = conn.execute("SELECT id FROM turns WHERE id = ?", (origin_turn_id,)).fetchone()
            if row is not None:
                db_turn_id = int(row["id"])
            elif db_session_id is not None:
                row = conn.execute(
                    """
                    SELECT id FROM turns
                    WHERE session_id = ? AND turn_id_runtime = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (db_session_id, origin_turn_id),
                ).fetchone()
                if row is not None:
                    db_turn_id = int(row["id"])
        return db_session_id, db_turn_id

    async def register_queued(
        self,
        *,
        task_id: str,
        session_id: str | None,
        origin_turn_id: int | None,
        agent_role: str,
        model_target: str,
        title: str,
        input_payload_json: str,
        step_es: str = "En cola para ejecución en segundo plano",
        notify_by_voice: bool = True,
        created_at_ms: int | None = None,
    ) -> TaskRecord:
        """Registra una tarea como `queued` en RAM y la persiste en `delegation_log`."""
        now_ms = created_at_ms if created_at_ms is not None else _now_ms()
        record = TaskRecord(
            task_id=task_id,
            session_id=session_id,
            origin_turn_id=origin_turn_id,
            agent_role=agent_role,
            model_target=model_target,
            title=title,
            input_payload_json=input_payload_json,
            status="queued",
            progress_pct=0,
            step_es=step_es,
            result_summary_es=None,
            error_message=None,
            estimated_cost_units=0.0,
            actual_tokens_in=0,
            actual_tokens_out=0,
            created_at_ms=now_ms,
            updated_at_ms=now_ms,
            notify_by_voice=notify_by_voice,
        )
        with self._lock:
            self._tasks[task_id] = record

        def _insert(conn: sqlite3.Connection) -> None:
            db_session_id, db_turn_id = self._resolve_foreign_keys(
                conn, session_id, origin_turn_id
            )
            conn.execute(
                """
                INSERT INTO delegation_log (
                    task_id, session_id, origin_turn_id, agent_role, model_target,
                    title, input_payload_json, status, progress_pct,
                    estimated_cost_units, actual_tokens_in, actual_tokens_out, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', 0, 0.0, 0, 0, ?)
                """,
                (
                    task_id,
                    db_session_id,
                    db_turn_id,
                    agent_role,
                    model_target,
                    title,
                    input_payload_json,
                    now_ms,
                ),
            )

        await self.db.run_sync_tx(_insert)
        return replace(record)

    async def update_task(
        self,
        task_id: str,
        *,
        status: TaskStatus | None = None,
        progress_pct: int | None = None,
        step_es: str | None = None,
        result_summary_es: str | None = None,
        error_message: str | None = None,
        estimated_cost_units: float | None = None,
        actual_tokens_in: int | None = None,
        actual_tokens_out: int | None = None,
        now_ms: int | None = None,
    ) -> TaskRecord | None:
        """Actualiza atómicamente estado/progreso/métricas en RAM y en SQLite `delegation_log`."""
        ts = now_ms if now_ms is not None else _now_ms()
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return None

            if status is not None:
                rec.status = status
                if status == "running" and rec.started_at_ms is None:
                    rec.started_at_ms = ts
                if status in TERMINAL_TASK_STATUSES and rec.finished_at_ms is None:
                    rec.finished_at_ms = ts

            if progress_pct is not None:
                rec.progress_pct = max(0, min(100, int(progress_pct)))
            if step_es is not None:
                rec.step_es = step_es
            if result_summary_es is not None:
                rec.result_summary_es = result_summary_es
            if error_message is not None:
                rec.error_message = error_message
            if estimated_cost_units is not None:
                rec.estimated_cost_units = float(estimated_cost_units)
            if actual_tokens_in is not None:
                rec.actual_tokens_in = max(0, int(actual_tokens_in))
            if actual_tokens_out is not None:
                rec.actual_tokens_out = max(0, int(actual_tokens_out))
            rec.updated_at_ms = ts
            snapshot = replace(rec)

        def _update(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                UPDATE delegation_log
                SET status = ?,
                    progress_pct = ?,
                    result_summary_es = ?,
                    error_message = ?,
                    estimated_cost_units = ?,
                    actual_tokens_in = ?,
                    actual_tokens_out = ?,
                    started_at = ?,
                    finished_at = ?
                WHERE task_id = ?
                """,
                (
                    snapshot.status,
                    snapshot.progress_pct,
                    snapshot.result_summary_es,
                    snapshot.error_message,
                    snapshot.estimated_cost_units,
                    snapshot.actual_tokens_in,
                    snapshot.actual_tokens_out,
                    snapshot.started_at_ms,
                    snapshot.finished_at_ms,
                    task_id,
                ),
            )

        await self.db.run_sync_tx(_update)
        return snapshot

    async def get_db_row(self, task_id: str) -> dict[str, Any] | None:
        """Lee directamente la fila en SQLite `delegation_log` para auditoría y tests."""

        def _read(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                "SELECT * FROM delegation_log WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            return dict(row) if row is not None else None

        return await self.db.run_sync_read(_read)


__all__ = [
    "ACTIVE_TASK_STATUSES",
    "TERMINAL_TASK_STATUSES",
    "TaskRecord",
    "TaskRegistry",
    "TaskStatus",
]
