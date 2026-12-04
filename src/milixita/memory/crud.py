"""Repositorio CRUD transaccional sobre SQLite WAL + FTS5 + sqlite-vec."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from milixita.memory.db import DatabaseManager
from milixita.memory.embeddings import Embedder, serialize_f32
from milixita.memory.retriever import HybridRetriever, row_to_fact_dto, row_to_summary_dto
from milixita.memory.spanish_text import (
    build_fts5_query,
    estimate_tokens_es,
    normalize_spanish,
)
from milixita.server.ws_protocol import FactCategory, MemoryFactDTO, SummaryDTO


DEFAULT_OBSOLESCENCE_SIMILARITY: float = 0.78


def _now_ms() -> int:
    return int(time.time() * 1000)


@dataclass(frozen=True, slots=True)
class SessionRecord:
    """Registro de sesión conversacional persistido en `sessions`."""

    id: str
    started_at: int
    ended_at: int | None
    title: str | None
    active_voice_identity: str
    active_vocal_style: str
    incognito: bool
    summary_status: str
    metadata_json: str


@dataclass(frozen=True, slots=True)
class TurnRecord:
    """Registro de turno conversacional persistido en `turns`."""

    id: int
    session_id: str
    turn_index: int
    turn_id_runtime: int
    role: str
    content: str
    content_normalized: str
    vocal_style: str | None
    stt_confidence: float | None
    audio_duration_ms: int | None
    token_count_est: int
    is_consolidated: bool
    created_at: int


@dataclass(frozen=True, slots=True)
class VoiceProfileRecord:
    """Registro de perfil vocal constante en `voice_profile`."""

    identity_id: str
    display_name: str
    language: str
    anchor_wav_path: str
    anchor_embedding_blob: bytes
    default_style: str
    current_style: str
    style_bank_json: str
    min_similarity_threshold: float
    updated_at: int


@dataclass(frozen=True, slots=True)
class UpsertFactResult:
    """Resultado detallado de inserción/obsolescencia automática de un hecho."""

    fact: MemoryFactDTO | None
    superseded_fact_ids: list[int]
    skipped_incognito: bool = False


def _row_to_session(row: sqlite3.Row) -> SessionRecord:
    return SessionRecord(
        id=str(row["id"]),
        started_at=int(row["started_at"]),
        ended_at=int(row["ended_at"]) if row["ended_at"] is not None else None,
        title=str(row["title"]) if row["title"] is not None else None,
        active_voice_identity=str(row["active_voice_identity"]),
        active_vocal_style=str(row["active_vocal_style"]),
        incognito=bool(row["incognito"]),
        summary_status=str(row["summary_status"]),
        metadata_json=str(row["metadata_json"]),
    )


def _row_to_turn(row: sqlite3.Row) -> TurnRecord:
    return TurnRecord(
        id=int(row["id"]),
        session_id=str(row["session_id"]),
        turn_index=int(row["turn_index"]),
        turn_id_runtime=int(row["turn_id_runtime"]),
        role=str(row["role"]),
        content=str(row["content"]),
        content_normalized=str(row["content_normalized"]),
        vocal_style=str(row["vocal_style"]) if row["vocal_style"] is not None else None,
        stt_confidence=float(row["stt_confidence"]) if row["stt_confidence"] is not None else None,
        audio_duration_ms=(
            int(row["audio_duration_ms"]) if row["audio_duration_ms"] is not None else None
        ),
        token_count_est=int(row["token_count_est"]),
        is_consolidated=bool(row["is_consolidated"]),
        created_at=int(row["created_at"]),
    )


def _row_to_voice_profile(row: sqlite3.Row) -> VoiceProfileRecord:
    return VoiceProfileRecord(
        identity_id=str(row["identity_id"]),
        display_name=str(row["display_name"]),
        language=str(row["language"]),
        anchor_wav_path=str(row["anchor_wav_path"]),
        anchor_embedding_blob=bytes(row["anchor_embedding_blob"]),
        default_style=str(row["default_style"]),
        current_style=str(row["current_style"]),
        style_bank_json=str(row["style_bank_json"]),
        min_similarity_threshold=float(row["min_similarity_threshold"]),
        updated_at=int(row["updated_at"]),
    )


class MemoryRepository:
    """Capa CRUD de memoria persistente con obsolescencia automática y purga física."""

    def __init__(
        self,
        db: DatabaseManager,
        embedder: Embedder,
        retriever: HybridRetriever | None = None,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.retriever = retriever or HybridRetriever(db, embedder)

    # ------------------------------------------------------------------
    # Sesiones
    # ------------------------------------------------------------------

    def create_session(
        self,
        session_id: str | None = None,
        *,
        active_voice_identity: str = "maple_es_v1",
        active_vocal_style: str = "normal",
        incognito: bool = False,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        now_ms: int | None = None,
    ) -> SessionRecord:
        """Crea una sesión nueva en `sessions` dentro de `BEGIN IMMEDIATE`."""
        sid = session_id or str(uuid.uuid4())
        ts_now = now_ms if now_ms is not None else _now_ms()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    id, started_at, title, active_voice_identity,
                    active_vocal_style, incognito, summary_status, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, 'open', ?)
                """,
                (
                    sid,
                    ts_now,
                    title,
                    active_voice_identity,
                    active_vocal_style,
                    1 if incognito else 0,
                    meta_json,
                ),
            )
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
            assert row is not None
            return _row_to_session(row)

    def ensure_session(
        self,
        session_id: str,
        *,
        active_voice_identity: str = "maple_es_v1",
        active_vocal_style: str = "normal",
        incognito: bool = False,
        now_ms: int | None = None,
    ) -> SessionRecord:
        """Devuelve la sesión si existe o la crea de forma idempotente."""
        ts_now = now_ms if now_ms is not None else _now_ms()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if row is not None:
                return _row_to_session(row)
            conn.execute(
                """
                INSERT INTO sessions (
                    id, started_at, title, active_voice_identity,
                    active_vocal_style, incognito, summary_status, metadata_json
                ) VALUES (?, ?, NULL, ?, ?, ?, 'open', '{}')
                """,
                (
                    session_id,
                    ts_now,
                    active_voice_identity,
                    active_vocal_style,
                    1 if incognito else 0,
                ),
            )
            created = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            assert created is not None
            return _row_to_session(created)

    def get_session(self, session_id: str) -> SessionRecord | None:
        """Obtiene una sesión por identificador."""
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            return _row_to_session(row) if row is not None else None

    def set_session_incognito(self, session_id: str, incognito: bool) -> None:
        """Activa o desactiva el modo incógnito de una sesión existente."""
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE sessions SET incognito = ? WHERE id = ?",
                (1 if incognito else 0, session_id),
            )

    def end_session(
        self,
        session_id: str,
        *,
        summary_status: str = "consolidated",
        now_ms: int | None = None,
    ) -> None:
        """Marca el cierre temporal y estado de resumen de una sesión."""
        ts_now = now_ms if now_ms is not None else _now_ms()
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE sessions SET ended_at = ?, summary_status = ? WHERE id = ?",
                (ts_now, summary_status, session_id),
            )

    # ------------------------------------------------------------------
    # Turnos
    # ------------------------------------------------------------------

    def record_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        turn_id_runtime: int,
        vocal_style: str | None = None,
        *,
        stt_confidence: float | None = None,
        audio_duration_ms: int | None = None,
        now_ms: int | None = None,
    ) -> int:
        """Persiste un turno conversacional salvo si la sesión está en modo incógnito."""
        if role not in ("user", "assistant", "system"):
            raise ValueError(f"Rol de turno inválido: {role!r}")

        ts_now = now_ms if now_ms is not None else _now_ms()
        normalized = normalize_spanish(content)
        token_est = estimate_tokens_es(content)

        with self.db.transaction() as conn:
            sess = conn.execute(
                "SELECT incognito FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if sess is None:
                conn.execute(
                    """
                    INSERT INTO sessions (
                        id, started_at, title, active_voice_identity,
                        active_vocal_style, incognito, summary_status, metadata_json
                    ) VALUES (?, ?, NULL, 'maple_es_v1', ?, 0, 'open', '{}')
                    """,
                    (session_id, ts_now, vocal_style or "normal"),
                )
            elif int(sess["incognito"]) == 1:
                return 0

            max_row = conn.execute(
                "SELECT COALESCE(MAX(turn_index), -1) AS max_idx FROM turns WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            next_index = int(max_row["max_idx"]) + 1 if max_row is not None else 0

            cur = conn.execute(
                """
                INSERT INTO turns (
                    session_id, turn_index, turn_id_runtime, role,
                    content, content_normalized, vocal_style,
                    stt_confidence, audio_duration_ms, token_count_est,
                    is_consolidated, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    session_id,
                    next_index,
                    turn_id_runtime,
                    role,
                    content,
                    normalized,
                    vocal_style,
                    stt_confidence,
                    audio_duration_ms,
                    token_est,
                    ts_now,
                ),
            )
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def get_unconsolidated_turns(self, session_id: str) -> list[TurnRecord]:
        """Devuelve turnos no consolidados de la sesión en orden cronológico."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM turns
                WHERE session_id = ? AND is_consolidated = 0
                ORDER BY turn_index ASC
                """,
                (session_id,),
            ).fetchall()
            return [_row_to_turn(r) for r in rows]

    def get_turns(
        self,
        session_id: str,
        *,
        limit: int = 200,
        offset: int = 0,
    ) -> list[TurnRecord]:
        """Lista los turnos de una sesión en orden cronológico."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM turns
                WHERE session_id = ?
                ORDER BY turn_index ASC
                LIMIT ? OFFSET ?
                """,
                (session_id, limit, offset),
            ).fetchall()
            return [_row_to_turn(r) for r in rows]

    def mark_turns_consolidated(self, session_id: str, end_turn_index: int) -> int:
        """Marca como consolidados los turnos con `turn_index <= end_turn_index`."""
        with self.db.transaction() as conn:
            cur = conn.execute(
                """
                UPDATE turns
                SET is_consolidated = 1
                WHERE session_id = ?
                  AND is_consolidated = 0
                  AND turn_index <= ?
                """,
                (session_id, end_turn_index),
            )
            return int(cur.rowcount)

    # ------------------------------------------------------------------
    # Resúmenes
    # ------------------------------------------------------------------

    def save_summary(
        self,
        session_id: str,
        level: str,
        start_turn_index: int,
        end_turn_index: int,
        summary_text: str,
        *,
        supersede_previous_rolling: bool = True,
        now_ms: int | None = None,
    ) -> SummaryDTO:
        """Guarda un resumen episódico e indexa su vector en `summaries_vec`."""
        if level not in ("rolling_window", "session_final", "periodic_digest"):
            raise ValueError(f"Nivel de resumen inválido: {level!r}")

        ts_now = now_ms if now_ms is not None else _now_ms()
        normalized = normalize_spanish(summary_text)
        token_est = estimate_tokens_es(summary_text)
        vec_blob = serialize_f32(self.embedder.embed_one(summary_text))

        with self.db.transaction() as conn:
            old_rolling_ids: list[int] = []
            if level == "rolling_window" and supersede_previous_rolling:
                rows = conn.execute(
                    """
                    SELECT id FROM summaries
                    WHERE session_id = ? AND level = 'rolling_window' AND superseded_by IS NULL
                    """,
                    (session_id,),
                ).fetchall()
                old_rolling_ids = [int(r["id"]) for r in rows]

            cur = conn.execute(
                """
                INSERT INTO summaries (
                    session_id, level, start_turn_index, end_turn_index,
                    summary_text, summary_normalized, token_count_est,
                    superseded_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    session_id,
                    level,
                    start_turn_index,
                    end_turn_index,
                    summary_text,
                    normalized,
                    token_est,
                    ts_now,
                ),
            )
            assert cur.lastrowid is not None
            new_id = int(cur.lastrowid)

            conn.execute(
                "INSERT INTO summaries_vec(summary_id, embedding) VALUES (?, ?)",
                (new_id, vec_blob),
            )

            for old_id in old_rolling_ids:
                conn.execute(
                    "UPDATE summaries SET superseded_by = ? WHERE id = ?",
                    (new_id, old_id),
                )
                conn.execute("DELETE FROM summaries_vec WHERE summary_id = ?", (old_id,))

            row = conn.execute("SELECT * FROM summaries WHERE id = ?", (new_id,)).fetchone()
            assert row is not None
            return row_to_summary_dto(row)

    def get_active_rolling_summary(self, session_id: str) -> SummaryDTO | None:
        """Obtiene el resumen `rolling_window` vigente de una sesión."""
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM summaries
                WHERE session_id = ?
                  AND level = 'rolling_window'
                  AND superseded_by IS NULL
                ORDER BY created_at DESC, id DESC
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()
            return row_to_summary_dto(row) if row is not None else None

    def get_session_summaries(
        self,
        session_id: str,
        *,
        include_superseded: bool = False,
    ) -> list[SummaryDTO]:
        """Lista los resúmenes de una sesión."""
        with self.db.connection() as conn:
            sql = "SELECT * FROM summaries WHERE session_id = ?"
            if not include_superseded:
                sql += " AND superseded_by IS NULL"
            sql += " ORDER BY created_at ASC, id ASC"
            rows = conn.execute(sql, (session_id,)).fetchall()
            return [row_to_summary_dto(r) for r in rows]

    # ------------------------------------------------------------------
    # Hechos (CRUD + obsolescencia automática + purga física)
    # ------------------------------------------------------------------

    def upsert_fact_detailed(
        self,
        fact_key: str,
        category: str | FactCategory,
        content: str,
        *,
        confidence: float = 0.9,
        subject: str = "usuario",
        source_session_id: str | None = None,
        source_turn_id: int | None = None,
        valid_until: int | None = None,
        similarity_threshold: float = DEFAULT_OBSOLESCENCE_SIMILARITY,
        contradiction_checker: Callable[[str, str], bool] | None = None,
        now_ms: int | None = None,
    ) -> UpsertFactResult:
        """Inserta un hecho nuevo detectando obsolescencia automática en `BEGIN IMMEDIATE`."""
        resolved_cat = FactCategory(str(category)).value
        clamped_conf = min(1.0, max(0.0, float(confidence)))
        ts_now = now_ms if now_ms is not None else _now_ms()
        normalized = normalize_spanish(content)
        vec_blob = serialize_f32(self.embedder.embed_one(content))
        max_distance = (1.0 - similarity_threshold) + 1e-6

        with self.db.transaction() as conn:
            if source_session_id is not None:
                sess = conn.execute(
                    "SELECT incognito FROM sessions WHERE id = ?",
                    (source_session_id,),
                ).fetchone()
                if sess is not None and int(sess["incognito"]) == 1:
                    return UpsertFactResult(
                        fact=None,
                        superseded_fact_ids=[],
                        skipped_incognito=True,
                    )

            # 1) Hechos vigentes con el mismo fact_key
            key_rows = conn.execute(
                """
                SELECT id, content
                FROM facts
                WHERE fact_key = ?
                  AND is_deleted = 0
                  AND superseded_by IS NULL
                  AND (valid_until IS NULL OR valid_until > ?)
                """,
                (fact_key, ts_now),
            ).fetchall()
            superseded_ids: dict[int, None] = {int(r["id"]): None for r in key_rows}

            # 2) Hechos vigentes por similitud coseno >= 0.78 (distance < 0.22) en misma categoría
            vec_rows = conn.execute(
                """
                WITH vec_candidates AS (
                    SELECT fact_id, distance
                    FROM facts_vec
                    WHERE embedding MATCH ? AND k = ?
                )
                SELECT f.id, f.content, vc.distance
                FROM vec_candidates vc
                JOIN facts f ON f.id = vc.fact_id
                WHERE f.category = ?
                  AND f.is_deleted = 0
                  AND f.superseded_by IS NULL
                  AND (f.valid_until IS NULL OR f.valid_until > ?)
                  AND vc.distance < ?
                ORDER BY vc.distance ASC
                """,
                (vec_blob, 25, resolved_cat, ts_now, max_distance),
            ).fetchall()

            for vr in vec_rows:
                old_id = int(vr["id"])
                if old_id in superseded_ids:
                    continue
                if contradiction_checker is not None:
                    if not contradiction_checker(str(vr["content"]), content):
                        continue
                superseded_ids[old_id] = None

            # 3) Insertar nuevo hecho (dispara trg_facts_ai -> facts_fts)
            cur = conn.execute(
                """
                INSERT INTO facts (
                    fact_key, category, subject, content, content_normalized,
                    confidence, source_session_id, source_turn_id,
                    valid_from, valid_until, superseded_by, is_deleted,
                    access_count, last_accessed_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, 0, NULL, ?, ?)
                """,
                (
                    fact_key,
                    resolved_cat,
                    subject,
                    content,
                    normalized,
                    clamped_conf,
                    source_session_id,
                    source_turn_id,
                    ts_now,
                    valid_until,
                    ts_now,
                    ts_now,
                ),
            )
            assert cur.lastrowid is not None
            new_id = int(cur.lastrowid)

            # 4) Insertar vector en facts_vec
            conn.execute(
                "INSERT INTO facts_vec(fact_id, embedding) VALUES (?, ?)",
                (new_id, vec_blob),
            )

            # 5) Marcar obsoletos los anteriores y limpiar sus vectores en facts_vec
            superseded_list = list(superseded_ids.keys())
            for old_id in superseded_list:
                conn.execute(
                    """
                    UPDATE facts
                    SET valid_until = ?, superseded_by = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (ts_now, new_id, ts_now, old_id),
                )
                conn.execute("DELETE FROM facts_vec WHERE fact_id = ?", (old_id,))

            row = conn.execute("SELECT * FROM facts WHERE id = ?", (new_id,)).fetchone()
            assert row is not None
            return UpsertFactResult(
                fact=row_to_fact_dto(row),
                superseded_fact_ids=superseded_list,
                skipped_incognito=False,
            )

    def upsert_fact(
        self,
        fact_key: str,
        category: str | FactCategory,
        content: str,
        *,
        confidence: float = 0.9,
        subject: str = "usuario",
        source_session_id: str | None = None,
        source_turn_id: int | None = None,
        valid_until: int | None = None,
        similarity_threshold: float = DEFAULT_OBSOLESCENCE_SIMILARITY,
        contradiction_checker: Callable[[str, str], bool] | None = None,
        now_ms: int | None = None,
    ) -> MemoryFactDTO | None:
        """Inserta o versiona un hecho con detección automática de obsolescencia."""
        res = self.upsert_fact_detailed(
            fact_key=fact_key,
            category=category,
            content=content,
            confidence=confidence,
            subject=subject,
            source_session_id=source_session_id,
            source_turn_id=source_turn_id,
            valid_until=valid_until,
            similarity_threshold=similarity_threshold,
            contradiction_checker=contradiction_checker,
            now_ms=now_ms,
        )
        return res.fact

    def correct_fact(
        self,
        fact_id: int,
        new_content: str,
        new_category: str | FactCategory | None = None,
        *,
        confidence: float = 1.0,
        now_ms: int | None = None,
    ) -> MemoryFactDTO:
        """Corrige un hecho existente versionándolo con `superseded_by` y `confidence=1.0`."""
        ts_now = now_ms if now_ms is not None else _now_ms()
        normalized = normalize_spanish(new_content)
        vec_blob = serialize_f32(self.embedder.embed_one(new_content))
        clamped_conf = min(1.0, max(0.0, float(confidence)))

        with self.db.transaction() as conn:
            old_row = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
            if old_row is None:
                raise KeyError(f"Hecho no encontrado: {fact_id}")
            if int(old_row["is_deleted"]) == 1:
                raise ValueError(f"No se puede corregir un hecho eliminado: {fact_id}")

            resolved_cat = (
                FactCategory(str(new_category)).value
                if new_category is not None
                else str(old_row["category"])
            )

            cur = conn.execute(
                """
                INSERT INTO facts (
                    fact_key, category, subject, content, content_normalized,
                    confidence, source_session_id, source_turn_id,
                    valid_from, valid_until, superseded_by, is_deleted,
                    access_count, last_accessed_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0, 0, NULL, ?, ?)
                """,
                (
                    str(old_row["fact_key"]),
                    resolved_cat,
                    str(old_row["subject"]),
                    new_content,
                    normalized,
                    clamped_conf,
                    old_row["source_session_id"],
                    old_row["source_turn_id"],
                    ts_now,
                    ts_now,
                    ts_now,
                ),
            )
            assert cur.lastrowid is not None
            new_id = int(cur.lastrowid)

            conn.execute(
                "INSERT INTO facts_vec(fact_id, embedding) VALUES (?, ?)",
                (new_id, vec_blob),
            )
            conn.execute(
                """
                UPDATE facts
                SET valid_until = ?, superseded_by = ?, updated_at = ?
                WHERE id = ?
                """,
                (ts_now, new_id, ts_now, fact_id),
            )
            conn.execute("DELETE FROM facts_vec WHERE fact_id = ?", (fact_id,))

            new_row = conn.execute("SELECT * FROM facts WHERE id = ?", (new_id,)).fetchone()
            assert new_row is not None
            return row_to_fact_dto(new_row)

    def delete_fact(
        self,
        fact_id: int,
        *,
        hard_purge_index: bool = True,
        now_ms: int | None = None,
    ) -> bool:
        """Marca `is_deleted=1` (limpia `facts_fts` por trigger) y purga `facts_vec`."""
        ts_now = now_ms if now_ms is not None else _now_ms()
        with self.db.transaction() as conn:
            existing = conn.execute("SELECT id FROM facts WHERE id = ?", (fact_id,)).fetchone()
            if existing is None:
                return False

            conn.execute(
                """
                UPDATE facts
                SET is_deleted = 1,
                    valid_until = COALESCE(valid_until, ?),
                    updated_at = ?
                WHERE id = ?
                """,
                (ts_now, ts_now, fact_id),
            )
            if hard_purge_index:
                conn.execute("DELETE FROM facts_vec WHERE fact_id = ?", (fact_id,))
            return True

    def forget_topic(
        self,
        topic_query: str,
        *,
        similarity_threshold: float = 0.55,
        limit: int = 25,
        now_ms: int | None = None,
    ) -> list[int]:
        """Olvida hechos vigentes asociados a un tema y los purga de `facts_fts`/`facts_vec`."""
        if not topic_query or not topic_query.strip():
            return []

        ts_now = now_ms if now_ms is not None else _now_ms()
        fts_query = build_fts5_query(topic_query)
        vec_blob = serialize_f32(self.embedder.embed_one(topic_query))
        max_distance = (1.0 - similarity_threshold) + 1e-6

        with self.db.transaction() as conn:
            target_ids: set[int] = set()

            if fts_query:
                fts_rows = conn.execute(
                    """
                    SELECT f.id
                    FROM facts_fts
                    JOIN facts f ON f.id = facts_fts.rowid
                    WHERE facts_fts MATCH ?
                      AND f.is_deleted = 0
                      AND f.superseded_by IS NULL
                      AND (f.valid_until IS NULL OR f.valid_until > ?)
                    LIMIT ?
                    """,
                    (fts_query, ts_now, limit),
                ).fetchall()
                for row in fts_rows:
                    target_ids.add(int(row["id"]))

            vec_rows = conn.execute(
                """
                WITH vec_candidates AS (
                    SELECT fact_id, distance
                    FROM facts_vec
                    WHERE embedding MATCH ? AND k = ?
                )
                SELECT f.id
                FROM vec_candidates vc
                JOIN facts f ON f.id = vc.fact_id
                WHERE f.is_deleted = 0
                  AND f.superseded_by IS NULL
                  AND (f.valid_until IS NULL OR f.valid_until > ?)
                  AND vc.distance <= ?
                LIMIT ?
                """,
                (vec_blob, max(limit, 25), ts_now, max_distance, limit),
            ).fetchall()
            for row in vec_rows:
                target_ids.add(int(row["id"]))

            deleted_ids = sorted(target_ids)
            for fid in deleted_ids:
                conn.execute(
                    """
                    UPDATE facts
                    SET is_deleted = 1,
                        valid_until = COALESCE(valid_until, ?),
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (ts_now, ts_now, fid),
                )
                conn.execute("DELETE FROM facts_vec WHERE fact_id = ?", (fid,))

            return deleted_ids

    def get_fact(self, fact_id: int) -> MemoryFactDTO | None:
        """Obtiene un hecho por su ID primario."""
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
            return row_to_fact_dto(row) if row is not None else None

    def query_facts(
        self,
        *,
        query: str | None = None,
        category: str | FactCategory | None = None,
        include_superseded: bool = False,
        include_deleted: bool = False,
        limit: int = 50,
        offset: int = 0,
        now_ms: int | None = None,
    ) -> tuple[list[MemoryFactDTO], int]:
        """Consulta/pagina hechos para el visor UI con soporte de historial y filtros."""
        ts_now = now_ms if now_ms is not None else _now_ms()
        cat_filter = FactCategory(str(category)).value if category is not None else None

        if query and query.strip() and not include_superseded and not include_deleted:
            all_hits = self.retriever.search_facts(
                query,
                limit=max(limit + offset, 50),
                now_ms=ts_now,
                category=cat_filter,
            )
            total = len(all_hits)
            return all_hits[offset : offset + limit], total

        clauses: list[str] = []
        params: list[object] = []

        if not include_deleted:
            clauses.append("is_deleted = 0")
        if not include_superseded:
            clauses.append("superseded_by IS NULL")
            clauses.append("(valid_until IS NULL OR valid_until > ?)")
            params.append(ts_now)
        if cat_filter is not None:
            clauses.append("category = ?")
            params.append(cat_filter)
        if query and query.strip():
            norm_q = normalize_spanish(query)
            raw_q = query.strip().casefold()
            escaped_norm = norm_q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            escaped_raw = raw_q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            if norm_q:
                clauses.append("(content_normalized LIKE ? ESCAPE '\\' OR fact_key LIKE ? ESCAPE '\\')")
                params.extend([f"%{escaped_norm}%", f"%{escaped_raw}%"])
            else:
                clauses.append("fact_key LIKE ? ESCAPE '\\'")
                params.append(f"%{escaped_raw}%")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self.db.connection() as conn:
            count_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM facts {where_sql}",
                params,
            ).fetchone()
            total = int(count_row["cnt"]) if count_row is not None else 0

            rows = conn.execute(
                f"""
                SELECT *
                FROM facts
                {where_sql}
                ORDER BY updated_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()
            return [row_to_fact_dto(r) for r in rows], total

    # ------------------------------------------------------------------
    # Perfil vocal
    # ------------------------------------------------------------------

    def upsert_voice_profile(
        self,
        *,
        identity_id: str,
        display_name: str,
        anchor_wav_path: str,
        anchor_embedding_blob: bytes,
        default_style: str = "normal",
        current_style: str = "normal",
        style_bank: dict[str, Any] | None = None,
        min_similarity_threshold: float = 0.82,
        language: str = "es",
        now_ms: int | None = None,
    ) -> VoiceProfileRecord:
        """Inserta o actualiza la configuración del perfil vocal constante en `voice_profile`."""
        ts_now = now_ms if now_ms is not None else _now_ms()
        bank_json = json.dumps(style_bank or {}, ensure_ascii=False)

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO voice_profile (
                    identity_id, display_name, language, anchor_wav_path,
                    anchor_embedding_blob, default_style, current_style,
                    style_bank_json, min_similarity_threshold, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(identity_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    language = excluded.language,
                    anchor_wav_path = excluded.anchor_wav_path,
                    anchor_embedding_blob = excluded.anchor_embedding_blob,
                    default_style = excluded.default_style,
                    current_style = excluded.current_style,
                    style_bank_json = excluded.style_bank_json,
                    min_similarity_threshold = excluded.min_similarity_threshold,
                    updated_at = excluded.updated_at
                """,
                (
                    identity_id,
                    display_name,
                    language,
                    anchor_wav_path,
                    anchor_embedding_blob,
                    default_style,
                    current_style,
                    bank_json,
                    min_similarity_threshold,
                    ts_now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM voice_profile WHERE identity_id = ?",
                (identity_id,),
            ).fetchone()
            assert row is not None
            return _row_to_voice_profile(row)

    def get_voice_profile(self, identity_id: str) -> VoiceProfileRecord | None:
        """Obtiene el perfil vocal por `identity_id`."""
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM voice_profile WHERE identity_id = ?",
                (identity_id,),
            ).fetchone()
            return _row_to_voice_profile(row) if row is not None else None

    def update_vocal_style(
        self,
        identity_id: str,
        current_style: str,
        *,
        persist_default: bool = False,
        now_ms: int | None = None,
    ) -> bool:
        """Actualiza el estilo vocal activo (y opcionalmente el por defecto) del perfil."""
        ts_now = now_ms if now_ms is not None else _now_ms()
        with self.db.transaction() as conn:
            if persist_default:
                cur = conn.execute(
                    """
                    UPDATE voice_profile
                    SET current_style = ?, default_style = ?, updated_at = ?
                    WHERE identity_id = ?
                    """,
                    (current_style, current_style, ts_now, identity_id),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE voice_profile
                    SET current_style = ?, updated_at = ?
                    WHERE identity_id = ?
                    """,
                    (current_style, ts_now, identity_id),
                )
            return int(cur.rowcount) > 0


__all__ = [
    "DEFAULT_OBSOLESCENCE_SIMILARITY",
    "MemoryRepository",
    "SessionRecord",
    "TurnRecord",
    "UpsertFactResult",
    "VoiceProfileRecord",
]
