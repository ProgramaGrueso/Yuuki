"""Consolidación asíncrona de memoria: resumen rolling, extracción JSON y fallback heurístico."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import sqlite3
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from milixita.memory.crud import DEFAULT_OBSOLESCENCE_SIMILARITY, MemoryRepository, TurnRecord
from milixita.memory.db import DatabaseManager
from milixita.memory.embeddings import Embedder, serialize_f32
from milixita.memory.spanish_text import build_fts5_query, estimate_tokens_es, normalize_spanish
from milixita.server.ws_protocol import FactCategory


FactOpAction = Literal["upsert", "supersede", "retract"]

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)
_VALID_CATEGORIES: frozenset[str] = frozenset(c.value for c in FactCategory)

# Patrones deterministas para extracción de respaldo en español sin LLM
_HEURISTIC_RULES: tuple[tuple[re.Pattern[str], FactOpAction, str, str, float], ...] = (
    (
        re.compile(r"\b(?:me llamo|mi nombre es)\s+([A-ZÁÉÍÓÚÑa-záéíóúñ][A-Za-zÁÉÍÓÚÑáéíóúñ\s]{1,40})", re.IGNORECASE),
        "upsert",
        "usuario.nombre",
        "identidad",
        0.95,
    ),
    (
        re.compile(r"\b(?:ahora\s+)?(?:vivo|resido|me mud[eé])\s+(?:en|a)\s+([^.!?\n]{2,60})", re.IGNORECASE),
        "supersede",
        "usuario.residencia",
        "identidad",
        0.90,
    ),
    (
        re.compile(r"\bya no (?:vivo|trabajo)\s+en\s+([^.!?\n]{2,60})", re.IGNORECASE),
        "retract",
        "usuario.ubicacion_anterior",
        "otro",
        0.90,
    ),
    (
        re.compile(r"\b(?:ahora\s+)?trabajo\s+(?:en|como|de)\s+([^.!?\n]{2,70})", re.IGNORECASE),
        "supersede",
        "usuario.trabajo",
        "trabajo_proyecto",
        0.88,
    ),
    (
        re.compile(r"\b(?:prefiero|me gusta mucho|me encanta)\s+([^.!?\n]{2,70})", re.IGNORECASE),
        "upsert",
        "usuario.preferencia",
        "preferencia",
        0.85,
    ),
    (
        re.compile(r"\b(?:no me gusta|odio|detesto)\s+([^.!?\n]{2,70})", re.IGNORECASE),
        "upsert",
        "usuario.disgusto",
        "preferencia",
        0.85,
    ),
    (
        re.compile(r"\b(?:siempre|recuerda que siempre|de ahora en adelante)\s+([^.!?\n]{4,100})", re.IGNORECASE),
        "upsert",
        "usuario.instruccion",
        "instruccion_permanente",
        0.90,
    ),
)


@dataclass(frozen=True, slots=True)
class ConsolidationJob:
    """Trabajo encolado para consolidar un rango de turnos no consolidados."""

    session_id: str
    start_turn_index: int
    end_turn_index: int
    enqueued_at_ms: int


@dataclass(frozen=True, slots=True)
class ExtractedFactOp:
    """Operación declarativa sobre un hecho extraído por consolidación."""

    action: FactOpAction
    fact_key: str
    category: str
    content: str
    confidence: float = 0.85
    target_fact_key: str | None = None
    subject: str = "usuario"


@dataclass(frozen=True, slots=True)
class ConsolidationPayload:
    """Resultado estructurado de resumen + hechos extraídos."""

    summary_text: str
    facts: list[ExtractedFactOp]


@dataclass(frozen=True, slots=True)
class ConsolidationResult:
    """Resultado persistido tras consolidar turnos en SQLite."""

    session_id: str
    consolidated_turns: int
    start_turn_index: int | None
    end_turn_index: int | None
    summary_id: int | None
    upserted_fact_ids: list[int]
    retracted_fact_ids: list[int]
    used_fallback: bool
    skipped_incognito: bool = False


LLMExtractCallback = Callable[[str], str | Awaitable[str]]


def build_consolidation_prompt(
    turns: Sequence[TurnRecord],
    previous_summary: str | None,
) -> str:
    """Construye el prompt en español puro para extracción JSON estricta."""
    prev_block = previous_summary.strip() if previous_summary else "(Sin resumen previo)"
    turns_lines = [f"- [{t.role}] (t#{t.turn_index}): {t.content.strip()}" for t in turns]
    turns_block = "\n".join(turns_lines)
    return (
        "Eres un extractor de memoria episódica y semántica en español.\n"
        "Analiza el resumen previo y los turnos recientes y responde ÚNICAMENTE con un objeto JSON válido:\n"
        "{\n"
        '  "summary_text": "Resumen conciso en español manteniendo hechos y acuerdos clave.",\n'
        '  "facts": [\n'
        "    {\n"
        '      "action": "upsert" | "supersede" | "retract",\n'
        '      "fact_key": "dominio.atributo",\n'
        '      "target_fact_key": "opcional_si_reemplaza_o_retracta",\n'
        '      "category": "identidad|preferencia|relacion|trabajo_proyecto|rutina_horario|salud_contexto|instruccion_permanente|otro",\n'
        '      "subject": "usuario",\n'
        '      "content": "Afirmación breve en español.",\n'
        '      "confidence": 0.90\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        f"Resumen previo:\n{prev_block}\n\n"
        f"Turnos a consolidar:\n{turns_block}\n"
    )


def _extract_json_object_text(raw: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    start = cleaned.find("{")
    if start == -1:
        raise ValueError("No se encontró objeto JSON '{...}' en la salida del consolidator.")

    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return cleaned[start : idx + 1]

    raise ValueError("Objeto JSON desbalanceado en la salida del consolidator.")


def parse_consolidation_json(raw_text: str) -> ConsolidationPayload:
    """Parser JSON resiliente para respuestas de consolidación del LLM."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Respuesta de consolidación vacía.")

    json_str = _extract_json_object_text(raw_text)
    data = json.loads(json_str)
    if not isinstance(data, dict):
        raise ValueError("El payload raíz de consolidación debe ser un objeto JSON.")

    summary_raw = data.get("summary_text")
    if summary_raw is None:
        summary_raw = data.get("summary")
    if not isinstance(summary_raw, str) or not summary_raw.strip():
        raise ValueError("Falta 'summary_text' válido en el JSON de consolidación.")

    raw_facts = data.get("facts", [])
    if not isinstance(raw_facts, list):
        raise ValueError("'facts' debe ser una lista en el JSON de consolidación.")

    parsed_facts: list[ExtractedFactOp] = []
    for idx, item in enumerate(raw_facts):
        if not isinstance(item, dict):
            continue
        action_raw = str(item.get("action", "upsert")).strip().lower()
        action: FactOpAction
        if action_raw in ("upsert", "supersede", "retract"):
            action = action_raw  # type: ignore[assignment]
        else:
            action = "upsert"

        content_raw = str(item.get("content", "")).strip()
        if not content_raw:
            continue

        category_raw = str(item.get("category", "otro")).strip().lower()
        category = category_raw if category_raw in _VALID_CATEGORIES else "otro"

        fact_key_raw = str(item.get("fact_key", "")).strip()
        if not fact_key_raw:
            slug = "_".join(normalize_spanish(content_raw).split(" ")[:4]) or f"item_{idx}"
            fact_key_raw = f"{category}.{slug}"

        target_key_raw = item.get("target_fact_key")
        target_fact_key = (
            str(target_key_raw).strip() if target_key_raw is not None and str(target_key_raw).strip() else None
        )

        subject_raw = str(item.get("subject", "usuario")).strip() or "usuario"

        try:
            conf = float(item.get("confidence", 0.85))
        except (TypeError, ValueError):
            conf = 0.85
        conf = min(1.0, max(0.0, conf))

        parsed_facts.append(
            ExtractedFactOp(
                action=action,
                fact_key=fact_key_raw,
                category=category,
                content=content_raw,
                confidence=conf,
                target_fact_key=target_fact_key,
                subject=subject_raw,
            )
        )

    return ConsolidationPayload(summary_text=summary_raw.strip(), facts=parsed_facts)


def heuristic_consolidate(
    turns: Sequence[TurnRecord],
    previous_summary: str | None = None,
) -> ConsolidationPayload:
    """Fallback determinista sin LLM: resume turnos y extrae hechos españoles básicos."""
    snippets: list[str] = []
    if previous_summary and previous_summary.strip():
        prev_trimmed = previous_summary.strip()
        if len(prev_trimmed) > 360:
            prev_trimmed = prev_trimmed[:357].rstrip() + "..."
        snippets.append(prev_trimmed)

    for turn in turns:
        text = " ".join(turn.content.strip().split())
        if not text:
            continue
        short = text if len(text) <= 140 else text[:137].rstrip() + "..."
        speaker = "Usuario" if turn.role == "user" else "Milixita"
        snippets.append(f"{speaker}: {short}")

    summary_text = " | ".join(snippets) if snippets else "Conversación consolidada sin contenido textual."
    if len(summary_text) > 1200:
        summary_text = summary_text[:1197].rstrip() + "..."

    extracted: list[ExtractedFactOp] = []
    seen_keys_content: set[tuple[str, str]] = set()
    for turn in turns:
        if turn.role != "user":
            continue
        for pattern, action, base_key, category, confidence in _HEURISTIC_RULES:
            for match in pattern.finditer(turn.content):
                captured = match.group(0).strip().rstrip(".,;:")
                if not captured:
                    continue
                norm = normalize_spanish(captured)
                if not norm:
                    continue
                sig = (base_key, norm)
                if sig in seen_keys_content:
                    continue
                seen_keys_content.add(sig)
                extracted.append(
                    ExtractedFactOp(
                        action=action,
                        fact_key=base_key,
                        category=category,
                        content=captured,
                        confidence=confidence,
                        target_fact_key=base_key if action in ("supersede", "retract") else None,
                    )
                )

    return ConsolidationPayload(summary_text=summary_text, facts=extracted)


class MemoryConsolidator:
    """Ejecuta consolidación de turnos en SQLite dentro de una transacción `BEGIN IMMEDIATE`."""

    def __init__(
        self,
        db: DatabaseManager,
        embedder: Embedder,
        repository: MemoryRepository | None = None,
        *,
        llm_extractor: LLMExtractCallback | None = None,
        protected_recent_turns: int = 4,
        similarity_threshold: float = DEFAULT_OBSOLESCENCE_SIMILARITY,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.repository = repository or MemoryRepository(db, embedder)
        self.llm_extractor = llm_extractor
        self.protected_recent_turns = protected_recent_turns
        self.similarity_threshold = similarity_threshold

    async def _run_extractor(
        self,
        turns: Sequence[TurnRecord],
        previous_summary: str | None,
    ) -> tuple[ConsolidationPayload, bool]:
        if self.llm_extractor is None:
            return heuristic_consolidate(turns, previous_summary), True

        prompt = build_consolidation_prompt(turns, previous_summary)
        try:
            raw = self.llm_extractor(prompt)
            if inspect.isawaitable(raw):
                raw_text = await raw
            else:
                raw_text = raw
            return parse_consolidation_json(str(raw_text)), False
        except Exception:
            return heuristic_consolidate(turns, previous_summary), True

    async def consolidate(
        self,
        session_id: str,
        *,
        start_turn_index: int | None = None,
        end_turn_index: int | None = None,
        include_protected: bool = False,
        now_ms: int | None = None,
    ) -> ConsolidationResult:
        """Consolida turnos no consolidados de `session_id` respetando `incognito`."""
        session = await asyncio.to_thread(self.repository.get_session, session_id)
        if session is None or session.incognito:
            return ConsolidationResult(
                session_id=session_id,
                consolidated_turns=0,
                start_turn_index=None,
                end_turn_index=None,
                summary_id=None,
                upserted_fact_ids=[],
                retracted_fact_ids=[],
                used_fallback=False,
                skipped_incognito=bool(session is not None and session.incognito),
            )

        unconsolidated = await asyncio.to_thread(
            self.repository.get_unconsolidated_turns,
            session_id,
        )
        if not unconsolidated:
            return ConsolidationResult(
                session_id=session_id,
                consolidated_turns=0,
                start_turn_index=None,
                end_turn_index=None,
                summary_id=None,
                upserted_fact_ids=[],
                retracted_fact_ids=[],
                used_fallback=False,
            )

        if start_turn_index is not None or end_turn_index is not None:
            lo = start_turn_index if start_turn_index is not None else unconsolidated[0].turn_index
            hi = end_turn_index if end_turn_index is not None else unconsolidated[-1].turn_index
            turns_to_consolidate = [t for t in unconsolidated if lo <= t.turn_index <= hi]
        elif include_protected:
            turns_to_consolidate = unconsolidated
        else:
            cutoff = max(0, len(unconsolidated) - self.protected_recent_turns)
            turns_to_consolidate = unconsolidated[:cutoff]

        if not turns_to_consolidate:
            return ConsolidationResult(
                session_id=session_id,
                consolidated_turns=0,
                start_turn_index=None,
                end_turn_index=None,
                summary_id=None,
                upserted_fact_ids=[],
                retracted_fact_ids=[],
                used_fallback=False,
            )

        prev_summary = await asyncio.to_thread(
            self.repository.get_active_rolling_summary,
            session_id,
        )
        payload, used_fallback = await self._run_extractor(
            turns_to_consolidate,
            prev_summary.summary_text if prev_summary is not None else None,
        )

        # Precalcular embeddings fuera del lock SQLite
        texts_to_embed = [payload.summary_text] + [op.content for op in payload.facts]
        embeddings = await asyncio.to_thread(self.embedder.embed_batch, texts_to_embed)
        summary_blob = serialize_f32(embeddings[0])
        fact_blobs = [serialize_f32(embeddings[i + 1]) for i in range(len(payload.facts))]

        ts_now = now_ms if now_ms is not None else int(time.time() * 1000)
        range_start = turns_to_consolidate[0].turn_index
        range_end = turns_to_consolidate[-1].turn_index
        source_turn_id = turns_to_consolidate[-1].id
        max_distance = (1.0 - self.similarity_threshold) + 1e-6

        def _apply_tx(conn: sqlite3.Connection) -> tuple[int, list[int], list[int]]:
            sess_row = conn.execute(
                "SELECT incognito FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if sess_row is not None and int(sess_row["incognito"]) == 1:
                return 0, [], []

            old_rolling_rows = conn.execute(
                """
                SELECT id FROM summaries
                WHERE session_id = ? AND level = 'rolling_window' AND superseded_by IS NULL
                """,
                (session_id,),
            ).fetchall()

            sum_cur = conn.execute(
                """
                INSERT INTO summaries (
                    session_id, level, start_turn_index, end_turn_index,
                    summary_text, summary_normalized, token_count_est,
                    superseded_by, created_at
                ) VALUES (?, 'rolling_window', ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    session_id,
                    range_start,
                    range_end,
                    payload.summary_text,
                    normalize_spanish(payload.summary_text),
                    estimate_tokens_es(payload.summary_text),
                    ts_now,
                ),
            )
            assert sum_cur.lastrowid is not None
            summary_id = int(sum_cur.lastrowid)

            conn.execute(
                "INSERT INTO summaries_vec(summary_id, embedding) VALUES (?, ?)",
                (summary_id, summary_blob),
            )
            for old_row in old_rolling_rows:
                old_sid = int(old_row["id"])
                conn.execute(
                    "UPDATE summaries SET superseded_by = ? WHERE id = ?",
                    (summary_id, old_sid),
                )
                conn.execute("DELETE FROM summaries_vec WHERE summary_id = ?", (old_sid,))

            upserted_ids: list[int] = []
            retracted_ids: list[int] = []

            for op, f_blob in zip(payload.facts, fact_blobs, strict=True):
                if op.action == "retract":
                    target_ids: set[int] = set()
                    keys_to_check = [k for k in (op.target_fact_key, op.fact_key) if k]
                    if keys_to_check:
                        placeholders = ",".join("?" for _ in keys_to_check)
                        rows_by_key = conn.execute(
                            f"""
                            SELECT id FROM facts
                            WHERE fact_key IN ({placeholders})
                              AND is_deleted = 0
                              AND superseded_by IS NULL
                              AND (valid_until IS NULL OR valid_until > ?)
                            """,
                            [*keys_to_check, ts_now],
                        ).fetchall()
                        for r in rows_by_key:
                            target_ids.add(int(r["id"]))

                    fts_q = build_fts5_query(op.content)
                    if fts_q:
                        rows_fts = conn.execute(
                            """
                            SELECT f.id
                            FROM facts_fts
                            JOIN facts f ON f.id = facts_fts.rowid
                            WHERE facts_fts MATCH ?
                              AND f.is_deleted = 0
                              AND f.superseded_by IS NULL
                              AND (f.valid_until IS NULL OR f.valid_until > ?)
                            LIMIT 10
                            """,
                            (fts_q, ts_now),
                        ).fetchall()
                        for r in rows_fts:
                            target_ids.add(int(r["id"]))

                    rows_vec = conn.execute(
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
                          AND vc.distance < ?
                        """,
                        (f_blob, 10, ts_now, max_distance),
                    ).fetchall()
                    for r in rows_vec:
                        target_ids.add(int(r["id"]))

                    for fid in sorted(target_ids):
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
                        retracted_ids.append(fid)
                    continue

                # upsert | supersede
                superseded_ids: set[int] = set()
                keys_to_match = [op.fact_key]
                if op.target_fact_key and op.target_fact_key != op.fact_key:
                    keys_to_match.append(op.target_fact_key)
                placeholders = ",".join("?" for _ in keys_to_match)
                key_rows = conn.execute(
                    f"""
                    SELECT id FROM facts
                    WHERE fact_key IN ({placeholders})
                      AND is_deleted = 0
                      AND superseded_by IS NULL
                      AND (valid_until IS NULL OR valid_until > ?)
                    """,
                    [*keys_to_match, ts_now],
                ).fetchall()
                for r in key_rows:
                    superseded_ids.add(int(r["id"]))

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
                    WHERE f.category = ?
                      AND f.is_deleted = 0
                      AND f.superseded_by IS NULL
                      AND (f.valid_until IS NULL OR f.valid_until > ?)
                      AND vc.distance < ?
                    """,
                    (f_blob, 20, op.category, ts_now, max_distance),
                ).fetchall()
                for r in vec_rows:
                    superseded_ids.add(int(r["id"]))

                fact_cur = conn.execute(
                    """
                    INSERT INTO facts (
                        fact_key, category, subject, content, content_normalized,
                        confidence, source_session_id, source_turn_id,
                        valid_from, valid_until, superseded_by, is_deleted,
                        access_count, last_accessed_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0, 0, NULL, ?, ?)
                    """,
                    (
                        op.fact_key,
                        op.category,
                        op.subject,
                        op.content,
                        normalize_spanish(op.content),
                        op.confidence,
                        session_id,
                        source_turn_id,
                        ts_now,
                        ts_now,
                        ts_now,
                    ),
                )
                assert fact_cur.lastrowid is not None
                new_fid = int(fact_cur.lastrowid)
                upserted_ids.append(new_fid)

                conn.execute(
                    "INSERT INTO facts_vec(fact_id, embedding) VALUES (?, ?)",
                    (new_fid, f_blob),
                )

                for old_fid in sorted(superseded_ids):
                    conn.execute(
                        """
                        UPDATE facts
                        SET valid_until = ?, superseded_by = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (ts_now, new_fid, ts_now, old_fid),
                    )
                    conn.execute("DELETE FROM facts_vec WHERE fact_id = ?", (old_fid,))

            conn.execute(
                """
                UPDATE turns
                SET is_consolidated = 1
                WHERE session_id = ?
                  AND is_consolidated = 0
                  AND turn_index >= ?
                  AND turn_index <= ?
                """,
                (session_id, range_start, range_end),
            )
            return summary_id, upserted_ids, retracted_ids

        summary_id, upserted_ids, retracted_ids = await self.db.run_sync_tx(_apply_tx)
        if summary_id == 0:
            return ConsolidationResult(
                session_id=session_id,
                consolidated_turns=0,
                start_turn_index=None,
                end_turn_index=None,
                summary_id=None,
                upserted_fact_ids=[],
                retracted_fact_ids=[],
                used_fallback=used_fallback,
                skipped_incognito=True,
            )

        return ConsolidationResult(
            session_id=session_id,
            consolidated_turns=len(turns_to_consolidate),
            start_turn_index=range_start,
            end_turn_index=range_end,
            summary_id=summary_id,
            upserted_fact_ids=upserted_ids,
            retracted_fact_ids=retracted_ids,
            used_fallback=used_fallback,
            skipped_incognito=False,
        )


__all__ = [
    "ConsolidationJob",
    "ConsolidationPayload",
    "ConsolidationResult",
    "ExtractedFactOp",
    "FactOpAction",
    "LLMExtractCallback",
    "MemoryConsolidator",
    "build_consolidation_prompt",
    "heuristic_consolidate",
    "parse_consolidation_json",
]
