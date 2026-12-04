"""Recuperador híbrido español (FTS5 BM25 + sqlite-vec coseno) con RRF y decaimiento."""

from __future__ import annotations

import asyncio
import math
import sqlite3
import time
from dataclasses import dataclass

from milixita.memory.db import DatabaseManager
from milixita.memory.embeddings import Embedder, serialize_f32
from milixita.memory.spanish_text import build_fts5_query
from milixita.server.ws_protocol import FactCategory, MemoryFactDTO, SummaryDTO


RRF_K: int = 60
RRF_VEC_WEIGHT: float = 0.60
RRF_FTS_WEIGHT: float = 0.40
RRF_MAX: float = 1.0 / (RRF_K + 1)  # 1 / 61

RAW_VEC_CANDIDATES: int = 60
LIST_TOP_N: int = 25

MS_PER_DAY: float = 86_400_000.0

CATEGORY_DECAY_PARAMS: dict[str, tuple[float, float]] = {
    "identidad": (0.85, 365.0),
    "relacion": (0.85, 365.0),
    "instruccion_permanente": (0.85, 365.0),
    "preferencia": (0.45, 90.0),
    "trabajo_proyecto": (0.45, 90.0),
    "rutina_horario": (0.25, 45.0),
    "salud_contexto": (0.25, 45.0),
    "otro": (0.25, 45.0),
}


@dataclass(frozen=True, slots=True)
class ScoredFactCandidate:
    """Detalle completo de puntuación híbrida de un hecho candidato."""

    fact: MemoryFactDTO
    rank_vec: int | None
    rank_fts: int | None
    vec_distance: float | None
    rrf_norm: float
    temporal_decay: float
    final_score: float


def compute_rrf_norm(rank_vec: int | None, rank_fts: int | None) -> float:
    """Calcula RRF ponderado (0.60 vec / 0.40 FTS5) normalizado por `1/61`."""
    rrf = 0.0
    if rank_vec is not None and rank_vec >= 1:
        rrf += RRF_VEC_WEIGHT / (RRF_K + rank_vec)
    if rank_fts is not None and rank_fts >= 1:
        rrf += RRF_FTS_WEIGHT / (RRF_K + rank_fts)
    return rrf / RRF_MAX


def compute_temporal_decay(category: str, updated_at_ms: int, now_ms: int) -> float:
    """Calcula el factor de decaimiento temporal `T(f)` diferenciado por categoría."""
    beta, tau = CATEGORY_DECAY_PARAMS.get(category, CATEGORY_DECAY_PARAMS["otro"])
    delta_days = max(0.0, (now_ms - updated_at_ms) / MS_PER_DAY)
    return beta + (1.0 - beta) * math.exp(-(delta_days * math.log(2.0)) / tau)


def compute_final_fact_score(
    rrf_norm: float,
    confidence: float,
    temporal_decay: float,
) -> float:
    """Calcula `S(f) = RRF_norm * (0.50 + 0.50 * confidence) * T(f)`."""
    clamped_conf = min(1.0, max(0.0, confidence))
    return rrf_norm * (0.50 + 0.50 * clamped_conf) * temporal_decay


def row_to_fact_dto(row: sqlite3.Row, *, score: float | None = None) -> MemoryFactDTO:
    """Convierte una fila SQLite de `facts` en `MemoryFactDTO`."""
    return MemoryFactDTO(
        id=int(row["id"]),
        fact_key=str(row["fact_key"]),
        category=FactCategory(str(row["category"])),
        subject=str(row["subject"]),
        content=str(row["content"]),
        confidence=float(row["confidence"]),
        valid_from=int(row["valid_from"]),
        valid_until=int(row["valid_until"]) if row["valid_until"] is not None else None,
        superseded_by=int(row["superseded_by"]) if row["superseded_by"] is not None else None,
        is_deleted=bool(row["is_deleted"]),
        created_at=int(row["created_at"]),
        updated_at=int(row["updated_at"]),
        score=score,
    )


def row_to_summary_dto(row: sqlite3.Row, *, score: float | None = None) -> SummaryDTO:
    """Convierte una fila SQLite de `summaries` en `SummaryDTO`."""
    return SummaryDTO(
        id=int(row["id"]),
        session_id=str(row["session_id"]),
        level=str(row["level"]),  # type: ignore[arg-type]
        start_turn_index=int(row["start_turn_index"]),
        end_turn_index=int(row["end_turn_index"]),
        summary_text=str(row["summary_text"]),
        token_count_est=int(row["token_count_est"]),
        superseded_by=int(row["superseded_by"]) if row["superseded_by"] is not None else None,
        created_at=int(row["created_at"]),
        score=score,
    )


class HybridRetriever:
    """Recuperación híbrida de hechos y resúmenes con filtrado duro de vigencia."""

    def __init__(
        self,
        db: DatabaseManager,
        embedder: Embedder,
        *,
        raw_vec_k: int = RAW_VEC_CANDIDATES,
        top_n_per_list: int = LIST_TOP_N,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.raw_vec_k = raw_vec_k
        self.top_n_per_list = top_n_per_list

    def get_permanent_instructions(
        self,
        *,
        min_confidence: float = 0.80,
        now_ms: int | None = None,
    ) -> list[MemoryFactDTO]:
        """Recupera instrucciones permanentes vigentes para el prefijo estable (Bloque 1)."""
        ts_now = now_ms if now_ms is not None else int(time.time() * 1000)

        def _query(conn: sqlite3.Connection) -> list[MemoryFactDTO]:
            rows = conn.execute(
                """
                SELECT *
                FROM facts
                WHERE category = 'instruccion_permanente'
                  AND confidence >= ?
                  AND is_deleted = 0
                  AND superseded_by IS NULL
                  AND (valid_until IS NULL OR valid_until > ?)
                ORDER BY created_at ASC, id ASC
                """,
                (min_confidence, ts_now),
            ).fetchall()
            return [row_to_fact_dto(r, score=float(r["confidence"])) for r in rows]

        with self.db.connection() as conn:
            return _query(conn)

    def search_facts_detailed(
        self,
        query: str,
        *,
        limit: int = 10,
        now_ms: int | None = None,
        category: str | FactCategory | None = None,
        exclude_permanent: bool = False,
    ) -> list[ScoredFactCandidate]:
        """Busca hechos vigentes con RRF + confianza + decaimiento temporal por categoría."""
        if not query or not query.strip() or limit <= 0:
            return []

        ts_now = now_ms if now_ms is not None else int(time.time() * 1000)
        cat_filter = str(category) if category is not None else None

        query_vec = self.embedder.embed_one(query)
        vec_blob = serialize_f32(query_vec)
        fts_query = build_fts5_query(query)

        with self.db.connection() as conn:
            vec_sql = """
                WITH vec_candidates AS (
                    SELECT fact_id, distance
                    FROM facts_vec
                    WHERE embedding MATCH ? AND k = ?
                )
                SELECT f.*, vc.distance AS vec_distance
                FROM vec_candidates vc
                JOIN facts f ON f.id = vc.fact_id
                WHERE f.is_deleted = 0
                  AND f.superseded_by IS NULL
                  AND (f.valid_until IS NULL OR f.valid_until > ?)
            """
            vec_params: list[object] = [vec_blob, self.raw_vec_k, ts_now]
            if cat_filter is not None:
                vec_sql += " AND f.category = ?"
                vec_params.append(cat_filter)
            if exclude_permanent:
                vec_sql += " AND f.category != 'instruccion_permanente'"
            vec_sql += " ORDER BY vc.distance ASC LIMIT ?"
            vec_params.append(self.top_n_per_list)

            vec_rows = conn.execute(vec_sql, vec_params).fetchall()

            fts_rows: list[sqlite3.Row] = []
            if fts_query:
                fts_sql = """
                    SELECT f.*, bm25(facts_fts) AS bm25_score
                    FROM facts_fts
                    JOIN facts f ON f.id = facts_fts.rowid
                    WHERE facts_fts MATCH ?
                      AND f.is_deleted = 0
                      AND f.superseded_by IS NULL
                      AND (f.valid_until IS NULL OR f.valid_until > ?)
                """
                fts_params: list[object] = [fts_query, ts_now]
                if cat_filter is not None:
                    fts_sql += " AND f.category = ?"
                    fts_params.append(cat_filter)
                if exclude_permanent:
                    fts_sql += " AND f.category != 'instruccion_permanente'"
                fts_sql += " ORDER BY bm25(facts_fts) ASC LIMIT ?"
                fts_params.append(self.top_n_per_list)
                fts_rows = conn.execute(fts_sql, fts_params).fetchall()

        by_id_row: dict[int, sqlite3.Row] = {}
        rank_vec_map: dict[int, int] = {}
        dist_map: dict[int, float] = {}
        rank_fts_map: dict[int, int] = {}

        for idx, row in enumerate(vec_rows, start=1):
            fid = int(row["id"])
            by_id_row[fid] = row
            rank_vec_map[fid] = idx
            dist_map[fid] = float(row["vec_distance"])

        for idx, row in enumerate(fts_rows, start=1):
            fid = int(row["id"])
            if fid not in by_id_row:
                by_id_row[fid] = row
            rank_fts_map[fid] = idx

        scored: list[ScoredFactCandidate] = []
        for fid, row in by_id_row.items():
            rv = rank_vec_map.get(fid)
            rf = rank_fts_map.get(fid)
            rrf_norm = compute_rrf_norm(rv, rf)
            cat_str = str(row["category"])
            updated_at = int(row["updated_at"])
            confidence = float(row["confidence"])
            decay = compute_temporal_decay(cat_str, updated_at, ts_now)
            final_score = compute_final_fact_score(rrf_norm, confidence, decay)
            dto = row_to_fact_dto(row, score=final_score)
            scored.append(
                ScoredFactCandidate(
                    fact=dto,
                    rank_vec=rv,
                    rank_fts=rf,
                    vec_distance=dist_map.get(fid),
                    rrf_norm=rrf_norm,
                    temporal_decay=decay,
                    final_score=final_score,
                )
            )

        scored.sort(key=lambda item: (-item.final_score, item.fact.id))
        return scored[:limit]

    def search_facts(
        self,
        query: str,
        *,
        limit: int = 10,
        now_ms: int | None = None,
        category: str | FactCategory | None = None,
        exclude_permanent: bool = False,
    ) -> list[MemoryFactDTO]:
        """Retorna los `limit` hechos vigentes mejor puntuados por el índice híbrido."""
        return [
            item.fact
            for item in self.search_facts_detailed(
                query,
                limit=limit,
                now_ms=now_ms,
                category=category,
                exclude_permanent=exclude_permanent,
            )
        ]

    def search_summaries(
        self,
        query: str,
        *,
        level: str | None = "session_final",
        exclude_session_id: str | None = None,
        limit: int = 2,
    ) -> list[SummaryDTO]:
        """Busca resúmenes episódicos en `summaries_vec` + `summaries_fts` usando RRF."""
        if not query or not query.strip() or limit <= 0:
            return []

        query_vec = self.embedder.embed_one(query)
        vec_blob = serialize_f32(query_vec)
        fts_query = build_fts5_query(query)

        with self.db.connection() as conn:
            vec_sql = """
                WITH vec_candidates AS (
                    SELECT summary_id, distance
                    FROM summaries_vec
                    WHERE embedding MATCH ? AND k = ?
                )
                SELECT s.*, vc.distance AS vec_distance
                FROM vec_candidates vc
                JOIN summaries s ON s.id = vc.summary_id
                WHERE s.superseded_by IS NULL
            """
            vec_params: list[object] = [vec_blob, self.raw_vec_k]
            if level is not None:
                vec_sql += " AND s.level = ?"
                vec_params.append(level)
            if exclude_session_id is not None:
                vec_sql += " AND s.session_id != ?"
                vec_params.append(exclude_session_id)
            vec_sql += " ORDER BY vc.distance ASC LIMIT ?"
            vec_params.append(self.top_n_per_list)

            vec_rows = conn.execute(vec_sql, vec_params).fetchall()

            fts_rows: list[sqlite3.Row] = []
            if fts_query:
                fts_sql = """
                    SELECT s.*, bm25(summaries_fts) AS bm25_score
                    FROM summaries_fts
                    JOIN summaries s ON s.id = summaries_fts.rowid
                    WHERE summaries_fts MATCH ?
                      AND s.superseded_by IS NULL
                """
                fts_params: list[object] = [fts_query]
                if level is not None:
                    fts_sql += " AND s.level = ?"
                    fts_params.append(level)
                if exclude_session_id is not None:
                    fts_sql += " AND s.session_id != ?"
                    fts_params.append(exclude_session_id)
                fts_sql += " ORDER BY bm25(summaries_fts) ASC LIMIT ?"
                fts_params.append(self.top_n_per_list)
                fts_rows = conn.execute(fts_sql, fts_params).fetchall()

        by_id_row: dict[int, sqlite3.Row] = {}
        rank_vec_map: dict[int, int] = {}
        rank_fts_map: dict[int, int] = {}

        for idx, row in enumerate(vec_rows, start=1):
            sid = int(row["id"])
            by_id_row[sid] = row
            rank_vec_map[sid] = idx

        for idx, row in enumerate(fts_rows, start=1):
            sid = int(row["id"])
            if sid not in by_id_row:
                by_id_row[sid] = row
            rank_fts_map[sid] = idx

        results: list[SummaryDTO] = []
        for sid, row in by_id_row.items():
            score = compute_rrf_norm(rank_vec_map.get(sid), rank_fts_map.get(sid))
            results.append(row_to_summary_dto(row, score=score))

        results.sort(key=lambda item: (-(item.score or 0.0), -item.created_at, item.id))
        return results[:limit]

    async def asearch_facts(
        self,
        query: str,
        *,
        limit: int = 10,
        now_ms: int | None = None,
        category: str | FactCategory | None = None,
        exclude_permanent: bool = False,
    ) -> list[MemoryFactDTO]:
        """Versión asíncrona no bloqueante de `search_facts`."""
        return await asyncio.to_thread(
            self.search_facts,
            query,
            limit=limit,
            now_ms=now_ms,
            category=category,
            exclude_permanent=exclude_permanent,
        )

    async def asearch_summaries(
        self,
        query: str,
        *,
        level: str | None = "session_final",
        exclude_session_id: str | None = None,
        limit: int = 2,
    ) -> list[SummaryDTO]:
        """Versión asíncrona no bloqueante de `search_summaries`."""
        return await asyncio.to_thread(
            self.search_summaries,
            query,
            level=level,
            exclude_session_id=exclude_session_id,
            limit=limit,
        )


__all__ = [
    "CATEGORY_DECAY_PARAMS",
    "HybridRetriever",
    "LIST_TOP_N",
    "RAW_VEC_CANDIDATES",
    "RRF_FTS_WEIGHT",
    "RRF_K",
    "RRF_MAX",
    "RRF_VEC_WEIGHT",
    "ScoredFactCandidate",
    "compute_final_fact_score",
    "compute_rrf_norm",
    "compute_temporal_decay",
    "row_to_fact_dto",
    "row_to_summary_dto",
]
