"""Pruebas unitarias para texto español, FTS5 seguro, RRF y decaimiento temporal."""

from __future__ import annotations

import math
import time
from pathlib import Path

import pytest

from milixita.memory.crud import MemoryRepository
from milixita.memory.db import DatabaseManager
from milixita.memory.embeddings import DeterministicHashEmbedder, serialize_f32
from milixita.memory.retriever import (
    HybridRetriever,
    compute_final_fact_score,
    compute_rrf_norm,
    compute_temporal_decay,
)
from milixita.memory.spanish_text import (
    build_fts5_query,
    estimate_tokens_es,
    normalize_spanish,
)


def test_normalize_spanish_preserves_tilde_n_and_cleans_punctuation() -> None:
    raw = "  ¡Hola, SEÑORA Peña! ¿Cómo está el niño en 2026?...  "
    assert normalize_spanish(raw) == "hola señora peña cómo está el niño en 2026"
    assert "ñ" in normalize_spanish("mañana otoño")
    assert normalize_spanish("café_con_leche") == "café con leche"
    assert normalize_spanish("") == ""


def test_build_fts5_query_removes_stopwords_applies_prefix_and_is_injection_safe() -> None:
    q = build_fts5_query("¿Qué proyectos tengo en el trabajo de Madrid?")
    assert " OR " in q
    # Stopwords eliminadas
    assert '"el"' not in q
    assert '"de"' not in q
    assert '"en"' not in q
    assert '"qué"' not in q
    # Prefijos seguros len >= 5 -> max(4, len-2)
    # proyectos (9 -> 7: proyect*), trabajo (7 -> 5: traba*), madrid (6 -> 4: madr*), tengo (5 -> 4: teng*)
    assert '"proyect"*' in q
    assert '"traba"*' in q
    assert '"madr"*' in q
    assert '"teng"*' in q

    # Consultas hostiles / sintaxis peligrosa nunca deben romper FTS5
    db = DatabaseManager(":memory:")
    db.initialize()
    embedder = DeterministicHashEmbedder()
    repo = MemoryRepository(db, embedder)
    repo.upsert_fact("usuario.medico", "salud_contexto", "Tengo cita con el médico el martes.")

    hostile_inputs = [
        '"""""',
        "AND OR NOT NEAR * ^ : ( ) - + / \\",
        'médico" OR 1=1; DROP TABLE facts;--',
        "   ??? ¡¡¡ ***   ",
        "de la el y en con",
        "casa",
    ]
    with db.connection() as conn:
        for hostile in hostile_inputs:
            fts_q = build_fts5_query(hostile)
            if fts_q:
                rows = conn.execute(
                    "SELECT rowid FROM facts_fts WHERE facts_fts MATCH ?",
                    (fts_q,),
                ).fetchall()
                assert isinstance(rows, list)
        # Plegado de diacríticos: buscar "medico" sin tilde encuentra "médico"
        no_accent_q = build_fts5_query("medico")
        hits = conn.execute(
            "SELECT rowid FROM facts_fts WHERE facts_fts MATCH ?",
            (no_accent_q,),
        ).fetchall()
        assert len(hits) == 1
    db.close()


def test_estimate_tokens_es_formula() -> None:
    assert estimate_tokens_es("") == 1
    assert estimate_tokens_es("hola") == math.ceil(4 / 3.6)
    text = "Milixita recuerda mis reuniones de trabajo en español."
    assert estimate_tokens_es(text) == max(1, math.ceil(len(text) / 3.6))


def test_rrf_and_temporal_decay_formulas() -> None:
    # RRF máximo cuando rank_vec == 1 y rank_fts == 1
    assert math.isclose(compute_rrf_norm(1, 1), 1.0, rel_tol=1e-9)
    # Solo vec rank 1 -> 0.60
    assert math.isclose(compute_rrf_norm(1, None), 0.60, rel_tol=1e-9)
    # Solo fts rank 1 -> 0.40
    assert math.isclose(compute_rrf_norm(None, 1), 0.40, rel_tol=1e-9)

    now_ms = 1_750_000_000_000
    assert math.isclose(compute_temporal_decay("identidad", now_ms, now_ms), 1.0, rel_tol=1e-9)

    # A los 365 días, identidad decae a beta + (1 - beta)*0.5 = 0.85 + 0.075 = 0.925
    day_ms = 86_400_000
    t_ident_365 = compute_temporal_decay("identidad", now_ms - 365 * day_ms, now_ms)
    assert math.isclose(t_ident_365, 0.925, rel_tol=1e-6)

    # A los 90 días, trabajo_proyecto decae a 0.45 + 0.55*0.5 = 0.725
    t_proj_90 = compute_temporal_decay("trabajo_proyecto", now_ms - 90 * day_ms, now_ms)
    assert math.isclose(t_proj_90, 0.725, rel_tol=1e-6)

    # A los 45 días, rutina_horario decae a 0.25 + 0.75*0.5 = 0.625
    t_rut_45 = compute_temporal_decay("rutina_horario", now_ms - 45 * day_ms, now_ms)
    assert math.isclose(t_rut_45, 0.625, rel_tol=1e-6)

    # Identidad retiene mayor peso que rutina tras 180 días
    t_ident_180 = compute_temporal_decay("identidad", now_ms - 180 * day_ms, now_ms)
    t_rut_180 = compute_temporal_decay("rutina_horario", now_ms - 180 * day_ms, now_ms)
    assert t_ident_180 > t_rut_180

    # Score final
    score = compute_final_fact_score(0.8, 0.6, 0.9)
    assert math.isclose(score, 0.8 * (0.5 + 0.5 * 0.6) * 0.9, rel_tol=1e-9)


def test_hybrid_retriever_validity_filtering_and_scoring(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "retriever.db")
    db.initialize()
    embedder = DeterministicHashEmbedder()
    repo = MemoryRepository(db, embedder)
    retriever = HybridRetriever(db, embedder)

    now_ms = int(time.time() * 1000)
    day_ms = 86_400_000

    # 1) Hecho vigente reciente de alta confianza
    active = repo.upsert_fact(
        "usuario.proyecto_actual",
        "trabajo_proyecto",
        "Estoy desarrollando el proyecto Milixita en Python y Rust.",
        confidence=0.95,
        now_ms=now_ms,
    )
    assert active is not None

    # 2) Hecho antiguo de rutina (penalizado por decaimiento)
    old_routine = repo.upsert_fact(
        "usuario.rutina_antigua",
        "rutina_horario",
        "Hace meses revisaba el proyecto Milixita los domingos.",
        confidence=0.95,
        now_ms=now_ms - 200 * day_ms,
    )
    assert old_routine is not None

    # 3) Hecho expirado (valid_until <= now_ms) -> filtrado duro
    expired = repo.upsert_fact(
        "usuario.temporal_expirado",
        "otro",
        "Recordatorio expirado del proyecto Milixita.",
        confidence=1.0,
        valid_until=now_ms - 1000,
        now_ms=now_ms - 5000,
    )
    assert expired is not None

    # 4) Hecho eliminado -> filtrado duro
    to_delete = repo.upsert_fact(
        "usuario.para_borrar",
        "otro",
        "Dato borrado sobre el proyecto Milixita.",
        confidence=1.0,
        now_ms=now_ms,
    )
    assert to_delete is not None
    assert repo.delete_fact(to_delete.id, now_ms=now_ms) is True

    # 5) Hecho obsoleto (superseded_by) -> filtrado duro
    sup_old = repo.upsert_fact(
        "usuario.ciudad_trabajo",
        "trabajo_proyecto",
        "Trabajo en Sevilla en el proyecto antiguo.",
        now_ms=now_ms - 10_000,
    )
    assert sup_old is not None
    sup_new = repo.upsert_fact(
        "usuario.ciudad_trabajo",
        "trabajo_proyecto",
        "Ahora trabajo en Valencia en diseño acústico.",
        now_ms=now_ms,
    )
    assert sup_new is not None

    results = retriever.search_facts_detailed("proyecto Milixita en Python", now_ms=now_ms, limit=10)
    returned_ids = [r.fact.id for r in results]

    assert active.id in returned_ids
    assert expired.id not in returned_ids
    assert to_delete.id not in returned_ids
    assert sup_old.id not in returned_ids

    # El hecho vigente reciente supera al hecho antiguo de rutina
    assert returned_ids[0] == active.id
    if old_routine.id in returned_ids:
        idx_active = returned_ids.index(active.id)
        idx_old = returned_ids.index(old_routine.id)
        assert results[idx_active].final_score > results[idx_old].final_score

    # Validar exactitud matemática de la fórmula en cada candidato
    for item in results:
        expected_rrf = compute_rrf_norm(item.rank_vec, item.rank_fts)
        expected_decay = compute_temporal_decay(item.fact.category.value, item.fact.updated_at, now_ms)
        expected_final = compute_final_fact_score(expected_rrf, item.fact.confidence, expected_decay)
        assert math.isclose(item.rrf_norm, expected_rrf, rel_tol=1e-9)
        assert math.isclose(item.temporal_decay, expected_decay, rel_tol=1e-9)
        assert math.isclose(item.final_score, expected_final, rel_tol=1e-9)

    db.close()


def test_hybrid_retriever_raw_60_prevents_expired_crowding_out_valid(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "crowding.db")
    db.initialize()
    embedder = DeterministicHashEmbedder()
    repo = MemoryRepository(db, embedder)
    retriever = HybridRetriever(db, embedder)

    now_ms = int(time.time() * 1000)
    # Insertar 30 hechos expirados muy similares en facts_vec (siguen en facts_vec porque no fueron borrados, solo expiró valid_until)
    for idx in range(30):
        repo.upsert_fact(
            f"expirado.{idx}",
            "otro",
            f"Reunión de arquitectura acústica número {idx}",
            valid_until=now_ms - 100,
            now_ms=now_ms - 1000,
        )
    # Insertar 1 hecho vigente relevante
    valid_fact = repo.upsert_fact(
        "vigente.acustica",
        "trabajo_proyecto",
        "Reunión de arquitectura acústica confirmada para mañana.",
        now_ms=now_ms,
    )
    assert valid_fact is not None

    hits = retriever.search_facts("arquitectura acústica", limit=5, now_ms=now_ms)
    assert len(hits) == 1
    assert hits[0].id == valid_fact.id
    db.close()


def test_search_summaries_hybrid_ignores_superseded(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "summaries.db")
    db.initialize()
    embedder = DeterministicHashEmbedder()
    repo = MemoryRepository(db, embedder)
    retriever = HybridRetriever(db, embedder)

    repo.create_session("s1")
    repo.create_session("s2")
    s_old = repo.save_summary("s1", "rolling_window", 0, 5, "Resumen viejo de audio PipeWire")
    s_new = repo.save_summary("s1", "rolling_window", 0, 10, "Resumen actualizado de audio PipeWire y AEC")
    s_final = repo.save_summary("s2", "session_final", 0, 12, "Sesión final sobre cancelación de eco PipeWire")

    hits = retriever.search_summaries("audio PipeWire AEC", level=None, limit=5)
    hit_ids = {h.id for h in hits}
    assert s_old.id not in hit_ids
    assert s_new.id in hit_ids
    assert s_final.id in hit_ids

    # Excluyendo sesión actual y filtrando por session_final
    finals = retriever.search_summaries("PipeWire", level="session_final", exclude_session_id="s1", limit=2)
    assert [f.id for f in finals] == [s_final.id]
    db.close()
