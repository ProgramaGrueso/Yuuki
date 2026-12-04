"""Pruebas de integración del ciclo de vida completo de memoria SQLite + FTS5 + sqlite-vec + MiniLM."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pytest

from milixita.memory.crud import MemoryRepository
from milixita.memory.db import DatabaseManager
from milixita.memory.embeddings import DeterministicHashEmbedder, MiniLMEmbedder
from milixita.memory.service import SQLiteMemoryService
from milixita.server.ws_protocol import FactCategory, MemoryQueryPayload


@pytest.mark.asyncio
async def test_sqlite_persistence_reopen_wal_and_integrity(tmp_path: Path) -> None:
    db_path = tmp_path / "milixita.db"
    embedder = DeterministicHashEmbedder()

    service1 = SQLiteMemoryService(db_path, embedder=embedder)
    await service1.initialize_async()

    with service1.db.connection() as conn:
        jm = conn.execute("PRAGMA journal_mode").fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        assert str(jm).lower() == "wal"
        assert int(fk) == 1

    # Idempotencia de schema.sql
    service1.initialize()

    await service1.create_session("sess-persist", title="Prueba de disco")
    t1 = await service1.record_turn("sess-persist", "user", "Me llamo Lucía y vivo en Zaragoza.", 1, "normal")
    t2 = await service1.record_turn("sess-persist", "assistant", "Encantada, Lucía.", 1, "calida_cercana")
    assert t1 > 0 and t2 > t1

    fact = await service1.upsert_fact(
        "usuario.ciudad",
        FactCategory.IDENTIDAD,
        "Vivo en Zaragoza desde 2022.",
        confidence=0.95,
        source_session_id="sess-persist",
        source_turn_id=t1,
    )
    assert fact is not None

    anchor_blob = np.ones(2048, dtype="<f4").tobytes()
    await service1.upsert_voice_profile(
        identity_id="maple_es_v1",
        display_name="Maple ES",
        anchor_wav_path="docs/samples/ref_maple_es.wav",
        anchor_embedding_blob=anchor_blob,
        default_style="normal",
        current_style="calida_cercana",
        style_bank={"normal": "docs/samples/ref_maple_es.wav"},
    )
    await service1.update_vocal_style("maple_es_v1", "susurro")
    await service1.close()

    # Reabrir desde cero en disco con nueva instancia
    service2 = SQLiteMemoryService(db_path, embedder=embedder)
    await service2.initialize_async()

    sess = await service2.get_session("sess-persist")
    assert sess is not None
    assert sess.title == "Prueba de disco"

    items, total = await service2.query_facts(query="Zaragoza")
    assert total == 1
    assert items[0].id == fact.id
    assert "Zaragoza" in items[0].content

    vp = await service2.get_voice_profile("maple_es_v1")
    assert vp is not None
    assert vp.current_style == "susurro"
    assert len(vp.anchor_embedding_blob) == 8192

    assert service2.db.integrity_check() == "ok"
    await service2.close()


@pytest.mark.asyncio
async def test_obsolescence_correction_soft_delete_reupdate_and_physical_purge(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "lifecycle.db"
    embedder = DeterministicHashEmbedder()
    service = SQLiteMemoryService(db_path, embedder=embedder)
    await service.initialize_async()

    now_ms = int(time.time() * 1000)

    # 1) Obsolescencia automática por mismo fact_key
    f_old_key = await service.upsert_fact(
        "usuario.residencia",
        FactCategory.IDENTIDAD,
        "Vivo en Toledo desde el verano.",
        now_ms=now_ms - 5000,
    )
    assert f_old_key is not None

    res_new_key = await service.upsert_fact_detailed(
        "usuario.residencia",
        FactCategory.IDENTIDAD,
        "Ahora vivo en Pamplona por trabajo.",
        now_ms=now_ms,
    )
    assert res_new_key.fact is not None
    assert f_old_key.id in res_new_key.superseded_fact_ids

    old_key_row = service.repository.get_fact(f_old_key.id)
    assert old_key_row is not None
    assert old_key_row.superseded_by == res_new_key.fact.id
    assert old_key_row.valid_until == now_ms

    # 2) Obsolescencia automática por similitud coseno >= 0.78 en la misma categoría (con distinto fact_key)
    f_sim_old = await service.upsert_fact(
        "usuario.stack_audio_v1",
        FactCategory.TRABAJO_PROYECTO,
        "Trabajo en el proyecto Milixita con PipeWire AEC en Linux",
        now_ms=now_ms + 100,
    )
    assert f_sim_old is not None

    res_sim_new = await service.upsert_fact_detailed(
        "usuario.stack_audio_v2",
        FactCategory.TRABAJO_PROYECTO,
        "Trabajo en el proyecto Milixita con PipeWire AEC en CachyOS Linux",
        now_ms=now_ms + 200,
    )
    assert res_sim_new.fact is not None
    assert f_sim_old.id in res_sim_new.superseded_fact_ids

    # El vector del hecho obsoleto debe haber sido purgado físicamente de facts_vec
    with service.db.connection() as conn:
        vec_cnt_old = conn.execute(
            "SELECT COUNT(*) FROM facts_vec WHERE fact_id = ?",
            (f_sim_old.id,),
        ).fetchone()[0]
        vec_cnt_new = conn.execute(
            "SELECT COUNT(*) FROM facts_vec WHERE fact_id = ?",
            (res_sim_new.fact.id,),
        ).fetchone()[0]
        assert int(vec_cnt_old) == 0
        assert int(vec_cnt_new) == 1

    # 3) Corrección explícita (versiona con superseded_by y confidence=1.0)
    corrected = await service.correct_fact(
        res_sim_new.fact.id,
        "Trabajo en Milixita usando pipewire-rs y AEC WebRTC.",
        now_ms=now_ms + 300,
    )
    assert corrected.confidence == 1.0
    prev_after_corr = service.repository.get_fact(res_sim_new.fact.id)
    assert prev_after_corr is not None
    assert prev_after_corr.superseded_by == corrected.id

    # Visor UI: sin include_superseded solo muestra vigentes; con include_superseded incluye obsoletos
    active_list, _ = await service.query_facts(include_superseded=False)
    all_list, _ = await service.query_facts(include_superseded=True)
    active_ids = {f.id for f in active_list}
    all_ids = {f.id for f in all_list}
    assert corrected.id in active_ids
    assert res_sim_new.fact.id not in active_ids
    assert res_sim_new.fact.id in all_ids

    # 4) Soft-delete + re-update + hard delete + purga física en facts_vec y facts_fts
    with service.db.connection() as conn:
        assert (
            int(
                conn.execute(
                    "SELECT COUNT(*) FROM facts_fts WHERE facts_fts MATCH 'webrtc' AND rowid = ?",
                    (corrected.id,),
                ).fetchone()[0]
            )
            == 1
        )

    deleted_ok = await service.delete_fact(corrected.id, hard_purge_index=True, now_ms=now_ms + 400)
    assert deleted_ok is True

    with service.db.connection() as conn:
        assert (
            int(conn.execute("SELECT COUNT(*) FROM facts_vec WHERE fact_id = ?", (corrected.id,)).fetchone()[0])
            == 0
        )
        assert (
            int(
                conn.execute(
                    "SELECT COUNT(*) FROM facts_fts WHERE facts_fts MATCH 'webrtc' AND rowid = ?",
                    (corrected.id,),
                ).fetchone()[0]
            )
            == 0
        )
        conn.execute("INSERT INTO facts_fts(facts_fts) VALUES ('integrity-check')")

    # Re-update de fila ya marcada con is_deleted=1 y posterior DELETE físico (prueba triggers FTS5)
    with service.db.transaction() as conn:
        conn.execute("UPDATE facts SET updated_at = ? WHERE id = ?", (now_ms + 500, corrected.id))
        conn.execute("DELETE FROM facts WHERE id = ?", (corrected.id,))
        conn.execute("INSERT INTO facts_fts(facts_fts) VALUES ('integrity-check')")

    # forget_topic elimina hechos coincidentes de facts_vec y facts_fts
    f_topic = await service.upsert_fact(
        "usuario.ex_empresa",
        FactCategory.TRABAJO_PROYECTO,
        "Mi antiguo empleo fue en Acme Ibérica.",
        now_ms=now_ms + 600,
    )
    assert f_topic is not None
    forgotten = await service.forget_topic("Acme Ibérica", now_ms=now_ms + 700)
    assert f_topic.id in forgotten
    with service.db.connection() as conn:
        assert (
            int(conn.execute("SELECT COUNT(*) FROM facts_vec WHERE fact_id = ?", (f_topic.id,)).fetchone()[0])
            == 0
        )
        assert (
            int(
                conn.execute(
                    "SELECT COUNT(*) FROM facts_fts WHERE facts_fts MATCH 'acme' AND rowid = ?",
                    (f_topic.id,),
                ).fetchone()[0]
            )
            == 0
        )
        conn.execute("INSERT INTO facts_fts(facts_fts) VALUES ('integrity-check')")

    ui_resp = await service.handle_memory_query(
        MemoryQueryPayload(request_id="req-1", query="Pamplona")
    )
    assert ui_resp.request_id == "req-1"
    assert any("Pamplona" in item.content for item in ui_resp.items)

    assert service.db.integrity_check() == "ok"
    await service.close()


@pytest.mark.asyncio
async def test_incognito_session_blocks_turn_fact_and_consolidation_persistence(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "incognito.db"
    embedder = DeterministicHashEmbedder()
    service = SQLiteMemoryService(db_path, embedder=embedder)
    await service.initialize_async()

    await service.create_session("sess-incog", incognito=True)
    tid = await service.record_turn("sess-incog", "user", "Secreto privado de incógnito.", 1, "susurro")
    assert tid == 0

    fact_res = await service.upsert_fact(
        "usuario.secreto",
        FactCategory.OTRO,
        "Dato que no debe guardarse en incógnito.",
        source_session_id="sess-incog",
    )
    assert fact_res is None

    cons_res = await service.consolidate_now("sess-incog", include_protected=True)
    assert cons_res.skipped_incognito is True
    assert cons_res.consolidated_turns == 0

    with service.db.connection() as conn:
        assert int(conn.execute("SELECT COUNT(*) FROM turns WHERE session_id = 'sess-incog'").fetchone()[0]) == 0
        assert int(conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]) == 0
        assert int(conn.execute("SELECT COUNT(*) FROM summaries").fetchone()[0]) == 0

    assert service.db.integrity_check() == "ok"
    await service.close()


@pytest.mark.asyncio
async def test_background_consolidation_with_llm_and_heuristic_fallback(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "consolidate.db"
    embedder = DeterministicHashEmbedder()

    # Hecho previo para validar action="retract" y action="supersede" en consolidación
    def fake_llm_json(prompt: str) -> str:
        assert "Turnos a consolidar" in prompt
        return json.dumps(
            {
                "summary_text": "El usuario vive en Bilbao y trabaja en acústica Rust; ya no usa ALSA.",
                "facts": [
                    {
                        "action": "supersede",
                        "fact_key": "usuario.residencia",
                        "target_fact_key": "usuario.residencia",
                        "category": "identidad",
                        "content": "El usuario vive actualmente en Bilbao.",
                        "confidence": 0.94,
                    },
                    {
                        "action": "upsert",
                        "fact_key": "usuario.proyecto_rust",
                        "category": "trabajo_proyecto",
                        "content": "Desarrolla interfaz de audio en Rust con iced y pipewire-rs.",
                        "confidence": 0.91,
                    },
                    {
                        "action": "retract",
                        "fact_key": "usuario.audio_antiguo",
                        "target_fact_key": "usuario.audio_antiguo",
                        "category": "otro",
                        "content": "Usa ALSA directo",
                        "confidence": 0.90,
                    },
                ],
            },
            ensure_ascii=False,
        )

    service = SQLiteMemoryService(
        db_path,
        embedder=embedder,
        n_ctx=900,
        llm_extractor=fake_llm_json,
    )
    await service.initialize_async()
    await service.create_session("sess-cons")

    old_res = await service.upsert_fact("usuario.residencia", FactCategory.IDENTIDAD, "Vive en Málaga.")
    retract_target = await service.upsert_fact("usuario.audio_antiguo", FactCategory.OTRO, "Usa ALSA directo.")
    assert old_res is not None and retract_target is not None

    # Grabar 12 turnos suficientemente largos para superar 65% de n_ctx=900
    for idx in range(12):
        role = "user" if idx % 2 == 0 else "assistant"
        await service.record_turn(
            "sess-cons",
            role,
            f"Turno {idx}: conversando sobre Bilbao, pipewire-rs y audio sin ALSA " + ("detalle " * 10),
            turn_id_runtime=idx + 1,
            vocal_style="normal",
        )

    bundle = await service.build_prompt_bundle("sess-cons", "¿Qué recuerdas de mi audio?", "normal")
    assert bundle.should_trigger_consolidation is True

    service.enqueue_consolidation_if_needed("sess-cons")
    assert service.pending_consolidation_jobs() == 1

    res = await service.process_next_consolidation_job()
    assert res is not None
    assert res.used_fallback is False
    assert res.consolidated_turns == 8  # 12 - 4 protegidos
    assert res.summary_id is not None
    assert retract_target.id in res.retracted_fact_ids

    unconsolidated_after = service.repository.get_unconsolidated_turns("sess-cons")
    assert len(unconsolidated_after) == 4
    assert [t.turn_index for t in unconsolidated_after] == [8, 9, 10, 11]

    # Verificar que old_res fue superseded y retract_target fue borrado físicamente de vec/fts
    old_row = service.repository.get_fact(old_res.id)
    assert old_row is not None and old_row.superseded_by is not None
    retracted_row = service.repository.get_fact(retract_target.id)
    assert retracted_row is not None and retracted_row.is_deleted is True

    # Ahora probar fallback heurístico determinista cuando el LLM devuelve JSON inválido
    service_fb = SQLiteMemoryService(
        db_path,
        embedder=embedder,
        n_ctx=900,
        llm_extractor=lambda _p: "Lo siento, esto no es JSON válido {{{",
    )
    await service_fb.create_session("sess-fb")
    await service_fb.record_turn("sess-fb", "user", "Me llamo Diego y vivo en Granada.", 1, "normal")
    await service_fb.record_turn("sess-fb", "assistant", "Anotado, Diego.", 1, "normal")
    await service_fb.record_turn("sess-fb", "user", "Prefiero café solo sin azúcar.", 2, "normal")
    await service_fb.record_turn("sess-fb", "assistant", "Perfecto.", 2, "normal")
    await service_fb.record_turn("sess-fb", "user", "Último turno protegido.", 3, "normal")

    fb_res = await service_fb.consolidate_now("sess-fb", include_protected=True)
    assert fb_res.used_fallback is True
    assert fb_res.consolidated_turns == 5
    assert fb_res.summary_id is not None
    assert len(fb_res.upserted_fact_ids) >= 2

    assert service_fb.db.integrity_check() == "ok"
    await service_fb.close()
    await service.close()


@pytest.mark.asyncio
async def test_real_minilm_cpu_offline_embeddings_and_semantic_retrieval(
    tmp_path: Path,
) -> None:
    """Prueba real en CPU con `paraphrase-multilingual-MiniLM-L12-v2` (local_files_only=True)."""
    db_path = tmp_path / "minilm_real.db"
    embedder = MiniLMEmbedder(local_files_only=True)
    service = SQLiteMemoryService(db_path, embedder=embedder)
    await service.initialize_async()

    probe_vec = embedder.embed_one("Prueba de vectorización en español.")
    assert probe_vec.shape == (384,)
    assert probe_vec.dtype == np.float32
    assert pytest.approx(float(np.linalg.norm(probe_vec)), abs=1e-4) == 1.0

    f_work = await service.upsert_fact(
        "usuario.empleo_actual",
        FactCategory.TRABAJO_PROYECTO,
        "Actualmente trabajo como ingeniera de acústica en Bilbao.",
        confidence=0.95,
    )
    f_pet = await service.upsert_fact(
        "usuario.mascota",
        FactCategory.RELACION,
        "Tengo un gato atigrado llamado Nube.",
        confidence=0.95,
    )
    f_food = await service.upsert_fact(
        "usuario.comida",
        FactCategory.PREFERENCIA,
        "Me encanta el gazpacho andaluz bien frío en verano.",
        confidence=0.95,
    )
    assert f_work is not None and f_pet is not None and f_food is not None

    # Consulta semántica sin compartir las palabras exactas ("empleo" / "ciudad" vs "trabajo" / "Bilbao")
    hits, total = await service.query_facts(query="¿Cuál es mi ocupación profesional y ciudad laboral?")
    assert total >= 1
    assert hits[0].id == f_work.id

    # Borrar el hecho y confirmar desaparición inmediata de recuperación semántica
    assert await service.delete_fact(f_work.id, hard_purge_index=True) is True
    hits_after, _ = await service.query_facts(query="ocupación profesional Bilbao")
    assert all(h.id != f_work.id for h in hits_after)

    assert service.db.integrity_check() == "ok"
    await service.close()
