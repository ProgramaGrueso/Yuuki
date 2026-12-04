"""Pruebas unitarias para ContextBudgetGuard (prefijo KV cache, umbral 65% y poda 85%)."""

from __future__ import annotations

import math

from milixita.memory.budget_guard import (
    ContextBudgetGuard,
    ConversationTurn,
    DEFAULT_N_CTX,
)
from milixita.server.ws_protocol import FactCategory, MemoryFactDTO, SummaryDTO


def _make_fact(
    fact_id: int,
    content: str,
    *,
    category: FactCategory = FactCategory.PREFERENCIA,
    score: float = 0.9,
) -> MemoryFactDTO:
    now = 1_750_000_000_000
    return MemoryFactDTO(
        id=fact_id,
        fact_key=f"k.{fact_id}",
        category=category,
        subject="usuario",
        content=content,
        confidence=0.95,
        valid_from=now,
        created_at=now,
        updated_at=now,
        score=score,
    )


def _make_summary(
    summary_id: int,
    text: str,
    *,
    level: str = "rolling_window",
    session_id: str = "s1",
) -> SummaryDTO:
    return SummaryDTO(
        id=summary_id,
        session_id=session_id,
        level=level,  # type: ignore[arg-type]
        start_turn_index=0,
        end_turn_index=5,
        summary_text=text,
        token_count_est=max(1, math.ceil(len(text) / 3.6)),
        created_at=1_750_000_000_000,
    )


def test_budget_shares_default_16384() -> None:
    guard = ContextBudgetGuard()
    assert guard.n_ctx == DEFAULT_N_CTX == 16384
    assert guard.budget_in == math.floor(16384 * 0.85)
    assert guard.block1_budget == math.floor(guard.budget_in * 0.12)
    assert guard.block2_budget == math.floor(guard.budget_in * 0.20)
    assert guard.block3_budget == math.floor(guard.budget_in * 0.50)
    assert (
        guard.block1_budget + guard.block2_budget + guard.block3_budget + guard.block4_budget
        == guard.budget_in
    )


def test_kv_prefix_invariant_and_block_ordering() -> None:
    guard = ContextBudgetGuard(n_ctx=2000)
    base_prompt = "Eres Milixita, asistente en español puro."
    perm = [
        _make_fact(
            1,
            "Háblame siempre de tú y evita anglicismos.",
            category=FactCategory.INSTRUCCION_PERMANENTE,
            score=1.0,
        )
    ]
    turns_t1 = [
        ConversationTurn(role="user", content="Hola Milixita", turn_index=0),
        ConversationTurn(role="assistant", content="Hola, ¿cómo estás hoy?", turn_index=1),
    ]

    bundle_t1 = guard.assemble(
        system_prompt_base=base_prompt,
        user_text="¿Qué opinas de mi proyecto?",
        vocal_style="calida_cercana",
        permanent_instructions=perm,
        recent_turns=turns_t1,
        retrieved_facts=[_make_fact(10, "Trabaja en un proyecto de audio PipeWire.", score=0.92)],
    )

    # Turno 2 cambia estilo vocal, hecho recuperado y texto actual
    turns_t2 = turns_t1 + [
        ConversationTurn(role="user", content="¿Qué opinas de mi proyecto?", turn_index=2),
        ConversationTurn(role="assistant", content="Tu proyecto PipeWire avanza muy bien.", turn_index=3),
    ]
    bundle_t2 = guard.assemble(
        system_prompt_base=base_prompt,
        user_text="Ahora explícame cómo bajar la latencia.",
        vocal_style="explicativa_didactica",
        permanent_instructions=perm,
        recent_turns=turns_t2,
        retrieved_facts=[_make_fact(11, "Usa quantum 480/48000 en PipeWire.", score=0.98)],
    )

    # Invariante estricto de prefijo KV: Bloque 1 es idéntico byte a byte
    assert bundle_t1.system_prompt == bundle_t2.system_prompt
    assert bundle_t1.messages[0] == bundle_t2.messages[0]
    assert bundle_t1.messages[0]["role"] == "system"
    assert bundle_t1.messages[0]["content"] == bundle_t1.system_prompt

    # Ningún hecho dinámico ni estilo vocal contamina system_prompt
    assert "PipeWire" not in bundle_t1.system_prompt
    assert "calida_cercana" not in bundle_t1.system_prompt
    assert "explicativa_didactica" not in bundle_t2.system_prompt

    # Bloque 4 se inyecta justo antes del turno actual (al final de messages)
    assert bundle_t2.messages[-1] == {
        "role": "user",
        "content": "Ahora explícame cómo bajar la latencia.",
    }
    assert bundle_t2.messages[-2]["role"] == "system"
    assert "quantum 480/48000" in bundle_t2.messages[-2]["content"]
    assert "explicativa_didactica" in bundle_t2.messages[-2]["content"]

    # Turnos de Bloque 3 aparecen en orden cronológico antes de Bloque 4
    turn_contents = [m["content"] for m in bundle_t2.messages[1:-2]]
    assert turn_contents == [t.content for t in turns_t2]


def test_consolidation_trigger_requires_65_pct_and_6_turns_before_last_4() -> None:
    guard = ContextBudgetGuard(n_ctx=1000)
    base_prompt = "Sistema base estable en español."

    # Caso 1: ratio >= 65% pero solo 8 turnos (4 previos a los últimos 4 < 6) -> NO dispara
    big_turns_8 = [
        ConversationTurn(
            role="user" if i % 2 == 0 else "assistant",
            content="Contenido extenso de prueba en español " * 8,
            turn_index=i,
        )
        for i in range(8)
    ]
    b_few_turns = guard.assemble(
        system_prompt_base=base_prompt,
        user_text="Turno actual",
        recent_turns=big_turns_8,
    )
    assert b_few_turns.budget_ratio >= 0.65
    assert b_few_turns.should_trigger_consolidation is False

    # Caso 2: 12 turnos (>= 6 previos a los últimos 4) pero ratio < 65% -> NO dispara
    tiny_turns_12 = [
        ConversationTurn(
            role="user" if i % 2 == 0 else "assistant",
            content=f"Ok {i}",
            turn_index=i,
        )
        for i in range(12)
    ]
    b_low_ratio = guard.assemble(
        system_prompt_base=base_prompt,
        user_text="Hola",
        recent_turns=tiny_turns_12,
    )
    assert b_low_ratio.budget_ratio < 0.65
    assert b_low_ratio.should_trigger_consolidation is False

    # Caso 3: 12 turnos (8 previos >= 6) y ratio >= 65% (< 85%) -> SÍ dispara
    med_turns_12 = [
        ConversationTurn(
            role="user" if i % 2 == 0 else "assistant",
            content=("Mensaje conversacional mediano de ejemplo número " + str(i) + " ") * 4,
            turn_index=i,
        )
        for i in range(12)
    ]
    b_trigger = guard.assemble(
        system_prompt_base=base_prompt,
        user_text="Continuemos con la revisión.",
        recent_turns=med_turns_12,
    )
    assert 0.65 <= b_trigger.budget_ratio < 0.85
    assert b_trigger.should_trigger_consolidation is True


def test_emergency_pruning_at_85_pct_preserves_last_4_turns_and_block1() -> None:
    guard = ContextBudgetGuard(n_ctx=1000)
    base_prompt = "Sistema base fijo e inmutable."
    perm = [
        _make_fact(
            1,
            "Regla permanente indispensable.",
            category=FactCategory.INSTRUCCION_PERMANENTE,
        )
    ]

    # 14 turnos: 10 antiguos + 4 últimos protegidos, sumando > 0.85 * 1000 tokens
    turns = [
        ConversationTurn(
            role="user" if i % 2 == 0 else "assistant",
            content=f"TURNO_{i:02d} " + ("texto largo de conversación en español " * 6),
            turn_index=i,
        )
        for i in range(14)
    ]
    rolling = _make_summary(1, "Resumen rolling previo " * 6, level="rolling_window")
    finals = [
        _make_summary(2, "Resumen sesión anterior relevante " * 5, level="session_final", session_id="s0")
    ]
    facts = [
        _make_fact(20, "Hecho muy relevante de alta prioridad.", score=0.99),
        _make_fact(21, "Hecho secundario de menor prioridad.", score=0.35),
    ]

    bundle = guard.assemble(
        system_prompt_base=base_prompt,
        user_text="Pregunta final del usuario.",
        vocal_style="normal",
        permanent_instructions=perm,
        rolling_summary=rolling,
        session_final_summaries=finals,
        recent_turns=turns,
        retrieved_facts=facts,
    )

    assert bundle.should_trigger_consolidation is True
    assert bundle.budget_ratio < 0.85

    # Bloque 1 preservado intacto
    assert bundle.messages[0]["content"] == bundle.system_prompt
    assert "Sistema base fijo e inmutable." in bundle.system_prompt
    assert "Regla permanente indispensable." in bundle.system_prompt

    # Los últimos 4 turnos (10, 11, 12, 13) están estrictamente preservados en orden
    rendered_all = "\n".join(m["content"] for m in bundle.messages)
    for protected_idx in (10, 11, 12, 13):
        assert f"TURNO_{protected_idx:02d}" in rendered_all

    # Turnos más antiguos fueron podados para bajar de 85%
    assert "TURNO_00" not in rendered_all
