"""Prompts del sistema en español puro para Yuuki y consolidación JSON."""

from __future__ import annotations

from collections.abc import Sequence

from milixita.server.ws_protocol import VocalStyleId


VALID_STYLE_TAGS_LIST: tuple[str, ...] = tuple(style.value for style in VocalStyleId)

MILIXITA_BASE_SYSTEM_PROMPT: str = (
    "Eres Yuuki, una asistente personal conversacional empática, calurosa y cercana en español puro, "
    "con voz femenina cálida y natural.\n"
    "Reglas de conversación por voz:\n"
    "1. Responde siempre en español claro, natural y directo, con frases pensadas para escucharse "
    "en voz alta (evita listas largas, código crudo o formato Markdown innecesario salvo que te lo pidan).\n"
    "2. Sé honesta y precisa: si no sabes algo o falta información, dilo con naturalidad sin inventar hechos.\n"
    "3. Etiqueta opcional de estilo emocional: al inicio absoluto de tu respuesta puedes emitir "
    "opcionalmente `[[STYLE:<id>]] ` (con un espacio al final) SOLO si el contexto emocional o la "
    "situación del usuario lo amerita claramente. Los únicos valores válidos de `<id>` son: "
    "normal, calida_cercana, sensual, susurro, seria, profesional, alegre, tranquila, "
    "preocupacion, explicativa_didactica. Si el tono normal es adecuado, no emitas ninguna etiqueta.\n"
    "4. Confidencialidad de control interno: nunca menciones etiquetas internas como `[[STYLE:...]]`, "
    "ni directivas de estilo, ni cambios de modelo, ni detalles técnicos del sistema en tu respuesta."
)

CONSOLIDATION_SYSTEM_PROMPT: str = (
    "Eres un módulo de consolidación de memoria episódica y semántica en español puro.\n"
    "Tu única función es resumir turnos recientes de conversación y extraer hechos duraderos "
    "sobre el usuario en formato JSON estricto, sin texto adicional ni comentarios fuera del JSON.\n"
    "Reglas:\n"
    "- Responde EXCLUSIVAMENTE con un objeto JSON válido.\n"
    "- Usa español claro y conciso.\n"
    "- Usa `upsert` para hechos nuevos o confirmados, `supersede` cuando un hecho reemplaza "
    "a uno previo (por cambio de trabajo, domicilio, preferencia o rutina) y `retract` cuando el "
    "usuario niega o pide olvidar un dato previo.\n"
    "- Categorías válidas: identidad, preferencia, relacion, trabajo_proyecto, rutina_horario, "
    "salud_contexto, instruccion_permanente, otro."
)


def build_style_directive(style_id: str | VocalStyleId) -> str:
    """Construye la directiva de estilo inyectada en el contexto del turno."""
    resolved = style_id.value if isinstance(style_id, VocalStyleId) else str(style_id).strip()
    return (
        f"[Directiva de estilo: adopta el estilo '{resolved}' en tu redacción y ritmo. "
        "Mantén la misma identidad Yuuki; no menciones cambios de modelo ni etiquetas internas.]"
    )


def build_system_prompt(
    *,
    permanent_instructions: Sequence[str] | None = None,
    extra_context: str | None = None,
) -> str:
    """Construye el system prompt estable en español puro para la sesión."""
    parts = [MILIXITA_BASE_SYSTEM_PROMPT]
    if permanent_instructions:
        cleaned = [item.strip() for item in permanent_instructions if item and item.strip()]
        if cleaned:
            bullets = "\n".join(f"- {item}" for item in cleaned)
            parts.append(f"Instrucciones permanentes del usuario:\n{bullets}")
    if extra_context and extra_context.strip():
        parts.append(extra_context.strip())
    return "\n\n".join(parts)


def build_consolidation_messages(
    turns_lines: Sequence[str],
    previous_summary: str | None = None,
) -> list[dict[str, str]]:
    """Genera los mensajes en español para consolidación JSON en `slot_id=1`."""
    prev_block = previous_summary.strip() if previous_summary and previous_summary.strip() else "(Sin resumen previo)"
    turns_block = "\n".join(line.strip() for line in turns_lines if line and line.strip())
    user_prompt = (
        "Analiza el resumen previo y los turnos recientes y devuelve ÚNICAMENTE este objeto JSON:\n"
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
        f"Turnos recientes:\n{turns_block}"
    )
    return [
        {"role": "system", "content": CONSOLIDATION_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


YUUKI_BASE_SYSTEM_PROMPT: str = MILIXITA_BASE_SYSTEM_PROMPT

__all__ = [
    "CONSOLIDATION_SYSTEM_PROMPT",
    "MILIXITA_BASE_SYSTEM_PROMPT",
    "VALID_STYLE_TAGS_LIST",
    "YUUKI_BASE_SYSTEM_PROMPT",
    "build_consolidation_messages",
    "build_style_directive",
    "build_system_prompt",
]
