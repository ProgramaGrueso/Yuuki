"""Pruebas unitarias para `SpanishClauseChunker` y `sanitize_for_speech`."""

from __future__ import annotations

from milixita.llm.chunker import (
    HARD_CHUNK_MAX_CHARS,
    SpanishClauseChunker,
    sanitize_for_speech,
)
from milixita.server.ws_protocol import VocalStyleId


def _run_stream(tokens: list[str]) -> tuple[SpanishClauseChunker, list]:
    chunker = SpanishClauseChunker()
    chunks = []
    for tok in tokens:
        chunks.extend(chunker.push(tok))
    chunks.extend(chunker.flush())
    return chunker, chunks


def test_protected_spanish_abbreviations_not_split() -> None:
    text = (
        "El Sr. García y la Dra. López viajaron a EE. UU. con el Prof. Ruiz, "
        "p. ej. para visitar una empresa S. A. muy conocida en el cap. 3."
    )
    tokens = [text[i : i + 5] for i in range(0, len(text), 5)]
    _, chunks = _run_stream(tokens)

    # Todas las abreviaturas deben permanecer enteras junto al texto siguiente
    joined = " ".join(c.text_spoken for c in chunks)
    for token in ("Sr. García", "Dra. López", "EE. UU.", "Prof. Ruiz", "p. ej.", "S. A.", "cap. 3."):
        assert token in joined
    assert not any(c.text_spoken.endswith(("Sr.", "Dra.", "Prof.", "p.", "EE.", "S.")) for c in chunks)


def test_decimals_ips_and_versions_not_split() -> None:
    text = (
        "El valor aproximado de pi es 3.1416 y el servidor local responde en "
        "192.168.1.1 usando la versión v1.0.2 sin errores."
    )
    tokens = [text[i : i + 3] for i in range(0, len(text), 3)]
    _, chunks = _run_stream(tokens)

    joined = " ".join(c.text_spoken for c in chunks)
    assert "3.1416" in joined
    assert "192.168.1.1" in joined
    assert "v1.0.2" in joined
    assert not any(c.text_spoken.endswith(("3.", "192.", "192.168.", "192.168.1.", "v1.", "v1.0.")) for c in chunks)


def test_enumerations_and_ellipsis_not_split() -> None:
    enum_text = (
        "Pasos importantes:\n"
        "1. Primero revisamos los archivos locales del proyecto.\n"
        "2. Segundo validamos todas las pruebas automáticas."
    )
    _, enum_chunks = _run_stream([enum_text[i : i + 6] for i in range(0, len(enum_text), 6)])
    assert any("1. Primero revisamos" in c.text_spoken for c in enum_chunks)
    assert any("2. Segundo validamos" in c.text_spoken for c in enum_chunks)
    assert not any(c.text_spoken.strip() in {"1.", "2."} for c in enum_chunks)

    ellipsis_text = "Estaba pensando en eso... creo que podemos mejorarlo mucho hoy."
    _, ell_chunks = _run_stream([ellipsis_text[i : i + 2] for i in range(0, len(ellipsis_text), 2)])
    assert len(ell_chunks) == 1
    assert "..." in ell_chunks[0].text_spoken


def test_open_spanish_delimiters_block_comma_cut() -> None:
    text = "¿Quieres que revisemos primero la memoria, el audio, o los agentes ahora mismo?"
    chunker = SpanishClauseChunker()
    emitted = []
    # Empujar hasta después de la segunda coma (> 34 chars), con '¿' aún abierto
    cut_pos = text.index("o los")
    for ch in text[:cut_pos]:
        emitted.extend(chunker.push(ch))
    assert emitted == []

    for ch in text[cut_pos:]:
        emitted.extend(chunker.push(ch))
    emitted.extend(chunker.flush())

    assert len(emitted) == 1
    assert emitted[0].text_spoken == text


def test_style_tag_extraction_31_and_32_chars_and_zero_retention_without_bracket() -> None:
    # Etiqueta máxima [[STYLE:explicativa_didactica]] (31 chars + espacio = 32 chars)
    tag = "[[STYLE:explicativa_didactica]]"
    assert len(tag) == 31
    stream_tokens = [
        "[[ST",
        "YLE:explicativa",
        "_didactica]]",
        " Primero veamos la base del problema paso a paso.",
    ]
    chunker, chunks = _run_stream(stream_tokens)

    assert chunker.detected_style is VocalStyleId.EXPLICATIVA_DIDACTICA
    assert len(chunks) == 1
    assert chunks[0].detected_style is VocalStyleId.EXPLICATIVA_DIDACTICA
    assert "STYLE" not in chunks[0].text_spoken
    assert "STYLE" not in chunks[0].text_raw
    assert chunks[0].text_spoken.startswith("Primero veamos")
    assert chunks[0].text_raw.startswith("Primero veamos")

    # Otro estilo: [[STYLE:calida_cercana]]
    chunker2, chunks2 = _run_stream(
        ["[[STYLE:calida_cercana]] ", "Hola, qué alegría escucharte de nuevo hoy."]
    )
    assert chunker2.detected_style is VocalStyleId.CALIDA_CERCANA
    assert chunks2[0].detected_style is VocalStyleId.CALIDA_CERCANA
    assert chunks2[0].text_spoken == "Hola, qué alegría escucharte de nuevo hoy."
    assert chunks2[0].text_raw == "Hola, qué alegría escucharte de nuevo hoy."

    # Sin '[' al inicio: cero retención (emite en cuanto hay frontera fuerte >= 16)
    chunker3 = SpanishClauseChunker()
    out = chunker3.push("Hola, ya mismo te ayudo. Luego seguimos con calma.")
    assert chunker3.detected_style is None
    assert len(out) == 1
    assert out[0].chunk_index == 0
    assert out[0].detected_style is None
    assert out[0].text_spoken == "Hola, ya mismo te ayudo."


def test_markdown_and_url_sanitization_preserves_raw() -> None:
    raw = (
        "### Resumen\n"
        "- Revisa **este archivo** con `__cuidado__` y lee `config.py`.\n"
        "- Más detalles en [la guía](https://docs.python.org/3/library/asyncio.html) "
        "o en https://milixita.local/docs/manual/muy/largo/index.html."
    )
    spoken = sanitize_for_speech(raw)
    assert "**" not in spoken
    assert "__" not in spoken
    assert "`" not in spoken
    assert "###" not in spoken
    assert "https://" not in spoken
    assert "la guía" in spoken
    assert "un enlace" in spoken

    _, chunks = _run_stream([raw])
    assert any("**este archivo**" in c.text_raw for c in chunks)
    assert all("**" not in c.text_spoken and "https://" not in c.text_spoken for c in chunks)


def test_dual_length_policy_and_hard_cap_240() -> None:
    # No cortar marcadores cortos ("Bueno,", "Claro,", "Sí,", "Mira,", "Oye,")
    for marker in ("Bueno,", "Claro,", "Sí,", "Mira,", "Oye,"):
        c = SpanishClauseChunker()
        assert c.push(f"{marker} ") == []

    # Primer chunk >= 16 en frontera fuerte; siguientes 45-180; tope duro 240
    long_sentence = " ".join(["palabra"] * 60)
    full = f"Listo, empecemos ya. {long_sentence}."
    _, chunks = _run_stream([full[i : i + 11] for i in range(0, len(full), 11)])
    assert chunks[0].text_spoken == "Listo, empecemos ya."
    assert chunks[0].chunk_index == 0
    for ch in chunks[1:]:
        assert len(ch.text_spoken) <= HARD_CHUNK_MAX_CHARS
