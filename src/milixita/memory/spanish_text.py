"""Normalización de texto en español, constructor seguro de consultas FTS5 y estimador de tokens."""

from __future__ import annotations

import math
import re
import unicodedata


_PUNCT_OR_UNDERSCORE_RE = re.compile(r"[\W_]+", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+", flags=re.UNICODE)

SPANISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "al",
        "algo",
        "alguna",
        "algunas",
        "alguno",
        "algunos",
        "ante",
        "bajo",
        "como",
        "cómo",
        "con",
        "contra",
        "cual",
        "cuál",
        "cuales",
        "cuáles",
        "cuando",
        "cuándo",
        "cuanto",
        "cuánto",
        "de",
        "del",
        "desde",
        "donde",
        "dónde",
        "e",
        "el",
        "él",
        "ella",
        "ellas",
        "ellos",
        "en",
        "entre",
        "era",
        "eran",
        "eres",
        "es",
        "esa",
        "esas",
        "ese",
        "eso",
        "esos",
        "esta",
        "está",
        "están",
        "estas",
        "este",
        "esto",
        "estos",
        "estoy",
        "fue",
        "fueron",
        "fui",
        "ha",
        "hacia",
        "han",
        "has",
        "hasta",
        "hay",
        "he",
        "la",
        "las",
        "le",
        "les",
        "lo",
        "los",
        "mas",
        "más",
        "me",
        "mi",
        "mis",
        "muy",
        "ni",
        "no",
        "nos",
        "nosotros",
        "nosotras",
        "o",
        "os",
        "para",
        "pero",
        "por",
        "porque",
        "qué",
        "que",
        "quien",
        "quién",
        "quienes",
        "quiénes",
        "se",
        "sea",
        "ser",
        "si",
        "sí",
        "sin",
        "sobre",
        "somos",
        "son",
        "soy",
        "su",
        "sus",
        "te",
        "ti",
        "toda",
        "todas",
        "todo",
        "todos",
        "tu",
        "tú",
        "tus",
        "u",
        "un",
        "una",
        "unas",
        "uno",
        "unos",
        "usted",
        "ustedes",
        "y",
        "ya",
        "yo",
    }
)


def normalize_spanish(text: str) -> str:
    """Normaliza texto español en NFC minúsculas preservando `ñ` y limpiando puntuación."""
    if not text:
        return ""
    nfc = unicodedata.normalize("NFC", text).casefold()
    cleaned = _PUNCT_OR_UNDERSCORE_RE.sub(" ", nfc)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _escape_fts5_term(token: str) -> str:
    escaped = token.replace('"', '""')
    return f'"{escaped}"'


def build_fts5_query(query: str) -> str:
    """Construye una consulta FTS5 segura (`OR` + prefijo `>= 5`) sin riesgo de sintaxis."""
    normalized = normalize_spanish(query)
    if not normalized:
        return ""

    raw_tokens = [tok for tok in normalized.split(" ") if tok]
    if not raw_tokens:
        return ""

    content_tokens = [tok for tok in raw_tokens if tok not in SPANISH_STOPWORDS]
    if not content_tokens:
        content_tokens = [tok for tok in raw_tokens if len(tok) >= 2]
    if not content_tokens:
        return ""

    seen: set[str] = set()
    clauses: list[str] = []
    for tok in content_tokens:
        if tok in seen:
            continue
        seen.add(tok)
        if len(tok) >= 5:
            prefix_len = max(4, len(tok) - 2)
            term = f"{_escape_fts5_term(tok[:prefix_len])}*"
        else:
            term = _escape_fts5_term(tok)
        clauses.append(term)

    return " OR ".join(clauses)


def estimate_tokens_es(text: str) -> int:
    """Estimador calibrado de tokens en español (`max(1, ceil(len(text) / 3.6))`)."""
    return max(1, math.ceil(len(text) / 3.6))


__all__ = [
    "SPANISH_STOPWORDS",
    "build_fts5_query",
    "estimate_tokens_es",
    "normalize_spanish",
]
