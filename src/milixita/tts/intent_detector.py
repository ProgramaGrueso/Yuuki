"""Detector léxico-gramatical determinista de intención de estilo en español (< 1 ms)."""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Literal

from milixita.server.ws_protocol import VocalStyleId


StyleTrigger = Literal["natural_intent", "reversion", "none"]

_TRANSLATE_ACCENTS = str.maketrans("áéíóúü", "aeiouu")
_CLEAN_PUNCT_RE = re.compile(r"[^\w\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Marcos directivos hacia Milixita
_STRONG_DIRECTIVE_RE = re.compile(
    r"\b(?:"
    r"hablame|habla|dime|dimelo|cuentame|explicame|explicamelo|respondeme|"
    r"ponte|cambia|cambiate|usa|pon|adopta|actua|"
    r"susurrame|susurra|tranquilizate|calmate|alegrate|animate|"
    r"en\s+tono|con\s+tono|en\s+voz|con\s+voz|en\s+modo|modo|estilo|"
    r"quiero\s+que\s+(?:me\s+)?hables|puedes\s+hablar(?:me)?|podrias\s+hablar(?:me)?"
    r")\b"
)

_NEGATION_RE = re.compile(
    r"\b(?:"
    r"deja\s+de|"
    r"no\s+seas(?:\s+tan)?|"
    r"no\s+me\s+hables(?:\s+tan)?|"
    r"no\s+hables(?:\s+tan)?|"
    r"no\s+susurres|"
    r"no\s+estes(?:\s+tan)?|"
    r"ya\s+no\s+hables"
    r")\b"
)

_RETURN_RE = re.compile(r"\b(?:vuelve\s+a|regresa\s+a|como\s+antes)\b")

_GENERIC_REVERSION_RE = re.compile(
    r"\b(?:no\s+me\s+hables\s+asi|no\s+hables\s+asi|como\s+antes|deja\s+de\s+hablar\s+asi)\b"
)

_THIRD_PERSON_NARRATIVE_RE = re.compile(
    r"\b(?:"
    r"pelicula|serie|libro|novela|cancion|reunion|clase|junta|persona|gente|"
    r"noticia|historia|escena|obra|charla|entrevista|"
    r"estuvo|estaba|fue|era|parecio|parece|es\s+muy|esta\s+muy|"
    r"esa|ese|aquel|aquella"
    r")\b"
)

# Diccionario de lexemas normalizados por estilo (ARCHITECTURE.md §3.3)
_STYLE_LEXEMES: dict[VocalStyleId, tuple[tuple[str, float], ...]] = {
    VocalStyleId.SUSURRO: (
        ("susurrame", 0.96),
        ("susurres", 0.94),
        ("susurrar", 0.94),
        ("susurra", 0.94),
        ("susurrando", 0.92),
        ("susurro", 0.92),
        ("en voz baja", 0.94),
        ("bajito", 0.88),
        ("al oido", 0.93),
        ("casi sin voz", 0.94),
    ),
    VocalStyleId.SENSUAL: (
        ("sensualmente", 0.95),
        ("sensual", 0.93),
        ("seductora", 0.92),
        ("seductor", 0.90),
        ("coqueta", 0.90),
        ("intimamente", 0.91),
        ("intima", 0.89),
    ),
    VocalStyleId.CALIDA_CERCANA: (
        ("calidamente", 0.93),
        ("calida", 0.91),
        ("cercana", 0.89),
        ("carinosamente", 0.93),
        ("carinosa", 0.92),
        ("tierna", 0.90),
        ("amigable", 0.89),
        ("dulce", 0.88),
        ("afectuosa", 0.91),
    ),
    VocalStyleId.SERIA: (
        ("seriamente", 0.93),
        ("seria", 0.92),
        ("serio", 0.90),
        ("firme", 0.87),
        ("sin bromas", 0.92),
        ("directa", 0.87),
    ),
    VocalStyleId.PROFESIONAL: (
        ("neutra formal", 0.94),
        ("profesional", 0.93),
        ("formal", 0.90),
        ("ejecutiva", 0.91),
        ("tecnica", 0.88),
    ),
    VocalStyleId.ALEGRE: (
        ("con energia", 0.91),
        ("alegre", 0.93),
        ("animada", 0.91),
        ("entusiasta", 0.92),
        ("contenta", 0.90),
        ("alegrate", 0.92),
        ("animate", 0.91),
    ),
    VocalStyleId.TRANQUILA: (
        ("tranquilizate", 0.92),
        ("calmate", 0.91),
        ("con calma", 0.91),
        ("tranquila", 0.92),
        ("calmada", 0.91),
        ("relajada", 0.90),
        ("pausada", 0.90),
        ("suave", 0.87),
    ),
    VocalStyleId.PREOCUPACION: (
        ("preocupada", 0.91),
        ("preocupacion", 0.90),
        ("empatica", 0.91),
        ("con cuidado", 0.89),
        ("cautelosa", 0.90),
    ),
    VocalStyleId.EXPLICATIVA_DIDACTICA: (
        ("despacio para entender", 0.94),
        ("como profe", 0.94),
        ("paso a paso", 0.92),
        ("didacticamente", 0.95),
        ("didactica", 0.94),
        ("didactico", 0.92),
        ("explicativa", 0.93),
        ("explicativo", 0.91),
    ),
    VocalStyleId.NORMAL: (
        ("tono base", 0.94),
        ("como siempre", 0.91),
        ("normalmente", 0.90),
        ("normal", 0.92),
        ("natural", 0.89),
    ),
}


def _normalize_spanish_utterance(text: str) -> str:
    lowered = text.casefold().replace("ñ", "__ny__")
    nfd = unicodedata.normalize("NFD", lowered)
    without_marks = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    restored = without_marks.replace("__ny__", "ñ").translate(_TRANSLATE_ACCENTS)
    cleaned = _CLEAN_PUNCT_RE.sub(" ", restored)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def _compile_lexeme_patterns() -> list[tuple[VocalStyleId, str, float, re.Pattern[str]]]:
    compiled: list[tuple[VocalStyleId, str, float, re.Pattern[str]]] = []
    for style_id, entries in _STYLE_LEXEMES.items():
        for phrase, weight in entries:
            pattern = re.compile(rf"\b{re.escape(phrase)}\b")
            compiled.append((style_id, phrase, weight, pattern))
    return compiled


_COMPILED_LEXEMES = _compile_lexeme_patterns()


@dataclass(frozen=True, slots=True)
class StyleIntentResult:
    """Resultado determinista de detección de cambio de estilo por voz."""

    matched: bool
    target_style: VocalStyleId | None
    confidence: float
    trigger: StyleTrigger
    matched_phrase: str | None
    is_reversion: bool = False
    latency_ms: float = 0.0


class StyleIntentDetector:
    """Detector determinista pre-LLM en español para los 10 estilos de Milixita."""

    def __init__(self, *, confidence_threshold: float = 0.85) -> None:
        self.confidence_threshold = confidence_threshold

    def detect(
        self,
        text: str,
        *,
        current_style: VocalStyleId = VocalStyleId.NORMAL,
        previous_style: VocalStyleId = VocalStyleId.NORMAL,
    ) -> StyleIntentResult:
        """Analiza una transcripción en español en < 1 ms y decide cambio o reversión."""
        t0 = time.perf_counter()
        if not text or not text.strip():
            return StyleIntentResult(
                matched=False,
                target_style=None,
                confidence=0.0,
                trigger="none",
                matched_phrase=None,
                is_reversion=False,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        norm = _normalize_spanish_utterance(text)
        has_strong_directive = bool(_STRONG_DIRECTIVE_RE.search(norm))
        neg_match = _NEGATION_RE.search(norm)
        ret_match = _RETURN_RE.search(norm)
        has_negation = neg_match is not None
        has_return = ret_match is not None
        has_third_person_narrative = bool(_THIRD_PERSON_NARRATIVE_RE.search(norm))

        best_style: VocalStyleId | None = None
        best_phrase: str | None = None
        best_score: float = 0.0

        for style_id, phrase, base_weight, pattern in _COMPILED_LEXEMES:
            if pattern.search(norm):
                score = base_weight
                if has_strong_directive or has_return:
                    score = min(0.99, score + 0.03)
                if score > best_score:
                    best_score = score
                    best_style = style_id
                    best_phrase = phrase

        # 1. Negación explícita ("no seas tan seria", "deja de susurrar", "no me hables así")
        if has_negation:
            if best_style is not None and best_style is not VocalStyleId.NORMAL:
                if current_style == best_style and previous_style != best_style:
                    target = previous_style
                else:
                    target = VocalStyleId.NORMAL
                conf = max(0.88, best_score)
                return StyleIntentResult(
                    matched=conf >= self.confidence_threshold,
                    target_style=target,
                    confidence=round(conf, 4),
                    trigger="reversion",
                    matched_phrase=f"{neg_match.group(0)} ... {best_phrase}",
                    is_reversion=True,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            if best_style is VocalStyleId.NORMAL or _GENERIC_REVERSION_RE.search(norm):
                target = (
                    previous_style
                    if "asi" in norm and previous_style != current_style
                    else VocalStyleId.NORMAL
                )
                return StyleIntentResult(
                    matched=True,
                    target_style=target,
                    confidence=0.92,
                    trigger="reversion",
                    matched_phrase=neg_match.group(0),
                    is_reversion=True,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        # 2. Retorno explícito ("vuelve a hablar normal", "vuelve a tono alegre", "como antes")
        if has_return:
            if best_style is not None:
                is_rev = best_style is VocalStyleId.NORMAL or best_phrase == "como siempre"
                conf = max(0.90, best_score)
                return StyleIntentResult(
                    matched=conf >= self.confidence_threshold,
                    target_style=best_style,
                    confidence=round(conf, 4),
                    trigger="reversion" if is_rev else "natural_intent",
                    matched_phrase=best_phrase or ret_match.group(0),
                    is_reversion=is_rev,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
            if "como antes" in norm:
                target = previous_style if previous_style != current_style else VocalStyleId.NORMAL
                return StyleIntentResult(
                    matched=True,
                    target_style=target,
                    confidence=0.91,
                    trigger="reversion",
                    matched_phrase="como antes",
                    is_reversion=True,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        # 2. Petición directa con marco directivo explícito
        if best_style is not None and has_strong_directive:
            return StyleIntentResult(
                matched=best_score >= self.confidence_threshold,
                target_style=best_style,
                confidence=round(best_score, 4),
                trigger="natural_intent",
                matched_phrase=best_phrase,
                is_reversion=False,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 3. Imperativo corto con "mas <estilo>" sin marcadores narrativos de 3.ª persona
        if (
            best_style is not None
            and not has_third_person_narrative
            and re.search(rf"^(?:un\s+poco\s+)?mas\s+{re.escape(best_phrase or '')}\b", norm)
        ):
            conf = min(0.92, max(0.86, best_score - 0.03))
            return StyleIntentResult(
                matched=conf >= self.confidence_threshold,
                target_style=best_style,
                confidence=round(conf, 4),
                trigger="natural_intent",
                matched_phrase=best_phrase,
                is_reversion=False,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        return StyleIntentResult(
            matched=False,
            target_style=None,
            confidence=0.0,
            trigger="none",
            matched_phrase=None,
            is_reversion=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


__all__ = [
    "StyleIntentDetector",
    "StyleIntentResult",
    "StyleTrigger",
]
