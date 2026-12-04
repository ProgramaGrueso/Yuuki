"""Segmentador progresivo de cláusulas en español (`SpanishClauseChunker`)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from milixita.server.ws_protocol import VocalStyleId


STYLE_PREFIX_MAX_HOLD_CHARS: int = 36
HARD_CHUNK_MAX_CHARS: int = 240
FIRST_CHUNK_STRONG_MIN_CHARS: int = 16
FIRST_CHUNK_MEDIUM_MIN_CHARS: int = 34
NEXT_CHUNK_MIN_CHARS: int = 45
NEXT_CHUNK_SEMICOLON_MIN_CHARS: int = 75
NEXT_CHUNK_SOFT_MAX_CHARS: int = 180
NEXT_CHUNK_COMMA_MAX_CHARS: int = 220
LOOKAHEAD_CHARS: int = 4
LOOKBACK_MIN_CHARS: int = 10

_STYLE_TAG_FULL_RE = re.compile(r"^\[\[STYLE:([A-Za-z0-9_]+)\]\]([ \t\r\n]*)")
_STYLE_TAG_PARTIAL_RE = re.compile(r"^\[\[(?:S(?:T(?:Y(?:L(?:E(?::[A-Za-z0-9_]*)?)?)?)?)?)?\]?$")

_VALID_STYLE_MAP: dict[str, VocalStyleId] = {s.value: s for s in VocalStyleId}

# Abreviaturas españolas protegidas (en minúsculas, terminadas en '.')
PROTECTED_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "sr.",
        "sra.",
        "srta.",
        "dr.",
        "dra.",
        "prof.",
        "ing.",
        "lic.",
        "arq.",
        "ud.",
        "uds.",
        "vd.",
        "vds.",
        "etc.",
        "ej.",
        "aprox.",
        "máx.",
        "mín.",
        "núm.",
        "pág.",
        "págs.",
        "cap.",
        "vol.",
        "art.",
        "tel.",
        "av.",
        "d.",
        "dña.",
        "sto.",
        "sta.",
        "fr.",
    }
)

# Abreviaturas compuestas protegidas en ambos puntos (p. ej., EE. UU., S. A., S. L.)
_COMPOUND_ABBREV_PAIRS: tuple[tuple[str, str], ...] = (
    ("p.", "ej."),
    ("ee.", "uu."),
    ("s.", "a."),
    ("s.", "l."),
)

_SHORT_DISCOURSE_MARKERS: frozenset[str] = frozenset(
    {"bueno", "claro", "sí", "si", "mira", "oye"}
)

_ENUM_DOT_RE = re.compile(r"(?:^|\n|  |:\s)(\d{1,3}|[A-Za-z])\.$")
_INITIAL_DOT_RE = re.compile(r"(?:^|[\s(¿¡\"'«\-—*])[A-ZÁÉÍÓÚÑ]\.$")
_ABBREV_TOKEN_RE = re.compile(r"(?:^|[\s(¿¡\"'«\-—*])([A-Za-záéíóúüñÁÉÍÓÚÜÑ]+\.)$")
_COMPOUND_SECOND_RE = re.compile(
    r"(?:^|[\s(¿¡\"'«\-—*])(p\.\s+ej\.|ee\.\s+uu\.|s\.\s+a\.|s\.\s+l\.)$",
    re.IGNORECASE,
)

_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>()\[\]\"']+")
_LONG_PATH_RE = re.compile(r"(?<![A-Za-z0-9:/])(?:~|/)(?:[A-Za-z0-9._-]+/){2,}[A-Za-z0-9._-]*")
_CODE_FENCE_RE = re.compile(r"```[A-Za-z0-9_-]*")
_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_BLOCKQUOTE_RE = re.compile(r"(?m)^\s{0,3}>\s+")
_BULLET_RE = re.compile(r"(?m)^\s*[-*+]\s+")
_EMPHASIS_STAR_RE = re.compile(r"\*([^\s*](?:[^*]*?[^\s*])?)\*")
_WHITESPACE_RE = re.compile(r"\s+")

_TRAILING_WRAPPER_CHARS = frozenset({'*', '_', '"', '”', '’', "'", ')', '»'})
_CONJUNCTION_RE = re.compile(r"\s+(?:y|o|pero|aunque|porque)\s+", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ChunkPiece:
    """Unidad de cláusula segmentada lista para TTS y visualización."""

    text_spoken: str
    text_raw: str
    chunk_index: int
    detected_style: VocalStyleId | None = None


def _replace_url(match: re.Match[str]) -> str:
    raw = match.group(0)
    trailing = ""
    while raw and raw[-1] in ".,;:!?)":
        trailing = raw[-1] + trailing
        raw = raw[:-1]

    normalized = raw if raw.startswith(("http://", "https://")) else f"https://{raw}"
    parsed = urlsplit(normalized)
    domain = parsed.netloc.split("@")[-1].split(":")[0]
    if domain.startswith("www."):
        domain = domain[4:]

    has_complex_path = bool(parsed.path and parsed.path != "/") or bool(parsed.query) or bool(parsed.fragment)
    if len(raw) > 32 or has_complex_path or not domain:
        return f"un enlace{trailing}"
    return f"{domain}{trailing}"


def _replace_long_path(match: re.Match[str]) -> str:
    raw = match.group(0)
    stripped = raw.rstrip("/")
    base = stripped.rsplit("/", 1)[-1] if "/" in stripped else ""
    if not base or len(base) > 40:
        return "una ruta"
    return base


def sanitize_for_speech(text: str) -> str:
    """Limpia marcadores Markdown, URLs largas y rutas para síntesis TTS natural en español."""
    if not text:
        return ""

    cleaned = _CODE_FENCE_RE.sub(" ", text)
    cleaned = _MD_LINK_RE.sub(lambda m: m.group(1), cleaned)
    cleaned = _URL_RE.sub(_replace_url, cleaned)
    cleaned = _LONG_PATH_RE.sub(_replace_long_path, cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _BLOCKQUOTE_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("~~", "").replace("`", "")
    cleaned = _EMPHASIS_STAR_RE.sub(r"\1", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def _is_plausible_style_prefix(text: str) -> bool:
    if len(text) == 1:
        return text == "["
    if len(text) == 2:
        return text == "[["
    if not text.startswith("[["):
        return False
    prefix_target = "[[STYLE:"
    if len(text) <= len(prefix_target):
        return prefix_target.startswith(text.upper())
    return bool(_STYLE_TAG_PARTIAL_RE.match(text))


class SpanishClauseChunker:
    """Segmentador en streaming para español con lista blanca NO-CORTE y política dual."""

    def __init__(self) -> None:
        self._prefix_resolved: bool = False
        self._prefix_buf: str = ""
        self._strip_next_leading_space: bool = False
        self._buffer: str = ""
        self._chunk_index: int = 0
        self._detected_style: VocalStyleId | None = None
        self._style_emitted_in_chunk: bool = False

    @property
    def detected_style(self) -> VocalStyleId | None:
        """Estilo implícito detectado al inicio del stream mediante `[[STYLE:...]]`, si existe."""
        return self._detected_style

    @property
    def chunk_index(self) -> int:
        """Índice del próximo chunk a emitir."""
        return self._chunk_index

    def reset(self) -> None:
        """Reinicia el estado interno para un nuevo turno."""
        self._prefix_resolved = False
        self._prefix_buf = ""
        self._strip_next_leading_space = False
        self._buffer = ""
        self._chunk_index = 0
        self._detected_style = None
        self._style_emitted_in_chunk = False

    def push(self, token: str) -> list[ChunkPiece]:
        """Ingiere un token del stream LLM y devuelve 0 o más cláusulas listas."""
        if not token:
            return []

        if not self._prefix_resolved:
            self._prefix_buf += token
            self._try_resolve_prefix(is_final=False)
            if not self._prefix_resolved:
                return []
        else:
            if self._strip_next_leading_space:
                token = token.lstrip(" \t")
                if token:
                    self._strip_next_leading_space = False
            self._buffer += token

        return self._drain_ready_chunks(is_final=False)

    def flush(self) -> list[ChunkPiece]:
        """Finaliza el stream y emite cualquier texto restante respetando el tope de 240 chars."""
        if not self._prefix_resolved:
            self._try_resolve_prefix(is_final=True)

        pieces = self._drain_ready_chunks(is_final=True)
        if self._buffer:
            raw_rem = self._buffer.strip()
            spoken_rem = sanitize_for_speech(raw_rem)
            self._buffer = ""
            if raw_rem or spoken_rem:
                pieces.append(self._make_piece(text_spoken=spoken_rem, text_raw=raw_rem))
        return pieces

    finish = flush

    def _try_resolve_prefix(self, *, is_final: bool) -> None:
        stripped = self._prefix_buf.lstrip()
        if not stripped:
            if is_final or len(self._prefix_buf) >= STYLE_PREFIX_MAX_HOLD_CHARS:
                self._buffer += self._prefix_buf
                self._prefix_buf = ""
                self._prefix_resolved = True
            return

        if not stripped.startswith("["):
            # Cero retención si el primer carácter no-espacio no es '['
            self._buffer += self._prefix_buf
            self._prefix_buf = ""
            self._prefix_resolved = True
            return

        match = _STYLE_TAG_FULL_RE.match(stripped)
        if match:
            style_key = match.group(1).lower()
            resolved_style = _VALID_STYLE_MAP.get(style_key)
            if resolved_style is not None:
                self._detected_style = resolved_style
                remainder = stripped[match.end() :]
                if not match.group(2) and not remainder:
                    self._strip_next_leading_space = True
                self._buffer += remainder
                self._prefix_buf = ""
                self._prefix_resolved = True
                return

        if (
            not is_final
            and "\n" not in stripped
            and len(stripped) < STYLE_PREFIX_MAX_HOLD_CHARS
            and _is_plausible_style_prefix(stripped)
        ):
            return

        self._buffer += self._prefix_buf
        self._prefix_buf = ""
        self._prefix_resolved = True

    def _make_piece(self, *, text_spoken: str, text_raw: str) -> ChunkPiece:
        style_for_piece: VocalStyleId | None = None
        if self._detected_style is not None and not self._style_emitted_in_chunk:
            style_for_piece = self._detected_style
            self._style_emitted_in_chunk = True

        piece = ChunkPiece(
            text_spoken=text_spoken,
            text_raw=text_raw,
            chunk_index=self._chunk_index,
            detected_style=style_for_piece,
        )
        self._chunk_index += 1
        return piece

    def _drain_ready_chunks(self, *, is_final: bool) -> list[ChunkPiece]:
        emitted: list[ChunkPiece] = []
        while self._buffer:
            split_idx = self._find_split_index(self._buffer, is_final=is_final)
            if split_idx is None:
                break

            raw_slice = self._buffer[:split_idx].strip()
            self._buffer = self._buffer[split_idx:].lstrip(" \t")
            if not raw_slice:
                continue
            spoken_slice = sanitize_for_speech(raw_slice)
            if not spoken_slice and not raw_slice:
                continue
            emitted.append(self._make_piece(text_spoken=spoken_slice, text_raw=raw_slice))
        return emitted

    @staticmethod
    def _has_open_spanish_delimiter(prefix: str) -> bool:
        return (prefix.count("¿") > prefix.count("?")) or (prefix.count("¡") > prefix.count("!"))

    @staticmethod
    def _is_short_discourse_marker(clean_prefix: str) -> bool:
        core = clean_prefix.casefold().rstrip(",;:—.!? ")
        return core in _SHORT_DISCOURSE_MARKERS

    @staticmethod
    def _is_protected_dot(buf: str, idx: int, *, is_final: bool) -> bool:
        # Lookback >= 10 chars (hasta 28 para cubrir abreviaturas compuestas) y lookahead 4 chars
        lb_start = max(0, idx - 28)
        lookback = buf[lb_start : idx + 1]
        lookahead = buf[idx + 1 : idx + 1 + LOOKAHEAD_CHARS]

        # 1. Puntos suspensivos ('...' o '..' intermedio)
        if idx + 1 < len(buf) and buf[idx + 1] == ".":
            return True
        if idx >= 2 and buf[idx - 2 : idx + 1] == "...":
            if not is_final and not lookahead:
                return True
            stripped_la = lookahead.lstrip(" \t")
            if stripped_la and stripped_la[0].islower():
                return True
            if lookahead.startswith(".."):
                return True
        elif idx >= 1 and buf[idx - 1] == ".":
            return True

        # 2. Decimales, miles, versiones e IPs (\d.\d)
        if idx > 0 and buf[idx - 1].isdigit():
            if idx + 1 < len(buf) and buf[idx + 1].isdigit():
                return True
            if not is_final and idx + 1 >= len(buf):
                return True

        # 3. Enumeraciones al inicio de línea o tras salto de línea / dos espacios
        full_prefix = buf[: idx + 1]
        if _ENUM_DOT_RE.search(full_prefix):
            return True

        # 4. Abreviaturas compuestas (p. ej., EE. UU., S. A., S. L.)
        if _COMPOUND_SECOND_RE.search(lookback):
            return True

        token_match = _ABBREV_TOKEN_RE.search(lookback)
        if token_match:
            token_lower = token_match.group(1).casefold()
            if token_lower in PROTECTED_ABBREVIATIONS:
                return True
            la_lower = lookahead.lstrip(" \t").casefold()
            for first_part, second_part in _COMPOUND_ABBREV_PAIRS:
                if token_lower == first_part and la_lower.startswith(second_part):
                    return True

        # 5. Iniciales de persona (\b[A-ZÁÉÍÓÚÑ]\.)
        if _INITIAL_DOT_RE.search(lookback):
            return True

        return False

    @staticmethod
    def _is_protected_comma(buf: str, idx: int) -> bool:
        if idx > 0 and buf[idx - 1].isdigit() and idx + 1 < len(buf) and buf[idx + 1].isdigit():
            return True
        return False

    @staticmethod
    def _advance_past_wrappers(buf: str, split_idx: int) -> int:
        while split_idx < len(buf) and buf[split_idx] in _TRAILING_WRAPPER_CHARS:
            split_idx += 1
        return split_idx

    def _find_split_index(self, buf: str, *, is_final: bool) -> int | None:
        clean_full = sanitize_for_speech(buf)
        clean_full_len = len(clean_full)

        # Pasada 1: escaneo progresivo izquierda -> derecha según política dual
        for idx, ch in enumerate(buf):
            if ch not in ".?!\n;:—,\"'":
                continue
            if ch in "\"'":
                continue

            remaining = len(buf) - (idx + 1)
            if not is_final and clean_full_len < HARD_CHUNK_MAX_CHARS:
                if ch == "." and remaining < LOOKAHEAD_CHARS:
                    return None
                if ch in "?!" and remaining < 1:
                    return None
                if ch == "," and remaining < 1:
                    return None

            if ch == "." and self._is_protected_dot(buf, idx, is_final=is_final):
                continue
            if ch == "," and self._is_protected_comma(buf, idx):
                continue

            prefix_raw = buf[: idx + 1]
            clean_prefix = sanitize_for_speech(prefix_raw)
            clean_len = len(clean_prefix)
            open_es = self._has_open_spanish_delimiter(prefix_raw)
            is_strong = ch in ".?!\n"

            if self._chunk_index == 0:
                if is_strong:
                    if clean_len >= FIRST_CHUNK_STRONG_MIN_CHARS:
                        return self._advance_past_wrappers(buf, idx + 1)
                else:
                    if (
                        clean_len >= FIRST_CHUNK_MEDIUM_MIN_CHARS
                        and not open_es
                        and not self._is_short_discourse_marker(clean_prefix)
                    ):
                        return self._advance_past_wrappers(buf, idx + 1)
            else:
                if is_strong:
                    if clean_len >= NEXT_CHUNK_MIN_CHARS:
                        return self._advance_past_wrappers(buf, idx + 1)
                elif ch in ";:":
                    if clean_len >= NEXT_CHUNK_SEMICOLON_MIN_CHARS and not open_es:
                        return self._advance_past_wrappers(buf, idx + 1)
                elif ch in ",—":
                    if clean_len > NEXT_CHUNK_SOFT_MAX_CHARS and not open_es:
                        return self._advance_past_wrappers(buf, idx + 1)

        # Pasada 2: tope duro de 240 caracteres
        if clean_full_len < HARD_CHUNK_MAX_CHARS:
            return None

        return self._find_hard_cap_split(buf)

    def _find_hard_cap_split(self, buf: str) -> int:
        # Buscar último punto de corte válido por puntuación dentro de 240 chars limpios
        best_punct: int | None = None
        best_conj: int | None = None
        best_space: int | None = None

        for idx, ch in enumerate(buf):
            prefix_raw = buf[: idx + 1]
            clean_len = len(sanitize_for_speech(prefix_raw))
            if clean_len > HARD_CHUNK_MAX_CHARS:
                break

            if ch in ".?!\n":
                if ch == "." and self._is_protected_dot(buf, idx, is_final=True):
                    continue
                if clean_len >= FIRST_CHUNK_STRONG_MIN_CHARS:
                    best_punct = self._advance_past_wrappers(buf, idx + 1)
            elif ch in ";:—," and clean_len >= FIRST_CHUNK_MEDIUM_MIN_CHARS:
                if ch == "," and self._is_protected_comma(buf, idx):
                    continue
                if not self._has_open_spanish_delimiter(prefix_raw):
                    best_punct = self._advance_past_wrappers(buf, idx + 1)
            elif ch.isspace() and clean_len >= NEXT_CHUNK_MIN_CHARS:
                best_space = idx + 1

        if best_punct is not None:
            return best_punct

        for match in _CONJUNCTION_RE.finditer(buf):
            candidate = match.start() + 1
            clean_len = len(sanitize_for_speech(buf[:candidate]))
            if NEXT_CHUNK_MIN_CHARS <= clean_len <= HARD_CHUNK_MAX_CHARS:
                best_conj = candidate
        if best_conj is not None:
            return best_conj

        if best_space is not None:
            return best_space

        # Último recurso: cortar en el último espacio o en exactamente 240 caracteres
        limit = min(len(buf), HARD_CHUNK_MAX_CHARS)
        space_pos = buf.rfind(" ", 1, limit)
        if space_pos > 0:
            return space_pos + 1
        return limit


__all__ = [
    "ChunkPiece",
    "FIRST_CHUNK_MEDIUM_MIN_CHARS",
    "FIRST_CHUNK_STRONG_MIN_CHARS",
    "HARD_CHUNK_MAX_CHARS",
    "LOOKAHEAD_CHARS",
    "LOOKBACK_MIN_CHARS",
    "NEXT_CHUNK_COMMA_MAX_CHARS",
    "NEXT_CHUNK_MIN_CHARS",
    "NEXT_CHUNK_SEMICOLON_MIN_CHARS",
    "NEXT_CHUNK_SOFT_MAX_CHARS",
    "PROTECTED_ABBREVIATIONS",
    "STYLE_PREFIX_MAX_HOLD_CHARS",
    "SpanishClauseChunker",
    "sanitize_for_speech",
]
