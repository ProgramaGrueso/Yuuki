"""Verificación matemática de identidad vocal (`SpeakerIdentityGate`, coseno L2 2048-d)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from milixita.server.ws_protocol import VocalStyleId
from milixita.tts.styles import resolve_style_id


DEFAULT_MODAL_MIN_SIMILARITY: float = 0.82
DEFAULT_WHISPER_MIN_SIMILARITY: float = 0.74
WHISPER_BLEND_ANCHOR_WEIGHT: float = 0.70
WHISPER_BLEND_STYLE_WEIGHT: float = 0.30


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Normaliza un vector 1D a norma L2 unitaria en `float32`."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    norm = float(np.linalg.norm(arr.astype(np.float64)))
    if norm <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / np.float32(norm)).astype(np.float32, copy=False)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Calcula la similitud coseno L2 en [-1.0, 1.0] entre dos embeddings vocales."""
    a = np.asarray(vec_a, dtype=np.float64).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float64).reshape(-1)
    if a.size == 0 or b.size == 0:
        raise ValueError("Los vectores de embedding no pueden estar vacíos.")
    if a.shape != b.shape:
        raise ValueError(
            f"Dimensiones incompatibles en cosine_similarity: {a.shape} vs {b.shape}"
        )

    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0

    sim = float(np.dot(a, b) / (norm_a * norm_b))
    return max(-1.0, min(1.0, sim))


def blend_whisper_embedding(
    anchor_emb: np.ndarray,
    whisper_emb: np.ndarray,
    *,
    anchor_weight: float = WHISPER_BLEND_ANCHOR_WEIGHT,
    whisper_weight: float = WHISPER_BLEND_STYLE_WEIGHT,
) -> np.ndarray:
    """Mezcla controlada (por defecto 0.70/0.30) para preservar timbre ancla en `susurro`."""
    a = l2_normalize(anchor_emb)
    w = l2_normalize(whisper_emb)
    if a.shape != w.shape:
        raise ValueError(f"Dimensiones incompatibles al mezclar embeddings: {a.shape} vs {w.shape}")
    mixed = (anchor_weight * a.astype(np.float64)) + (whisper_weight * w.astype(np.float64))
    return l2_normalize(mixed.astype(np.float32))


@dataclass(frozen=True, slots=True)
class SpeakerVerificationResult:
    """Resultado del gate de identidad vocal para un candidato de estilo."""

    style_id: VocalStyleId
    similarity: float
    threshold: float
    passed: bool
    used_blend: bool = False
    fallback_to_dsp: bool = False
    effective_embedding: np.ndarray | None = None
    reason: str = ""


class SpeakerIdentityGate:
    """Gate de similitud coseno (`>= 0.82` modales; calibración especial `susurro`)."""

    def __init__(
        self,
        *,
        modal_min_similarity: float = DEFAULT_MODAL_MIN_SIMILARITY,
        whisper_min_similarity: float = DEFAULT_WHISPER_MIN_SIMILARITY,
        whisper_anchor_weight: float = WHISPER_BLEND_ANCHOR_WEIGHT,
        whisper_style_weight: float = WHISPER_BLEND_STYLE_WEIGHT,
    ) -> None:
        self.modal_min_similarity = modal_min_similarity
        self.whisper_min_similarity = whisper_min_similarity
        self.whisper_anchor_weight = whisper_anchor_weight
        self.whisper_style_weight = whisper_style_weight

    def verify_embedding(
        self,
        anchor_emb: np.ndarray,
        candidate_emb: np.ndarray,
        style_id: str | VocalStyleId,
        *,
        native_whisper_verified: bool = True,
    ) -> SpeakerVerificationResult:
        """Evalúa si un embedding candidato preserva la identidad vocal de Maple."""
        resolved = resolve_style_id(style_id)
        anchor_norm = l2_normalize(anchor_emb)
        cand_norm = l2_normalize(candidate_emb)
        raw_sim = cosine_similarity(anchor_norm, cand_norm)

        if resolved is not VocalStyleId.SUSURRO:
            passed = raw_sim >= self.modal_min_similarity
            return SpeakerVerificationResult(
                style_id=resolved,
                similarity=round(raw_sim, 6),
                threshold=self.modal_min_similarity,
                passed=passed,
                used_blend=False,
                fallback_to_dsp=not passed,
                effective_embedding=cand_norm if passed else anchor_norm,
                reason=(
                    "Identidad modal verificada"
                    if passed
                    else f"Similitud {raw_sim:.4f} < {self.modal_min_similarity:.2f}; se mantiene ancla"
                ),
            )

        # Calibración especial para susurro (carece de armónicos F0 periódicos)
        if not native_whisper_verified:
            return SpeakerVerificationResult(
                style_id=resolved,
                similarity=round(raw_sim, 6),
                threshold=self.whisper_min_similarity,
                passed=False,
                used_blend=False,
                fallback_to_dsp=True,
                effective_embedding=anchor_norm,
                reason="Referencia susurro no nativa; usando ancla + post-DSP susurro",
            )

        if raw_sim >= self.whisper_min_similarity:
            blended = blend_whisper_embedding(
                anchor_norm,
                cand_norm,
                anchor_weight=self.whisper_anchor_weight,
                whisper_weight=self.whisper_style_weight,
            )
            blended_sim = cosine_similarity(anchor_norm, blended)
            return SpeakerVerificationResult(
                style_id=resolved,
                similarity=round(blended_sim, 6),
                threshold=self.whisper_min_similarity,
                passed=True,
                used_blend=True,
                fallback_to_dsp=False,
                effective_embedding=blended,
                reason=(
                    f"Susurro nativo calibrado con mezcla {self.whisper_anchor_weight:.2f}/"
                    f"{self.whisper_style_weight:.2f} (raw={raw_sim:.4f}, blend={blended_sim:.4f})"
                ),
            )

        return SpeakerVerificationResult(
            style_id=resolved,
            similarity=round(raw_sim, 6),
            threshold=self.whisper_min_similarity,
            passed=False,
            used_blend=False,
            fallback_to_dsp=True,
            effective_embedding=anchor_norm,
            reason=(
                f"Susurro por debajo del umbral ({raw_sim:.4f} < {self.whisper_min_similarity:.2f}); "
                "fallback a ancla + post-DSP"
            ),
        )


__all__ = [
    "DEFAULT_MODAL_MIN_SIMILARITY",
    "DEFAULT_WHISPER_MIN_SIMILARITY",
    "SpeakerIdentityGate",
    "SpeakerVerificationResult",
    "WHISPER_BLEND_ANCHOR_WEIGHT",
    "WHISPER_BLEND_STYLE_WEIGHT",
    "blend_whisper_embedding",
    "cosine_similarity",
    "l2_normalize",
]
