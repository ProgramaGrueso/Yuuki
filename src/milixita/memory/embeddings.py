"""Capa de embeddings en CPU (MiniLM-L12-v2 offline y hash determinista para tests)."""

from __future__ import annotations

import hashlib
import threading
import unicodedata
from typing import Any, Protocol, runtime_checkable

import numpy as np

from milixita.memory.spanish_text import SPANISH_STOPWORDS, normalize_spanish


EMBEDDING_DIM: int = 384
DEFAULT_MINILM_MODEL_ID: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@runtime_checkable
class Embedder(Protocol):
    """Protocolo de generación de embeddings densos de 384 dimensiones."""

    dim: int

    def embed_one(self, text: str) -> np.ndarray:
        """Genera un vector L2-normalizado `float32` de forma `(384,)`."""
        ...

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Genera una matriz L2-normalizada `float32` de forma `(N, 384)`."""
        ...


def _l2_normalize_1d(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return arr.astype(np.float32, copy=False)


def _l2_normalize_2d(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / safe_norms).astype(np.float32, copy=False)


def serialize_f32(vec: np.ndarray) -> bytes:
    """Serializa un vector `float32` 1D a bytes little-endian para `sqlite-vec`."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.shape[0] != EMBEDDING_DIM:
        raise ValueError(
            f"Dimensión de embedding inválida: se esperaba {EMBEDDING_DIM}, recibido {arr.shape[0]}"
        )
    return arr.astype("<f4", copy=False).tobytes()


def deserialize_f32(blob: bytes) -> np.ndarray:
    """Deserializa bytes `float32` little-endian a un `np.ndarray` de forma `(384,)`."""
    arr = np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)
    if arr.shape[0] != EMBEDDING_DIM:
        raise ValueError(
            f"Blob de embedding inválido: {arr.shape[0]} floats (esperado {EMBEDDING_DIM})"
        )
    return arr


class MiniLMEmbedder:
    """Embedder CPU offline basado en `paraphrase-multilingual-MiniLM-L12-v2`."""

    dim: int = EMBEDDING_DIM

    def __init__(
        self,
        model_id: str = DEFAULT_MINILM_MODEL_ID,
        *,
        local_files_only: bool = True,
        batch_size: int = 32,
    ) -> None:
        self.model_id = model_id
        self.local_files_only = local_files_only
        self.batch_size = batch_size
        self._lock = threading.Lock()
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(
                    self.model_id,
                    device="cpu",
                    local_files_only=self.local_files_only,
                )
        return self._model

    @property
    def is_loaded(self) -> bool:
        """Indica si el modelo SentenceTransformer ya fue inicializado en RAM."""
        return self._model is not None

    def embed_one(self, text: str) -> np.ndarray:
        """Codifica un texto en español a un vector unitario `float32` `(384,)` en CPU."""
        model = self._ensure_model()
        vec = model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return _l2_normalize_1d(vec)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Codifica un lote de textos en CPU a una matriz unitaria `float32` `(N, 384)`."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        model = self._ensure_model()
        mat = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return _l2_normalize_2d(mat)


def _fold_accents_keep_tilde_n(text: str) -> str:
    """Pliega tildes en vocales preservando la `ñ` para n-gramas estables."""
    out: list[str] = []
    for ch in text:
        if ch == "ñ":
            out.append(ch)
            continue
        decomp = unicodedata.normalize("NFD", ch)
        for part in decomp:
            if unicodedata.category(part) != "Mn":
                out.append(part)
    return unicodedata.normalize("NFC", "".join(out))


class DeterministicHashEmbedder:
    """Embedder determinista 384-d por n-gramas en español para pruebas rápidas sin PyTorch."""

    dim: int = EMBEDDING_DIM

    def _accumulate_feature(self, vec: np.ndarray, feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little", signed=False)
        idx = val % self.dim
        sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
        vec[idx] += np.float32(sign * weight)

    def embed_one(self, text: str) -> np.ndarray:
        """Proyecta un texto en español mediante hash determinista de palabras y n-gramas."""
        vec = np.zeros(self.dim, dtype=np.float32)
        norm = normalize_spanish(text)
        if not norm:
            return vec

        folded = _fold_accents_keep_tilde_n(norm)
        tokens = [t for t in folded.split(" ") if t]
        content_tokens = [t for t in tokens if t not in SPANISH_STOPWORDS] or tokens

        for tok in content_tokens:
            self._accumulate_feature(vec, f"w:{tok}", 2.2)
            padded = f"^{tok}$"
            for n in (3, 4, 5):
                if len(padded) >= n:
                    for i in range(len(padded) - n + 1):
                        self._accumulate_feature(vec, f"c{n}:{padded[i : i + n]}", 0.7)

        for i in range(len(content_tokens) - 1):
            self._accumulate_feature(
                vec,
                f"bg:{content_tokens[i]}_{content_tokens[i + 1]}",
                1.4,
            )

        return _l2_normalize_1d(vec)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Genera matriz `(N, 384)` aplicando `embed_one` de manera determinista."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        rows = [self.embed_one(t) for t in texts]
        return np.vstack(rows).astype(np.float32, copy=False)


__all__ = [
    "DEFAULT_MINILM_MODEL_ID",
    "DeterministicHashEmbedder",
    "EMBEDDING_DIM",
    "Embedder",
    "MiniLMEmbedder",
    "deserialize_f32",
    "serialize_f32",
]
