"""Paquete de memoria persistente multicapa (SQLite WAL + FTS5 + sqlite-vec + MiniLM CPU)."""

from __future__ import annotations

from milixita.memory.budget_guard import (
    BLOCK1_SHARE,
    BLOCK2_SHARE,
    BLOCK3_SHARE,
    BLOCK4_SHARE,
    CONSOLIDATION_TRIGGER_RATIO,
    ContextBudgetGuard,
    ConversationTurn,
    DEFAULT_N_CTX,
    EMERGENCY_PRUNE_RATIO,
    INPUT_BUDGET_FRACTION,
    PromptBundle,
)
from milixita.memory.consolidator import (
    ConsolidationJob,
    ConsolidationPayload,
    ConsolidationResult,
    ExtractedFactOp,
    MemoryConsolidator,
    build_consolidation_prompt,
    heuristic_consolidate,
    parse_consolidation_json,
)
from milixita.memory.crud import (
    DEFAULT_OBSOLESCENCE_SIMILARITY,
    MemoryRepository,
    SessionRecord,
    TurnRecord,
    UpsertFactResult,
    VoiceProfileRecord,
)
from milixita.memory.db import (
    DatabaseManager,
    SCHEMA_PATH,
    configure_async_connection,
    configure_sync_connection,
)
from milixita.memory.embeddings import (
    DEFAULT_MINILM_MODEL_ID,
    DeterministicHashEmbedder,
    EMBEDDING_DIM,
    Embedder,
    MiniLMEmbedder,
    deserialize_f32,
    serialize_f32,
)
from milixita.memory.retriever import (
    CATEGORY_DECAY_PARAMS,
    HybridRetriever,
    ScoredFactCandidate,
    compute_final_fact_score,
    compute_rrf_norm,
    compute_temporal_decay,
)
from milixita.memory.service import DEFAULT_SYSTEM_PROMPT_ES, SQLiteMemoryService
from milixita.memory.spanish_text import (
    SPANISH_STOPWORDS,
    build_fts5_query,
    estimate_tokens_es,
    normalize_spanish,
)


__all__ = [
    "BLOCK1_SHARE",
    "BLOCK2_SHARE",
    "BLOCK3_SHARE",
    "BLOCK4_SHARE",
    "CATEGORY_DECAY_PARAMS",
    "CONSOLIDATION_TRIGGER_RATIO",
    "ConsolidationJob",
    "ConsolidationPayload",
    "ConsolidationResult",
    "ContextBudgetGuard",
    "ConversationTurn",
    "DEFAULT_MINILM_MODEL_ID",
    "DEFAULT_N_CTX",
    "DEFAULT_OBSOLESCENCE_SIMILARITY",
    "DEFAULT_SYSTEM_PROMPT_ES",
    "DatabaseManager",
    "DeterministicHashEmbedder",
    "EMBEDDING_DIM",
    "EMERGENCY_PRUNE_RATIO",
    "Embedder",
    "ExtractedFactOp",
    "HybridRetriever",
    "INPUT_BUDGET_FRACTION",
    "MemoryConsolidator",
    "MemoryRepository",
    "MiniLMEmbedder",
    "PromptBundle",
    "SCHEMA_PATH",
    "SPANISH_STOPWORDS",
    "SQLiteMemoryService",
    "ScoredFactCandidate",
    "SessionRecord",
    "TurnRecord",
    "UpsertFactResult",
    "VoiceProfileRecord",
    "build_consolidation_prompt",
    "build_fts5_query",
    "compute_final_fact_score",
    "compute_rrf_norm",
    "compute_temporal_decay",
    "configure_async_connection",
    "configure_sync_connection",
    "deserialize_f32",
    "estimate_tokens_es",
    "heuristic_consolidate",
    "normalize_spanish",
    "parse_consolidation_json",
    "serialize_f32",
]
