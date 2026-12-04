"""Servicio unificado de memoria persistente (`MemoryService`) sobre SQLite + FTS5 + vec."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from milixita.memory.budget_guard import (
    ContextBudgetGuard,
    ConversationTurn,
    DEFAULT_N_CTX,
    PromptBundle,
)
from milixita.memory.consolidator import (
    ConsolidationJob,
    ConsolidationResult,
    LLMExtractCallback,
    MemoryConsolidator,
)
from milixita.memory.crud import (
    MemoryRepository,
    SessionRecord,
    TurnRecord,
    UpsertFactResult,
    VoiceProfileRecord,
)
from milixita.memory.db import DatabaseManager
from milixita.memory.embeddings import Embedder, MiniLMEmbedder
from milixita.memory.retriever import HybridRetriever
from milixita.server.ws_protocol import (
    FactCategory,
    MemoryFactDTO,
    MemoryListResultPayload,
    MemoryQueryPayload,
    SummaryDTO,
)


DEFAULT_SYSTEM_PROMPT_ES: str = (
    "Eres Milixita, una asistente personal conversacional por voz en español puro. "
    "Responde de forma natural, clara, cercana y precisa sin inventar hechos."
)


class SQLiteMemoryService:
    """Implementación completa de `MemoryService` sobre SQLite WAL, FTS5 y `sqlite-vec`."""

    def __init__(
        self,
        db: DatabaseManager | Path | str,
        *,
        embedder: Embedder | None = None,
        system_prompt_base: str = DEFAULT_SYSTEM_PROMPT_ES,
        n_ctx: int = DEFAULT_N_CTX,
        llm_extractor: LLMExtractCallback | None = None,
        voice_priority_gate: Callable[[], Awaitable[None]] | None = None,
        top_k_facts: int = 8,
        top_k_session_finals: int = 2,
    ) -> None:
        self.db = db if isinstance(db, DatabaseManager) else DatabaseManager(db)
        self.embedder: Embedder = embedder or MiniLMEmbedder(local_files_only=True)
        self.system_prompt_base = system_prompt_base
        self.top_k_facts = top_k_facts
        self.top_k_session_finals = top_k_session_finals
        self.voice_priority_gate = voice_priority_gate

        self.retriever = HybridRetriever(self.db, self.embedder)
        self.repository = MemoryRepository(self.db, self.embedder, self.retriever)
        self.budget_guard = ContextBudgetGuard(n_ctx=n_ctx)
        self.consolidator = MemoryConsolidator(
            self.db,
            self.embedder,
            self.repository,
            llm_extractor=llm_extractor,
            protected_recent_turns=self.budget_guard.protected_recent_turns,
        )

        self._pending_ranges: dict[str, tuple[int, int]] = {}
        self._enqueued_sessions: set[str] = set()
        self._job_queue: deque[ConsolidationJob] = deque()
        self._job_wakeup: asyncio.Event | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._stopping = False

    # ------------------------------------------------------------------
    # Ciclo de vida
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Inicializa el esquema SQLite de forma síncrona e idempotente."""
        self.db.initialize()

    async def initialize_async(self) -> None:
        """Inicializa el esquema SQLite de forma asíncrona e idempotente."""
        await asyncio.to_thread(self.db.initialize)

    async def close(self) -> None:
        """Detiene el worker de consolidación y cierra conexiones SQLite."""
        await self.stop_background_worker()
        await self.db.aclose()

    # ------------------------------------------------------------------
    # Contrato `MemoryService` (ARCHITECTURE.md §7.2)
    # ------------------------------------------------------------------

    async def build_prompt_bundle(
        self,
        session_id: str,
        user_text: str,
        vocal_style: str,
        *,
        now_ms: int | None = None,
    ) -> PromptBundle:
        """Recupera memoria multicapa y ensambla `PromptBundle` respetando el prefijo KV."""
        ts_now = now_ms if now_ms is not None else int(time.time() * 1000)

        def _fetch_sync() -> tuple[
            list[MemoryFactDTO],
            SummaryDTO | None,
            list[SummaryDTO],
            list[TurnRecord],
            list[MemoryFactDTO],
        ]:
            permanent = self.retriever.get_permanent_instructions(
                min_confidence=0.80,
                now_ms=ts_now,
            )
            rolling = self.repository.get_active_rolling_summary(session_id)
            finals = self.retriever.search_summaries(
                user_text,
                level="session_final",
                exclude_session_id=session_id,
                limit=self.top_k_session_finals,
            )
            unconsolidated = self.repository.get_unconsolidated_turns(session_id)
            facts = self.retriever.search_facts(
                user_text,
                limit=self.top_k_facts,
                now_ms=ts_now,
                exclude_permanent=True,
            )
            return permanent, rolling, finals, unconsolidated, facts

        permanent, rolling, finals, unconsolidated, facts = await asyncio.to_thread(_fetch_sync)

        conv_turns = [
            ConversationTurn(
                role=t.role,
                content=t.content,
                turn_index=t.turn_index,
                token_count_est=t.token_count_est,
            )
            for t in unconsolidated
        ]

        bundle = self.budget_guard.assemble(
            system_prompt_base=self.system_prompt_base,
            user_text=user_text,
            vocal_style=vocal_style,
            permanent_instructions=permanent,
            rolling_summary=rolling,
            session_final_summaries=finals,
            recent_turns=conv_turns,
            retrieved_facts=facts,
        )

        if bundle.should_trigger_consolidation:
            cutoff = max(0, len(unconsolidated) - self.budget_guard.protected_recent_turns)
            if cutoff >= self.budget_guard.min_older_turns_for_consolidation:
                start_idx = unconsolidated[0].turn_index
                end_idx = unconsolidated[cutoff - 1].turn_index
                self._pending_ranges[session_id] = (start_idx, end_idx)
        else:
            self._pending_ranges.pop(session_id, None)

        return bundle

    async def record_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        turn_id_runtime: int,
        vocal_style: str | None = None,
        *,
        stt_confidence: float | None = None,
        audio_duration_ms: int | None = None,
        now_ms: int | None = None,
    ) -> int:
        """Registra un turno en SQLite (retorna `0` sin persistir si la sesión es incógnito)."""
        return await asyncio.to_thread(
            self.repository.record_turn,
            session_id,
            role,
            content,
            turn_id_runtime,
            vocal_style,
            stt_confidence=stt_confidence,
            audio_duration_ms=audio_duration_ms,
            now_ms=now_ms,
        )

    def enqueue_consolidation_if_needed(self, session_id: str) -> None:
        """Encola consolidación en background sin `await` ni bloqueo del turno de voz."""
        if session_id in self._enqueued_sessions:
            return
        turn_range = self._pending_ranges.pop(session_id, None)
        if turn_range is None:
            return

        session = self.repository.get_session(session_id)
        if session is not None and session.incognito:
            return

        job = ConsolidationJob(
            session_id=session_id,
            start_turn_index=turn_range[0],
            end_turn_index=turn_range[1],
            enqueued_at_ms=int(time.time() * 1000),
        )
        self._enqueued_sessions.add(session_id)
        self._job_queue.append(job)
        if self._job_wakeup is not None:
            self._job_wakeup.set()

    # ------------------------------------------------------------------
    # Worker background de consolidación
    # ------------------------------------------------------------------

    def pending_consolidation_jobs(self) -> int:
        """Cantidad de trabajos de consolidación pendientes en cola."""
        return len(self._job_queue)

    def start_background_worker(self) -> None:
        """Inicia la tarea asíncrona consumidora de trabajos de consolidación."""
        if self._worker_task is not None and not self._worker_task.done():
            return
        self._stopping = False
        self._job_wakeup = asyncio.Event()
        if self._job_queue:
            self._job_wakeup.set()
        self._worker_task = asyncio.create_task(self._worker_loop(), name="memory-consolidator")

    async def stop_background_worker(self) -> None:
        """Detiene limpiamente el worker background de consolidación."""
        self._stopping = True
        if self._job_wakeup is not None:
            self._job_wakeup.set()
        if self._worker_task is not None:
            try:
                await self._worker_task
            finally:
                self._worker_task = None
                self._job_wakeup = None

    async def process_next_consolidation_job(self) -> ConsolidationResult | None:
        """Procesa de inmediato el siguiente trabajo en cola (útil en tests y drenado)."""
        if not self._job_queue:
            return None
        job = self._job_queue.popleft()
        try:
            if self.voice_priority_gate is not None:
                await self.voice_priority_gate()
            return await self.consolidator.consolidate(
                job.session_id,
                start_turn_index=job.start_turn_index,
                end_turn_index=job.end_turn_index,
            )
        finally:
            self._enqueued_sessions.discard(job.session_id)

    async def consolidate_now(
        self,
        session_id: str,
        *,
        include_protected: bool = False,
        now_ms: int | None = None,
    ) -> ConsolidationResult:
        """Ejecuta consolidación explícita para una sesión."""
        return await self.consolidator.consolidate(
            session_id,
            include_protected=include_protected,
            now_ms=now_ms,
        )

    async def _worker_loop(self) -> None:
        assert self._job_wakeup is not None
        while not self._stopping:
            while self._job_queue and not self._stopping:
                await self.process_next_consolidation_job()
            if self._stopping:
                break
            self._job_wakeup.clear()
            if not self._job_queue:
                await self._job_wakeup.wait()

    # ------------------------------------------------------------------
    # API CRUD para UI y gestión de sesiones / perfil vocal
    # ------------------------------------------------------------------

    async def create_session(
        self,
        session_id: str | None = None,
        *,
        active_voice_identity: str = "maple_es_v1",
        active_vocal_style: str = "normal",
        incognito: bool = False,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        now_ms: int | None = None,
    ) -> SessionRecord:
        return await asyncio.to_thread(
            self.repository.create_session,
            session_id,
            active_voice_identity=active_voice_identity,
            active_vocal_style=active_vocal_style,
            incognito=incognito,
            title=title,
            metadata=metadata,
            now_ms=now_ms,
        )

    async def get_session(self, session_id: str) -> SessionRecord | None:
        return await asyncio.to_thread(self.repository.get_session, session_id)

    async def set_incognito(self, session_id: str, incognito: bool) -> None:
        await asyncio.to_thread(self.repository.set_session_incognito, session_id, incognito)

    async def end_session(
        self,
        session_id: str,
        *,
        consolidate_remaining: bool = False,
        summary_status: str = "consolidated",
        now_ms: int | None = None,
    ) -> None:
        if consolidate_remaining:
            await self.consolidator.consolidate(
                session_id,
                include_protected=True,
                now_ms=now_ms,
            )
        await asyncio.to_thread(
            self.repository.end_session,
            session_id,
            summary_status=summary_status,
            now_ms=now_ms,
        )

    async def upsert_fact(
        self,
        fact_key: str,
        category: str | FactCategory,
        content: str,
        *,
        confidence: float = 0.9,
        subject: str = "usuario",
        source_session_id: str | None = None,
        source_turn_id: int | None = None,
        valid_until: int | None = None,
        now_ms: int | None = None,
    ) -> MemoryFactDTO | None:
        return await asyncio.to_thread(
            self.repository.upsert_fact,
            fact_key,
            category,
            content,
            confidence=confidence,
            subject=subject,
            source_session_id=source_session_id,
            source_turn_id=source_turn_id,
            valid_until=valid_until,
            now_ms=now_ms,
        )

    async def upsert_fact_detailed(
        self,
        fact_key: str,
        category: str | FactCategory,
        content: str,
        *,
        confidence: float = 0.9,
        subject: str = "usuario",
        source_session_id: str | None = None,
        source_turn_id: int | None = None,
        valid_until: int | None = None,
        now_ms: int | None = None,
    ) -> UpsertFactResult:
        return await asyncio.to_thread(
            self.repository.upsert_fact_detailed,
            fact_key,
            category,
            content,
            confidence=confidence,
            subject=subject,
            source_session_id=source_session_id,
            source_turn_id=source_turn_id,
            valid_until=valid_until,
            now_ms=now_ms,
        )

    async def correct_fact(
        self,
        fact_id: int,
        new_content: str,
        new_category: str | FactCategory | None = None,
        *,
        confidence: float = 1.0,
        now_ms: int | None = None,
    ) -> MemoryFactDTO:
        return await asyncio.to_thread(
            self.repository.correct_fact,
            fact_id,
            new_content,
            new_category,
            confidence=confidence,
            now_ms=now_ms,
        )

    async def delete_fact(
        self,
        fact_id: int,
        *,
        hard_purge_index: bool = True,
        now_ms: int | None = None,
    ) -> bool:
        return await asyncio.to_thread(
            self.repository.delete_fact,
            fact_id,
            hard_purge_index=hard_purge_index,
            now_ms=now_ms,
        )

    async def forget_topic(
        self,
        topic_query: str,
        *,
        similarity_threshold: float = 0.55,
        limit: int = 25,
        now_ms: int | None = None,
    ) -> list[int]:
        return await asyncio.to_thread(
            self.repository.forget_topic,
            topic_query,
            similarity_threshold=similarity_threshold,
            limit=limit,
            now_ms=now_ms,
        )

    async def query_facts(
        self,
        *,
        query: str | None = None,
        category: str | FactCategory | None = None,
        include_superseded: bool = False,
        include_deleted: bool = False,
        limit: int = 50,
        offset: int = 0,
        now_ms: int | None = None,
    ) -> tuple[list[MemoryFactDTO], int]:
        return await asyncio.to_thread(
            self.repository.query_facts,
            query=query,
            category=category,
            include_superseded=include_superseded,
            include_deleted=include_deleted,
            limit=limit,
            offset=offset,
            now_ms=now_ms,
        )

    async def handle_memory_query(self, payload: MemoryQueryPayload) -> MemoryListResultPayload:
        """Atiende un mensaje `memory.query` de la UI devolviendo `MemoryListResultPayload`."""
        items, total = await self.query_facts(
            query=payload.query,
            category=payload.category,
            include_superseded=payload.include_superseded,
            include_deleted=payload.include_deleted,
            limit=payload.limit,
            offset=payload.offset,
        )
        summaries: list[SummaryDTO] = []
        if payload.query and payload.query.strip():
            summaries = await self.retriever.asearch_summaries(
                payload.query,
                level=None,
                limit=5,
            )
        has_more = (payload.offset + len(items)) < total
        return MemoryListResultPayload(
            request_id=payload.request_id,
            items=items,
            summaries=summaries,
            total=total,
            has_more=has_more,
        )

    async def save_summary(
        self,
        session_id: str,
        level: str,
        start_turn_index: int,
        end_turn_index: int,
        summary_text: str,
        *,
        supersede_previous_rolling: bool = True,
        now_ms: int | None = None,
    ) -> SummaryDTO:
        return await asyncio.to_thread(
            self.repository.save_summary,
            session_id,
            level,
            start_turn_index,
            end_turn_index,
            summary_text,
            supersede_previous_rolling=supersede_previous_rolling,
            now_ms=now_ms,
        )

    async def upsert_voice_profile(
        self,
        *,
        identity_id: str,
        display_name: str,
        anchor_wav_path: str,
        anchor_embedding_blob: bytes,
        default_style: str = "normal",
        current_style: str = "normal",
        style_bank: dict[str, Any] | None = None,
        min_similarity_threshold: float = 0.82,
        language: str = "es",
        now_ms: int | None = None,
    ) -> VoiceProfileRecord:
        return await asyncio.to_thread(
            self.repository.upsert_voice_profile,
            identity_id=identity_id,
            display_name=display_name,
            anchor_wav_path=anchor_wav_path,
            anchor_embedding_blob=anchor_embedding_blob,
            default_style=default_style,
            current_style=current_style,
            style_bank=style_bank,
            min_similarity_threshold=min_similarity_threshold,
            language=language,
            now_ms=now_ms,
        )

    async def get_voice_profile(self, identity_id: str) -> VoiceProfileRecord | None:
        return await asyncio.to_thread(self.repository.get_voice_profile, identity_id)

    async def update_vocal_style(
        self,
        identity_id: str,
        current_style: str,
        *,
        persist_default: bool = False,
        now_ms: int | None = None,
    ) -> bool:
        return await asyncio.to_thread(
            self.repository.update_vocal_style,
            identity_id,
            current_style,
            persist_default=persist_default,
            now_ms=now_ms,
        )


__all__ = [
    "DEFAULT_SYSTEM_PROMPT_ES",
    "SQLiteMemoryService",
]
