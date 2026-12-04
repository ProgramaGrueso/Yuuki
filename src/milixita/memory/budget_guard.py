"""ContextBudgetGuard: reparto 12/20/50/18 preservando prefijo KV cache y podas de emergencia."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from milixita.memory.spanish_text import estimate_tokens_es
from milixita.server.ws_protocol import MemoryFactDTO, SummaryDTO


DEFAULT_N_CTX: int = 16384
INPUT_BUDGET_FRACTION: float = 0.85
CONSOLIDATION_TRIGGER_RATIO: float = 0.65
EMERGENCY_PRUNE_RATIO: float = 0.85

BLOCK1_SHARE: float = 0.12
BLOCK2_SHARE: float = 0.20
BLOCK3_SHARE: float = 0.50
BLOCK4_SHARE: float = 0.18

PROTECTED_RECENT_TURNS: int = 4
MIN_TURNS_BEFORE_PROTECTED_FOR_CONSOLIDATION: int = 6


@dataclass(frozen=True, slots=True)
class PromptBundle:
    """Paquete de entrada ensamblado para el LLM conforme a `ARCHITECTURE.md` §7.2."""

    system_prompt: str
    messages: list[dict[str, str]]
    estimated_tokens: int
    budget_ratio: float
    should_trigger_consolidation: bool


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    """Representación ligera de un turno conversacional en memoria de trabajo."""

    role: str
    content: str
    turn_index: int = 0
    token_count_est: int | None = None


def _render_block1_system_prompt(
    system_prompt_base: str,
    permanent_instructions: Sequence[MemoryFactDTO],
    b1_budget: int,
) -> str:
    base = system_prompt_base.strip()
    if not permanent_instructions:
        return base

    selected_lines: list[str] = []
    header = "\n\n[Instrucciones permanentes del usuario]"
    used_tokens = estimate_tokens_es(base) + estimate_tokens_es(header)
    for fact in permanent_instructions:
        line = f"- {fact.content.strip()}"
        line_tokens = estimate_tokens_es(line)
        if used_tokens + line_tokens > b1_budget:
            break
        selected_lines.append(line)
        used_tokens += line_tokens

    if not selected_lines:
        return base
    return f"{base}{header}\n" + "\n".join(selected_lines)


def _render_summaries_block(
    rolling_summary: SummaryDTO | None,
    session_final_summaries: Sequence[SummaryDTO],
) -> str:
    parts: list[str] = []
    if rolling_summary is not None and rolling_summary.summary_text.strip():
        parts.append(f"[Resumen de la sesión actual]\n{rolling_summary.summary_text.strip()}")
    if session_final_summaries:
        lines = [
            f"- (Sesión {s.session_id}): {s.summary_text.strip()}"
            for s in session_final_summaries
            if s.summary_text.strip()
        ]
        if lines:
            parts.append("[Resúmenes de sesiones previas relevantes]\n" + "\n".join(lines))
    return "\n\n".join(parts)


def _render_dynamic_suffix_block(
    facts: Sequence[MemoryFactDTO],
    vocal_style: str,
) -> str:
    parts: list[str] = []
    if facts:
        fact_lines = [f"- [{f.category.value}] {f.content.strip()}" for f in facts]
        parts.append("[Hechos relevantes de memoria]\n" + "\n".join(fact_lines))
    style_clean = (vocal_style or "normal").strip()
    parts.append(
        f"[Directiva temporal de estilo vocal]\n"
        f"Responde en español puro usando el estilo vocal '{style_clean}' "
        f"(puedes iniciar con [[STYLE:{style_clean}]] si corresponde)."
    )
    return "\n\n".join(parts)


class ContextBudgetGuard:
    """Administra presupuesto `N_ctx`, invariante de prefijo KV, consolidación y poda."""

    def __init__(
        self,
        *,
        n_ctx: int = DEFAULT_N_CTX,
        input_fraction: float = INPUT_BUDGET_FRACTION,
        consolidation_ratio: float = CONSOLIDATION_TRIGGER_RATIO,
        emergency_ratio: float = EMERGENCY_PRUNE_RATIO,
        protected_recent_turns: int = PROTECTED_RECENT_TURNS,
        min_older_turns_for_consolidation: int = MIN_TURNS_BEFORE_PROTECTED_FOR_CONSOLIDATION,
    ) -> None:
        if n_ctx <= 0:
            raise ValueError(f"n_ctx debe ser positivo, recibido: {n_ctx}")
        self.n_ctx = n_ctx
        self.input_fraction = input_fraction
        self.budget_in = math.floor(n_ctx * input_fraction)
        self.consolidation_ratio = consolidation_ratio
        self.emergency_ratio = emergency_ratio
        self.protected_recent_turns = protected_recent_turns
        self.min_older_turns_for_consolidation = min_older_turns_for_consolidation

        self.block1_budget = math.floor(self.budget_in * BLOCK1_SHARE)
        self.block2_budget = math.floor(self.budget_in * BLOCK2_SHARE)
        self.block3_budget = math.floor(self.budget_in * BLOCK3_SHARE)
        self.block4_budget = max(
            1,
            self.budget_in - (self.block1_budget + self.block2_budget + self.block3_budget),
        )

    def _build_messages(
        self,
        *,
        system_prompt: str,
        summary_block: str,
        turns: Sequence[ConversationTurn],
        dynamic_suffix: str,
        user_text: str,
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if summary_block:
            messages.append({"role": "system", "content": summary_block})
        for turn in turns:
            messages.append({"role": turn.role, "content": turn.content})
        if dynamic_suffix:
            messages.append({"role": "system", "content": dynamic_suffix})
        messages.append({"role": "user", "content": user_text})
        return messages

    @staticmethod
    def _count_messages_tokens(messages: Sequence[dict[str, str]]) -> int:
        return sum(estimate_tokens_es(msg["content"]) for msg in messages if msg.get("content"))

    def assemble(
        self,
        *,
        system_prompt_base: str,
        user_text: str,
        vocal_style: str = "normal",
        permanent_instructions: Sequence[MemoryFactDTO] = (),
        rolling_summary: SummaryDTO | None = None,
        session_final_summaries: Sequence[SummaryDTO] = (),
        recent_turns: Sequence[ConversationTurn] = (),
        retrieved_facts: Sequence[MemoryFactDTO] = (),
    ) -> PromptBundle:
        """Ensambla el `PromptBundle` preservando Bloque 1 KV estable y últimos 4 turnos."""
        # Bloque 1 (12%): prefijo estable inmutable durante la sesión
        system_prompt = _render_block1_system_prompt(
            system_prompt_base,
            permanent_instructions,
            self.block1_budget,
        )

        # Bloque 2 (20%): rolling_window + hasta 2 session_final dentro de su cuota
        active_rolling = rolling_summary
        selected_finals: list[SummaryDTO] = []
        used_b2 = (
            estimate_tokens_es(active_rolling.summary_text)
            if active_rolling is not None and active_rolling.summary_text.strip()
            else 0
        )
        if active_rolling is not None and used_b2 > self.block2_budget:
            # Si solo el rolling supera el 20%, igualmente lo conservamos hasta poda de emergencia
            pass
        for summary in session_final_summaries[:2]:
            s_tok = estimate_tokens_es(summary.summary_text)
            if used_b2 + s_tok <= self.block2_budget:
                selected_finals.append(summary)
                used_b2 += s_tok

        # Bloque 4 (18%): hechos top-K ordenados por score descendente + directiva vocal + turno actual
        sorted_facts = sorted(
            retrieved_facts,
            key=lambda f: (-(f.score if f.score is not None else f.confidence), f.id),
        )
        selected_facts: list[MemoryFactDTO] = []
        base_b4_text = _render_dynamic_suffix_block((), vocal_style)
        used_b4 = estimate_tokens_es(user_text) + estimate_tokens_es(base_b4_text)
        for fact in sorted_facts:
            line = f"- [{fact.category.value}] {fact.content.strip()}"
            line_tok = estimate_tokens_es(line)
            if used_b4 + line_tok > self.block4_budget:
                continue
            selected_facts.append(fact)
            used_b4 += line_tok

        # Bloque 3 (50%): turnos no consolidados en orden cronológico
        all_turns = list(recent_turns)
        split_idx = max(0, len(all_turns) - self.protected_recent_turns)
        older_turns = all_turns[:split_idx]
        protected_turns = all_turns[split_idx:]

        summary_block = _render_summaries_block(active_rolling, selected_finals)
        dynamic_suffix = _render_dynamic_suffix_block(selected_facts, vocal_style)

        pre_messages = self._build_messages(
            system_prompt=system_prompt,
            summary_block=summary_block,
            turns=all_turns,
            dynamic_suffix=dynamic_suffix,
            user_text=user_text,
        )
        pre_tokens = self._count_messages_tokens(pre_messages)
        pre_ratio = pre_tokens / self.n_ctx

        should_trigger_consolidation = (
            pre_ratio >= self.consolidation_ratio
            and len(older_turns) >= self.min_older_turns_for_consolidation
        )

        # Poda de emergencia en memoria si ratio >= 0.85 (sin borrar SQLite)
        kept_older = list(older_turns)
        kept_finals = list(selected_finals)
        kept_rolling = active_rolling
        kept_facts = list(selected_facts)

        current_messages = pre_messages
        current_tokens = pre_tokens

        if current_tokens / self.n_ctx >= self.emergency_ratio:
            # 1) Eliminar turnos antiguos fuera de los últimos 4 protegidos (más viejos primero)
            while kept_older and (current_tokens / self.n_ctx >= self.emergency_ratio):
                kept_older.pop(0)
                current_messages = self._build_messages(
                    system_prompt=system_prompt,
                    summary_block=_render_summaries_block(kept_rolling, kept_finals),
                    turns=kept_older + protected_turns,
                    dynamic_suffix=dynamic_suffix,
                    user_text=user_text,
                )
                current_tokens = self._count_messages_tokens(current_messages)

            # 2) Recortar resúmenes previos antiguos (session_final luego rolling_window)
            while kept_finals and (current_tokens / self.n_ctx >= self.emergency_ratio):
                kept_finals.pop()
                summary_block = _render_summaries_block(kept_rolling, kept_finals)
                current_messages = self._build_messages(
                    system_prompt=system_prompt,
                    summary_block=summary_block,
                    turns=kept_older + protected_turns,
                    dynamic_suffix=dynamic_suffix,
                    user_text=user_text,
                )
                current_tokens = self._count_messages_tokens(current_messages)

            if kept_rolling is not None and (current_tokens / self.n_ctx >= self.emergency_ratio):
                kept_rolling = None
                summary_block = _render_summaries_block(None, kept_finals)
                current_messages = self._build_messages(
                    system_prompt=system_prompt,
                    summary_block=summary_block,
                    turns=kept_older + protected_turns,
                    dynamic_suffix=dynamic_suffix,
                    user_text=user_text,
                )
                current_tokens = self._count_messages_tokens(current_messages)

            # 3) Limitar hechos recuperados de menor score
            while kept_facts and (current_tokens / self.n_ctx >= self.emergency_ratio):
                kept_facts.pop()
                dynamic_suffix = _render_dynamic_suffix_block(kept_facts, vocal_style)
                current_messages = self._build_messages(
                    system_prompt=system_prompt,
                    summary_block=summary_block,
                    turns=kept_older + protected_turns,
                    dynamic_suffix=dynamic_suffix,
                    user_text=user_text,
                )
                current_tokens = self._count_messages_tokens(current_messages)

        final_ratio = current_tokens / self.n_ctx
        return PromptBundle(
            system_prompt=system_prompt,
            messages=current_messages,
            estimated_tokens=current_tokens,
            budget_ratio=final_ratio,
            should_trigger_consolidation=should_trigger_consolidation,
        )


__all__ = [
    "BLOCK1_SHARE",
    "BLOCK2_SHARE",
    "BLOCK3_SHARE",
    "BLOCK4_SHARE",
    "CONSOLIDATION_TRIGGER_RATIO",
    "ContextBudgetGuard",
    "ConversationTurn",
    "DEFAULT_N_CTX",
    "EMERGENCY_PRUNE_RATIO",
    "INPUT_BUDGET_FRACTION",
    "MIN_TURNS_BEFORE_PROTECTED_FOR_CONSOLIDATION",
    "PROTECTED_RECENT_TURNS",
    "PromptBundle",
]
