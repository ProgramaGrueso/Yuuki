"""Máquina de estados determinista de voz (`VoiceStateMachine`) según ARCHITECTURE.md §1.2."""

from __future__ import annotations

import asyncio
import inspect
import threading
import time
from collections.abc import Callable
from typing import Any

from milixita.fsm.states import (
    BargeInTrigger,
    EpochContext,
    FSMTransitionEvent,
    InvalidTransitionError,
    VocalStyleId,
    VoiceState,
    normalize_barge_in_trigger,
)


ALLOWED_TRANSITIONS: dict[VoiceState, frozenset[VoiceState]] = {
    VoiceState.IDLE: frozenset({VoiceState.LISTENING}),
    VoiceState.LISTENING: frozenset({VoiceState.IDLE, VoiceState.TRANSCRIBING}),
    VoiceState.TRANSCRIBING: frozenset({
        VoiceState.IDLE,
        VoiceState.THINKING,
        VoiceState.INTERRUPTED,
    }),
    VoiceState.THINKING: frozenset({
        VoiceState.IDLE,
        VoiceState.SPEAKING,
        VoiceState.INTERRUPTED,
    }),
    VoiceState.SPEAKING: frozenset({VoiceState.IDLE, VoiceState.INTERRUPTED}),
    VoiceState.INTERRUPTED: frozenset({VoiceState.IDLE, VoiceState.LISTENING}),
}

MIN_VALID_SPEECH_MS: int = 250


def _now_ms() -> float:
    return time.monotonic() * 1000.0


class VoiceStateMachine:
    """FSM determinista de voz con `turn_id` y `epoch` monotónicos en $O(1)$."""

    def __init__(
        self,
        *,
        initial_state: VoiceState = VoiceState.IDLE,
        initial_style: VocalStyleId | str = VocalStyleId.NORMAL,
        initial_epoch: int = 0,
        initial_turn_id: int = 0,
        on_state_changed: Callable[[FSMTransitionEvent], Any] | None = None,
    ) -> None:
        resolved_style = VocalStyleId(initial_style)
        self._lock = threading.RLock()
        self._state: VoiceState = initial_state
        self._epoch: int = int(initial_epoch)
        self._turn_id: int = int(initial_turn_id)
        self._vocal_style: VocalStyleId = resolved_style
        self._previous_style: VocalStyleId = resolved_style
        self._state_entered_at_ms: float = _now_ms()
        self._callbacks: list[Callable[[FSMTransitionEvent], Any]] = []
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        if on_state_changed is not None:
            self._callbacks.append(on_state_changed)

    @property
    def state(self) -> VoiceState:
        return self._state

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def turn_id(self) -> int:
        return self._turn_id

    @property
    def vocal_style(self) -> VocalStyleId:
        with self._lock:
            return self._vocal_style

    @property
    def previous_style(self) -> VocalStyleId:
        with self._lock:
            return self._previous_style

    @property
    def context(self) -> EpochContext:
        """Devuelve una instantánea inmutable de `(turn_id, epoch, estilos, timestamp)`."""
        with self._lock:
            return EpochContext(
                turn_id=self._turn_id,
                epoch=self._epoch,
                vocal_style=self._vocal_style,
                previous_style=self._previous_style,
                state_entered_at_ms=self._state_entered_at_ms,
            )

    def is_valid_epoch(self, epoch: int) -> bool:
        """Verifica en $O(1)$ si `epoch` coincide con el epoch activo actual."""
        return epoch == self._epoch

    def can_transition(self, to_state: VoiceState) -> bool:
        """Indica si `self.state -> to_state` existe en la tabla formal de transiciones."""
        with self._lock:
            return to_state in ALLOWED_TRANSITIONS[self._state]

    def subscribe(self, callback: Callable[[FSMTransitionEvent], Any]) -> Callable[[], None]:
        """Registra un callback `fsm.state_changed` y devuelve su función de desuscripción."""
        with self._lock:
            self._callbacks.append(callback)

        def _unsubscribe() -> None:
            with self._lock:
                try:
                    self._callbacks.remove(callback)
                except ValueError:
                    pass

        return _unsubscribe

    def _emit_event(self, event: FSMTransitionEvent) -> None:
        with self._lock:
            callbacks = list(self._callbacks)
        for cb in callbacks:
            result = cb(event)
            if inspect.isawaitable(result):
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    if inspect.iscoroutine(result):
                        result.close()
                    continue
                task = loop.create_task(result)
                self._bg_tasks.add(task)
                task.add_done_callback(self._bg_tasks.discard)

    def bump_epoch(self, reason: str = "reset") -> int:
        """Incrementa `epoch` atómicamente ante abortos manuales, reset o cambio de dispositivo."""
        del reason
        with self._lock:
            self._epoch += 1
            return self._epoch

    def set_vocal_style(self, new_style: VocalStyleId | str) -> tuple[VocalStyleId, VocalStyleId]:
        """Actualiza `vocal_style` guardando `previous_style` para reversión."""
        resolved = VocalStyleId(new_style)
        with self._lock:
            prev = self._vocal_style
            if resolved != prev:
                self._previous_style = prev
                self._vocal_style = resolved
            return (prev, self._vocal_style)

    def transition(
        self,
        to_state: VoiceState,
        *,
        reason: str,
        trigger: BargeInTrigger | str | None = None,
        mic_muted: bool = False,
        speech_ms: int | None = None,
        expected_epoch: int | None = None,
    ) -> FSMTransitionEvent:
        """Ejecuta una transición validada según `ARCHITECTURE.md` §1.2."""
        t0 = time.perf_counter()
        resolved_trigger = normalize_barge_in_trigger(trigger) if trigger is not None else None

        with self._lock:
            from_state = self._state
            if to_state not in ALLOWED_TRANSITIONS[from_state]:
                raise InvalidTransitionError(
                    f"Transición inválida en FSM: {from_state.value} -> {to_state.value} (reason={reason!r})"
                )

            if expected_epoch is not None and expected_epoch != self._epoch:
                raise InvalidTransitionError(
                    f"Epoch obsoleto para transición {from_state.value} -> {to_state.value}: "
                    f"recibido {expected_epoch}, activo {self._epoch}"
                )

            if to_state == VoiceState.LISTENING and mic_muted:
                raise InvalidTransitionError(
                    f"No se permite entrar a LISTENING con mic_muted=True ({from_state.value} -> LISTENING)"
                )

            if (
                from_state == VoiceState.LISTENING
                and to_state == VoiceState.TRANSCRIBING
                and speech_ms is not None
                and speech_ms < MIN_VALID_SPEECH_MS
            ):
                raise InvalidTransitionError(
                    f"Segmento de voz demasiado corto ({speech_ms} ms < {MIN_VALID_SPEECH_MS} ms) "
                    f"para LISTENING -> TRANSCRIBING"
                )

            if to_state == VoiceState.INTERRUPTED:
                self._epoch += 1

            if to_state == VoiceState.LISTENING:
                self._turn_id += 1

            self._state = to_state
            self._state_entered_at_ms = _now_ms()
            turn_id = self._turn_id
            epoch = self._epoch

        transition_ms = (time.perf_counter() - t0) * 1000.0
        event = FSMTransitionEvent(
            from_state=from_state,
            to_state=to_state,
            reason=reason,
            transition_ms=transition_ms,
            turn_id=turn_id,
            epoch=epoch,
            trigger=resolved_trigger,
        )
        self._emit_event(event)
        return event

    # ------------------------------------------------------------------
    # Métodos semánticos correspondientes a la tabla formal §1.2
    # ------------------------------------------------------------------

    def on_speech_start(
        self,
        *,
        mic_muted: bool = False,
        reason: str = "vad_speech_start",
    ) -> FSMTransitionEvent:
        """`IDLE -> LISTENING`: inicia turno nuevo incrementando `turn_id`."""
        return self.transition(
            VoiceState.LISTENING,
            reason=reason,
            mic_muted=mic_muted,
        )

    def on_speech_end(
        self,
        *,
        speech_ms: int,
        reason: str = "vad_speech_end",
    ) -> FSMTransitionEvent:
        """`LISTENING -> TRANSCRIBING` si `speech_ms >= 250`, en caso contrario `LISTENING -> IDLE`."""
        if speech_ms >= MIN_VALID_SPEECH_MS:
            return self.transition(
                VoiceState.TRANSCRIBING,
                reason=reason,
                speech_ms=speech_ms,
            )
        return self.transition(
            VoiceState.IDLE,
            reason=f"{reason}:short_discard",
            speech_ms=speech_ms,
        )

    def on_stt_completed(
        self,
        *,
        text: str,
        is_valid: bool | None = None,
        reason: str = "stt_completed",
    ) -> FSMTransitionEvent:
        """`TRANSCRIBING -> THINKING` si texto español válido, si no `TRANSCRIBING -> IDLE`."""
        valid = bool(text.strip()) if is_valid is None else (bool(is_valid) and bool(text.strip()))
        target = VoiceState.THINKING if valid else VoiceState.IDLE
        final_reason = reason if valid else f"{reason}:empty_or_hallucination"
        return self.transition(target, reason=final_reason)

    def on_first_tts_ready(
        self,
        *,
        epoch: int,
        reason: str = "first_tts_audio_ready",
    ) -> FSMTransitionEvent:
        """`THINKING -> SPEAKING` validando `job.epoch == current_epoch`."""
        return self.transition(
            VoiceState.SPEAKING,
            reason=reason,
            expected_epoch=epoch,
        )

    def on_playback_drained(
        self,
        *,
        epoch: int,
        reason: str = "playback_drained",
    ) -> FSMTransitionEvent:
        """`SPEAKING -> IDLE` tras vaciar cola TTS y reproducción del `epoch` activo."""
        return self.transition(
            VoiceState.IDLE,
            reason=reason,
            expected_epoch=epoch,
        )

    def interrupt(
        self,
        trigger: BargeInTrigger | str,
        *,
        reason: str | None = None,
    ) -> FSMTransitionEvent:
        """`TRANSCRIBING | THINKING | SPEAKING -> INTERRUPTED` con incremento atómico de `epoch`."""
        trig = normalize_barge_in_trigger(trigger)
        return self.transition(
            VoiceState.INTERRUPTED,
            reason=reason or f"barge_in:{trig.value}",
            trigger=trig,
        )

    def complete_interrupt(
        self,
        *,
        trigger: BargeInTrigger | str,
        mic_muted: bool = False,
        preserve_listening: bool = True,
        reason: str = "drain_complete",
    ) -> FSMTransitionEvent:
        """`INTERRUPTED -> LISTENING` si origen=`voice` y `!mic_muted`, si no `-> IDLE`."""
        trig = normalize_barge_in_trigger(trigger)
        if trig == BargeInTrigger.VOICE and preserve_listening and not mic_muted:
            return self.transition(
                VoiceState.LISTENING,
                reason=reason,
                trigger=trig,
                mic_muted=mic_muted,
            )
        return self.transition(
            VoiceState.IDLE,
            reason=reason,
            trigger=trig,
        )


__all__ = [
    "ALLOWED_TRANSITIONS",
    "MIN_VALID_SPEECH_MS",
    "VoiceStateMachine",
]
