"""Estados deterministas, disparadores de barge-in y contexto de epoch de la FSM."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from milixita.server.ws_protocol import (
    ControlEnvelope,
    FsmStateChangedPayload,
    VocalStyleId,
    VoiceState,
    make_envelope,
)


class BargeInTrigger(StrEnum):
    """Origen de una interrupción / aborto en la máquina de estados."""

    VOICE = "voice"
    UI_STOP = "ui_stop"
    MUTE = "mute"
    HOTKEY = "hotkey"
    ERROR = "error"


def normalize_barge_in_trigger(raw: BargeInTrigger | str) -> BargeInTrigger:
    """Normaliza cadenas externas de protocolo a `BargeInTrigger`."""
    if isinstance(raw, BargeInTrigger):
        return raw
    key = str(raw).strip().lower()
    aliases = {
        "voice": BargeInTrigger.VOICE,
        "local_vad": BargeInTrigger.VOICE,
        "vad": BargeInTrigger.VOICE,
        "ui_stop": BargeInTrigger.UI_STOP,
        "user_stop": BargeInTrigger.UI_STOP,
        "stop": BargeInTrigger.UI_STOP,
        "mute": BargeInTrigger.MUTE,
        "hotkey": BargeInTrigger.HOTKEY,
        "error": BargeInTrigger.ERROR,
    }
    if key in aliases:
        return aliases[key]
    raise ValueError(f"BargeInTrigger desconocido: {raw!r}")


@dataclass(frozen=True, slots=True)
class EpochContext:
    """Instantánea inmutable del contexto `(turn_id, epoch)` y estilo activo."""

    turn_id: int = 0
    epoch: int = 0
    vocal_style: VocalStyleId = VocalStyleId.NORMAL
    previous_style: VocalStyleId = VocalStyleId.NORMAL
    state_entered_at_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class FSMTransitionEvent:
    """Evento emitido en cada transición válida de `VoiceStateMachine`."""

    from_state: VoiceState
    to_state: VoiceState
    reason: str
    transition_ms: float
    turn_id: int
    epoch: int
    trigger: BargeInTrigger | None = None

    def to_payload(self) -> FsmStateChangedPayload:
        """Convierte la transición al DTO Pydantic `FsmStateChangedPayload`."""
        return FsmStateChangedPayload(
            from_state=self.from_state,
            to_state=self.to_state,
            reason=self.reason,
            transition_ms=max(0.0, self.transition_ms),
        )

    def to_envelope(self) -> ControlEnvelope:
        """Construye la trama JSON tipada `fsm.state_changed` v1."""
        return make_envelope(
            "fsm.state_changed",
            self.to_payload(),
            epoch=self.epoch,
            turn_id=self.turn_id,
        )


class InvalidTransitionError(RuntimeError):
    """Error al intentar una transición prohibida por `ARCHITECTURE.md` §1.2."""


__all__ = [
    "BargeInTrigger",
    "EpochContext",
    "FSMTransitionEvent",
    "InvalidTransitionError",
    "VocalStyleId",
    "VoiceState",
    "normalize_barge_in_trigger",
]
