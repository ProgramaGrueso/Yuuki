"""Subpaquete de servidor y protocolo WebSocket de Milixita."""

from typing import Any

from milixita.server.ws_protocol import (
    AUDIO_HEADER_SIZE,
    AUDIO_HEADER_STRUCT,
    AUDIO_MAGIC,
    AgentTaskDTO,
    AudioFlags,
    AudioFrameError,
    AudioFrameHeader,
    AudioSampleFormat,
    AudioStreamType,
    ControlEnvelope,
    FactCategory,
    MemoryFactDTO,
    PrivacyState,
    SummaryDTO,
    VocalStyleId,
    VoiceState,
    make_envelope,
    pack_audio_frame,
    parse_envelope_payload,
    unpack_audio_frame,
)


def __getattr__(name: str) -> Any:
    if name in ("AppRuntime", "create_app"):
        from milixita.server import api

        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AUDIO_HEADER_SIZE",
    "AUDIO_HEADER_STRUCT",
    "AUDIO_MAGIC",
    "AgentTaskDTO",
    "AppRuntime",
    "AudioFlags",
    "AudioFrameError",
    "AudioFrameHeader",
    "AudioSampleFormat",
    "AudioStreamType",
    "ControlEnvelope",
    "FactCategory",
    "MemoryFactDTO",
    "PrivacyState",
    "SummaryDTO",
    "VocalStyleId",
    "VoiceState",
    "create_app",
    "make_envelope",
    "pack_audio_frame",
    "parse_envelope_payload",
    "unpack_audio_frame",
]
