"""Pruebas unitarias del códec binario MLX1 y contratos JSON de `/ws/v1/*`."""

from __future__ import annotations

import struct

import pytest

from milixita.server.ws_protocol import (
    AUDIO_HEADER_SIZE,
    AUDIO_HEADER_STRUCT,
    AUDIO_MAGIC,
    AgentTaskDTO,
    AudioFlags,
    AudioFrameError,
    AudioSampleFormat,
    AudioStreamType,
    ControlEnvelope,
    FactCategory,
    FsmStateChangedPayload,
    MemoryFactDTO,
    MemoryListResultPayload,
    PrivacyState,
    SessionHelloAckPayload,
    SummaryDTO,
    VocalStyleId,
    VoiceState,
    make_envelope,
    pack_audio_frame,
    parse_envelope_payload,
    unpack_audio_frame,
)


def test_audio_header_is_exact_24_bytes() -> None:
    assert AUDIO_HEADER_SIZE == 24
    assert AUDIO_HEADER_STRUCT.size == 24
    assert AUDIO_MAGIC == b"MLX1"


def test_roundtrip_mic_pcm_in_512_samples_s16le() -> None:
    pcm = bytes(range(256)) * 4  # 1024 bytes = 512 muestras s16le (32 ms @ 16 kHz)
    frame = pack_audio_frame(
        AudioStreamType.MIC_PCM_IN,
        AudioSampleFormat.PCM_S16LE,
        pcm,
        epoch=7,
        turn_id=19,
        seq=42,
        sample_rate=16000,
        channels=1,
        flags=AudioFlags.LOCAL_VAD_SPEECH | AudioFlags.FIRST_CHUNK,
    )

    assert len(frame) == 24 + 1024 == 1048
    assert frame[:4] == b"MLX1"

    header, payload = unpack_audio_frame(frame)
    assert isinstance(payload, memoryview)
    assert payload.tobytes() == pcm
    assert header.stream_type is AudioStreamType.MIC_PCM_IN
    assert header.sample_format is AudioSampleFormat.PCM_S16LE
    assert header.channels == 1
    assert header.flags == (AudioFlags.LOCAL_VAD_SPEECH | AudioFlags.FIRST_CHUNK)
    assert header.epoch == 7
    assert header.turn_id == 19
    assert header.seq == 42
    assert header.sample_rate == 16000


def test_roundtrip_tts_pcm_out_960_samples_s16le() -> None:
    pcm = b"\x01\x02" * 960  # 1920 bytes = 960 muestras s16le (40 ms @ 24 kHz)
    frame = pack_audio_frame(
        AudioStreamType.TTS_PCM_OUT,
        AudioSampleFormat.PCM_S16LE,
        pcm,
        epoch=12,
        turn_id=3,
        seq=105,
        sample_rate=24000,
        flags=AudioFlags.END_OF_STREAM,
    )

    assert len(frame) == 24 + 1920 == 1944
    header, payload = unpack_audio_frame(frame)
    assert payload.tobytes() == pcm
    assert header.stream_type is AudioStreamType.TTS_PCM_OUT
    assert header.sample_format is AudioSampleFormat.PCM_S16LE
    assert header.flags is AudioFlags.END_OF_STREAM
    assert header.epoch == 12
    assert header.turn_id == 3
    assert header.seq == 105
    assert header.sample_rate == 24000


def test_roundtrip_earcon_f32le() -> None:
    pcm = struct.pack("<4f", 0.0, 0.25, -0.25, 0.5)
    frame = pack_audio_frame(
        AudioStreamType.EARCON_OUT,
        AudioSampleFormat.PCM_F32LE,
        pcm,
        epoch=1,
        turn_id=0,
        seq=0,
        sample_rate=24000,
    )
    header, payload = unpack_audio_frame(frame)
    assert header.stream_type is AudioStreamType.EARCON_OUT
    assert header.sample_format is AudioSampleFormat.PCM_F32LE
    assert payload.tobytes() == pcm


@pytest.mark.parametrize(
    "bad_data",
    [
        b"",
        b"MLX1",
        b"MLX1" + b"\x00" * 19,  # 23 bytes truncado
    ],
)
def test_unpack_rejects_truncated_frame(bad_data: bytes) -> None:
    with pytest.raises(AudioFrameError, match="truncada"):
        unpack_audio_frame(bad_data)


def test_unpack_rejects_invalid_magic() -> None:
    bad_frame = AUDIO_HEADER_STRUCT.pack(
        b"BAD1",
        int(AudioStreamType.MIC_PCM_IN),
        int(AudioSampleFormat.PCM_S16LE),
        1,
        0,
        1,
        1,
        0,
        16000,
    ) + b"\x00\x00"
    with pytest.raises(AudioFrameError, match="Magic"):
        unpack_audio_frame(bad_frame)


def test_pack_and_unpack_reject_misaligned_pcm_payload() -> None:
    with pytest.raises(AudioFrameError, match="desalineado"):
        pack_audio_frame(
            AudioStreamType.MIC_PCM_IN,
            AudioSampleFormat.PCM_S16LE,
            b"\x01\x02\x03",  # impar para s16le
            sample_rate=16000,
        )

    with pytest.raises(AudioFrameError, match="desalineado"):
        pack_audio_frame(
            AudioStreamType.TTS_PCM_OUT,
            AudioSampleFormat.PCM_F32LE,
            b"\x01\x02\x03\x04\x05\x06",  # no múltiplo de 4 para f32le
            sample_rate=24000,
        )

    raw_unaligned = AUDIO_HEADER_STRUCT.pack(
        b"MLX1",
        int(AudioStreamType.MIC_PCM_IN),
        int(AudioSampleFormat.PCM_S16LE),
        1,
        0,
        0,
        0,
        0,
        16000,
    ) + b"\x01\x02\x03"
    with pytest.raises(AudioFrameError, match="desalineado"):
        unpack_audio_frame(raw_unaligned)


def test_rejects_non_mono_or_invalid_enums() -> None:
    with pytest.raises(AudioFrameError, match="mono"):
        pack_audio_frame(
            AudioStreamType.MIC_PCM_IN,
            AudioSampleFormat.PCM_S16LE,
            b"\x00\x00",
            channels=2,
        )

    bad_channels = AUDIO_HEADER_STRUCT.pack(
        b"MLX1",
        int(AudioStreamType.MIC_PCM_IN),
        int(AudioSampleFormat.PCM_S16LE),
        2,
        0,
        0,
        0,
        0,
        16000,
    )
    with pytest.raises(AudioFrameError, match="channels"):
        unpack_audio_frame(bad_channels)

    bad_stream = AUDIO_HEADER_STRUCT.pack(
        b"MLX1",
        0x7F,
        int(AudioSampleFormat.PCM_S16LE),
        1,
        0,
        0,
        0,
        0,
        16000,
    )
    with pytest.raises(AudioFrameError, match="stream_type"):
        unpack_audio_frame(bad_stream)


def test_all_10_vocal_styles_and_voice_states_exact() -> None:
    expected_styles = [
        "normal",
        "calida_cercana",
        "sensual",
        "susurro",
        "seria",
        "profesional",
        "alegre",
        "tranquila",
        "preocupacion",
        "explicativa_didactica",
    ]
    assert len(VocalStyleId) == 10
    assert [s.value for s in VocalStyleId] == expected_styles

    expected_states = [
        "IDLE",
        "LISTENING",
        "TRANSCRIBING",
        "THINKING",
        "SPEAKING",
        "INTERRUPTED",
    ]
    assert [s.value for s in VoiceState] == expected_states


def test_control_envelope_and_dtos_roundtrip() -> None:
    fact = MemoryFactDTO(
        id=1,
        fact_key="usuario.nombre",
        category=FactCategory.IDENTIDAD,
        subject="usuario",
        content="Se llama Juan.",
        confidence=0.98,
        valid_from=1796399000,
        created_at=1796399000,
        updated_at=1796399000,
        score=0.91,
    )
    summary = SummaryDTO(
        id=10,
        session_id="sess-1",
        level="rolling_window",
        start_turn_index=0,
        end_turn_index=5,
        summary_text="Conversación inicial sobre arquitectura.",
        token_count_est=42,
        created_at=1796399005,
    )
    list_payload = MemoryListResultPayload(
        request_id="req-1",
        items=[fact],
        summaries=[summary],
        total=1,
        has_more=False,
    )
    env = make_envelope("memory.list_result", list_payload, epoch=4, turn_id=12)
    assert isinstance(env, ControlEnvelope)
    assert env.v == 1
    assert env.epoch == 4
    assert env.turn_id == 12
    assert env.msg_id
    assert env.ts_ms > 0

    raw_json = env.model_dump_json()
    restored = ControlEnvelope.model_validate_json(raw_json)
    parsed_payload = parse_envelope_payload(restored)
    assert isinstance(parsed_payload, MemoryListResultPayload)
    assert parsed_payload.items[0].content == "Se llama Juan."

    ack = make_envelope(
        "session.hello_ack",
        SessionHelloAckPayload(
            session_id="sess-1",
            audio_mode="ui_owns",
            voice_identity="maple_es_v1",
            vocal_style=VocalStyleId.SUSURRO,
            fsm_state=VoiceState.IDLE,
            privacy=PrivacyState(headset_profile=True, aec_node_active=True),
            vram_profile="completo",
        ),
    )
    parsed_ack = parse_envelope_payload(ack)
    assert isinstance(parsed_ack, SessionHelloAckPayload)
    assert parsed_ack.vocal_style is VocalStyleId.SUSURRO

    fsm_env = make_envelope(
        "fsm.state_changed",
        FsmStateChangedPayload(
            from_state=VoiceState.SPEAKING,
            to_state=VoiceState.INTERRUPTED,
            reason="barge_in",
            transition_ms=4.2,
        ),
        epoch=5,
        turn_id=13,
    )
    assert isinstance(parse_envelope_payload(fsm_env), FsmStateChangedPayload)

    task_env = make_envelope(
        "agent.task_update",
        AgentTaskDTO(
            task_id="task-01",
            agent_role="researcher",
            title="Investigar PipeWire",
            status="running",
            progress_pct=50,
            step_es="Analizando nodos activos",
            created_at_ms=1000,
            updated_at_ms=2000,
        ),
    )
    assert isinstance(parse_envelope_payload(task_env), AgentTaskDTO)
