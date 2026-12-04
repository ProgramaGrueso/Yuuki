"""Pruebas unitarias de FSM, epoch, ring buffer 5 ms fade, EchoLeakageGuard y Silero VAD CPU."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pytest

from milixita.audio.capture_local import (
    AudioDeviceUnavailableError,
    LocalAudioBridge,
    LocalAudioDeviceConfig,
)
from milixita.audio.ring_buffer import EpochAudioRingBuffer, pcm16_rms_and_peak_db
from milixita.audio.types import AudioFrame, VADEventType
from milixita.audio.vad import (
    EchoLeakageGuard,
    EchoTailHoldoff,
    FakeVADModel,
    SileroVADWrapper,
    VAD_FRAME_SAMPLES,
    VAD_SAMPLE_RATE,
    VoiceActivityPipeline,
)
from milixita.fsm.machine import ALLOWED_TRANSITIONS, VoiceStateMachine
from milixita.fsm.states import BargeInTrigger, EpochContext, InvalidTransitionError
from milixita.server.ws_protocol import VocalStyleId, VoiceState


def _make_pcm_const(num_samples: int, amplitude: int) -> bytes:
    arr = np.full(num_samples, amplitude, dtype="<i2")
    return arr.tobytes()


def _make_pcm_sine(num_samples: int, amp_float: float, *, freq_hz: float = 220.0, sr: int = 16000) -> bytes:
    t = np.arange(num_samples, dtype=np.float64) / float(sr)
    wave = np.clip(amp_float * np.sin(2.0 * math.pi * freq_hz * t), -0.99, 0.99)
    return np.rint(wave * 32767.0).astype("<i2").tobytes()


def _make_mic_frame(
    pcm: bytes | None = None,
    *,
    amp_float: float = 0.0,
    seq: int = 0,
    turn_id: int = 0,
    epoch: int = 0,
) -> AudioFrame:
    if pcm is None:
        pcm = (
            b"\x00" * (VAD_FRAME_SAMPLES * 2)
            if amp_float == 0.0
            else _make_pcm_sine(VAD_FRAME_SAMPLES, amp_float, sr=VAD_SAMPLE_RATE)
        )
    return AudioFrame(
        pcm_s16le=pcm,
        sample_rate=VAD_SAMPLE_RATE,
        turn_id=turn_id,
        epoch=epoch,
        seq=seq,
    )


# ---------------------------------------------------------------------------
# 1. FSM: todas las transiciones válidas/inválidas, epoch y turn_id atómicos
# ---------------------------------------------------------------------------


def test_fsm_allowed_and_forbidden_transitions() -> None:
    all_states = list(VoiceState)
    for src in all_states:
        allowed = ALLOWED_TRANSITIONS[src]
        for dst in all_states:
            fsm = VoiceStateMachine(initial_state=src)
            if dst in allowed:
                ev = fsm.transition(dst, reason=f"test_{src.value}_{dst.value}")
                assert ev.from_state == src
                assert ev.to_state == dst
                assert fsm.state == dst
            else:
                with pytest.raises(InvalidTransitionError):
                    fsm.transition(dst, reason=f"forbidden_{src.value}_{dst.value}")
                assert fsm.state == src


def test_fsm_epoch_and_turn_id_monotonic_and_callbacks() -> None:
    events = []
    fsm = VoiceStateMachine()
    unsub = fsm.subscribe(events.append)

    assert fsm.state == VoiceState.IDLE
    assert fsm.epoch == 0
    assert fsm.turn_id == 0
    assert fsm.is_valid_epoch(0)
    assert not fsm.is_valid_epoch(1)

    # Guardas: no entrar en LISTENING con mic_muted
    with pytest.raises(InvalidTransitionError):
        fsm.on_speech_start(mic_muted=True)
    assert fsm.state == VoiceState.IDLE
    assert fsm.turn_id == 0

    # Turno 1: IDLE -> LISTENING (turn_id += 1)
    ev1 = fsm.on_speech_start()
    assert ev1.turn_id == 1
    assert ev1.epoch == 0
    assert fsm.turn_id == 1

    # Segmento corto (< 250 ms) regresa a IDLE sin TRANSCRIBING
    with pytest.raises(InvalidTransitionError):
        fsm.transition(VoiceState.TRANSCRIBING, reason="too_short", speech_ms=192)
    ev_short = fsm.on_speech_end(speech_ms=192)
    assert ev_short.to_state == VoiceState.IDLE
    assert fsm.epoch == 0

    # Turno 2: IDLE -> LISTENING (turn_id=2) -> TRANSCRIBING -> THINKING -> SPEAKING
    fsm.on_speech_start()
    assert fsm.turn_id == 2
    fsm.on_speech_end(speech_ms=480)
    assert fsm.state == VoiceState.TRANSCRIBING
    fsm.on_stt_completed(text="Hola Milixita")
    assert fsm.state == VoiceState.THINKING

    # Epoch obsoleto rechazado en on_first_tts_ready
    with pytest.raises(InvalidTransitionError):
        fsm.on_first_tts_ready(epoch=999)

    fsm.on_first_tts_ready(epoch=0)
    assert fsm.state == VoiceState.SPEAKING

    # Barge-in por voz: SPEAKING -> INTERRUPTED (epoch += 1) -> LISTENING (turn_id += 1)
    ev_int = fsm.interrupt(BargeInTrigger.VOICE)
    assert ev_int.to_state == VoiceState.INTERRUPTED
    assert fsm.epoch == 1
    assert not fsm.is_valid_epoch(0)
    assert fsm.is_valid_epoch(1)

    ev_cont = fsm.complete_interrupt(trigger=BargeInTrigger.VOICE, preserve_listening=True)
    assert ev_cont.to_state == VoiceState.LISTENING
    assert fsm.turn_id == 3
    assert fsm.epoch == 1

    ctx = fsm.context
    assert isinstance(ctx, EpochContext)
    assert ctx.turn_id == 3
    assert ctx.epoch == 1
    assert ctx.vocal_style == VocalStyleId.NORMAL

    # Verificar envelope compatible con /ws/v1/control
    env = ev_int.to_envelope()
    assert env.type == "fsm.state_changed"
    assert env.epoch == 1
    assert env.payload["to_state"] == "INTERRUPTED"

    assert len(events) == 8
    unsub()
    fsm.on_speech_end(speech_ms=100)
    assert len(events) == 8


def test_fsm_interrupt_to_idle_on_non_voice_or_mute() -> None:
    for trig in (BargeInTrigger.UI_STOP, BargeInTrigger.MUTE, BargeInTrigger.HOTKEY, BargeInTrigger.ERROR):
        fsm = VoiceStateMachine(initial_state=VoiceState.THINKING, initial_epoch=2, initial_turn_id=5)
        fsm.interrupt(trig)
        assert fsm.epoch == 3
        ev = fsm.complete_interrupt(trigger=trig, preserve_listening=True)
        assert ev.to_state == VoiceState.IDLE
        assert fsm.turn_id == 5

    # Incluso con trigger VOICE, si mic_muted=True debe ir a IDLE
    fsm = VoiceStateMachine(initial_state=VoiceState.SPEAKING, initial_epoch=1, initial_turn_id=2)
    fsm.interrupt(BargeInTrigger.VOICE)
    ev = fsm.complete_interrupt(trigger=BargeInTrigger.VOICE, mic_muted=True, preserve_listening=True)
    assert ev.to_state == VoiceState.IDLE


# ---------------------------------------------------------------------------
# 2. EpochAudioRingBuffer: descarte O(1), capacidad 400 ms, fade-out 5 ms
# ---------------------------------------------------------------------------


def test_ring_buffer_epoch_discard_capacity_and_fade_5ms() -> None:
    buf = EpochAudioRingBuffer(sample_rate=24000, max_buffer_ms=400, fade_ms=5, initial_epoch=1)
    assert buf.capacity_samples == 9600
    assert buf.fade_samples == 120

    # Silencio cuando está vacío
    empty_out = buf.read_frame(240)
    assert len(empty_out) == 480
    assert np.all(np.frombuffer(empty_out, dtype="<i2") == 0)

    # Descarte O(1) de época obsoleta o futura
    stale_pcm = _make_pcm_const(960, 12000)
    assert buf.write(stale_pcm, epoch=0) is False
    assert buf.write(stale_pcm, epoch=2) is False
    assert buf.buffered_samples == 0

    # Escritura válida y tope de capacidad 400 ms
    big_pcm = _make_pcm_const(12000, 10000)  # 500 ms > 400 ms
    assert buf.write(big_pcm, epoch=1) is True
    assert buf.buffered_samples == 9600
    assert buf.buffered_ms == 400

    # Interrupción atómica con fade-out lineal de 5 ms (120 muestras @ 24 kHz)
    elapsed_ms = buf.interrupt(new_epoch=2, fade_out=True)
    assert elapsed_ms < 1.0
    assert buf.active_epoch == 2
    assert buf.buffered_samples == 0
    assert buf.fade_pending_samples == 120

    # Escritura tardía con epoch=1 descartada en O(1)
    t0 = time.perf_counter()
    for _ in range(1000):
        assert buf.write(stale_pcm, epoch=1) is False
    assert (time.perf_counter() - t0) < 0.05

    # Lectura posterior: 120 muestras con rampa descendente + 120 muestras de silencio
    out_bytes = buf.read_frame(240)
    samples = np.frombuffer(out_bytes, dtype="<i2")
    assert samples.size == 240
    assert samples[0] == 10000
    assert samples[60] < samples[0]
    assert samples[119] == 0
    assert np.all(samples[120:] == 0)


def test_pcm16_rms_and_peak_db_accuracy() -> None:
    rms0, rms_db0, peak_db0 = pcm16_rms_and_peak_db(b"\x00" * 1024)
    assert rms0 == 0.0
    assert rms_db0 == -120.0
    assert peak_db0 == -120.0

    # Señal constante +/- 16384 (~0.5 de escala completa => -6.02 dBFS)
    half_pcm = _make_pcm_const(512, 16384)
    rms, rms_db, peak_db = pcm16_rms_and_peak_db(half_pcm)
    assert math.isclose(rms, 0.5, rel_tol=1e-3)
    assert math.isclose(rms_db, -6.0206, abs_tol=0.05)
    assert math.isclose(peak_db, -6.0206, abs_tol=0.05)


# ---------------------------------------------------------------------------
# 3. EchoLeakageGuard, EchoTailHoldoff y VoiceActivityPipeline
# ---------------------------------------------------------------------------


def test_echo_leakage_guard_speaker_vs_headset_and_holdoff() -> None:
    # A) speaker_profile: no autodisparo por eco residual cuando TTS suena
    guard_spk = EchoLeakageGuard(headset_profile=False, initial_noise_floor_rms=0.002)
    guard_spk.push_tts_rms(0.40)  # umbral dinámico = 0.40 * 0.15 * 1.8 = 0.108

    for _ in range(12):
        cand, confirmed = guard_spk.evaluate_speaking_barge_in(p_speech=0.90, mic_rms=0.06)
        assert not cand
        assert not confirmed

    # Voz real del usuario moderada (p >= 0.78, mic_rms = 0.18 > 0.108, SNR ~ 9.5 dB < 12 dB): requiere 5 frames
    for idx in range(4):
        cand, confirmed = guard_spk.evaluate_speaking_barge_in(p_speech=0.80, mic_rms=0.18)
        assert cand
        assert not confirmed, f"No debía confirmar en frame {idx + 1}"
    _, confirmed_5 = guard_spk.evaluate_speaking_barge_in(p_speech=0.80, mic_rms=0.18)
    assert confirmed_5

    # Atajo de alta energía (p >= 0.88 y SNR > 12 dB): confirma en 3 frames (96 ms)
    guard_spk.reset_streaks()
    guard_spk.push_tts_rms(0.20)  # baseline = 0.03 => SNR > 12 dB requiere > 0.12
    for idx in range(2):
        _, confirmed = guard_spk.evaluate_speaking_barge_in(p_speech=0.92, mic_rms=0.25)
        assert not confirmed
    _, confirmed_fast = guard_spk.evaluate_speaking_barge_in(p_speech=0.92, mic_rms=0.25)
    assert confirmed_fast

    # B) headset_profile: permite corte suave con p >= 0.58 durante 3 frames
    guard_hs = EchoLeakageGuard(headset_profile=True)
    guard_hs.push_tts_rms(0.50)
    for idx in range(2):
        cand, confirmed = guard_hs.evaluate_speaking_barge_in(p_speech=0.60, mic_rms=0.015)
        assert cand
        assert not confirmed
    _, confirmed_hs = guard_hs.evaluate_speaking_barge_in(p_speech=0.60, mic_rms=0.015)
    assert confirmed_hs

    # C) EchoTailHoldoff: 180 ms = 6 frames de 32 ms
    holdoff = EchoTailHoldoff(holdoff_ms=180.0, frame_ms=32.0)
    assert holdoff.total_frames == 6
    holdoff.activate()
    for _ in range(6):
        assert holdoff.active
        assert holdoff.step() is True
    assert not holdoff.active
    assert holdoff.step() is False


def test_voice_activity_pipeline_preroll_hangover_holdoff_and_max_turn() -> None:
    fake_vad = FakeVADModel(default_prob=0.05)
    pipeline = VoiceActivityPipeline(vad=fake_vad, headset_profile=False)

    # 12 frames de ambiente en IDLE (llenando pre_roll de 10 frames = 320 ms)
    for i in range(12):
        dec, evs = pipeline.process_frame(_make_mic_frame(amp_float=0.002, seq=i))
        assert not evs
        assert not dec.is_speech

    # 3 frames consecutivos p >= 0.50 => speech_start con pre_roll de 10 frames
    fake_vad.push_probs([0.55, 0.62, 0.70])
    start_events = []
    for i in range(3):
        _, evs = pipeline.process_frame(_make_mic_frame(amp_float=0.10, seq=12 + i))
        start_events.extend(evs)

    assert len(start_events) == 1
    assert start_events[0].event_type == VADEventType.SPEECH_START
    assert len(start_events[0].pre_roll_frames) == 10
    assert len(start_events[0].pre_roll_pcm) == 10 * VAD_FRAME_SAMPLES * 2
    assert pipeline.state == VoiceState.LISTENING

    # Duración < 1.5 s: 10 frames más de habla (total ~416 ms) + silencio
    # Hangover debe extenderse a 850 ms (~27 frames): a 18 frames (576 ms) NO debe cerrar todavía!
    fake_vad.push_probs([0.85] * 10 + [0.10] * 26)
    for i in range(10 + 26):
        _, evs = pipeline.process_frame(_make_mic_frame(amp_float=0.05, seq=15 + i))
        assert all(e.event_type == VADEventType.SPEECH_CHUNK for e in evs)
    assert pipeline.state == VoiceState.LISTENING

    # Frame 27 de silencio continuo (27 * 32 = 864 ms >= 850 ms) => SPEECH_END
    fake_vad.push_probs([0.10])
    _, evs_end = pipeline.process_frame(_make_mic_frame(amp_float=0.002, seq=100))
    end_evs = [e for e in evs_end if e.event_type == VADEventType.SPEECH_END]
    assert len(end_evs) == 1
    assert end_evs[0].turn_buffer is not None
    assert end_evs[0].turn_buffer.speech_ms >= 250
    assert pipeline.state == VoiceState.IDLE

    # Duración >= 1.5 s (50 frames = 1600 ms): hangover normal de 550 ms (18 frames)
    fake_vad.push_probs([0.80] * 50 + [0.10] * 18)
    end_long = []
    for i in range(68):
        _, evs = pipeline.process_frame(_make_mic_frame(amp_float=0.10, seq=200 + i))
        end_long.extend(e for e in evs if e.event_type == VADEventType.SPEECH_END)
    assert len(end_long) == 1
    assert end_long[0].turn_buffer is not None
    assert end_long[0].turn_buffer.speech_ms >= 1500

    # Holdoff tras SPEAKING -> IDLE bloquea eco suave durante 6 frames (180 ms)
    pipeline.echo_guard.push_tts_rms(0.40)
    pipeline.set_state(VoiceState.SPEAKING)
    pipeline.set_state(VoiceState.IDLE)
    assert pipeline.echo_guard.holdoff.active
    fake_vad.push_probs([0.65] * 6)
    for i in range(6):
        dec, evs = pipeline.process_frame(_make_mic_frame(amp_float=0.04, seq=300 + i))
        assert evs == []
        assert not dec.is_speech
    assert not pipeline.echo_guard.holdoff.active

    # Tras expirar holdoff, p >= 0.50 durante 3 frames vuelve a disparar normalmente
    fake_vad.push_probs([0.55, 0.55, 0.55])
    evs_after = []
    for i in range(3):
        _, evs = pipeline.process_frame(_make_mic_frame(amp_float=0.05, seq=310 + i))
        evs_after.extend(evs)
    assert any(e.event_type == VADEventType.SPEECH_START for e in evs_after)

    # Límite máximo de turno 30 s (938 frames)
    pipeline.reset()
    fake_vad.set_prob(0.90)
    max_turn_ends = []
    for i in range(950):
        _, evs = pipeline.process_frame(_make_mic_frame(amp_float=0.15, seq=400 + i))
        max_turn_ends.extend(e for e in evs if e.event_type == VADEventType.SPEECH_END)
        if max_turn_ends:
            break
    assert len(max_turn_ends) == 1
    assert max_turn_ends[0].turn_buffer is not None
    assert max_turn_ends[0].turn_buffer.duration_ms >= 30000


# ---------------------------------------------------------------------------
# 4. SileroVADWrapper real en CPU ONNX (0 % GPU) con audio sintético
# ---------------------------------------------------------------------------


def test_silero_vad_real_cpu_onnx_with_synthetic_audio() -> None:
    import torch

    wrapper = SileroVADWrapper()
    assert not wrapper.is_loaded
    assert wrapper.provider == "unloaded"

    # Rechazar tamaños distintos a 512 muestras
    with pytest.raises(ValueError, match="512"):
        wrapper.predict(np.zeros(480, dtype=np.float32))

    # Carga lazy en primera predicción
    silence = np.zeros(VAD_FRAME_SAMPLES, dtype=np.float32)
    prob_silence = wrapper.predict(silence)
    assert wrapper.is_loaded
    assert wrapper.provider == "CPUExecutionProvider"
    assert torch.cuda.is_initialized() is False
    assert 0.0 <= prob_silence < 0.15

    # Audio sintético modulado estilo formantes vocales (512 muestras por frame)
    wrapper.reset_states()
    total_samples = VAD_FRAME_SAMPLES * 12
    t = np.arange(total_samples, dtype=np.float32) / float(VAD_SAMPLE_RATE)
    f0 = 185.0 + 35.0 * np.sin(2.0 * math.pi * 3.5 * t)
    phase = 2.0 * math.pi * np.cumsum(f0) / float(VAD_SAMPLE_RATE)
    env = np.clip(np.sin(2.0 * math.pi * 4.2 * t), 0.1, 1.0)
    synth_speech = (
        0.45 * env * (0.55 * np.sin(phase) + 0.30 * np.sin(2.9 * phase) + 0.15 * np.sin(5.3 * phase))
    ).astype(np.float32)

    probs = [
        wrapper.predict(synth_speech[i * VAD_FRAME_SAMPLES : (i + 1) * VAD_FRAME_SAMPLES])
        for i in range(12)
    ]
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert max(probs) > 0.50
    assert torch.cuda.is_initialized() is False


# ---------------------------------------------------------------------------
# 5. LocalAudioBridge: fallo claro sin dispositivo y puente simulado
# ---------------------------------------------------------------------------


def test_capture_local_bridge_no_device_and_simulated_streams() -> None:
    class _EmptySD:
        @staticmethod
        def query_devices(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("kind") is not None:
                raise RuntimeError("No default audio device")
            return []

    ring = EpochAudioRingBuffer()
    bridge_fail = LocalAudioBridge(ring, sd_module=_EmptySD())
    with pytest.raises(AudioDeviceUnavailableError):
        bridge_fail.start()

    # Simulación de streams 16 kHz / 24 kHz con Fake sounddevice
    captured: list[AudioFrame] = []

    class _FakeStream:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.started = False
            self.closed = False

        def start(self) -> None:
            self.started = True

        def stop(self) -> None:
            self.started = False

        def close(self) -> None:
            self.closed = True

    class _FakeSD:
        def __init__(self) -> None:
            self.in_stream: _FakeStream | None = None
            self.out_stream: _FakeStream | None = None

        def query_devices(self, device: Any = None, kind: str | None = None) -> Any:
            if device is None and kind is None:
                return [
                    {"name": "milixita_aec_source", "max_input_channels": 1, "max_output_channels": 0},
                    {"name": "milixita_aec_sink", "max_input_channels": 0, "max_output_channels": 2},
                ]
            return {"name": "milixita_aec_source", "max_input_channels": 1, "max_output_channels": 2}

        def RawInputStream(self, **kwargs: Any) -> _FakeStream:
            self.in_stream = _FakeStream(**kwargs)
            return self.in_stream

        def RawOutputStream(self, **kwargs: Any) -> _FakeStream:
            self.out_stream = _FakeStream(**kwargs)
            return self.out_stream

    fake_sd = _FakeSD()
    bridge = LocalAudioBridge(
        ring,
        on_mic_frame=captured.append,
        config=LocalAudioDeviceConfig(),
        sd_module=fake_sd,
    )
    bridge.start()
    assert bridge.is_running
    assert fake_sd.in_stream is not None
    assert fake_sd.out_stream is not None
    assert fake_sd.in_stream.kwargs["samplerate"] == 16000
    assert fake_sd.in_stream.kwargs["blocksize"] == 512
    assert fake_sd.out_stream.kwargs["samplerate"] == 24000

    # Simular callback de entrada y salida
    mic_pcm = _make_pcm_const(512, 1234)
    bridge._input_callback(mic_pcm, 512, None, None)
    assert len(captured) == 1
    assert captured[0].pcm_s16le == mic_pcm
    assert captured[0].sample_rate == 16000

    tts_pcm = _make_pcm_const(240, 4321)
    assert ring.write(tts_pcm, epoch=0)
    out_buf = bytearray(240 * 2)
    bridge._output_callback(out_buf, 240, None, None)
    assert bytes(out_buf) == tts_pcm

    bridge.stop()
    assert not bridge.is_running
    assert fake_sd.in_stream.closed
    assert fake_sd.out_stream.closed
