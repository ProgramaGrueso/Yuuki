"""Pruebas de presupuesto de latencia de barge-in (< 120 ms) y ciclo completo de turno."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass

import numpy as np
import pytest

from milixita.audio.ring_buffer import EpochAudioRingBuffer
from milixita.audio.types import AudioFrame, AudioTurnBuffer
from milixita.audio.vad import FakeVADModel, VAD_FRAME_SAMPLES, VAD_SAMPLE_RATE, VoiceActivityPipeline
from milixita.fsm.machine import VoiceStateMachine
from milixita.fsm.states import BargeInTrigger, VocalStyleId, VoiceState
from milixita.fsm.turn_controller import (
    PromptBundle,
    StyleDetectionResult,
    TranscriptResult,
    TurnController,
)
from milixita.server.ws_protocol import ControlEnvelope, PrivacySetPayload, PrivacyState


def _pcm_tone_24k(num_samples: int, amp: int = 12000) -> bytes:
    return np.full(num_samples, amp, dtype="<i2").tobytes()


def _pcm_sine_16k(num_samples: int, amp_float: float) -> bytes:
    t = np.arange(num_samples, dtype=np.float64) / float(VAD_SAMPLE_RATE)
    wave = np.clip(amp_float * np.sin(2.0 * math.pi * 220.0 * t), -0.99, 0.99)
    return np.rint(wave * 32767.0).astype("<i2").tobytes()


class _FakeSTT:
    def __init__(self, text: str = "Hola Milixita, ¿cómo estás?") -> None:
        self.text = text
        self.calls: list[tuple[int, int]] = []

    async def transcribe(
        self,
        pcm_16k_f32: np.ndarray,
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
    ) -> TranscriptResult:
        del pcm_16k_f32, cancel_event
        self.calls.append((turn_id, epoch))
        return TranscriptResult(
            text=self.text,
            language="es",
            confidence=0.98,
            no_speech_prob=0.01,
            duration_ms=400,
        )


class _InfiniteSlowLLM:
    """Simula un stream SSE lento e infinito para validar cancelación inmediata."""

    def __init__(self) -> None:
        self.closed = False
        self.tokens_emitted = 0

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
        temperature: float = 0.7,
    ):
        del messages, turn_id, epoch, temperature
        try:
            # Primera cláusula rápida para entrar en SPEAKING
            for tok in ("Claro, ", "te explico ", "con detalle. "):
                self.tokens_emitted += 1
                yield tok
            # Stream infinito lento simulando generación larga
            idx = 0
            while not cancel_event.is_set():
                await asyncio.sleep(0.025)
                self.tokens_emitted += 1
                idx += 1
                yield f"Parte {idx} de la respuesta larga. "
        finally:
            self.closed = True


class _FiniteLLM:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
        temperature: float = 0.7,
    ):
        del messages, turn_id, epoch, temperature
        for tok in self.tokens:
            if cancel_event.is_set():
                break
            await asyncio.sleep(0.002)
            yield tok


class _StreamingFakeTTS:
    def __init__(self, *, chunk_samples: int = 2400, chunk_delay_s: float = 0.01) -> None:
        self.chunk_samples = chunk_samples
        self.chunk_delay_s = chunk_delay_s
        self.first_chunk_emitted = asyncio.Event()
        self.clauses_started: list[tuple[str, str, int]] = []
        self.closed_count = 0

    def preload_voice_identity(self, identity_id: str) -> None:
        del identity_id

    async def synthesize_clause(
        self,
        text_es: str,
        style_id: str,
        turn_id: int,
        epoch: int,
        cancel_event: asyncio.Event,
    ):
        del turn_id
        self.clauses_started.append((text_es, style_id, epoch))
        try:
            for i in range(6):
                if cancel_event.is_set():
                    break
                yield _pcm_tone_24k(self.chunk_samples, amp=10000)
                if i == 0:
                    self.first_chunk_emitted.set()
                await asyncio.sleep(self.chunk_delay_s)
        finally:
            self.closed_count += 1


class _FakeStyleDetector:
    def detect(self, text: str, current_style: str, previous_style: str):
        del current_style, previous_style
        if "susúrrame" in text.lower():
            return StyleDetectionResult(
                new_style=VocalStyleId.SUSURRO,
                confidence=0.95,
                matched_phrase="susúrrame",
                changed=True,
            )
        return None


@dataclass
class _FakeMemory:
    recorded_turns: list[tuple[str, str, str, int, str | None]]
    consolidation_enqueued: list[str]

    def __init__(self) -> None:
        self.recorded_turns = []
        self.consolidation_enqueued = []

    async def build_prompt_bundle(
        self, session_id: str, user_text: str, vocal_style: str
    ) -> PromptBundle:
        del session_id
        return PromptBundle(
            system_prompt="Eres Milixita.",
            messages=[
                {"role": "system", "content": f"Eres Milixita. Estilo={vocal_style}"},
                {"role": "user", "content": user_text},
            ],
            estimated_tokens=120,
            budget_ratio=0.05,
            should_trigger_consolidation=True,
        )

    async def record_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        turn_id_runtime: int,
        vocal_style: str | None,
    ) -> int:
        self.recorded_turns.append((session_id, role, content, turn_id_runtime, vocal_style))
        return len(self.recorded_turns)

    def enqueue_consolidation_if_needed(self, session_id: str) -> None:
        self.consolidation_enqueued.append(session_id)


def _sample_turn_buffer(turn_id: int = 1, epoch: int = 0) -> AudioTurnBuffer:
    pcm = _pcm_sine_16k(VAD_FRAME_SAMPLES * 12, 0.25)
    return AudioTurnBuffer(
        turn_id=turn_id,
        epoch=epoch,
        sample_rate=VAD_SAMPLE_RATE,
        pcm_s16le=pcm,
        duration_ms=384,
        speech_ms=384,
        pre_roll_ms=320,
    )


async def test_barge_in_budget_under_120ms_cancels_infinite_llm_and_tts_with_fade() -> None:
    events: list[ControlEnvelope] = []
    tts_frames: list[AudioFrame] = []

    llm = _InfiniteSlowLLM()
    tts = _StreamingFakeTTS(chunk_samples=2400, chunk_delay_s=0.015)
    memory = _FakeMemory()
    ring = EpochAudioRingBuffer(sample_rate=24000, max_buffer_ms=400, fade_ms=5)

    controller = TurnController(
        stt=_FakeSTT(),
        llm=llm,
        tts=tts,
        memory=memory,
        ring_buffer=ring,
        on_control_event=events.append,
        on_tts_audio=tts_frames.append,
    )

    turn_task = controller.start_turn(_sample_turn_buffer())
    await asyncio.wait_for(tts.first_chunk_emitted.wait(), timeout=1.0)
    # Permitir al menos 1-2 chunks en el ring buffer antes de cortar
    await asyncio.sleep(0.025)

    assert controller.state == VoiceState.SPEAKING
    assert ring.buffered_samples > 0
    assert controller.active_epoch == 0
    tracked_tasks = controller.active_tasks
    assert len(tracked_tasks) >= 3

    elapsed_ms = await controller.trigger_barge_in(BargeInTrigger.VOICE, preserve_listening=True)

    # Cota dura < 120 ms (típicamente < 30 ms)
    assert elapsed_ms < 120.0
    assert elapsed_ms < 30.0

    # Todas las tareas activas deben quedar terminadas/canceladas sin fugas
    for t in tracked_tasks:
        assert t.done()
    assert turn_task.done()
    assert llm.closed

    # Epoch incrementado, turn_id incrementado al entrar a LISTENING
    assert controller.active_epoch == 1
    assert controller.state == VoiceState.LISTENING
    assert controller.active_turn_id == 2

    # Ring buffer vaciado y fade-out lineal de 5 ms (120 muestras) aplicado al leer
    assert ring.buffered_samples == 0
    assert ring.fade_pending_samples == 120
    drained = ring.read_frame(240)
    samples = np.frombuffer(drained, dtype="<i2")
    assert samples[0] == 10000
    assert samples[119] == 0
    assert np.all(samples[120:] == 0)

    # Escrituras tardías de época 0 se descartan en O(1)
    assert controller.write_tts_pcm(_pcm_tone_24k(960), epoch=0) is False
    assert controller.accepts_epoch(0) is False

    # Evento tts.cancel_output emitido correctamente
    cancel_envs = [e for e in events if e.type == "tts.cancel_output"]
    assert len(cancel_envs) == 1
    assert cancel_envs[0].payload["target_epoch"] == 0
    assert cancel_envs[0].payload["target_turn_id"] == 1
    assert cancel_envs[0].payload["reason"] == "barge_in"

    # Transición completa SPEAKING -> INTERRUPTED -> LISTENING registrada
    fsm_pairs = [
        (e.payload["from_state"], e.payload["to_state"])
        for e in events
        if e.type == "fsm.state_changed"
    ]
    assert ("SPEAKING", "INTERRUPTED") in fsm_pairs
    assert ("INTERRUPTED", "LISTENING") in fsm_pairs

    await controller.close()


async def test_barge_in_ui_stop_and_mute_transition_to_idle() -> None:
    for trigger, expected_reason in (
        (BargeInTrigger.UI_STOP, "user_stop"),
        (BargeInTrigger.MUTE, "mute"),
    ):
        events: list[ControlEnvelope] = []
        tts = _StreamingFakeTTS()
        controller = TurnController(
            stt=_FakeSTT(),
            llm=_InfiniteSlowLLM(),
            tts=tts,
            on_control_event=events.append,
        )
        controller.start_turn(_sample_turn_buffer())
        await asyncio.wait_for(tts.first_chunk_emitted.wait(), timeout=1.0)

        elapsed_ms = await controller.trigger_barge_in(trigger, preserve_listening=True)
        assert elapsed_ms < 120.0
        assert controller.state == VoiceState.IDLE
        cancel_envs = [e for e in events if e.type == "tts.cancel_output"]
        assert cancel_envs[-1].payload["reason"] == expected_reason
        await controller.close()


async def test_full_turn_style_tag_extraction_memory_and_privacy() -> None:
    events: list[ControlEnvelope] = []
    tts_frames: list[AudioFrame] = []
    memory = _FakeMemory()
    tts = _StreamingFakeTTS(chunk_samples=960, chunk_delay_s=0.001)
    llm = _FiniteLLM(
        tokens=[
            "[[STYLE:",
            "susurro]] ",
            "Claro, ",
            "te hablo en voz baja.",
        ]
    )

    controller = TurnController(
        stt=_FakeSTT("Háblame normal por ahora."),
        llm=llm,
        tts=tts,
        memory=memory,
        style_detector=_FakeStyleDetector(),
        on_control_event=events.append,
        on_tts_audio=tts_frames.append,
    )

    await controller.run_turn(_sample_turn_buffer())
    assert controller.state == VoiceState.IDLE
    assert controller.fsm.vocal_style == VocalStyleId.SUSURRO

    # La etiqueta [[STYLE:susurro]] NO debe filtrarse ni a UI llm.token ni a TTS ni a SQLite
    emitted_tokens = "".join(
        e.payload["delta"] for e in events if e.type == "llm.token"
    )
    assert "[[STYLE:" not in emitted_tokens
    assert "Claro, te hablo en voz baja." == emitted_tokens
    assert all("[[STYLE:" not in clause for clause, _, _ in tts.clauses_started)
    assert tts.clauses_started[0][1] == "susurro"

    style_events = [e for e in events if e.type == "voice.style_changed"]
    assert len(style_events) == 1
    assert style_events[0].payload["new_style"] == "susurro"
    assert style_events[0].payload["trigger"] == "llm_implicit"

    # Memoria persistida y consolidación encolada sin bloquear siguiente turno
    assert len(memory.recorded_turns) == 2
    assert memory.recorded_turns[0][1] == "user"
    assert memory.recorded_turns[1][1] == "assistant"
    assert "[[STYLE:" not in memory.recorded_turns[1][2]
    assert memory.consolidation_enqueued == ["default-session"]
    assert len(tts_frames) > 0

    # Privacidad: incognito_session=True no persiste en memoria; speaker_muted=True omite TTS
    memory_incog = _FakeMemory()
    tts_frames_incog: list[AudioFrame] = []
    ctrl_priv = TurnController(
        stt=_FakeSTT("No guardes esto"),
        llm=_FiniteLLM(["Entendido, no lo registro."]),
        tts=_StreamingFakeTTS(chunk_samples=960, chunk_delay_s=0.001),
        memory=memory_incog,
        privacy=PrivacyState(incognito_session=True, speaker_muted=True),
        on_tts_audio=tts_frames_incog.append,
    )
    await ctrl_priv.run_turn(_sample_turn_buffer())
    assert ctrl_priv.state == VoiceState.IDLE
    assert memory_incog.recorded_turns == []
    assert memory_incog.consolidation_enqueued == []
    assert tts_frames_incog == []

    # mic_muted=True descarta audio entrante
    await ctrl_priv.update_privacy(PrivacySetPayload(mic_muted=True))
    dec, evs = await ctrl_priv.process_audio_frame(
        AudioFrame(pcm_s16le=b"\x00" * (VAD_FRAME_SAMPLES * 2), sample_rate=VAD_SAMPLE_RATE)
    )
    assert dec is None
    assert evs == []
    await ctrl_priv.close()
    await controller.close()


async def test_live_vad_barge_in_preserves_preroll_and_starts_new_turn() -> None:
    fake_vad = FakeVADModel(default_prob=0.05)
    vad_pipe = VoiceActivityPipeline(vad=fake_vad, headset_profile=True)
    stt = _FakeSTT("Detente ahora")
    tts = _StreamingFakeTTS(chunk_samples=2400, chunk_delay_s=0.015)

    controller = TurnController(
        vad_pipeline=vad_pipe,
        stt=stt,
        llm=_InfiniteSlowLLM(),
        tts=tts,
    )
    controller.start_turn(_sample_turn_buffer())
    await asyncio.wait_for(tts.first_chunk_emitted.wait(), timeout=1.0)
    assert controller.state == VoiceState.SPEAKING

    # En headset_profile, 3 frames >= 0.58 confirman barge-in vía process_audio_frame
    fake_vad.push_probs([0.65, 0.70, 0.75])
    for seq in range(3):
        _, evs = await controller.process_audio_frame(
            AudioFrame(
                pcm_s16le=_pcm_sine_16k(VAD_FRAME_SAMPLES, 0.12),
                sample_rate=VAD_SAMPLE_RATE,
                seq=seq,
            )
        )
    assert controller.state == VoiceState.LISTENING
    assert controller.active_epoch == 1
    assert controller.active_turn_id == 2
    assert len(vad_pipe.pre_roll_snapshot) >= 3

    # Continuar Turno 2 tras barge-in: habla + hangover => STT/LLM/TTS completan en epoch=1
    controller.llm = _FiniteLLM(["Ya me detuve, dime qué necesitas."])
    fake_vad.push_probs([0.85] * 8 + [0.10] * 28)
    for seq in range(3, 3 + 36):
        await controller.process_audio_frame(
            AudioFrame(
                pcm_s16le=_pcm_sine_16k(VAD_FRAME_SAMPLES, 0.12),
                sample_rate=VAD_SAMPLE_RATE,
                seq=seq,
            )
        )
    assert controller.active_tasks
    await asyncio.gather(*controller.active_tasks, return_exceptions=True)
    assert controller.state == VoiceState.IDLE
    assert stt.calls[-1] == (2, 1)
    assert tts.clauses_started[-1][2] == 1
    await controller.close()


async def test_barge_in_during_transcribing_and_thinking_and_natural_intent() -> None:
    events: list[ControlEnvelope] = []

    class _SlowSTT:
        async def transcribe(self, pcm_16k_f32, turn_id, epoch, cancel_event):
            del pcm_16k_f32, turn_id, epoch
            while not cancel_event.is_set():
                await asyncio.sleep(0.02)
            return TranscriptResult(text="", language="es")

    # 1. Barge-in durante TRANSCRIBING
    ctrl_stt = TurnController(stt=_SlowSTT(), on_control_event=events.append)
    ctrl_stt.start_turn(_sample_turn_buffer())
    await asyncio.sleep(0.01)
    assert ctrl_stt.state == VoiceState.TRANSCRIBING
    ms_stt = await ctrl_stt.trigger_barge_in(BargeInTrigger.UI_STOP)
    assert ms_stt < 120.0
    assert ctrl_stt.state == VoiceState.IDLE
    await ctrl_stt.close()

    # 2. Barge-in durante THINKING (LLM lento antes del primer chunk TTS)
    class _VerySlowLLM:
        async def stream_chat(self, messages, turn_id, epoch, cancel_event, temperature=0.7):
            del messages, turn_id, epoch, temperature
            while not cancel_event.is_set():
                await asyncio.sleep(0.02)
            if False:
                yield ""

    ctrl_think = TurnController(
        stt=_FakeSTT("Cuéntame una historia"),
        llm=_VerySlowLLM(),
        tts=_StreamingFakeTTS(),
    )
    ctrl_think.start_turn(_sample_turn_buffer())
    await asyncio.sleep(0.02)
    assert ctrl_think.state == VoiceState.THINKING
    ms_think = await ctrl_think.trigger_barge_in(BargeInTrigger.VOICE, preserve_listening=True)
    assert ms_think < 120.0
    assert ctrl_think.state == VoiceState.LISTENING
    await ctrl_think.close()

    # 3. StyleIntentDetector pre-LLM (trigger="natural_intent", soporta firma keyword-only + target_style/matched)
    @dataclass(frozen=True)
    class _KwStyleResult:
        matched: bool
        target_style: VocalStyleId | None
        confidence: float
        matched_phrase: str | None

    class _KwStyleDetector:
        def detect(self, text: str, *, current_style: VocalStyleId, previous_style: VocalStyleId):
            del current_style, previous_style
            if "susúrrame" in text.lower():
                return _KwStyleResult(
                    matched=True,
                    target_style=VocalStyleId.SUSURRO,
                    confidence=0.96,
                    matched_phrase="susúrrame",
                )
            return _KwStyleResult(matched=False, target_style=None, confidence=0.0, matched_phrase=None)

    intent_events: list[ControlEnvelope] = []
    tts_intent = _StreamingFakeTTS(chunk_samples=960, chunk_delay_s=0.001)
    ctrl_intent = TurnController(
        stt=_FakeSTT("Por favor susúrrame un secreto."),
        llm=_FiniteLLM(["Claro, te lo digo muy bajito."]),
        tts=tts_intent,
        style_detector=_KwStyleDetector(),
        on_control_event=intent_events.append,
    )
    await ctrl_intent.run_turn(_sample_turn_buffer())
    style_evs = [e for e in intent_events if e.type == "voice.style_changed"]
    assert len(style_evs) == 1
    assert style_evs[0].payload["trigger"] == "natural_intent"
    assert style_evs[0].payload["new_style"] == "susurro"
    assert tts_intent.clauses_started[0][1] == "susurro"
    await ctrl_intent.close()
