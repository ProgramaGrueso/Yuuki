"""Pruebas unitarias para STT (0 % GPU), prompts en español y conformidad de protocolos."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from milixita.llm.base import LLMClient
from milixita.llm.llama_server_client import LlamaServerClient
from milixita.llm.prompts import (
    MILIXITA_BASE_SYSTEM_PROMPT,
    build_consolidation_messages,
    build_style_directive,
    build_system_prompt,
)
from milixita.server.ws_protocol import VocalStyleId
from milixita.stt.base import STTEngine
from milixita.stt.faster_whisper_engine import (
    DummySTTEngine,
    FasterWhisperEngine,
    is_spanish_hallucination,
    preload_cuda12_libs,
)
from milixita.tts.base import TTSEngine
from milixita.tts.qwen3_tts_engine import DummyTTSEngine, Qwen3TTSEngine


def test_protocols_runtime_checkable() -> None:
    assert isinstance(LlamaServerClient(), LLMClient)
    assert isinstance(DummySTTEngine(), STTEngine)
    assert isinstance(FasterWhisperEngine(device="cpu"), STTEngine)
    assert isinstance(DummyTTSEngine(), TTSEngine)
    assert isinstance(Qwen3TTSEngine(device="cpu"), TTSEngine)


def test_lazy_model_loading_uses_zero_gpu_on_init() -> None:
    stt = FasterWhisperEngine()
    tts = Qwen3TTSEngine(model_id="Qwen/Qwen3-TTS-0.6B-Base")
    assert stt.is_loaded is False
    assert tts.is_loaded is False
    assert tts.model_id == "Qwen/Qwen3-TTS-12Hz-0.6B-Base"


def test_preload_cuda12_libs_and_hallucination_filter() -> None:
    loaded = preload_cuda12_libs()
    assert isinstance(loaded, list)

    assert is_spanish_hallucination("Subtítulos realizados por la comunidad de Amara.org") is True
    assert is_spanish_hallucination("Gracias por ver el video.") is True
    assert is_spanish_hallucination("   ...  ") is True
    assert is_spanish_hallucination("algo raro", no_speech_prob=0.92, avg_logprob=-1.5) is True
    assert is_spanish_hallucination("Hola Milixita, revisa mi agenda de mañana.") is False


@pytest.mark.asyncio
async def test_dummy_stt_engine_transcribe_and_cancel() -> None:
    engine = DummySTTEngine(default_text="Buenos días, ¿cómo estás?")
    audio = np.zeros(16000, dtype=np.float32)

    res = await engine.transcribe(audio, turn_id=1, epoch=1, cancel_event=asyncio.Event())
    assert res.language == "es"
    assert res.text == "Buenos días, ¿cómo estás?"
    assert res.duration_ms == 1000
    assert res.confidence > 0.9

    cancelled = asyncio.Event()
    cancelled.set()
    res_cancel = await engine.transcribe(audio, turn_id=2, epoch=2, cancel_event=cancelled)
    assert res_cancel.text == ""
    assert res_cancel.confidence == 0.0


def test_spanish_prompts_rules_and_consolidation() -> None:
    assert "[[STYLE:<id>]]" in MILIXITA_BASE_SYSTEM_PROMPT
    for style in VocalStyleId:
        assert style.value in MILIXITA_BASE_SYSTEM_PROMPT
    assert "nunca menciones etiquetas internas" in MILIXITA_BASE_SYSTEM_PROMPT.lower()

    full_sys = build_system_prompt(permanent_instructions=["Respóndeme de tú."])
    assert "Respóndeme de tú." in full_sys

    directive = build_style_directive(VocalStyleId.SUSURRO)
    assert "'susurro'" in directive
    assert "no menciones cambios de modelo ni etiquetas internas" in directive

    msgs = build_consolidation_messages(
        ["[user] (t#0): Vivo en Madrid."],
        previous_summary="El usuario saludó.",
    )
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert "JSON" in msgs[0]["content"]
    assert "Vivo en Madrid." in msgs[1]["content"]
