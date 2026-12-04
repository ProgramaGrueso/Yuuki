"""Pruebas unitarias de estilos TTS, post-DSP, `SpeakerIdentityGate` y `DummyTTSEngine` (0 % GPU)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from milixita.server.ws_protocol import VocalStyleId
from milixita.tts.base import TTS_PACKET_BYTES, TTS_PACKET_SAMPLES, TTS_SAMPLE_RATE
from milixita.tts.qwen3_tts_engine import DummyTTSEngine
from milixita.tts.speaker_verify import (
    SpeakerIdentityGate,
    blend_whisper_embedding,
    cosine_similarity,
)
from milixita.tts.styles import (
    STYLE_PROFILES,
    StyleRefBank,
    apply_style_post_dsp,
    db_to_linear,
)


ANCHOR_WAV = Path(__file__).resolve().parents[2] / "docs" / "samples" / "ref_maple_es.wav"


def test_all_10_styles_registered_and_ref_bank_resolves_to_anchor(tmp_path: Path) -> None:
    assert len(STYLE_PROFILES) == 10
    assert set(STYLE_PROFILES.keys()) == set(VocalStyleId)
    assert ANCHOR_WAV.is_file()

    # Banco en carpeta vacía hace fallback seguro a ref_maple_es.wav
    bank = StyleRefBank(samples_dir=tmp_path, anchor_wav_path=ANCHOR_WAV)
    entries = bank.entries()
    assert len(entries) == 10
    for style_id, entry in entries.items():
        assert entry.ref_audio_path == ANCHOR_WAV
        assert entry.is_anchor_fallback is True
        wav, sr = bank.load_ref_audio(style_id)
        assert sr == TTS_SAMPLE_RATE
        assert wav.dtype == np.float32
        assert wav.ndim == 1
        assert wav.size > 24000


def test_apply_style_post_dsp_all_10_styles_and_susurro_characteristics() -> None:
    wav_raw, sr = sf.read(str(ANCHOR_WAV), dtype="float32")
    if wav_raw.ndim > 1:
        wav_raw = np.mean(wav_raw, axis=-1, dtype=np.float32)

    rms_raw = float(np.sqrt(np.mean(wav_raw.astype(np.float64) ** 2)))

    for style_id in VocalStyleId:
        out = apply_style_post_dsp(wav_raw, sr, style_id)
        assert out.dtype == np.float32
        assert out.shape == wav_raw.shape
        assert np.all(np.isfinite(out))
        assert float(np.max(np.abs(out))) <= 1.0

    # Verificación específica de `susurro`: caída de RMS, limitador -14 dBFS y atenuación < 180 Hz
    susurro = apply_style_post_dsp(wav_raw, sr, VocalStyleId.SUSURRO)
    rms_susurro = float(np.sqrt(np.mean(susurro.astype(np.float64) ** 2)))
    assert rms_susurro < rms_raw * 0.55

    ceiling_14 = db_to_linear(-14.0)
    assert float(np.max(np.abs(susurro))) <= ceiling_14 + 1e-5

    # Medición espectral (< 180 Hz) sobre señal sintética con tono grave (100 Hz) + agudo (4500 Hz)
    t = np.arange(sr, dtype=np.float64) / float(sr)
    probe = (0.5 * np.sin(2.0 * np.pi * 100.0 * t) + 0.1 * np.sin(2.0 * np.pi * 4500.0 * t)).astype(
        np.float32
    )
    probe_susurro = apply_style_post_dsp(probe, sr, VocalStyleId.SUSURRO)

    freqs = np.fft.rfftfreq(len(probe), d=1.0 / sr)
    mag_in = np.abs(np.fft.rfft(probe))
    mag_out = np.abs(np.fft.rfft(probe_susurro))
    low_energy_in = float(np.sum(mag_in[freqs < 160.0] ** 2))
    low_energy_out = float(np.sum(mag_out[freqs < 160.0] ** 2))
    high_energy_out = float(np.sum(mag_out[(freqs > 4000.0) & (freqs < 5000.0)] ** 2))

    assert low_energy_out < low_energy_in * 0.05
    assert high_energy_out > low_energy_out


def test_speaker_verify_cosine_and_whisper_calibration() -> None:
    rng = np.random.default_rng(123)
    anchor = rng.normal(size=2048).astype(np.float32)
    ortho = np.zeros(2048, dtype=np.float32)
    a2 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    assert cosine_similarity(anchor, anchor) == pytest.approx(1.0, abs=1e-6)
    assert cosine_similarity(a2, b2) == pytest.approx(0.0, abs=1e-6)
    assert cosine_similarity(ortho, anchor) == 0.0

    gate = SpeakerIdentityGate()

    # Modal pasa con >= 0.82 y falla debajo de 0.82
    near_modal = anchor + 0.15 * rng.normal(size=2048).astype(np.float32)
    res_pass = gate.verify_embedding(anchor, near_modal, VocalStyleId.CALIDA_CERCANA)
    assert res_pass.passed is True
    assert res_pass.similarity >= 0.82

    far_cand = rng.normal(size=2048).astype(np.float32)
    res_fail = gate.verify_embedding(anchor, far_cand, VocalStyleId.SERIA)
    assert res_fail.passed is False
    assert res_fail.fallback_to_dsp is True

    # Susurro nativo usa mezcla controlada 0.70 / 0.30
    whisper_cand = (0.85 * anchor / np.linalg.norm(anchor)) + (
        0.5 * rng.normal(size=2048).astype(np.float32) / np.sqrt(2048.0)
    )
    blended = blend_whisper_embedding(anchor, whisper_cand)
    assert np.linalg.norm(blended) == pytest.approx(1.0, abs=1e-5)

    res_whisper = gate.verify_embedding(
        anchor,
        whisper_cand,
        VocalStyleId.SUSURRO,
        native_whisper_verified=True,
    )
    assert res_whisper.passed is True
    assert res_whisper.used_blend is True
    assert res_whisper.similarity >= 0.82

    # Susurro no nativo hace fallback a ancla + post-DSP
    res_whisper_fallback = gate.verify_embedding(
        anchor,
        whisper_cand,
        VocalStyleId.SUSURRO,
        native_whisper_verified=False,
    )
    assert res_whisper_fallback.passed is False
    assert res_whisper_fallback.fallback_to_dsp is True


@pytest.mark.asyncio
async def test_dummy_tts_engine_streams_24khz_s16le_and_cancels_in_flight() -> None:
    engine = DummyTTSEngine(packet_delay_s=0.004, fixed_duration_s=0.40)
    engine.preload_voice_identity("maple_es_v1")
    assert "maple_es_v1" in engine.preloaded_identities

    cancel_full = asyncio.Event()
    packets_full: list[bytes] = []
    async for pkt in engine.synthesize_clause(
        "Hola, esta es una prueba completa.",
        VocalStyleId.NORMAL.value,
        turn_id=1,
        epoch=1,
        cancel_event=cancel_full,
    ):
        packets_full.append(pkt)

    # 0.40 s @ 24 kHz = 9600 muestras = 10 paquetes exactos de 960 muestras (1920 bytes)
    assert len(packets_full) == 10
    for pkt in packets_full:
        assert len(pkt) == TTS_PACKET_BYTES
        arr = np.frombuffer(pkt, dtype="<i2")
        assert arr.shape == (TTS_PACKET_SAMPLES,)

    # Cancelación en vuelo tras recibir 2 paquetes
    cancel_mid = asyncio.Event()
    packets_partial: list[bytes] = []
    async for pkt in engine.synthesize_clause(
        "Esta cláusula se va a cancelar a mitad del flujo.",
        VocalStyleId.SUSURRO.value,
        turn_id=2,
        epoch=2,
        cancel_event=cancel_mid,
    ):
        packets_partial.append(pkt)
        if len(packets_partial) == 2:
            cancel_mid.set()

    assert len(packets_partial) == 2
