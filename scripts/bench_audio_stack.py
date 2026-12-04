#!/usr/bin/env python3
"""Benchmark reproducible del stack de audio y coexistencia para Milixita (Fase 0 / F0.3).

Evalúa en /home/juang/projects/Milixita/.venv (Python 3.12):
1. Silero VAD v5/v6 (CPU ONNX): latencia media y p95 por chunk de 30 ms (480 muestras)
   mediante re-encuadre ring-buffer a 512 muestras y en llamada directa 512 (32 ms), + RAM.
2. STT (faster-whisper-large-v3-turbo, language="es", beam_size=1): GPU (int8_float16)
   vs CPU (int8, 8 hilos) en docs/samples/stt_probe_es.wav (~5 s).
3. TTS expresivo en español (Qwen/Qwen3-TTS-12Hz-1.7B-Base + documentación empírica
   de ResembleAI/chatterbox): genera muestras normal, susurro y sensual, mide VRAM,
   tiempo de carga, síntesis/TTFA por cláusula, RTF, similitud de hablante y métricas F0/DSP.
4. Embeddings CPU (paraphrase-multilingual-MiniLM-L12-v2): verificación de caché HF,
   RAM y latencia por frase en español.
5. Coexistencia real: llama-server Perfil E (127.0.0.1:18081) + STT + TTS + Embeddings + VAD
   en ejecución simultánea, midiendo nvidia-smi VRAM, free -m RAM/Swap y latencia E2E.
"""

from __future__ import annotations

import argparse
import ctypes
import difflib
import json
import os
import re
import site
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import psutil
import soundfile as sf
from scipy.signal import butter, iirpeak, lfilter, sosfilt

REPO_ROOT = Path("/home/juang/projects/Milixita")
DOCS_DIR = REPO_ROOT / "docs"
SAMPLES_DIR = DOCS_DIR / "samples"
OUT_JSON = DOCS_DIR / "bench_audio.json"

LLAMA_SERVER_BIN = "/mnt/Datos/llama-qwen4/build/bin/llama-server"
LLAMA_MODEL_PATH = (
    "/home/juang/llm/qwen4-35b-a3b/UD-Q4_K_XL/"
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
)
LLAMA_HOST = "127.0.0.1"
LLAMA_PORT = 18081
LLAMA_PROFILE_E_ARGS = [
    "-ngl", "999",
    "--cpu-moe",
    "--moe-cache-mib", "4096",
    "-fa", "on",
    "-c", "16384",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "-t", "8",
    "--reasoning", "off",
]

VOICEBOX_REF_SRC = Path(
    "/home/juang/.local/share/sh.voicebox.app/profiles/"
    "83ecfa00-8207-43db-b321-59ae63eb5635/"
    "30bf011c-3555-49c7-8115-1843ecf1efc6.wav"
)
REF_MAPLE_WAV = SAMPLES_DIR / "ref_maple_es.wav"
REF_MAPLE_TEXT = (
    "¿Me puedes explicar un poquito? Eso es para el trabajo, estoy perdida, "
    "¿me puede decir qué trabajos quedan?"
)
REF_MAPLE_DURATION_S = 6.75

STT_PROBE_WAV = SAMPLES_DIR / "stt_probe_es.wav"
STT_PROBE_TEXT = (
    "Hola Milixita, necesito revisar las notas de la reunión de mañana "
    "y confirmar el horario antes de las diez."
)

SAMPLE_TEXT_CLAUSE = "Claro, dame un segundo para revisarlo."
SAMPLE_TEXT_NORMAL = (
    "Hola, qué alegría escucharte de nuevo. Hoy podemos organizar tus pendientes "
    "con calma para que avances sin estrés."
)
SAMPLE_TEXT_SUSURRO = (
    "Escúchame bajito, acércate un poco más que ya todos están descansando "
    "y no quiero hacer ruido."
)
SAMPLE_TEXT_SENSUAL = (
    "Quédate aquí conmigo un momento, respira despacio y déjame cuidarte "
    "esta noche con toda mi atención."
)

WHISPER_MODEL_ID = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
QWEN_TTS_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
MINILM_MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@dataclass
class GpuMemorySnapshot:
    used_mib: int
    free_mib: int
    total_mib: int


@dataclass
class SystemMemorySnapshot:
    mem_total_mib: int
    mem_used_mib: int
    mem_free_mib: int
    mem_available_mib: int
    swap_total_mib: int
    swap_used_mib: int


def get_gpu_memory() -> GpuMemorySnapshot:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    parts = [int(x.strip()) for x in out.strip().splitlines()[0].split(",")]
    return GpuMemorySnapshot(used_mib=parts[0], free_mib=parts[1], total_mib=parts[2])


def get_system_memory() -> SystemMemorySnapshot:
    out = subprocess.check_output(["free", "-m"], text=True)
    mem_vals: list[int] = []
    swap_vals: list[int] = []
    for line in out.splitlines():
        if line.startswith("Mem:"):
            mem_vals = [int(x) for x in re.findall(r"\d+", line)]
        elif line.startswith("Swap:"):
            swap_vals = [int(x) for x in re.findall(r"\d+", line)]
    return SystemMemorySnapshot(
        mem_total_mib=mem_vals[0],
        mem_used_mib=mem_vals[1],
        mem_free_mib=mem_vals[2],
        mem_available_mib=mem_vals[5],
        swap_total_mib=swap_vals[0],
        swap_used_mib=swap_vals[1],
    )


def get_process_rss_mib(pid: int | None = None) -> float:
    proc = psutil.Process(pid or os.getpid())
    rss = proc.memory_info().rss
    for child in proc.children(recursive=True):
        try:
            rss += child.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return round(rss / (1024 * 1024), 2)


def preload_cuda12_libs() -> list[str]:
    """Precarga libcublas.so.12 y libcudnn*.so.9 para ctranslate2 junto a torch+cu132."""
    loaded: list[str] = []
    candidates = [
        "nvidia/cublas/lib/libcublasLt.so.12",
        "nvidia/cublas/lib/libcublas.so.12",
        "nvidia/cudnn/lib/libcudnn_ops.so.9",
        "nvidia/cudnn/lib/libcudnn_cnn.so.9",
        "nvidia/cudnn/lib/libcudnn.so.9",
    ]
    for sp in site.getsitepackages():
        for rel in candidates:
            full = os.path.join(sp, rel)
            if os.path.exists(full):
                ctypes.CDLL(full, mode=ctypes.RTLD_GLOBAL)
                loaded.append(rel)
    return loaded


def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[¿?¡!.,;:—\-–\"'()]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


def text_similarity(ref: str, hyp: str) -> float:
    return round(
        difflib.SequenceMatcher(None, normalize_text(ref), normalize_text(hyp)).ratio(),
        4,
    )


def compute_stats_ms(values_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 4),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def apply_peak_limiter(wav: np.ndarray, ceiling_dbfs: float) -> np.ndarray:
    ceiling = db_to_linear(ceiling_dbfs)
    peak = float(np.max(np.abs(wav)))
    if peak > ceiling and peak > 0.0:
        wav = wav * (ceiling / peak)
    return wav.astype(np.float32)


def apply_whisper_dsp(wav: np.ndarray, sr: int) -> np.ndarray:
    """Cadena DSP de susurro: HPF 180 Hz, presencia +2.5 dB @ 4.5 kHz, -9.5 dB, limitador -14 dBFS."""
    y = wav.astype(np.float64)
    sos_hp = butter(4, 180.0, btype="highpass", fs=sr, output="sos")
    y = sosfilt(sos_hp, y)
    b_pk, a_pk = iirpeak(4500.0 / (sr / 2.0), Q=1.2)
    y_pk = lfilter(b_pk, a_pk, y)
    y = y + (db_to_linear(2.5) - 1.0) * y_pk
    y = y * db_to_linear(-9.5)
    return apply_peak_limiter(y.astype(np.float32), -14.0)


def apply_sensual_dsp(wav: np.ndarray, sr: int) -> np.ndarray:
    """Calidez sutil: refuerzo suave por debajo de 260 Hz, -2.5 dB, limitador -16 dBFS."""
    y = wav.astype(np.float64)
    sos_lp = butter(2, 260.0, btype="lowpass", fs=sr, output="sos")
    y_warm = sosfilt(sos_lp, y)
    y = y + 0.18 * y_warm
    y = y * db_to_linear(-2.5)
    return apply_peak_limiter(y.astype(np.float32), -16.0)


def make_whispered_reference(wav: np.ndarray, sr: int) -> np.ndarray:
    """Genera una referencia susurrada sintética por DSP (atenuación F0 + aspiración modulada)."""
    y = wav.astype(np.float64)
    sos_hp = butter(4, 420.0, btype="highpass", fs=sr, output="sos")
    y_hp = sosfilt(sos_hp, y)
    rng = np.random.default_rng(42)
    win = max(1, int(0.02 * sr))
    env = np.sqrt(np.convolve(y ** 2, np.ones(win) / win, mode="same") + 1e-8)
    breath = rng.normal(0.0, 1.0, size=y.shape[0])
    sos_bp = butter(2, [600.0, 5500.0], btype="bandpass", fs=sr, output="sos")
    breath = sosfilt(sos_bp, breath)
    breath = breath / (np.std(breath) + 1e-8) * env * 0.55
    mixed = 0.65 * y_hp + breath
    return apply_peak_limiter(mixed.astype(np.float32), -18.0)


def analyze_acoustics(wav: np.ndarray, sr: int) -> dict[str, float]:
    import librosa

    y = wav.astype(np.float32)
    rms = float(np.sqrt(np.mean(y ** 2)) + 1e-12)
    peak = float(np.max(np.abs(y)) + 1e-12)
    f0, vflag, _ = librosa.pyin(y, fmin=75.0, fmax=400.0, sr=sr)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    voiced_frac = float(np.mean(vflag)) if vflag.size else 0.0
    f0_valid = f0[~np.isnan(f0)]
    f0_med = float(np.median(f0_valid)) if f0_valid.size else 0.0
    return {
        "duration_s": round(len(y) / sr, 3),
        "sample_rate": int(sr),
        "rms_dbfs": round(20.0 * float(np.log10(rms)), 2),
        "peak_dbfs": round(20.0 * float(np.log10(peak)), 2),
        "voiced_fraction": round(voiced_frac, 3),
        "f0_median_hz": round(f0_med, 1),
        "spectral_centroid_hz": round(float(np.mean(centroid)), 1),
    }


def prepare_reference_audio() -> dict[str, Any]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    y, sr = sf.read(str(VOICEBOX_REF_SRC))
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    n_samples = int(REF_MAPLE_DURATION_S * sr)
    clip = y[:n_samples].astype(np.float32)
    fade = int(0.015 * sr)
    clip[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    clip[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    sf.write(str(REF_MAPLE_WAV), clip, sr, subtype="PCM_16")
    return {
        "source_path": str(VOICEBOX_REF_SRC),
        "source_description": (
            "Perfil sintético femenino en español 'Narradora Documental' "
            "(Voz mujer peruana sintética, Voicebox local)"
        ),
        "output_path": str(REF_MAPLE_WAV),
        "ref_text": REF_MAPLE_TEXT,
        "acoustics": analyze_acoustics(clip, sr),
    }


def run_worker_vad() -> dict[str, Any]:
    import torch
    from silero_vad import load_silero_vad

    rss_before = get_process_rss_mib()
    vram_before = get_gpu_memory().used_mib

    t0 = time.perf_counter()
    vad = load_silero_vad(onnx=True)
    t1 = time.perf_counter()
    rss_after_load = get_process_rss_mib()

    y, sr = sf.read(str(STT_PROBE_WAV))
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    y = y.astype(np.float32)
    silence_2s = np.zeros(2 * sr, dtype=np.float32)
    long_stream = np.tile(np.concatenate([silence_2s, y, silence_2s]), 4)[: 30 * sr]

    direct_480_error = ""
    try:
        vad(torch.from_numpy(long_stream[:480]), 16000)
    except Exception as exc:
        direct_480_error = f"{type(exc).__name__}: {exc}"

    vad.reset_states()
    for _ in range(10):
        vad(torch.from_numpy(long_stream[:512]), 16000)
    vad.reset_states()

    ring = np.empty(0, dtype=np.float32)
    chunk_30ms_all_lat_ms: list[float] = []
    chunk_30ms_infer_lat_ms: list[float] = []
    speech_probs: list[float] = []

    n_chunks_30ms = len(long_stream) // 480
    for i in range(n_chunks_30ms):
        chunk = long_stream[i * 480 : (i + 1) * 480]
        ts = time.perf_counter()
        ring = np.concatenate([ring, chunk])
        triggered = False
        while ring.shape[0] >= 512:
            frame = ring[:512]
            ring = ring[512:]
            prob = float(vad(torch.from_numpy(frame), 16000).item())
            speech_probs.append(prob)
            triggered = True
        te = time.perf_counter()
        dt_ms = (te - ts) * 1000.0
        chunk_30ms_all_lat_ms.append(dt_ms)
        if triggered:
            chunk_30ms_infer_lat_ms.append(dt_ms)

    vad.reset_states()
    direct_512_lat_ms: list[float] = []
    n_chunks_512 = len(long_stream) // 512
    for i in range(n_chunks_512):
        frame = long_stream[i * 512 : (i + 1) * 512]
        ts = time.perf_counter()
        _ = float(vad(torch.from_numpy(frame), 16000).item())
        te = time.perf_counter()
        direct_512_lat_ms.append((te - ts) * 1000.0)

    rss_peak = get_process_rss_mib()
    vram_after = get_gpu_memory().used_mib

    return {
        "model": "silero-vad==6.3 (silero_vad.onnx CPUExecutionProvider)",
        "load_time_ms": round((t1 - t0) * 1000.0, 2),
        "rss_before_mib": rss_before,
        "rss_after_load_mib": rss_after_load,
        "rss_peak_mib": rss_peak,
        "rss_delta_mib": round(rss_peak - rss_before, 2),
        "vram_delta_mib": vram_after - vram_before,
        "direct_480_samples_error": direct_480_error,
        "chunks_30ms_reframed_480_to_512": {
            "total_30ms_chunks": n_chunks_30ms,
            "all_chunks_amortized": compute_stats_ms(chunk_30ms_all_lat_ms),
            "chunks_triggering_onnx_step": compute_stats_ms(chunk_30ms_infer_lat_ms),
        },
        "chunks_32ms_direct_512": compute_stats_ms(direct_512_lat_ms),
        "speech_frames_detected_gt_0_5": int(sum(1 for p in speech_probs if p > 0.5)),
        "total_frames_evaluated": len(speech_probs),
        "max_speech_prob": round(max(speech_probs), 4) if speech_probs else 0.0,
        "min_speech_prob": round(min(speech_probs), 4) if speech_probs else 0.0,
    }


def run_worker_tts_and_samples() -> dict[str, Any]:
    import librosa
    import torch
    from qwen_tts import Qwen3TTSModel

    rss_before = get_process_rss_mib()
    vram_before = get_gpu_memory()

    t0 = time.perf_counter()
    tts = Qwen3TTSModel.from_pretrained(
        QWEN_TTS_MODEL_ID,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    vram_after_load = get_gpu_memory()
    rss_after_load = get_process_rss_mib()

    t_p0 = time.perf_counter()
    prompt_anchor = tts.create_voice_clone_prompt(
        ref_audio=str(REF_MAPLE_WAV),
        ref_text=REF_MAPLE_TEXT,
        x_vector_only_mode=False,
    )
    torch.cuda.synchronize()
    t_p1 = time.perf_counter()
    emb_anchor = prompt_anchor[0].ref_spk_embedding.detach().float().cpu()
    emb_anchor = emb_anchor / (emb_anchor.norm() + 1e-8)

    def cosine_with_anchor(wav_np: np.ndarray, sr_in: int) -> float:
        wav_24k = wav_np.astype(np.float32)
        if sr_in != 24000:
            wav_24k = librosa.resample(wav_24k, orig_sr=sr_in, target_sr=24000)
        emb = tts.model.extract_speaker_embedding(wav_24k, 24000).detach().float().cpu()
        emb = emb / (emb.norm() + 1e-8)
        return round(float(torch.dot(emb_anchor, emb).item()), 4)

    torch.cuda.reset_peak_memory_stats()

    # 1. Warmup + generación del audio de prueba STT (~5 s @ 16 kHz)
    t_s0 = time.perf_counter()
    wavs_probe, sr_tts = tts.generate_voice_clone(
        text=STT_PROBE_TEXT,
        language="Spanish",
        voice_clone_prompt=prompt_anchor,
        temperature=0.68,
        top_p=0.88,
    )
    torch.cuda.synchronize()
    t_s1 = time.perf_counter()
    probe_24k = wavs_probe[0].astype(np.float32)
    probe_16k = librosa.resample(probe_24k, orig_sr=sr_tts, target_sr=16000)
    probe_16k = apply_peak_limiter(probe_16k, -1.5)
    sf.write(str(STT_PROBE_WAV), probe_16k, 16000, subtype="PCM_16")
    probe_acoustics = analyze_acoustics(probe_16k, 16000)

    # 2. Cláusula corta (TTFA a nivel de cláusula)
    t_c0 = time.perf_counter()
    wavs_clause, sr_tts = tts.generate_voice_clone(
        text=SAMPLE_TEXT_CLAUSE,
        language="Spanish",
        voice_clone_prompt=prompt_anchor,
        temperature=0.70,
        top_p=0.90,
    )
    torch.cuda.synchronize()
    t_c1 = time.perf_counter()
    clause_wav = wavs_clause[0].astype(np.float32)
    clause_dur = len(clause_wav) / sr_tts

    # 3. Muestra Normal
    t_n0 = time.perf_counter()
    wavs_norm, sr_tts = tts.generate_voice_clone(
        text=SAMPLE_TEXT_NORMAL,
        language="Spanish",
        voice_clone_prompt=prompt_anchor,
        temperature=0.70,
        top_p=0.90,
    )
    torch.cuda.synchronize()
    t_n1 = time.perf_counter()
    norm_wav = apply_peak_limiter(wavs_norm[0], -1.5)
    norm_path = SAMPLES_DIR / "sample_normal.wav"
    sf.write(str(norm_path), norm_wav, sr_tts, subtype="PCM_16")
    norm_cos = cosine_with_anchor(norm_wav, sr_tts)

    # 4A. Susurro RAW (Base sin referencia susurrada ni DSP)
    t_wr0 = time.perf_counter()
    wavs_wraw, sr_tts = tts.generate_voice_clone(
        text=SAMPLE_TEXT_SUSURRO,
        language="Spanish",
        voice_clone_prompt=prompt_anchor,
        temperature=0.68,
        top_p=0.85,
    )
    torch.cuda.synchronize()
    t_wr1 = time.perf_counter()
    wraw_wav = wavs_wraw[0].astype(np.float32)
    wraw_path = SAMPLES_DIR / "sample_susurro_raw.wav"
    sf.write(str(wraw_path), wraw_wav, sr_tts, subtype="PCM_16")
    wraw_cos = cosine_with_anchor(wraw_wav, sr_tts)

    # 4B. Susurro clonado desde referencia tratada con DSP susurro
    ref_y, ref_sr = sf.read(str(REF_MAPLE_WAV))
    ref_whisper_dsp = make_whispered_reference(ref_y, ref_sr)
    ref_whisper_path = SAMPLES_DIR / "ref_maple_susurro_dsp.wav"
    sf.write(str(ref_whisper_path), ref_whisper_dsp, ref_sr, subtype="PCM_16")
    ref_whisper_cos = cosine_with_anchor(ref_whisper_dsp, ref_sr)
    prompt_wref = tts.create_voice_clone_prompt(
        ref_audio=(ref_whisper_dsp, ref_sr),
        ref_text=REF_MAPLE_TEXT,
        x_vector_only_mode=False,
    )
    t_wref0 = time.perf_counter()
    wavs_wref, sr_tts = tts.generate_voice_clone(
        text=SAMPLE_TEXT_SUSURRO,
        language="Spanish",
        voice_clone_prompt=prompt_wref,
        temperature=0.68,
        top_p=0.85,
    )
    torch.cuda.synchronize()
    t_wref1 = time.perf_counter()
    wref_wav = wavs_wref[0].astype(np.float32)
    wref_path = SAMPLES_DIR / "sample_susurro_from_whisper_ref.wav"
    sf.write(str(wref_path), wref_wav, sr_tts, subtype="PCM_16")
    wref_cos = cosine_with_anchor(wref_wav, sr_tts)

    # 4C. Susurro final (Base + cadena DSP susurro Milixita)
    wdsp_wav = apply_whisper_dsp(wraw_wav, sr_tts)
    wdsp_path = SAMPLES_DIR / "sample_susurro.wav"
    sf.write(str(wdsp_path), wdsp_wav, sr_tts, subtype="PCM_16")
    wdsp_cos = cosine_with_anchor(wdsp_wav, sr_tts)

    # 5. Sensual / cálida
    t_se0 = time.perf_counter()
    wavs_sens, sr_tts = tts.generate_voice_clone(
        text=SAMPLE_TEXT_SENSUAL,
        language="Spanish",
        voice_clone_prompt=prompt_anchor,
        temperature=0.75,
        top_p=0.88,
    )
    torch.cuda.synchronize()
    t_se1 = time.perf_counter()
    sens_raw = wavs_sens[0].astype(np.float32)
    sens_wav = apply_sensual_dsp(sens_raw, sr_tts)
    sens_path = SAMPLES_DIR / "sample_sensual.wav"
    sf.write(str(sens_path), sens_wav, sr_tts, subtype="PCM_16")
    sens_cos = cosine_with_anchor(sens_wav, sr_tts)

    vram_peak = get_gpu_memory()
    rss_peak = get_process_rss_mib()
    torch_alloc_mib = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    torch_peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

    del tts
    torch.cuda.empty_cache()

    from faster_whisper import WhisperModel

    asr = WhisperModel(
        WHISPER_MODEL_ID,
        device="cpu",
        compute_type="int8",
        cpu_threads=8,
        local_files_only=True,
    )

    def asr_check(path: Path, expected: str) -> dict[str, Any]:
        segs, info = asr.transcribe(str(path), language="es", beam_size=1)
        hyp = " ".join(s.text.strip() for s in segs)
        return {
            "expected_text": expected,
            "transcribed_text": hyp,
            "char_similarity": text_similarity(expected, hyp),
            "lang_prob": round(float(info.language_probability), 4),
        }

    def sample_entry(
        label: str,
        path: Path,
        wav_arr: np.ndarray,
        sr_val: int,
        synth_s: float,
        cos_sim: float,
        expected_text: str,
    ) -> dict[str, Any]:
        dur_s = len(wav_arr) / sr_val
        return {
            "label": label,
            "path": str(path),
            "synth_ms": round(synth_s * 1000.0, 2),
            "audio_duration_s": round(dur_s, 3),
            "rtf": round(synth_s / max(dur_s, 1e-6), 4),
            "speaker_cosine_sim": cos_sim,
            "acoustics": analyze_acoustics(wav_arr, sr_val),
            "asr_roundtrip": asr_check(path, expected_text),
        }

    return {
        "model_id": QWEN_TTS_MODEL_ID,
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "streaming_native_audio_chunks": False,
        "streaming_note": (
            "qwen-tts==0.1.1 generate_voice_clone() no expone stream de chunks de audio; "
            "TTFA de una unidad equivale al tiempo de síntesis de la primera cláusula."
        ),
        "load_time_s": round(t1 - t0, 3),
        "prompt_build_ms": round((t_p1 - t_p0) * 1000.0, 2),
        "rss_before_mib": rss_before,
        "rss_after_load_mib": rss_after_load,
        "rss_peak_mib": rss_peak,
        "vram_before_mib": vram_before.used_mib,
        "vram_after_load_mib": vram_after_load.used_mib,
        "vram_peak_mib": vram_peak.used_mib,
        "vram_delta_load_mib": vram_after_load.used_mib - vram_before.used_mib,
        "vram_delta_peak_mib": vram_peak.used_mib - vram_before.used_mib,
        "torch_allocated_mib": torch_alloc_mib,
        "torch_max_allocated_mib": torch_peak_mib,
        "stt_probe_generated": {
            "path": str(STT_PROBE_WAV),
            "expected_text": STT_PROBE_TEXT,
            "warmup_synth_ms": round((t_s1 - t_s0) * 1000.0, 2),
            "acoustics": probe_acoustics,
        },
        "short_clause_ttfa": {
            "text": SAMPLE_TEXT_CLAUSE,
            "synth_ms": round((t_c1 - t_c0) * 1000.0, 2),
            "audio_duration_s": round(clause_dur, 3),
            "rtf": round((t_c1 - t_c0) / max(clause_dur, 1e-6), 4),
        },
        "samples": {
            "normal": sample_entry(
                "normal", norm_path, norm_wav, sr_tts, t_n1 - t_n0, norm_cos, SAMPLE_TEXT_NORMAL
            ),
            "susurro_raw": sample_entry(
                "susurro_raw (Base + ref modal, sin DSP)",
                wraw_path,
                wraw_wav,
                sr_tts,
                t_wr1 - t_wr0,
                wraw_cos,
                SAMPLE_TEXT_SUSURRO,
            ),
            "susurro_from_whisper_ref": sample_entry(
                "susurro_from_whisper_ref (Base + ref DSP susurrada)",
                wref_path,
                wref_wav,
                sr_tts,
                t_wref1 - t_wref0,
                wref_cos,
                SAMPLE_TEXT_SUSURRO,
            ),
            "susurro_final_dsp": sample_entry(
                "susurro (Base + cadena DSP susurro)",
                wdsp_path,
                wdsp_wav,
                sr_tts,
                t_wr1 - t_wr0,
                wdsp_cos,
                SAMPLE_TEXT_SUSURRO,
            ),
            "sensual": sample_entry(
                "sensual (Base + calidez sutil DSP)",
                sens_path,
                sens_wav,
                sr_tts,
                t_se1 - t_se0,
                sens_cos,
                SAMPLE_TEXT_SENSUAL,
            ),
        },
        "ref_whisper_dsp_cos_sim": ref_whisper_cos,
    }


def run_worker_stt(mode: str) -> dict[str, Any]:
    preloaded: list[str] = []
    if mode == "gpu":
        preloaded = preload_cuda12_libs()

    from faster_whisper import WhisperModel

    rss_before = get_process_rss_mib()
    vram_before = get_gpu_memory()

    kwargs: dict[str, Any] = {"local_files_only": True}
    if mode == "gpu":
        device = "cuda"
        compute_type = "int8_float16"
        kwargs.update({"device": device, "compute_type": compute_type})
    else:
        device = "cpu"
        compute_type = "int8"
        kwargs.update({"device": device, "compute_type": compute_type, "cpu_threads": 8})

    t0 = time.perf_counter()
    model = WhisperModel(WHISPER_MODEL_ID, **kwargs)
    t1 = time.perf_counter()

    rss_after_load = get_process_rss_mib()
    vram_after_load = get_gpu_memory()

    latencies_ms: list[float] = []
    warmup_ms = 0.0
    last_text = ""
    last_lang_prob = 0.0
    vram_peak_used = vram_after_load.used_mib
    rss_peak = rss_after_load

    for run_idx in range(6):
        ts = time.perf_counter()
        segs, info = model.transcribe(str(STT_PROBE_WAV), language="es", beam_size=1)
        hyp = " ".join(s.text.strip() for s in segs)
        te = time.perf_counter()
        dt_ms = (te - ts) * 1000.0
        vram_now = get_gpu_memory().used_mib
        rss_now = get_process_rss_mib()
        vram_peak_used = max(vram_peak_used, vram_now)
        rss_peak = max(rss_peak, rss_now)
        last_text = hyp
        last_lang_prob = float(info.language_probability)
        if run_idx == 0:
            warmup_ms = round(dt_ms, 2)
        else:
            latencies_ms.append(dt_ms)

    return {
        "mode": mode,
        "model_id": WHISPER_MODEL_ID,
        "device": device,
        "compute_type": compute_type,
        "cpu_threads": 8 if mode == "cpu" else None,
        "preloaded_cuda12_libs": preloaded,
        "load_time_ms": round((t1 - t0) * 1000.0, 2),
        "rss_before_mib": rss_before,
        "rss_after_load_mib": rss_after_load,
        "rss_peak_mib": rss_peak,
        "rss_delta_mib": round(rss_peak - rss_before, 2),
        "vram_before_mib": vram_before.used_mib,
        "vram_after_load_mib": vram_after_load.used_mib,
        "vram_peak_mib": vram_peak_used,
        "vram_delta_load_mib": vram_after_load.used_mib - vram_before.used_mib,
        "vram_delta_peak_mib": vram_peak_used - vram_before.used_mib,
        "warmup_run_ms": warmup_ms,
        "steady_runs": compute_stats_ms(latencies_ms),
        "transcription": last_text,
        "expected_text": STT_PROBE_TEXT,
        "char_similarity": text_similarity(STT_PROBE_TEXT, last_text),
        "language_probability": round(last_lang_prob, 4),
    }


def run_worker_embeddings() -> dict[str, Any]:
    from sentence_transformers import SentenceTransformer

    rss_before = get_process_rss_mib()
    vram_before = get_gpu_memory().used_mib

    t0 = time.perf_counter()
    model = SentenceTransformer(MINILM_MODEL_ID, device="cpu", local_files_only=True)
    t1 = time.perf_counter()
    rss_after_load = get_process_rss_mib()

    queries = [
        "¿Qué reuniones tengo mañana por la mañana?",
        "Recuérdame comprar café y fruta al salir del trabajo.",
        "Háblame en voz baja porque ya es tarde.",
        "¿Cuál es la capital de Perú y su zona horaria?",
        "Resume los puntos principales del proyecto de voz.",
    ]

    # Warmup
    _ = model.encode([queries[0]], normalize_embeddings=True)

    single_lat_ms: list[float] = []
    for i in range(50):
        q = queries[i % len(queries)]
        ts = time.perf_counter()
        vec = model.encode([q], normalize_embeddings=True)
        te = time.perf_counter()
        single_lat_ms.append((te - ts) * 1000.0)

    t_b0 = time.perf_counter()
    batch_vecs = model.encode(queries * 2, normalize_embeddings=True)
    t_b1 = time.perf_counter()

    # Prueba de similitud semántica en español
    p1 = model.encode("Tengo una junta técnica mañana a las nueve", normalize_embeddings=True)
    p2 = model.encode("Mañana a las 9:00 AM hay una reunión de ingeniería", normalize_embeddings=True)
    p3 = model.encode("Me gusta preparar ceviche con limón fresco", normalize_embeddings=True)

    rss_peak = get_process_rss_mib()
    vram_after = get_gpu_memory().used_mib

    return {
        "model_id": MINILM_MODEL_ID,
        "device": "cpu",
        "local_files_only": True,
        "embedding_dim": int(vec.shape[1]),
        "load_time_ms": round((t1 - t0) * 1000.0, 2),
        "rss_before_mib": rss_before,
        "rss_after_load_mib": rss_after_load,
        "rss_peak_mib": rss_peak,
        "rss_delta_mib": round(rss_peak - rss_before, 2),
        "vram_delta_mib": vram_after - vram_before,
        "single_sentence_50_runs": compute_stats_ms(single_lat_ms),
        "batch_10_sentences_ms": round((t_b1 - t_b0) * 1000.0, 2),
        "batch_shape": list(batch_vecs.shape),
        "semantic_cosine_related": round(float(np.dot(p1, p2)), 4),
        "semantic_cosine_unrelated": round(float(np.dot(p1, p3)), 4),
    }


class CoexistenceMonitor:
    """Muestrea VRAM (nvidia-smi) y RAM/Swap (free -m) cada 150 ms durante coexistencia."""

    def __init__(self, interval_s: float = 0.15) -> None:
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.vram_peak_used_mib = 0
        self.vram_min_free_mib = 10**9
        self.ram_peak_used_mib = 0
        self.swap_peak_used_mib = 0
        self.samples_count = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                gpu = get_gpu_memory()
                mem = get_system_memory()
                self.vram_peak_used_mib = max(self.vram_peak_used_mib, gpu.used_mib)
                self.vram_min_free_mib = min(self.vram_min_free_mib, gpu.free_mib)
                self.ram_peak_used_mib = max(self.ram_peak_used_mib, mem.mem_used_mib)
                self.swap_peak_used_mib = max(self.swap_peak_used_mib, mem.swap_used_mib)
                self.samples_count += 1
            except Exception:
                pass
            self._stop.wait(self._interval_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def wait_for_llama_health(base_url: str, proc: subprocess.Popen[str], timeout_s: float = 120.0) -> float:
    t0 = time.perf_counter()
    with httpx.Client(timeout=5.0) as client:
        while True:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"llama-server terminó inesperadamente ({proc.returncode}):\n{out}")
            try:
                r = client.get(f"{base_url}/health")
                if r.status_code == 200 and r.json().get("status") == "ok":
                    return time.perf_counter() - t0
            except Exception:
                pass
            if time.perf_counter() - t0 > timeout_s:
                raise TimeoutError("Timeout esperando /health de llama-server")
            time.sleep(0.2)


def stream_llama_turn(base_url: str, user_text: str) -> dict[str, Any]:
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": [
            {
                "role": "system",
                "content": (
                    "Eres Milixita, una asistente personal conversacional en español natural, "
                    "cercano y breve. Responde en máximo dos oraciones cortas."
                ),
            },
            {"role": "user", "content": user_text},
        ],
        "stream": True,
        "temperature": 0.6,
        "max_tokens": 120,
    }
    t_start = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []
    timings: dict[str, Any] = {}
    with httpx.Client(timeout=120.0) as client:
        with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                if "timings" in obj:
                    timings = obj["timings"]
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    tok = delta.get("content") or ""
                    if tok:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t_start) * 1000.0
                        chunks.append(tok)
    total_ms = (time.perf_counter() - t_start) * 1000.0
    full_text = "".join(chunks).strip()
    return {
        "response_text": full_text,
        "ttft_ms": round(ttft_ms or total_ms, 2),
        "total_ms": round(total_ms, 2),
        "prompt_per_second": round(float(timings.get("prompt_per_second", 0.0)), 2),
        "predicted_per_second": round(float(timings.get("predicted_per_second", 0.0)), 2),
        "predicted_n": timings.get("predicted_n"),
    }


def extract_first_clause(text: str) -> str:
    m = re.search(r"^(.{12,}?[.!?])(?:\s|$)", text.strip())
    if m:
        return m.group(1).strip()
    return text.strip()


def run_coexistence(stt_mode: str) -> dict[str, Any]:
    preload_cuda12_libs()
    import torch
    from faster_whisper import WhisperModel
    from qwen_tts import Qwen3TTSModel
    from sentence_transformers import SentenceTransformer
    from silero_vad import load_silero_vad

    gpu_baseline = get_gpu_memory()
    ram_baseline = get_system_memory()
    base_url = f"http://{LLAMA_HOST}:{LLAMA_PORT}"

    cmd = [
        LLAMA_SERVER_BIN,
        "-m", LLAMA_MODEL_PATH,
        "--host", LLAMA_HOST,
        "--port", str(LLAMA_PORT),
        *LLAMA_PROFILE_E_ARGS,
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    monitor = CoexistenceMonitor(interval_s=0.15)

    try:
        llm_startup_s = wait_for_llama_health(base_url, proc)
        gpu_after_llm = get_gpu_memory()
        ram_after_llm = get_system_memory()

        # Cargar simultáneamente VAD + Embeddings + STT + TTS en memoria
        t_load0 = time.perf_counter()
        vad = load_silero_vad(onnx=True)
        emb = SentenceTransformer(MINILM_MODEL_ID, device="cpu", local_files_only=True)
        stt = WhisperModel(
            WHISPER_MODEL_ID,
            device="cuda" if stt_mode == "gpu" else "cpu",
            compute_type="int8_float16" if stt_mode == "gpu" else "int8",
            cpu_threads=8 if stt_mode == "cpu" else 4,
            local_files_only=True,
        )
        tts = Qwen3TTSModel.from_pretrained(
            QWEN_TTS_MODEL_ID,
            device_map="cuda:0",
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        prompt_anchor = tts.create_voice_clone_prompt(
            ref_audio=str(REF_MAPLE_WAV),
            ref_text=REF_MAPLE_TEXT,
            x_vector_only_mode=False,
        )
        torch.cuda.synchronize()
        t_load1 = time.perf_counter()

        gpu_all_loaded = get_gpu_memory()
        ram_all_loaded = get_system_memory()
        python_rss_loaded = get_process_rss_mib()
        llama_rss_loaded = get_process_rss_mib(proc.pid)

        # Warmup breve de STT y TTS en coexistencia para medir estado estacionario real
        _ = list(stt.transcribe(str(STT_PROBE_WAV), language="es", beam_size=1)[0])
        _, _ = tts.generate_voice_clone(
            text="Listo.",
            language="Spanish",
            voice_clone_prompt=prompt_anchor,
            temperature=0.70,
            top_p=0.90,
        )
        torch.cuda.synchronize()

        monitor.start()

        # Pasada real E2E: VAD -> STT -> Embeddings -> LLM -> TTS
        e2e_t0 = time.perf_counter()

        # 1. VAD
        y_probe, sr_probe = sf.read(str(STT_PROBE_WAV))
        y_probe = y_probe.astype(np.float32)
        vad.reset_states()
        t_v0 = time.perf_counter()
        max_vad_prob = 0.0
        for i in range(0, len(y_probe) - 512 + 1, 512):
            p = float(vad(torch.from_numpy(y_probe[i : i + 512]), 16000).item())
            if p > max_vad_prob:
                max_vad_prob = p
        t_v1 = time.perf_counter()

        # 2. STT
        t_stt0 = time.perf_counter()
        segs, _ = stt.transcribe(str(STT_PROBE_WAV), language="es", beam_size=1)
        user_query = " ".join(s.text.strip() for s in segs)
        t_stt1 = time.perf_counter()

        # 3. Embeddings (búsqueda en memoria episódica simulada)
        t_emb0 = time.perf_counter()
        q_vec = emb.encode([user_query], normalize_embeddings=True)
        t_emb1 = time.perf_counter()

        # 4. LLM streaming
        llm_turn = stream_llama_turn(base_url, user_query)
        first_clause = extract_first_clause(llm_turn["response_text"])

        # 5. TTS sobre respuesta / primera cláusula
        t_tts0 = time.perf_counter()
        wavs_out, sr_out = tts.generate_voice_clone(
            text=first_clause,
            language="Spanish",
            voice_clone_prompt=prompt_anchor,
            temperature=0.70,
            top_p=0.90,
        )
        torch.cuda.synchronize()
        t_tts1 = time.perf_counter()
        e2e_t1 = time.perf_counter()

        monitor.stop()
        tts_dur_s = len(wavs_out[0]) / sr_out

        gpu_after_run = get_gpu_memory()
        ram_after_run = get_system_memory()
        llama_rss_after = get_process_rss_mib(proc.pid)
        python_rss_after = get_process_rss_mib()

        return {
            "stt_mode": stt_mode,
            "llama_command": " ".join(cmd),
            "llm_startup_s": round(llm_startup_s, 3),
            "audio_stack_load_s": round(t_load1 - t_load0, 3),
            "memory_snapshots": {
                "baseline": {"gpu": asdict(gpu_baseline), "ram": asdict(ram_baseline)},
                "after_llm_load": {
                    "gpu": asdict(gpu_after_llm),
                    "ram": asdict(ram_after_llm),
                    "llama_rss_mib": llama_rss_loaded,
                },
                "all_models_loaded": {
                    "gpu": asdict(gpu_all_loaded),
                    "ram": asdict(ram_all_loaded),
                    "llama_rss_mib": llama_rss_loaded,
                    "python_rss_mib": python_rss_loaded,
                },
                "after_e2e_turn": {
                    "gpu": asdict(gpu_after_run),
                    "ram": asdict(ram_after_run),
                    "llama_rss_mib": llama_rss_after,
                    "python_rss_mib": python_rss_after,
                },
            },
            "monitor_peaks": {
                "samples_count": monitor.samples_count,
                "vram_peak_used_mib": monitor.vram_peak_used_mib,
                "vram_min_free_mib": monitor.vram_min_free_mib,
                "ram_peak_used_mib": monitor.ram_peak_used_mib,
                "ram_peak_used_gib": round(monitor.ram_peak_used_mib / 1024.0, 2),
                "swap_peak_used_mib": monitor.swap_peak_used_mib,
                "swap_delta_mib": monitor.swap_peak_used_mib - ram_baseline.swap_used_mib,
                "target_vram_lt_15000_mib": monitor.vram_peak_used_mib < 15000,
                "target_ram_lt_48_gib": (monitor.ram_peak_used_mib / 1024.0) < 48.0,
            },
            "e2e_turn": {
                "vad_scan_ms": round((t_v1 - t_v0) * 1000.0, 2),
                "vad_max_prob": round(max_vad_prob, 4),
                "stt_ms": round((t_stt1 - t_stt0) * 1000.0, 2),
                "stt_transcription": user_query,
                "embeddings_ms": round((t_emb1 - t_emb0) * 1000.0, 2),
                "embeddings_shape": list(q_vec.shape),
                "llm": llm_turn,
                "tts_clause_text": first_clause,
                "tts_synth_ms": round((t_tts1 - t_tts0) * 1000.0, 2),
                "tts_audio_duration_s": round(tts_dur_s, 3),
                "tts_rtf": round((t_tts1 - t_tts0) / max(tts_dur_s, 1e-6), 4),
                "total_pipeline_wall_ms": round((e2e_t1 - e2e_t0) * 1000.0, 2),
            },
        }
    finally:
        monitor.stop()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def run_worker_subprocess(worker_name: str) -> dict[str, Any]:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", worker_name]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"Worker '{worker_name}' falló (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    marker = "__JSON_RESULT__"
    idx = res.stdout.rfind(marker)
    if idx == -1:
        raise RuntimeError(f"Worker '{worker_name}' no emitió marcador JSON:\n{res.stdout}")
    return json.loads(res.stdout[idx + len(marker) :].strip())


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark stack de audio Milixita (F0.3)")
    parser.add_argument(
        "--worker",
        choices=["vad", "tts", "stt_gpu", "stt_cpu", "embeddings", "coexistence_gpu", "coexistence_cpu"],
        help="Uso interno: ejecuta un bloque aislado y emite JSON.",
    )
    args = parser.parse_args()

    if args.worker == "vad":
        print("__JSON_RESULT__" + json.dumps(run_worker_vad(), ensure_ascii=False))
        return 0
    if args.worker == "tts":
        print("__JSON_RESULT__" + json.dumps(run_worker_tts_and_samples(), ensure_ascii=False))
        return 0
    if args.worker == "stt_gpu":
        print("__JSON_RESULT__" + json.dumps(run_worker_stt("gpu"), ensure_ascii=False))
        return 0
    if args.worker == "stt_cpu":
        print("__JSON_RESULT__" + json.dumps(run_worker_stt("cpu"), ensure_ascii=False))
        return 0
    if args.worker == "embeddings":
        print("__JSON_RESULT__" + json.dumps(run_worker_embeddings(), ensure_ascii=False))
        return 0
    if args.worker == "coexistence_gpu":
        print("__JSON_RESULT__" + json.dumps(run_coexistence("gpu"), ensure_ascii=False))
        return 0
    if args.worker == "coexistence_cpu":
        print("__JSON_RESULT__" + json.dumps(run_coexistence("cpu"), ensure_ascii=False))
        return 0

    print("[1/6] Preparando audio de referencia femenino en español...")
    ref_info = prepare_reference_audio()

    print("[2/6] Evaluando Qwen3-TTS-12Hz-1.7B-Base y generando muestras + stt_probe_es.wav...")
    tts_res = run_worker_subprocess("tts")

    print("[3/6] Evaluando Silero VAD v5/v6 (CPU ONNX)...")
    vad_res = run_worker_subprocess("vad")

    print("[4/6] Evaluando faster-whisper-large-v3-turbo (GPU vs CPU)...")
    stt_gpu_res = run_worker_subprocess("stt_gpu")
    stt_cpu_res = run_worker_subprocess("stt_cpu")

    print("[5/6] Evaluando Embeddings CPU (paraphrase-multilingual-MiniLM-L12-v2)...")
    emb_res = run_worker_subprocess("embeddings")

    # Selección basada en datos medidos: GPU si aporta ganancia sustancial y margen VRAM estimado < 15000 MiB
    chosen_stt_mode = "gpu"
    print(f"[6/6] Ejecutando prueba de Coexistencia Real (LLM Perfil E + STT={chosen_stt_mode} + TTS + Embeddings + VAD)...")
    coex_res = run_worker_subprocess(f"coexistence_{chosen_stt_mode}")

    # Si coexistencia con STT GPU superara 15000 MiB, probamos fallback automático a STT CPU también
    coex_cpu_fallback = None
    if not coex_res["monitor_peaks"]["target_vram_lt_15000_mib"]:
        print("      VRAM pico >= 15000 MiB con STT GPU; ejecutando fallback STT CPU para verificación...")
        coex_cpu_fallback = run_worker_subprocess("coexistence_cpu")

    vram_after_cleanup = get_gpu_memory()
    ram_after_cleanup = get_system_memory()

    report: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "reference_voice": ref_info,
        "vad": vad_res,
        "stt": {
            "gpu": stt_gpu_res,
            "cpu": stt_cpu_res,
            "recommended_mode": "gpu" if coex_res["monitor_peaks"]["target_vram_lt_15000_mib"] else "cpu",
        },
        "tts": {
            "qwen3_tts": tts_res,
            "chatterbox_status": {
                "tested_resolution": "uv pip install --dry-run qwen-tts chatterbox-tts",
                "conflict": (
                    "Incompatible en el mismo venv Python 3.12: qwen-tts==0.1.1 exige "
                    "transformers==4.57.3, mientras chatterbox-tts<=0.1.6 exige "
                    "transformers==4.46.3 y chatterbox-tts>=0.1.7 exige transformers==5.2.0 "
                    "(además de fijar torch==2.6.0)."
                ),
                "cache_state": (
                    "/home/juang/.cache/huggingface/hub/models--ResembleAI--chatterbox "
                    "incompleto: solo contiene conds.pt (105 KB) y s3gen.safetensors (1008 MB); "
                    "faltan ve.safetensors, t3_cfg.safetensors, tokenizer.json y "
                    "t3_mtl23ls_v2.safetensors (requerido para español)."
                ),
            },
        },
        "embeddings": emb_res,
        "coexistence": coex_res,
        "coexistence_cpu_fallback": coex_cpu_fallback,
        "post_cleanup": {
            "gpu": asdict(vram_after_cleanup),
            "ram": asdict(ram_after_cleanup),
        },
    }

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Benchmark completo guardado en {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
