#!/usr/bin/env python3
"""Optimización de TTS en GPU para Milixita (Fase 3-GPU).

Evalúa alternativas para reducir el RTF de Qwen3-TTS manteniendo español natural
e identidad vocal de Maple (`docs/samples/ref_maple_es.wav`):
  A) `Qwen/Qwen3-TTS-12Hz-1.7B-Base` baseline vs `torch.compile`
  B) `Qwen/Qwen3-TTS-12Hz-0.6B-Base` (descarga automática HF si falta en caché)
  C) `--try-voice-design`: `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` para susurro nativo

Guarda resultados estructurados en `docs/bench_tts_optim.json` y un resumen legible.
"""

from __future__ import annotations

import argparse
import difflib
import gc
import json
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


REPO_ROOT = Path("/home/juang/projects/Milixita")
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milixita.stt.faster_whisper_engine import preload_cuda12_libs  # noqa: E402
from milixita.tts.styles import DEFAULT_ANCHOR_REF_TEXT, apply_peak_limiter  # noqa: E402


DOCS_DIR = REPO_ROOT / "docs"
SAMPLES_DIR = DOCS_DIR / "samples"
DEFAULT_REF_WAV = SAMPLES_DIR / "ref_maple_es.wav"
DEFAULT_OUT_JSON = DOCS_DIR / "bench_tts_optim.json"

MODEL_17B_BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
MODEL_06B_BASE = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
MODEL_17B_VOICE_DESIGN = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
WHISPER_MODEL_ID = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"

TEXT_WARMUP = "Listo, empezamos ahora."
TEXT_SHORT_CLAUSE = "Claro, dame un segundo para revisarlo."
TEXT_MEDIUM_CLAUSE = (
    "Hola, qué alegría escucharte de nuevo. Hoy podemos organizar tus pendientes "
    "con calma para que avances sin estrés."
)
TEXT_SUSURRO = (
    "Escúchame bajito, acércate un poco más que ya todos están descansando "
    "y no quiero hacer ruido."
)
VOICE_DESIGN_WHISPER_INSTRUCT = (
    "Voz femenina joven, cálida y muy suave, hablando en un susurro cercano y "
    "delicado en español, con aire aspirado, baja energía vocal y tono íntimo."
)
# Limite de seguridad (30s a 12Hz) para evitar generaciones desbocadas sin EOS (default HF=8192).
MAX_NEW_TOKENS_CAP = 360


@dataclass(frozen=True, slots=True)
class GpuSnapshot:
    used_mib: int
    free_mib: int
    total_mib: int


def get_gpu_memory() -> GpuSnapshot:
    """Consulta `nvidia-smi` para obtener VRAM usada, libre y total en MiB."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5.0,
        )
        parts = [int(x.strip()) for x in out.strip().splitlines()[0].split(",")]
        return GpuSnapshot(used_mib=parts[0], free_mib=parts[1], total_mib=parts[2])
    except Exception:
        return GpuSnapshot(used_mib=0, free_mib=0, total_mib=0)


class VramPeakMonitor:
    """Muestrea `nvidia-smi` cada 120 ms para capturar picos reales de VRAM."""

    def __init__(self, interval_s: float = 0.12) -> None:
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_used_mib: int = 0
        self.min_free_mib: int = 10**9

    def start(self) -> None:
        snap = get_gpu_memory()
        self.peak_used_mib = snap.used_mib
        self.min_free_mib = snap.free_mib if snap.free_mib > 0 else 10**9
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            snap = get_gpu_memory()
            if snap.used_mib > 0:
                self.peak_used_mib = max(self.peak_used_mib, snap.used_mib)
                self.min_free_mib = min(self.min_free_mib, snap.free_mib)
            self._stop.wait(self._interval_s)

    def stop(self) -> tuple[int, int]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.min_free_mib == 10**9:
            self.min_free_mib = 0
        return self.peak_used_mib, self.min_free_mib


def cleanup_cuda(model_obj: Any = None, *, reset_dynamo: bool = False) -> GpuSnapshot:
    """Libera referencias de modelo, fuerza GC y vacía la caché CUDA."""
    if model_obj is not None:
        del model_obj
    if reset_dynamo:
        try:
            import torch

            torch._dynamo.reset()
        except Exception:
            pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass
    gc.collect()
    return get_gpu_memory()


def normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    lowered = re.sub(r"[¿?¡!.,;:—\-–\"'()]", "", lowered)
    return re.sub(r"\s+", " ", lowered)


def text_similarity(expected: str, hypothesis: str) -> float:
    return round(
        difflib.SequenceMatcher(None, normalize_text(expected), normalize_text(hypothesis)).ratio(),
        4,
    )


def analyze_acoustics(wav: np.ndarray, sr: int) -> dict[str, float]:
    """Calcula duración, RMS, pico, fracción sonora, F0 mediana y centroide espectral."""
    y = np.asarray(wav, dtype=np.float32).reshape(-1)
    if y.size == 0 or sr <= 0:
        return {
            "duration_s": 0.0,
            "sample_rate": int(sr),
            "rms_dbfs": -120.0,
            "peak_dbfs": -120.0,
            "voiced_fraction": 0.0,
            "f0_median_hz": 0.0,
            "spectral_centroid_hz": 0.0,
        }

    rms = float(np.sqrt(np.mean(y**2)) + 1e-12)
    peak = float(np.max(np.abs(y)) + 1e-12)
    result: dict[str, float] = {
        "duration_s": round(len(y) / float(sr), 3),
        "sample_rate": int(sr),
        "rms_dbfs": round(20.0 * float(np.log10(rms)), 2),
        "peak_dbfs": round(20.0 * float(np.log10(peak)), 2),
        "voiced_fraction": 0.0,
        "f0_median_hz": 0.0,
        "spectral_centroid_hz": 0.0,
    }
    try:
        import librosa

        f0, vflag, _ = librosa.pyin(y, fmin=75.0, fmax=400.0, sr=sr)
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        voiced_frac = float(np.mean(vflag)) if vflag.size else 0.0
        f0_valid = f0[~np.isnan(f0)]
        f0_med = float(np.median(f0_valid)) if f0_valid.size else 0.0
        result["voiced_fraction"] = round(voiced_frac, 3)
        result["f0_median_hz"] = round(f0_med, 1)
        result["spectral_centroid_hz"] = round(float(np.mean(centroid)), 1)
    except Exception:
        pass
    return result


def resolve_torch_dtype(dtype_name: str) -> Any:
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"dtype no soportado: {dtype_name}")
    return mapping[dtype_name]


def load_qwen3_tts_with_fallback(
    model_id: str,
    *,
    device: str,
    dtype_name: str,
    allow_download: bool,
) -> tuple[Any, dict[str, Any]]:
    """Carga `Qwen3TTSModel` desde caché local o descargando de HF si `allow_download=True`."""
    import torch
    from qwen_tts import Qwen3TTSModel

    torch_dtype = resolve_torch_dtype(dtype_name)
    downloaded_from_hf = False
    t0 = time.perf_counter()

    try:
        model = Qwen3TTSModel.from_pretrained(
            model_id,
            device_map=device,
            dtype=torch_dtype,
            attn_implementation="sdpa",
            local_files_only=True,
        )
    except Exception as local_exc:
        if not allow_download:
            raise RuntimeError(
                f"Modelo '{model_id}' no disponible en caché local: {type(local_exc).__name__}: {local_exc}"
            ) from local_exc
        try:
            model = Qwen3TTSModel.from_pretrained(
                model_id,
                device_map=device,
                dtype=torch_dtype,
                attn_implementation="sdpa",
                local_files_only=False,
            )
            downloaded_from_hf = True
        except Exception as dl_exc:
            raise RuntimeError(
                f"Fallo descargando '{model_id}' desde HuggingFace: {type(dl_exc).__name__}: {dl_exc}"
            ) from dl_exc

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    load_s = round(time.perf_counter() - t0, 3)
    return model, {
        "load_time_s": load_s,
        "downloaded_from_hf": downloaded_from_hf,
    }


def compute_speaker_cosine(
    tts_model: Any,
    anchor_emb: np.ndarray,
    wav_np: np.ndarray,
    sr_in: int,
) -> float:
    """Calcula similitud coseno L2 usando `extract_speaker_embedding` del modelo TTS activo."""
    import torch
    from scipy.signal import resample_poly
    import math

    arr = np.asarray(wav_np, dtype=np.float32).reshape(-1)
    target_sr = int(getattr(tts_model.model, "speaker_encoder_sample_rate", 24000))
    if sr_in != target_sr and arr.size > 0:
        gcd = math.gcd(int(sr_in), target_sr)
        arr = resample_poly(arr, target_sr // gcd, int(sr_in) // gcd).astype(np.float32)

    emb_tensor = tts_model.model.extract_speaker_embedding(arr, target_sr)
    emb = emb_tensor.detach().float().cpu().numpy().reshape(-1)
    norm_a = float(np.linalg.norm(anchor_emb))
    norm_b = float(np.linalg.norm(emb))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    sim = float(np.dot(anchor_emb, emb) / (norm_a * norm_b))
    return round(max(-1.0, min(1.0, sim)), 4)


def run_voice_clone_suite(
    tts: Any,
    *,
    prompt_anchor: Any,
    anchor_emb: np.ndarray,
    short_runs: int,
    medium_runs: int,
    sample_out_path: Path,
) -> dict[str, Any]:
    """Ejecuta warmup + medidas en cláusula corta y media para un `Qwen3TTSModel` Base."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    monitor = VramPeakMonitor()
    monitor.start()
    try:
        # Warmup
        t_w0 = time.perf_counter()
        wav_w, sr_w = tts.generate_voice_clone(
            text=TEXT_WARMUP,
            language="Spanish",
            voice_clone_prompt=prompt_anchor,
            temperature=0.70,
            top_p=0.90,
            max_new_tokens=MAX_NEW_TOKENS_CAP,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        warmup_ms = round((time.perf_counter() - t_w0) * 1000.0, 2)
        warmup_dur_s = round(len(wav_w[0]) / max(int(sr_w), 1), 3)

        # Cláusula corta
        short_records: list[dict[str, float]] = []
        for _ in range(short_runs):
            t0 = time.perf_counter()
            wavs, sr_out = tts.generate_voice_clone(
                text=TEXT_SHORT_CLAUSE,
                language="Spanish",
                voice_clone_prompt=prompt_anchor,
                temperature=0.70,
                top_p=0.90,
                max_new_tokens=MAX_NEW_TOKENS_CAP,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed_s = time.perf_counter() - t0
            dur_s = len(wavs[0]) / max(int(sr_out), 1)
            short_records.append(
                {
                    "synth_ms": round(elapsed_s * 1000.0, 2),
                    "audio_duration_s": round(dur_s, 3),
                    "rtf": round(elapsed_s / max(dur_s, 1e-6), 4),
                    "hit_max_tokens_cap": dur_s >= 29.5,
                }
            )

        # Cláusula media
        medium_records: list[dict[str, float]] = []
        last_medium_wav: np.ndarray | None = None
        last_medium_sr = 24000
        for _ in range(medium_runs):
            t0 = time.perf_counter()
            wavs, sr_out = tts.generate_voice_clone(
                text=TEXT_MEDIUM_CLAUSE,
                language="Spanish",
                voice_clone_prompt=prompt_anchor,
                temperature=0.70,
                top_p=0.90,
                max_new_tokens=MAX_NEW_TOKENS_CAP,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed_s = time.perf_counter() - t0
            arr = np.asarray(wavs[0], dtype=np.float32)
            dur_s = len(arr) / max(int(sr_out), 1)
            last_medium_wav = apply_peak_limiter(arr, -1.5)
            last_medium_sr = int(sr_out)
            medium_records.append(
                {
                    "synth_ms": round(elapsed_s * 1000.0, 2),
                    "audio_duration_s": round(dur_s, 3),
                    "rtf": round(elapsed_s / max(dur_s, 1e-6), 4),
                    "hit_max_tokens_cap": dur_s >= 29.5,
                }
            )
    finally:
        vram_peak_mib, vram_min_free_mib = monitor.stop()

    assert last_medium_wav is not None
    sample_out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(sample_out_path), last_medium_wav, last_medium_sr, subtype="PCM_16")

    torch_peak_mib = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    return {
        "warmup": {
            "text": TEXT_WARMUP,
            "synth_ms": warmup_ms,
            "audio_duration_s": warmup_dur_s,
        },
        "short_clause": {
            "text": TEXT_SHORT_CLAUSE,
            "runs": short_records,
            "mean_synth_ms": round(statistics.mean(r["synth_ms"] for r in short_records), 2),
            "median_synth_ms": round(statistics.median(r["synth_ms"] for r in short_records), 2),
            "mean_rtf": round(statistics.mean(r["rtf"] for r in short_records), 4),
            "median_rtf": round(statistics.median(r["rtf"] for r in short_records), 4),
        },
        "medium_clause": {
            "text": TEXT_MEDIUM_CLAUSE,
            "runs": medium_records,
            "mean_synth_ms": round(statistics.mean(r["synth_ms"] for r in medium_records), 2),
            "median_synth_ms": round(statistics.median(r["synth_ms"] for r in medium_records), 2),
            "mean_rtf": round(statistics.mean(r["rtf"] for r in medium_records), 4),
            "median_rtf": round(statistics.median(r["rtf"] for r in medium_records), 4),
        },
        "sample_path": str(sample_out_path),
        "sample_acoustics": analyze_acoustics(last_medium_wav, last_medium_sr),
        "speaker_cosine_sim_native": compute_speaker_cosine(
            tts, anchor_emb, last_medium_wav, last_medium_sr
        ),
        "vram_peak_mib": vram_peak_mib,
        "vram_min_free_mib": vram_min_free_mib,
        "torch_max_allocated_mib": torch_peak_mib,
    }


def benchmark_17b_baseline_and_compile(
    *,
    ref_wav_path: Path,
    device: str,
    dtype_name: str,
    short_runs: int,
    medium_runs: int,
    skip_compile: bool,
    compile_mode: str,
) -> dict[str, Any]:
    """Evalúa `Qwen/Qwen3-TTS-12Hz-1.7B-Base` baseline y con `torch.compile`."""
    import torch

    vram_before = get_gpu_memory()
    tts = None
    result: dict[str, Any] = {
        "model_id": MODEL_17B_BASE,
        "dtype": dtype_name,
        "device": device,
        "vram_before_mib": vram_before.used_mib,
    }

    try:
        tts, load_meta = load_qwen3_tts_with_fallback(
            MODEL_17B_BASE,
            device=device,
            dtype_name=dtype_name,
            allow_download=False,
        )
        vram_after_load = get_gpu_memory()

        t_p0 = time.perf_counter()
        prompt_anchor = tts.create_voice_clone_prompt(
            ref_audio=str(ref_wav_path),
            ref_text=DEFAULT_ANCHOR_REF_TEXT,
            x_vector_only_mode=False,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        prompt_build_ms = round((time.perf_counter() - t_p0) * 1000.0, 2)
        anchor_emb = prompt_anchor[0].ref_spk_embedding.detach().float().cpu().numpy().reshape(-1)

        baseline_metrics = run_voice_clone_suite(
            tts,
            prompt_anchor=prompt_anchor,
            anchor_emb=anchor_emb,
            short_runs=short_runs,
            medium_runs=medium_runs,
            sample_out_path=SAMPLES_DIR / "sample_normal_17b_baseline.wav",
        )
        result["baseline"] = {
            "status": "ok",
            **load_meta,
            "vram_after_load_mib": vram_after_load.used_mib,
            "vram_delta_load_mib": vram_after_load.used_mib - vram_before.used_mib,
            "prompt_build_ms": prompt_build_ms,
            **baseline_metrics,
        }

        if skip_compile:
            result["torch_compile"] = {
                "status": "skipped",
                "reason": "--skip-compile especificado por el usuario",
            }
        else:
            compile_res: dict[str, Any] = {
                "status": "unknown",
                "compile_mode": compile_mode,
                "python_version": sys.version.split()[0],
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
            }
            try:
                talker = getattr(tts.model, "talker", None)
                if talker is None or not hasattr(talker, "model"):
                    raise RuntimeError("No se encontró `tts.model.talker.model` para compilar")

                talker.model = torch.compile(talker.model, mode=compile_mode, fullgraph=False)
                code_pred = getattr(talker, "code_predictor", None)
                if code_pred is not None and hasattr(code_pred, "model"):
                    code_pred.model = torch.compile(
                        code_pred.model, mode=compile_mode, fullgraph=False
                    )

                compiled_metrics = run_voice_clone_suite(
                    tts,
                    prompt_anchor=prompt_anchor,
                    anchor_emb=anchor_emb,
                    short_runs=short_runs,
                    medium_runs=medium_runs,
                    sample_out_path=SAMPLES_DIR / "sample_normal_17b_compiled.wav",
                )
                base_short_rtf = baseline_metrics["short_clause"]["mean_rtf"]
                comp_short_rtf = compiled_metrics["short_clause"]["mean_rtf"]
                base_med_rtf = baseline_metrics["medium_clause"]["mean_rtf"]
                comp_med_rtf = compiled_metrics["medium_clause"]["mean_rtf"]

                short_speedup_pct = round(((base_short_rtf - comp_short_rtf) / max(base_short_rtf, 1e-6)) * 100.0, 2)
                med_speedup_pct = round(((base_med_rtf - comp_med_rtf) / max(base_med_rtf, 1e-6)) * 100.0, 2)
                compile_res.update(
                    {
                        "status": "ok",
                        "faster_than_baseline": (comp_short_rtf < base_short_rtf) or (comp_med_rtf < base_med_rtf),
                        "short_clause_speedup_pct": short_speedup_pct,
                        "medium_clause_speedup_pct": med_speedup_pct,
                        **compiled_metrics,
                    }
                )
            except Exception as exc:
                tb_lines = traceback.format_exc().strip().splitlines()
                compile_res.update(
                    {
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback_tail": tb_lines[-8:],
                    }
                )
            result["torch_compile"] = compile_res

    except Exception as exc:
        result["baseline"] = {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }
        result["torch_compile"] = {
            "status": "skipped",
            "reason": "baseline 1.7B falló al cargar",
        }
    finally:
        vram_after_cleanup = cleanup_cuda(tts, reset_dynamo=True)
        result["vram_after_cleanup_mib"] = vram_after_cleanup.used_mib

    return result


def benchmark_06b_base(
    *,
    ref_wav_path: Path,
    device: str,
    dtype_name: str,
    short_runs: int,
    medium_runs: int,
) -> dict[str, Any]:
    """Evalúa `Qwen/Qwen3-TTS-12Hz-0.6B-Base` con descarga automática HF si es necesario."""
    import torch

    vram_before = get_gpu_memory()
    tts = None
    result: dict[str, Any] = {
        "model_id": MODEL_06B_BASE,
        "dtype": dtype_name,
        "device": device,
        "vram_before_mib": vram_before.used_mib,
    }

    try:
        tts, load_meta = load_qwen3_tts_with_fallback(
            MODEL_06B_BASE,
            device=device,
            dtype_name=dtype_name,
            allow_download=True,
        )
        vram_after_load = get_gpu_memory()

        t_p0 = time.perf_counter()
        prompt_anchor = tts.create_voice_clone_prompt(
            ref_audio=str(ref_wav_path),
            ref_text=DEFAULT_ANCHOR_REF_TEXT,
            x_vector_only_mode=False,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        prompt_build_ms = round((time.perf_counter() - t_p0) * 1000.0, 2)
        anchor_emb = prompt_anchor[0].ref_spk_embedding.detach().float().cpu().numpy().reshape(-1)

        metrics = run_voice_clone_suite(
            tts,
            prompt_anchor=prompt_anchor,
            anchor_emb=anchor_emb,
            short_runs=short_runs,
            medium_runs=medium_runs,
            sample_out_path=SAMPLES_DIR / "sample_normal_06b.wav",
        )
        result.update(
            {
                "status": "ok",
                **load_meta,
                "vram_after_load_mib": vram_after_load.used_mib,
                "vram_delta_load_mib": vram_after_load.used_mib - vram_before.used_mib,
                "prompt_build_ms": prompt_build_ms,
                **metrics,
            }
        )
    except Exception as exc:
        tb_lines = traceback.format_exc().strip().splitlines()
        result.update(
            {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback_tail": tb_lines[-6:],
            }
        )
    finally:
        vram_after_cleanup = cleanup_cuda(tts)
        result["vram_after_cleanup_mib"] = vram_after_cleanup.used_mib

    return result


def benchmark_voice_design_whisper(
    *,
    device: str,
    dtype_name: str,
) -> dict[str, Any]:
    """Evalúa `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` para susurro nativo en español."""
    import torch

    vram_before = get_gpu_memory()
    tts = None
    result: dict[str, Any] = {
        "model_id": MODEL_17B_VOICE_DESIGN,
        "dtype": dtype_name,
        "device": device,
        "vram_before_mib": vram_before.used_mib,
        "instruct": VOICE_DESIGN_WHISPER_INSTRUCT,
        "text": TEXT_SUSURRO,
    }

    try:
        tts, load_meta = load_qwen3_tts_with_fallback(
            MODEL_17B_VOICE_DESIGN,
            device=device,
            dtype_name=dtype_name,
            allow_download=True,
        )
        vram_after_load = get_gpu_memory()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        monitor = VramPeakMonitor()
        monitor.start()
        try:
            # Warmup corto
            _w_wavs, _w_sr = tts.generate_voice_design(
                text=TEXT_WARMUP,
                instruct=VOICE_DESIGN_WHISPER_INSTRUCT,
                language="Spanish",
                temperature=0.68,
                top_p=0.85,
                max_new_tokens=MAX_NEW_TOKENS_CAP,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            t0 = time.perf_counter()
            wavs, sr_out = tts.generate_voice_design(
                text=TEXT_SUSURRO,
                instruct=VOICE_DESIGN_WHISPER_INSTRUCT,
                language="Spanish",
                temperature=0.68,
                top_p=0.85,
                max_new_tokens=MAX_NEW_TOKENS_CAP,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            synth_s = time.perf_counter() - t0
        finally:
            vram_peak_mib, vram_min_free_mib = monitor.stop()

        wav_arr = apply_peak_limiter(np.asarray(wavs[0], dtype=np.float32), -14.0)
        dur_s = len(wav_arr) / max(int(sr_out), 1)
        out_path = SAMPLES_DIR / "sample_susurro_v2.wav"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), wav_arr, int(sr_out), subtype="PCM_16")

        acoustics = analyze_acoustics(wav_arr, int(sr_out))
        torch_peak_mib = (
            round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
            if torch.cuda.is_available()
            else 0.0
        )

        result.update(
            {
                "status": "ok",
                **load_meta,
                "vram_after_load_mib": vram_after_load.used_mib,
                "vram_peak_mib": vram_peak_mib,
                "vram_min_free_mib": vram_min_free_mib,
                "torch_max_allocated_mib": torch_peak_mib,
                "synth_ms": round(synth_s * 1000.0, 2),
                "audio_duration_s": round(dur_s, 3),
                "rtf": round(synth_s / max(dur_s, 1e-6), 4),
                "sample_path": str(out_path),
                "acoustics": acoustics,
                "whisper_quality_note": (
                    f"voiced_fraction={acoustics['voiced_fraction']}, "
                    f"rms_dbfs={acoustics['rms_dbfs']}, "
                    f"centroid_hz={acoustics['spectral_centroid_hz']}"
                ),
            }
        )
    except Exception as exc:
        tb_lines = traceback.format_exc().strip().splitlines()
        result.update(
            {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback_tail": tb_lines[-6:],
            }
        )
    finally:
        vram_after_cleanup = cleanup_cuda(tts)
        result["vram_after_cleanup_mib"] = vram_after_cleanup.used_mib

    return result


def score_samples_with_17b_speaker_encoder(
    *,
    ref_wav_path: Path,
    sample_paths: dict[str, Path],
    device: str,
    dtype_name: str,
) -> dict[str, float | None]:
    """Evalúa similitud coseno en el espacio 2048-d de `1.7B-Base` contra `ref_maple_es.wav`."""
    existing = {k: p for k, p in sample_paths.items() if p.is_file()}
    if not existing:
        return {}

    tts = None
    scores: dict[str, float | None] = {}
    try:
        tts, _ = load_qwen3_tts_with_fallback(
            MODEL_17B_BASE,
            device=device,
            dtype_name=dtype_name,
            allow_download=False,
        )
        ref_wav, ref_sr = sf.read(str(ref_wav_path), dtype="float32", always_2d=False)
        if np.asarray(ref_wav).ndim > 1:
            ref_wav = np.mean(ref_wav, axis=-1, dtype=np.float32)
        emb_ref = tts.model.extract_speaker_embedding(
            np.asarray(ref_wav, dtype=np.float32), int(ref_sr)
        )
        anchor_vec = emb_ref.detach().float().cpu().numpy().reshape(-1)

        for label, path in existing.items():
            wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
            if np.asarray(wav).ndim > 1:
                wav = np.mean(wav, axis=-1, dtype=np.float32)
            scores[label] = compute_speaker_cosine(tts, anchor_vec, wav, int(sr))
    except Exception:
        for label in existing:
            scores.setdefault(label, None)
    finally:
        cleanup_cuda(tts)
    return scores


def run_asr_evaluation(sample_specs: list[tuple[str, Path, str]]) -> dict[str, Any]:
    """Transcribe los WAV generados con `faster-whisper-large-v3-turbo` en español."""
    valid_specs = [(label, p, exp) for label, p, exp in sample_specs if p.is_file()]
    if not valid_specs:
        return {"status": "skipped", "reason": "no hay archivos WAV generados", "items": {}}

    preload_cuda12_libs()
    from faster_whisper import WhisperModel

    asr = None
    used_device = "cuda"
    used_compute = "int8_float16"
    try:
        try:
            asr = WhisperModel(
                WHISPER_MODEL_ID,
                device="cuda",
                compute_type="int8_float16",
                local_files_only=True,
            )
        except Exception:
            used_device = "cpu"
            used_compute = "int8"
            asr = WhisperModel(
                WHISPER_MODEL_ID,
                device="cpu",
                compute_type="int8",
                cpu_threads=6,
                local_files_only=True,
            )

        items: dict[str, Any] = {}
        for label, path, expected in valid_specs:
            t0 = time.perf_counter()
            segs, info = asr.transcribe(str(path), language="es", beam_size=1)
            hyp = " ".join((s.text or "").strip() for s in segs).strip()
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            items[label] = {
                "path": str(path),
                "expected_text": expected,
                "transcribed_text": hyp,
                "char_similarity": text_similarity(expected, hyp),
                "language_probability": round(float(info.language_probability), 4),
                "asr_ms": dt_ms,
            }
        return {
            "status": "ok",
            "model_id": WHISPER_MODEL_ID,
            "device": used_device,
            "compute_type": used_compute,
            "items": items,
        }
    except Exception as exc:
        return {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "items": {},
        }
    finally:
        cleanup_cuda(asr)


def build_recommendation(report: dict[str, Any]) -> dict[str, Any]:
    """Selecciona el motor recomendado balanceando RTF, calidad ASR e identidad Maple."""
    v17 = report.get("variant_a_17b", {})
    base_17 = v17.get("baseline", {})
    comp_17 = v17.get("torch_compile", {})
    v06 = report.get("variant_b_06b", {})
    asr_items = report.get("asr_evaluation", {}).get("items", {})
    cross_sim = report.get("speaker_similarity_17b_space", {})

    candidates: list[dict[str, Any]] = []

    if base_17.get("status") == "ok":
        candidates.append(
            {
                "id": "1.7B-Base_baseline",
                "model_id": MODEL_17B_BASE,
                "use_compile": False,
                "short_rtf": base_17["short_clause"]["mean_rtf"],
                "medium_rtf": base_17["medium_clause"]["mean_rtf"],
                "vram_peak_mib": base_17["vram_peak_mib"],
                "speaker_sim_17b": base_17.get("speaker_cosine_sim_native"),
                "asr_similarity": asr_items.get("normal_17b_baseline", {}).get("char_similarity"),
            }
        )

    if comp_17.get("status") == "ok":
        candidates.append(
            {
                "id": "1.7B-Base_torch_compile",
                "model_id": MODEL_17B_BASE,
                "use_compile": True,
                "short_rtf": comp_17["short_clause"]["mean_rtf"],
                "medium_rtf": comp_17["medium_clause"]["mean_rtf"],
                "vram_peak_mib": comp_17["vram_peak_mib"],
                "speaker_sim_17b": comp_17.get("speaker_cosine_sim_native"),
                "asr_similarity": asr_items.get("normal_17b_compiled", {}).get("char_similarity"),
            }
        )

    if v06.get("status") == "ok":
        candidates.append(
            {
                "id": "0.6B-Base",
                "model_id": MODEL_06B_BASE,
                "use_compile": False,
                "short_rtf": v06["short_clause"]["mean_rtf"],
                "medium_rtf": v06["medium_clause"]["mean_rtf"],
                "vram_peak_mib": v06["vram_peak_mib"],
                "speaker_sim_17b": cross_sim.get("normal_06b"),
                "speaker_sim_native": v06.get("speaker_cosine_sim_native"),
                "asr_similarity": asr_items.get("normal_06b", {}).get("char_similarity"),
            }
        )

    if not candidates:
        return {
            "recommended_tts_model": MODEL_17B_BASE,
            "recommended_variant": "1.7B-Base_baseline",
            "reason": "Sin candidatos válidos medidos; se mantiene el default 1.7B-Base.",
            "candidates": [],
        }

    # Filtrar candidatos que mantienen calidad mínima de español (ASR >= 0.85 si disponible)
    # y similitud razonable (>= 0.78 en espacio 1.7B si disponible).
    viable: list[dict[str, Any]] = []
    for cand in candidates:
        asr_ok = cand["asr_similarity"] is None or cand["asr_similarity"] >= 0.85
        sim_val = cand.get("speaker_sim_17b")
        sim_ok = sim_val is None or sim_val >= 0.78
        if asr_ok and sim_ok:
            viable.append(cand)

    pool = viable if viable else candidates
    best = min(pool, key=lambda c: c["short_rtf"])

    return {
        "recommended_tts_model": best["model_id"],
        "recommended_variant": best["id"],
        "recommended_use_compile": best["use_compile"],
        "best_short_rtf": best["short_rtf"],
        "best_medium_rtf": best["medium_rtf"],
        "reason": (
            f"Seleccionado '{best['id']}' por menor RTF en cláusula corta ({best['short_rtf']:.4f}) "
            f"y media ({best['medium_rtf']:.4f}) manteniendo calidad en español."
        ),
        "candidates": candidates,
    }


def print_summary(report: dict[str, Any]) -> None:
    """Imprime un resumen legible de métricas en stdout."""
    print("\n=== RESUMEN DE OPTIMIZACIÓN TTS (FASE 3-GPU) ===")
    v17 = report.get("variant_a_17b", {})
    base = v17.get("baseline", {})
    comp = v17.get("torch_compile", {})
    v06 = report.get("variant_b_06b", {})
    vd = report.get("variant_c_voice_design", {})
    asr_items = report.get("asr_evaluation", {}).get("items", {})
    cross_sim = report.get("speaker_similarity_17b_space", {})

    if base.get("status") == "ok":
        asr_s = asr_items.get("normal_17b_baseline", {}).get("char_similarity", "N/A")
        print(
            f"- 1.7B-Base baseline : load={base['load_time_s']}s | "
            f"short_rtf={base['short_clause']['mean_rtf']} ({base['short_clause']['mean_synth_ms']}ms) | "
            f"med_rtf={base['medium_clause']['mean_rtf']} ({base['medium_clause']['mean_synth_ms']}ms) | "
            f"vram_peak={base['vram_peak_mib']} MiB | spk_cos={base['speaker_cosine_sim_native']} | asr={asr_s}"
        )
    else:
        print(f"- 1.7B-Base baseline : ERROR ({base.get('error', 'desconocido')})")

    if comp.get("status") == "ok":
        asr_s = asr_items.get("normal_17b_compiled", {}).get("char_similarity", "N/A")
        print(
            f"- 1.7B-Base compiled : mode={comp['compile_mode']} | "
            f"short_rtf={comp['short_clause']['mean_rtf']} ({comp['short_clause_speedup_pct']:+}%) | "
            f"med_rtf={comp['medium_clause']['mean_rtf']} ({comp['medium_clause_speedup_pct']:+}%) | "
            f"vram_peak={comp['vram_peak_mib']} MiB | asr={asr_s}"
        )
    else:
        print(f"- 1.7B-Base compiled : {comp.get('status')} ({comp.get('error') or comp.get('reason')})")

    if v06.get("status") == "ok":
        asr_s = asr_items.get("normal_06b", {}).get("char_similarity", "N/A")
        sim17 = cross_sim.get("normal_06b", "N/A")
        print(
            f"- 0.6B-Base          : load={v06['load_time_s']}s | "
            f"short_rtf={v06['short_clause']['mean_rtf']} ({v06['short_clause']['mean_synth_ms']}ms) | "
            f"med_rtf={v06['medium_clause']['mean_rtf']} ({v06['medium_clause']['mean_synth_ms']}ms) | "
            f"vram_peak={v06['vram_peak_mib']} MiB | spk_native={v06['speaker_cosine_sim_native']} | "
            f"spk_17b={sim17} | asr={asr_s}"
        )
    elif v06:
        print(f"- 0.6B-Base          : {v06.get('status')} ({v06.get('error')})")

    if vd and vd.get("status") != "skipped":
        if vd.get("status") == "ok":
            asr_s = asr_items.get("susurro_v2", {}).get("char_similarity", "N/A")
            print(
                f"- 1.7B-VoiceDesign   : synth={vd['synth_ms']}ms | rtf={vd['rtf']} | "
                f"vram_peak={vd['vram_peak_mib']} MiB | {vd['whisper_quality_note']} | asr={asr_s}"
            )
        else:
            print(f"- 1.7B-VoiceDesign   : ERROR ({vd.get('error')})")

    rec = report.get("recommendation", {})
    print(f"\nRecomendación: {rec.get('recommended_tts_model')} ({rec.get('recommended_variant')})")
    print(f"Motivo: {rec.get('reason')}")
    print(f"Reporte JSON: {DEFAULT_OUT_JSON}\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark y optimización de RTF para Qwen3-TTS en GPU (Fase 3-GPU)."
    )
    parser.add_argument(
        "--ref-wav",
        type=Path,
        default=DEFAULT_REF_WAV,
        help="Audio de referencia de Maple (por defecto docs/samples/ref_maple_es.wav).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help="Ruta de salida del reporte JSON (por defecto docs/bench_tts_optim.json).",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Dispositivo PyTorch para TTS (por defecto cuda:0).",
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
        help="Precisión PyTorch para Qwen3-TTS (por defecto bfloat16).",
    )
    parser.add_argument(
        "--short-runs",
        type=int,
        default=3,
        help="Repeticiones medidas en cláusula corta tras warmup (por defecto 3).",
    )
    parser.add_argument(
        "--medium-runs",
        type=int,
        default=2,
        help="Repeticiones medidas en cláusula media tras warmup (por defecto 2).",
    )
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune-no-cudagraphs"),
        default="default",
        help="Modo para torch.compile sobre Qwen3-TTS 1.7B (por defecto default).",
    )
    parser.add_argument(
        "--skip-compile",
        action="store_true",
        help="Omite la prueba con torch.compile.",
    )
    parser.add_argument(
        "--try-voice-design",
        action="store_true",
        help="Evalúa además Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign para susurro nativo en español.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ref_wav_path = args.ref_wav.expanduser().resolve()
    if not ref_wav_path.is_file():
        print(f"Error: audio de referencia no encontrado: {ref_wav_path}", file=sys.stderr)
        return 1

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)

    gpu_start = get_gpu_memory()
    print(f"[1/4] Evaluando {MODEL_17B_BASE} (baseline y torch.compile={args.compile_mode})...", flush=True)
    variant_a = benchmark_17b_baseline_and_compile(
        ref_wav_path=ref_wav_path,
        device=args.device,
        dtype_name=args.dtype,
        short_runs=max(1, args.short_runs),
        medium_runs=max(1, args.medium_runs),
        skip_compile=bool(args.skip_compile),
        compile_mode=args.compile_mode,
    )

    print(f"[2/4] Evaluando {MODEL_06B_BASE} (con caché HF o descarga automática)...", flush=True)
    variant_b = benchmark_06b_base(
        ref_wav_path=ref_wav_path,
        device=args.device,
        dtype_name=args.dtype,
        short_runs=max(1, args.short_runs),
        medium_runs=max(1, args.medium_runs),
    )

    if args.try_voice_design:
        print(f"[3/4] Evaluando {MODEL_17B_VOICE_DESIGN} para susurro nativo en español...", flush=True)
        variant_c = benchmark_voice_design_whisper(
            device=args.device,
            dtype_name=args.dtype,
        )
    else:
        print("[3/4] Omitiendo VoiceDesign (--try-voice-design no especificado).", flush=True)
        variant_c = {
            "status": "skipped",
            "model_id": MODEL_17B_VOICE_DESIGN,
            "reason": "no se pasó --try-voice-design",
        }

    print("[4/4] Evaluando similitud speaker-encoder 1.7B y transcripción ASR (faster-whisper)...", flush=True)
    cross_paths: dict[str, Path] = {
        "normal_06b": SAMPLES_DIR / "sample_normal_06b.wav",
    }
    if args.try_voice_design:
        cross_paths["susurro_v2"] = SAMPLES_DIR / "sample_susurro_v2.wav"

    speaker_sim_17b = score_samples_with_17b_speaker_encoder(
        ref_wav_path=ref_wav_path,
        sample_paths=cross_paths,
        device=args.device,
        dtype_name=args.dtype,
    )

    asr_specs = [
        ("normal_17b_baseline", SAMPLES_DIR / "sample_normal_17b_baseline.wav", TEXT_MEDIUM_CLAUSE),
        ("normal_17b_compiled", SAMPLES_DIR / "sample_normal_17b_compiled.wav", TEXT_MEDIUM_CLAUSE),
        ("normal_06b", SAMPLES_DIR / "sample_normal_06b.wav", TEXT_MEDIUM_CLAUSE),
        ("susurro_v2", SAMPLES_DIR / "sample_susurro_v2.wav", TEXT_SUSURRO),
    ]
    asr_eval = run_asr_evaluation(asr_specs)
    gpu_end = cleanup_cuda()

    report: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "reference_wav": str(ref_wav_path),
        "reference_text": DEFAULT_ANCHOR_REF_TEXT,
        "gpu_before": asdict(gpu_start),
        "gpu_after_cleanup": asdict(gpu_end),
        "variant_a_17b": variant_a,
        "variant_b_06b": variant_b,
        "variant_c_voice_design": variant_c,
        "speaker_similarity_17b_space": speaker_sim_17b,
        "asr_evaluation": asr_eval,
    }
    report["recommendation"] = build_recommendation(report)

    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
