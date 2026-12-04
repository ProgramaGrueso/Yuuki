#!/usr/bin/env python3
"""Validación E2E real en GPU del backend completo `MilixitaApp` (Fase 7).

Ejecuta `MilixitaApp` completo sin `--mock-models` con `llama-server` en puerto
aislado (`18082`) y servidor WS en `127.0.0.1:18765`, verificando en español puro:
  1. Sesión de 6 turnos reales por WebSocket (`/ws/v1/control` + `/ws/v1/audio`),
     incluyendo entrada PCM `MLX1` (`docs/samples/stt_probe_es.wav` en bloques de
     `512` muestras), cambios de estilo vocal (`susurro`, `seria`, `normal`) y
     recuerdo persistente (`azul cobalto` y `Cusco`).
  2. Prueba real de barge-in en vivo (`voice.barge_in`) durante `SPEAKING`/`THINKING`,
     midiendo cancelación SSE, `tts.cancel_output` y recuperación en el turno siguiente.
  3. Persistencia tras reinicio completo de `MilixitaApp` sobre la misma DB SQLite WAL.
  4. Telemetría continua (`nvidia-smi` VRAM pico/libre, `free -m` RAM/swap delta,
     latencias STT/TTFT/TTS por turno).

Guarda el reporte estructurado en `docs/verify_e2e_gpu.json`.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gc
import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import soundfile as sf
import uvicorn
import websockets
from scipy.signal import resample_poly


REPO_ROOT = Path("/home/juang/projects/Milixita")
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milixita.app import MilixitaApp  # noqa: E402
from milixita.audio.vad import VAD_FRAME_SAMPLES, VAD_SAMPLE_RATE  # noqa: E402
from milixita.config import MilixitaSettings, VRAMMode  # noqa: E402
from milixita.server.ws_protocol import (  # noqa: E402
    AudioSampleFormat,
    AudioStreamType,
    ControlEnvelope,
    SessionHelloAckPayload,
    TtsCancelOutputPayload,
    pack_audio_frame,
    parse_envelope_payload,
    unpack_audio_frame,
)


DOCS_DIR = REPO_ROOT / "docs"
DEFAULT_BENCH_TTS_JSON = DOCS_DIR / "bench_tts_optim.json"
DEFAULT_OUT_JSON = DOCS_DIR / "verify_e2e_gpu.json"
DEFAULT_STT_PROBE = DOCS_DIR / "samples" / "stt_probe_es.wav"
DEFAULT_TTS_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


@dataclass(frozen=True, slots=True)
class GpuSnapshot:
    used_mib: int
    free_mib: int
    total_mib: int


@dataclass(frozen=True, slots=True)
class RamSnapshot:
    mem_total_mib: int
    mem_used_mib: int
    mem_available_mib: int
    swap_total_mib: int
    swap_used_mib: int


def get_gpu_memory() -> GpuSnapshot:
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


def get_ram_memory() -> RamSnapshot:
    try:
        out = subprocess.check_output(["free", "-m"], text=True, timeout=5.0)
        mem_vals: list[int] = []
        swap_vals: list[int] = []
        for line in out.splitlines():
            if line.startswith("Mem:"):
                mem_vals = [int(x) for x in re.findall(r"\d+", line)]
            elif line.startswith("Swap:"):
                swap_vals = [int(x) for x in re.findall(r"\d+", line)]
        return RamSnapshot(
            mem_total_mib=mem_vals[0],
            mem_used_mib=mem_vals[1],
            mem_available_mib=mem_vals[5],
            swap_total_mib=swap_vals[0],
            swap_used_mib=swap_vals[1],
        )
    except Exception:
        return RamSnapshot(
            mem_total_mib=0,
            mem_used_mib=0,
            mem_available_mib=0,
            swap_total_mib=0,
            swap_used_mib=0,
        )


class TelemetryMonitor:
    """Muestrea `nvidia-smi` y `free -m` cada 150 ms durante la validación E2E."""

    def __init__(self, interval_s: float = 0.15) -> None:
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline_gpu = get_gpu_memory()
        self.baseline_ram = get_ram_memory()
        self.vram_peak_used_mib = self.baseline_gpu.used_mib
        self.vram_min_free_mib = (
            self.baseline_gpu.free_mib if self.baseline_gpu.free_mib > 0 else 10**9
        )
        self.ram_peak_used_mib = self.baseline_ram.mem_used_mib
        self.swap_peak_used_mib = self.baseline_ram.swap_used_mib
        self.samples_count = 0

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            gpu = get_gpu_memory()
            ram = get_ram_memory()
            if gpu.used_mib > 0:
                self.vram_peak_used_mib = max(self.vram_peak_used_mib, gpu.used_mib)
                self.vram_min_free_mib = min(self.vram_min_free_mib, gpu.free_mib)
            if ram.mem_used_mib > 0:
                self.ram_peak_used_mib = max(self.ram_peak_used_mib, ram.mem_used_mib)
                self.swap_peak_used_mib = max(self.swap_peak_used_mib, ram.swap_used_mib)
            self.samples_count += 1
            self._stop.wait(self._interval_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        min_free = 0 if self.vram_min_free_mib == 10**9 else self.vram_min_free_mib
        return {
            "samples_count": self.samples_count,
            "baseline_gpu": asdict(self.baseline_gpu),
            "baseline_ram": asdict(self.baseline_ram),
            "vram_peak_used_mib": self.vram_peak_used_mib,
            "vram_min_free_mib": min_free,
            "ram_peak_used_mib": self.ram_peak_used_mib,
            "ram_delta_mib": self.ram_peak_used_mib - self.baseline_ram.mem_used_mib,
            "swap_peak_used_mib": self.swap_peak_used_mib,
            "swap_delta_mib": self.swap_peak_used_mib - self.baseline_ram.swap_used_mib,
        }


def resolve_tts_model_arg(raw_arg: str) -> str:
    """Resuelve `--tts-model` (acepta `auto` leyendo `docs/bench_tts_optim.json`)."""
    if raw_arg.strip().lower() != "auto":
        return raw_arg.strip()
    if DEFAULT_BENCH_TTS_JSON.is_file():
        try:
            data = json.loads(DEFAULT_BENCH_TTS_JSON.read_text(encoding="utf-8"))
            rec = data.get("recommendation", {}).get("recommended_tts_model")
            if isinstance(rec, str) and rec.strip():
                return rec.strip()
        except Exception:
            pass
    return DEFAULT_TTS_MODEL


def bind_loopback_socket(host: str, port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(16)
    sock.setblocking(False)
    return sock


def release_app_gpu_models(app: MilixitaApp | None) -> None:
    """Libera explícitamente modelos PyTorch/CTranslate2 de VRAM entre reinicios."""
    if app is not None:
        tts = getattr(app.turn_controller, "tts", None)
        if tts is not None:
            if hasattr(tts, "_model"):
                tts._model = None
            if hasattr(tts, "_style_prompts") and isinstance(tts._style_prompts, dict):
                tts._style_prompts.clear()
            if hasattr(tts, "_anchor_embedding"):
                tts._anchor_embedding = None
        stt = getattr(app.turn_controller, "stt", None)
        if stt is not None and hasattr(stt, "_model"):
            stt._model = None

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


def load_pcm16_chunks_512(wav_path: Path) -> list[bytes]:
    """Carga un WAV y lo convierte en bloques exactos de 512 muestras `PCM_S16LE` @ 16 kHz."""
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1, dtype=np.float32)
    arr = arr.reshape(-1)
    if int(sr) != VAD_SAMPLE_RATE and arr.size > 0:
        gcd = math.gcd(int(sr), VAD_SAMPLE_RATE)
        arr = resample_poly(arr, VAD_SAMPLE_RATE // gcd, int(sr) // gcd).astype(np.float32)

    clipped = np.clip(arr, -1.0, 1.0)
    pcm_i16 = np.rint(clipped * 32767.0).astype("<i2")
    rem = pcm_i16.size % VAD_FRAME_SAMPLES
    if rem != 0:
        pcm_i16 = np.concatenate(
            [pcm_i16, np.zeros((VAD_FRAME_SAMPLES - rem,), dtype="<i2")]
        )

    chunks: list[bytes] = []
    for start in range(0, pcm_i16.size, VAD_FRAME_SAMPLES):
        chunks.append(pcm_i16[start : start + VAD_FRAME_SAMPLES].tobytes())
    return chunks


async def recv_control_until(
    ws: Any,
    predicate: Any,
    *,
    collected: list[ControlEnvelope],
    timeout_s: float = 120.0,
) -> ControlEnvelope:
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            seen = [(e.type, e.payload) for e in collected[-10:]]
            raise TimeoutError(f"Timeout ({timeout_s}s) esperando evento WS. Últimos: {seen}")
        raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
        env = ControlEnvelope.model_validate_json(raw)
        collected.append(env)
        if predicate(env):
            return env


async def drain_audio_packets(
    ws_audio: Any,
    *,
    idle_timeout_s: float = 0.25,
    max_packets: int = 2000,
) -> dict[str, Any]:
    packets_count = 0
    total_pcm_bytes = 0
    sample_rates: set[int] = set()
    for _ in range(max_packets):
        try:
            pkt = await asyncio.wait_for(ws_audio.recv(), timeout=idle_timeout_s)
        except TimeoutError:
            break
        if isinstance(pkt, bytes):
            hdr, pcm_view = unpack_audio_frame(pkt)
            if hdr.stream_type is AudioStreamType.TTS_PCM_OUT:
                packets_count += 1
                total_pcm_bytes += len(pcm_view)
                sample_rates.add(hdr.sample_rate)
    duration_s = round(total_pcm_bytes / (2.0 * 24000.0), 3) if total_pcm_bytes > 0 else 0.0
    return {
        "packets_count": packets_count,
        "total_pcm_bytes": total_pcm_bytes,
        "audio_duration_s": duration_s,
        "sample_rates": sorted(sample_rates),
    }


def collect_turn_telemetry(
    events: list[ControlEnvelope],
    *,
    t_start: float,
    t_idle: float,
) -> dict[str, Any]:
    llm_deltas: list[str] = []
    ttft_ms: float | None = None
    tok_per_sec: float | None = None
    tts_chunks: list[dict[str, Any]] = []
    style_changes: list[dict[str, Any]] = []
    stt_info: dict[str, Any] | None = None

    for env in events:
        if env.type == "stt.transcript":
            stt_info = dict(env.payload)
        elif env.type == "llm.token":
            delta = env.payload.get("delta") or ""
            if delta:
                llm_deltas.append(str(delta))
            if ttft_ms is None and env.payload.get("ttft_ms") is not None:
                ttft_ms = float(env.payload["ttft_ms"])
            if env.payload.get("is_done") is True and env.payload.get("tok_per_sec") is not None:
                tok_per_sec = float(env.payload["tok_per_sec"])
        elif env.type == "tts.chunk_meta":
            tts_chunks.append(dict(env.payload))
        elif env.type == "voice.style_changed":
            style_changes.append(dict(env.payload))

    return {
        "turn_wall_ms": round((t_idle - t_start) * 1000.0, 2),
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "tok_per_sec": tok_per_sec,
        "assistant_text": "".join(llm_deltas).strip(),
        "stt_transcript": stt_info,
        "tts_chunks_count": len(tts_chunks),
        "tts_styles_used": [c.get("vocal_style") for c in tts_chunks],
        "style_changes": style_changes,
    }


async def run_text_turn_ws(
    ws_ctrl: Any,
    ws_audio: Any,
    *,
    text: str,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    events: list[ControlEnvelope] = []
    t_start = time.perf_counter()
    await ws_ctrl.send(
        json.dumps(
            {
                "v": 1,
                "type": "chat.send_text",
                "payload": {"text": text, "speak_response": True},
            },
            ensure_ascii=False,
        )
    )
    await recv_control_until(
        ws_ctrl,
        lambda e: e.type == "fsm.state_changed" and e.payload.get("to_state") == "IDLE",
        collected=events,
        timeout_s=timeout_s,
    )
    t_idle = time.perf_counter()
    audio_info = await drain_audio_packets(ws_audio, idle_timeout_s=0.18)
    summary = collect_turn_telemetry(events, t_start=t_start, t_idle=t_idle)
    summary["input_mode"] = "text"
    summary["user_text"] = text
    summary["tts_audio"] = audio_info
    return summary


async def run_audio_turn_ws(
    app: MilixitaApp,
    ws_ctrl: Any,
    ws_audio: Any,
    *,
    wav_path: Path,
    timeout_s: float = 150.0,
) -> dict[str, Any]:
    chunks = load_pcm16_chunks_512(wav_path)
    silence_chunk = b"\x00\x00" * VAD_FRAME_SAMPLES
    all_frames = ([silence_chunk] * 6) + chunks + ([silence_chunk] * 45)

    events: list[ControlEnvelope] = []
    t_start = time.perf_counter()
    for seq, pcm_bytes in enumerate(all_frames):
        frame_bytes = pack_audio_frame(
            AudioStreamType.MIC_PCM_IN,
            AudioSampleFormat.PCM_S16LE,
            pcm_bytes,
            epoch=app.turn_controller.active_epoch,
            turn_id=app.turn_controller.active_turn_id,
            seq=seq,
            sample_rate=VAD_SAMPLE_RATE,
        )
        await ws_audio.send(frame_bytes)
        await asyncio.sleep(0.004)

    t_audio_sent = time.perf_counter()
    stt_env = await recv_control_until(
        ws_ctrl,
        lambda e: e.type == "stt.transcript",
        collected=events,
        timeout_s=timeout_s,
    )
    stt_ms = round((time.perf_counter() - t_audio_sent) * 1000.0, 2)

    await recv_control_until(
        ws_ctrl,
        lambda e: e.type == "fsm.state_changed" and e.payload.get("to_state") == "IDLE",
        collected=events,
        timeout_s=timeout_s,
    )
    t_idle = time.perf_counter()
    audio_info = await drain_audio_packets(ws_audio, idle_timeout_s=0.18)
    summary = collect_turn_telemetry(events, t_start=t_start, t_idle=t_idle)
    summary["input_mode"] = "audio_mlx1"
    summary["wav_path"] = str(wav_path)
    summary["frames_512_sent"] = len(all_frames)
    summary["stt_latency_ms"] = stt_ms
    summary["user_text"] = stt_env.payload.get("text", "")
    summary["tts_audio"] = audio_info
    return summary


async def run_barge_in_test_ws(
    app: MilixitaApp,
    ws_ctrl: Any,
    ws_audio: Any,
) -> dict[str, Any]:
    await drain_audio_packets(ws_audio, idle_timeout_s=0.08)
    events: list[ControlEnvelope] = []

    prompt = (
        "Cuéntame un relato largo y detallado de al menos seis párrafos sobre la historia "
        "del Cusco, el Inti Raymi y los Andes peruanos, sin resumir."
    )
    await ws_ctrl.send(
        json.dumps(
            {
                "v": 1,
                "type": "chat.send_text",
                "payload": {"text": prompt, "speak_response": True},
            },
            ensure_ascii=False,
        )
    )

    # Esperar hasta SPEAKING (preferido) o al menos >= 6 tokens en THINKING
    token_count = 0
    trigger_state = "UNKNOWN"
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        raw = await asyncio.wait_for(ws_ctrl.recv(), timeout=max(1.0, deadline - time.monotonic()))
        env = ControlEnvelope.model_validate_json(raw)
        events.append(env)
        if env.type == "fsm.state_changed" and env.payload.get("to_state") == "SPEAKING":
            trigger_state = "SPEAKING"
            break
        if env.type == "llm.token" and env.payload.get("delta"):
            token_count += 1
            if token_count >= 12 and app.turn_controller.state.value in ("THINKING", "SPEAKING"):
                trigger_state = app.turn_controller.state.value
                break

    if trigger_state == "UNKNOWN":
        raise RuntimeError("No se alcanzó SPEAKING/THINKING antes del barge-in")

    t_send = time.perf_counter()
    await ws_ctrl.send(
        json.dumps(
            {
                "v": 1,
                "type": "voice.barge_in",
                "payload": {"reason": "ui_stop", "preserve_listening": False},
            }
        )
    )

    cancel_env = await recv_control_until(
        ws_ctrl,
        lambda e: e.type == "tts.cancel_output",
        collected=events,
        timeout_s=5.0,
    )
    t_cancel = time.perf_counter()
    _ = parse_envelope_payload(cancel_env)
    assert isinstance(parse_envelope_payload(cancel_env), TtsCancelOutputPayload)

    await recv_control_until(
        ws_ctrl,
        lambda e: e.type == "fsm.state_changed" and e.payload.get("to_state") == "IDLE",
        collected=events,
        timeout_s=5.0,
    )
    t_idle = time.perf_counter()

    residual_audio = await drain_audio_packets(ws_audio, idle_timeout_s=0.15)
    llm_stats = getattr(app.turn_controller.llm, "last_stream_stats", None)
    sse_cancelled = getattr(llm_stats, "cancelled", None) if llm_stats is not None else None

    # Turno de recuperación tras barge-in
    recovery = await run_text_turn_ws(
        ws_ctrl,
        ws_audio,
        text="Perfecto, ya te interrumpí; confírmame con una frase corta que todo sigue bien.",
        timeout_s=90.0,
    )

    return {
        "triggered_in_state": trigger_state,
        "cancel_output_latency_ms": round((t_cancel - t_send) * 1000.0, 2),
        "return_to_idle_ms": round((t_idle - t_send) * 1000.0, 2),
        "tts_cancel_output": cancel_env.payload,
        "sse_stream_cancelled": sse_cancelled,
        "residual_audio_drained": residual_audio,
        "recovery_turn": recovery,
        "passed": bool(
            cancel_env.type == "tts.cancel_output"
            and (t_idle - t_send) * 1000.0 < 500.0
            and len(recovery["assistant_text"]) > 0
        ),
    }


def make_settings(
    *,
    tmp_dir: Path,
    db_path: Path,
    tts_model_id: str,
    llama_threads: int,
    vram_mode: VRAMMode,
    llama_port: int,
    ws_port: int,
) -> MilixitaSettings:
    return MilixitaSettings(
        project_root=REPO_ROOT,
        data_dir=tmp_dir / "data",
        db_path=db_path,
        llama_host="127.0.0.1",
        llama_port=llama_port,
        llama_threads=llama_threads,
        vram_mode=vram_mode,
        ws_host="127.0.0.1",
        ws_port=ws_port,
        tts_model_id=tts_model_id,
        mock_models=False,
    )


async def start_app_and_uvicorn(
    app: MilixitaApp,
) -> tuple[uvicorn.Server, asyncio.Task[None], socket.socket]:
    app.write_session_token()
    if app.supervisor is not None:
        await app.supervisor.start(timeout_s=120.0, reuse_existing=False)

    sock = bind_loopback_socket(app.settings.ws_host, app.settings.ws_port)
    config = uvicorn.Config(
        app.app,
        host=app.settings.ws_host,
        port=app.settings.ws_port,
        log_level="warning",
        ws="websockets-sansio",
    )
    server = uvicorn.Server(config)
    server_task = asyncio.create_task(server.serve(sockets=[sock]))

    for _ in range(150):
        if server.started:
            break
        if server_task.done():
            exc = server_task.exception()
            raise RuntimeError(f"Uvicorn terminó prematuramente: {exc}")
        await asyncio.sleep(0.05)

    return server, server_task, sock


async def stop_app_and_uvicorn(
    app: MilixitaApp | None,
    server: uvicorn.Server | None,
    server_task: asyncio.Task[None] | None,
    sock: socket.socket | None,
) -> None:
    if server is not None:
        server.should_exit = True
    if server_task is not None:
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await asyncio.wait_for(server_task, timeout=10.0)
    if sock is not None:
        with contextlib.suppress(OSError):
            sock.close()
    if app is not None:
        with contextlib.suppress(Exception):
            await app.stop()
        release_app_gpu_models(app)


async def execute_e2e(args: argparse.Namespace) -> dict[str, Any]:
    tts_model_id = resolve_tts_model_arg(args.tts_model)
    stt_probe_path = args.stt_probe.expanduser().resolve()
    if not stt_probe_path.is_file():
        raise FileNotFoundError(f"Audio de prueba STT no encontrado: {stt_probe_path}")

    monitor = TelemetryMonitor(interval_s=0.15)
    monitor.start()

    orig_xdg_runtime = os.environ.get("XDG_RUNTIME_DIR")
    tmp_ctx = tempfile.TemporaryDirectory(prefix="milixita_e2e_gpu_")
    tmp_dir = Path(tmp_ctx.name)
    os.environ["XDG_RUNTIME_DIR"] = str(tmp_dir / "xdg_runtime")
    db_path = tmp_dir / "milixita_e2e_gpu.db"

    app1: MilixitaApp | None = None
    server1: uvicorn.Server | None = None
    server1_task: asyncio.Task[None] | None = None
    sock1: socket.socket | None = None

    app2: MilixitaApp | None = None
    server2: uvicorn.Server | None = None
    server2_task: asyncio.Task[None] | None = None
    sock2: socket.socket | None = None

    report: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {
            "tts_model_id": tts_model_id,
            "llama_threads": args.llama_threads,
            "vram_mode": args.vram_mode,
            "llama_port": args.llama_port,
            "ws_port": args.ws_port,
            "stt_probe_wav": str(stt_probe_path),
            "db_path": str(db_path),
        },
        "status": "running",
    }

    try:
        # =====================================================================
        # FASE 1: Arranque inicial de MilixitaApp + 6 turnos + Barge-in
        # =====================================================================
        settings1 = make_settings(
            tmp_dir=tmp_dir,
            db_path=db_path,
            tts_model_id=tts_model_id,
            llama_threads=args.llama_threads,
            vram_mode=args.vram_mode,
            llama_port=args.llama_port,
            ws_port=args.ws_port,
        )
        app1 = MilixitaApp(
            settings=settings1,
            no_llama_supervisor=False,
            session_id="sess-gpu-e2e-1",
            health_interval_s=2.0,
        )

        # Conectar extractor real con LlamaServerClient slot_id=1 para consolidar hechos
        async def _real_llm_extractor(prompt: str) -> str:
            return await app1.turn_controller.llm.complete_once(
                [{"role": "user", "content": prompt}],
                slot_id=1,
                temperature=0.1,
                max_tokens=768,
                response_format={"type": "json_object"},
            )

        app1.memory.consolidator.llm_extractor = _real_llm_extractor

        print(
            f"[1/4] Iniciando MilixitaApp #1 (llama port={args.llama_port}, "
            f"threads={args.llama_threads}, vram_mode={args.vram_mode}, tts={tts_model_id})..."
        )
        t_boot0 = time.perf_counter()
        server1, server1_task, sock1 = await start_app_and_uvicorn(app1)
        boot1_s = round(time.perf_counter() - t_boot0, 3)

        base_http = f"http://127.0.0.1:{args.ws_port}"
        base_ws = f"ws://127.0.0.1:{args.ws_port}"
        token1 = settings1.session_token

        async with httpx.AsyncClient(base_url=base_http, timeout=5.0) as client:
            health_res = await client.get(
                "/api/v1/health",
                headers={"Authorization": f"Bearer {token1}"},
            )
            health_res.raise_for_status()
            health_json1 = health_res.json()

        ctrl_url1 = f"{base_ws}/ws/v1/control?token={token1}"
        audio_url1 = f"{base_ws}/ws/v1/audio?token={token1}"

        turns_report: list[dict[str, Any]] = []
        async with (
            websockets.connect(ctrl_url1) as ws_ctrl,
            websockets.connect(audio_url1) as ws_audio,
        ):
            hello_buf: list[ControlEnvelope] = []
            await ws_ctrl.send(
                json.dumps(
                    {
                        "v": 1,
                        "type": "session.hello",
                        "payload": {
                            "client_name": "milixita-verify-e2e-gpu",
                            "client_version": "0.1.0",
                            "audio_mode": "ui_owns",
                            "preferred_in_rate": 16000,
                            "preferred_out_rate": 24000,
                        },
                    }
                )
            )
            ack_env = await recv_control_until(
                ws_ctrl,
                lambda e: e.type == "session.hello_ack",
                collected=hello_buf,
                timeout_s=10.0,
            )
            ack = parse_envelope_payload(ack_env)
            assert isinstance(ack, SessionHelloAckPayload)

            print("[2/4] Ejecutando sesión de 6 turnos reales por WebSocket...")
            # Turno 1: Audio binario MLX1 (blocks de 512 muestras)
            t1 = await run_audio_turn_ws(
                app1,
                ws_ctrl,
                ws_audio,
                wav_path=stt_probe_path,
                timeout_s=150.0,
            )
            t1["turn_number"] = 1
            turns_report.append(t1)

            # Turno 2: Recuerdo persistente
            t2 = await run_text_turn_ws(
                ws_ctrl,
                ws_audio,
                text=(
                    "Por favor recuerda esto sobre mí: mi color favorito es el azul cobalto "
                    "y vivo en Cusco."
                ),
            )
            t2["turn_number"] = 2
            turns_report.append(t2)

            # Turno 3: Cambio de estilo a susurro
            t3 = await run_text_turn_ws(
                ws_ctrl,
                ws_audio,
                text="Susúrrame por favor una frase breve y tranquila para descansar.",
            )
            t3["turn_number"] = 3
            turns_report.append(t3)

            # Turno 4: Cambio de estilo a seria
            t4 = await run_text_turn_ws(
                ws_ctrl,
                ws_audio,
                text="Ponte más seria y dime en dos frases por qué es importante ser puntual.",
            )
            t4["turn_number"] = 4
            turns_report.append(t4)

            # Turno 5: Vuelta a tono normal
            t5 = await run_text_turn_ws(
                ws_ctrl,
                ws_audio,
                text="Vuelve a tono normal y dime un saludo breve de buenas tardes.",
            )
            t5["turn_number"] = 5
            turns_report.append(t5)

            # Turno 6: Turno conversacional final de sesión 1
            t6 = await run_text_turn_ws(
                ws_ctrl,
                ws_audio,
                text="Muchas gracias, explícame en dos oraciones qué caracteriza al Cusco.",
            )
            t6["turn_number"] = 6
            turns_report.append(t6)

            print("[3/4] Ejecutando prueba real de barge-in en vivo + recuperación...")
            barge_in_report = await run_barge_in_test_ws(app1, ws_ctrl, ws_audio)

        # Consolidar turnos de sesión 1 antes de apagar app1
        cons_res = await app1.memory.consolidate_now(app1.session_id, include_protected=True)
        await app1.memory.end_session(app1.session_id, consolidate_remaining=False)
        facts_after_s1, total_facts_s1 = await app1.memory.query_facts(limit=50)
        fact_contents = [f.content for f in facts_after_s1]

        # Guardar además un resumen session_final con el resumen rolling generado
        rolling_sum = app1.memory.repository.get_active_rolling_summary(app1.session_id)
        if rolling_sum is not None:
            await app1.memory.save_summary(
                app1.session_id,
                "session_final",
                rolling_sum.start_turn_index,
                rolling_sum.end_turn_index,
                rolling_sum.summary_text,
                supersede_previous_rolling=False,
            )

        report["session_1"] = {
            "boot_s": boot1_s,
            "health": health_json1,
            "turns": turns_report,
            "style_checks": {
                "turn_3_susurro_ok": any(
                    sc.get("new_style") == "susurro" for sc in t3["style_changes"]
                )
                and ("susurro" in t3["tts_styles_used"]),
                "turn_4_seria_ok": any(
                    sc.get("new_style") == "seria" for sc in t4["style_changes"]
                )
                and ("seria" in t4["tts_styles_used"]),
                "turn_5_normal_ok": any(
                    sc.get("new_style") == "normal" for sc in t5["style_changes"]
                )
                and ("normal" in t5["tts_styles_used"]),
            },
            "barge_in": barge_in_report,
            "consolidation": {
                "consolidated_turns": cons_res.consolidated_turns,
                "used_fallback": cons_res.used_fallback,
                "summary_id": cons_res.summary_id,
                "upserted_fact_ids": cons_res.upserted_fact_ids,
                "total_facts_persisted": total_facts_s1,
                "persisted_fact_contents": fact_contents,
            },
        }

        # Cerrar app1 completamente y liberar GPU antes de reiniciar app2
        await stop_app_and_uvicorn(app1, server1, server1_task, sock1)
        app1, server1, server1_task, sock1 = None, None, None, None

        # =====================================================================
        # FASE 2: Reinicio completo de MilixitaApp sobre la misma DB SQLite WAL
        # =====================================================================
        print("[4/4] Reiniciando MilixitaApp #2 sobre la misma DB WAL y verificando recuerdo...")
        settings2 = make_settings(
            tmp_dir=tmp_dir,
            db_path=db_path,
            tts_model_id=tts_model_id,
            llama_threads=args.llama_threads,
            vram_mode=args.vram_mode,
            llama_port=args.llama_port,
            ws_port=args.ws_port,
        )
        app2 = MilixitaApp(
            settings=settings2,
            no_llama_supervisor=False,
            session_id="sess-gpu-e2e-2",
            health_interval_s=2.0,
        )
        t_boot2 = time.perf_counter()
        server2, server2_task, sock2 = await start_app_and_uvicorn(app2)
        boot2_s = round(time.perf_counter() - t_boot2, 3)

        integrity = app2.db.integrity_check()
        token2 = settings2.session_token
        ctrl_url2 = f"{base_ws}/ws/v1/control?token={token2}"
        audio_url2 = f"{base_ws}/ws/v1/audio?token={token2}"

        async with (
            websockets.connect(ctrl_url2) as ws_ctrl2,
            websockets.connect(audio_url2) as ws_audio2,
        ):
            hello_buf2: list[ControlEnvelope] = []
            await ws_ctrl2.send(
                json.dumps(
                    {
                        "v": 1,
                        "type": "session.hello",
                        "payload": {
                            "client_name": "milixita-verify-e2e-gpu-restart",
                            "client_version": "0.1.0",
                            "audio_mode": "ui_owns",
                            "preferred_in_rate": 16000,
                            "preferred_out_rate": 24000,
                        },
                    }
                )
            )
            await recv_control_until(
                ws_ctrl2,
                lambda e: e.type == "session.hello_ack",
                collected=hello_buf2,
                timeout_s=10.0,
            )

            recall_turn = await run_text_turn_ws(
                ws_ctrl2,
                ws_audio2,
                text="¿Cuál es mi color favorito y dónde vivo?",
                timeout_s=120.0,
            )

        ans_low = recall_turn["assistant_text"].casefold()
        recalled_color = ("azul" in ans_low) or ("cobalto" in ans_low)
        recalled_city = "cusco" in ans_low

        report["session_2_restart_persistence"] = {
            "boot_s": boot2_s,
            "sqlite_integrity_check": integrity,
            "recall_turn": recall_turn,
            "recalled_color_azul_cobalto": recalled_color,
            "recalled_city_cusco": recalled_city,
            "passed": bool(integrity == "ok" and recalled_color and recalled_city),
        }

        all_passed = bool(
            len(turns_report) == 6
            and bool(t1.get("stt_transcript", {}).get("text", "").strip())
            and all(len(t["assistant_text"]) > 0 for t in turns_report)
            and all(t["tts_audio"]["packets_count"] > 0 for t in turns_report)
            and report["session_1"]["style_checks"]["turn_3_susurro_ok"]
            and report["session_1"]["style_checks"]["turn_4_seria_ok"]
            and report["session_1"]["style_checks"]["turn_5_normal_ok"]
            and barge_in_report["passed"]
            and report["session_2_restart_persistence"]["passed"]
        )
        report["status"] = "passed" if all_passed else "failed"

    except Exception as exc:
        report["status"] = "error"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc().splitlines()[-12:]
    finally:
        await stop_app_and_uvicorn(app2, server2, server2_task, sock2)
        await stop_app_and_uvicorn(app1, server1, server1_task, sock1)

        telemetry = monitor.stop()
        gpu_final = get_gpu_memory()
        ram_final = get_ram_memory()
        report["telemetry"] = telemetry
        report["post_cleanup"] = {
            "gpu": asdict(gpu_final),
            "ram": asdict(ram_final),
        }

        if orig_xdg_runtime is None:
            os.environ.pop("XDG_RUNTIME_DIR", None)
        else:
            os.environ["XDG_RUNTIME_DIR"] = orig_xdg_runtime

        with contextlib.suppress(Exception):
            tmp_ctx.cleanup()

    return report


def print_summary(report: dict[str, Any], out_path: Path) -> None:
    print("\n=== VALIDACIÓN E2E GPU REAL (FASE 7) ===")
    cfg = report.get("config", {})
    print(
        f"Estado: {report.get('status')} | TTS: {cfg.get('tts_model_id')} | "
        f"Threads: {cfg.get('llama_threads')} | VRAM: {cfg.get('vram_mode')}"
    )

    s1 = report.get("session_1", {})
    for t in s1.get("turns", []):
        print(
            f"  Turno {t['turn_number']} ({t['input_mode']}): "
            f"wall={t['turn_wall_ms']}ms | ttft={t['ttft_ms']}ms | "
            f"tts_pkts={t['tts_audio']['packets_count']} | styles={t['tts_styles_used']}"
        )

    barge = s1.get("barge_in", {})
    if barge:
        print(
            f"  Barge-in ({barge.get('triggered_in_state')}): "
            f"cancel_ms={barge.get('cancel_output_latency_ms')} | "
            f"idle_ms={barge.get('return_to_idle_ms')} | "
            f"sse_cancelled={barge.get('sse_stream_cancelled')} | passed={barge.get('passed')}"
        )

    s2 = report.get("session_2_restart_persistence", {})
    if s2:
        print(
            f"  Reinicio SQLite WAL: integrity={s2.get('sqlite_integrity_check')} | "
            f"azul_cobalto={s2.get('recalled_color_azul_cobalto')} | "
            f"cusco={s2.get('recalled_city_cusco')} | passed={s2.get('passed')}"
        )

    tel = report.get("telemetry", {})
    post = report.get("post_cleanup", {}).get("gpu", {})
    if tel:
        print(
            f"  Telemetría: vram_peak={tel.get('vram_peak_used_mib')} MiB | "
            f"vram_min_free={tel.get('vram_min_free_mib')} MiB | "
            f"ram_delta={tel.get('ram_delta_mib')} MiB | "
            f"swap_delta={tel.get('swap_delta_mib')} MiB | "
            f"vram_post_cleanup={post.get('used_mib')} MiB"
        )
    if report.get("error"):
        print(f"  Error: {report['error']}")
    print(f"Reporte JSON: {out_path}\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validación E2E GPU completa de MilixitaApp sin --mock-models (Fase 7)."
    )
    parser.add_argument(
        "--tts-model",
        default=DEFAULT_TTS_MODEL,
        help=(
            "ID del modelo Qwen3-TTS (por defecto Qwen/Qwen3-TTS-12Hz-1.7B-Base; "
            "use 'auto' para leer el ganador de docs/bench_tts_optim.json)."
        ),
    )
    parser.add_argument(
        "--llama-threads",
        type=int,
        choices=(6, 8),
        default=6,
        help="Número de hilos CPU para llama-server (-t 6 u 8, por defecto 6).",
    )
    parser.add_argument(
        "--vram-mode",
        choices=("completo", "margen_ampliado"),
        default="completo",
        help="Perfil VRAM para llama-server (completo=4096 MiB MoE cache, margen_ampliado=2048 MiB).",
    )
    parser.add_argument(
        "--llama-port",
        type=int,
        default=18082,
        help="Puerto aislado para llama-server durante E2E (por defecto 18082).",
    )
    parser.add_argument(
        "--ws-port",
        type=int,
        default=18765,
        help="Puerto loopback para FastAPI/WebSocket durante E2E (por defecto 18765).",
    )
    parser.add_argument(
        "--stt-probe",
        type=Path,
        default=DEFAULT_STT_PROBE,
        help="Archivo WAV en español para el turno de audio MLX1 (por defecto docs/samples/stt_probe_es.wav).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help="Ruta de salida del reporte JSON (por defecto docs/verify_e2e_gpu.json).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_path = args.output_json.expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report = asyncio.run(execute_e2e(args))
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print_summary(report, out_path)
    return 0 if report.get("status") == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
