#!/usr/bin/env python3
"""Benchmark reproducible de llama-server MoE para Milixita (Qwen4-35B-A3B).

Mide tiempo de arranque, VRAM base/pico (nvidia-smi), RSS del proceso (psutil),
delta de RAM/swap del sistema (free -m), TTFT en streaming SSE, cache hit
y velocidad de prompt/generación en conversación de 2 turnos en español puro.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
import psutil

DEFAULT_SERVER_BIN = "/mnt/Datos/llama-qwen4/build/bin/llama-server"
SYSTEM_SERVER_BIN = "/usr/bin/llama-server"
DEFAULT_MODEL = (
    "/home/juang/llm/qwen4-35b-a3b/UD-Q4_K_XL/"
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
)
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18081

SYSTEM_PROMPT = (
    "Eres Milixita, una asistente personal conversacional en español natural, "
    "directo y amable. Responde de forma clara, breve y sin rodeos."
)
TURN_1_USER = (
    "Hola Milixita, necesito organizar mi mañana: tengo una reunión técnica a las "
    "nueve, debo revisar unos documentos antes del mediodía y quiero salir a caminar "
    "treinta minutos. ¿Cómo me sugieres ordenar la mañana?"
)
TURN_2_USER = (
    "Perfecto, gracias. Y si la reunión se alarga media hora hasta las diez y media, "
    "¿cómo ajustamos lo demás sin sacrificar la caminata?"
)


@dataclass(frozen=True)
class ProfileSpec:
    """Definición de un perfil de ejecución para llama-server."""

    key: str
    name: str
    description: str
    extra_args: list[str]


DEFAULT_PROFILES: list[ProfileSpec] = [
    ProfileSpec(
        key="A",
        name="Perfil A (VRAM conservador)",
        description="Todas las capas MoE en CPU (--cpu-moe).",
        extra_args=[
            "-ngl", "999",
            "--cpu-moe",
            "-fa", "on",
            "-c", "16384",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-t", "8",
        ],
    ),
    ProfileSpec(
        key="B",
        name="Perfil B (Híbrido caché MoE 2048 MiB)",
        description="MoE en CPU con caché GPU de 2048 MiB (--cpu-moe --moe-cache-mib 2048).",
        extra_args=[
            "-ngl", "999",
            "--cpu-moe",
            "--moe-cache-mib", "2048",
            "-fa", "on",
            "-c", "16384",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-t", "8",
        ],
    ),
    ProfileSpec(
        key="C",
        name="Perfil C (Offload parcial --n-cpu-moe 32)",
        description=(
            "Primeras 32 de 40 capas MoE en CPU y últimas 8 capas en GPU "
            "para mantener VRAM < 9500 MiB."
        ),
        extra_args=[
            "-ngl", "999",
            "--n-cpu-moe", "32",
            "-fa", "on",
            "-c", "16384",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-t", "8",
        ],
    ),
    ProfileSpec(
        key="D",
        name="Perfil D (Híbrido caché MoE 4096 MiB)",
        description="MoE en CPU con caché GPU ampliada a 4096 MiB (< 9500 MiB VRAM).",
        extra_args=[
            "-ngl", "999",
            "--cpu-moe",
            "--moe-cache-mib", "4096",
            "-fa", "on",
            "-c", "16384",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-t", "8",
        ],
    ),
    ProfileSpec(
        key="E",
        name="Perfil E (Caché MoE 4096 MiB + --reasoning off)",
        description=(
            "Igual que Perfil D pero deshabilitando pensamiento previo "
            "para minimizar latencia al primer token hablado (TTS)."
        ),
        extra_args=[
            "-ngl", "999",
            "--cpu-moe",
            "--moe-cache-mib", "4096",
            "--reasoning", "off",
            "-fa", "on",
            "-c", "16384",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-t", "8",
        ],
    ),
]


@dataclass
class TurnMetrics:
    """Métricas medidas de un turno conversacional SSE."""

    turn: int
    prompt_user: str
    http_status: int
    ttft_any_ms: float | None
    ttft_content_ms: float | None
    total_time_ms: float
    prompt_n: int | None
    cache_n: int | None
    prompt_ms: float | None
    prompt_per_second: float | None
    predicted_n: int | None
    predicted_ms: float | None
    predicted_per_second: float | None
    reasoning_chars: int
    content_chars: int
    content_excerpt: str
    finish_reason: str | None


@dataclass
class SystemMemorySnapshot:
    """Lectura instantánea de memoria del sistema vía `free -m`."""

    mem_total_mib: int
    mem_used_mib: int
    mem_free_mib: int
    mem_available_mib: int
    swap_total_mib: int
    swap_used_mib: int


@dataclass
class ProfileResult:
    """Resultado completo de un perfil evaluado."""

    key: str
    name: str
    description: str
    command: list[str]
    command_str: str
    startup_s: float
    vram_before_mib: int
    vram_after_load_mib: int
    vram_peak_mib: int
    vram_delta_peak_mib: int
    rss_after_load_mib: float
    rss_peak_mib: float
    ram_before: SystemMemorySnapshot
    ram_after: SystemMemorySnapshot
    ram_used_delta_mib: int
    ram_available_delta_mib: int
    swap_used_delta_mib: int
    turns: list[TurnMetrics] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def get_gpu_vram_used_mib() -> int:
    """Consulta VRAM usada actual en MiB mediante nvidia-smi."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    first_line = out.strip().splitlines()[0].strip()
    return int(first_line)


def get_system_memory_free_m() -> SystemMemorySnapshot:
    """Lee memoria RAM y swap del sistema usando `free -m`."""
    out = subprocess.check_output(["free", "-m"], text=True)
    mem_vals: list[int] = []
    swap_vals: list[int] = []
    for line in out.splitlines():
        if line.startswith("Mem:"):
            mem_vals = [int(x) for x in re.findall(r"\d+", line)]
        elif line.startswith("Swap:"):
            swap_vals = [int(x) for x in re.findall(r"\d+", line)]
    if len(mem_vals) < 6 or len(swap_vals) < 2:
        raise RuntimeError(f"Salida inesperada de free -m:\n{out}")
    return SystemMemorySnapshot(
        mem_total_mib=mem_vals[0],
        mem_used_mib=mem_vals[1],
        mem_free_mib=mem_vals[2],
        mem_available_mib=mem_vals[5],
        swap_total_mib=swap_vals[0],
        swap_used_mib=swap_vals[1],
    )


def get_process_rss_mib(pid: int) -> float:
    """Obtiene RSS en MiB de un proceso (incluyendo hijos si existieran)."""
    try:
        proc = psutil.Process(pid)
        rss = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                rss += child.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return round(rss / (1024 * 1024), 2)
    except psutil.NoSuchProcess:
        return 0.0


class ResourceMonitor:
    """Hilo daemon para muestrear pico de VRAM y RSS durante la inferencia."""

    def __init__(self, pid: int, interval_s: float = 0.15) -> None:
        self._pid = pid
        self._interval_s = interval_s
        self._stop_event = threading.Event()
        self.vram_peak_mib = 0
        self.rss_peak_mib = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.vram_peak_mib = get_gpu_vram_used_mib()
        self.rss_peak_mib = get_process_rss_mib(self._pid)
        self._thread.start()

    def stop(self) -> tuple[int, float]:
        self._stop_event.set()
        self._thread.join(timeout=2.0)
        return self.vram_peak_mib, self.rss_peak_mib

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                vram = get_gpu_vram_used_mib()
                if vram > self.vram_peak_mib:
                    self.vram_peak_mib = vram
            except Exception:
                pass
            try:
                rss = get_process_rss_mib(self._pid)
                if rss > self.rss_peak_mib:
                    self.rss_peak_mib = rss
            except Exception:
                pass
            self._stop_event.wait(self._interval_s)


def terminate_process(proc: subprocess.Popen[str]) -> None:
    """Finaliza de forma segura un subproceso llama-server."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    if proc.stdout:
        try:
            proc.stdout.close()
        except Exception:
            pass


def verify_binary_support(
    binary_path: str,
    model_path: str,
    host: str,
    port: int,
) -> dict[str, Any]:
    """Verifica versión y carga mínima de modelo en un binario llama-server."""
    version_out = subprocess.check_output(
        [binary_path, "--version"], stderr=subprocess.STDOUT, text=True
    ).strip()
    cmd = [
        binary_path,
        "-m", model_path,
        "--host", host,
        "--port", str(port),
        "-ngl", "999",
        "--cpu-moe",
        "-fa", "on",
        "-c", "4096",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-t", "8",
    ]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    ok = False
    log_tail = ""
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 45:
            ret = proc.poll()
            if ret is not None:
                out, _ = proc.communicate()
                log_tail = "\n".join(out.splitlines()[-15:])
                break
            try:
                resp = httpx.get(f"http://{host}:{port}/health", timeout=1.0)
                if resp.status_code == 200:
                    ok = True
                    break
            except Exception:
                pass
            time.sleep(0.25)
    finally:
        terminate_process(proc)
    return {
        "binary": binary_path,
        "version": version_out,
        "supports_model": ok,
        "log_tail": log_tail,
    }


def wait_for_health(
    proc: subprocess.Popen[str],
    base_url: str,
    timeout_s: float = 120.0,
) -> float:
    """Espera hasta que /health responda 200 OK y devuelve el tiempo en segundos."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        ret = proc.poll()
        if ret is not None:
            out = proc.stdout.read() if proc.stdout else ""
            tail = "\n".join(out.splitlines()[-25:])
            raise RuntimeError(
                f"llama-server terminó prematuramente (código {ret}):\n{tail}"
            )
        try:
            resp = httpx.get(f"{base_url}/health", timeout=1.0)
            if resp.status_code == 200:
                return round(time.monotonic() - t0, 3)
        except httpx.HTTPError:
            pass
        time.sleep(0.15)
    raise TimeoutError(f"Timeout ({timeout_s}s) esperando {base_url}/health")


def run_chat_turn(
    client: httpx.Client,
    base_url: str,
    turn_num: int,
    messages: list[dict[str, str]],
    user_prompt: str,
    max_tokens: int = 384,
) -> tuple[TurnMetrics, str]:
    """Ejecuta un turno /v1/chat/completions con SSE y mide TTFT y timings."""
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "stream": True,
        "temperature": 0.6,
        "max_tokens": max_tokens,
    }

    t_start = time.monotonic()
    first_any_s: float | None = None
    first_content_s: float | None = None
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    finish_reason: str | None = None
    timings: dict[str, Any] = {}
    http_status = 0

    with client.stream(
        "POST", f"{base_url}/v1/chat/completions", json=payload
    ) as resp:
        http_status = resp.status_code
        resp.raise_for_status()
        for raw_line in resp.iter_lines():
            if not raw_line or not raw_line.startswith("data: "):
                continue
            data_str = raw_line[6:].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            now = time.monotonic()
            if "timings" in chunk and isinstance(chunk["timings"], dict):
                timings = chunk["timings"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice0 = choices[0]
            if choice0.get("finish_reason") is not None:
                finish_reason = choice0.get("finish_reason")
            delta = choice0.get("delta") or {}
            r_tok = delta.get("reasoning_content")
            c_tok = delta.get("content")
            if r_tok:
                if first_any_s is None:
                    first_any_s = now - t_start
                reasoning_parts.append(r_tok)
            if c_tok:
                if first_any_s is None:
                    first_any_s = now - t_start
                if first_content_s is None:
                    first_content_s = now - t_start
                content_parts.append(c_tok)

    total_ms = round((time.monotonic() - t_start) * 1000.0, 2)
    full_content = "".join(content_parts).strip()
    full_reasoning = "".join(reasoning_parts).strip()
    excerpt = re.sub(r"\s+", " ", full_content)[:220]

    def _round_opt(val: Any, digits: int = 2) -> float | None:
        return round(float(val), digits) if val is not None else None

    metrics = TurnMetrics(
        turn=turn_num,
        prompt_user=user_prompt,
        http_status=http_status,
        ttft_any_ms=_round_opt(first_any_s * 1000.0) if first_any_s is not None else None,
        ttft_content_ms=(
            _round_opt(first_content_s * 1000.0) if first_content_s is not None else None
        ),
        total_time_ms=total_ms,
        prompt_n=timings.get("prompt_n"),
        cache_n=timings.get("cache_n"),
        prompt_ms=_round_opt(timings.get("prompt_ms")),
        prompt_per_second=_round_opt(timings.get("prompt_per_second")),
        predicted_n=timings.get("predicted_n"),
        predicted_ms=_round_opt(timings.get("predicted_ms")),
        predicted_per_second=_round_opt(timings.get("predicted_per_second")),
        reasoning_chars=len(full_reasoning),
        content_chars=len(full_content),
        content_excerpt=excerpt,
        finish_reason=finish_reason,
    )
    return metrics, full_content


def benchmark_profile(
    profile: ProfileSpec,
    server_bin: str,
    model_path: str,
    host: str,
    port: int,
    max_tokens: int,
) -> ProfileResult:
    """Lanza llama-server con un perfil, mide recursos y ejecuta Turno 1 y 2."""
    vram_before = get_gpu_vram_used_mib()
    ram_before = get_system_memory_free_m()

    cmd = [
        server_bin,
        "-m", model_path,
        "--host", host,
        "--port", str(port),
        *profile.extra_args,
    ]
    base_url = f"http://{host}:{port}"

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        startup_s = wait_for_health(proc, base_url, timeout_s=120.0)
        vram_after_load = get_gpu_vram_used_mib()
        rss_after_load = get_process_rss_mib(proc.pid)

        monitor = ResourceMonitor(proc.pid, interval_s=0.12)
        monitor.start()
        turns: list[TurnMetrics] = []
        notes: list[str] = []
        try:
            with httpx.Client(timeout=180.0) as client:
                messages_t1 = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": TURN_1_USER},
                ]
                m1, ans1 = run_chat_turn(
                    client, base_url, 1, messages_t1, TURN_1_USER, max_tokens=max_tokens
                )
                turns.append(m1)

                messages_t2 = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": TURN_1_USER},
                    {"role": "assistant", "content": ans1},
                    {"role": "user", "content": TURN_2_USER},
                ]
                m2, _ans2 = run_chat_turn(
                    client, base_url, 2, messages_t2, TURN_2_USER, max_tokens=max_tokens
                )
                turns.append(m2)
        finally:
            vram_peak, rss_peak = monitor.stop()

        ram_after = get_system_memory_free_m()
        if vram_peak >= 9500:
            notes.append(
                f"ADVERTENCIA: VRAM pico ({vram_peak} MiB) alcanza o supera 9500 MiB."
            )
        return ProfileResult(
            key=profile.key,
            name=profile.name,
            description=profile.description,
            command=cmd,
            command_str=" ".join(cmd),
            startup_s=startup_s,
            vram_before_mib=vram_before,
            vram_after_load_mib=vram_after_load,
            vram_peak_mib=vram_peak,
            vram_delta_peak_mib=vram_peak - vram_before,
            rss_after_load_mib=rss_after_load,
            rss_peak_mib=rss_peak,
            ram_before=ram_before,
            ram_after=ram_after,
            ram_used_delta_mib=ram_after.mem_used_mib - ram_before.mem_used_mib,
            ram_available_delta_mib=(
                ram_after.mem_available_mib - ram_before.mem_available_mib
            ),
            swap_used_delta_mib=ram_after.swap_used_mib - ram_before.swap_used_mib,
            turns=turns,
            notes=notes,
        )
    finally:
        terminate_process(proc)
        time.sleep(1.5)


def check_lingering_llama_server() -> list[str]:
    """Verifica con pgrep que no queden procesos llama-server activos."""
    res = subprocess.run(
        ["pgrep", "-af", "llama-server"],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0 and res.stdout.strip():
        my_pid = str(os.getpid())
        lines = [
            line
            for line in res.stdout.strip().splitlines()
            if not line.startswith(f"{my_pid} ")
            and "pgrep -af llama-server" not in line
        ]
        return lines
    return []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark MoE de llama-server para Milixita (Qwen4-35B-A3B)."
    )
    parser.add_argument(
        "--server-bin",
        default=DEFAULT_SERVER_BIN,
        help=f"Ruta al binario llama-server (por defecto: {DEFAULT_SERVER_BIN}).",
    )
    parser.add_argument(
        "--verify-system-bin",
        action="store_true",
        help="Prueba primero /usr/bin/llama-server y registra compatibilidad.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Ruta al archivo GGUF principal.",
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--profiles",
        default="A,B,C,D,E",
        help="Lista separada por comas de claves de perfil a ejecutar (A,B,C,D,E).",
    )
    parser.add_argument("--max-tokens", type=int, default=640)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Ruta opcional para guardar resultados completos en JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected_keys = {k.strip().upper() for k in args.profiles.split(",") if k.strip()}
    profiles = [p for p in DEFAULT_PROFILES if p.key in selected_keys]
    if not profiles:
        print("Error: no se seleccionaron perfiles válidos.", file=sys.stderr)
        return 2

    binary_checks: list[dict[str, Any]] = []
    server_bin = args.server_bin
    if args.verify_system_bin and Path(SYSTEM_SERVER_BIN).exists():
        print(f"[check] Probando binario del sistema: {SYSTEM_SERVER_BIN}", flush=True)
        sys_check = verify_binary_support(
            SYSTEM_SERVER_BIN, args.model, args.host, args.port
        )
        binary_checks.append(sys_check)
        print(
            f"[check] {SYSTEM_SERVER_BIN} -> supports_model={sys_check['supports_model']}",
            flush=True,
        )
        if sys_check["supports_model"] and args.server_bin == DEFAULT_SERVER_BIN:
            server_bin = SYSTEM_SERVER_BIN

    bin_version = subprocess.check_output(
        [server_bin, "--version"], stderr=subprocess.STDOUT, text=True
    ).strip()
    print(f"[info] Binario activo: {server_bin}", flush=True)
    print(f"[info] Versión:\n{bin_version}", flush=True)

    results: list[ProfileResult] = []
    for profile in profiles:
        print(f"\n=== Ejecutando {profile.name} ===", flush=True)
        res = benchmark_profile(
            profile=profile,
            server_bin=server_bin,
            model_path=args.model,
            host=args.host,
            port=args.port,
            max_tokens=args.max_tokens,
        )
        results.append(res)
        t1, t2 = res.turns[0], res.turns[1]
        print(
            f"  Arranque: {res.startup_s}s | VRAM antes={res.vram_before_mib} MiB, "
            f"carga={res.vram_after_load_mib} MiB, pico={res.vram_peak_mib} MiB "
            f"(+{res.vram_delta_peak_mib} MiB)",
            flush=True,
        )
        print(
            f"  RSS carga={res.rss_after_load_mib} MiB, pico={res.rss_peak_mib} MiB | "
            f"RAM delta={res.ram_used_delta_mib:+d} MiB, "
            f"Swap delta={res.swap_used_delta_mib:+d} MiB",
            flush=True,
        )
        for t in (t1, t2):
            print(
                f"  Turno {t.turn}: TTFT_any={t.ttft_any_ms} ms, "
                f"TTFT_content={t.ttft_content_ms} ms | "
                f"pp={t.prompt_per_second} tok/s (n={t.prompt_n}, cache={t.cache_n}) | "
                f"gen={t.predicted_per_second} tok/s (n={t.predicted_n}) | "
                f"extracto='{t.content_excerpt[:90]}...'",
                flush=True,
            )

    lingering = check_lingering_llama_server()
    if lingering:
        print(
            f"[ADVERTENCIA] Procesos llama-server aún activos: {lingering}",
            file=sys.stderr,
        )
    else:
        print("\n[ok] pgrep confirma 0 procesos llama-server activos.", flush=True)

    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "server_bin": server_bin,
        "server_version": bin_version,
        "model_path": args.model,
        "binary_checks": binary_checks,
        "lingering_processes": lingering,
        "results": [asdict(r) for r in results],
    }

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"[ok] JSON guardado en {args.output_json}", flush=True)

    return 1 if lingering else 0


if __name__ == "__main__":
    raise SystemExit(main())
