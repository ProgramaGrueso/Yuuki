#!/usr/bin/env python3
"""Comprueba si la GPU está libre para inferencia de Milixita (0 % carga GPU)."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_VRAM_BUSY_THRESHOLD_MIB = 2500
EXIT_GPU_FREE = 0
EXIT_GPU_BUSY = 10

GAME_PROCESS_PATTERNS: tuple[str, ...] = (
    "gamescope",
    "wine",
    "wine64",
    "wineserver",
    "proton",
    "fortnite",
    "fortniteclient",
    "epicgameslauncher",
    "steamapps/common",
    "dxvk",
    "vkd3d",
)


@dataclass(frozen=True, slots=True)
class ComputeAppInfo:
    """Proceso reportado por `nvidia-smi --query-compute-apps`."""

    pid: int
    process_name: str
    used_memory_mib: int | None


@dataclass(frozen=True, slots=True)
class GameProcessMatch:
    """Proceso detectado que corresponde a juego, Wine/Proton o gamescope."""

    pid: int
    comm: str
    cmdline: str
    matched_pattern: str


@dataclass(frozen=True, slots=True)
class GpuCheckResult:
    """Resultado consolidado de disponibilidad de GPU."""

    free: bool
    status: str
    reason: str | None
    vram_used_mib: int | None
    vram_free_mib: int | None
    threshold_mib: int
    compute_apps: tuple[ComputeAppInfo, ...]
    detected_game_processes: tuple[GameProcessMatch, ...]


def parse_gpu_memory_csv(output: str) -> tuple[int, int]:
    """Parsea `nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits`."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Salida vacía de nvidia-smi memory.used,memory.free")
    parts = [part.strip() for part in lines[0].split(",")]
    if len(parts) < 2:
        raise ValueError(f"Formato inesperado de memoria GPU: {lines[0]!r}")
    return int(parts[0]), int(parts[1])


def parse_compute_apps_csv(output: str) -> list[ComputeAppInfo]:
    """Parsea `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader`."""
    apps: list[ComputeAppInfo] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        mem_match = re.search(r"\d+", parts[2])
        used_mem = int(mem_match.group(0)) if mem_match else None
        apps.append(
            ComputeAppInfo(
                pid=pid,
                process_name=parts[1],
                used_memory_mib=used_mem,
            )
        )
    return apps


def _match_game_pattern(text: str, patterns: Iterable[str] = GAME_PROCESS_PATTERNS) -> str | None:
    lowered = text.lower()
    for pattern in patterns:
        if pattern in lowered:
            return pattern
    return None


def scan_proc_for_games(
    proc_root: Path = Path("/proc"),
    *,
    extra_apps: Iterable[ComputeAppInfo] = (),
) -> list[GameProcessMatch]:
    """Inspecciona `/proc` y apps CUDA en busca de juegos/Wine/Proton/Fortnite/gamescope."""
    matches: list[GameProcessMatch] = []
    seen_pids: set[int] = set()

    for app in extra_apps:
        pattern = _match_game_pattern(app.process_name)
        if pattern is not None:
            seen_pids.add(app.pid)
            matches.append(
                GameProcessMatch(
                    pid=app.pid,
                    comm=Path(app.process_name).name,
                    cmdline=app.process_name,
                    matched_pattern=pattern,
                )
            )

    if not proc_root.is_dir():
        return matches

    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in seen_pids:
            continue
        try:
            comm = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip()
            raw_cmd = (entry / "cmdline").read_bytes()
            cmdline = raw_cmd.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
        except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
            continue

        combined = f"{comm} {cmdline}".strip()
        pattern = _match_game_pattern(combined)
        if pattern is not None:
            seen_pids.add(pid)
            matches.append(
                GameProcessMatch(
                    pid=pid,
                    comm=comm,
                    cmdline=cmdline or comm,
                    matched_pattern=pattern,
                )
            )

    return matches


def evaluate_gpu_status(
    *,
    vram_used_mib: int,
    vram_free_mib: int,
    compute_apps: list[ComputeAppInfo],
    game_matches: list[GameProcessMatch],
    threshold_mib: int = DEFAULT_VRAM_BUSY_THRESHOLD_MIB,
) -> GpuCheckResult:
    """Evalúa las reglas de disponibilidad de GPU (juegos o VRAM > umbral)."""
    reasons: list[str] = []
    if game_matches:
        labels = ", ".join(
            f"{m.comm or m.matched_pattern}(pid={m.pid})" for m in game_matches[:3]
        )
        reasons.append(f"proceso de juego/Wine/gamescope activo: {labels}")

    if vram_used_mib > threshold_mib:
        reasons.append(f"VRAM utilizada {vram_used_mib} MiB > {threshold_mib} MiB")

    if reasons:
        return GpuCheckResult(
            free=False,
            status="GPU_BUSY",
            reason="; ".join(reasons),
            vram_used_mib=vram_used_mib,
            vram_free_mib=vram_free_mib,
            threshold_mib=threshold_mib,
            compute_apps=tuple(compute_apps),
            detected_game_processes=tuple(game_matches),
        )

    return GpuCheckResult(
        free=True,
        status="GPU_FREE",
        reason=None,
        vram_used_mib=vram_used_mib,
        vram_free_mib=vram_free_mib,
        threshold_mib=threshold_mib,
        compute_apps=tuple(compute_apps),
        detected_game_processes=(),
    )


def check_gpu_free(
    *,
    threshold_mib: int = DEFAULT_VRAM_BUSY_THRESHOLD_MIB,
    proc_root: Path = Path("/proc"),
    timeout_s: float = 5.0,
) -> GpuCheckResult:
    """Consulta `nvidia-smi` y `/proc` y devuelve `GpuCheckResult`."""
    try:
        mem_res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=True,
        )
        apps_res = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=True,
        )
        vram_used_mib, vram_free_mib = parse_gpu_memory_csv(mem_res.stdout)
        compute_apps = parse_compute_apps_csv(apps_res.stdout)
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        return GpuCheckResult(
            free=False,
            status="GPU_BUSY",
            reason=f"no se pudo verificar GPU con nvidia-smi ({exc})",
            vram_used_mib=None,
            vram_free_mib=None,
            threshold_mib=threshold_mib,
            compute_apps=(),
            detected_game_processes=(),
        )

    game_matches = scan_proc_for_games(proc_root=proc_root, extra_apps=compute_apps)
    return evaluate_gpu_status(
        vram_used_mib=vram_used_mib,
        vram_free_mib=vram_free_mib,
        compute_apps=compute_apps,
        game_matches=game_matches,
        threshold_mib=threshold_mib,
    )


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser CLI para `check_gpu_free.py`."""
    parser = argparse.ArgumentParser(
        description="Verifica si la GPU NVIDIA está libre para Milixita."
    )
    parser.add_argument(
        "--threshold-mib",
        type=int,
        default=DEFAULT_VRAM_BUSY_THRESHOLD_MIB,
        help="Umbral máximo de VRAM usada (MiB) antes de marcar GPU_BUSY.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emite el resultado en formato JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada principal del verificador de GPU."""
    args = build_parser().parse_args(argv)
    result = check_gpu_free(threshold_mib=args.threshold_mib)

    if args.json_output:
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    else:
        if result.free:
            print("GPU_FREE")
        else:
            print(f"GPU_BUSY: {result.reason}")

    return EXIT_GPU_FREE if result.free else EXIT_GPU_BUSY


if __name__ == "__main__":
    raise SystemExit(main())
