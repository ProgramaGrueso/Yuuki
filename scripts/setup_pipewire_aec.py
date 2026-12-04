#!/usr/bin/env python3
"""CLI para diagnosticar, generar e instalar la configuración PipeWire WebRTC AEC de Milixita."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from milixita.audio.pipewire_aec import (
    PIPEWIRE_AEC_CONF_DEFAULT_PATH,
    PipeWireAECStatus,
    generate_pipewire_aec_conf,
    inspect_pipewire_aec_status,
    install_pipewire_aec_conf,
)


def format_status_report(status: PipeWireAECStatus) -> str:
    """Formatea un diagnóstico legible del estado actual de PipeWire AEC."""
    lines = [
        "=== Diagnóstico PipeWire WebRTC AEC (Milixita) ===",
        f"pactl disponible      : {'SÍ' if status.pactl_available else 'NO'}",
        f"Archivo configurado   : {'SÍ' if status.config_installed else 'NO'} ({status.config_path})",
        f"Micrófono Fifine      : {'DETECTADO' if status.fifine_mic_present else 'NO DETECTADO'}",
        f"Salida Fifine         : {'DETECTADA' if status.fifine_output_present else 'NO DETECTADA'}",
        f"milixita_aec_source   : {'ACTIVO' if status.aec_source_present else 'AUSENTE'}",
        f"milixita_aec_sink     : {'ACTIVO' if status.aec_sink_present else 'AUSENTE'}",
        f"AEC operativo         : {'SÍ' if status.aec_active else 'NO'}",
    ]
    if status.error:
        lines.append(f"Detalle/Error         : {status.error}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser CLI de `setup_pipewire_aec.py`."""
    parser = argparse.ArgumentParser(
        description="Diagnóstico e instalación opcional de 50-milixita-aec.conf para PipeWire."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Inspecciona nodos PipeWire AEC y devuelve exit code 0 si está activo, 1 si no.",
    )
    parser.add_argument(
        "--print",
        action="store_true",
        dest="print_conf",
        help="Imprime por stdout el archivo 50-milixita-aec.conf generado.",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="Escribe ~/.config/pipewire/pipewire.conf.d/50-milixita-aec.conf (o --output).",
    )
    parser.add_argument(
        "--monitor-mode",
        action="store_true",
        help="Activa monitor.mode = true para altavoces con audio de escritorio simultáneo.",
    )
    parser.add_argument(
        "--restart-pipewire",
        action="store_true",
        help="Reinicia explícitamente pipewire/pipewire-pulse/wireplumber tras --install.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PIPEWIRE_AEC_CONF_DEFAULT_PATH,
        help="Ruta destino alternativa para el archivo .conf.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emite el diagnóstico en formato JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada principal de la CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.restart_pipewire and not args.install:
        print(
            "Error: --restart-pipewire solo puede usarse explícitamente junto con --install.",
            file=sys.stderr,
        )
        return 2

    if args.print_conf:
        print(generate_pipewire_aec_conf(monitor_mode=args.monitor_mode), end="")
        if not args.install and not args.check:
            return 0

    if args.install:
        written_path = install_pipewire_aec_conf(
            conf_path=args.output,
            monitor_mode=args.monitor_mode,
        )
        print(f"Configuración PipeWire AEC escrita en: {written_path}")
        if args.restart_pipewire:
            subprocess.run(
                ["systemctl", "--user", "restart", "pipewire", "pipewire-pulse", "wireplumber"],
                check=True,
            )
            print("Servicios PipeWire de usuario reiniciados.")
        else:
            print(
                "Nota: PipeWire no se reinició automáticamente. Para aplicar cambios ejecuta:\n"
                "  systemctl --user restart pipewire pipewire-pulse wireplumber"
            )
        if not args.check:
            return 0

    status = inspect_pipewire_aec_status(conf_path=args.output)
    if args.json_output:
        payload = {
            "pactl_available": status.pactl_available,
            "aec_source_present": status.aec_source_present,
            "aec_sink_present": status.aec_sink_present,
            "aec_active": status.aec_active,
            "fifine_mic_present": status.fifine_mic_present,
            "fifine_output_present": status.fifine_output_present,
            "config_installed": status.config_installed,
            "config_path": str(status.config_path),
            "error": status.error,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(format_status_report(status))
        if not args.check and not args.print_conf and not args.install:
            print("\nOpciones útiles: --print para ver el .conf | --install para escribirlo.")

    if args.check:
        return 0 if status.aec_active else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
