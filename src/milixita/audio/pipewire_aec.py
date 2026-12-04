"""Generación de configuración e inspección de nodos PipeWire WebRTC AEC."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


DEFAULT_FIFINE_INPUT_TARGET = (
    "alsa_input.usb-MV-SILICON_fifine_Microphone_20190808-00.mono-fallback"
)
DEFAULT_FIFINE_OUTPUT_TARGET = (
    "alsa_output.usb-MV-SILICON_fifine_Microphone_20190808-00.analog-stereo"
)

AEC_CAPTURE_NODE = "milixita_aec_capture"
AEC_SOURCE_NODE = "milixita_aec_source"
AEC_SINK_NODE = "milixita_aec_sink"
AEC_PLAYBACK_NODE = "milixita_aec_playback"

PIPEWIRE_AEC_CONF_DEFAULT_PATH = (
    Path.home() / ".config" / "pipewire" / "pipewire.conf.d" / "50-milixita-aec.conf"
)

WEBRTC_AEC_ARGS = (
    "webrtc.high_pass_filter=true "
    "webrtc.noise_suppression=true "
    "webrtc.voice_detection=false "
    "webrtc.transient_suppression=true "
    "webrtc.mobile_mode=false "
    "webrtc.gain_control=false"
)


@dataclass(frozen=True, slots=True)
class PipeWireNodeInfo:
    """Entrada parseada de `pactl list sources/sinks short`."""

    node_id: int
    name: str
    driver: str
    sample_spec: str
    state: str


@dataclass(frozen=True, slots=True)
class PipeWireAECStatus:
    """Estado actual de nodos PipeWire AEC y micrófono Fifine."""

    pactl_available: bool
    aec_source_present: bool
    aec_sink_present: bool
    aec_active: bool
    fifine_mic_present: bool
    fifine_output_present: bool
    config_installed: bool
    config_path: Path
    sources: tuple[PipeWireNodeInfo, ...]
    sinks: tuple[PipeWireNodeInfo, ...]
    error: str | None = None


def generate_pipewire_aec_conf(
    *,
    monitor_mode: bool = False,
    capture_target: str = DEFAULT_FIFINE_INPUT_TARGET,
    playback_target: str = DEFAULT_FIFINE_OUTPUT_TARGET,
) -> str:
    """Genera el contenido exacto de `50-milixita-aec.conf` para PipeWire 1.6.12."""
    monitor_flag = "true" if monitor_mode else "false"
    return (
        "# ~/.config/pipewire/pipewire.conf.d/50-milixita-aec.conf\n"
        "context.modules = [\n"
        "  { name = libpipewire-module-echo-cancel\n"
        "    args = {\n"
        '      library.name      = "aec/libspa-aec-webrtc"\n'
        '      node.latency      = "480/48000"\n'
        "      audio.rate        = 48000\n"
        "      buffer.max_size   = 40\n"
        '      buffer.play_delay = "480/48000"\n'
        f"      monitor.mode      = {monitor_flag}\n"
        f'      aec.args          = "{WEBRTC_AEC_ARGS}"\n'
        "\n"
        "      capture.props = {\n"
        f'        node.name        = "{AEC_CAPTURE_NODE}"\n'
        '        node.description = "Milixita AEC Capture (Fifine)"\n'
        f'        target.object    = "{capture_target}"\n'
        "        audio.channels   = 1\n"
        "        audio.position   = [ MONO ]\n"
        "        node.passive     = true\n"
        "      }\n"
        "      source.props = {\n"
        f'        node.name        = "{AEC_SOURCE_NODE}"\n'
        '        node.description = "Milixita Micrófono Limpio (AEC)"\n'
        '        media.class      = "Audio/Source"\n'
        "        audio.channels   = 1\n"
        "        audio.position   = [ MONO ]\n"
        "      }\n"
        "      sink.props = {\n"
        f'        node.name        = "{AEC_SINK_NODE}"\n'
        '        node.description = "Milixita Salida Voz (Referencia AEC)"\n'
        '        media.class      = "Audio/Sink"\n'
        "        audio.channels   = 2\n"
        "        audio.position   = [ FL FR ]\n"
        "      }\n"
        "      playback.props = {\n"
        f'        node.name        = "{AEC_PLAYBACK_NODE}"\n'
        '        node.description = "Milixita AEC Playback (Fifine)"\n'
        f'        target.object    = "{playback_target}"\n'
        "        audio.channels   = 2\n"
        "        audio.position   = [ FL FR ]\n"
        "        node.passive     = true\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "]\n"
    )


def install_pipewire_aec_conf(
    conf_path: Path | None = None,
    *,
    monitor_mode: bool = False,
    capture_target: str = DEFAULT_FIFINE_INPUT_TARGET,
    playback_target: str = DEFAULT_FIFINE_OUTPUT_TARGET,
) -> Path:
    """Escribe `50-milixita-aec.conf` en la ruta especificada (o `~/.config/pipewire/pipewire.conf.d/`)."""
    target = (conf_path or PIPEWIRE_AEC_CONF_DEFAULT_PATH).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    content = generate_pipewire_aec_conf(
        monitor_mode=monitor_mode,
        capture_target=capture_target,
        playback_target=playback_target,
    )
    target.write_text(content, encoding="utf-8")
    return target


def parse_pactl_short(output: str) -> list[PipeWireNodeInfo]:
    """Parsea la salida tabular de `pactl list sources/sinks short`."""
    nodes: list[PipeWireNodeInfo] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 5:
            parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        try:
            node_id = int(parts[0])
        except ValueError:
            continue
        nodes.append(
            PipeWireNodeInfo(
                node_id=node_id,
                name=parts[1].strip(),
                driver=parts[2].strip(),
                sample_spec=parts[3].strip(),
                state=parts[4].strip(),
            )
        )
    return nodes


def _build_status_from_outputs(
    *,
    sources_out: str,
    sinks_out: str,
    conf_path: Path,
    pactl_available: bool = True,
    error: str | None = None,
) -> PipeWireAECStatus:
    sources = tuple(parse_pactl_short(sources_out))
    sinks = tuple(parse_pactl_short(sinks_out))

    source_names = {node.name for node in sources}
    sink_names = {node.name for node in sinks}

    aec_source_present = AEC_SOURCE_NODE in source_names
    aec_sink_present = AEC_SINK_NODE in sink_names
    fifine_mic_present = (
        DEFAULT_FIFINE_INPUT_TARGET in source_names
        or any(
            "fifine" in node.name.lower() and not node.name.endswith(".monitor")
            for node in sources
        )
    )
    fifine_output_present = (
        DEFAULT_FIFINE_OUTPUT_TARGET in sink_names
        or any("fifine" in node.name.lower() for node in sinks)
    )

    return PipeWireAECStatus(
        pactl_available=pactl_available,
        aec_source_present=aec_source_present,
        aec_sink_present=aec_sink_present,
        aec_active=aec_source_present and aec_sink_present,
        fifine_mic_present=fifine_mic_present,
        fifine_output_present=fifine_output_present,
        config_installed=conf_path.is_file(),
        config_path=conf_path,
        sources=sources,
        sinks=sinks,
        error=error,
    )


def inspect_pipewire_aec_status(
    conf_path: Path | None = None,
    *,
    timeout_s: float = 3.0,
) -> PipeWireAECStatus:
    """Inspecciona de forma síncrona el estado de nodos PipeWire AEC vía `pactl`."""
    resolved_conf = (conf_path or PIPEWIRE_AEC_CONF_DEFAULT_PATH).expanduser()
    if shutil.which("pactl") is None:
        return _build_status_from_outputs(
            sources_out="",
            sinks_out="",
            conf_path=resolved_conf,
            pactl_available=False,
            error="Ejecutable 'pactl' no encontrado en PATH",
        )

    try:
        src_res = subprocess.run(
            ["pactl", "list", "sources", "short"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=True,
        )
        snk_res = subprocess.run(
            ["pactl", "list", "sinks", "short"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=True,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return _build_status_from_outputs(
            sources_out="",
            sinks_out="",
            conf_path=resolved_conf,
            pactl_available=True,
            error=f"Error ejecutando pactl: {exc}",
        )

    return _build_status_from_outputs(
        sources_out=src_res.stdout,
        sinks_out=snk_res.stdout,
        conf_path=resolved_conf,
        pactl_available=True,
    )


async def _run_pactl_async(args: list[str], timeout_s: float) -> str:
    proc = await asyncio.create_subprocess_exec(
        "pactl",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except TimeoutError as exc:
        proc.kill()
        await proc.wait()
        raise RuntimeError(f"Timeout ejecutando pactl {' '.join(args)}") from exc

    if proc.returncode != 0:
        err_text = stderr_b.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"pactl {' '.join(args)} falló ({proc.returncode}): {err_text}")
    return stdout_b.decode("utf-8", errors="replace")


async def inspect_pipewire_aec_status_async(
    conf_path: Path | None = None,
    *,
    timeout_s: float = 3.0,
) -> PipeWireAECStatus:
    """Inspecciona de forma asíncrona el estado de nodos PipeWire AEC vía `pactl`."""
    resolved_conf = (conf_path or PIPEWIRE_AEC_CONF_DEFAULT_PATH).expanduser()
    if shutil.which("pactl") is None:
        return _build_status_from_outputs(
            sources_out="",
            sinks_out="",
            conf_path=resolved_conf,
            pactl_available=False,
            error="Ejecutable 'pactl' no encontrado en PATH",
        )

    try:
        sources_out, sinks_out = await asyncio.gather(
            _run_pactl_async(["list", "sources", "short"], timeout_s),
            _run_pactl_async(["list", "sinks", "short"], timeout_s),
        )
    except (RuntimeError, OSError) as exc:
        return _build_status_from_outputs(
            sources_out="",
            sinks_out="",
            conf_path=resolved_conf,
            pactl_available=True,
            error=f"Error ejecutando pactl: {exc}",
        )

    return _build_status_from_outputs(
        sources_out=sources_out,
        sinks_out=sinks_out,
        conf_path=resolved_conf,
        pactl_available=True,
    )


__all__ = [
    "AEC_CAPTURE_NODE",
    "AEC_PLAYBACK_NODE",
    "AEC_SINK_NODE",
    "AEC_SOURCE_NODE",
    "DEFAULT_FIFINE_INPUT_TARGET",
    "DEFAULT_FIFINE_OUTPUT_TARGET",
    "PIPEWIRE_AEC_CONF_DEFAULT_PATH",
    "PipeWireAECStatus",
    "PipeWireNodeInfo",
    "WEBRTC_AEC_ARGS",
    "generate_pipewire_aec_conf",
    "inspect_pipewire_aec_status",
    "inspect_pipewire_aec_status_async",
    "install_pipewire_aec_conf",
    "parse_pactl_short",
]
