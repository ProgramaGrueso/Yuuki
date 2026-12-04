"""Puente `sounddevice` opcional para modo `backend_owns` (Fases 2-5 sin UI Rust)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from milixita.audio.pipewire_aec import AEC_SINK_NODE, AEC_SOURCE_NODE
from milixita.audio.ring_buffer import DEFAULT_OUTPUT_SAMPLE_RATE, EpochAudioRingBuffer
from milixita.audio.types import AudioFrame
from milixita.audio.vad import VAD_FRAME_SAMPLES, VAD_SAMPLE_RATE


class AudioDeviceUnavailableError(RuntimeError):
    """Error claro cuando no hay dispositivo de audio disponible o `sounddevice` falla."""


@dataclass(frozen=True, slots=True)
class LocalAudioDeviceConfig:
    """Configuración de streams PortAudio/PipeWire en modo `backend_owns`."""

    input_device: str | int | None = None
    output_device: str | int | None = None
    input_sample_rate: int = VAD_SAMPLE_RATE
    output_sample_rate: int = DEFAULT_OUTPUT_SAMPLE_RATE
    input_blocksize: int = VAD_FRAME_SAMPLES  # 512 muestras = 32 ms @ 16 kHz
    output_blocksize: int = 240  # 10 ms @ 24 kHz (alineado a quantum 10 ms / fade 5 ms)
    prefer_aec_nodes: bool = True
    latency: str | float = "low"


def _import_sounddevice() -> Any:
    try:
        import sounddevice as sd
    except Exception as exc:  # pragma: no cover - depende del entorno del sistema
        raise AudioDeviceUnavailableError(
            f"No se pudo importar 'sounddevice'/PortAudio para captura local: {exc}"
        ) from exc
    return sd


def find_audio_device_index(
    name_substring: str,
    *,
    kind: Literal["input", "output"],
    sd_module: Any | None = None,
) -> int | None:
    """Busca el primer índice de dispositivo PortAudio que coincida con `name_substring`."""
    sd = sd_module or _import_sounddevice()
    try:
        devices = sd.query_devices()
    except Exception as exc:
        raise AudioDeviceUnavailableError(
            f"Error consultando dispositivos de audio en PortAudio: {exc}"
        ) from exc

    needle = name_substring.lower()
    channel_key = "max_input_channels" if kind == "input" else "max_output_channels"
    for idx, dev in enumerate(devices):
        if int(dev.get(channel_key, 0)) <= 0:
            continue
        if needle in str(dev.get("name", "")).lower():
            return idx
    return None


class LocalAudioBridge:
    """Puente bidireccional opcional `16 kHz` (512f mic) y `24 kHz` (`EpochAudioRingBuffer`).

    Si no existen dispositivos de audio o PortAudio no está disponible, falla al iniciar
    con `AudioDeviceUnavailableError` sin romper la importación del módulo.
    """

    def __init__(
        self,
        ring_buffer: EpochAudioRingBuffer,
        *,
        on_mic_frame: Callable[[AudioFrame], None] | None = None,
        mic_queue: asyncio.Queue[AudioFrame] | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        config: LocalAudioDeviceConfig | None = None,
        sd_module: Any | None = None,
    ) -> None:
        self.ring_buffer = ring_buffer
        self.on_mic_frame = on_mic_frame
        self.mic_queue = mic_queue
        self.loop = loop
        self.config = config or LocalAudioDeviceConfig()
        self._sd_override = sd_module

        self._input_stream: Any | None = None
        self._output_stream: Any | None = None
        self._running = False
        self._seq = 0
        self._current_turn_id = 0
        self._current_epoch = ring_buffer.active_epoch

    @property
    def is_running(self) -> bool:
        return self._running

    def update_context(self, *, turn_id: int | None = None, epoch: int | None = None) -> None:
        """Actualiza metadatos `(turn_id, epoch)` adjuntados a los frames capturados."""
        if turn_id is not None:
            self._current_turn_id = int(turn_id)
        if epoch is not None:
            self._current_epoch = int(epoch)

    def _resolve_device(
        self,
        sd: Any,
        explicit: str | int | None,
        preferred_aec_name: str,
        kind: Literal["input", "output"],
    ) -> int | str:
        if explicit is not None:
            try:
                info = sd.query_devices(explicit, kind=kind)
            except Exception as exc:
                raise AudioDeviceUnavailableError(
                    f"Dispositivo de {kind} solicitado no disponible ({explicit!r}): {exc}"
                ) from exc
            channel_key = "max_input_channels" if kind == "input" else "max_output_channels"
            if int(info.get(channel_key, 0)) <= 0:
                raise AudioDeviceUnavailableError(
                    f"El dispositivo {explicit!r} no tiene canales de {kind}"
                )
            return explicit

        if self.config.prefer_aec_nodes:
            aec_idx = find_audio_device_index(preferred_aec_name, kind=kind, sd_module=sd)
            if aec_idx is not None:
                return aec_idx

        try:
            default_dev = sd.query_devices(kind=kind)
        except Exception as exc:
            raise AudioDeviceUnavailableError(
                f"No hay dispositivo de {kind} predeterminado disponible: {exc}"
            ) from exc

        channel_key = "max_input_channels" if kind == "input" else "max_output_channels"
        if not default_dev or int(default_dev.get(channel_key, 0)) <= 0:
            raise AudioDeviceUnavailableError(
                f"No hay canales válidos en dispositivo de {kind} predeterminado"
            )
        return str(default_dev["name"])

    def _enqueue_frame_threadsafe(self, frame: AudioFrame) -> None:
        if self.mic_queue is None or self.loop is None or self.loop.is_closed():
            return

        def _push() -> None:
            assert self.mic_queue is not None
            if self.mic_queue.full():
                try:
                    self.mic_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                self.mic_queue.put_nowait(frame)
            except asyncio.QueueFull:
                pass

        self.loop.call_soon_threadsafe(_push)

    def _input_callback(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        del frames, time_info, status
        raw_bytes = bytes(indata)
        expected_bytes = self.config.input_blocksize * 2
        if len(raw_bytes) != expected_bytes:
            return
        seq = self._seq
        self._seq += 1
        frame = AudioFrame(
            pcm_s16le=raw_bytes,
            sample_rate=self.config.input_sample_rate,
            turn_id=self._current_turn_id,
            epoch=self.ring_buffer.active_epoch,
            seq=seq,
        )
        if self.on_mic_frame is not None:
            self.on_mic_frame(frame)
        if self.mic_queue is not None:
            self._enqueue_frame_threadsafe(frame)

    def _output_callback(self, outdata: Any, frames: int, time_info: Any, status: Any) -> None:
        del time_info, status
        pcm = self.ring_buffer.read_frame(frames)
        expected = frames * 2
        if len(pcm) < expected:
            pcm = pcm + (b"\x00" * (expected - len(pcm)))
        elif len(pcm) > expected:
            pcm = pcm[:expected]
        outdata[:] = pcm

    def start(self) -> None:
        """Abre y arranca los streams de entrada (`16 kHz`) y salida (`24 kHz`)."""
        if self._running:
            return

        sd = self._sd_override or _import_sounddevice()
        in_dev = self._resolve_device(sd, self.config.input_device, AEC_SOURCE_NODE, "input")
        out_dev = self._resolve_device(sd, self.config.output_device, AEC_SINK_NODE, "output")

        try:
            in_stream = sd.RawInputStream(
                samplerate=self.config.input_sample_rate,
                blocksize=self.config.input_blocksize,
                device=in_dev,
                channels=1,
                dtype="int16",
                latency=self.config.latency,
                callback=self._input_callback,
            )
            out_stream = sd.RawOutputStream(
                samplerate=self.config.output_sample_rate,
                blocksize=self.config.output_blocksize,
                device=out_dev,
                channels=1,
                dtype="int16",
                latency=self.config.latency,
                callback=self._output_callback,
            )
            in_stream.start()
            out_stream.start()
        except Exception as exc:
            for stream in (locals().get("in_stream"), locals().get("out_stream")):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            raise AudioDeviceUnavailableError(
                f"No se pudieron iniciar los streams de audio local (in={in_dev!r}, out={out_dev!r}): {exc}"
            ) from exc

        self._input_stream = in_stream
        self._output_stream = out_stream
        self._running = True

    def stop(self) -> None:
        """Detiene y cierra los streams de audio abiertos de forma segura e idempotente."""
        self._running = False
        for attr in ("_input_stream", "_output_stream"):
            stream = getattr(self, attr)
            setattr(self, attr, None)
            if stream is None:
                continue
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def close(self) -> None:
        self.stop()

    async def aclose(self) -> None:
        self.stop()

    def __enter__(self) -> LocalAudioBridge:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


__all__ = [
    "AudioDeviceUnavailableError",
    "LocalAudioBridge",
    "LocalAudioDeviceConfig",
    "find_audio_device_index",
]
