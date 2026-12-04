"""Ring buffer de salida `24 kHz` mono con `active_epoch` atómico y fade-out de 5 ms."""

from __future__ import annotations

import math
import threading
import time

import numpy as np


DEFAULT_OUTPUT_SAMPLE_RATE: int = 24000
DEFAULT_MAX_BUFFER_MS: int = 400
DEFAULT_FADE_MS: int = 5
_DB_FLOOR: float = 1e-6
_MIN_DB: float = -120.0


def pcm16_rms_and_peak_db(pcm_s16le: bytes | bytearray | memoryview) -> tuple[float, float, float]:
    """Calcula `(rms, rms_db, peak_db)` sobre PCM mono/interleaved `s16le`.

    Devuelve niveles en dBFS acotados inferiormente a `-120.0 dBFS` para mantener
    valores JSON finitos en silencio absoluto.
    """
    mv = memoryview(pcm_s16le)
    if len(mv) == 0:
        return (0.0, _MIN_DB, _MIN_DB)
    if len(mv) % 2 != 0:
        raise ValueError(
            f"pcm_s16le debe tener un número par de bytes, recibido {len(mv)}"
        )

    samples = np.frombuffer(mv, dtype="<i2").astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    peak = float(np.max(np.abs(samples)))

    rms_db = _MIN_DB if rms <= _DB_FLOOR else max(_MIN_DB, 20.0 * math.log10(rms))
    peak_db = _MIN_DB if peak <= _DB_FLOOR else max(_MIN_DB, 20.0 * math.log10(peak))
    return (rms, rms_db, peak_db)


class EpochAudioRingBuffer:
    """Ring buffer circular lock-safe para audio TTS (`24 kHz` mono `PCM_S16LE`).

    Mantiene como máximo `max_buffer_ms` (`400 ms` por defecto) de audio pendiente,
    descarta en $O(1)$ escrituras de épocas obsoletas y aplica un fade-out lineal
    de `5 ms` (`120` muestras @ `24 kHz`) al interrumpirse durante reproducción.
    """

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_OUTPUT_SAMPLE_RATE,
        max_buffer_ms: int = DEFAULT_MAX_BUFFER_MS,
        fade_ms: int = DEFAULT_FADE_MS,
        initial_epoch: int = 0,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate debe ser positivo, recibido {sample_rate}")
        if max_buffer_ms <= 0:
            raise ValueError(f"max_buffer_ms debe ser positivo, recibido {max_buffer_ms}")
        if fade_ms < 0:
            raise ValueError(f"fade_ms no puede ser negativo, recibido {fade_ms}")
        if initial_epoch < 0:
            raise ValueError(f"initial_epoch no puede ser negativo, recibido {initial_epoch}")

        self._sample_rate = int(sample_rate)
        self._max_buffer_ms = int(max_buffer_ms)
        self._fade_ms = int(fade_ms)
        self._capacity_samples = max(1, (self._sample_rate * self._max_buffer_ms) // 1000)
        self._fade_samples = (self._sample_rate * self._fade_ms) // 1000

        self._lock = threading.Lock()
        self._active_epoch = int(initial_epoch)
        self._ring = np.zeros(self._capacity_samples, dtype=np.int16)
        self._read_idx = 0
        self._write_idx = 0
        self._size = 0

        self._fade_tail = np.empty(0, dtype=np.int16)
        if self._fade_samples > 1:
            self._fade_ramp = np.linspace(1.0, 0.0, self._fade_samples, endpoint=True, dtype=np.float32)
        elif self._fade_samples == 1:
            self._fade_ramp = np.array([0.0], dtype=np.float32)
        else:
            self._fade_ramp = np.empty(0, dtype=np.float32)

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def max_buffer_ms(self) -> int:
        return self._max_buffer_ms

    @property
    def capacity_samples(self) -> int:
        return self._capacity_samples

    @property
    def fade_samples(self) -> int:
        return self._fade_samples

    @property
    def active_epoch(self) -> int:
        with self._lock:
            return self._active_epoch

    @property
    def buffered_samples(self) -> int:
        with self._lock:
            return self._size

    @property
    def buffered_ms(self) -> int:
        with self._lock:
            return int((self._size * 1000) // self._sample_rate)

    @property
    def fade_pending_samples(self) -> int:
        with self._lock:
            return int(self._fade_tail.size)

    @property
    def free_samples(self) -> int:
        with self._lock:
            return self._capacity_samples - self._size

    def _read_from_ring_locked(self, count: int) -> np.ndarray:
        """Extrae exactamente `count` muestras del anillo principal (`count <= self._size`)."""
        if count <= 0:
            return np.empty(0, dtype=np.int16)
        first_chunk = min(count, self._capacity_samples - self._read_idx)
        if first_chunk == count:
            out = self._ring[self._read_idx : self._read_idx + count].copy()
        else:
            second_chunk = count - first_chunk
            out = np.concatenate(
                (
                    self._ring[self._read_idx : self._capacity_samples],
                    self._ring[:second_chunk],
                )
            )
        self._read_idx = (self._read_idx + count) % self._capacity_samples
        self._size -= count
        return out

    def _write_to_ring_locked(self, samples: np.ndarray) -> None:
        """Escribe `samples` (<= capacity) en el anillo circular, descartando exceso antiguo si rebosa."""
        n = int(samples.size)
        if n == 0:
            return
        if n >= self._capacity_samples:
            tail = samples[-self._capacity_samples :]
            np.copyto(self._ring, tail)
            self._read_idx = 0
            self._write_idx = 0
            self._size = self._capacity_samples
            return

        overflow = (self._size + n) - self._capacity_samples
        if overflow > 0:
            self._read_idx = (self._read_idx + overflow) % self._capacity_samples
            self._size -= overflow

        first_space = min(n, self._capacity_samples - self._write_idx)
        self._ring[self._write_idx : self._write_idx + first_space] = samples[:first_space]
        if first_space < n:
            rem = n - first_space
            self._ring[:rem] = samples[first_space:]
        self._write_idx = (self._write_idx + n) % self._capacity_samples
        self._size += n

    def write(self, pcm_bytes: bytes | bytearray | memoryview, epoch: int) -> bool:
        """Escribe PCM `s16le` si `epoch == active_epoch`; descarta en $O(1)$ en caso contrario."""
        mv = memoryview(pcm_bytes)
        if len(mv) % 2 != 0:
            raise ValueError(
                f"pcm_bytes debe tener longitud par (múltiplo de 2), recibido {len(mv)}"
            )

        with self._lock:
            if epoch != self._active_epoch:
                return False
            if len(mv) == 0:
                return True
            samples = np.frombuffer(mv, dtype="<i2")
            self._write_to_ring_locked(samples)
            return True

    def read_frame(self, num_samples: int) -> bytes:
        """Lee `num_samples` muestras (`s16le`), aplicando fade pendiente o rellenando con silencio."""
        if num_samples < 0:
            raise ValueError(f"num_samples no puede ser negativo, recibido {num_samples}")
        if num_samples == 0:
            return b""

        out = np.zeros(num_samples, dtype=np.int16)
        offset = 0

        with self._lock:
            if self._fade_tail.size > 0:
                take_fade = min(num_samples, int(self._fade_tail.size))
                out[:take_fade] = self._fade_tail[:take_fade]
                if take_fade < self._fade_tail.size:
                    self._fade_tail = self._fade_tail[take_fade:]
                else:
                    self._fade_tail = np.empty(0, dtype=np.int16)
                offset += take_fade

            remaining = num_samples - offset
            if remaining > 0 and self._size > 0:
                take_ring = min(remaining, self._size)
                out[offset : offset + take_ring] = self._read_from_ring_locked(take_ring)

        return out.astype("<i2", copy=False).tobytes()

    def interrupt(self, new_epoch: int, *, fade_out: bool = True) -> float:
        """Cambia atómicamente `active_epoch = new_epoch`, prepara fade-out 5 ms y limpia cola.

        Devuelve el tiempo de operación en milisegundos (típicamente `< 0.1 ms`).
        """
        t0 = time.perf_counter()
        with self._lock:
            if new_epoch < self._active_epoch:
                raise ValueError(
                    f"El epoch debe ser monotónico: recibido {new_epoch} < actual {self._active_epoch}"
                )
            self._active_epoch = int(new_epoch)

            if fade_out and self._fade_samples > 0 and self._size > 0:
                n_fade = min(self._size, self._fade_samples)
                pending = self._read_from_ring_locked(n_fade).astype(np.float32)
                ramp = (
                    self._fade_ramp
                    if n_fade == self._fade_samples
                    else np.linspace(1.0, 0.0, n_fade, endpoint=True, dtype=np.float32)
                )
                self._fade_tail = np.rint(pending * ramp).astype(np.int16)
            else:
                self._fade_tail = np.empty(0, dtype=np.int16)

            self._read_idx = 0
            self._write_idx = 0
            self._size = 0

        return (time.perf_counter() - t0) * 1000.0

    def clear(self) -> None:
        """Limpia inmediatamente las muestras pendientes y cualquier cola de fade-out."""
        with self._lock:
            self._read_idx = 0
            self._write_idx = 0
            self._size = 0
            self._fade_tail = np.empty(0, dtype=np.int16)


__all__ = [
    "DEFAULT_FADE_MS",
    "DEFAULT_MAX_BUFFER_MS",
    "DEFAULT_OUTPUT_SAMPLE_RATE",
    "EpochAudioRingBuffer",
    "pcm16_rms_and_peak_db",
]
