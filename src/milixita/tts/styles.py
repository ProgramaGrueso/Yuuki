"""Catálogo de los 10 estilos vocales de Maple, `StyleRefBank` y post-DSP puro."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, iirpeak, lfilter, resample_poly, sosfilt

from milixita.config import MilixitaSettings
from milixita.server.ws_protocol import VocalStyleId
from milixita.tts.base import TTS_SAMPLE_RATE


DEFAULT_ANCHOR_REF_TEXT: str = (
    "¿Me puedes explicar un poquito? Eso es para el trabajo, estoy perdida, "
    "¿me puede decir qué trabajos quedan?"
)


@dataclass(frozen=True, slots=True)
class StyleProfile:
    """Parámetros prosódicos, de referencia y post-DSP para un estilo vocal."""

    style_id: VocalStyleId
    description_es: str
    temperature: float
    top_p: float
    speed: float
    gain_db: float
    extra_pause_ms: int
    limiter_dbfs: float
    ref_filename: str
    ref_text: str = DEFAULT_ANCHOR_REF_TEXT
    dsp_params: dict[str, float] = field(default_factory=dict)


STYLE_PROFILES: dict[VocalStyleId, StyleProfile] = {
    VocalStyleId.NORMAL: StyleProfile(
        style_id=VocalStyleId.NORMAL,
        description_es="Conversacional claro, ritmo natural español",
        temperature=0.70,
        top_p=0.90,
        speed=1.00,
        gain_db=0.0,
        extra_pause_ms=0,
        limiter_dbfs=-1.5,
        ref_filename="ref_maple_es.wav",
        dsp_params={},
    ),
    VocalStyleId.CALIDA_CERCANA: StyleProfile(
        style_id=VocalStyleId.CALIDA_CERCANA,
        description_es="Afectuosa, amable, inflexión acogedora",
        temperature=0.78,
        top_p=0.92,
        speed=0.97,
        gain_db=-0.5,
        extra_pause_ms=0,
        limiter_dbfs=-1.5,
        ref_filename="ref_maple_calida_cercana.wav",
        dsp_params={"warmth_hz": 250.0, "warmth_db": 1.5},
    ),
    VocalStyleId.SENSUAL: StyleProfile(
        style_id=VocalStyleId.SENSUAL,
        description_es="Cadencia lenta, grave sutil, pausas íntimas",
        temperature=0.75,
        top_p=0.88,
        speed=0.90,
        gain_db=-2.5,
        extra_pause_ms=40,
        limiter_dbfs=-16.0,
        ref_filename="ref_maple_sensual.wav",
        dsp_params={"warmth_hz": 260.0, "warmth_mix": 0.18, "air_hz": 6000.0, "air_db": 0.8},
    ),
    VocalStyleId.SUSURRO: StyleProfile(
        style_id=VocalStyleId.SUSURRO,
        description_es="Baja energía, timbre aspirado y cercano al oído",
        temperature=0.68,
        top_p=0.85,
        speed=0.92,
        gain_db=-9.5,
        extra_pause_ms=30,
        limiter_dbfs=-14.0,
        ref_filename="ref_maple_susurro.wav",
        dsp_params={"hpf_hz": 180.0, "presence_hz": 4500.0, "presence_db": 2.5},
    ),
    VocalStyleId.SERIA: StyleProfile(
        style_id=VocalStyleId.SERIA,
        description_es="Firme, contenida, poca varianza de F0",
        temperature=0.55,
        top_p=0.82,
        speed=0.98,
        gain_db=0.0,
        extra_pause_ms=0,
        limiter_dbfs=-1.5,
        ref_filename="ref_maple_seria.wav",
        dsp_params={},
    ),
    VocalStyleId.PROFESIONAL: StyleProfile(
        style_id=VocalStyleId.PROFESIONAL,
        description_es="Articulación precisa, ritmo ordenado",
        temperature=0.58,
        top_p=0.85,
        speed=1.02,
        gain_db=0.0,
        extra_pause_ms=0,
        limiter_dbfs=-1.5,
        ref_filename="ref_maple_profesional.wav",
        dsp_params={"clarity_hz": 3000.0, "clarity_db": 1.0},
    ),
    VocalStyleId.ALEGRE: StyleProfile(
        style_id=VocalStyleId.ALEGRE,
        description_es="Entusiasta, entonación dinámica y viva",
        temperature=0.85,
        top_p=0.94,
        speed=1.05,
        gain_db=0.5,
        extra_pause_ms=0,
        limiter_dbfs=-1.5,
        ref_filename="ref_maple_alegre.wav",
        dsp_params={},
    ),
    VocalStyleId.TRANQUILA: StyleProfile(
        style_id=VocalStyleId.TRANQUILA,
        description_es="Pausada, respiración calma, baja tensión",
        temperature=0.65,
        top_p=0.88,
        speed=0.91,
        gain_db=-1.5,
        extra_pause_ms=120,
        limiter_dbfs=-1.5,
        ref_filename="ref_maple_tranquila.wav",
        dsp_params={},
    ),
    VocalStyleId.PREOCUPACION: StyleProfile(
        style_id=VocalStyleId.PREOCUPACION,
        description_es="Empática, cautelosa, entonación atenta",
        temperature=0.72,
        top_p=0.88,
        speed=0.95,
        gain_db=-1.0,
        extra_pause_ms=40,
        limiter_dbfs=-1.5,
        ref_filename="ref_maple_preocupacion.wav",
        dsp_params={},
    ),
    VocalStyleId.EXPLICATIVA_DIDACTICA: StyleProfile(
        style_id=VocalStyleId.EXPLICATIVA_DIDACTICA,
        description_es="Clara, énfasis en conectores, pausas pedagógicas",
        temperature=0.62,
        top_p=0.88,
        speed=0.96,
        gain_db=0.0,
        extra_pause_ms=150,
        limiter_dbfs=-1.5,
        ref_filename="ref_maple_explicativa_didactica.wav",
        dsp_params={},
    ),
}


def resolve_style_id(style_id: str | VocalStyleId) -> VocalStyleId:
    """Normaliza una cadena o `VocalStyleId` al enum oficial, con error claro si es inválido."""
    if isinstance(style_id, VocalStyleId):
        return style_id
    return VocalStyleId(str(style_id).strip().lower())


def get_style_profile(style_id: str | VocalStyleId) -> StyleProfile:
    """Devuelve el `StyleProfile` exacto para uno de los 10 estilos vocales."""
    resolved = resolve_style_id(style_id)
    return STYLE_PROFILES[resolved]


def db_to_linear(db: float) -> float:
    """Convierte decibelios a ganancia lineal."""
    return float(10.0 ** (db / 20.0))


def apply_peak_limiter(audio_f32: np.ndarray, ceiling_dbfs: float) -> np.ndarray:
    """Limitador suave de pico en `ceiling_dbfs` para evitar clipping en DAC."""
    arr = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    ceiling = db_to_linear(ceiling_dbfs)
    peak = float(np.max(np.abs(arr)))
    if peak > ceiling and peak > 0.0:
        arr = arr * np.float32(ceiling / peak)
    return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)


def _apply_peaking_boost(
    signal_f64: np.ndarray,
    sr: int,
    center_hz: float,
    gain_db: float,
    q_factor: float = 1.2,
) -> np.ndarray:
    nyquist = sr * 0.5
    if center_hz <= 0.0 or center_hz >= nyquist * 0.95 or gain_db == 0.0:
        return signal_f64
    b_pk, a_pk = iirpeak(center_hz / nyquist, Q=q_factor)
    band = lfilter(b_pk, a_pk, signal_f64)
    return signal_f64 + (db_to_linear(gain_db) - 1.0) * band


def apply_style_post_dsp(
    audio_f32: np.ndarray,
    sr: int,
    style_id: str | VocalStyleId,
) -> np.ndarray:
    """Aplica la cadena post-DSP del estilo indicado sobre `audio_f32` mono."""
    arr = np.asarray(audio_f32, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1, dtype=np.float32)
    arr = arr.reshape(-1)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.float32)

    if sr <= 0:
        raise ValueError(f"Frecuencia de muestreo inválida: {sr}")

    profile = get_style_profile(style_id)
    y = arr.astype(np.float64, copy=True)
    nyquist = sr * 0.5

    if profile.style_id is VocalStyleId.SUSURRO:
        hpf_hz = profile.dsp_params.get("hpf_hz", 180.0)
        if hpf_hz < nyquist * 0.95:
            sos_hp = butter(4, hpf_hz, btype="highpass", fs=sr, output="sos")
            y = sosfilt(sos_hp, y)
        y = _apply_peaking_boost(
            y,
            sr,
            center_hz=profile.dsp_params.get("presence_hz", 4500.0),
            gain_db=profile.dsp_params.get("presence_db", 2.5),
            q_factor=1.2,
        )
    elif profile.style_id is VocalStyleId.CALIDA_CERCANA:
        warmth_hz = profile.dsp_params.get("warmth_hz", 250.0)
        warmth_db = profile.dsp_params.get("warmth_db", 1.5)
        if warmth_hz < nyquist * 0.95:
            sos_lp = butter(2, warmth_hz, btype="lowpass", fs=sr, output="sos")
            y_warm = sosfilt(sos_lp, y)
            y = y + (db_to_linear(warmth_db) - 1.0) * y_warm
    elif profile.style_id is VocalStyleId.SENSUAL:
        warmth_hz = profile.dsp_params.get("warmth_hz", 260.0)
        warmth_mix = profile.dsp_params.get("warmth_mix", 0.18)
        if warmth_hz < nyquist * 0.95:
            sos_lp = butter(2, warmth_hz, btype="lowpass", fs=sr, output="sos")
            y_warm = sosfilt(sos_lp, y)
            y = y + warmth_mix * y_warm
        y = _apply_peaking_boost(
            y,
            sr,
            center_hz=profile.dsp_params.get("air_hz", 6000.0),
            gain_db=profile.dsp_params.get("air_db", 0.8),
            q_factor=0.9,
        )
    elif profile.style_id is VocalStyleId.PROFESIONAL:
        y = _apply_peaking_boost(
            y,
            sr,
            center_hz=profile.dsp_params.get("clarity_hz", 3000.0),
            gain_db=profile.dsp_params.get("clarity_db", 1.0),
            q_factor=1.1,
        )

    if profile.gain_db != 0.0:
        y = y * db_to_linear(profile.gain_db)

    return apply_peak_limiter(y.astype(np.float32), profile.limiter_dbfs)


@dataclass(frozen=True, slots=True)
class StyleRefEntry:
    """Entrada resuelta en `StyleRefBank` para un estilo concreto."""

    style_id: VocalStyleId
    profile: StyleProfile
    ref_audio_path: Path
    ref_text: str
    is_anchor_fallback: bool


class StyleRefBank:
    """Banco de referencias de audio por estilo con fallback seguro a `ref_maple_es.wav`."""

    def __init__(
        self,
        samples_dir: Path | None = None,
        anchor_wav_path: Path | None = None,
        *,
        anchor_ref_text: str = DEFAULT_ANCHOR_REF_TEXT,
        settings: MilixitaSettings | None = None,
    ) -> None:
        resolved_settings = settings or MilixitaSettings()
        self.anchor_wav_path = (anchor_wav_path or resolved_settings.anchor_wav_path).expanduser()
        self.samples_dir = (samples_dir or self.anchor_wav_path.parent).expanduser()
        self.anchor_ref_text = anchor_ref_text
        self._entries: dict[VocalStyleId, StyleRefEntry] = self._resolve_all()

    def _resolve_all(self) -> dict[VocalStyleId, StyleRefEntry]:
        entries: dict[VocalStyleId, StyleRefEntry] = {}
        for style_id, profile in STYLE_PROFILES.items():
            candidate = self.samples_dir / profile.ref_filename
            if candidate.is_file() and candidate.stat().st_size > 44:
                txt_sidecar = candidate.with_suffix(".txt")
                if txt_sidecar.is_file():
                    ref_text = txt_sidecar.read_text(encoding="utf-8").strip() or profile.ref_text
                else:
                    ref_text = profile.ref_text
                entries[style_id] = StyleRefEntry(
                    style_id=style_id,
                    profile=profile,
                    ref_audio_path=candidate,
                    ref_text=ref_text,
                    is_anchor_fallback=(candidate.resolve() == self.anchor_wav_path.resolve()),
                )
            else:
                entries[style_id] = StyleRefEntry(
                    style_id=style_id,
                    profile=profile,
                    ref_audio_path=self.anchor_wav_path,
                    ref_text=self.anchor_ref_text,
                    is_anchor_fallback=True,
                )
        return entries

    def get(self, style_id: str | VocalStyleId) -> StyleRefEntry:
        """Obtiene la entrada resuelta de referencia para un estilo."""
        return self._entries[resolve_style_id(style_id)]

    def entries(self) -> dict[VocalStyleId, StyleRefEntry]:
        """Devuelve un diccionario con las 10 entradas resueltas."""
        return dict(self._entries)

    def load_ref_audio(
        self,
        style_id: str | VocalStyleId,
        *,
        target_sr: int = TTS_SAMPLE_RATE,
    ) -> tuple[np.ndarray, int]:
        """Carga el audio de referencia como mono `float32` remuestreado a `target_sr`."""
        entry = self.get(style_id)
        if not entry.ref_audio_path.is_file():
            raise FileNotFoundError(
                f"Archivo de referencia vocal no encontrado: {entry.ref_audio_path}"
            )

        wav, sr = sf.read(str(entry.ref_audio_path), dtype="float32", always_2d=False)
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=-1, dtype=np.float32)
        arr = np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)

        if sr != target_sr and arr.size > 0:
            gcd = math.gcd(int(sr), int(target_sr))
            up = target_sr // gcd
            down = sr // gcd
            arr = resample_poly(arr, up, down).astype(np.float32, copy=False)
            sr = target_sr

        return arr, int(sr)

    def to_json(self) -> str:
        """Serializa el mapa de referencias y parámetros para `voice_profile.style_bank_json`."""
        payload: dict[str, Any] = {}
        for style_id, entry in self._entries.items():
            prof_dict = asdict(entry.profile)
            prof_dict["style_id"] = style_id.value
            payload[style_id.value] = {
                "ref_audio_path": str(entry.ref_audio_path),
                "ref_text": entry.ref_text,
                "is_anchor_fallback": entry.is_anchor_fallback,
                "profile": prof_dict,
            }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)


__all__ = [
    "DEFAULT_ANCHOR_REF_TEXT",
    "STYLE_PROFILES",
    "StyleProfile",
    "StyleRefBank",
    "StyleRefEntry",
    "apply_peak_limiter",
    "apply_style_post_dsp",
    "db_to_linear",
    "get_style_profile",
    "resolve_style_id",
]
