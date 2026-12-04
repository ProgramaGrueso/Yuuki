"""Subpaquete TTS multi-estilo de Milixita con identidad vocal constante ("Maple")."""

from milixita.tts.base import (
    TTS_CHANNELS,
    TTS_PACKET_BYTES,
    TTS_PACKET_SAMPLES,
    TTS_SAMPLE_RATE,
    TTSEngine,
    float32_to_pcm_s16le_packets,
)
from milixita.tts.intent_detector import (
    StyleIntentDetector,
    StyleIntentResult,
    StyleTrigger,
)
from milixita.tts.qwen3_tts_engine import (
    SUPPORTED_QWEN3_TTS_MODELS,
    DummyTTSEngine,
    Qwen3TTSEngine,
)
from milixita.tts.speaker_verify import (
    DEFAULT_MODAL_MIN_SIMILARITY,
    DEFAULT_WHISPER_MIN_SIMILARITY,
    SpeakerIdentityGate,
    SpeakerVerificationResult,
    blend_whisper_embedding,
    cosine_similarity,
    l2_normalize,
)
from milixita.tts.styles import (
    DEFAULT_ANCHOR_REF_TEXT,
    STYLE_PROFILES,
    StyleProfile,
    StyleRefBank,
    StyleRefEntry,
    apply_peak_limiter,
    apply_style_post_dsp,
    db_to_linear,
    get_style_profile,
    resolve_style_id,
)

__all__ = [
    "DEFAULT_ANCHOR_REF_TEXT",
    "DEFAULT_MODAL_MIN_SIMILARITY",
    "DEFAULT_WHISPER_MIN_SIMILARITY",
    "STYLE_PROFILES",
    "SUPPORTED_QWEN3_TTS_MODELS",
    "StyleIntentDetector",
    "StyleIntentResult",
    "StyleProfile",
    "StyleRefBank",
    "StyleRefEntry",
    "StyleTrigger",
    "SpeakerIdentityGate",
    "SpeakerVerificationResult",
    "TTS_CHANNELS",
    "TTS_PACKET_BYTES",
    "TTS_PACKET_SAMPLES",
    "TTS_SAMPLE_RATE",
    "TTSEngine",
    "DummyTTSEngine",
    "Qwen3TTSEngine",
    "apply_peak_limiter",
    "apply_style_post_dsp",
    "blend_whisper_embedding",
    "cosine_similarity",
    "db_to_linear",
    "float32_to_pcm_s16le_packets",
    "get_style_profile",
    "l2_normalize",
    "resolve_style_id",
]
