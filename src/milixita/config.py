"""Configuración tipada del entorno Milixita."""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


VRAMMode = Literal["completo", "margen_ampliado", "emergencia"]
LlamaReasoningMode = Literal["off", "on", "auto"]


class MilixitaSettings(BaseSettings):
    """Configuración central de Milixita cargada desde variables `MILIXITA_*`."""

    model_config = SettingsConfigDict(
        env_prefix="MILIXITA_",
        extra="ignore",
    )

    project_root: Path = Field(default=Path("/home/juang/projects/Milixita"))
    data_dir: Path = Field(default_factory=lambda: Path.home() / ".local" / "share" / "milixita")
    db_path: Path = Field(default_factory=lambda data: data["data_dir"] / "milixita.db")

    llama_server_bin: Path = Field(default=Path("/mnt/Datos/llama-qwen4/build/bin/llama-server"))
    llm_model_path: Path = Field(
        default=Path(
            "/home/juang/llm/qwen4-35b-a3b/UD-Q4_K_XL/"
            "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
        )
    )
    vram_mode: VRAMMode = "completo"
    moe_cache_mib: int | None = Field(default=None, ge=0)

    llama_host: str = "127.0.0.1"
    llama_port: int = Field(default=18081, ge=1, le=65535)
    llama_ctx_size: int = Field(default=16384, ge=512)
    llama_threads: int = Field(default=6, ge=1)
    llama_slots: int = Field(default=2, ge=1)
    llama_reasoning: LlamaReasoningMode = "off"

    ws_host: str = "127.0.0.1"
    ws_port: int = Field(default=8765, ge=1, le=65535)
    session_token: str = Field(default_factory=lambda: secrets.token_hex(32))

    stt_model_id: str = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
    stt_device: str = "cuda"
    stt_compute_type: str = "int8_float16"

    tts_model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    tts_device: str = "cuda"
    tts_dtype: str = "bfloat16"
    tts_compile: bool = True
    tts_compile_mode: str = "default"
    tts_max_new_tokens: int = Field(default=360, ge=32, le=2048)
    anchor_wav_path: Path = Field(
        default_factory=lambda data: data["project_root"] / "docs" / "samples" / "ref_maple_es.wav"
    )

    embed_model_id: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    voice_identity: str = "maple_es_v1"
    default_vocal_style: str = "normal"
    headset_profile: bool = False
    mock_models: bool = False

    @field_validator(
        "project_root",
        "data_dir",
        "db_path",
        "llama_server_bin",
        "llm_model_path",
        "anchor_wav_path",
        mode="before",
    )
    @classmethod
    def _expand_path(cls, value: str | Path) -> Path:
        return Path(value).expanduser()

    @field_validator("session_token", mode="before")
    @classmethod
    def _ensure_session_token(cls, value: str | None) -> str:
        if value is None or not str(value).strip():
            return secrets.token_hex(32)
        return str(value).strip()

    @property
    def effective_moe_cache_mib(self) -> int:
        """Devuelve el tamaño de caché MoE efectivo según `vram_mode` o override explícito."""
        if self.moe_cache_mib is not None:
            return self.moe_cache_mib
        if self.vram_mode == "completo":
            return 4096
        return 2048

    @property
    def llama_base_url(self) -> str:
        """URL HTTP base del servidor `llama-server` local."""
        return f"http://{self.llama_host}:{self.llama_port}"

    @classmethod
    def default_session_token_path(cls, fallback_dir: Path | None = None) -> Path:
        """Calcula la ruta estándar `$XDG_RUNTIME_DIR/milixita/session.token`."""
        runtime_dir = os.environ.get("XDG_RUNTIME_DIR", "").strip()
        if runtime_dir:
            base = Path(runtime_dir).expanduser()
        elif fallback_dir is not None:
            base = fallback_dir / "run"
        else:
            base = Path.home() / ".local" / "share" / "milixita" / "run"
        return base / "milixita" / "session.token"

    def get_session_token_path(self) -> Path:
        """Ruta del token efímero de sesión para esta instancia de configuración."""
        return self.default_session_token_path(fallback_dir=self.data_dir)

    def write_session_token(self, token_path: Path | None = None) -> Path:
        """Escribe `session_token` de forma atómica con permisos estrictos `0o600`."""
        target = (token_path or self.get_session_token_path()).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(target.parent, 0o700)

        tmp_path = target.parent / f".{target.name}.{secrets.token_hex(8)}.tmp"
        fd = os.open(
            tmp_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(f"{self.session_token}\n")
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return target

    @classmethod
    def read_session_token(cls, token_path: Path | None = None) -> str:
        """Lee el token efímero de sesión desde disco y valida que no esté vacío."""
        target = (token_path or cls.default_session_token_path()).expanduser()
        token = target.read_text(encoding="utf-8").strip()
        if not token:
            raise ValueError(f"El archivo de token de sesión está vacío: {target}")
        return token

    def build_llama_command(self) -> list[str]:
        """Construye el comando exacto para iniciar `llama-server` con el perfil activo."""
        return [
            str(self.llama_server_bin),
            "-m",
            str(self.llm_model_path),
            "--host",
            self.llama_host,
            "--port",
            str(self.llama_port),
            "-ngl",
            "999",
            "--cpu-moe",
            "--moe-cache-mib",
            str(self.effective_moe_cache_mib),
            "-fa",
            "on",
            "-c",
            str(self.llama_ctx_size),
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "-t",
            str(self.llama_threads),
            "-np",
            str(self.llama_slots),
            "--reasoning",
            self.llama_reasoning,
        ]


__all__ = [
    "LlamaReasoningMode",
    "MilixitaSettings",
    "VRAMMode",
]
