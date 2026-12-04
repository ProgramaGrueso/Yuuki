"""Supervisor de ciclo de vida para el subproceso `llama-server` local."""

from __future__ import annotations

import asyncio
import atexit
import os
import subprocess
import time
from pathlib import Path
from typing import IO, Any

import httpx

from milixita.config import MilixitaSettings
from milixita.logging_setup import get_logger


logger = get_logger("llm.supervisor")


class LlamaServerSupervisor:
    """Gestiona arranque, salud y apagado seguro del servidor `llama-server`."""

    def __init__(
        self,
        settings: MilixitaSettings | None = None,
        *,
        reuse_existing: bool = True,
        poll_interval_s: float = 0.25,
        health_timeout_s: float = 2.0,
        log_path: Path | None = None,
    ) -> None:
        self.settings = settings or MilixitaSettings()
        self.reuse_existing = reuse_existing
        self.poll_interval_s = poll_interval_s
        self.health_timeout_s = health_timeout_s
        self.log_path = log_path or (self.settings.data_dir / "logs" / "llama-server.log")

        self._process: subprocess.Popen[bytes] | None = None
        self._owns_process: bool = False
        self._reused_existing: bool = False
        self._log_handle: IO[bytes] | None = None
        self._atexit_registered: bool = False

    @property
    def is_running(self) -> bool:
        """Indica si el subproceso gestionado sigue vivo."""
        return self._process is not None and self._process.poll() is None

    @property
    def pid(self) -> int | None:
        """PID del subproceso gestionado, si existe."""
        return self._process.pid if self._process is not None else None

    @property
    def owns_process(self) -> bool:
        """Indica si este supervisor lanzó el proceso actual y es responsable de detenerlo."""
        return self._owns_process

    @property
    def reused_existing(self) -> bool:
        """Indica si se reutilizó una instancia previa de `llama-server`."""
        return self._reused_existing

    async def health(self) -> dict[str, Any]:
        """Consulta `GET /health` en `llama-server` y normaliza la respuesta."""
        url = f"{self.settings.llama_base_url}/health"
        try:
            async with httpx.AsyncClient(timeout=self.health_timeout_s) as client:
                response = await client.get(url)
        except httpx.HTTPError as exc:
            return {
                "ok": False,
                "status": "unreachable",
                "http_status": None,
                "detail": str(exc),
            }

        payload: dict[str, Any]
        try:
            parsed = response.json()
            payload = parsed if isinstance(parsed, dict) else {"raw": parsed}
        except ValueError:
            payload = {"raw": response.text}

        status_str = str(payload.get("status", "ok" if response.status_code == 200 else "error"))
        is_ok = response.status_code == 200 and status_str == "ok"
        payload["http_status"] = response.status_code
        payload["status"] = status_str
        payload["ok"] = is_ok
        return payload

    def _register_atexit(self) -> None:
        if not self._atexit_registered:
            atexit.register(self._cleanup_sync)
            self._atexit_registered = True

    def _unregister_atexit(self) -> None:
        if self._atexit_registered:
            try:
                atexit.unregister(self._cleanup_sync)
            except Exception:
                pass
            self._atexit_registered = False

    def _close_log_handle(self) -> None:
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None

    def _cleanup_sync(self) -> None:
        """Limpieza síncrona segura usada por `atexit`."""
        proc = self._process
        if proc is not None and self._owns_process and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
            except OSError:
                pass
        self._process = None
        self._owns_process = False
        self._close_log_handle()

    async def start(
        self,
        timeout_s: float = 60.0,
        *,
        reuse_existing: bool | None = None,
    ) -> dict[str, Any]:
        """Inicia `llama-server` (o reutiliza uno sano) y espera hasta `/health` ok."""
        should_reuse = self.reuse_existing if reuse_existing is None else reuse_existing

        if should_reuse:
            existing_health = await self.health()
            if existing_health.get("ok") is True:
                self._owns_process = False
                self._reused_existing = True
                logger.info(
                    "Reutilizando llama-server existente en %s",
                    self.settings.llama_base_url,
                )
                return existing_health

        if self.is_running:
            current_health = await self.health()
            if current_health.get("ok") is True:
                return current_health

        bin_path = self.settings.llama_server_bin
        model_path = self.settings.llm_model_path
        if not bin_path.is_file():
            raise FileNotFoundError(f"Binario llama-server no encontrado: {bin_path}")
        if not os.access(bin_path, os.X_OK):
            raise PermissionError(f"El binario llama-server no es ejecutable: {bin_path}")
        if not model_path.is_file():
            raise FileNotFoundError(f"Modelo GGUF no encontrado: {model_path}")

        cmd = self.settings.build_llama_command()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = open(self.log_path, "ab")

        logger.info("Iniciando llama-server: %s", " ".join(cmd))
        try:
            self._process = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except Exception:
            self._close_log_handle()
            self._process = None
            self._owns_process = False
            raise

        self._owns_process = True
        self._reused_existing = False
        self._register_atexit()

        deadline = time.monotonic() + timeout_s
        last_health: dict[str, Any] = {"ok": False, "status": "starting"}

        try:
            while time.monotonic() < deadline:
                if self._process is None:
                    raise RuntimeError("El proceso llama-server fue limpiado inesperadamente")
                exit_code = self._process.poll()
                if exit_code is not None:
                    raise RuntimeError(
                        f"llama-server terminó prematuramente con código {exit_code}. "
                        f"Revisa el log: {self.log_path}"
                    )

                last_health = await self.health()
                if last_health.get("ok") is True:
                    logger.info(
                        "llama-server listo en %s (pid=%s)",
                        self.settings.llama_base_url,
                        self._process.pid,
                    )
                    return last_health

                await asyncio.sleep(self.poll_interval_s)
        except BaseException:
            await self.stop(grace_s=5.0)
            raise

        await self.stop(grace_s=5.0)
        raise TimeoutError(
            f"Tiempo agotado ({timeout_s:.1f}s) esperando /health de llama-server: {last_health}"
        )

    async def stop(self, grace_s: float = 5.0) -> None:
        """Detiene el subproceso propio de `llama-server` con `terminate()` y respaldo `kill()`."""
        proc = self._process
        owns = self._owns_process

        try:
            if proc is not None and owns and proc.poll() is None:
                logger.info("Deteniendo llama-server (pid=%s)", proc.pid)
                proc.terminate()
                try:
                    await asyncio.to_thread(proc.wait, grace_s)
                except subprocess.TimeoutExpired:
                    logger.warning(
                        "llama-server (pid=%s) no respondió tras %.1fs; enviando SIGKILL",
                        proc.pid,
                        grace_s,
                    )
                    proc.kill()
                    await asyncio.to_thread(proc.wait, 5.0)
        finally:
            self._process = None
            self._owns_process = False
            self._reused_existing = False
            self._close_log_handle()
            self._unregister_atexit()

    async def __aenter__(self) -> LlamaServerSupervisor:
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.stop()


__all__ = ["LlamaServerSupervisor"]
