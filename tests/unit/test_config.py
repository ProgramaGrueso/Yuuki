"""Pruebas unitarias de configuración, logging, PipeWire AEC, GPU guard y supervisor."""

from __future__ import annotations

import logging
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from milixita import __version__
from milixita.audio.pipewire_aec import (
    DEFAULT_FIFINE_INPUT_TARGET,
    generate_pipewire_aec_conf,
    inspect_pipewire_aec_status,
    parse_pactl_short,
)
from milixita.config import MilixitaSettings
from milixita.llm.supervisor import LlamaServerSupervisor
from milixita.logging_setup import (
    bind_turn_context,
    clear_log_context,
    configure_logging,
    get_logger,
)

# Importar scripts como módulos sin ejecutar procesos reales
SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_gpu_free  # noqa: E402
import setup_pipewire_aec  # noqa: E402


def test_package_version() -> None:
    assert __version__ == "0.1.0"


def test_build_llama_command_completo_vs_margen_ampliado(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MILIXITA_LLAMA_SERVER_BIN", raising=False)
    monkeypatch.delenv("MILIXITA_LLM_MODEL_PATH", raising=False)

    completo = MilixitaSettings(vram_mode="completo")
    assert completo.effective_moe_cache_mib == 4096
    assert completo.project_root == Path(__file__).resolve().parents[2]
    cmd_completo = completo.build_llama_command()
    assert cmd_completo == [
        "llama-server",
        "-m",
        "models/model.gguf",
        "--host",
        "127.0.0.1",
        "--port",
        "18081",
        "-ngl",
        "999",
        "--cpu-moe",
        "--moe-cache-mib",
        "4096",
        "-fa",
        "on",
        "-c",
        "16384",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-t",
        "6",
        "-np",
        "2",
        "--reasoning",
        "off",
    ]

    override = MilixitaSettings(
        llama_server_bin="/opt/bin/llama-server",
        llm_model_path="/models/qwen.gguf",
    )
    cmd_override = override.build_llama_command()
    assert cmd_override[0] == "/opt/bin/llama-server"
    assert cmd_override[2] == "/models/qwen.gguf"

    margen = MilixitaSettings(vram_mode="margen_ampliado")
    assert margen.effective_moe_cache_mib == 2048
    cmd_margen = margen.build_llama_command()
    idx = cmd_margen.index("--moe-cache-mib")
    assert cmd_margen[idx + 1] == "2048"

    emergencia = MilixitaSettings(vram_mode="emergencia")
    assert emergencia.effective_moe_cache_mib == 2048

    custom = MilixitaSettings(vram_mode="completo", moe_cache_mib=1024)
    assert custom.effective_moe_cache_mib == 1024


def test_llm_provider_settings_and_secret_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MILIXITA_LLM_API_KEY", raising=False)

    local = MilixitaSettings()
    assert local.is_local_llm is True
    assert local.effective_llm_base_url == "http://127.0.0.1:18081"
    assert local.effective_llm_model == "qwen4-35b-a3b"
    assert local.effective_llm_api_key is None

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-test-12345")
    ds = MilixitaSettings(llm_provider="deepseek")
    assert ds.is_local_llm is False
    assert ds.effective_llm_base_url == "https://api.deepseek.com"
    assert ds.effective_llm_model == "deepseek-chat"
    assert ds.effective_llm_api_key == "sk-deepseek-test-12345"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test-67890")
    compat = MilixitaSettings(
        llm_provider="openai_compat",
        llm_base_url="https://api.example.com/v1/",
        llm_model="mi-modelo-es",
        llm_api_key="sk-override-secret",
    )
    assert compat.is_local_llm is False
    assert compat.effective_llm_base_url == "https://api.example.com/v1"
    assert compat.effective_llm_model == "mi-modelo-es"
    assert compat.effective_llm_api_key == "sk-override-secret"
    assert "sk-override-secret" not in repr(compat)


def test_derived_paths_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    proj_dir = tmp_path / "proj"
    monkeypatch.setenv("MILIXITA_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MILIXITA_PROJECT_ROOT", str(proj_dir))
    settings = MilixitaSettings()
    assert settings.db_path == data_dir / "milixita.db"
    assert settings.anchor_wav_path == proj_dir / "docs" / "samples" / "ref_maple_es.wav"


def test_ephemeral_session_token_permissions_0600(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("MILIXITA_SESSION_TOKEN", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "runtime"))

    settings = MilixitaSettings()
    assert len(settings.session_token) == 64  # 32 bytes hex = 256 bits

    token_path = settings.write_session_token()
    assert token_path == tmp_path / "runtime" / "milixita" / "session.token"
    assert token_path.is_file()
    assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(token_path.parent.stat().st_mode) == 0o700
    assert MilixitaSettings.read_session_token() == settings.session_token


def test_generate_pipewire_aec_conf_parameters() -> None:
    conf = generate_pipewire_aec_conf(monitor_mode=False)
    assert 'library.name      = "aec/libspa-aec-webrtc"' in conf
    assert 'node.latency      = "480/48000"' in conf
    assert "monitor.mode      = false" in conf
    assert "aec.method" not in conf
    for key in (
        "webrtc.high_pass_filter=true",
        "webrtc.noise_suppression=true",
        "webrtc.voice_detection=false",
        "webrtc.transient_suppression=true",
        "webrtc.mobile_mode=false",
        "webrtc.gain_control=false",
    ):
        assert key in conf
    assert DEFAULT_FIFINE_INPUT_TARGET in conf

    conf_mon = generate_pipewire_aec_conf(monitor_mode=True)
    assert "monitor.mode      = true" in conf_mon
    assert "aec.method" not in conf_mon


def test_inspect_pipewire_aec_status_mocked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sources_sample = (
        "61\talsa_input.usb-MV-SILICON_fifine_Microphone_20190808-00.mono-fallback\t"
        "PipeWire\ts24le 1ch 48000Hz\tSUSPENDED\n"
        "120\tmilixita_aec_source\tPipeWire\tfloat32le 1ch 48000Hz\tRUNNING\n"
    )
    sinks_sample = (
        "60\talsa_output.usb-MV-SILICON_fifine_Microphone_20190808-00.analog-stereo\t"
        "PipeWire\ts24le 2ch 48000Hz\tRUNNING\n"
        "121\tmilixita_aec_sink\tPipeWire\tfloat32le 2ch 48000Hz\tRUNNING\n"
    )

    assert len(parse_pactl_short(sources_sample)) == 2
    conf_file = tmp_path / "50-milixita-aec.conf"
    conf_file.write_text(generate_pipewire_aec_conf(), encoding="utf-8")

    monkeypatch.setattr("milixita.audio.pipewire_aec.shutil.which", lambda _: "/usr/bin/pactl")

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "sources" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=sources_sample, stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout=sinks_sample, stderr="")

    monkeypatch.setattr("milixita.audio.pipewire_aec.subprocess.run", fake_run)

    status = inspect_pipewire_aec_status(conf_path=conf_file)
    assert status.pactl_available is True
    assert status.aec_source_present is True
    assert status.aec_sink_present is True
    assert status.aec_active is True
    assert status.fifine_mic_present is True
    assert status.fifine_output_present is True
    assert status.config_installed is True


def test_setup_pipewire_aec_cli_install_does_not_auto_restart(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(
        setup_pipewire_aec.subprocess,
        "run",
        lambda cmd, **kw: calls.append(cmd),
    )

    target = tmp_path / "pipewire.conf.d" / "50-milixita-aec.conf"
    rc = setup_pipewire_aec.main(["--install", "--output", str(target)])
    assert rc == 0
    assert target.is_file()
    assert 'library.name      = "aec/libspa-aec-webrtc"' in target.read_text(encoding="utf-8")
    assert calls == []
    captured = capsys.readouterr()
    assert "no se reinició automáticamente" in captured.out


def test_check_gpu_free_when_idle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    proc_dir = tmp_path / "proc"
    (proc_dir / "123").mkdir(parents=True)
    (proc_dir / "123" / "comm").write_text("python3", encoding="utf-8")
    (proc_dir / "123" / "cmdline").write_bytes(b"/usr/bin/python3\x00app.py")

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "memory.used,memory.free" in " ".join(cmd):
            return subprocess.CompletedProcess(cmd, 0, stdout="1082, 14892\n", stderr="")
        return subprocess.CompletedProcess(
            cmd, 0, stdout="123, /usr/bin/python3, 80 MiB\n", stderr=""
        )

    monkeypatch.setattr(check_gpu_free.subprocess, "run", fake_run)
    result = check_gpu_free.check_gpu_free(proc_root=proc_dir)
    assert result.free is True
    assert result.status == "GPU_FREE"
    assert result.vram_used_mib == 1082

    monkeypatch.setattr(
        check_gpu_free,
        "check_gpu_free",
        lambda threshold_mib=2500: result,
    )
    assert check_gpu_free.main([]) == 0
    assert capsys.readouterr().out.strip() == "GPU_FREE"


def test_check_gpu_free_busy_by_vram_and_by_game(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    proc_empty = tmp_path / "proc_empty"
    proc_empty.mkdir()

    def fake_run_high_vram(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "memory.used,memory.free" in " ".join(cmd):
            return subprocess.CompletedProcess(cmd, 0, stdout="4200, 11776\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(check_gpu_free.subprocess, "run", fake_run_high_vram)
    busy_vram = check_gpu_free.check_gpu_free(proc_root=proc_empty)
    assert busy_vram.free is False
    assert busy_vram.status == "GPU_BUSY"
    assert busy_vram.reason is not None and "4200 MiB > 2500 MiB" in busy_vram.reason

    proc_game = tmp_path / "proc_game"
    (proc_game / "9999").mkdir(parents=True)
    (proc_game / "9999" / "comm").write_text("gamescope", encoding="utf-8")
    (proc_game / "9999" / "cmdline").write_bytes(
        b"gamescope\x00--\x00wine64\x00FortniteClient-Win64-Shipping.exe"
    )

    def fake_run_low_vram_game(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "memory.used,memory.free" in " ".join(cmd):
            return subprocess.CompletedProcess(cmd, 0, stdout="950, 15024\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="9999, gamescope, 300 MiB\n", stderr="")

    monkeypatch.setattr(check_gpu_free.subprocess, "run", fake_run_low_vram_game)
    busy_game = check_gpu_free.check_gpu_free(proc_root=proc_game)
    assert busy_game.free is False
    assert busy_game.status == "GPU_BUSY"
    assert busy_game.reason is not None and "gamescope" in busy_game.reason

    monkeypatch.setattr(
        check_gpu_free,
        "check_gpu_free",
        lambda threshold_mib=2500: busy_game,
    )
    exit_code = check_gpu_free.main([])
    assert exit_code == 10
    assert capsys.readouterr().out.startswith("GPU_BUSY:")


def test_logging_setup_with_and_without_active_turn(caplog: pytest.LogCaptureFixture) -> None:
    clear_log_context()
    configure_logging("INFO")
    adapter = get_logger("test.module")

    with caplog.at_level(logging.INFO, logger="milixita"):
        adapter.info("sin turno activo")
        with bind_turn_context(turn_id=14, epoch=3):
            adapter.info("con turno activo")
        adapter.info("tras salir del turno")

    assert len(caplog.records) == 3
    r0, r1, r2 = caplog.records
    assert r0.turn_id is None and r0.epoch is None  # type: ignore[attr-defined]
    assert r1.turn_id == 14 and r1.epoch == 3  # type: ignore[attr-defined]
    assert r2.turn_id is None and r2.epoch is None  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_llama_server_supervisor_reuse_and_lifecycle_mocked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    fake_model = tmp_path / "model.gguf"
    fake_model.write_bytes(b"GGUF")

    settings = MilixitaSettings(
        data_dir=tmp_path / "data",
        llama_server_bin=fake_bin,
        llm_model_path=fake_model,
    )

    # Caso 1: reuse_existing=True cuando /health responde ok
    supervisor_reuse = LlamaServerSupervisor(settings, reuse_existing=True)

    async def healthy() -> dict[str, Any]:
        return {"ok": True, "status": "ok", "http_status": 200}

    monkeypatch.setattr(supervisor_reuse, "health", healthy)
    res = await supervisor_reuse.start(timeout_s=2.0)
    assert res["ok"] is True
    assert supervisor_reuse.reused_existing is True
    assert supervisor_reuse.owns_process is False
    await supervisor_reuse.stop()

    # Caso 2: lanzamiento y stop seguro con Popen mockeado
    class DummyProcess:
        def __init__(self) -> None:
            self.pid = 43210
            self._alive = True
            self.terminated = False
            self.killed = False

        def poll(self) -> int | None:
            return None if self._alive else 0

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout: float | None = None) -> int:
            if self.terminated and not self.killed:
                raise subprocess.TimeoutExpired(cmd="llama-server", timeout=timeout or 1.0)
            self._alive = False
            return 0

        def kill(self) -> None:
            self.killed = True
            self._alive = False

    dummy_proc = DummyProcess()
    monkeypatch.setattr(
        "milixita.llm.supervisor.subprocess.Popen",
        lambda *args, **kwargs: dummy_proc,
    )

    health_calls = 0

    async def transition_health() -> dict[str, Any]:
        nonlocal health_calls
        health_calls += 1
        if health_calls == 1:
            return {"ok": False, "status": "loading", "http_status": 503}
        return {"ok": True, "status": "ok", "http_status": 200}

    supervisor_owned = LlamaServerSupervisor(
        settings,
        reuse_existing=False,
        poll_interval_s=0.01,
    )
    monkeypatch.setattr(supervisor_owned, "health", transition_health)

    async with supervisor_owned as sup:
        assert sup.owns_process is True
        assert sup.is_running is True
        assert sup.pid == 43210

    assert dummy_proc.terminated is True
    assert dummy_proc.killed is True
    assert supervisor_owned.is_running is False
