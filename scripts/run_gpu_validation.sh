#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
CHECK_GPU_SCRIPT="${ROOT_DIR}/scripts/check_gpu_free.py"
BENCH_TTS_SCRIPT="${ROOT_DIR}/scripts/bench_tts_optim.py"
VERIFY_E2E_SCRIPT="${ROOT_DIR}/scripts/verify_e2e_gpu.py"

DRY_RUN=0
TRY_VOICE_DESIGN=0
TTS_MODEL="auto"
LLAMA_THREADS="6"
VRAM_MODE="completo"

usage() {
    cat <<'EOF'
Uso: run_gpu_validation.sh [OPCIONES]

Orquesta la validación GPU completa de Fase 3-GPU (bench_tts_optim.py) y
Fase 7 (verify_e2e_gpu.py) verificando primero que la GPU esté libre.

Opciones:
  --dry-run                Verifica check_gpu_free.py, --help de ambos scripts
                           y muestra el plan sin ejecutar pruebas CUDA.
  --try-voice-design       Pasa --try-voice-design a bench_tts_optim.py.
  --tts-model MODEL        Modelo TTS para verify_e2e_gpu.py (default: auto).
  --llama-threads 6|8      Hilos CPU para llama-server (default: 6).
  --vram-mode MODO         completo|margen_ampliado (default: completo).
  --help, -h               Muestra esta ayuda y finaliza.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --try-voice-design)
            TRY_VOICE_DESIGN=1
            shift
            ;;
        --tts-model)
            if [[ $# -lt 2 ]]; then
                echo "Error: --tts-model requiere un valor." >&2
                exit 2
            fi
            TTS_MODEL="$2"
            shift 2
            ;;
        --llama-threads)
            if [[ $# -lt 2 || ( "$2" != "6" && "$2" != "8" ) ]]; then
                echo "Error: --llama-threads requiere 6 u 8." >&2
                exit 2
            fi
            LLAMA_THREADS="$2"
            shift 2
            ;;
        --vram-mode)
            if [[ $# -lt 2 || ( "$2" != "completo" && "$2" != "margen_ampliado" ) ]]; then
                echo "Error: --vram-mode requiere completo o margen_ampliado." >&2
                exit 2
            fi
            VRAM_MODE="$2"
            shift 2
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            echo "Error: opción desconocida '$1'." >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Error: intérprete no encontrado en $PYTHON_BIN" >&2
    exit 1
fi

BENCH_ARGS=()
if [[ "$TRY_VOICE_DESIGN" -eq 1 ]]; then
    BENCH_ARGS+=("--try-voice-design")
fi

E2E_ARGS=(
    "--tts-model" "$TTS_MODEL"
    "--llama-threads" "$LLAMA_THREADS"
    "--vram-mode" "$VRAM_MODE"
)

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] Verificando check_gpu_free.py (0 % CUDA)..."
    set +e
    GPU_STATUS_OUT="$("$PYTHON_BIN" "$CHECK_GPU_SCRIPT" 2>&1)"
    GPU_RC=$?
    set -e
    echo "  check_gpu_free.py rc=${GPU_RC}: ${GPU_STATUS_OUT}"
    if [[ "$GPU_RC" -ne 0 && "$GPU_RC" -ne 10 ]]; then
        echo "Error inesperado ejecutando check_gpu_free.py (rc=${GPU_RC})." >&2
        exit "$GPU_RC"
    fi

    echo "[dry-run] Verificando bench_tts_optim.py --help..."
    "$PYTHON_BIN" "$BENCH_TTS_SCRIPT" --help >/dev/null

    echo "[dry-run] Verificando verify_e2e_gpu.py --help..."
    "$PYTHON_BIN" "$VERIFY_E2E_SCRIPT" --help >/dev/null

    echo ""
    echo "=== PLAN DE VALIDACIÓN GPU (DRY-RUN, SIN TOCAR GPU) ==="
    echo "1. Guard GPU      : $PYTHON_BIN $CHECK_GPU_SCRIPT (aborta si rc=10 GPU_BUSY)"
    echo "2. Fase 3-GPU TTS : $PYTHON_BIN $BENCH_TTS_SCRIPT ${BENCH_ARGS[*]:-(sin flags extra)}"
    echo "3. Fase 7 E2E GPU : $PYTHON_BIN $VERIFY_E2E_SCRIPT ${E2E_ARGS[*]}"
    echo "4. Verificación   : pgrep -af llama-server (debe estar vacío) + nvidia-smi"
    echo "[dry-run] OK: todos los scripts listos y verificados sin lanzar CUDA."
    exit 0
fi

echo "[1/4] Verificando disponibilidad de GPU..."
set +e
GPU_OUT="$("$PYTHON_BIN" "$CHECK_GPU_SCRIPT" 2>&1)"
GPU_RC=$?
set -e

if [[ "$GPU_RC" -eq 10 ]]; then
    echo "AVISO: $GPU_OUT" >&2
    echo "Abortando limpiamente sin lanzar pruebas CUDA para no interferir con la GPU ocupada." >&2
    exit 10
elif [[ "$GPU_RC" -ne 0 ]]; then
    echo "Error ejecutando check_gpu_free.py (rc=${GPU_RC}): $GPU_OUT" >&2
    exit "$GPU_RC"
fi
echo "  $GPU_OUT"

echo "[2/4] Ejecutando optimización TTS (Fase 3-GPU)..."
"$PYTHON_BIN" "$BENCH_TTS_SCRIPT" "${BENCH_ARGS[@]}"

echo "[3/4] Ejecutando validación E2E GPU completa (Fase 7)..."
"$PYTHON_BIN" "$VERIFY_E2E_SCRIPT" "${E2E_ARGS[@]}"

echo "[4/4] Verificando limpieza final de procesos y VRAM..."
if pgrep -af llama-server >/dev/null 2>&1; then
    echo "ADVERTENCIA: quedan procesos llama-server activos:" >&2
    pgrep -af llama-server >&2 || true
    exit 1
else
    echo "  pgrep -af llama-server: limpio (0 procesos activos)."
fi

nvidia-smi
echo "Validación GPU completa finalizada con éxito."
