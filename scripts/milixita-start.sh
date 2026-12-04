#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/juang/projects/Milixita"
SERVER_BIN="${ROOT_DIR}/.venv/bin/milixita-server"
PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
UI_BIN="${ROOT_DIR}/ui/target/release/milixita-ui"
HOST="127.0.0.1"
PORT="8765"

SERVER_ARGS=()
UI_ARGS=()

usage() {
    cat <<'EOF'
Uso: milixita-start.sh [OPCIONES]

Opciones:
  --mock-models                    Usa modelos mock en CPU (0 % GPU).
  --vram-mode completo|margen_ampliado
                                   Perfil de presupuesto VRAM para llama-server.
  --no-llama-supervisor            No inicia ni supervisa llama-server.
  --no-audio                       Inicia milixita-ui en modo texto sin PipeWire.
  --help, -h                       Muestra esta ayuda y finaliza.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mock-models)
            SERVER_ARGS+=("--mock-models")
            shift
            ;;
        --vram-mode)
            if [[ $# -lt 2 ]]; then
                echo "Error: --vram-mode requiere un valor (completo o margen_ampliado)." >&2
                exit 2
            fi
            case "$2" in
                completo|margen_ampliado)
                    SERVER_ARGS+=("--vram-mode" "$2")
                    ;;
                *)
                    echo "Error: valor inválido para --vram-mode: '$2' (use completo o margen_ampliado)." >&2
                    exit 2
                    ;;
            esac
            shift 2
            ;;
        --vram-mode=*)
            VRAM_VAL="${1#--vram-mode=}"
            case "$VRAM_VAL" in
                completo|margen_ampliado)
                    SERVER_ARGS+=("--vram-mode" "$VRAM_VAL")
                    ;;
                *)
                    echo "Error: valor inválido para --vram-mode: '$VRAM_VAL' (use completo o margen_ampliado)." >&2
                    exit 2
                    ;;
            esac
            shift
            ;;
        --no-llama-supervisor)
            SERVER_ARGS+=("--no-llama-supervisor")
            shift
            ;;
        --no-audio)
            UI_ARGS+=("--no-audio")
            shift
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

if [[ ! -x "$SERVER_BIN" ]]; then
    echo "Error: no se encontró el ejecutable del servidor en $SERVER_BIN" >&2
    exit 1
fi

if [[ ! -x "$UI_BIN" ]]; then
    echo "Error: no se encontró el binario release de la UI en $UI_BIN" >&2
    echo "Compila primero con: CARGO_BUILD_JOBS=6 cargo build --release --manifest-path ${ROOT_DIR}/ui/Cargo.toml" >&2
    exit 1
fi

if [[ -n "${XDG_RUNTIME_DIR:-}" ]]; then
    TOKEN_FILE="${XDG_RUNTIME_DIR%/}/milixita/session.token"
else
    TOKEN_FILE="${HOME}/.local/share/milixita/run/milixita/session.token"
fi

SERVER_PID=""
cleanup() {
    local exit_code=$?
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Deteniendo milixita-server (PID $SERVER_PID)..."
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 1 20); do
            if ! kill -0 "$SERVER_PID" 2>/dev/null; then
                break
            fi
            sleep 0.25
        done
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            kill -KILL "$SERVER_PID" 2>/dev/null || true
        fi
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    exit "$exit_code"
}
trap cleanup EXIT INT TERM

check_health() {
    local token="$1"
    local url="http://${HOST}:${PORT}/api/v1/health"
    if command -v curl >/dev/null 2>&1; then
        curl -fsS --max-time 2 -H "X-Milixita-Token: ${token}" "$url" >/dev/null 2>&1
    else
        "$PYTHON_BIN" -c '
import sys, urllib.request
req = urllib.request.Request(sys.argv[1], headers={"X-Milixita-Token": sys.argv[2]})
with urllib.request.urlopen(req, timeout=2) as resp:
    sys.exit(0 if resp.status == 200 else 1)
' "$url" "$token" >/dev/null 2>&1
    fi
}

echo "Iniciando milixita-server en ${HOST}:${PORT}..."
"$SERVER_BIN" --host "$HOST" --port "$PORT" "${SERVER_ARGS[@]}" &
SERVER_PID=$!

READY=0
for _ in $(seq 1 60); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Error: milixita-server terminó inesperadamente durante el arranque." >&2
        wait "$SERVER_PID" || true
        exit 1
    fi

    TOKEN="${MILIXITA_SESSION_TOKEN:-}"
    if [[ -z "$TOKEN" && -r "$TOKEN_FILE" ]]; then
        TOKEN="$(tr -d '[:space:]' < "$TOKEN_FILE")"
    fi

    if [[ -n "$TOKEN" ]] && check_health "$TOKEN"; then
        READY=1
        break
    fi
    sleep 0.5
done

if [[ "$READY" -ne 1 ]]; then
    echo "Error: milixita-server no respondió en GET /api/v1/health tras 30 s." >&2
    exit 1
fi

echo "milixita-server listo. Lanzando milixita-ui..."
"$UI_BIN" --ws-url "ws://${HOST}:${PORT}" "${UI_ARGS[@]}"
