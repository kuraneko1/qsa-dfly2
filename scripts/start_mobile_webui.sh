#!/usr/bin/env bash
# Launch reusable mobile-friendly training monitor WebUI and print Tailscale / LAN / optional HTTPS public URLs.
# Usage:
#   bash scripts/start_mobile_webui.sh [--runs-root ~/projects/qsa-dfly2/runs] [--run-dir /path/to/run] [--colab-session name] [--public]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8765}"
RUNS_ROOT="${RUNS_ROOT:-$HOME/projects/qsa-dfly2/runs}"
RUN_DIR=""
COLAB_SESSION=""
REMOTE_DIR="/content/runs/smoke"
PUBLIC=0
TOKEN="${WEBUI_TOKEN:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --runs-root) RUNS_ROOT="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --colab-session) COLAB_SESSION="$2"; shift 2 ;;
    --remote-dir) REMOTE_DIR="$2"; shift 2 ;;
    --token) TOKEN="$2"; shift 2 ;;
    --public) PUBLIC=1; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

mkdir -p "${RUNS_ROOT}"
STATE_DIR="$HOME/.cache/qsa-dfly2-webui"
mkdir -p "${STATE_DIR}"

if [ -f "${STATE_DIR}/webui_${PORT}.pid" ]; then
  kill "$(cat "${STATE_DIR}/webui_${PORT}.pid")" 2>/dev/null || true
fi
if [ -f "${STATE_DIR}/tunnel_${PORT}.pid" ]; then
  kill "$(cat "${STATE_DIR}/tunnel_${PORT}.pid")" 2>/dev/null || true
fi

if [ -z "${TOKEN}" ]; then
  TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(12))')"
fi

ARGS=(--runs-root "${RUNS_ROOT}" --host 127.0.0.1 --port "${PORT}" --token "${TOKEN}")
[ -n "${RUN_DIR}" ] && ARGS+=(--run-dir "${RUN_DIR}")
if [ -n "${COLAB_SESSION}" ]; then
  ARGS+=(--colab-session "${COLAB_SESSION}" --remote-dir "${REMOTE_DIR}")
fi

nohup python3 "${SCRIPT_DIR}/monitor_webui.py" "${ARGS[@]}" > "${STATE_DIR}/webui_${PORT}.log" 2>&1 &
echo $! > "${STATE_DIR}/webui_${PORT}.pid"
sleep 1

TS_IP="$(tailscale ip -4 2>/dev/null | head -n 1 || true)"
LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"

echo "=== スマホ対応 学習モニター WebUI 起動完了 ==="
echo "  Local    : http://127.0.0.1:${PORT}/?token=${TOKEN}"
[ -n "${LAN_IP}" ] && echo "  LAN      : http://${LAN_IP}:${PORT}/?token=${TOKEN}"
[ -n "${TS_IP}" ]  && echo "  Tailscale: http://${TS_IP}:${PORT}/?token=${TOKEN}"

if [ "${PUBLIC}" = "1" ] && command -v cloudflared >/dev/null 2>&1; then
  nohup cloudflared tunnel --url "http://127.0.0.1:${PORT}" --no-autoupdate > "${STATE_DIR}/tunnel_${PORT}.log" 2>&1 &
  echo $! > "${STATE_DIR}/tunnel_${PORT}.pid"
  PUB_URL=""
  for _ in $(seq 1 20); do
    PUB_URL="$(grep -oE 'https://[a-zA-Z0-9.-]+\.trycloudflare\.com' "${STATE_DIR}/tunnel_${PORT}.log" 2>/dev/null | head -n 1 || true)"
    [ -n "${PUB_URL}" ] && break
    sleep 1
  done
  [ -n "${PUB_URL}" ] && echo "  Public   : ${PUB_URL}/?token=${TOKEN}"
fi
