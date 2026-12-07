#!/usr/bin/env bash
# Launch Modal-native Learning-Curve & Training Monitor WebUI and print Local / LAN / Tailscale / Public URLs.
# Usage:
#   bash scripts/start_modal_webui.sh [--port 8792] [--volume dfly2-phase5] [--app-name qsa-dfly2-phase5] [--run-id dfly2-p5] [--public]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8792}"
VOLUME="${MODAL_VOLUME:-dfly2-phase5}"
APP_NAME="${MODAL_APP_NAME:-qsa-dfly2-phase5}"
RUNS_PREFIX="${MODAL_RUNS_PREFIX:-runs}"
RUN_ID=""
POLL_SEC="5"
PUBLIC=0
TOKEN="${WEBUI_TOKEN:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --volume) VOLUME="$2"; shift 2 ;;
    --app-name) APP_NAME="$2"; shift 2 ;;
    --runs-prefix) RUNS_PREFIX="$2"; shift 2 ;;
    --run-id) RUN_ID="$2"; shift 2 ;;
    --poll-sec) POLL_SEC="$2"; shift 2 ;;
    --token) TOKEN="$2"; shift 2 ;;
    --public) PUBLIC=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

STATE_DIR="$HOME/.cache/qsa-dfly2-modal-webui"
mkdir -p "${STATE_DIR}"

# Safely stop only our own previous daemon on this port
if [ -f "${STATE_DIR}/webui_${PORT}.pid" ]; then
  OLD_PID="$(cat "${STATE_DIR}/webui_${PORT}.pid" 2>/dev/null || true)"
  if [ -n "${OLD_PID}" ] && kill -0 "${OLD_PID}" 2>/dev/null; then
    OLD_CMD="$(ps -p "${OLD_PID}" -o args= 2>/dev/null || true)"
    if [[ "${OLD_CMD}" == *"modal_monitor_webui.py"* ]]; then
      kill "${OLD_PID}" 2>/dev/null || true
      for _ in $(seq 1 15); do
        kill -0 "${OLD_PID}" 2>/dev/null || break
        sleep 0.2
      done
      kill -9 "${OLD_PID}" 2>/dev/null || true
    fi
  fi
fi
if [ -f "${STATE_DIR}/tunnel_${PORT}.pid" ]; then
  OLD_TPID="$(cat "${STATE_DIR}/tunnel_${PORT}.pid" 2>/dev/null || true)"
  if [ -n "${OLD_TPID}" ] && kill -0 "${OLD_TPID}" 2>/dev/null; then
    OLD_TCMD="$(ps -p "${OLD_TPID}" -o args= 2>/dev/null || true)"
    if [[ "${OLD_TCMD}" == *"cloudflared"* ]]; then
      kill "${OLD_TPID}" 2>/dev/null || true
    fi
  fi
fi

# If port is still held by an unrelated process, pick the next free port
PORT="$(python3 -c '
import socket, sys
p = int(sys.argv[1])
while True:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", p)) != 0:
            print(p)
            break
    p += 1
' "${PORT}")"

if [ -z "${TOKEN}" ]; then
  TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(12))')"
fi

ARGS=(
  --volume "${VOLUME}"
  --runs-prefix "${RUNS_PREFIX}"
  --app-name "${APP_NAME}"
  --poll-sec "${POLL_SEC}"
  --host 127.0.0.1
  --port "${PORT}"
  --token "${TOKEN}"
)
[ -n "${RUN_ID}" ] && ARGS+=(--run-id "${RUN_ID}")

if command -v setsid >/dev/null 2>&1; then
  setsid nohup python3 "${SCRIPT_DIR}/modal_monitor_webui.py" "${ARGS[@]}" </dev/null > "${STATE_DIR}/webui_${PORT}.log" 2>&1 &
else
  nohup python3 "${SCRIPT_DIR}/modal_monitor_webui.py" "${ARGS[@]}" </dev/null > "${STATE_DIR}/webui_${PORT}.log" 2>&1 &
fi
NEW_PID=$!
echo "${NEW_PID}" > "${STATE_DIR}/webui_${PORT}.pid"

READY=0
for _ in $(seq 1 60); do
  if ! kill -0 "${NEW_PID}" 2>/dev/null; then
    echo "Modal WebUI exited prematurely. Log:" >&2
    cat "${STATE_DIR}/webui_${PORT}.log" >&2 || true
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${PORT}/api/state?token=${TOKEN}" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 0.5
done

if [ "${READY}" != "1" ]; then
  echo "Modal WebUI did not become ready in time. Log:" >&2
  cat "${STATE_DIR}/webui_${PORT}.log" >&2 || true
  exit 1
fi

TS_IP="$(tailscale ip -4 2>/dev/null | head -n 1 || true)"
LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
TS_HTTPS_URL="$(python3 -c '
import re, subprocess, sys
port = sys.argv[1]
try:
    out = subprocess.check_output(["tailscale", "serve", "status"], stderr=subprocess.DEVNULL, timeout=5).decode("utf-8", errors="ignore")
except Exception:
    sys.exit(0)
cur_url = ""
for ln in out.splitlines():
    s = ln.strip()
    if s.startswith("https://"):
        cur_url = s.split()[0]
    elif f"127.0.0.1:{port}" in s and cur_url:
        print(cur_url)
        break
' "${PORT}" || true)"

echo "=== Modal 学習モニター WebUI 起動完了 (port=${PORT}, pid=${NEW_PID}) ==="
echo "  Local (Charts)    : http://127.0.0.1:${PORT}/?token=${TOKEN}&tab=charts"
echo "  Local (Overview)  : http://127.0.0.1:${PORT}/?token=${TOKEN}"
[ -n "${LAN_IP}" ]       && echo "  LAN (Charts)      : http://${LAN_IP}:${PORT}/?token=${TOKEN}&tab=charts"
[ -n "${TS_IP}" ]        && echo "  Tailscale (Charts): http://${TS_IP}:${PORT}/?token=${TOKEN}&tab=charts"
[ -n "${TS_HTTPS_URL}" ] && echo "  Tailscale HTTPS   : ${TS_HTTPS_URL}/?token=${TOKEN}&tab=charts"

if [ "${PUBLIC}" = "1" ] && command -v cloudflared >/dev/null 2>&1; then
  nohup cloudflared tunnel --url "http://127.0.0.1:${PORT}" --no-autoupdate </dev/null > "${STATE_DIR}/tunnel_${PORT}.log" 2>&1 &
  echo $! > "${STATE_DIR}/tunnel_${PORT}.pid"
  PUB_URL=""
  for _ in $(seq 1 20); do
    PUB_URL="$(grep -oE 'https://[a-zA-Z0-9.-]+\.trycloudflare\.com' "${STATE_DIR}/tunnel_${PORT}.log" 2>/dev/null | head -n 1 || true)"
    [ -n "${PUB_URL}" ] && break
    sleep 1
  done
  [ -n "${PUB_URL}" ] && echo "  Public (Charts)   : ${PUB_URL}/?token=${TOKEN}&tab=charts"
fi
