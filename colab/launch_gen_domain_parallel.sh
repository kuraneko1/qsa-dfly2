#!/usr/bin/env bash
# 3-Parallel Colab G4 vLLM FP8 On-Policy Generator Launcher (Qwen/Qwen3.8-27B)
#
# Key guarantees:
#   - KEEP_ALIVE=1 by default: NEVER auto-stops Colab instances after pilot or chunks complete
#     unless --stop-on-done is explicitly passed! Warm VMs seamlessly continue to next chunks.
#   - Isolated per-worker BASE_SESSION ("p6gen-${DOMAIN}-${WORKER_ID}") and LOCAL_RUN_DIR so
#     cleanup_extra_sessions never kills sibling VMs running concurrently.
#   - Supports single-worker mode OR 3-parallel orchestrated mode (--parallel-3).
#
# Examples:
#   ./colab/launch_gen_domain_parallel.sh --domain code --pilot --dry-run
#   ./colab/launch_gen_domain_parallel.sh --parallel-3 --pilot --dry-run
#   ./colab/launch_gen_domain_parallel.sh --domain code --worker-id w0 --chunks 0-0
#   ./colab/launch_gen_domain_parallel.sh --parallel-3 --pilot
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DOMAIN="${DOMAIN:-code}"
WORKER_ID="${WORKER_ID:-w0}"
PINNED_SESSION="${PINNED_SESSION:-}"
CHUNKS="${CHUNKS:-}"
POOL_FILE="${POOL_FILE:-}"
GDRIVE_DEST="${GDRIVE_DEST:-}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3.8-27B}"
MODE="${MODE:-mixed}"
EFFORT_MAX_TOKENS="${EFFORT_MAX_TOKENS:-}"
SHARD_SIZE="${SHARD_SIZE:-500}"
MAX_TOKENS="${MAX_TOKENS:-12288}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-20480}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
GREEDY_RATIO="${GREEDY_RATIO:-0.10}"
QUANTIZATION="${QUANTIZATION:-fp8}"
MAX_WALL_MIN="${MAX_WALL_MIN:-0}"
KEEP_ALIVE="${KEEP_ALIVE:-1}"
ALLOW_GATE_WARNINGS="${ALLOW_GATE_WARNINGS:-0}"
DRY_RUN=0
PILOT=0
PARALLEL_3=0
PARALLEL_STAGGER_SEC="${PARALLEL_STAGGER_SEC:-25}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --domain) DOMAIN="$2"; shift 2 ;;
    --worker-id) WORKER_ID="$2"; shift 2 ;;
    --session) PINNED_SESSION="$2"; shift 2 ;;
    --chunks) CHUNKS="$2"; shift 2 ;;
    --pool-file) POOL_FILE="$2"; shift 2 ;;
    --gdrive-dest) GDRIVE_DEST="$2"; shift 2 ;;
    --effort-max-tokens) EFFORT_MAX_TOKENS="$2"; shift 2 ;;
    --max-wall-min) MAX_WALL_MIN="$2"; shift 2 ;;
    --pilot) PILOT=1; shift ;;
    --parallel-3) PARALLEL_3=1; shift ;;
    --stop-on-done) KEEP_ALIVE=0; shift ;;
    --keep-alive) KEEP_ALIVE=1; shift ;;
    --allow-gate-warnings) ALLOW_GATE_WARNINGS=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      head -n 16 "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [ "${PILOT}" -eq 1 ] && [ -z "${CHUNKS}" ]; then
  CHUNKS="0-0"
fi
if [ "${PILOT}" -eq 1 ]; then
  # 500-prompt pilot shards can have small binomial variance around effort targets; inspect warnings instead of aborting VM
  ALLOW_GATE_WARNINGS=1
fi

if [ "${PARALLEL_3}" -eq 1 ]; then
  if [ -z "${CHUNKS}" ]; then
    CHUNKS_CODE="0-29"
    CHUNKS_MATH="0-23"
    CHUNKS_EN="0-29"
  else
    CHUNKS_CODE="${CHUNKS}"
    CHUNKS_MATH="${CHUNKS}"
    CHUNKS_EN="${CHUNKS}"
  fi
  if [ "${DRY_RUN}" -eq 1 ]; then
    "$0" --domain code --worker-id w0 --chunks "${CHUNKS_CODE}" --max-wall-min "${MAX_WALL_MIN}" $([ "${KEEP_ALIVE}" -eq 0 ] && echo "--stop-on-done" || echo "--keep-alive") $([ "${ALLOW_GATE_WARNINGS}" -eq 1 ] && echo "--allow-gate-warnings") --dry-run
    "$0" --domain math --worker-id w0 --chunks "${CHUNKS_MATH}" --max-wall-min "${MAX_WALL_MIN}" $([ "${KEEP_ALIVE}" -eq 0 ] && echo "--stop-on-done" || echo "--keep-alive") $([ "${ALLOW_GATE_WARNINGS}" -eq 1 ] && echo "--allow-gate-warnings") --dry-run
    "$0" --domain en   --worker-id w0 --chunks "${CHUNKS_EN}"   --max-wall-min "${MAX_WALL_MIN}" $([ "${KEEP_ALIVE}" -eq 0 ] && echo "--stop-on-done" || echo "--keep-alive") $([ "${ALLOW_GATE_WARNINGS}" -eq 1 ] && echo "--allow-gate-warnings") --dry-run
    exit 0
  fi
  "$0" --domain code --worker-id w0 --chunks "${CHUNKS_CODE}" --max-wall-min "${MAX_WALL_MIN}" $([ "${KEEP_ALIVE}" -eq 0 ] && echo "--stop-on-done" || echo "--keep-alive") $([ "${ALLOW_GATE_WARNINGS}" -eq 1 ] && echo "--allow-gate-warnings") &
  PID_CODE=$!
  sleep "${PARALLEL_STAGGER_SEC}"
  "$0" --domain math --worker-id w0 --chunks "${CHUNKS_MATH}" --max-wall-min "${MAX_WALL_MIN}" $([ "${KEEP_ALIVE}" -eq 0 ] && echo "--stop-on-done" || echo "--keep-alive") $([ "${ALLOW_GATE_WARNINGS}" -eq 1 ] && echo "--allow-gate-warnings") &
  PID_MATH=$!
  sleep "${PARALLEL_STAGGER_SEC}"
  "$0" --domain en   --worker-id w0 --chunks "${CHUNKS_EN}"   --max-wall-min "${MAX_WALL_MIN}" $([ "${KEEP_ALIVE}" -eq 0 ] && echo "--stop-on-done" || echo "--keep-alive") $([ "${ALLOW_GATE_WARNINGS}" -eq 1 ] && echo "--allow-gate-warnings") &
  PID_EN=$!
  RC=0
  wait "${PID_CODE}" || RC=1
  wait "${PID_MATH}" || RC=1
  wait "${PID_EN}" || RC=1
  exit "${RC}"
fi

if [ -z "${POOL_FILE}" ]; then
  POOL_FILE="${REPO_DIR}/runs/p6_prompt_pools/${DOMAIN}/prompts_pool.json"
fi
if [ -z "${GDRIVE_DEST}" ]; then
  GDRIVE_DEST="gdrive:qsa-dfly2-archive/p6-${DOMAIN}-qwen38-27b"
fi

BASE_SESSION="${BASE_SESSION:-p6gen-${DOMAIN}-${WORKER_ID}}"
SESSION="${BASE_SESSION}"
LOCAL_RUN_DIR="${REPO_DIR}/runs/p6_datagen/${DOMAIN}_${WORKER_ID}"
REMOTE_DIR="/content/p6_${DOMAIN}_out"
LOG="${LOCAL_RUN_DIR}/launch.log"

if [ "${DRY_RUN}" -eq 1 ]; then
  cat << SUMMARY
=== Phase 6 Parallel Generator (Colab G4 vLLM FP8) Dry-Run ===
REPO_DIR      : ${REPO_DIR}
BASE_SESSION  : ${BASE_SESSION}${PINNED_SESSION:+ (pinned=${PINNED_SESSION})}
DOMAIN/WORKER : domain=${DOMAIN} worker_id=${WORKER_ID} chunks=${CHUNKS:-ALL} keep_alive=${KEEP_ALIVE}
POOL_FILE     : ${POOL_FILE}
MODEL_ID      : ${MODEL_ID} (mode=${MODE}, quant=${QUANTIZATION}, T=${TEMPERATURE}, top_p=${TOP_P}, top_k=${TOP_K}, greedy=${GREEDY_RATIO})
CONTEXT       : max_tokens=${MAX_TOKENS}, effort_max_tokens=${EFFORT_MAX_TOKENS:-pool_default}, max_model_len=${MAX_MODEL_LEN}, max_wall_min=${MAX_WALL_MIN}
GDRIVE_DEST   : ${GDRIVE_DEST} (worker subdir=${GDRIVE_DEST}/${WORKER_ID})
SUMMARY
  exit 0
fi

if [ ! -f "${POOL_FILE}" ]; then
  echo "FATAL: Frozen prompts pool not found: ${POOL_FILE}" >&2
  echo "Run scripts/build_p6_prompt_pools.py locally first." >&2
  exit 1
fi

HF_TOKEN=""
if [ -f "$HOME/.cache/huggingface/token" ]; then
  HF_TOKEN="$(tr -d '\r\n' < "$HOME/.cache/huggingface/token")"
fi

mkdir -p "${LOCAL_RUN_DIR}"
if [ -f "${LOG}" ]; then
  mv -f "${LOG}" "${LOCAL_RUN_DIR}/launch.$(date +%Y%m%d-%H%M%S).log.bak"
fi
exec >> "${LOG}" 2>&1

notify() {
  python3 "${REPO_DIR}/scripts/webpush.py" --event "$1" --title "$2" --body "$3" >/dev/null 2>&1 || true
}

_on_err() {
  local rc=$?
  echo "[$(date -Is)] ERROR: launch_gen_domain_parallel.sh (${DOMAIN}/${WORKER_ID}) exited with rc=${rc}"
  notify "train_error" "Phase6 生成異常終了 (${DOMAIN}/${WORKER_ID})" "終了コード ${rc}。KEEP_ALIVE=${KEEP_ALIVE}。ログを確認してください。"
}
trap '_on_err' ERR

echo "[$(date -Is)] === Starting generator (domain=${DOMAIN}, worker=${WORKER_ID}, chunks=${CHUNKS:-ALL}, keep_alive=${KEEP_ALIVE}) ==="

# 1. Acquire or REUSE existing warm G4 session isolated by BASE_SESSION prefix
export COLAB_CLI_ASSIGN_RETRIES=0
export COLAB_CLI_RETRY_BACKOFF=0
REQ_TIMEOUT="${REQ_TIMEOUT:-45}"
STAGGER_SEC="${STAGGER_SEC:-3}"
WINNER_FILE="${LOCAL_RUN_DIR}/.winner_session"
ACQUIRED=""

colab_exec_retry() {
  local wall_timeout="$1"
  local rpc_timeout="$2"
  local code out rc
  code="$(cat)"
  for attempt in 1 2 3 4; do
    if out="$(printf '%s' "${code}" | timeout "${wall_timeout}" colab exec --session "${SESSION}" --timeout "${rpc_timeout}" -f /dev/stdin 2>&1)"; then
      printf '%s\n' "${out}"
      return 0
    fi
    rc=$?
    echo "[$(date -Is)] [retry ${attempt}/4] colab exec failed (rc=${rc}); retrying in 4s..." >&2
    sleep 4
  done
  printf '%s\n' "${out:-EXEC_FAIL}" >&2
  return 1
}

cleanup_extra_sessions() {
  local keep="$1"
  local active
  active="$(colab sessions 2>/dev/null | grep -oE "\[${BASE_SESSION}(-[a-z0-9]+)?\]" | tr -d '[]' || true)"
  for s in $active; do
    if [ "$s" != "$keep" ]; then
      echo "[$(date -Is)] [guard] Stopping extra own-prefix session '$s'..."
      colab stop -s "$s" >/dev/null 2>&1 || true
    fi
  done
}

for ROUND in $(seq 1 200); do
  ACTIVE_SESS_LIST="$(colab sessions 2>/dev/null || true)"
  if [ -n "${PINNED_SESSION}" ] && printf '%s\n' "${ACTIVE_SESS_LIST}" | grep -qF "[${PINNED_SESSION}]"; then
    SESSION="${PINNED_SESSION}"
    ACQUIRED="pinned_warm"
  else
    PINNED_SESSION=""
    EXISTING="$(printf '%s\n' "${ACTIVE_SESS_LIST}" | grep -oE "\[${BASE_SESSION}(-[a-z0-9]+)?\]" | tr -d '[]' | head -n 1 || true)"
    if [ -n "${EXISTING}" ]; then
      SESSION="${EXISTING}"
      ACQUIRED="existing_warm"
    else
      rm -f "${WINNER_FILE}"
      PIDS=()
      for TAG in g4a g4b; do
        [ -s "${WINNER_FILE}" ] && break
        SNAME="${BASE_SESSION}-${TAG}"
        echo "[$(date -Is)] [Round ${ROUND}] Requesting Colab GPU: G4 (${SNAME})..."
        (
          if timeout "${REQ_TIMEOUT}" colab new --session "${SNAME}" --gpu G4 < /dev/null; then
            [ ! -s "${WINNER_FILE}" ] && echo "${SNAME}:G4" > "${WINNER_FILE}"
          fi
        ) &
        PIDS+=($!)
        sleep "${STAGGER_SEC}"
      done
      while true; do
        if [ -s "${WINNER_FILE}" ]; then
          for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
          wait "${PIDS[@]}" 2>/dev/null || true
          break
        fi
        ANY_ALIVE=0
        for pid in "${PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && ANY_ALIVE=1 && break; done
        [ "$ANY_ALIVE" -eq 0 ] && break
        sleep 1
      done
      if [ -s "${WINNER_FILE}" ]; then
        SESSION="$(cut -d: -f1 "${WINNER_FILE}")"
        ACQUIRED="G4"
        sleep 1
        cleanup_extra_sessions "${SESSION}"
      fi
    fi
  fi

  if [ -n "${ACQUIRED}" ]; then
    VRAM_OK="$(colab_exec_retry 35 25 << 'PYEOF' 2>/dev/null || echo "FAIL"
import torch
gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
name = torch.cuda.get_device_properties(0).name
print(f"GPU={name} VRAM={gb:.1f}GB OK={int(gb >= 65.0)}")
PYEOF
)"
    echo "[$(date -Is)] GPU check (${SESSION}, ${ACQUIRED}): ${VRAM_OK}"
    if echo "${VRAM_OK}" | grep -q "OK=1"; then
      notify "gpu_ready" "Phase6 生成 G4確保 (${DOMAIN}/${WORKER_ID})" "${VRAM_OK} (${SESSION}, ${ACQUIRED})"
      break
    elif echo "${VRAM_OK}" | grep -q "OK=0"; then
      colab stop -s "${SESSION}" || true
      [ "${ACQUIRED}" != "pinned_warm" ] && cleanup_extra_sessions ""
      PINNED_SESSION=""
      SESSION="${BASE_SESSION}"
      ACQUIRED=""
    else
      # Transient connection failure: clear pinned only if session vanished from server
      if ! colab sessions 2>/dev/null | grep -qF "[${SESSION}]"; then
        PINNED_SESSION=""
      fi
      SESSION="${BASE_SESSION}"
      ACQUIRED=""
    fi
  fi
  sleep "${STAGGER_SEC}"
done

if [ -z "${ACQUIRED}" ]; then
  echo "[$(date -Is)] ERROR: Could not acquire G4 GPU."
  exit 1
fi

# 2. Upload scripts, stub __init__.py + data_v2.py, and rclone.conf (avoid importing qsa_dfly2.model on Colab)
colab_exec_retry 35 25 << PYEOF
import os, pathlib
for d in ["/content/qsa-dfly2/scripts", "/content/qsa-dfly2/src/qsa_dfly2", "/root/.config/rclone", "${REMOTE_DIR}/${WORKER_ID}"]:
    os.makedirs(d, exist_ok=True)
pathlib.Path("/content/qsa-dfly2/src/qsa_dfly2/__init__.py").write_text("", encoding="utf-8")
PYEOF
colab upload -s "${SESSION}" "${REPO_DIR}/scripts/gen_ja_think_vllm.py" /content/qsa-dfly2/scripts/gen_ja_think_vllm.py
colab upload -s "${SESSION}" "${REPO_DIR}/scripts/gen_domain_think_vllm.py" /content/qsa-dfly2/scripts/gen_domain_think_vllm.py
colab upload -s "${SESSION}" "${REPO_DIR}/src/qsa_dfly2/data_v2.py" /content/qsa-dfly2/src/qsa_dfly2/data_v2.py
colab upload -s "${SESSION}" "$HOME/.config/rclone/rclone.conf" /root/.config/rclone/rclone.conf

# 3. Run rclone + vllm + datasets + GDrive pool restore detached (immune to Colab WebSocket timeouts)
echo "[$(date -Is)] Launching detached setup on ${SESSION}..."
colab_exec_retry 35 25 << PYEOF
import json, os, pathlib, subprocess, time
status_path = "/tmp/p6_setup_${WORKER_ID}.status"
log_path = "/tmp/p6_setup_${WORKER_ID}.log"
runner_path = "/tmp/p6_setup_runner_${WORKER_ID}.py"
for p in (status_path, status_path + ".tmp"):
    if os.path.exists(p):
        os.remove(p)

runner_code = r"""
import importlib.util, os, pathlib, shutil, subprocess, sys, zipfile

tok = os.environ.get("HF_TOKEN_SETUP", "")
gdrive_dest = os.environ["GDRIVE_DEST_SETUP"]
remote_dir = os.environ["REMOTE_DIR_SETUP"]
status_path = os.environ["STATUS_PATH_SETUP"]

try:
    if tok:
        tp = pathlib.Path.home() / ".cache" / "huggingface" / "token"
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(tok)
    if shutil.which("rclone") is None:
        print("[setup] installing rclone...", flush=True)
        subprocess.run("curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rc.zip", shell=True, check=True)
        with zipfile.ZipFile("/tmp/rc.zip") as z:
            m = [n for n in z.namelist() if n.endswith("/rclone")][0]
            z.extract(m, "/tmp")
            shutil.move("/tmp/" + m, "/usr/local/bin/rclone")
        os.chmod("/usr/local/bin/rclone", 0o755)
        os.remove("/tmp/rc.zip")
    pool_dst = os.path.join(remote_dir, "prompts_pool.json")
    if not os.path.exists(pool_dst) and gdrive_dest and gdrive_dest.lower() != "none":
        print(f"[setup] fetching {gdrive_dest}/prompts_pool.json...", flush=True)
        tmp_p = pool_dst + ".tmp"
        rc = subprocess.run([
            "rclone", "copyto", "--timeout=60s", "--contimeout=30s", "--retries=3",
            f"{gdrive_dest}/prompts_pool.json", tmp_p,
        ])
        if rc.returncode == 0 and os.path.exists(tmp_p) and os.path.getsize(tmp_p) > 0:
            os.replace(tmp_p, pool_dst)
        elif os.path.exists(tmp_p):
            os.remove(tmp_p)
    if importlib.util.find_spec("vllm") is None or importlib.util.find_spec("datasets") is None:
        print("[setup] installing vllm & datasets...", flush=True)
        subprocess.run(["pip", "install", "-q", "vllm", "datasets"], check=True)
    res = "OK:POOL=" + str(int(os.path.exists(pool_dst)))
    print(f"[setup] {res}", flush=True)
except Exception as exc:
    res = f"ERR:{exc}"
    print(f"[setup] {res}", file=sys.stderr, flush=True)

tmp_s = status_path + ".tmp"
pathlib.Path(tmp_s).write_text(res, encoding="utf-8")
os.replace(tmp_s, status_path)
"""
pathlib.Path(runner_path).write_text(runner_code, encoding="utf-8")
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["HF_TOKEN_SETUP"] = "${HF_TOKEN}"
env["GDRIVE_DEST_SETUP"] = "${GDRIVE_DEST}"
env["REMOTE_DIR_SETUP"] = "${REMOTE_DIR}"
env["STATUS_PATH_SETUP"] = status_path
logf = open(log_path, "wb")
proc = subprocess.Popen(["python3", runner_path], env=env, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
logf.close()
time.sleep(2)
print("SETUP_PID:", proc.pid, "ALIVE:", proc.poll() is None)
PYEOF

SETUP_RESULT=""
for ATTEMPT in $(seq 1 30); do
  POLL_OUT="$(colab_exec_retry 35 25 << PYEOF 2>/dev/null || echo "WAIT"
import os, pathlib, subprocess
sp = "/tmp/p6_setup_${WORKER_ID}.status"
if os.path.exists(sp):
    print("STATUS=" + pathlib.Path(sp).read_text(encoding="utf-8").strip())
else:
    alive = subprocess.run(["pgrep", "-f", "p6_setup_runner_${WORKER_ID}.py"], capture_output=True).returncode == 0
    print(f"WAIT alive={int(alive)}")
PYEOF
)"
  echo "[$(date -Is)] [setup ${ATTEMPT}/30] ${POLL_OUT}"
  if echo "${POLL_OUT}" | grep -q "^STATUS="; then
    SETUP_RESULT="$(echo "${POLL_OUT}" | grep "^STATUS=" | head -n 1 | sed 's/^STATUS=//')"
    break
  fi
  sleep 15
done

if [ -z "${SETUP_RESULT}" ] || echo "${SETUP_RESULT}" | grep -q "^ERR:"; then
  echo "[$(date -Is)] ERROR: detached setup failed on ${SESSION} (${SETUP_RESULT:-TIMEOUT}). Setup log tail:" >&2
  colab_exec_retry 30 20 << PYEOF >&2 || true
import pathlib
lp = pathlib.Path("/tmp/p6_setup_${WORKER_ID}.log")
print("\n".join(lp.read_text(encoding="utf-8", errors="ignore").splitlines()[-20:]) if lp.exists() else "NO_LOG")
PYEOF
  exit 1
fi

if ! echo "${SETUP_RESULT}" | grep -q "POOL=1"; then
  echo "[$(date -Is)] Falling back to direct colab upload for ${POOL_FILE}..."
  colab upload -s "${SESSION}" "${POOL_FILE}" "${REMOTE_DIR}/prompts_pool.json"
fi

# 4. Launch generator detached on Colab (with clear previous manifest check)
echo "[$(date -Is)] Launching gen_domain_think_vllm.py (${DOMAIN}/${WORKER_ID}, chunks=${CHUNKS:-ALL})..."
colab_exec_retry 40 30 << PYEOF
import os, pathlib, subprocess, time
mp = pathlib.Path("${REMOTE_DIR}/${WORKER_ID}/manifest_${WORKER_ID}.json")
mp.unlink(missing_ok=True)
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["PYTHONPATH"] = "/content/qsa-dfly2/src:" + env.get("PYTHONPATH", "")
if "${HF_TOKEN}":
    env["HF_TOKEN"] = "${HF_TOKEN}"
cmd = [
    "python3", "/content/qsa-dfly2/scripts/gen_domain_think_vllm.py",
    "--domain", "${DOMAIN}",
    "--worker-id", "${WORKER_ID}",
    "--require-frozen-pool",
    "--pool-file", "${REMOTE_DIR}/prompts_pool.json",
    "--model-id", "${MODEL_ID}",
    "--mode", "${MODE}",
    "--out-dir", "${REMOTE_DIR}",
    "--gdrive-dest", "${GDRIVE_DEST}",
    "--shard-size", "${SHARD_SIZE}",
    "--max-tokens", "${MAX_TOKENS}",
    "--max-model-len", "${MAX_MODEL_LEN}",
    "--temperature", "${TEMPERATURE}",
    "--top-p", "${TOP_P}",
    "--top-k", "${TOP_K}",
    "--greedy-ratio", "${GREEDY_RATIO}",
    "--quantization", "${QUANTIZATION}",
    "--max-wall-min", "${MAX_WALL_MIN}",
]
if "${CHUNKS}":
    cmd.extend(["--chunks", "${CHUNKS}"])
if "${EFFORT_MAX_TOKENS}":
    cmd.extend(["--effort-max-tokens", "${EFFORT_MAX_TOKENS}"])
if "${ALLOW_GATE_WARNINGS}" == "1":
    cmd.append("--allow-gate-warnings")
logf = open("${REMOTE_DIR}/${WORKER_ID}/gen.log", "wb")
proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
logf.close()
time.sleep(8)
print("GEN_PID:", proc.pid, "ALIVE:", proc.poll() is None)
PYEOF

# 5. Watch until manifest_${WORKER_ID}.json finishes; KEEP_ALIVE=1 leaves warm VM running!
CONSEC_EXEC_FAIL=0
while true; do
  STATUS="$(timeout 35 colab exec --session "${SESSION}" --timeout 25 -f /dev/stdin << PYEOF 2>/dev/null || echo "EXEC_FAIL"
import os, json, subprocess
mp = "${REMOTE_DIR}/${WORKER_ID}/manifest_${WORKER_ID}.json"
status = ""
if os.path.exists(mp):
    try:
        status = str(json.load(open(mp)).get("status") or "")
    except Exception:
        pass
done = int(status in ("done", "wall_limit"))
alive = subprocess.run(["pgrep", "-f", "gen_domain_think_vllm.py.*--worker-id ${WORKER_ID}"], capture_output=True).returncode == 0
tail = ""
lp = "${REMOTE_DIR}/${WORKER_ID}/gen.log"
if os.path.exists(lp):
    lines = open(lp).read().strip().splitlines()
    tail = lines[-1] if lines else ""
print(f"ALIVE={int(alive)} DONE={done} STATUS={status or 'running'} LAST={tail}")
PYEOF
)"
  echo "[$(date -Is)] ${STATUS}"
  if [ "${STATUS}" = "EXEC_FAIL" ]; then
    CONSEC_EXEC_FAIL=$((CONSEC_EXEC_FAIL + 1))
    if [ "${CONSEC_EXEC_FAIL}" -ge 10 ]; then
      if ! colab sessions 2>/dev/null | grep -qF "[${SESSION}]"; then
        echo "[$(date -Is)] ERROR: Session ${SESSION} lost/preempted; exiting for outer resume."
        notify "train_error" "Phase6 VM喪失 (${DOMAIN}/${WORKER_ID})" "セッション ${SESSION} が消失したため終了します（GDriveから再開可能）。"
        exit 2
      fi
      CONSEC_EXEC_FAIL=0
    fi
    sleep 45
    continue
  fi
  CONSEC_EXEC_FAIL=0
  if echo "${STATUS}" | grep -q "DONE=1"; then
    if [ "${KEEP_ALIVE}" -eq 0 ]; then
      echo "[$(date -Is)] Batch COMPLETE & uploaded to ${GDRIVE_DEST}/${WORKER_ID}! Stopping ${SESSION} (--stop-on-done)."
      colab stop -s "${SESSION}" || true
    else
      echo "[$(date -Is)] Batch COMPLETE & uploaded to ${GDRIVE_DEST}/${WORKER_ID}! Keeping warm VM ${SESSION} ALIVE (KEEP_ALIVE=1)."
    fi
    notify "train_done" "Phase6 生成完了 (${DOMAIN}/${WORKER_ID})" "chunks=${CHUNKS:-ALL} 完了・Google Drive保存済み (KEEP_ALIVE=${KEEP_ALIVE})"
    exit 0
  fi
  if echo "${STATUS}" | grep -q "ALIVE=0 DONE=0"; then
    echo "[$(date -Is)] ERROR: gen_domain_think_vllm.py exited before DONE=1! Keeping ${SESSION} alive."
    notify "train_error" "Phase6 生成異常停止 (${DOMAIN}/${WORKER_ID})" "完了前に停止しました。VM ${SESSION} を保持しています。"
    exit 1
  fi
  sleep 45
done
