#!/usr/bin/env bash
# Colab G4 vLLM FP8 On-Policy Japanese <think> Corpus Generator (Qwen/Qwen3.8-27B)
# Usage:
#   ./colab/launch_gen_ja_think.sh --dry-run
#   ./colab/launch_gen_ja_think.sh
#   NUM_PROMPTS=15000 ./colab/launch_gen_ja_think.sh
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

SESSION="${SESSION:-ja-think-gen}"
RUN_ID="${RUN_ID:-ja-think-gen}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3.8-27B}"
MODE="${MODE:-think}"
NUM_PROMPTS="${NUM_PROMPTS:-30000}"
SHARD_SIZE="${SHARD_SIZE:-500}"
MAX_TOKENS="${MAX_TOKENS:-16384}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-20480}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
GREEDY_RATIO="${GREEDY_RATIO:-0.0}"
QUANTIZATION="${QUANTIZATION:-fp8}"
if [ -z "${GDRIVE_DEST:-}" ]; then
  if [ "${MODE}" = "nothink" ]; then
    GDRIVE_DEST="gdrive:qsa-dfly2-archive/ja-nothink-qwen38-27b"
  else
    GDRIVE_DEST="gdrive:qsa-dfly2-archive/ja-think-qwen38-27b"
  fi
fi

REPO_DIR="$HOME/projects/qsa-dfly2"
LOCAL_RUN_DIR="${REPO_DIR}/runs/${RUN_ID}"
REMOTE_DIR="/content/ja_think_out"
LOG="${LOCAL_RUN_DIR}/launch.log"

if [ "${1:-}" = "--dry-run" ]; then
  cat << SUMMARY
=== Japanese (${MODE}) On-Policy Generator (Colab G4 vLLM FP8) Dry-Run ===
SESSION       : ${SESSION}
MODEL_ID      : ${MODEL_ID} (mode=${MODE}, quantization=${QUANTIZATION})
NUM_PROMPTS   : ${NUM_PROMPTS} (shard_size=${SHARD_SIZE}, T=${TEMPERATURE}, top_p=${TOP_P}, top_k=${TOP_K}, greedy_ratio=${GREEDY_RATIO})
CONTEXT       : max_tokens=${MAX_TOKENS}, max_model_len=${MAX_MODEL_LEN}
GDRIVE_DEST   : ${GDRIVE_DEST}
SUMMARY
  exit 0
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
  echo "[$(date -Is)] ERROR: launch_gen_ja_think.sh exited with rc=${rc}"
  notify "train_error" "JA <think> 生成異常終了" "終了コード ${rc}。ログを確認してください。"
}
trap '_on_err' ERR

notify "task_queued" "JA <think> 生成 G4キュー開始" "Qwen/Qwen3.8-27B (${NUM_PROMPTS}件) のG4 3秒スタッガード確保を開始"
echo "[$(date -Is)] === Starting JA <think> generator (model=${MODEL_ID}, prompts=${NUM_PROMPTS}) ==="

# 1. Acquire G4 via guarded 3s staggered attack
export COLAB_CLI_ASSIGN_RETRIES=0
export COLAB_CLI_RETRY_BACKOFF=0
REQ_TIMEOUT="${REQ_TIMEOUT:-25}"
STAGGER_SEC="${STAGGER_SEC:-3}"
BASE_SESSION="${SESSION}"
WINNER_FILE="${LOCAL_RUN_DIR}/.winner_session"
ACQUIRED=""

cleanup_extra_sessions() {
  local keep="$1"
  local active
  active="$(colab sessions 2>/dev/null | grep -oE "\[${BASE_SESSION}(-[a-z0-9]+)?\]" | tr -d '[]' || true)"
  for s in $active; do
    if [ "$s" != "$keep" ]; then
      echo "[$(date -Is)] [guard] Stopping extra session '$s'..."
      colab stop -s "$s" >/dev/null 2>&1 || true
    fi
  done
}

for ROUND in $(seq 1 200); do
  EXISTING="$(colab sessions 2>/dev/null | grep -oE "\[${BASE_SESSION}(-[a-z0-9]+)?\]" | tr -d '[]' | head -n 1 || true)"
  if [ -n "${EXISTING}" ]; then
    SESSION="${EXISTING}"
    ACQUIRED="existing"
  else
    rm -f "${WINNER_FILE}"
    PIDS=()
    for TAG in g4a g4b g4c; do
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

  if [ -n "${ACQUIRED}" ]; then
    VRAM_OK="$(timeout 35 colab exec --session "${SESSION}" --timeout 25 -f /dev/stdin << 'PYEOF' 2>/dev/null || echo "FAIL"
import torch
gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
name = torch.cuda.get_device_properties(0).name
print(f"GPU={name} VRAM={gb:.1f}GB OK={int(gb >= 65.0)}")
PYEOF
)"
    echo "[$(date -Is)] GPU check (${SESSION}): ${VRAM_OK}"
    if echo "${VRAM_OK}" | grep -q "OK=1"; then
      notify "gpu_ready" "JA <think> 生成 G4確保完了" "${VRAM_OK} (${SESSION}) — vLLMセットアップ開始"
      break
    else
      colab stop -s "${SESSION}" || true
      cleanup_extra_sessions ""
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

# 2. Upload script & rclone.conf
timeout 30 colab exec --session "${SESSION}" --timeout 20 -f /dev/stdin << PYEOF
import os
for d in ["/content/qsa-dfly2/scripts", "/root/.config/rclone", "${REMOTE_DIR}"]:
    os.makedirs(d, exist_ok=True)
PYEOF
colab upload -s "${SESSION}" "${REPO_DIR}/scripts/gen_ja_think_vllm.py" /content/qsa-dfly2/scripts/gen_ja_think_vllm.py
colab upload -s "${SESSION}" "$HOME/.config/rclone/rclone.conf" /root/.config/rclone/rclone.conf

# 3. Install rclone + vllm + datasets
echo "[$(date -Is)] Installing rclone + vllm..."
timeout 300 colab exec --session "${SESSION}" --timeout 280 -f /dev/stdin << PYEOF
import os, subprocess, pathlib, zipfile, shutil
tok = "${HF_TOKEN}"
if tok:
    tp = pathlib.Path.home() / ".cache" / "huggingface" / "token"
    tp.parent.mkdir(parents=True, exist_ok=True)
    tp.write_text(tok)
if shutil.which("rclone") is None:
    subprocess.run("curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rc.zip", shell=True, check=True)
    with zipfile.ZipFile("/tmp/rc.zip") as z:
        m = [n for n in z.namelist() if n.endswith("/rclone")][0]
        z.extract(m, "/tmp")
        shutil.move("/tmp/" + m, "/usr/local/bin/rclone")
    os.chmod("/usr/local/bin/rclone", 0o755)
    os.remove("/tmp/rc.zip")
subprocess.run("pip install -q vllm datasets", shell=True, check=True)
print("SETUP_OK")
PYEOF

# 4. Launch generator detached on Colab
echo "[$(date -Is)] Launching gen_ja_think_vllm.py..."
timeout 40 colab exec --session "${SESSION}" --timeout 30 -f /dev/stdin << PYEOF
import os, subprocess, time
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
if "${HF_TOKEN}":
    env["HF_TOKEN"] = "${HF_TOKEN}"
cmd = [
    "python3", "/content/qsa-dfly2/scripts/gen_ja_think_vllm.py",
    "--model-id", "${MODEL_ID}",
    "--mode", "${MODE}",
    "--out-dir", "${REMOTE_DIR}",
    "--gdrive-dest", "${GDRIVE_DEST}",
    "--num-prompts", "${NUM_PROMPTS}",
    "--shard-size", "${SHARD_SIZE}",
    "--max-tokens", "${MAX_TOKENS}",
    "--max-model-len", "${MAX_MODEL_LEN}",
    "--temperature", "${TEMPERATURE}",
    "--top-p", "${TOP_P}",
    "--top-k", "${TOP_K}",
    "--greedy-ratio", "${GREEDY_RATIO}",
    "--quantization", "${QUANTIZATION}",
]
logf = open("${REMOTE_DIR}/gen.log", "wb")
proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
logf.close()
time.sleep(8)
print("GEN_PID:", proc.pid, "ALIVE:", proc.poll() is None)
PYEOF

# 5. Watch until manifest.json status=done, then auto-stop Colab!
while true; do
  STATUS="$(timeout 35 colab exec --session "${SESSION}" --timeout 25 -f /dev/stdin << PYEOF 2>/dev/null || echo "EXEC_FAIL"
import os, json, subprocess
mp = "${REMOTE_DIR}/manifest.json"
done = False
if os.path.exists(mp):
    try:
        done = (json.load(open(mp)).get("status") == "done")
    except Exception:
        pass
alive = subprocess.run(["pgrep", "-f", "gen_ja_think_vllm.py"], capture_output=True).returncode == 0
tail = ""
if os.path.exists("${REMOTE_DIR}/gen.log"):
    lines = open("${REMOTE_DIR}/gen.log").read().strip().splitlines()
    tail = lines[-1] if lines else ""
print(f"ALIVE={int(alive)} DONE={int(done)} LAST={tail}")
PYEOF
)"
  echo "[$(date -Is)] ${STATUS}"
  if echo "${STATUS}" | grep -q "DONE=1"; then
    echo "[$(date -Is)] Generation COMPLETE & uploaded to ${GDRIVE_DEST}! Stopping ${SESSION}."
    colab stop -s "${SESSION}" || true
    notify "train_done" "JA <think> 生成完了" "${NUM_PROMPTS}件の生成・Google Drive保存が完了し、G4を自動停止しました"
    exit 0
  fi
  if echo "${STATUS}" | grep -q "ALIVE=0 DONE=0"; then
    echo "[$(date -Is)] ERROR: gen_ja_think_vllm.py exited before DONE=1! Keeping ${SESSION} alive."
    notify "train_error" "JA <think> 生成異常停止" "完了前に停止しました。ログ確認のためVMを保持しています。"
    exit 1
  fi
  sleep 45
done
