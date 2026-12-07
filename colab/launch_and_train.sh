#!/usr/bin/env bash
# End-to-end Phase 1 Colab launcher with iOS PWA Push notifications & optional retry loop.
# Usage:
#   SESSION=dfly2-smoke RETRY_WAIT=1 bash colab/launch_and_train.sh
set -euo pipefail

SESSION="${SESSION:-dfly2-smoke}"
RETRY_WAIT="${RETRY_WAIT:-1}"          # 1 = keep retrying A100/H100/G4 until acquired
RETRY_INTERVAL="${RETRY_INTERVAL:-60}"
AUTO_STOP="${AUTO_STOP:-1}"           # 1 = stop Colab session automatically after fetch # seconds between retry rounds
REPO_DIR="$HOME/projects/qsa-dfly2"
LOCAL_RUN_DIR="${REPO_DIR}/runs/${SESSION}"
REMOTE_DIR="/content/runs/smoke"
mkdir -p "${LOCAL_RUN_DIR}"

LOG="${LOCAL_RUN_DIR}/train.log"
exec > >(tee -a "${LOG}") 2>&1

notify() {
  local event="$1" title="$2" body="$3"
  python3 "${REPO_DIR}/scripts/webpush.py" --event "${event}" --title "${title}" --body "${body}" >/dev/null 2>&1 || true
}

trap 'notify "train_error" "DFly2 学習エラー" "セッション ${SESSION} でエラーが発生しました。ログを確認してください。"' ERR

echo "[$(date -Is)] === Starting Phase 1 Colab Launcher (session=${SESSION}, retry=${RETRY_WAIT}) ==="
cat << EOF > "${LOCAL_RUN_DIR}/run_meta.json"
{
  "title": "Phase 1 Smoke: Qwen3.8-27B QSA (BF16) x DFly2",
  "paired_layers": [51, 55, 59],
  "gamma": 5,
  "steps": 100,
  "lr": 0.0001,
  "pid": $$,
  "started_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
echo "{\"phase\":\"provisioning\",\"step\":0,\"total_steps\":100,\"elapsed_sec\":0}" > "${LOCAL_RUN_DIR}/metrics.jsonl"

notify "task_queued" "Colab WebUI" "Phase 1 スモーク (${SESSION}) をタスクキューに投入しました。GPU 確保待機を開始します。"

# 1. Provision GPU session (A100 -> H100 -> G4, with optional retry loop)
ACQUIRED=""
ROUND=0
while ! colab sessions 2>/dev/null | grep -q "${SESSION}"; do
  ROUND=$((ROUND + 1))
  if [ -f "${LOCAL_RUN_DIR}/STOP" ]; then
    echo "[$(date -Is)] STOP flag detected during provisioning. Exiting."
    exit 0
  fi
  for GPU_SPEC in "A100 --high-mem" "H100" "G4" "A100"; do
    if colab sessions 2>/dev/null | grep -q "${SESSION}"; then
      ACQUIRED="existing"
      break
    fi
    echo "[$(date -Is)] [Round ${ROUND}] Requesting Colab GPU: ${GPU_SPEC}..."
    if timeout 25 colab new --session "${SESSION}" --gpu ${GPU_SPEC} < /dev/null; then
      ACQUIRED="${GPU_SPEC}"
      break
    fi
  done
  if [ -n "${ACQUIRED}" ]; then
    break
  fi
  if [ "${RETRY_WAIT}" != "1" ]; then
    echo "[$(date -Is)] No high-tier GPU available right now."
    notify "train_error" "Colab GPU 確保失敗" "A100/H100/G4 が混雑中のため確保できませんでした。"
    exit 1
  fi
  echo "[$(date -Is)] All high-tier GPUs busy. Retrying in ${RETRY_INTERVAL}s..."
  sleep "${RETRY_INTERVAL}"
done

GPU_INFO="$(colab exec --session "${SESSION}" --timeout 60 -f /dev/stdin << 'PYEOF'
import os, torch
os.makedirs("/content/qsa-dfly2/src/qsa_dfly2", exist_ok=True)
os.makedirs("/content/qsa-dfly2/scripts", exist_ok=True)
os.makedirs("/content/runs/smoke", exist_ok=True)
print(f"{torch.cuda.get_device_name(0)} ({round(torch.cuda.get_device_properties(0).total_memory/1e9, 1)}GB)")
PYEOF
)"
echo "[$(date -Is)] GPU Acquired: ${GPU_INFO}"
notify "gpu_ready" "Colab GPU 確保完了！" "${GPU_INFO} を確保しました。Phase 1 ミニ学習を開始します。"

colab url --session "${SESSION}" || true

# 2. Upload code directly
echo "[$(date -Is)] Uploading qsa-dfly2 code to Colab..."
colab upload --session "${SESSION}" "${REPO_DIR}/src/qsa_dfly2/__init__.py" "/content/qsa-dfly2/src/qsa_dfly2/__init__.py"
colab upload --session "${SESSION}" "${REPO_DIR}/src/qsa_dfly2/model.py" "/content/qsa-dfly2/src/qsa_dfly2/model.py"
colab upload --session "${SESSION}" "${REPO_DIR}/scripts/train_dfly2.py" "/content/qsa-dfly2/scripts/train_dfly2.py"

# 3. Install dependencies
echo "[$(date -Is)] Installing dependencies on Colab..."
colab exec --session "${SESSION}" --timeout 300 -f /dev/stdin << 'PYEOF'
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "safetensors", "datasets", "accelerate", "huggingface_hub"])
import transformers
print("transformers:", transformers.__version__)
PYEOF

# 4. Mount Google Drive if available
MIRROR_ARG=""
if colab drivemount --session "${SESSION}" 2>/dev/null; then
  echo "[$(date -Is)] Google Drive mounted."
  MIRROR_ARG="--mirror-dir /content/drive/MyDrive/qsa-dfly2-runs/${SESSION}"
fi

# 5. Run Stage A + Stage B
echo "[$(date -Is)] Launching train_dfly2.py..."
colab exec --session "${SESSION}" --timeout 0 -f /dev/stdin << PYEOF
import os, subprocess, sys
env = dict(os.environ, PYTHONPATH="/content/qsa-dfly2/src", PYTHONUNBUFFERED="1")
cmd = [
    sys.executable, "/content/qsa-dfly2/scripts/train_dfly2.py",
    "--model-id", "higa2515/Qwen3.8-27B-QSA-BF16",
    "--out-dir", "${REMOTE_DIR}",
    "--num-samples", "16",
    "--seq-len", "4096",
    "--steps", "100",
    "--n-anchors", "24",
    "--chunk-blocks", "4",
    "--save-every", "50",
    "--eval-every", "25",
]
mirror = "${MIRROR_ARG}"
if mirror:
    cmd.extend(mirror.split())
with open("${REMOTE_DIR}/train.log", "w") as lf:
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lf.write(line)
        lf.flush()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"train_dfly2.py exited with code {rc}")
PYEOF

echo "[$(date -Is)] Fetching artifacts locally..."
if [[ -f "${REPO_DIR}/colab/fetch_run.sh" ]]; then
  bash "${REPO_DIR}/colab/fetch_run.sh" "${SESSION}" "${REMOTE_DIR}" "${LOCAL_RUN_DIR}"
else
  echo "[info] fetch_run.sh not present; skipping local pull"
fi
if [ "${AUTO_STOP}" = "1" ]; then
  echo "[$(date -Is)] Stopping Colab session ${SESSION} to save compute units..."
  colab stop --session "${SESSION}" || true
fi
notify "train_done" "Colab WebUI" "学習完了・ローカルストレージ回収＆インスタンス停止完了 (${SESSION})。"
echo "[$(date -Is)] === Complete ==="
