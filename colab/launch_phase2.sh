#!/usr/bin/env bash
# Phase 2a Pilot Full-Model Training Launcher (BF16 Qwen3.8-27B QSA -> 3-layer DFly2)
# - Prioritizes G4 (96GB Blackwell) -> A100 -> H100
# - Extracts 160 mixed-domain long samples (up to 8192 tok) -> Trains 800 steps (~1M tokens)
# - Mirrors all weights/checkpoints directly to Google Drive, then stops Colab immediately (zero idle CU waste)
set -euo pipefail

SESSION="${SESSION:-dfly2-p2a}"
RETRY_WAIT="${RETRY_WAIT:-1}"
RETRY_INTERVAL="${RETRY_INTERVAL:-60}"
AUTO_STOP="${AUTO_STOP:-1}"
NUM_SAMPLES="${NUM_SAMPLES:-160}"
SEQ_LEN="${SEQ_LEN:-8192}"
STEPS="${STEPS:-800}"
LR="${LR:-3e-4}"
N_ANCHORS="${N_ANCHORS:-64}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
WARMUP_STEPS="${WARMUP_STEPS:-40}"
CHUNK_BLOCKS="${CHUNK_BLOCKS:-8}"

REPO_DIR="$HOME/projects/qsa-dfly2"
LOCAL_RUN_DIR="${REPO_DIR}/runs/${SESSION}"
REMOTE_DIR="/content/runs/${SESSION}"
DRIVE_DIR="/content/drive/MyDrive/qsa-dfly2-runs/${SESSION}"
Z170_HOST="z170-desktop1729"
Z170_DIR="/mnt/data2/qsa27b/dfly2-runs/${SESSION}"

mkdir -p "${LOCAL_RUN_DIR}"
LOG="${LOCAL_RUN_DIR}/train.log"
exec > >(tee -a "${LOG}") 2>&1

notify() {
  local event="$1" title="$2" body="$3"
  python3 "${REPO_DIR}/scripts/webpush.py" --event "${event}" --title "${title}" --body "${body}" >/dev/null 2>&1 || true
}

trap 'notify "train_error" "Colab WebUI" "Phase 2 (${SESSION}) でエラーが発生しました。ログを確認してください。"' ERR

echo "[$(date -Is)] === Starting Phase 2a Launcher (session=${SESSION}, samples=${NUM_SAMPLES}, seq=${SEQ_LEN}, steps=${STEPS}) ==="
cat << EOF > "${LOCAL_RUN_DIR}/run_meta.json"
{
  "title": "Phase 2a: Qwen3.8-27B QSA (BF16) x DFly2 (Mixed 8K, 800 steps)",
  "paired_layers": [51, 55, 59],
  "gamma": 5,
  "steps": ${STEPS},
  "lr": ${LR},
  "n_anchors": ${N_ANCHORS},
  "grad_accum": ${GRAD_ACCUM},
  "pid": $$,
  "started_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
echo "{\"phase\":\"provisioning\",\"step\":0,\"total_steps\":${STEPS},\"elapsed_sec\":0}" > "${LOCAL_RUN_DIR}/metrics.jsonl"

notify "task_queued" "Colab WebUI" "Phase 2a 本学習 (${SESSION}) をタスクキューに投入しました。GPU 確保待機を開始します。"

# 1. Provision GPU (prioritize G4 96GB -> A100 -> H100) with duplicate guard
ACQUIRED=""
ROUND=0
while ! colab sessions 2>/dev/null | grep -q "${SESSION}"; do
  ROUND=$((ROUND + 1))
  if [ -f "${LOCAL_RUN_DIR}/STOP" ]; then
    echo "[$(date -Is)] STOP flag detected. Exiting."
    exit 0
  fi
  for GPU_SPEC in "G4" "A100 --high-mem" "H100" "A100"; do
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
  [ -n "${ACQUIRED}" ] && break
  [ "${RETRY_WAIT}" != "1" ] && exit 1
  echo "[$(date -Is)] All high-tier GPUs busy. Retrying in ${RETRY_INTERVAL}s..."
  sleep "${RETRY_INTERVAL}"
done

GPU_INFO="$(colab exec --session "${SESSION}" --timeout 60 -f /dev/stdin << PYEOF
import os, torch
os.makedirs("/content/qsa-dfly2/src/qsa_dfly2", exist_ok=True)
os.makedirs("/content/qsa-dfly2/scripts", exist_ok=True)
os.makedirs("${REMOTE_DIR}", exist_ok=True)
print(f"{torch.cuda.get_device_name(0)} ({round(torch.cuda.get_device_properties(0).total_memory/1e9, 1)}GB)")
PYEOF
)"
echo "[$(date -Is)] GPU Acquired: ${GPU_INFO}"
notify "gpu_ready" "Colab WebUI" "Phase 2a GPU 確保完了: ${GPU_INFO}。抽出＆本学習を開始します。"

# 2. Upload code
colab upload --session "${SESSION}" "${REPO_DIR}/src/qsa_dfly2/__init__.py" "/content/qsa-dfly2/src/qsa_dfly2/__init__.py"
colab upload --session "${SESSION}" "${REPO_DIR}/src/qsa_dfly2/model.py" "/content/qsa-dfly2/src/qsa_dfly2/model.py"
colab upload --session "${SESSION}" "${REPO_DIR}/scripts/train_dfly2.py" "/content/qsa-dfly2/scripts/train_dfly2.py"

# 3. Install dependencies
echo "[$(date -Is)] Installing dependencies on Colab..."
colab exec --session "${SESSION}" --timeout 300 -f /dev/stdin << 'PYEOF'
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "safetensors", "datasets", "accelerate", "huggingface_hub"])
PYEOF

# 4. Mount Google Drive (primary durable storage for 2.7GB weights)
MIRROR_ARG=""
if colab drivemount --session "${SESSION}" 2>/dev/null; then
  echo "[$(date -Is)] Google Drive mounted: ${DRIVE_DIR}"
  MIRROR_ARG="--mirror-dir ${DRIVE_DIR}"
fi

# 5. Launch detached remote trainer so WebSocket hiccups never kill training
echo "[$(date -Is)] Launching detached train_dfly2.py on Colab..."
REMOTE_PID="$(colab exec --session "${SESSION}" --timeout 60 -f /dev/stdin << PYEOF
import subprocess
cmd = (
    "PYTHONPATH=/content/qsa-dfly2/src PYTHONUNBUFFERED=1 "
    "nohup python3 /content/qsa-dfly2/scripts/train_dfly2.py "
    "--model-id higa2515/Qwen3.8-27B-QSA-BF16 "
    "--out-dir ${REMOTE_DIR} "
    "--mix-domains "
    "--num-samples ${NUM_SAMPLES} "
    "--seq-len ${SEQ_LEN} "
    "--steps ${STEPS} "
    "--lr ${LR} "
    "--n-anchors ${N_ANCHORS} "
    "--grad-accum ${GRAD_ACCUM} "
    "--warmup-steps ${WARMUP_STEPS} "
    "--chunk-blocks ${CHUNK_BLOCKS} "
    "--save-every 200 "
    "--eval-every 50 "
    "${MIRROR_ARG} > ${REMOTE_DIR}/train.log 2>&1 < /dev/null & echo \$!"
)
print(subprocess.check_output(["bash", "-lc", cmd]).decode().strip())
PYEOF
)"
echo "[$(date -Is)] Remote trainer started (PID=${REMOTE_PID}). Polling until phase=done..."

# 6. Wait for completion via metrics.jsonl
while true; do
  if grep -q '"phase": "done"' "${LOCAL_RUN_DIR}/metrics.jsonl" 2>/dev/null; then
    echo "[$(date -Is)] Detected phase=done in metrics.jsonl!"
    break
  fi
  sleep 15
done

# 7. Sync lightweight metadata to Z170 SATA (large weights are already safely mirrored on Google Drive!)
ssh -o BatchMode=yes "${Z170_HOST}" "mkdir -p '${Z170_DIR}'" || true
for fname in manifest.json config.json metrics.jsonl run_meta.json train.log; do
  colab download --session "${SESSION}" "${REMOTE_DIR}/${fname}" "${LOCAL_RUN_DIR}/${fname}" 2>/dev/null || true
  [ -f "${LOCAL_RUN_DIR}/${fname}" ] && scp -q "${LOCAL_RUN_DIR}/${fname}" "${Z170_HOST}:${Z170_DIR}/${fname}" || true
done

# 8. Stop Colab session immediately to save compute units
if [ "${AUTO_STOP}" = "1" ]; then
  echo "[$(date -Is)] Auto-stopping Colab session ${SESSION}..."
  colab stop --session "${SESSION}" || true
fi

BEST_TAU="$(grep '"phase": "done"' "${LOCAL_RUN_DIR}/metrics.jsonl" | tail -n 1 | python3 -c 'import sys,json; print(json.load(sys.stdin).get("best_tau","-"))' 2>/dev/null || echo "-")"
notify "train_done" "Colab WebUI" "Phase 2a 完了 (best_tau=${BEST_TAU})。Drive へ保存済み・Colab 自動停止完了。"
echo "[$(date -Is)] === Phase 2a Complete (best_tau=${BEST_TAU}) ==="
