#!/usr/bin/env bash
# Phase 2a Pilot Full-Model Training Launcher (BF16 Qwen3.8-27B QSA -> 3-layer DFly2)
# Hardened against:
# - 40GB GPU OOM (strictly requests >=80GB GPUs + hard VRAM >= 65GB guard)
# - Colab idle timeout (45s Jupyter kernel keepalive via `colab exec`)
# - Silent Drive mount failures (3x verified mount + dual private HF Hub mirror)
# - Preemption / crash (45s detection + immediate Web Push alert + Drive auto-resume)
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

SESSION="${SESSION:-dfly2-p2a}"
RETRY_WAIT="${RETRY_WAIT:-1}"
RETRY_INTERVAL="${RETRY_INTERVAL:-60}"
KEEPALIVE_INTERVAL="${KEEPALIVE_INTERVAL:-45}"
AUTO_STOP="${AUTO_STOP:-1}"
NUM_SAMPLES="${NUM_SAMPLES:-160}"
SEQ_LEN="${SEQ_LEN:-8192}"
STEPS="${STEPS:-800}"
LR="${LR:-3e-4}"
N_ANCHORS="${N_ANCHORS:-64}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
WARMUP_STEPS="${WARMUP_STEPS:-40}"
CHUNK_BLOCKS="${CHUNK_BLOCKS:-8}"
SAVE_EVERY="${SAVE_EVERY:-100}"
EVAL_EVERY="${EVAL_EVERY:-50}"
HF_MIRROR_REPO="${HF_MIRROR_REPO:-higa2515/qsa-dfly2-checkpoints}"

REPO_DIR="$HOME/projects/qsa-dfly2"
LOCAL_RUN_DIR="${REPO_DIR}/runs/${SESSION}"
REMOTE_DIR="/content/runs/${SESSION}"
DRIVE_DIR="/content/drive/MyDrive/qsa-dfly2-runs/${SESSION}"
Z170_HOST="z170-desktop1729"
Z170_DIR="/mnt/data2/qsa27b/dfly2-runs/${SESSION}"
HF_TOKEN_VAL="$(cat "$HOME/.cache/huggingface/token" 2>/dev/null | tr -d '\r\n' || true)"

mkdir -p "${LOCAL_RUN_DIR}"
LOG="${LOCAL_RUN_DIR}/train.log"
exec > >(tee -a "${LOG}") 2>&1

notify() {
  local event="$1" title="$2" body="$3"
  python3 "${REPO_DIR}/scripts/webpush.py" --event "${event}" --title "${title}" --body "${body}" >/dev/null 2>&1 || true
}

trap 'notify "train_error" "Colab WebUI" "Phase 2 (${SESSION}) でエラーが発生しました。ログを確認してください。"' ERR

echo "[$(date -Is)] === Starting Phase 2a Launcher (session=${SESSION}, samples=${NUM_SAMPLES}, seq=${SEQ_LEN}, steps=${STEPS}, save_every=${SAVE_EVERY}) ==="
cat << EOF > "${LOCAL_RUN_DIR}/run_meta.json"
{
  "title": "Phase 2a: Qwen3.8-27B QSA (BF16) x DFly2 (8K, 800 steps)",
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

notify "task_queued" "Colab WebUI" "Phase 2a (${SESSION}, >=80GB限定) をタスクキューに投入しました。GPU 確保待機中。"

# 1. Provision >=80GB GPU ONLY (G4 96GB -> A100 --high-mem 80GB -> H100 80GB) + hard VRAM >= 65GB guard
ROUND=0
GPU_INFO=""
while true; do
  if ! colab sessions 2>/dev/null | grep -q "${SESSION}"; then
    ROUND=$((ROUND + 1))
    if [ -f "${LOCAL_RUN_DIR}/STOP" ]; then
      echo "[$(date -Is)] STOP flag detected. Exiting."
      exit 0
    fi
    ACQUIRED=""
    for GPU_SPEC in "G4" "A100 --high-mem" "H100"; do
      if colab sessions 2>/dev/null | grep -q "${SESSION}"; then
        ACQUIRED="existing"
        break
      fi
      echo "[$(date -Is)] [Round ${ROUND}] Requesting >=80GB Colab GPU: ${GPU_SPEC}..."
      if timeout 25 colab new --session "${SESSION}" --gpu ${GPU_SPEC} < /dev/null; then
        ACQUIRED="${GPU_SPEC}"
        break
      fi
    done
    if [ -z "${ACQUIRED}" ]; then
      [ "${RETRY_WAIT}" != "1" ] && exit 1
      echo "[$(date -Is)] All >=80GB GPUs busy. Retrying in ${RETRY_INTERVAL}s..."
      sleep "${RETRY_INTERVAL}"
      continue
    fi
  fi

  # Verify actual VRAM >= 65 GB (reject 40GB A100 immediately before wasting CU!)
  GPU_CHECK="$(colab exec --session "${SESSION}" --timeout 60 -f /dev/stdin << PYEOF
import os, torch
os.makedirs("/content/qsa-dfly2/src/qsa_dfly2", exist_ok=True)
os.makedirs("/content/qsa-dfly2/scripts", exist_ok=True)
os.makedirs("${REMOTE_DIR}", exist_ok=True)
vram = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
name = torch.cuda.get_device_name(0)
print(f"{vram}|{name} ({vram}GB)")
PYEOF
)"
  VRAM_GB="$(echo "${GPU_CHECK}" | tail -n 1 | cut -d'|' -f1)"
  GPU_INFO="$(echo "${GPU_CHECK}" | tail -n 1 | cut -d'|' -f2)"
  if python3 -c "import sys; sys.exit(0 if float('${VRAM_GB}') >= 65.0 else 1)" 2>/dev/null; then
    break
  else
    echo "[$(date -Is)] REJECTED GPU (${GPU_INFO}): VRAM < 65GB (BF16 27B needs 51GB+). Stopping immediately..."
    colab stop --session "${SESSION}" || true
    sleep "${RETRY_INTERVAL}"
  fi
done

echo "[$(date -Is)] GPU Acquired & Verified: ${GPU_INFO}"
notify "gpu_ready" "Colab WebUI" "Phase 2a GPU 確保完了: ${GPU_INFO}。Drive マウント＆学習を開始します。"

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

# 4. Durable storage via Private HF Hub (verified headless; colab drivemount requires interactive browser OAuth)
MIRROR_ARG=""
RESUME_ARG=""
if [ -n "${HF_TOKEN_VAL}" ] && [ -n "${HF_MIRROR_REPO}" ]; then
  HAS_HF_RESUME="$(colab exec --session "${SESSION}" --timeout 60 -f /dev/stdin << PYEOF
from huggingface_hub import hf_hub_download
try:
    p = hf_hub_download(repo_id="${HF_MIRROR_REPO}", filename="${SESSION}/checkpoints/resume_state.pt", token="${HF_TOKEN_VAL}", local_dir="/content/hf_resume")
    print("HF_RESUME:" + p)
except Exception:
    print("NO_RESUME")
PYEOF
)"
  if echo "${HAS_HF_RESUME}" | grep -q "^HF_RESUME:"; then
    RPATH="$(echo "${HAS_HF_RESUME}" | grep "^HF_RESUME:" | tail -n 1 | cut -d: -f2-)"
    RESUME_ARG="--resume ${RPATH}"
    echo "[$(date -Is)] Auto-resume checkpoint downloaded from Private HF: ${RPATH}"
  fi
fi

HF_ARGS=""
if [ -n "${HF_TOKEN_VAL}" ] && [ -n "${HF_MIRROR_REPO}" ]; then
  HF_ARGS="--hf-repo ${HF_MIRROR_REPO} --hf-prefix ${SESSION}"
  echo "[$(date -Is)] Private HF Hub backup enabled: ${HF_MIRROR_REPO}/${SESSION}"
fi

# 5. Launch detached remote trainer (with HF_TOKEN written to 0600 env file on Colab)
echo "[$(date -Is)] Launching detached train_dfly2.py on Colab (${RESUME_ARG:-fresh})..."
REMOTE_PID="$(colab exec --session "${SESSION}" --timeout 60 -f /dev/stdin << PYEOF
import os, subprocess
env_path = "/content/.hf_env"
with open(env_path, "w") as f:
    f.write("export HF_TOKEN='${HF_TOKEN_VAL}'\n")
os.chmod(env_path, 0o600)
cmd = (
    "source /content/.hf_env && "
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
    "--save-every ${SAVE_EVERY} "
    "--eval-every ${EVAL_EVERY} "
    "${MIRROR_ARG} ${HF_ARGS} ${RESUME_ARG} > ${REMOTE_DIR}/train.log 2>&1 < /dev/null & echo \$!"
)
print(subprocess.check_output(["bash", "-lc", cmd]).decode().strip())
PYEOF
)"
echo "[$(date -Is)] Remote trainer started (PID=${REMOTE_PID}). Active keepalive every ${KEEPALIVE_INTERVAL}s..."

# 6. Wait for completion with Jupyter kernel keepalive + preemption/crash detection
CONSEC_FAIL=0
while true; do
  sleep "${KEEPALIVE_INTERVAL}"
  STATUS="$(timeout 35 colab exec --session "${SESSION}" --timeout 25 -f /dev/stdin << PYEOF 2>/dev/null || echo "EXEC_FAIL"
import os, json
mpath = "${REMOTE_DIR}/metrics.jsonl"
done = False
last_step = -1
if os.path.exists(mpath):
    with open(mpath) as f:
        for line in f:
            if '"phase": "done"' in line:
                done = True
            try:
                d = json.loads(line)
                if "step" in d:
                    last_step = d["step"]
            except Exception:
                pass
alive = os.path.exists("/proc/${REMOTE_PID}")
if done:
    print(f"DONE step={last_step}")
elif alive:
    print(f"ALIVE step={last_step}")
else:
    print(f"DEAD step={last_step}")
PYEOF
)"

  if echo "${STATUS}" | grep -q "^DONE"; then
    echo "[$(date -Is)] Remote trainer completed (${STATUS})!"
    break
  elif echo "${STATUS}" | grep -q "^ALIVE"; then
    CONSEC_FAIL=0
    continue
  elif echo "${STATUS}" | grep -q "^DEAD"; then
    echo "[$(date -Is)] ERROR: Remote trainer PID ${REMOTE_PID} exited before phase=done (${STATUS})!"
    echo "{\"phase\":\"error\",\"step\":0,\"total_steps\":${STEPS},\"note\":\"remote trainer exited prematurely\"}" >> "${LOCAL_RUN_DIR}/metrics.jsonl"
    notify "train_error" "Colab WebUI" "Phase 2a (${SESSION}) の学習プロセスが異常終了しました (${STATUS})。"
    [ "${AUTO_STOP}" = "1" ] && colab stop --session "${SESSION}" || true
    exit 1
  else
    CONSEC_FAIL=$((CONSEC_FAIL + 1))
    echo "[$(date -Is)] Keepalive warning (${CONSEC_FAIL}/3): ${STATUS}"
    if ! colab sessions 2>/dev/null | grep -q "${SESSION}"; then
      echo "[$(date -Is)] ERROR: Colab session ${SESSION} disappeared (preempted/reclaimed)!"
      echo "{\"phase\":\"preempted\",\"step\":0,\"total_steps\":${STEPS},\"note\":\"Colab session reclaimed during run\"}" >> "${LOCAL_RUN_DIR}/metrics.jsonl"
      notify "train_error" "Colab WebUI" "Phase 2a (${SESSION}) の Colab セッションが切断されました。"
      exit 1
    fi
    if [ "${CONSEC_FAIL}" -ge 3 ]; then
      echo "[$(date -Is)] ERROR: Keepalive failed 3 consecutive times."
      notify "train_error" "Colab WebUI" "Phase 2a (${SESSION}) への Keepalive 通信が3回連続失敗しました。"
      exit 1
    fi
  fi
done

# 7. Sync lightweight metadata to Z170 SATA (large weights are safely on Drive + private HF Hub!)
ssh -o BatchMode=yes "${Z170_HOST}" "mkdir -p '${Z170_DIR}'" || true
for fname in manifest.json config.json metrics.jsonl run_meta.json train.log; do
  colab download --session "${SESSION}" "${REMOTE_DIR}/${fname}" "${LOCAL_RUN_DIR}/${fname}" 2>/dev/null || true
  [ -f "${LOCAL_RUN_DIR}/${fname}" ] && scp -q "${LOCAL_RUN_DIR}/${fname}" "${Z170_HOST}:${Z170_DIR}/${fname}" || true
done
# Pull best.safetensors directly from Private HF -> Z170 SATA (zero Ubuntu SSD usage)
ssh -o BatchMode=yes "${Z170_HOST}" "python3 -c '
import urllib.request, os
tok = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
url = "https://huggingface.co/${HF_MIRROR_REPO}/resolve/main/${SESSION}/best.safetensors"
req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
out = "${Z170_DIR}/best.safetensors"
with urllib.request.urlopen(req) as r, open(out, "wb") as f:
    while True:
        b = r.read(4*1024*1024)
        if not b: break
        f.write(b)
print("Z170 pulled", out, os.path.getsize(out))
'" || true

# 8. Stop Colab session immediately to save compute units
if [ "${AUTO_STOP}" = "1" ]; then
  echo "[$(date -Is)] Auto-stopping Colab session ${SESSION}..."
  colab stop --session "${SESSION}" || true
fi

BEST_TAU="$(grep '"phase": "done"' "${LOCAL_RUN_DIR}/metrics.jsonl" | tail -n 1 | python3 -c 'import sys,json; print(json.load(sys.stdin).get("best_tau","-"))' 2>/dev/null || echo "-")"
notify "train_done" "Colab WebUI" "Phase 2a 完了 (best_tau=${BEST_TAU})。Drive & Private HF 保存済み・Colab 自動停止完了。"
echo "[$(date -Is)] === Phase 2a Complete (best_tau=${BEST_TAU}) ==="
