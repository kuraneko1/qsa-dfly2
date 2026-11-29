#!/usr/bin/env bash
# End-to-end Phase 1 Colab launcher:
# 1) Provision A100 (fallback H100) session
# 2) Upload qsa-dfly2 source & trainer (no GitHub token needed on Colab)
# 3) Run Stage A (BF16 27B QSA extraction) -> Stage B (DFly2 smoke training)
# 4) Sync live logs/metrics to local mobile WebUI
set -euo pipefail

SESSION="${SESSION:-dfly2-smoke}"
REPO_DIR="$HOME/projects/qsa-dfly2"
LOCAL_RUN_DIR="${REPO_DIR}/runs/${SESSION}"
REMOTE_DIR="/content/runs/smoke"
mkdir -p "${LOCAL_RUN_DIR}"

LOG="${LOCAL_RUN_DIR}/train.log"
exec > >(tee -a "${LOG}") 2>&1

echo "[$(date -Is)] === Starting Phase 1 Colab Launcher (session=${SESSION}) ==="
cat << EOF > "${LOCAL_RUN_DIR}/run_meta.json"
{
  "title": "Phase 1 Smoke: Qwen3.8-27B QSA (BF16) x DFly2",
  "paired_layers": [51, 55, 59],
  "gamma": 5,
  "steps": 100,
  "lr": 0.0001,
  "started_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
echo "{\"phase\":\"provisioning\",\"step\":0,\"total_steps\":100,\"elapsed_sec\":0}" > "${LOCAL_RUN_DIR}/metrics.jsonl"

# 1. Provision GPU session (try A100 first, then H100)
if ! colab sessions 2>/dev/null | grep -q "${SESSION}"; then
  echo "[$(date -Is)] Requesting Colab A100 GPU..."
  if ! timeout 120 colab new --session "${SESSION}" --gpu A100 --high-mem < /dev/null; then
    echo "[$(date -Is)] A100 timed out; trying H100..."
    timeout 120 colab new --session "${SESSION}" --gpu H100 < /dev/null
  fi
fi

echo "[$(date -Is)] Colab session ready:"
colab url --session "${SESSION}" || true

# 2. Check GPU & disk, create remote dirs
colab exec --session "${SESSION}" --timeout 60 -f /dev/stdin << 'PYEOF'
import os, subprocess, torch
os.makedirs("/content/qsa-dfly2/src/qsa_dfly2", exist_ok=True)
os.makedirs("/content/qsa-dfly2/scripts", exist_ok=True)
os.makedirs("/content/runs/smoke", exist_ok=True)
print("GPU:", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), "GB")
print(subprocess.check_output(["df", "-h", "/content"]).decode())
PYEOF

# 3. Upload code directly (private repo safe)
echo "[$(date -Is)] Uploading qsa-dfly2 code to Colab..."
colab upload --session "${SESSION}" "${REPO_DIR}/src/qsa_dfly2/__init__.py" "/content/qsa-dfly2/src/qsa_dfly2/__init__.py"
colab upload --session "${SESSION}" "${REPO_DIR}/src/qsa_dfly2/model.py" "/content/qsa-dfly2/src/qsa_dfly2/model.py"
colab upload --session "${SESSION}" "${REPO_DIR}/scripts/train_dfly2.py" "/content/qsa-dfly2/scripts/train_dfly2.py"

# 4. Install required packages on Colab
echo "[$(date -Is)] Installing/updating dependencies on Colab..."
colab exec --session "${SESSION}" --timeout 300 -f /dev/stdin << 'PYEOF'
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "safetensors", "datasets", "accelerate", "huggingface_hub"])
import transformers
print("transformers version:", transformers.__version__)
PYEOF

# 5. Mount Google Drive if available for durable checkpoint mirroring
MIRROR_ARG=""
if colab drivemount --session "${SESSION}" 2>/dev/null; then
  echo "[$(date -Is)] Google Drive mounted! Enabling checkpoint mirror."
  MIRROR_ARG="--mirror-dir /content/drive/MyDrive/qsa-dfly2-runs/${SESSION}"
else
  echo "[$(date -Is)] Drive mount skipped; checkpoints saved to ${REMOTE_DIR} and fetched locally on completion."
fi

# 6. Run Phase 1 Smoke (BF16 full model Stage A extract -> Stage B train)
echo "[$(date -Is)] Launching train_dfly2.py on Colab..."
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

echo "[$(date -Is)] Training finished! Fetching artifacts locally..."
bash "${REPO_DIR}/colab/fetch_run.sh" "${SESSION}" "${REMOTE_DIR}" "${LOCAL_RUN_DIR}"
echo "[$(date -Is)] === Phase 1 Smoke Complete ==="
