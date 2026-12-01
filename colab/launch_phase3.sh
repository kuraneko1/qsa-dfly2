#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

SESSION="dfly2-p3"
REPO_DIR="$HOME/projects/qsa-dfly2"
REMOTE_DIR="/content/runs/dfly2-p3"
LOCAL_RUN_DIR="${REPO_DIR}/runs/${SESSION}"
HF_REPO="higa2515/qsa-dfly2-checkpoints"
HF_PREFIX="dfly2-p3"
HF_TOKEN="$(cat "$HOME/.cache/huggingface/token" | tr -d '\r\n')"
Z170_HOST="z170-desktop1729"
Z170_DIR="/mnt/data2/qsa27b/dfly2-runs/dfly2-p3"
LOG="${LOCAL_RUN_DIR}/launch.log"

mkdir -p "${LOCAL_RUN_DIR}"
exec >> "${LOG}" 2>&1

notify() {
  python3 "${REPO_DIR}/scripts/webpush.py" --event "$1" --title "$2" --body "$3" >/dev/null 2>&1 || true
}

echo "[$(date -Is)] === Starting Phase 3 v2 launcher (session=${SESSION}) ==="

# 1. Acquire >= 80GB GPU (G4 -> H100 -> A100 --high-mem)
ACQUIRED=""
for ROUND in $(seq 1 30); do
  for GPU_SPEC in "G4" "H100" "A100 --high-mem"; do
    if colab sessions 2>/dev/null | grep -q "${SESSION}"; then
      ACQUIRED="existing"
      break
    fi
    echo "[$(date -Is)] [Round ${ROUND}] Requesting Colab GPU: ${GPU_SPEC}..."
    if timeout 35 colab new --session "${SESSION}" --gpu ${GPU_SPEC} < /dev/null; then
      ACQUIRED="${GPU_SPEC}"
      break
    fi
  done
  if [ -n "${ACQUIRED}" ]; then
    # Verify VRAM >= 65GB
    VRAM_OK="$(timeout 35 colab exec --session "${SESSION}" --timeout 25 -f /dev/stdin << 'PYEOF' 2>/dev/null || echo "FAIL"
import torch
gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
name = torch.cuda.get_device_properties(0).name
print(f"GPU={name} VRAM={gb:.1f}GB OK={int(gb >= 65.0)}")
PYEOF
)"
    echo "[$(date -Is)] GPU check: ${VRAM_OK}"
    if echo "${VRAM_OK}" | grep -q "OK=1"; then
      break
    else
      echo "[$(date -Is)] VRAM < 65GB, releasing and retrying..."
      colab stop -s "${SESSION}" || true
      ACQUIRED=""
    fi
  fi
  sleep 15
done

if [ -z "${ACQUIRED}" ]; then
  echo "[$(date -Is)] ERROR: Could not acquire >=80GB GPU after 30 rounds."
  notify "train_error" "DFly2 Phase 3" "80GB以上のColab GPUを確保できませんでした"
  exit 1
fi

# 2. Bootstrap Colab VM: HF token, repo, flash-linear-attention, Warm Start weights
echo "[$(date -Is)] Bootstrapping Colab VM (${ACQUIRED})..."
timeout 240 colab exec --session "${SESSION}" --timeout 220 -f /dev/stdin << PYEOF
import os, subprocess, pathlib

# Persist HF token securely on Colab VM
tok = "${HF_TOKEN}"
tok_p = pathlib.Path.home() / ".cache" / "huggingface" / "token"
tok_p.parent.mkdir(parents=True, exist_ok=True)
tok_p.write_text(tok)
os.environ["HF_TOKEN"] = tok

# Clone / update qsa-dfly2
if not os.path.exists("/content/qsa-dfly2/.git"):
    subprocess.run("rm -rf /content/qsa-dfly2 && git clone https://github.com/kuraneko1/qsa-dfly2.git /content/qsa-dfly2", shell=True, check=True)
else:
    subprocess.run("cd /content/qsa-dfly2 && git pull --ff-only origin main", shell=True, check=True)

# Install flash-linear-attention (pure Triton, ~15s)
subprocess.run("pip install -q flash-linear-attention", shell=True, check=True)

# Pull dfly2-p2b/best.safetensors for Warm Start
os.makedirs("/content/runs/dfly2-p2b", exist_ok=True)
os.makedirs("${REMOTE_DIR}", exist_ok=True)
from huggingface_hub import hf_hub_download
ws = hf_hub_download("${HF_REPO}", "dfly2-p2b/best.safetensors", token=tok, local_dir="/content/runs")
print("WARM_START_READY:", ws, round(os.path.getsize(ws)/1e9, 2), "GB")
PYEOF

# 3. Launch Phase 3 v2 Stratified Online Distillation (completely detached)
echo "[$(date -Is)] Launching train_dfly2_online.py v2..."
timeout 40 colab exec --session "${SESSION}" --timeout 30 -f /dev/stdin << PYEOF
import os, subprocess, time
env = os.environ.copy()
env["PYTHONPATH"] = "/content/qsa-dfly2/src"
env["PYTHONUNBUFFERED"] = "1"
env["HF_TOKEN"] = "${HF_TOKEN}"

logf = open("${REMOTE_DIR}/train.log", "wb")
proc = subprocess.Popen(
    [
        "python3", "scripts/train_dfly2_online.py",
        "--model-id", "higa2515/Qwen3.8-27B-QSA-BF16",
        "--out-dir", "${REMOTE_DIR}",
        "--init-weights", "/content/runs/dfly2-p2b/best.safetensors",
        "--seq-len", "8192",
        "--max-pos-offset", "262144",
        "--steps", "650",
        "--anchors-per-seq", "512",
        "--anchor-batch", "128",
        "--chunk-blocks", "64",
        "--loss-mode", "topk",
        "--topk", "128",
        "--lr", "1.2e-4",
        "--warmup-steps", "50",
        "--eval-every", "50",
        "--save-every", "150",
        "--val-samples", "12",
        "--data-mix", "onpolicy",  # Phase 3 reproduction (trainer default is now v2)
        "--fp8-teacher",
        "--fp8-drafter",
        "--compile",
        "--hf-repo", "${HF_REPO}",
        "--hf-prefix", "${HF_PREFIX}",
    ],
    cwd="/content/qsa-dfly2",
    env=env,
    stdin=subprocess.DEVNULL,
    stdout=logf,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    close_fds=True,
)
logf.close()
time.sleep(8)
print("LAUNCHED_PID:", proc.pid, "ALIVE:", proc.poll() is None)
if os.path.exists("${REMOTE_DIR}/train.log"):
    print(open("${REMOTE_DIR}/train.log").read()[-600:])
PYEOF

# 4. Point WebUI to dfly2-p3 (keep same Cloudflare tunnel URL on port 8765!)
pkill -f "[m]onitor_webui.py" || true
sleep 1
nohup python3 "${REPO_DIR}/scripts/monitor_webui.py" \
  --runs-root "${REPO_DIR}/runs" \
  --colab-session "${SESSION}" \
  --remote-dir "${REMOTE_DIR}" \
  --host 127.0.0.1 --port 8765 --token "${WEBUI_TOKEN:-$(tr -d '\r\n' < "$HOME/.config/qsa-dfly2/webui_token")}" \
  > /tmp/monitor_webui.log 2>&1 < /dev/null &
echo "[$(date -Is)] WebUI restarted for session=${SESSION} (with domain switcher pills)"
notify "train_start" "DFly2 Phase 3 v2 開始" "4ドメイン均等オンライン学習 (650 steps / ~20M tok) 開始しました"

# 5. Bulletproof Safe Watcher (NEVER stops Colab until Z170 SATA has verified best.safetensors > 2GB + SHA256!)
while true; do
  STATUS="$(timeout 35 colab exec --session "${SESSION}" --timeout 25 -f /dev/stdin << 'PYEOF' 2>/dev/null || echo "EXEC_FAIL"
import os, json, subprocess
mpath = "/content/runs/dfly2-p3/metrics.jsonl"
done, last_step, last_phase = False, -1, ""
if os.path.exists(mpath):
    with open(mpath) as f:
        for line in f:
            try:
                d = json.loads(line)
                last_phase = d.get("phase", last_phase)
                if "step" in d: last_step = d["step"]
                if d.get("phase") == "done": done = True
            except Exception:
                pass
alive = subprocess.run(["pgrep", "-f", "train_dfly2_online.py"], capture_output=True).returncode == 0
print(f"ALIVE={int(alive)} DONE={int(done)} PHASE={last_phase} STEP={last_step}")
PYEOF
)"
  echo "[$(date -Is)] ${STATUS}"
  if echo "${STATUS}" | grep -q "DONE=1"; then
    echo "[$(date -Is)] DONE! Downloading & verifying best.safetensors on Z170 SATA BEFORE stopping Colab..."
    VERIFY_OK=0
    if ssh -o BatchMode=yes "${Z170_HOST}" "set -euo pipefail
      mkdir -p '${Z170_DIR}'
      TOK=\$(cat ~/.cache/huggingface/token | tr -d '\r\n')
      curl -fL -H \"Authorization: Bearer \${TOK}\" 'https://huggingface.co/${HF_REPO}/resolve/main/${HF_PREFIX}/manifest.json' -o '${Z170_DIR}/manifest.json'
      curl -fL -H \"Authorization: Bearer \${TOK}\" 'https://huggingface.co/${HF_REPO}/resolve/main/${HF_PREFIX}/best.safetensors' -o '${Z170_DIR}/best.safetensors'
      python3 -c \"
import json, hashlib, os
m = json.load(open('${Z170_DIR}/manifest.json'))
p = '${Z170_DIR}/best.safetensors'
sz = os.path.getsize(p)
assert sz > 2_000_000_000, f'too small: {sz}'
exp = [f['sha256'] for f in m.get('files', []) if f['path'] == 'best.safetensors']
if exp:
    h = hashlib.sha256()
    with open(p, 'rb') as fp:
        for ch in iter(lambda: fp.read(8*1024*1024), b''): h.update(ch)
    assert h.hexdigest() == exp[0], f'sha256 mismatch: {h.hexdigest()} != {exp[0]}'
print(f'Z170_VERIFIED_OK size={sz/1e9:.2f}GB')
\""; then
      VERIFY_OK=1
    fi
    if [ "${VERIFY_OK}" -eq 1 ]; then
      echo "[$(date -Is)] Z170 verification PASSED! Safely stopping Colab session ${SESSION}."
      colab stop -s "${SESSION}" || true
      notify "train_done" "DFly2 Phase 3 v2 完了" "Z170 SATA保存・SHA256検証完了後にGPU停止しました"
      exit 0
    else
      echo "[$(date -Is)] ERROR: Z170 download/verification FAILED! Keeping Colab session ${SESSION} ALIVE for manual recovery!"
      notify "train_error" "DFly2 Phase 3 回収失敗" "Z170保存に失敗したためColab VMを生かしたまま待機しています"
      exit 1
    fi
  fi
  sleep 45
done
