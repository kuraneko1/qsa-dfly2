#!/usr/bin/env bash
# Phase 5 G4 Launcher (v2 doc-aligned pipeline + greedy_tau + v2 48K shortlist eval)
# Usage:
#   ./colab/launch_phase5_v2.sh --smoke --dry-run   # Print 20-step G4 smoke config
#   ./colab/launch_phase5_v2.sh --smoke             # Run 20-step G4 smoke check first
#   ./colab/launch_phase5_v2.sh --dry-run           # Print full Phase 5 config
#   ./colab/launch_phase5_v2.sh                     # Launch full Phase 5 run
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

SMOKE=0
DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke) SMOKE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

# ===================== Tunable Hyperparameters =====================
SESSION="${SESSION:-dfly2-p5}"
if [ "${SMOKE}" = "1" ]; then
  RUN_ID="${RUN_ID:-dfly2-p5-smoke}"
  STEPS="${STEPS:-20}"
  EVAL_EVERY="${EVAL_EVERY:-10}"
  SAVE_EVERY="${SAVE_EVERY:-20}"
  VAL_SAMPLES="${VAL_SAMPLES:-16}"
else
  RUN_ID="${RUN_ID:-dfly2-p5}"
  STEPS="${STEPS:-1500}"
  EVAL_EVERY="${EVAL_EVERY:-100}"
  SAVE_EVERY="${SAVE_EVERY:-250}"
  VAL_SAMPLES="${VAL_SAMPLES:-32}"
fi
RUN_EXEC_ID="${RUN_EXEC_ID:-${RUN_ID}-$(date +%Y%m%d-%H%M%S)}"

LR="${LR:-8e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
WARMUP_STEPS="${WARMUP_STEPS:-80}"
SEQ_LEN="${SEQ_LEN:-8192}"
SEQ_BUCKETS="${SEQ_BUCKETS:-1024,2048,4096,8192,16384}"
VAL_PCT="${VAL_PCT:-1.0}"
JA_NOTHINK_WEIGHT="${JA_NOTHINK_WEIGHT:-0.0}"
MAX_POS_OFFSET="${MAX_POS_OFFSET:-0}"
ANCHORS_PER_SEQ="${ANCHORS_PER_SEQ:-1024}"
ANCHOR_BATCH="${ANCHOR_BATCH:-128}"
TEACHER_BATCH="${TEACHER_BATCH:-2}"
CHUNK_BLOCKS="${CHUNK_BLOCKS:-64}"
LOSS_MODE="${LOSS_MODE:-topk}"
TOPK="${TOPK:-128}"
SEED="${SEED:-5001}"
DATA_MIX="${DATA_MIX:-v2}"
DPACE_TARGET="${DPACE_TARGET:-overlap}"
ARGMAX_CE_WEIGHT="${ARGMAX_CE_WEIGHT:-0.0}"
TEACHER_TEMP="${TEACHER_TEMP:-1.0}"
TEACHER_TOP_K="${TEACHER_TOP_K:-0}"
TEACHER_TOP_P="${TEACHER_TOP_P:-1.0}"
DOMAIN_LOSS_BALANCE="${DOMAIN_LOSS_BALANCE:-equal}"
SELECT_METRIC="${SELECT_METRIC:-sampling_tau}"
EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-1.0}"
EVAL_TOP_K="${EVAL_TOP_K:-20}"
EVAL_TOP_P="${EVAL_TOP_P:-0.95}"
EVAL_DRAFT_VOCAB="${EVAL_DRAFT_VOCAB:-configs/draft_vocab/draft_vocab_48k_v2.txt}"
FP8_TEACHER="${FP8_TEACHER:-1}"
FP8_TEACHER_GRANULARITY="${FP8_TEACHER_GRANULARITY:-per_row}"
FP8_DRAFTER="${FP8_DRAFTER:-1}"
REINIT_MTP_FUSION="${REINIT_MTP_FUSION:-0}"
USE_COMPILE="${USE_COMPILE:-1}"

# Warm start from Phase 4 best & Google Drive backup
WARM_START_GDRIVE="${WARM_START_GDRIVE:-gdrive:qsa-dfly2-archive/dfly2-p4/best.safetensors}"
GDRIVE_DEST="${GDRIVE_DEST:-gdrive:qsa-dfly2-archive/${RUN_ID}}"
HF_REPO="${HF_REPO:-}"
HF_PREFIX="${HF_PREFIX:-${RUN_ID}}"
# ===================================================================

REPO_DIR="$HOME/projects/qsa-dfly2"
REMOTE_DIR="/content/runs/${RUN_ID}"
LOCAL_RUN_DIR="${REPO_DIR}/runs/${RUN_ID}"
Z170_HOST="z170-desktop1729"
Z170_DIR="/mnt/data2/qsa27b/dfly2-runs/${RUN_ID}"
LOG="${LOCAL_RUN_DIR}/launch.log"

if [ "${DRY_RUN}" = "1" ]; then
  cat << SUMMARY
=== Phase 5 v2 G4 Dry-Run Config (smoke=${SMOKE}) ===
SESSION / RUN_ID  : ${SESSION} / ${RUN_EXEC_ID}
STEPS / EVAL      : ${STEPS} (eval_every=${EVAL_EVERY}, save_every=${SAVE_EVERY}, val_samples=${VAL_SAMPLES})
LR / WD / WARMUP  : ${LR} / ${WEIGHT_DECAY} / ${WARMUP_STEPS}
DATA_MIX          : ${DATA_MIX} (seq_len=${SEQ_LEN}, buckets=${SEQ_BUCKETS}, val_pct=${VAL_PCT}, ja_nothink=${JA_NOTHINK_WEIGHT})
LOSS_OPTS         : ${LOSS_MODE} (topk=${TOPK}), dpace_target=${DPACE_TARGET}, argmax_ce=${ARGMAX_CE_WEIGHT}, t_temp=${TEACHER_TEMP}, t_topk=${TEACHER_TOP_K}, t_topp=${TEACHER_TOP_P}, balance=${DOMAIN_LOSS_BALANCE}
SELECT / EVAL     : ${SELECT_METRIC} (T=${EVAL_TEMPERATURE}, top_k=${EVAL_TOP_K}, top_p=${EVAL_TOP_P}) / vocab=${EVAL_DRAFT_VOCAB:-NONE}
BATCHING          : teacher_batch=${TEACHER_BATCH}, ${ANCHORS_PER_SEQ} anchors/seq, anchor_batch=${ANCHOR_BATCH}, chunk_blocks=${CHUNK_BLOCKS}
FP8 / COMPILE     : teacher=${FP8_TEACHER} (${FP8_TEACHER_GRANULARITY}), drafter=${FP8_DRAFTER}, compile=${USE_COMPILE}, reinit_mtp=${REINIT_MTP_FUSION}
SEED / ROPE_MAX   : ${SEED} / ${MAX_POS_OFFSET}
WARM_START_GDRIVE : ${WARM_START_GDRIVE}
GDRIVE_DEST       : ${GDRIVE_DEST}
HF_MIRROR         : ${HF_REPO:-DISABLED} (prefix=${HF_PREFIX})
Z170_PULL_DIR     : ${Z170_HOST}:${Z170_DIR}
SUMMARY
  exit 0
fi

HF_TOKEN=""
if [ -f "$HOME/.cache/huggingface/token" ]; then
  HF_TOKEN="$(tr -d '\r\n' < "$HOME/.cache/huggingface/token")"
fi

mkdir -p "${LOCAL_RUN_DIR}"
if [ -f "${LOCAL_RUN_DIR}/train.log" ] || [ -f "${LOCAL_RUN_DIR}/metrics.jsonl" ] || [ -f "${LOCAL_RUN_DIR}/run_meta.json" ] || [ -f "${LOG}" ]; then
  _ARCH_DIR="${LOCAL_RUN_DIR}/prev-$(date +%Y%m%d-%H%M%S)"
  mkdir -p "${_ARCH_DIR}"
  mv -f "${LOCAL_RUN_DIR}/train.log" "${LOCAL_RUN_DIR}/metrics.jsonl" "${LOCAL_RUN_DIR}/run_meta.json" "${LOG}" "${_ARCH_DIR}/" 2>/dev/null || true
fi
rm -f "${LOCAL_RUN_DIR}/.winner_session" "${LOCAL_RUN_DIR}/active_session.txt"
exec >> "${LOG}" 2>&1

notify() {
  python3 "${REPO_DIR}/scripts/webpush.py" --event "$1" --title "$2" --body "$3" >/dev/null 2>&1 || true
}

notify "task_queued" "DFly2 ${RUN_ID} GPU確保キュー開始" "Phase 5 v2 (G4 3秒スタッガード) を開始しました"
_on_unexpected_err() {
  local rc=$?
  echo "[$(date -Is)] ERROR: launch_phase5_v2.sh exited unexpectedly (rc=${rc})"
  notify "train_error" "DFly2 ${RUN_ID} 異常終了" "ランチャーが終了コード ${rc} で停止しました。ログを確認してください。"
}
trap '_on_unexpected_err' ERR
echo "[$(date -Is)] === Starting Phase 5 v2 launcher (session=${SESSION}, steps=${STEPS}, lr=${LR}, smoke=${SMOKE}) ==="

# 1. Acquire >= 80GB GPU via Guarded 3s Staggered Parallel Attack (G4-only)
export COLAB_CLI_ASSIGN_RETRIES=0
export COLAB_CLI_RETRY_BACKOFF=0
REQ_TIMEOUT="${REQ_TIMEOUT:-25}"
STAGGER_SEC="${STAGGER_SEC:-3}"
ACQUIRED=""
BASE_SESSION="${SESSION}"
WINNER_FILE="${LOCAL_RUN_DIR}/.winner_session"

cleanup_extra_sessions() {
  local keep="$1"
  local active
  active="$(colab sessions 2>/dev/null | grep -oE "\[${BASE_SESSION}(-[a-z0-9]+)?\]" | tr -d '[]' || true)"
  for s in $active; do
    if [ "$s" != "$keep" ]; then
      echo "[$(date -Is)] [guard] Stopping extra session '$s' to prevent duplicate CCU burn..."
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
    SPECS=("G4:g4a" "G4:g4b" "G4:g4c")
    for ENTRY in "${SPECS[@]}"; do
      [ -s "${WINNER_FILE}" ] && break
      GPU_SPEC="${ENTRY%%:*}"
      TAG="${ENTRY##*:}"
      SNAME="${BASE_SESSION}-${TAG}"
      echo "[$(date -Is)] [Round ${ROUND}] Requesting Colab GPU: ${GPU_SPEC}..."
      (
        if timeout "${REQ_TIMEOUT}" colab new --session "${SNAME}" --gpu ${GPU_SPEC} < /dev/null; then
          if [ ! -s "${WINNER_FILE}" ]; then
            echo "${SNAME}:${GPU_SPEC}" > "${WINNER_FILE}"
          fi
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
      for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then ANY_ALIVE=1; break; fi
      done
      [ "$ANY_ALIVE" -eq 0 ] && break
      sleep 1
    done
    if [ -s "${WINNER_FILE}" ]; then
      WIN_LINE="$(cat "${WINNER_FILE}")"
      SESSION="${WIN_LINE%%:*}"
      ACQUIRED="${WIN_LINE#*:}"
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
      echo "${SESSION}" > "${LOCAL_RUN_DIR}/active_session.txt"
      notify "gpu_ready" "DFly2 ${RUN_ID} GPU確保完了" "${VRAM_OK} (${SESSION}) — コード転送＆セットアップを開始します"
      break
    else
      echo "[$(date -Is)] VRAM < 65GB, releasing and retrying..."
      colab stop -s "${SESSION}" || true
      cleanup_extra_sessions ""
      SESSION="${BASE_SESSION}"
      ACQUIRED=""
    fi
  fi
  sleep "${STAGGER_SEC}"
done

if [ -z "${ACQUIRED}" ]; then
  echo "[$(date -Is)] ERROR: Could not acquire >=80GB GPU."
  notify "train_error" "DFly2 ${RUN_ID}" "80GB以上のColab GPUを確保できませんでした"
  exit 1
fi

# 2. Upload code, draft vocab shortlist, and rclone.conf directly
echo "[$(date -Is)] Uploading code & configs to Colab..."
timeout 30 colab exec --session "${SESSION}" --timeout 20 -f /dev/stdin << PYEOF
import os
for d in ["/content/qsa-dfly2/src/qsa_dfly2", "/content/qsa-dfly2/scripts", "/content/qsa-dfly2/configs/draft_vocab", "/root/.config/rclone", "${REMOTE_DIR}", "/content/warmstart"]:
    os.makedirs(d, exist_ok=True)
PYEOF

colab upload -s "${SESSION}" "${REPO_DIR}/src/qsa_dfly2/__init__.py" /content/qsa-dfly2/src/qsa_dfly2/__init__.py
colab upload -s "${SESSION}" "${REPO_DIR}/src/qsa_dfly2/model.py" /content/qsa-dfly2/src/qsa_dfly2/model.py
colab upload -s "${SESSION}" "${REPO_DIR}/src/qsa_dfly2/fast_ops.py" /content/qsa-dfly2/src/qsa_dfly2/fast_ops.py
colab upload -s "${SESSION}" "${REPO_DIR}/src/qsa_dfly2/data_v2.py" /content/qsa-dfly2/src/qsa_dfly2/data_v2.py
colab upload -s "${SESSION}" "${REPO_DIR}/scripts/train_dfly2.py" /content/qsa-dfly2/scripts/train_dfly2.py
colab upload -s "${SESSION}" "${REPO_DIR}/scripts/train_dfly2_online.py" /content/qsa-dfly2/scripts/train_dfly2_online.py
colab upload -s "${SESSION}" "$HOME/.config/rclone/rclone.conf" /root/.config/rclone/rclone.conf
REMOTE_DRAFT_VOCAB=""
if [ -n "${EVAL_DRAFT_VOCAB}" ]; then
  _LOCAL_DV="${EVAL_DRAFT_VOCAB}"
  [ ! -f "${_LOCAL_DV}" ] && [ -f "${REPO_DIR}/${EVAL_DRAFT_VOCAB}" ] && _LOCAL_DV="${REPO_DIR}/${EVAL_DRAFT_VOCAB}"
  if [ ! -f "${_LOCAL_DV}" ]; then
    echo "ERROR: EVAL_DRAFT_VOCAB file not found: ${EVAL_DRAFT_VOCAB}"
    exit 1
  fi
  REMOTE_DRAFT_VOCAB="/content/qsa-dfly2/configs/draft_vocab/$(basename "${_LOCAL_DV}")"
  colab upload -s "${SESSION}" "${_LOCAL_DV}" "${REMOTE_DRAFT_VOCAB}"
fi

# 3. Install rclone + FLA, persist HF_TOKEN, pull Warm Start weights from Google Drive
echo "[$(date -Is)] Installing rclone + flash-linear-attention & pulling Warm Start weights..."
timeout 180 colab exec --session "${SESSION}" --timeout 160 -f /dev/stdin << PYEOF
import os, subprocess, pathlib, zipfile, shutil

tok = "${HF_TOKEN}"
if tok:
    tp = pathlib.Path.home() / ".cache" / "huggingface" / "token"
    tp.parent.mkdir(parents=True, exist_ok=True)
    tp.write_text(tok)
    os.environ["HF_TOKEN"] = tok

if shutil.which("rclone") is None:
    subprocess.run("curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rc.zip", shell=True, check=True)
    with zipfile.ZipFile("/tmp/rc.zip") as z:
        m = [n for n in z.namelist() if n.endswith("/rclone")][0]
        z.extract(m, "/tmp")
        shutil.move("/tmp/" + m, "/usr/local/bin/rclone")
    os.chmod("/usr/local/bin/rclone", 0o755)
    os.remove("/tmp/rc.zip")

subprocess.run("pip install -q flash-linear-attention", shell=True, check=True)
r_cc = subprocess.run("pip install -q --only-binary=:all: causal-conv1d", shell=True)
print("CAUSAL_CONV1D_WHEEL:", "OK" if r_cc.returncode == 0 else "SKIPPED (no prebuilt wheel for this PyTorch/CUDA)")
subprocess.run(["rclone", "copyto", "${WARM_START_GDRIVE}", "/content/warmstart/best.safetensors"], check=True)
print("WARM_START_OK:", round(os.path.getsize("/content/warmstart/best.safetensors") / 1e9, 2), "GB")
PYEOF

# 4. Launch Phase 5 v2 Stratified Online Distillation
echo "[$(date -Is)] Launching train_dfly2_online.py (${STEPS} steps, data_mix=${DATA_MIX})..."
timeout 40 colab exec --session "${SESSION}" --timeout 30 -f /dev/stdin << PYEOF
import os, subprocess, time
env = os.environ.copy()
env["PYTHONPATH"] = "/content/qsa-dfly2/src"
env["PYTHONUNBUFFERED"] = "1"
if "${HF_TOKEN}":
    env["HF_TOKEN"] = "${HF_TOKEN}"

cmd = [
    "python3", "scripts/train_dfly2_online.py",
    "--model-id", "higa2515/Qwen3.8-27B-QSA-BF16",
    "--out-dir", "${REMOTE_DIR}",
    "--run-id", "${RUN_EXEC_ID}",
    "--init-weights", "/content/warmstart/best.safetensors",
    "--seq-len", "${SEQ_LEN}",
    "--seq-buckets", "${SEQ_BUCKETS}",
    "--val-pct", "${VAL_PCT}",
    "--max-pos-offset", "${MAX_POS_OFFSET}",
    "--steps", "${STEPS}",
    "--anchors-per-seq", "${ANCHORS_PER_SEQ}",
    "--anchor-batch", "${ANCHOR_BATCH}", "--teacher-batch", "${TEACHER_BATCH}",
    "--chunk-blocks", "${CHUNK_BLOCKS}",
    "--loss-mode", "${LOSS_MODE}",
    "--topk", "${TOPK}",
    "--dpace-target", "${DPACE_TARGET}",
    "--argmax-ce-weight", "${ARGMAX_CE_WEIGHT}",
    "--teacher-temp", "${TEACHER_TEMP}",
    "--teacher-top-k", "${TEACHER_TOP_K}",
    "--teacher-top-p", "${TEACHER_TOP_P}",
    "--domain-loss-balance", "${DOMAIN_LOSS_BALANCE}",
    "--ja-nothink-weight", "${JA_NOTHINK_WEIGHT}",
    "--select-metric", "${SELECT_METRIC}",
    "--eval-temperature", "${EVAL_TEMPERATURE}",
    "--eval-top-k", "${EVAL_TOP_K}",
    "--eval-top-p", "${EVAL_TOP_P}",
    "--fp8-teacher-granularity", "${FP8_TEACHER_GRANULARITY}",
    "--lr", "${LR}",
    "--weight-decay", "${WEIGHT_DECAY}",
    "--warmup-steps", "${WARMUP_STEPS}",
    "--eval-every", "${EVAL_EVERY}",
    "--save-every", "${SAVE_EVERY}",
    "--val-samples", "${VAL_SAMPLES}",
    "--seed", "${SEED}", "--data-mix", "${DATA_MIX}",
    "--gdrive-dest", "${GDRIVE_DEST}",
]
if "${REMOTE_DRAFT_VOCAB}":
    cmd.extend(["--eval-draft-vocab", "${REMOTE_DRAFT_VOCAB}"])
if "${FP8_TEACHER}" == "1": cmd.append("--fp8-teacher")
if "${FP8_DRAFTER}" == "1": cmd.append("--fp8-drafter")
if "${REINIT_MTP_FUSION}" == "1": cmd.append("--reinit-mtp-fusion")
if "${USE_COMPILE}" == "1": cmd.append("--compile")
if "${HF_REPO}":
    cmd.extend(["--hf-repo", "${HF_REPO}", "--hf-prefix", "${HF_PREFIX}"])

logf = open("${REMOTE_DIR}/train.log", "wb")
proc = subprocess.Popen(cmd, cwd="/content/qsa-dfly2", env=env, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
logf.close()
time.sleep(10)
print("LAUNCHED_PID:", proc.pid, "ALIVE:", proc.poll() is None)
if os.path.exists("${REMOTE_DIR}/train.log"):
    print(open("${REMOTE_DIR}/train.log").read()[:800])
PYEOF

# 5. Switch WebUI to new session
WEBUI_TOKEN_FILE="$HOME/.config/qsa-dfly2/webui_token"
if [ -z "${WEBUI_TOKEN:-}" ]; then
  if [ -f "${WEBUI_TOKEN_FILE}" ]; then
    WEBUI_TOKEN="$(tr -d '\r\n' < "${WEBUI_TOKEN_FILE}")"
  else
    mkdir -p "$(dirname "${WEBUI_TOKEN_FILE}")"
    WEBUI_TOKEN="$(openssl rand -hex 12)"
    umask 077 && printf '%s\n' "${WEBUI_TOKEN}" > "${WEBUI_TOKEN_FILE}"
  fi
fi
pkill -f "[m]onitor_webui.py" || true
sleep 1
nohup python3 "${REPO_DIR}/scripts/monitor_webui.py" \
  --runs-root "${REPO_DIR}/runs" \
  --colab-session "${SESSION}" \
  --remote-dir "${REMOTE_DIR}" \
  --host 127.0.0.1 --port 8765 --token "${WEBUI_TOKEN}" \
  > /tmp/monitor_webui.log 2>&1 < /dev/null &
notify "gpu_ready" "DFly2 ${RUN_ID} 学習起動" "Phase 5 v2 (${STEPS} steps, ${SELECT_METRIC}評価) を開始しました"

# 6. Safe Watcher (verifies RUN_EXEC_ID + step >= STEPS + mandatory SHA256 BEFORE colab stop)
EXEC_FAILS=0
while true; do
  STATUS="$(timeout 35 colab exec --session "${SESSION}" --timeout 25 -f /dev/stdin << PYEOF 2>/dev/null || echo "EXEC_FAIL"
import os, json, subprocess
mpath = "${REMOTE_DIR}/metrics.jsonl"
expected_run = "${RUN_EXEC_ID}"
target_steps = int("${STEPS}")
done, last_step, last_phase = False, -1, ""
if os.path.exists(mpath):
    with open(mpath) as f:
        for line in f:
            try:
                d = json.loads(line)
                if d.get("run_id") != expected_run:
                    continue
                last_phase = d.get("phase", last_phase)
                if "step" in d: last_step = int(d["step"])
                if d.get("phase") == "done" and last_step >= target_steps:
                    done = True
            except Exception:
                pass
alive = subprocess.run(["pgrep", "-f", "train_dfly2_online.py"], capture_output=True).returncode == 0
print(f"ALIVE={int(alive)} DONE={int(done)} PHASE={last_phase} STEP={last_step}")
PYEOF
)"
  echo "[$(date -Is)] ${STATUS}"
  if [ "${STATUS}" = "EXEC_FAIL" ]; then
    EXEC_FAILS=$((EXEC_FAILS + 1))
    if [ "${EXEC_FAILS}" -eq 5 ]; then
      notify "train_error" "DFly2 ${RUN_ID} 監視通信エラー" "Colab監視が5回連続失敗しました (${SESSION})。状態を確認してください。"
    fi
    sleep 45
    continue
  fi
  EXEC_FAILS=0
  if echo "${STATUS}" | grep -q "ALIVE=0 DONE=0"; then
    echo "[$(date -Is)] ERROR: train_dfly2_online.py exited before DONE=1 (${STATUS})!"
    notify "train_error" "DFly2 ${RUN_ID} 学習プロセス異常停止" "完了前に終了しました (${STATUS})。Colab VMは保護のため生かしたままです。"
    exit 1
  fi
  if echo "${STATUS}" | grep -q "DONE=1"; then
    notify "train_done" "DFly2 ${RUN_ID} 学習完了・回収開始" "Z170 SATA へのモデル回収とSHA256検証を開始します"
    echo "[$(date -Is)] DONE! Pulling best.safetensors from Google Drive -> Z170 SATA & verifying SHA256 + run_id..."
    if ssh -o BatchMode=yes "${Z170_HOST}" bash -s -- "${Z170_DIR}" "${GDRIVE_DEST}" "${RUN_EXEC_ID}" "${STEPS}" << 'SSHEOF'
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
Z170_DIR="$1"
GDRIVE_DEST="$2"
RUN_EXEC_ID="$3"
STEPS="$4"
mkdir -p "${Z170_DIR}"
rclone copyto "${GDRIVE_DEST}/manifest.json" "${Z170_DIR}/manifest.json"
rclone copyto "${GDRIVE_DEST}/best.safetensors" "${Z170_DIR}/best.safetensors"
python3 - "${Z170_DIR}" "${RUN_EXEC_ID}" "${STEPS}" << 'PYEOF'
import hashlib, json, os, sys
z170_dir, run_exec_id, target_steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = json.load(open(os.path.join(z170_dir, "manifest.json"), encoding="utf-8"))
s = m.get("summary", {})
assert s.get("run_id") == run_exec_id, f"run_id mismatch: {s.get('run_id')} != {run_exec_id}"
assert int(s.get("completed_step", -1)) >= target_steps, f"incomplete step: {s.get('completed_step')}"
p = os.path.join(z170_dir, "best.safetensors")
sz = os.path.getsize(p)
assert sz > 2_000_000_000, f"too small: {sz}"
exp = [f["sha256"] for f in m.get("files", []) if f.get("path") == "best.safetensors"]
assert exp and len(exp[0]) == 64, f"missing mandatory sha256 in manifest.json: {exp}"
h = hashlib.sha256()
with open(p, "rb") as fp:
    for ch in iter(lambda: fp.read(8 * 1024 * 1024), b""):
        h.update(ch)
assert h.hexdigest() == exp[0], f"sha256 mismatch: {h.hexdigest()} != {exp[0]}"
print(f"Z170_VERIFIED_OK run_id={s.get('run_id')} step={s.get('completed_step')} best_tau={s.get('best_tau')} size={sz/1e9:.2f}GB")
PYEOF
SSHEOF
    then
      echo "[$(date -Is)] Z170 verification PASSED! Safely stopping Colab session ${SESSION}."
      colab stop -s "${SESSION}" || true
      notify "train_done" "DFly2 ${SESSION} 完了" "Google Drive & Z170保存・SHA256検証完了後にGPU停止しました"
      exit 0
    else
      echo "[$(date -Is)] ERROR: Z170 verification FAILED! Keeping Colab session ${SESSION} ALIVE!"
      notify "train_error" "DFly2 ${SESSION} 回収失敗" "検証に失敗したためColab VMを生かしたまま待機しています"
      exit 1
    fi
  fi
  sleep 45
done
