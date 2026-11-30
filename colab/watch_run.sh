#!/usr/bin/env bash
# Reusable bulletproof Colab watcher + Z170 SATA pull & mandatory SHA256 verifier.
# Usage:
#   ./colab/watch_run.sh <SESSION> <RUN_ID> <RUN_EXEC_ID> <STEPS> [GDRIVE_DEST] [Z170_DIR]
#   ./colab/watch_run.sh --verify-only <RUN_EXEC_ID> <STEPS> <Z170_DIR>
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

REPO_DIR="$HOME/projects/qsa-dfly2"
Z170_HOST="${Z170_HOST:-z170-desktop1729}"

verify_on_z170() {
  local z170_dir="$1"
  local gdrive_dest="$2"
  local run_exec_id="$3"
  local steps="$4"
  local do_pull="$5"
  ssh -o BatchMode=yes "${Z170_HOST}" bash -s -- "${z170_dir}" "${gdrive_dest}" "${run_exec_id}" "${steps}" "${do_pull}" << 'SSHEOF'
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
Z170_DIR="$1"
GDRIVE_DEST="$2"
RUN_EXEC_ID="$3"
STEPS="$4"
DO_PULL="$5"
mkdir -p "${Z170_DIR}"
if [ "${DO_PULL}" = "1" ]; then
  rclone copyto "${GDRIVE_DEST}/manifest.json" "${Z170_DIR}/manifest.json"
  rclone copyto "${GDRIVE_DEST}/best.safetensors" "${Z170_DIR}/best.safetensors"
fi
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
}

if [ "${1:-}" = "--verify-only" ]; then
  verify_on_z170 "$4" "NONE" "$2" "$3" "0"
  exit 0
fi

SESSION="$1"
RUN_ID="$2"
RUN_EXEC_ID="$3"
STEPS="$4"
GDRIVE_DEST="${5:-gdrive:qsa-dfly2-archive/${RUN_ID}}"
Z170_DIR="${6:-/mnt/data2/qsa27b/dfly2-runs/${RUN_ID}}"
REMOTE_DIR="/content/runs/${RUN_ID}"

notify() {
  python3 "${REPO_DIR}/scripts/webpush.py" --event "$1" --title "$2" --body "$3" >/dev/null 2>&1 || true
}

echo "[$(date -Is)] === watch_run.sh attached: session=${SESSION} run_id=${RUN_EXEC_ID} steps=${STEPS} ==="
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
    [ "${EXEC_FAILS}" -eq 5 ] && notify "train_error" "DFly2 ${RUN_ID} 監視通信エラー" "Colab監視が5回連続失敗しました (${SESSION})"
    sleep 45
    continue
  fi
  EXEC_FAILS=0
  if echo "${STATUS}" | grep -q "ALIVE=0 DONE=0"; then
    notify "train_error" "DFly2 ${RUN_ID} 学習プロセス異常停止" "完了前に終了しました (${STATUS})。Colab VMは保護のため生かしたままです。"
    exit 1
  fi
  if echo "${STATUS}" | grep -q "DONE=1"; then
    notify "train_done" "DFly2 ${RUN_ID} 学習完了・回収開始" "Z170 SATA へのモデル回収とSHA256検証を開始します"
    if verify_on_z170 "${Z170_DIR}" "${GDRIVE_DEST}" "${RUN_EXEC_ID}" "${STEPS}" "1"; then
      colab stop -s "${SESSION}" || true
      notify "train_done" "DFly2 ${SESSION} 完了" "Google Drive & Z170保存・SHA256検証完了後にGPU停止しました"
      exit 0
    else
      notify "train_error" "DFly2 ${SESSION} 回収失敗" "検証に失敗したためColab VMを生かしたまま待機しています"
      exit 1
    fi
  fi
  sleep 45
done
