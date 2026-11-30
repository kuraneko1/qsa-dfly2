#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
SESSION="${SESSION:-dfly2-p2a}"
REPO_DIR="$HOME/projects/qsa-dfly2"
LOCAL_RUN_DIR="${REPO_DIR}/runs/${SESSION}"
REMOTE_DIR="/content/runs/${SESSION}"
HF_MIRROR_REPO="${HF_MIRROR_REPO:-higa2515/qsa-dfly2-checkpoints}"
Z170_HOST="z170-desktop1729"
Z170_DIR="/mnt/data2/qsa27b/dfly2-runs/${SESSION}"
LOG="${LOCAL_RUN_DIR}/watcher.log"

notify() {
  python3 "${REPO_DIR}/scripts/webpush.py" --event "$1" --title "$2" --body "$3" >/dev/null 2>&1 || true
}

echo "[$(date -Is)] Watcher started for ${SESSION}" >> "${LOG}"
CONSEC_FAIL=0
while true; do
  STATUS="$(timeout 40 colab exec --session "${SESSION}" --timeout 30 -f /dev/stdin << PYEOF 2>/dev/null || echo "EXEC_FAIL"
import os, json, subprocess
mpath = "${REMOTE_DIR}/metrics.jsonl"
done = False
last_step = -1
last_phase = ""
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
pids = subprocess.check_output(["bash", "-lc", "pgrep -f train_dfly2.py || true"]).decode().strip()
if done:
    print(f"DONE step={last_step}")
elif pids:
    print(f"ALIVE phase={last_phase} step={last_step}")
else:
    print(f"DEAD phase={last_phase} step={last_step}")
PYEOF
)"
  LINE="$(echo "${STATUS}" | grep -E '^(DONE|ALIVE|DEAD|EXEC_FAIL)' | tail -n 1 || echo "EXEC_FAIL")"
  echo "[$(date -Is)] ${LINE}" >> "${LOG}"

  if echo "${LINE}" | grep -q "^DONE"; then
    ssh -o BatchMode=yes "${Z170_HOST}" "mkdir -p '${Z170_DIR}'" || true
    for fname in manifest.json config.json metrics.jsonl run_meta.json train.log; do
      colab download --session "${SESSION}" "${REMOTE_DIR}/${fname}" "${LOCAL_RUN_DIR}/${fname}" 2>/dev/null || true
      [ -f "${LOCAL_RUN_DIR}/${fname}" ] && scp -q "${LOCAL_RUN_DIR}/${fname}" "${Z170_HOST}:${Z170_DIR}/${fname}" || true
    done
    ssh -o BatchMode=yes "${Z170_HOST}" "python3 -c '
import urllib.request, os
tok = open(os.path.expanduser(\"~/.cache/huggingface/token\")).read().strip()
url = \"https://huggingface.co/${HF_MIRROR_REPO}/resolve/main/${SESSION}/best.safetensors\"
req = urllib.request.Request(url, headers={\"Authorization\": f\"Bearer {tok}\"})
out = \"${Z170_DIR}/best.safetensors\"
with urllib.request.urlopen(req) as r, open(out, \"wb\") as f:
    while True:
        b = r.read(4*1024*1024)
        if not b: break
        f.write(b)
print(\"Z170 pulled\", out, os.path.getsize(out))
'" >> "${LOG}" 2>&1 || true
    if [ "${AUTO_STOP:-0}" = "1" ]; then
      colab stop --session "${SESSION}" >> "${LOG}" 2>&1 || true
      MSG_END="Colab自動停止完了。"
    else
      MSG_END="Colab G4は継続学習用に維持中（45s Keepalive継続）。"
    fi
    BEST_TAU="$(grep '"phase": "done"' "${LOCAL_RUN_DIR}/metrics.jsonl" | tail -n 1 | python3 -c 'import sys,json; print(json.load(sys.stdin).get("best_tau","-"))' 2>/dev/null || echo "-")"
    notify "train_done" "Colab WebUI" "Phase 2a 完了 (best_tau=${BEST_TAU})。Private HF＆Z170保存済み。${MSG_END}"
    if [ "${AUTO_STOP:-0}" = "1" ]; then
      exit 0
    fi
    while [ ! -f "${LOCAL_RUN_DIR}/STOP" ]; do
      sleep 45
      timeout 30 colab exec --session "${SESSION}" --timeout 20 -f /dev/stdin << 'KEOF' >/dev/null 2>&1 || break
print("keepalive_idle")
KEOF
    done
    exit 0
  elif echo "${LINE}" | grep -q "^ALIVE"; then
    CONSEC_FAIL=0
  elif echo "${LINE}" | grep -q "^DEAD"; then
    notify "train_error" "Colab WebUI" "Phase 2a (${SESSION}) が異常終了しました (${LINE})。"
    colab stop --session "${SESSION}" >> "${LOG}" 2>&1 || true
    exit 1
  else
    CONSEC_FAIL=$((CONSEC_FAIL + 1))
    if [ "${CONSEC_FAIL}" -ge 4 ]; then
      if ! colab sessions 2>/dev/null | grep -q "${SESSION}"; then
        notify "train_error" "Colab WebUI" "Phase 2a (${SESSION}) のセッションが切断されました。"
        exit 1
      fi
      CONSEC_FAIL=0
    fi
  fi
  sleep 45
done
