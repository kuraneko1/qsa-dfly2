#!/usr/bin/env bash
# Fetch trained DFly2 artifacts from Colab and offload large weights directly to Z170 SATA (/mnt/data2).
# Keeps only lightweight logs/metrics/manifest on Ubuntu PC so Ubuntu SSD never fills up.
#
# Usage:
#   bash colab/fetch_run.sh <session> [remote_dir] [local_meta_dir] [z170_host] [z170_root]
set -euo pipefail

SESSION="${1:-dfly2-smoke}"
REMOTE_DIR="${2:-/content/runs/smoke}"
LOCAL_DIR="${3:-$HOME/projects/qsa-dfly2/runs/${SESSION}}"
Z170_HOST="${4:-z170-desktop1729}"
Z170_ROOT="${5:-/mnt/data2/qsa27b/dfly2-runs}"
Z170_DIR="${Z170_ROOT}/${SESSION}"
STAGE_DIR="/tmp/dfly2-stage-${SESSION}"

mkdir -p "${LOCAL_DIR}" "${STAGE_DIR}"
trap 'rm -rf "${STAGE_DIR}"' EXIT

echo "[fetch] Ensuring destination on Z170 SATA: ${Z170_HOST}:${Z170_DIR}"
ssh -o BatchMode=yes "${Z170_HOST}" "mkdir -p '${Z170_DIR}/checkpoints'"

# 1. Fetch lightweight metadata/logs to Ubuntu PC (for WebUI) and mirror to Z170
for fname in manifest.json config.json metrics.jsonl run_meta.json train.log; do
  if colab download --session "${SESSION}" "${REMOTE_DIR}/${fname}" "${LOCAL_DIR}/${fname}" 2>/dev/null; then
    echo "[fetch] Meta downloaded: ${fname}"
    scp -q "${LOCAL_DIR}/${fname}" "${Z170_HOST}:${Z170_DIR}/${fname}"
  fi
done

# 2. Fetch large weight files ONE BY ONE -> scp to Z170 SATA -> remove local temp immediately
for rel in best.safetensors final.safetensors best.pt final.pt checkpoints/resume_state.pt; do
  base="$(basename "${rel}")"
  stage_file="${STAGE_DIR}/${base}"
  if colab download --session "${SESSION}" "${REMOTE_DIR}/${rel}" "${stage_file}" 2>/dev/null; then
    echo "[fetch] Streaming ${rel} ($(du -h "${stage_file}" | cut -f1)) -> ${Z170_HOST}:${Z170_DIR}/${rel}"
    scp -q "${stage_file}" "${Z170_HOST}:${Z170_DIR}/${rel}"
    rm -f "${stage_file}"
  fi
done

# 3. Verify SHA256 directly on Z170 SATA against manifest.json
if [ -f "${LOCAL_DIR}/manifest.json" ]; then
  echo "[fetch] Verifying SHA256 on ${Z170_HOST}:${Z170_DIR}..."
  ssh -o BatchMode=yes "${Z170_HOST}" "python3 - '${Z170_DIR}'" << 'EOF'
import hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1])
mp = root / "manifest.json"
if not mp.exists():
    print("No manifest.json on Z170")
    sys.exit(0)
manifest = json.loads(mp.read_text())
ok, skipped = 0, 0
for entry in manifest.get("files", []):
    p = root / entry["path"]
    if not p.exists():
        skipped += 1
        continue
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    got = h.hexdigest()
    assert got == entry["sha256"], f"SHA256 mismatch for {entry['path']}: {got} != {entry['sha256']}"
    print(f"  OK  {entry['path']} ({entry['bytes']} bytes)")
    ok += 1
print(f"[fetch] Z170 SATA verified {ok} files (skipped: {skipped}). Summary: {manifest.get('summary')}")
EOF
fi
