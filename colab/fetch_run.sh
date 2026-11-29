#!/usr/bin/env bash
# Fetch trained DFly2 weights, checkpoints, metrics, and manifest from a Colab session
# Usage:
#   bash colab/fetch_run.sh dfly2-smoke /content/runs/smoke ~/colab-runs/qsa-dfly2-smoke
set -euo pipefail

SESSION="${1:-dfly2-smoke}"
REMOTE_DIR="${2:-/content/runs/smoke}"
LOCAL_DIR="${3:-$HOME/colab-runs/qsa-dfly2-smoke}"

mkdir -p "${LOCAL_DIR}"

for fname in manifest.json config.json metrics.jsonl best.safetensors final.safetensors best.pt final.pt; do
  if colab download --session "${SESSION}" "${REMOTE_DIR}/${fname}" "${LOCAL_DIR}/${fname}" 2>/dev/null; then
    echo "Downloaded: ${fname}"
  fi
done

if [ -f "${LOCAL_DIR}/manifest.json" ]; then
  echo "Verifying SHA256 against manifest.json..."
  python3 - "${LOCAL_DIR}" << 'EOF'
import hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
ok, missing = 0, 0
for entry in manifest.get("files", []):
    p = root / entry["path"]
    if not p.exists():
        missing += 1
        continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    assert h == entry["sha256"], f"SHA256 mismatch for {entry['path']}: {h} != {entry['sha256']}"
    print(f"  OK  {entry['path']} ({entry['bytes']} bytes)")
    ok += 1
print(f"Verified {ok} files (skipped/not-fetched: {missing}). Summary: {manifest.get('summary')}")
EOF
fi
