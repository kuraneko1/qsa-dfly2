#!/usr/bin/env bash
# Phase 1 Colab runner helper (A100 / H100 single-GPU)
# Usage:
#   SESSION=dfly2-smoke GPU=A100 bash colab/run_phase1_smoke.sh
set -euo pipefail

SESSION="${SESSION:-dfly2-smoke}"
GPU="${GPU:-A100}"

echo "[1/3] Creating Colab session '${SESSION}' (GPU=${GPU}, high-mem)..."
colab new --session "${SESSION}" --gpu "${GPU}" --high-mem

echo "[2/3] Browser WebUI URL for this Colab session:"
colab url --session "${SESSION}" || true

echo "[3/3] Checking GPU inside Colab:"
colab exec --session "${SESSION}" -- "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

echo ""
echo "To watch real-time training graphs locally in your browser:"
echo "  python3 scripts/monitor_webui.py --colab-session ${SESSION} --remote-metrics /content/runs/smoke/metrics.jsonl --port 8765"
