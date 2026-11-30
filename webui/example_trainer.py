#!/usr/bin/env python3
"""Minimal example showing how any training script feeds monitor_webui.py."""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path


def append_jsonl(path: Path, rec: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    run_dir = Path("runs/demo-run")
    run_dir.mkdir(parents=True, exist_ok=True)

    meta_path = run_dir / "run_meta.json"
    metrics_path = run_dir / "metrics.jsonl"
    log_path = run_dir / "train.log"
    stop_flag = run_dir / "STOP"

    total_steps = 200
    meta_path.write_text(
        json.dumps(
            {
                "title": "Demo Training Run",
                "steps": total_steps,
                "lr": 8e-5,
                "pid": os.getpid(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    t0 = time.time()
    rng = random.Random(42)

    for step in range(1, total_steps + 1):
        if stop_flag.exists():
            append_jsonl(metrics_path, {"phase": "stopped", "step": step - 1, "total_steps": total_steps})
            break

        # Replace with your actual training step
        time.sleep(0.2)
        loss = 0.85 * math.exp(-step / 80.0) + 0.12 + rng.uniform(-0.015, 0.015)
        tau = 1.65 + 1.15 * (1.0 - math.exp(-step / 70.0)) + rng.uniform(-0.03, 0.03)
        slots = [round(max(0.05, min(0.98, (tau - 1.0) * (0.42 - 0.07 * i))), 3) for i in range(5)]

        rec = {
            "phase": "train",
            "step": step,
            "total_steps": total_steps,
            "loss": round(loss, 4),
            "mean_tau": round(tau, 4),
            "slot_acc": slots,
            "domain_tau": {
                "math": round(tau + 0.12, 3),
                "code": round(tau + 0.24, 3),
                "en": round(tau - 0.08, 3),
                "ja": round(tau - 0.14, 3),
            },
            "lr": 8e-5,
            "tok_per_sec": round(1850 + rng.uniform(-60, 60), 1),
            "vram_gb": 58.4,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        append_jsonl(metrics_path, rec)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"[step {step:04d}/{total_steps}] loss={rec['loss']:.4f} tau={rec['mean_tau']:.3f}\n")

        if step % 25 == 0:
            append_jsonl(
                metrics_path,
                {
                    "phase": "eval",
                    "step": step,
                    "total_steps": total_steps,
                    "mean_tau": round(tau + 0.05, 4),
                    "domain_tau": rec["domain_tau"],
                    "elapsed_sec": round(time.time() - t0, 2),
                },
            )
    else:
        append_jsonl(metrics_path, {"phase": "done", "step": total_steps, "total_steps": total_steps})


if __name__ == "__main__":
    main()
