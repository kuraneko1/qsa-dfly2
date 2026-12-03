#!/usr/bin/env python3
"""Modal RTX PRO 6000 (96GB Blackwell) runner for Phase 5 DFly2 online distillation.

Aligned with real deployment sampling (Thinking ON, temperature=1.0, top_k=20, top_p=0.95)
and persistent Modal Volume caching for HuggingFace weights, TorchInductor/Triton compile
artifacts, and training checkpoints/logs.

Usage:
  # Local zero-cost dry-run config & credit estimate check:
  /home/ryu/.local/share/uv/tools/modal/bin/python3 scripts/modal_train_phase5.py --smoke --dry-run
  modal run scripts/modal_train_phase5.py --smoke --dry-run

  # 20-step RTX PRO 6000 smoke verification (45m hard timeout, ~35m wall cap):
  modal run scripts/modal_train_phase5.py --smoke

  # Full 1500-step Phase 5 run (6h hard timeout, ~5.5h wall cap):
  modal run scripts/modal_train_phase5.py
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "qsa-dfly2-phase5"
VOLUME_NAME = "dfly2-phase5"
RTX_PRO_6000_GPU_USD_PER_HR = 3.03
CONTAINER_OVERHEAD_USD_PER_HR = 0.45  # 4 vCPU + 32 GiB RAM
EST_TOTAL_USD_PER_HR = RTX_PRO_6000_GPU_USD_PER_HR + CONTAINER_OVERHEAD_USD_PER_HR

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
_LOCAL_SECRET_KEYS: list[str] = []


def _build_runtime_secrets() -> list[modal.Secret]:
    env_dict: dict[str, str] = {}
    hf_tok = os.environ.get("HF_TOKEN", "").strip()
    if not hf_tok:
        tok_file = Path.home() / ".cache" / "huggingface" / "token"
        if tok_file.is_file():
            hf_tok = tok_file.read_text(encoding="utf-8").strip()
    if hf_tok:
        env_dict["HF_TOKEN"] = hf_tok

    rc_file = Path.home() / ".config" / "rclone" / "rclone.conf"
    if rc_file.is_file():
        env_dict["RCLONE_CONF_B64"] = base64.b64encode(rc_file.read_bytes()).decode("ascii")

    _LOCAL_SECRET_KEYS.clear()
    _LOCAL_SECRET_KEYS.extend(sorted(env_dict.keys()))
    return [modal.Secret.from_dict(env_dict)] if env_dict else []


RUNTIME_SECRETS = _build_runtime_secrets()

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "curl", "unzip")
    .run_commands(
        "curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rc.zip && "
        "unzip -q /tmp/rc.zip -d /tmp/rc && "
        "mv /tmp/rc/rclone-*-linux-amd64/rclone /usr/local/bin/rclone && "
        "chmod 0755 /usr/local/bin/rclone && rm -rf /tmp/rc /tmp/rc.zip"
    )
    .pip_install("torch", "torchao", index_url="https://download.pytorch.org/whl/cu128")
    .run_commands(
        "python3 -c 'import torch, torchao; "
        "print(f\"torch=={torch.__version__}\\ntorchao=={torchao.__version__}\")' "
        "> /tmp/torch-constraints.txt && "
        "pip install --no-cache-dir -c /tmp/torch-constraints.txt "
        "--extra-index-url https://download.pytorch.org/whl/cu128 "
        "'accelerate>=1.0' 'transformers>=5.0' datasets safetensors huggingface_hub "
        "flash-linear-attention pyyaml einops pyarrow hf_transfer"
    )
    .run_commands(
        "set -e; "
        "WHL_URL=$(python3 -c '"
        "import json, re, subprocess, sys, torch; "
        "tv = \".\".join(torch.__version__.split(\"+\")[0].split(\".\")[:2]); "
        "abi = f\"cp{sys.version_info.major}{sys.version_info.minor}\"; "
        "pat = re.compile(rf\"causal_conv1d-([0-9.]+(?:\\.post[0-9]+)?)\\+cu\\.12\\.8\\.torch\\.{re.escape(tv)}-{abi}-{abi}-.*x86_64\\.whl$\"); "
        "raw = subprocess.check_output([\"curl\", \"-fsSL\", \"--retry\", \"3\", \"-H\", \"Accept: application/vnd.pypi.simple.v1+json\", \"https://wheels.astral.sh/simple/cu128/causal-conv1d/\"], text=True); "
        "files = json.loads(raw).get(\"files\", []); "
        "cands = sorted(([int(x) for x in re.findall(r\"[0-9]+\", m.group(1))], f[\"url\"], f[\"filename\"]) for f in files if not f.get(\"yanked\", False) for m in [pat.search(f.get(\"filename\", \"\"))] if m); "
        "sys.stderr.write((\"INSTALL_CAUSAL_CONV1D: \" + cands[-1][2] + \"\\n\") if cands else \"INSTALL_CAUSAL_CONV1D: no prebuilt wheel matched\\n\"); "
        "print(cands[-1][1] if cands else \"\")"
        "'); "
        "if [ -n \"$WHL_URL\" ]; then "
        "pip install --no-cache-dir -c /tmp/torch-constraints.txt --extra-index-url https://download.pytorch.org/whl/cu128 \"$WHL_URL\"; "
        "else "
        "echo \"INSTALL_CAUSAL_CONV1D: source build with TORCH_CUDA_ARCH_LIST=12.0\" >&2; "
        "pip install --no-cache-dir -c /tmp/torch-constraints.txt ninja packaging; "
        "TORCH_CUDA_ARCH_LIST=\"12.0\" MAX_JOBS=4 pip install --no-cache-dir --no-build-isolation -c /tmp/torch-constraints.txt causal-conv1d; "
        "fi"
    )
    .run_commands(
        "python3 -c '"
        "import pathlib, torch, torchao, accelerate, transformers, datasets, safetensors, fla, causal_conv1d, causal_conv1d_cuda; "
        "from causal_conv1d import causal_conv1d_fn, causal_conv1d_update; "
        "from torchao.float8 import Float8LinearConfig, convert_to_float8_training; "
        "from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, quantize_; "
        "assert (torch.version.cuda or \"\").startswith(\"12.8\"), f\"unexpected cuda {torch.version.cuda}\"; "
        "arches = torch.cuda.get_arch_list() or (getattr(torch._C, \"_cuda_getArchFlags\", lambda: \"\")() or \"\").split(); "
        "assert any(\"120\" in a or \"12.0\" in a for a in arches), f\"missing sm_120 in {arches}\"; "
        "cc_so = pathlib.Path(causal_conv1d_cuda.__file__).read_bytes(); "
        "assert (b\"sm_120\" in cc_so or b\"compute_120\" in cc_so), \"causal_conv1d_cuda missing sm_120/compute_120\"; "
        "print(\"MODAL_IMAGE_DEPS_OK\", torch.__version__, \"torchao\", torchao.__version__, "
        "\"cuda\", torch.version.cuda, arches, \"accel\", accelerate.__version__, \"tf\", transformers.__version__, "
        "\"fla\", getattr(fla, \"__version__\", \"ok\"), \"causal_conv1d\", getattr(causal_conv1d, \"__version__\", \"ok\"))'"
    )
    .add_local_dir(
        str(REPO_ROOT / "src" / "qsa_dfly2"),
        remote_path="/app/src/qsa_dfly2",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        str(REPO_ROOT / "scripts"),
        remote_path="/app/scripts",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        str(REPO_ROOT / "configs" / "draft_vocab"),
        remote_path="/app/configs/draft_vocab",
    )
)


def _valid_eval_record(rec: object, *, require_conf: bool) -> bool:
    import math

    if not isinstance(rec, dict) or rec.get("phase") != "eval":
        return False
    for key in ("mean_tau", "ar_greedy_tau"):
        val = rec.get(key)
        if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return False
    va = rec.get("val_anchors")
    dom = rec.get("domain_tau")
    if va is not None:
        if int(va) <= 0:
            return False
    elif not isinstance(dom, dict) or not dom:
        return False
    if require_conf:
        mae = rec.get("ar_conf_mae")
        brier = rec.get("ar_conf_brier")
        cnt = rec.get("ar_conf_valid_cnt")
        if (
            not isinstance(mae, (int, float))
            or not math.isfinite(float(mae))
            or not isinstance(brier, (int, float))
            or not math.isfinite(float(brier))
            or cnt is None
            or int(cnt) <= 0
        ):
            return False
    return True


def _verify_smoke_restore_subprocess(cmd_base: list[str], resume_ckpt: Path, cwd: str = "/app") -> None:
    """Verify resume_state.pt restores cleanly in a fresh Python process and takes one parity step."""
    verify_cmd: list[str] = []
    skip_next = False
    for tok in cmd_base:
        if skip_next:
            skip_next = False
            continue
        if tok in ("--resume", "--verify-resume-parity"):
            skip_next = True
            continue
        verify_cmd.append(tok)
    verify_cmd.extend(["--verify-resume-parity", str(resume_ckpt)])
    proc = subprocess.run(verify_cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[-1000:]
        raise RuntimeError(f"Smoke restore verification subprocess failed (rc={proc.returncode}): {detail}")
    if proc.stdout:
        print(proc.stdout.strip(), flush=True)


def _summarize_run_result(
    out_dir: Path,
    run_id: str,
    requested_steps: int,
    train_steps_observed: int,
    is_smoke: bool,
    *,
    require_conf_metrics: bool = False,
) -> dict:
    manifest_path = out_dir / "manifest.json"
    summary: dict = {}
    if manifest_path.is_file():
        summary = json.loads(manifest_path.read_text(encoding="utf-8")).get("summary", {})
    final_status = str(summary.get("status", "unknown"))
    completed_step = int(summary.get("completed_step", -1))
    best_step = int(summary.get("best_step", -1))
    best_tau = summary.get("best_tau")
    successful_steps = summary.get("successful_steps")
    skipped_steps = summary.get("skipped_steps")
    result = {
        "run_id": run_id,
        "requested_steps": requested_steps,
        "completed_step": completed_step,
        "steps_trained_this_call": train_steps_observed,
        "successful_steps": successful_steps,
        "skipped_steps": skipped_steps,
        "best_step": best_step,
        "best_tau": best_tau,
        "out_dir": str(out_dir),
        "status": final_status,
    }
    if is_smoke:
        if final_status != "done" or completed_step < requested_steps:
            raise RuntimeError(f"Smoke run incomplete: {result}")
        if train_steps_observed < requested_steps:
            raise RuntimeError(
                f"Smoke run observed {train_steps_observed}/{requested_steps} train steps under {out_dir} "
                f"(use a fresh --run-id if resuming completed run): {result}"
            )
        if skipped_steps is None or int(skipped_steps) > 0:
            raise RuntimeError(f"Smoke run missing or non-zero skipped_steps: {result}")
        if successful_steps is None or int(successful_steps) < requested_steps:
            raise RuntimeError(f"Smoke run missing or insufficient successful_steps: {result}")
        if not (out_dir / "best.safetensors").is_file():
            raise RuntimeError(f"Smoke run missing best.safetensors: {result}")
        if not (out_dir / "checkpoints" / "resume_state.pt").is_file():
            raise RuntimeError(f"Smoke run missing checkpoints/resume_state.pt: {result}")
        metrics_path = out_dir / "metrics.jsonl"
        if not metrics_path.is_file():
            raise RuntimeError(f"Smoke run missing metrics.jsonl: {result}")
        eval_recs: list[dict] = []
        for line in metrics_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if _valid_eval_record(rec, require_conf=require_conf_metrics):
                eval_recs.append(rec)
        has_step0 = any(int(r.get("step", -1)) == 0 for r in eval_recs)
        has_final = any(int(r.get("step", -1)) >= requested_steps for r in eval_recs)
        if not (has_step0 and has_final):
            raise RuntimeError(
                f"Smoke run missing valid step-0 or step>={requested_steps} eval record in {metrics_path}: {result}"
            )
    return result


DEFAULT_WARM_START_GDRIVE = "gdrive:qsa-dfly2-archive/dfly2-p4/best.safetensors"


def _resolve_warm_start_path(warm_dir: Path, warm_start_gdrive: str) -> tuple[Path, bool]:
    """Resolve Volume or remote warm-start path without colliding with cached Phase 4 weights."""
    if warm_start_gdrive.startswith("/vol/"):
        return Path(warm_start_gdrive), False
    if warm_start_gdrive == DEFAULT_WARM_START_GDRIVE:
        return warm_dir / "best.safetensors", True
    key = hashlib.sha1(warm_start_gdrive.encode("utf-8")).hexdigest()[:12]
    return warm_dir / f"warm_{key}.safetensors", True


_VOL_ROOT = Path("/vol")

_BASE_DEFAULTS: dict[str, object] = {
    "preset": "none",
    "run_id": "dfly2-p5",
    "seq_len": 8192,
    "steps": 1500,
    "eval_every": 100,
    "save_every": 250,
    "val_samples": 32,
    "lr": 8e-5,
    "lr_schedule": "cosine",
    "lr_min_ratio": 0.1,
    "lr_decay_steps": 0,
    "allow_step_extension": False,
    "resume_from_pre_decay": False,
    "extend_lr_scale": 0.5,
    "extend_warmup_steps": 50,
    "weight_decay": 0.01,
    "warmup_steps": 80,
    "teacher_batch": 2,
    "anchor_batch": 128,
    "chunk_blocks": 128,
    "loss_mode": "topk",
    "argmax_ce_weight": 0.0,
    "teacher_top_k": 0,
    "teacher_top_p": 1.0,
    "ja_nothink_weight": 0.0,
    "ja_think_hf_id": "higa2515/ja-think-qwen38-27b",
    "ja_think_revision": "",
    "en_think_hf_id": "",
    "en_own_weight": 0.0,
    "en_think_revision": "",
    "code_think_hf_id": "",
    "code_own_weight": 0.0,
    "code_think_revision": "",
    "math_think_hf_id": "",
    "math_own_weight": 0.0,
    "math_think_revision": "",
    "seed": 5001,
    "optimizer": "adamw",
    "optimizer_precision": "fp32_master",
    "muon_weight_decay": 0.1,
    "muon_momentum": 0.95,
    "muon_ns_steps": 5,
    "adam_beta2": 0.999,
    "new_module_lr_scale": 1.0,
    "dpace_target": "overlap",
    "select_metric": "sampling_tau",
    "paired_layers": "51,55,59",
    "gamma": 5,
    "mtp_fusion_mode": "slot0",
    "causal_attn": False,
    "enable_confidence_head": False,
    "no_confidence_detach": False,
    "confidence_semantics": "conditional",
    "inj_gate_init": 0.0,
    "block_gate_bias_init": 0.0,
    "wakeup_dead_gates": False,
    "e2e_tv_weight": 0.0,
    "confidence_head_weight": 0.0,
    "confidence_target": "overlap",
    "ar_conf_rollout": False,
    "ar_conf_max_chunks": 1,
    "early_anchor_boost": 0.0,
    "early_anchor_window": 256,
    "reinit_mtp_fusion": False,
    "max_pos_offset": 0,
    "max_wall_min": -1.0,
    "warm_start_gdrive": DEFAULT_WARM_START_GDRIVE,
    "gdrive_dest": "",
    "no_warm_start": False,
}

PHASE6_PRESETS: dict[str, dict[str, object]] = {
    "phase6-compat": {
        "run_id": "dfly2-p6-compat",
        "val_samples": 64,
        "paired_layers": "51,55,59",
        "gamma": 5,
        "mtp_fusion_mode": "slot0",
        "causal_attn": False,
        "optimizer": "muon",
        "lr": 1.5e-4,
        "muon_weight_decay": 0.1,
        "adam_beta2": 0.95,
        "new_module_lr_scale": 2.0,
        "e2e_tv_weight": 1.0,
        "inj_gate_init": 0.25,
        "block_gate_bias_init": 0.25,
        "wakeup_dead_gates": True,
        "ja_nothink_weight": 0.25,
        "early_anchor_boost": 0.10,
        "loss_mode": "exact",
        "chunk_blocks": 64,
        "select_metric": "ar_greedy_tau",
        "argmax_ce_weight": 0.0,
        "warm_start_gdrive": "gdrive:qsa-dfly2-archive/dfly2-p5/best.safetensors",
    },
    "phase6-l63-ablation": {
        "run_id": "dfly2-p6-l63-ablation",
        "val_samples": 64,
        "paired_layers": "51,55,59,63",
        "gamma": 5,
        "mtp_fusion_mode": "slot0",
        "causal_attn": False,
        "optimizer": "muon",
        "lr": 3e-4,
        "muon_weight_decay": 0.1,
        "adam_beta2": 0.95,
        "new_module_lr_scale": 2.0,
        "e2e_tv_weight": 1.0,
        "inj_gate_init": 0.25,
        "block_gate_bias_init": 0.25,
        "ja_nothink_weight": 0.25,
        "early_anchor_boost": 0.10,
        "loss_mode": "exact",
        "chunk_blocks": 64,
        "select_metric": "ar_greedy_tau",
        "argmax_ce_weight": 0.0,
        "no_warm_start": True,
    },
    "phase6-angelspec": {
        "run_id": "dfly2-p6-angelspec",
        "val_samples": 64,
        "paired_layers": "47,51,55,59,63",
        "gamma": 6,
        "mtp_fusion_mode": "broadcast",
        "causal_attn": True,
        "enable_confidence_head": True,
        "confidence_semantics": "conditional",
        "confidence_head_weight": 1.0,
        "ar_conf_rollout": True,
        "ar_conf_max_chunks": 1,
        "optimizer": "muon",
        "lr": 5e-4,
        "muon_weight_decay": 0.1,
        "adam_beta2": 0.95,
        "new_module_lr_scale": 2.0,
        "e2e_tv_weight": 1.0,
        "inj_gate_init": 0.25,
        "block_gate_bias_init": 0.25,
        "ja_nothink_weight": 0.25,
        "early_anchor_boost": 0.10,
        "loss_mode": "exact",
        "chunk_blocks": 64,
        "select_metric": "ar_greedy_tau",
        "argmax_ce_weight": 0.0,
        "no_warm_start": True,
    },
}

PHASE6_PRESETS["phase6-c-compat"] = {
    **PHASE6_PRESETS["phase6-compat"],
    "run_id": "dfly2-p6c-compat",
    "seq_len": 16384,
    "val_samples": 64,
    "ja_think_hf_id": "",
    "ja_nothink_weight": 0.0,
    "en_own_weight": 0.60,
    "code_own_weight": 0.70,
    "math_own_weight": 0.70,
    "lr_schedule": "wsd",
    "lr_decay_steps": 250,
    "save_every": 250,
    "eval_every": 100,
}

PHASE6_PRESETS["phase6-c-angelspec"] = {
    **PHASE6_PRESETS["phase6-angelspec"],
    "run_id": "dfly2-p6c-angelspec",
    "seq_len": 16384,
    "val_samples": 64,
    "ja_think_hf_id": "",
    "ja_nothink_weight": 0.0,
    "en_own_weight": 0.60,
    "code_own_weight": 0.70,
    "math_own_weight": 0.70,
    "lr_schedule": "wsd",
    "lr_decay_steps": 250,
    "save_every": 250,
    "eval_every": 100,
}


def resolve_modal_config(
    cfg: dict[str, object],
    smoke: bool,
    explicit_keys: set[str] | None = None,
) -> dict[str, object]:
    """Apply Phase 6 preset defaults and preserve all explicit user overrides (even if equal to base defaults)."""
    out = dict(_BASE_DEFAULTS)
    preset = str(cfg.get("preset") or out.get("preset") or "none")
    out["preset"] = preset
    if preset != "none":
        if preset not in PHASE6_PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; expected 'none' or one of {tuple(PHASE6_PRESETS)}")
        out.update(PHASE6_PRESETS[preset])
    keys_to_apply = {k for k in cfg.keys() if k != "preset" and cfg[k] is not None} if explicit_keys is None else explicit_keys
    for k in keys_to_apply:
        if k != "preset" and k in cfg and cfg[k] is not None:
            out[k] = cfg[k]
    run_id, steps, eval_every, save_every, val_samples, warmup_steps, max_wall_min = _resolve_params(
        smoke,
        str(out["run_id"]),
        int(out["steps"]),
        int(out["eval_every"]),
        int(out["save_every"]),
        int(out["val_samples"]),
        int(out["warmup_steps"]),
        float(out["max_wall_min"]),
        explicit_keys=keys_to_apply,
    )
    if smoke and preset != "none" and not run_id.endswith("-smoke"):
        run_id = f"{run_id}-smoke"
    out.update(
        run_id=run_id,
        steps=steps,
        eval_every=eval_every,
        save_every=save_every,
        val_samples=val_samples,
        warmup_steps=warmup_steps,
        max_wall_min=max_wall_min,
    )
    if preset.startswith("phase6-c") and not smoke:
        missing = [
            k for k in (
                "ja_think_hf_id", "en_think_hf_id", "code_think_hf_id", "math_think_hf_id",
                "ja_think_revision", "en_think_revision", "code_think_revision", "math_think_revision",
            )
            if not str(out.get(k) or "").strip()
        ]
        if missing:
            raise ValueError(
                f"Preset {preset!r} (non-smoke) requires explicit pinned dataset IDs/revisions; missing: {missing}"
            )
    return out


def _verify_modal_fast_kernels(cc: tuple[int, int]) -> None:
    """Verify native FLA and Blackwell-compatible causal-conv1d CUDA kernels before launch."""
    import torch
    import causal_conv1d
    import fla
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update  # noqa: F401

    _x = torch.randn(1, 16, 32, device="cuda", dtype=torch.bfloat16)
    _w = torch.randn(16, 4, device="cuda", dtype=torch.bfloat16)
    _y = causal_conv1d_fn(_x, _w, activation="silu")
    if _y.shape != _x.shape or not bool(torch.isfinite(_y).all().item()):
        raise RuntimeError("causal_conv1d_fn sm_120 CUDA smoke test failed")
    del _x, _w, _y
    print(
        f"[modal] fast kernels verified on sm_{cc[0]}{cc[1]}: "
        f"fla={getattr(fla, '__version__', 'ok')} "
        f"causal_conv1d={getattr(causal_conv1d, '__version__', 'ok')}",
        flush=True,
    )


def _execute_train(
    run_id: str = "dfly2-p5",
    seq_len: int = 8192,
    steps: int = 1500,
    eval_every: int = 100,
    save_every: int = 250,
    val_samples: int = 32,
    lr: float = 8e-5,
    lr_schedule: str = "cosine",
    lr_min_ratio: float = 0.1,
    lr_decay_steps: int = 0,
    allow_step_extension: bool = False,
    resume_from_pre_decay: bool = False,
    extend_lr_scale: float = 0.5,
    extend_warmup_steps: int = 50,
    weight_decay: float = 0.01,
    warmup_steps: int = 80,
    teacher_batch: int = 2,
    anchor_batch: int = 128,
    chunk_blocks: int = 128,
    loss_mode: str = "topk",
    argmax_ce_weight: float = 0.0,
    teacher_top_k: int = 0,
    teacher_top_p: float = 1.0,
    ja_nothink_weight: float = 0.0,
    ja_think_hf_id: str = "higa2515/ja-think-qwen38-27b",
    ja_think_revision: str = "",
    en_think_hf_id: str = "",
    en_own_weight: float = 0.0,
    en_think_revision: str = "",
    code_think_hf_id: str = "",
    code_own_weight: float = 0.0,
    code_think_revision: str = "",
    math_think_hf_id: str = "",
    math_own_weight: float = 0.0,
    math_think_revision: str = "",
    seed: int = 5001,
    optimizer: str = "adamw",
    optimizer_precision: str = "fp32_master",
    muon_weight_decay: float = 0.1,
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
    adam_beta2: float = 0.95,
    new_module_lr_scale: float = 1.0,
    dpace_target: str = "overlap",
    select_metric: str = "sampling_tau",
    paired_layers: str = "51,55,59",
    gamma: int = 5,
    mtp_fusion_mode: str = "slot0",
    causal_attn: bool = False,
    enable_confidence_head: bool = False,
    no_confidence_detach: bool = False,
    confidence_semantics: str = "conditional",
    inj_gate_init: float = 0.0,
    block_gate_bias_init: float = 0.0,
    wakeup_dead_gates: bool = False,
    e2e_tv_weight: float = 0.0,
    confidence_head_weight: float = 0.0,
    confidence_target: str = "overlap",
    ar_conf_rollout: bool = False,
    ar_conf_max_chunks: int = 1,
    early_anchor_boost: float = 0.0,
    early_anchor_window: int = 256,
    reinit_mtp_fusion: bool = False,
    max_pos_offset: int = 0,
    max_wall_min: float = 330.0,
    warm_start_gdrive: str = "gdrive:qsa-dfly2-archive/dfly2-p4/best.safetensors",
    gdrive_dest: str = "",
    no_warm_start: bool = False,
    is_smoke: bool = False,
) -> dict:
    """Shared container body for smoke and full runs with periodic Volume commits."""
    def _commit_volume(trigger: str, *, retries: int = 1, raise_on_error: bool = False) -> bool:
        last_err: Exception | None = None
        for attempt in range(1, max(1, retries) + 1):
            tc0 = time.time()
            try:
                vol.commit()
                att_str = f", attempt={attempt}" if attempt > 1 else ""
                print(
                    f"[modal] vol.commit OK (trigger={trigger}{att_str}, elapsed={time.time() - tc0:.1f}s)",
                    flush=True,
                )
                return True
            except Exception as ce:
                last_err = ce
                print(
                    f"[modal] warning vol.commit failed (trigger={trigger}, attempt={attempt}/{retries}): {ce}",
                    flush=True,
                )
                if attempt < retries:
                    time.sleep(min(2.0 * attempt, 5.0))
        if raise_on_error and last_err is not None:
            raise RuntimeError(
                f"Final Modal Volume commit failed after {retries} attempts (trigger={trigger}): {last_err}"
            ) from last_err
        return False

    body_failed = False
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available inside Modal GPU container")
        cc = torch.cuda.get_device_capability(0)
        arches = torch.cuda.get_arch_list()
        gpu_name = torch.cuda.get_device_name(0)
        print(
            f"[modal] GPU={gpu_name} cc=sm_{cc[0]}{cc[1]} torch={torch.__version__} "
            f"cuda={torch.version.cuda} arches={arches}",
            flush=True,
        )
        if cc < (12, 0) or not any("120" in a or "12.0" in a for a in arches):
            raise RuntimeError(
                f"Blackwell sm_120 verification failed: cc={cc}, torch={torch.__version__}, arches={arches}"
            )

        _verify_modal_fast_kernels(cc)

        cache_hf = _VOL_ROOT / "cache" / "huggingface"
        cache_ind = _VOL_ROOT / "cache" / "torchinductor"
        cache_tri = _VOL_ROOT / "cache" / "triton"
        warm_dir = _VOL_ROOT / "warmstart"
        out_dir = _VOL_ROOT / "runs" / run_id
        for d in (cache_hf, cache_ind, cache_tri, warm_dir, out_dir):
            d.mkdir(parents=True, exist_ok=True)

        os.environ["HF_HOME"] = str(cache_hf)
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache_ind)
        os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
        os.environ["TORCHINDUCTOR_AUTOGRAD_CACHE"] = "1"
        os.environ["TRITON_CACHE_DIR"] = str(cache_tri)
        os.environ["PYTHONPATH"] = "/app/src"
        os.environ["PYTHONUNBUFFERED"] = "1"
        os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        b64_rc = os.environ.get("RCLONE_CONF_B64", "").strip()
        if b64_rc:
            rc_path = Path("/tmp/rclone.conf")
            rc_path.write_bytes(base64.b64decode(b64_rc))
            rc_path.chmod(0o600)
            os.environ["RCLONE_CONFIG"] = str(rc_path)

        warm_path = warm_dir / "best.safetensors"
        resume_ckpt = out_dir / "checkpoints" / "resume_state.pt"
        pre_decay_ckpt = out_dir / "checkpoints" / "resume_state_pre_decay.pt"
        resume_meta = out_dir / "checkpoints" / "resume_state.meta.json"
        chosen_resume: Path | None = None
        if resume_from_pre_decay and pre_decay_ckpt.exists():
            meta_target_steps = 0
            if resume_meta.exists():
                try:
                    meta_target_steps = int(json.loads(resume_meta.read_text(encoding="utf-8")).get("target_steps", 0))
                except Exception:
                    meta_target_steps = 0
            if (not resume_ckpt.exists()) or (0 < meta_target_steps < steps):
                chosen_resume = pre_decay_ckpt
        if chosen_resume is None and resume_ckpt.exists():
            chosen_resume = resume_ckpt
        if not is_smoke and chosen_resume is None and (out_dir / "best.safetensors").exists():
            raise RuntimeError(
                f"Refusing to overwrite existing {out_dir / 'best.safetensors'} without {resume_ckpt}; "
                f"choose a new --run-id or clean {out_dir} first."
            )
        if not no_warm_start and chosen_resume is None:
            if not warm_start_gdrive:
                if not warm_path.exists():
                    raise FileNotFoundError("No /vol/warmstart/best.safetensors and warm_start_gdrive is empty")
            else:
                warm_path, needs_rclone = _resolve_warm_start_path(warm_dir, warm_start_gdrive)
                if not warm_path.exists():
                    if not needs_rclone:
                        raise FileNotFoundError(f"Volume warm-start file not found: {warm_path}")
                    if not os.environ.get("RCLONE_CONFIG"):
                        raise RuntimeError("RCLONE_CONF_B64 missing; cannot pull warm_start_gdrive")
                    print(f"[modal] downloading warm start -> {warm_path}", flush=True)
                    tmp_warm = warm_path.with_suffix(".safetensors.tmp")
                    subprocess.run(["rclone", "copyto", warm_start_gdrive, str(tmp_warm)], check=True)
                    os.replace(tmp_warm, warm_path)
                    _commit_volume("warmstart")

        cmd = [
            sys.executable,
            "/app/scripts/train_dfly2_online.py",
            "--model-id", "higa2515/Qwen3.8-27B-QSA-BF16",
            "--out-dir", str(out_dir),
            "--run-id", run_id,
            "--seq-len", str(seq_len),
            "--seq-buckets", "1024,2048,4096,8192,16384",
            "--val-pct", "1.0",
            "--max-pos-offset", str(max_pos_offset),
            "--steps", str(steps),
            "--anchors-per-seq", "1024",
            "--anchor-batch", str(anchor_batch),
            "--teacher-batch", str(teacher_batch),
            "--chunk-blocks", str(chunk_blocks),
            "--loss-mode", loss_mode,
            "--topk", "128",
            "--dpace-target", dpace_target,
            "--argmax-ce-weight", str(argmax_ce_weight),
            "--teacher-temp", "1.0",
            "--teacher-top-k", str(teacher_top_k),
            "--teacher-top-p", str(teacher_top_p),
            "--domain-loss-balance", "equal",
            "--ja-nothink-weight", str(ja_nothink_weight),
            "--ja-think-hf-id", ja_think_hf_id,
            "--ja-think-revision", ja_think_revision,
            "--en-think-hf-id", en_think_hf_id,
            "--en-own-weight", str(en_own_weight),
            "--code-think-hf-id", code_think_hf_id,
            "--code-own-weight", str(code_own_weight),
            "--math-think-hf-id", math_think_hf_id,
            "--math-own-weight", str(math_own_weight),
            "--optimizer", optimizer,
            "--optimizer-precision", optimizer_precision,
            "--muon-weight-decay", str(muon_weight_decay),
            "--muon-momentum", str(muon_momentum),
            "--muon-ns-steps", str(muon_ns_steps),
            "--adam-beta2", str(adam_beta2),
            "--new-module-lr-scale", str(new_module_lr_scale),
            "--paired-layers", paired_layers,
            "--gamma", str(gamma),
            "--mtp-fusion-mode", mtp_fusion_mode,
            "--inj-gate-init", str(inj_gate_init),
            "--block-gate-bias-init", str(block_gate_bias_init),
            "--e2e-tv-weight", str(e2e_tv_weight),
            "--confidence-head-weight", str(confidence_head_weight),
            "--confidence-target", confidence_target,
            "--confidence-semantics", confidence_semantics,
            "--ar-conf-max-chunks", str(ar_conf_max_chunks),
            "--early-anchor-boost", str(early_anchor_boost),
            "--early-anchor-window", str(early_anchor_window),
            "--select-metric", select_metric,
            "--eval-temperature", "1.0",
            "--eval-top-k", "20",
            "--eval-top-p", "0.95",
            "--eval-draft-vocab", "/app/configs/draft_vocab/draft_vocab_48k_v2.txt",
            "--fp8-teacher",
            "--fp8-teacher-granularity", "per_row",
            "--fp8-drafter",
            "--lr", str(lr),
            "--lr-schedule", str(lr_schedule),
            "--lr-min-ratio", str(lr_min_ratio),
            "--lr-decay-steps", str(lr_decay_steps),
            "--extend-lr-scale", str(extend_lr_scale),
            "--extend-warmup-steps", str(extend_warmup_steps),
            "--weight-decay", str(weight_decay),
            "--warmup-steps", str(warmup_steps),
            "--eval-every", str(eval_every),
            "--save-every", str(save_every),
            "--val-samples", str(val_samples),
            "--max-wall-min", str(max_wall_min),
            "--seed", str(seed),
            "--data-mix", "v2",
            "--compile",
        ]
        if en_think_revision:
            cmd.extend(["--en-think-revision", en_think_revision])
        if code_think_revision:
            cmd.extend(["--code-think-revision", code_think_revision])
        if math_think_revision:
            cmd.extend(["--math-think-revision", math_think_revision])
        if causal_attn:
            cmd.append("--causal-attn")
        if enable_confidence_head:
            cmd.append("--enable-confidence-head")
        if no_confidence_detach:
            cmd.append("--no-confidence-detach")
        if wakeup_dead_gates:
            cmd.append("--wakeup-dead-gates")
        if ar_conf_rollout:
            cmd.append("--ar-conf-rollout")
        if allow_step_extension:
            cmd.append("--allow-step-extension")
        if chosen_resume is not None:
            print(f"[modal] resuming trainer from {chosen_resume}", flush=True)
            cmd.extend(["--resume", str(chosen_resume)])
        elif not no_warm_start and warm_path.exists():
            cmd.extend(["--init-weights", str(warm_path)])
        if reinit_mtp_fusion:
            cmd.append("--reinit-mtp-fusion")
        if gdrive_dest:
            cmd.extend(["--gdrive-dest", gdrive_dest])

        log_path = out_dir / "train.log"
        print(f"[modal] starting: {' '.join(cmd)}", flush=True)
        last_commit = time.time()
        train_steps_observed = 0
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        proc: subprocess.Popen[str] | None = None

        def _on_sigterm(signum, frame):
            print(f"[modal] received signal {signum}; terminating trainer subprocess...", flush=True)
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                except Exception:
                    pass
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, _on_sigterm)
        try:
            with log_path.open("ab") as log_f:
                proc = subprocess.Popen(
                    cmd,
                    cwd="/app",
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log_f.write(line.encode("utf-8", errors="replace"))
                    log_f.flush()
                    if "[step " in line and "] loss=" in line and "SKIPPED" not in line:
                        train_steps_observed += 1
                    now = time.time()
                    trig = None
                    if "[step 00001/" in line:
                        trig = "step1"
                    elif "[ckpt] " in line:
                        trig = "ckpt"
                    elif now - last_commit >= 900.0:
                        trig = "periodic"
                    if trig is not None and _commit_volume(trig):
                        last_commit = now
                rc = proc.wait()
        finally:
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                except Exception:
                    pass
            signal.signal(signal.SIGTERM, prev_sigterm)
        if rc != 0:
            raise RuntimeError(f"train_dfly2_online.py exited with code {rc}")
        summary = _summarize_run_result(
            out_dir=out_dir,
            run_id=run_id,
            requested_steps=steps,
            train_steps_observed=train_steps_observed,
            is_smoke=is_smoke,
            require_conf_metrics=bool(enable_confidence_head and confidence_head_weight > 0.0),
        )
        if is_smoke:
            _verify_smoke_restore_subprocess(cmd, resume_ckpt)
        return summary
    except BaseException:
        body_failed = True
        raise
    finally:
        _commit_volume("finally", retries=3, raise_on_error=(not body_failed))


@app.function(
    gpu="RTX-PRO-6000",
    cpu=4,
    memory=32768,
    timeout=45 * 60,
    image=image,
    volumes={"/vol": vol},
    secrets=RUNTIME_SECRETS,
)
def run_smoke(**kwargs) -> dict:
    return _execute_train(is_smoke=True, **kwargs)


@app.function(
    gpu="RTX-PRO-6000",
    cpu=4,
    memory=32768,
    timeout=6 * 3600,
    image=image,
    volumes={"/vol": vol},
    secrets=RUNTIME_SECRETS,
)
def run_train(**kwargs) -> dict:
    return _execute_train(is_smoke=False, **kwargs)


def _resolve_params(
    smoke: bool,
    run_id: str,
    steps: int,
    eval_every: int,
    save_every: int,
    val_samples: int,
    warmup_steps: int,
    max_wall_min: float,
    explicit_keys: set[str] | None = None,
) -> tuple[str, int, int, int, int, int, float]:
    exp = explicit_keys or set()
    if smoke:
        if "run_id" not in exp and run_id == "dfly2-p5":
            run_id = "dfly2-p5-smoke"
        if "steps" not in exp and steps == 1500:
            steps = 20
        if "eval_every" not in exp and eval_every == 100:
            eval_every = 10
        if "save_every" not in exp and save_every == 250:
            save_every = 20
        if "val_samples" not in exp and val_samples in (32, 64):
            val_samples = 16
        if "warmup_steps" not in exp and warmup_steps == 80:
            warmup_steps = 10
        if "max_wall_min" not in exp and max_wall_min < 0.0:
            max_wall_min = 35.0
    elif max_wall_min < 0.0:
        max_wall_min = 330.0
    return run_id, steps, eval_every, save_every, val_samples, warmup_steps, max_wall_min


def _print_dry_run(cfg: dict, smoke: bool) -> None:
    est_hours = (cfg["steps"] * 7.0) / 3600.0
    est_usd = est_hours * EST_TOTAL_USD_PER_HR
    timeout_min = 45 if smoke else 360
    compile_note = " + ~$0.12 warm compile (~2m)" if cfg["steps"] <= 50 else " (incl. ~2m compile)"
    print("=== Modal Phase 5/6 RTX-PRO-6000 Dry-Run Config ===")
    print(f"PRESET / APP      : {cfg.get('preset', 'none')} | {APP_NAME} / {VOLUME_NAME} -> /vol")
    print(f"GPU / CONTAINER   : RTX-PRO-6000 + 4vCPU + 32GiB (~${EST_TOTAL_USD_PER_HR:.2f}/hr = ${RTX_PRO_6000_GPU_USD_PER_HR:.2f} GPU + ${CONTAINER_OVERHEAD_USD_PER_HR:.2f} CPU/RAM)")
    print(f"TIMEOUT / WALLCAP : modal timeout={timeout_min}m | trainer --max-wall-min={cfg['max_wall_min']:.0f}m")
    print(f"RUN_ID / STEPS    : {cfg['run_id']} / {cfg['steps']} (eval_every={cfg['eval_every']}, save_every={cfg['save_every']}, val_samples={cfg['val_samples']}, seed={cfg['seed']})")
    print(f"ARCH / GATES      : layers={cfg['paired_layers']} gamma={cfg['gamma']} fusion={cfg['mtp_fusion_mode']} causal={cfg['causal_attn']} conf_head={cfg['enable_confidence_head']} wakeup={cfg['wakeup_dead_gates']} (inj={cfg['inj_gate_init']}, blk={cfg['block_gate_bias_init']})")
    print(f"OPT / LR / WD     : opt={cfg['optimizer']} lr={cfg['lr']} (new_x{cfg['new_module_lr_scale']}) sched={cfg.get('lr_schedule', 'cosine')}(min={cfg.get('lr_min_ratio', 0.1)}, decay={cfg.get('lr_decay_steps', 0)}, extend={cfg.get('allow_step_extension', False)}, pre_decay={cfg.get('resume_from_pre_decay', False)}) wd={cfg['weight_decay']} muon_wd={cfg['muon_weight_decay']} beta2={cfg['adam_beta2']} warmup={cfg['warmup_steps']} prec={cfg['optimizer_precision']}")
    print(f"BATCHING          : teacher_batch={cfg['teacher_batch']}, anchor_batch={cfg['anchor_batch']}, seq_len={cfg.get('seq_len', 16384)}, chunk_blocks={cfg['chunk_blocks']}, early_boost={cfg['early_anchor_boost']}@{cfg['early_anchor_window']}, 1024 anchors/seq")
    print(f"DATA_MIX          : v2 (ja_think={cfg['ja_think_hf_id']}[nothink={cfg.get('ja_nothink_weight', 0.10)}], en={cfg['en_think_hf_id'] or 'legacy'}@{cfg['en_own_weight']}, code={cfg['code_think_hf_id'] or 'legacy'}@{cfg['code_own_weight']}, math={cfg['math_think_hf_id'] or 'legacy'}@{cfg['math_own_weight']})")
    print(f"LOSS / EVAL       : {cfg['loss_mode']} e2e_tv={cfg['e2e_tv_weight']} conf_w={cfg['confidence_head_weight']}(sem={cfg['confidence_semantics']},ar={cfg['ar_conf_rollout']},max={cfg['ar_conf_max_chunks']}) argmax_ce={cfg['argmax_ce_weight']} dpace={cfg['dpace_target']} | select={cfg['select_metric']} (T=1.0 k=20 p=0.95)")
    print(f"WARM_START        : {'DISABLED' if cfg['no_warm_start'] else cfg['warm_start_gdrive']}")
    print(f"GDRIVE_DEST       : {cfg['gdrive_dest'] or 'Modal Volume only (/vol/runs/' + cfg['run_id'] + ')'}")
    print(f"SECRETS_DETECTED  : {', '.join(_LOCAL_SECRET_KEYS) if _LOCAL_SECRET_KEYS else 'none (HF_TOKEN missing!)'}")
    print(
        f"EST_TOTAL_COST    : ~${est_usd:.2f}{compile_note} "
        f"(requested-resource estimate at {timeout_min}m timeout ~${(timeout_min / 60.0) * EST_TOTAL_USD_PER_HR:.2f}; "
        f"actual CPU/RAM bursts bill higher)"
    )


@app.local_entrypoint()
def main(
    smoke: bool = False,
    dry_run: bool = False,
    preset: str = "none",
    run_id: str | None = None,
    steps: int | None = None,
    eval_every: int | None = None,
    save_every: int | None = None,
    val_samples: int | None = None,
    lr: float | None = None,
    weight_decay: float | None = None,
    warmup_steps: int | None = None,
    lr_schedule: str | None = None,
    lr_min_ratio: float | None = None,
    lr_decay_steps: int | None = None,
    allow_step_extension: bool | None = None,
    resume_from_pre_decay: bool | None = None,
    extend_lr_scale: float | None = None,
    extend_warmup_steps: int | None = None,
    teacher_batch: int | None = None,
    anchor_batch: int | None = None,
    seq_len: int | None = None,
    chunk_blocks: int | None = None,
    loss_mode: str | None = None,
    argmax_ce_weight: float | None = None,
    teacher_top_k: int | None = None,
    teacher_top_p: float | None = None,
    ja_nothink_weight: float | None = None,
    ja_think_hf_id: str | None = None,
    ja_think_revision: str | None = None,
    en_think_hf_id: str | None = None,
    en_own_weight: float | None = None,
    en_think_revision: str | None = None,
    code_think_hf_id: str | None = None,
    code_own_weight: float | None = None,
    code_think_revision: str | None = None,
    math_think_hf_id: str | None = None,
    math_own_weight: float | None = None,
    math_think_revision: str | None = None,
    seed: int | None = None,
    optimizer: str | None = None,
    optimizer_precision: str | None = None,
    muon_weight_decay: float | None = None,
    muon_momentum: float | None = None,
    muon_ns_steps: int | None = None,
    adam_beta2: float | None = None,
    new_module_lr_scale: float | None = None,
    dpace_target: str | None = None,
    select_metric: str | None = None,
    paired_layers: str | None = None,
    gamma: int | None = None,
    mtp_fusion_mode: str | None = None,
    causal_attn: bool | None = None,
    enable_confidence_head: bool | None = None,
    no_confidence_detach: bool | None = None,
    confidence_semantics: str | None = None,
    inj_gate_init: float | None = None,
    block_gate_bias_init: float | None = None,
    wakeup_dead_gates: bool | None = None,
    e2e_tv_weight: float | None = None,
    confidence_head_weight: float | None = None,
    confidence_target: str | None = None,
    ar_conf_rollout: bool | None = None,
    ar_conf_max_chunks: int | None = None,
    early_anchor_boost: float | None = None,
    early_anchor_window: int | None = None,
    reinit_mtp_fusion: bool | None = None,
    max_pos_offset: int | None = None,
    max_wall_min: float | None = None,
    warm_start_gdrive: str | None = None,
    gdrive_dest: str | None = None,
    no_warm_start: bool | None = None,
) -> None:
    raw_cfg = dict(
        preset=preset,
        run_id=run_id,
        steps=steps,
        eval_every=eval_every,
        save_every=save_every,
        val_samples=val_samples,
        lr=lr,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        lr_schedule=lr_schedule,
        lr_min_ratio=lr_min_ratio,
        lr_decay_steps=lr_decay_steps,
        allow_step_extension=allow_step_extension,
        resume_from_pre_decay=resume_from_pre_decay,
        extend_lr_scale=extend_lr_scale,
        extend_warmup_steps=extend_warmup_steps,
        teacher_batch=teacher_batch,
        anchor_batch=anchor_batch,
        seq_len=seq_len,
        chunk_blocks=chunk_blocks,
        loss_mode=loss_mode,
        argmax_ce_weight=argmax_ce_weight,
        teacher_top_k=teacher_top_k,
        teacher_top_p=teacher_top_p,
        ja_nothink_weight=ja_nothink_weight,
        ja_think_hf_id=ja_think_hf_id,
        ja_think_revision=ja_think_revision,
        en_think_hf_id=en_think_hf_id,
        en_own_weight=en_own_weight,
        en_think_revision=en_think_revision,
        code_think_hf_id=code_think_hf_id,
        code_own_weight=code_own_weight,
        code_think_revision=code_think_revision,
        math_think_hf_id=math_think_hf_id,
        math_own_weight=math_own_weight,
        math_think_revision=math_think_revision,
        seed=seed,
        optimizer=optimizer,
        optimizer_precision=optimizer_precision,
        muon_weight_decay=muon_weight_decay,
        muon_momentum=muon_momentum,
        muon_ns_steps=muon_ns_steps,
        adam_beta2=adam_beta2,
        new_module_lr_scale=new_module_lr_scale,
        dpace_target=dpace_target,
        select_metric=select_metric,
        paired_layers=paired_layers,
        gamma=gamma,
        mtp_fusion_mode=mtp_fusion_mode,
        causal_attn=causal_attn,
        enable_confidence_head=enable_confidence_head,
        no_confidence_detach=no_confidence_detach,
        confidence_semantics=confidence_semantics,
        inj_gate_init=inj_gate_init,
        block_gate_bias_init=block_gate_bias_init,
        wakeup_dead_gates=wakeup_dead_gates,
        e2e_tv_weight=e2e_tv_weight,
        confidence_head_weight=confidence_head_weight,
        confidence_target=confidence_target,
        ar_conf_rollout=ar_conf_rollout,
        ar_conf_max_chunks=ar_conf_max_chunks,
        early_anchor_boost=early_anchor_boost,
        early_anchor_window=early_anchor_window,
        reinit_mtp_fusion=reinit_mtp_fusion,
        max_pos_offset=max_pos_offset,
        max_wall_min=max_wall_min,
        warm_start_gdrive=warm_start_gdrive,
        gdrive_dest=gdrive_dest,
        no_warm_start=no_warm_start,
    )
    explicit_keys = {k for k, v in raw_cfg.items() if k != "preset" and v is not None}
    cfg = resolve_modal_config(raw_cfg, smoke=smoke, explicit_keys=explicit_keys)
    if dry_run:
        _print_dry_run(cfg, smoke=smoke)
        return
    remote_cfg = {k: v for k, v in cfg.items() if k != "preset"}
    if "HF_TOKEN" not in _LOCAL_SECRET_KEYS:
        raise RuntimeError("HF_TOKEN missing in environment and ~/.cache/huggingface/token; refusing to allocate GPU")
    if (not remote_cfg["no_warm_start"]) and remote_cfg["warm_start_gdrive"] and (not str(remote_cfg["warm_start_gdrive"]).startswith("/vol/")) and ("RCLONE_CONF_B64" not in _LOCAL_SECRET_KEYS):
        print("[modal] warning: RCLONE_CONF_B64 not set locally; assuming cached warm-start file already exists on Volume", flush=True)
    res = run_smoke.remote(**remote_cfg) if smoke else run_train.remote(**remote_cfg)
    print(f"[modal] finished: {res}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Modal RTX PRO 6000 Phase 5/6 config inspector / dry-run helper",
        argument_default=argparse.SUPPRESS,
    )
    ap.add_argument("--smoke", action="store_true", default=False)
    ap.add_argument("--dry-run", action="store_true", default=False)
    ap.add_argument(
        "--preset",
        choices=[
            "none",
            "phase6-compat",
            "phase6-l63-ablation",
            "phase6-angelspec",
            "phase6-c-compat",
            "phase6-c-angelspec",
        ],
        default="none",
    )
    ap.add_argument("--run-id")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--eval-every", type=int)
    ap.add_argument("--save-every", type=int)
    ap.add_argument("--val-samples", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--weight-decay", type=float)
    ap.add_argument("--warmup-steps", type=int)
    ap.add_argument("--lr-schedule", choices=["cosine", "wsd", "constant"])
    ap.add_argument("--lr-min-ratio", type=float)
    ap.add_argument("--lr-decay-steps", type=int)
    ap.add_argument("--allow-step-extension", action="store_true")
    ap.add_argument("--resume-from-pre-decay", action="store_true")
    ap.add_argument("--extend-lr-scale", type=float)
    ap.add_argument("--extend-warmup-steps", type=int)
    ap.add_argument("--teacher-batch", type=int)
    ap.add_argument("--anchor-batch", type=int)
    ap.add_argument("--seq-len", type=int)
    ap.add_argument("--chunk-blocks", type=int)
    ap.add_argument("--loss-mode")
    ap.add_argument("--argmax-ce-weight", type=float)
    ap.add_argument("--teacher-top-k", type=int)
    ap.add_argument("--teacher-top-p", type=float)
    ap.add_argument("--ja-nothink-weight", type=float)
    ap.add_argument("--ja-think-hf-id")
    ap.add_argument("--ja-think-revision")
    ap.add_argument("--en-think-hf-id")
    ap.add_argument("--en-own-weight", type=float)
    ap.add_argument("--en-think-revision")
    ap.add_argument("--code-think-hf-id")
    ap.add_argument("--code-own-weight", type=float)
    ap.add_argument("--code-think-revision")
    ap.add_argument("--math-think-hf-id")
    ap.add_argument("--math-own-weight", type=float)
    ap.add_argument("--math-think-revision")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--optimizer", choices=["adamw", "muon"])
    ap.add_argument("--optimizer-precision", choices=["fp32_master", "bf16"])
    ap.add_argument("--muon-weight-decay", type=float)
    ap.add_argument("--muon-momentum", type=float)
    ap.add_argument("--muon-ns-steps", type=int)
    ap.add_argument("--adam-beta2", type=float)
    ap.add_argument("--new-module-lr-scale", type=float)
    ap.add_argument("--dpace-target")
    ap.add_argument("--select-metric")
    ap.add_argument("--paired-layers")
    ap.add_argument("--gamma", type=int)
    ap.add_argument("--mtp-fusion-mode", choices=["slot0", "slot1", "broadcast"])
    ap.add_argument("--causal-attn", action=argparse.BooleanOptionalAction)
    ap.add_argument("--enable-confidence-head", action=argparse.BooleanOptionalAction)
    ap.add_argument("--confidence-detach", dest="no_confidence_detach", action="store_false")
    ap.add_argument("--no-confidence-detach", dest="no_confidence_detach", action="store_true")
    ap.add_argument("--confidence-semantics", choices=["conditional", "cumulative"])
    ap.add_argument("--inj-gate-init", type=float)
    ap.add_argument("--block-gate-bias-init", type=float)
    ap.add_argument("--wakeup-dead-gates", action=argparse.BooleanOptionalAction)
    ap.add_argument("--e2e-tv-weight", type=float)
    ap.add_argument("--confidence-head-weight", type=float)
    ap.add_argument("--confidence-target", choices=["overlap", "greedy"])
    ap.add_argument("--ar-conf-rollout", action=argparse.BooleanOptionalAction)
    ap.add_argument("--ar-conf-max-chunks", type=int)
    ap.add_argument("--early-anchor-boost", type=float)
    ap.add_argument("--early-anchor-window", type=int)
    ap.add_argument("--reinit-mtp-fusion", action=argparse.BooleanOptionalAction)
    ap.add_argument("--max-pos-offset", type=int)
    ap.add_argument("--max-wall-min", type=float)
    ap.add_argument("--warm-start-gdrive")
    ap.add_argument("--gdrive-dest")
    ap.add_argument("--warm-start", dest="no_warm_start", action="store_false")
    ap.add_argument("--no-warm-start", dest="no_warm_start", action="store_true")
    ns = ap.parse_args()
    ns_dict = vars(ns)
    smoke_flag = bool(ns_dict.pop("smoke", False))
    dry_run_flag = bool(ns_dict.pop("dry_run", False))
    if not dry_run_flag:
        print("Use 'modal run scripts/modal_train_phase5.py ...' to execute remotely, or pass --dry-run.", file=sys.stderr)
        sys.exit(2)
    explicit_keys = {k for k in ns_dict.keys() if k != "preset"}
    cfg = resolve_modal_config(ns_dict, smoke=smoke_flag, explicit_keys=explicit_keys)
    _print_dry_run(cfg, smoke=smoke_flag)
