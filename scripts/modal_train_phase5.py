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
        "pip install --no-cache-dir -c /tmp/torch-constraints.txt "
        "--extra-index-url https://download.pytorch.org/whl/cu128 "
        "--only-binary=:all: causal-conv1d || true"
    )
    .run_commands(
        "python3 -c '"
        "import torch, torchao, accelerate, transformers, datasets, safetensors, fla; "
        "from torchao.float8 import Float8LinearConfig, convert_to_float8_training; "
        "from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, quantize_; "
        "assert (torch.version.cuda or \"\").startswith(\"12.8\"), f\"unexpected cuda {torch.version.cuda}\"; "
        "arches = torch.cuda.get_arch_list() or (getattr(torch._C, \"_cuda_getArchFlags\", lambda: \"\")() or \"\").split(); "
        "assert any(\"120\" in a or \"12.0\" in a for a in arches), f\"missing sm_120 in {arches}\"; "
        "print(\"MODAL_IMAGE_DEPS_OK\", torch.__version__, \"torchao\", torchao.__version__, "
        "\"cuda\", torch.version.cuda, arches, \"accel\", accelerate.__version__, \"tf\", transformers.__version__)'"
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


def _summarize_run_result(
    out_dir: Path,
    run_id: str,
    requested_steps: int,
    train_steps_observed: int,
    is_smoke: bool,
) -> dict:
    manifest_path = out_dir / "manifest.json"
    summary: dict = {}
    if manifest_path.is_file():
        summary = json.loads(manifest_path.read_text(encoding="utf-8")).get("summary", {})
    final_status = str(summary.get("status", "unknown"))
    completed_step = int(summary.get("completed_step", -1))
    best_step = int(summary.get("best_step", -1))
    best_tau = summary.get("best_tau")
    result = {
        "run_id": run_id,
        "requested_steps": requested_steps,
        "completed_step": completed_step,
        "steps_trained_this_call": train_steps_observed,
        "best_step": best_step,
        "best_tau": best_tau,
        "out_dir": str(out_dir),
        "status": final_status,
    }
    if is_smoke:
        if final_status != "done" or completed_step < requested_steps:
            raise RuntimeError(f"Smoke run incomplete: {result}")
        if train_steps_observed <= 0:
            raise RuntimeError(
                f"Smoke run trained 0 new steps (completed checkpoint already exists under {out_dir}; "
                f"use a fresh --run-id): {result}"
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


def _execute_train(
    run_id: str = "dfly2-p5",
    steps: int = 1500,
    eval_every: int = 100,
    save_every: int = 250,
    val_samples: int = 32,
    lr: float = 8e-5,
    weight_decay: float = 0.01,
    warmup_steps: int = 80,
    teacher_batch: int = 2,
    anchor_batch: int = 128,
    chunk_blocks: int = 128,
    loss_mode: str = "topk",
    teacher_top_k: int = 0,
    teacher_top_p: float = 1.0,
    ja_nothink_weight: float = 0.0,
    ja_think_hf_id: str = "higa2515/ja-think-qwen38-27b",
    ja_think_revision: str = "",
    seed: int = 5001,
    optimizer_precision: str = "fp32_master",
    dpace_target: str = "overlap",
    select_metric: str = "sampling_tau",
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
        if not is_smoke and not resume_ckpt.exists() and (out_dir / "best.safetensors").exists():
            raise RuntimeError(
                f"Refusing to overwrite existing {out_dir / 'best.safetensors'} without {resume_ckpt}; "
                f"choose a new --run-id or clean {out_dir} first."
            )
        if not no_warm_start and not resume_ckpt.exists():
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
            "--seq-len", "8192",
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
            "--argmax-ce-weight", "0.0",
            "--teacher-temp", "1.0",
            "--teacher-top-k", str(teacher_top_k),
            "--teacher-top-p", str(teacher_top_p),
            "--domain-loss-balance", "equal",
            "--ja-nothink-weight", str(ja_nothink_weight),
            "--ja-think-hf-id", ja_think_hf_id,
            "--ja-think-revision", ja_think_revision,
            "--optimizer-precision", optimizer_precision,
            "--select-metric", select_metric,
            "--eval-temperature", "1.0",
            "--eval-top-k", "20",
            "--eval-top-p", "0.95",
            "--eval-draft-vocab", "/app/configs/draft_vocab/draft_vocab_48k_v2.txt",
            "--fp8-teacher",
            "--fp8-teacher-granularity", "per_row",
            "--fp8-drafter",
            "--lr", str(lr),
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
        if resume_ckpt.exists():
            cmd.extend(["--resume", str(resume_ckpt)])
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
                    if "[step " in line and "] loss=" in line:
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
        return _summarize_run_result(
            out_dir=out_dir,
            run_id=run_id,
            requested_steps=steps,
            train_steps_observed=train_steps_observed,
            is_smoke=is_smoke,
        )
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
) -> tuple[str, int, int, int, int, int, float]:
    if smoke:
        if run_id == "dfly2-p5":
            run_id = "dfly2-p5-smoke"
        if steps == 1500:
            steps = 20
        if eval_every == 100:
            eval_every = 10
        if save_every == 250:
            save_every = 20
        if val_samples == 32:
            val_samples = 16
        if warmup_steps == 80:
            warmup_steps = 10
        if max_wall_min < 0.0:
            max_wall_min = 35.0
    elif max_wall_min < 0.0:
        max_wall_min = 330.0
    return run_id, steps, eval_every, save_every, val_samples, warmup_steps, max_wall_min


def _print_dry_run(cfg: dict, smoke: bool) -> None:
    est_hours = (cfg["steps"] * 7.0) / 3600.0
    est_usd = est_hours * EST_TOTAL_USD_PER_HR
    timeout_min = 45 if smoke else 360
    compile_note = " + ~$0.12 warm compile (~2m)" if cfg["steps"] <= 50 else " (incl. ~2m compile)"
    print("=== Modal Phase 5 RTX-PRO-6000 Dry-Run Config ===")
    print(f"APP / VOLUME      : {APP_NAME} / {VOLUME_NAME} -> /vol")
    print(f"GPU / CONTAINER   : RTX-PRO-6000 + 4vCPU + 32GiB (~${EST_TOTAL_USD_PER_HR:.2f}/hr = ${RTX_PRO_6000_GPU_USD_PER_HR:.2f} GPU + ${CONTAINER_OVERHEAD_USD_PER_HR:.2f} CPU/RAM)")
    print(f"TIMEOUT / WALLCAP : modal timeout={timeout_min}m | trainer --max-wall-min={cfg['max_wall_min']:.0f}m")
    print(f"RUN_ID / STEPS    : {cfg['run_id']} / {cfg['steps']} (eval_every={cfg['eval_every']}, save_every={cfg['save_every']}, val_samples={cfg['val_samples']}, seed={cfg['seed']})")
    print(f"OPT / LR / WD     : lr={cfg['lr']}, wd={cfg['weight_decay']} (no_decay norms/bias/gates/mask), warmup={cfg['warmup_steps']}, opt_prec={cfg['optimizer_precision']}")
    print(f"BATCHING          : teacher_batch={cfg['teacher_batch']}, anchor_batch={cfg['anchor_batch']}, chunk_blocks={cfg['chunk_blocks']}, 1024 anchors/seq")
    print(f"DATA_MIX          : v2 (Thinking-ON, ja_think={cfg['ja_think_hf_id']}@{cfg['ja_think_revision'] or 'main'}, ja_nothink_weight={cfg['ja_nothink_weight']}, max_pos_offset={cfg['max_pos_offset']})")
    print(f"LOSS / EVAL       : {cfg['loss_mode']} dpace_target={cfg['dpace_target']} t_topk={cfg['teacher_top_k']} t_topp={cfg['teacher_top_p']} | select={cfg['select_metric']} (T=1.0 k=20 p=0.95)")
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
    run_id: str = "dfly2-p5",
    steps: int = 1500,
    eval_every: int = 100,
    save_every: int = 250,
    val_samples: int = 32,
    lr: float = 8e-5,
    weight_decay: float = 0.01,
    warmup_steps: int = 80,
    teacher_batch: int = 2,
    anchor_batch: int = 128,
    chunk_blocks: int = 128,
    loss_mode: str = "topk",
    teacher_top_k: int = 0,
    teacher_top_p: float = 1.0,
    ja_nothink_weight: float = 0.0,
    ja_think_hf_id: str = "higa2515/ja-think-qwen38-27b",
    ja_think_revision: str = "",
    seed: int = 5001,
    optimizer_precision: str = "fp32_master",
    dpace_target: str = "overlap",
    select_metric: str = "sampling_tau",
    reinit_mtp_fusion: bool = False,
    max_pos_offset: int = 0,
    max_wall_min: float = -1.0,
    warm_start_gdrive: str = "gdrive:qsa-dfly2-archive/dfly2-p4/best.safetensors",
    gdrive_dest: str = "",
    no_warm_start: bool = False,
) -> None:
    run_id, steps, eval_every, save_every, val_samples, warmup_steps, max_wall_min = _resolve_params(
        smoke, run_id, steps, eval_every, save_every, val_samples, warmup_steps, max_wall_min,
    )
    cfg = dict(
        run_id=run_id,
        steps=steps,
        eval_every=eval_every,
        save_every=save_every,
        val_samples=val_samples,
        lr=lr,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        teacher_batch=teacher_batch,
        anchor_batch=anchor_batch,
        chunk_blocks=chunk_blocks,
        loss_mode=loss_mode,
        teacher_top_k=teacher_top_k,
        teacher_top_p=teacher_top_p,
        ja_nothink_weight=ja_nothink_weight,
        ja_think_hf_id=ja_think_hf_id,
        ja_think_revision=ja_think_revision,
        seed=seed,
        optimizer_precision=optimizer_precision,
        dpace_target=dpace_target,
        select_metric=select_metric,
        reinit_mtp_fusion=reinit_mtp_fusion,
        max_pos_offset=max_pos_offset,
        max_wall_min=max_wall_min,
        warm_start_gdrive=warm_start_gdrive,
        gdrive_dest=gdrive_dest,
        no_warm_start=no_warm_start,
    )
    if dry_run:
        _print_dry_run(cfg, smoke=smoke)
        return
    if "HF_TOKEN" not in _LOCAL_SECRET_KEYS:
        raise RuntimeError("HF_TOKEN missing in environment and ~/.cache/huggingface/token; refusing to allocate GPU")
    if (not no_warm_start) and warm_start_gdrive and (not warm_start_gdrive.startswith("/vol/")) and ("RCLONE_CONF_B64" not in _LOCAL_SECRET_KEYS):
        print("[modal] warning: RCLONE_CONF_B64 not set locally; assuming cached warm-start file already exists on Volume", flush=True)
    res = run_smoke.remote(**cfg) if smoke else run_train.remote(**cfg)
    print(f"[modal] finished: {res}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Modal RTX PRO 6000 Phase 5 config inspector / dry-run helper")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run-id", default="dfly2-p5")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--val-samples", type=int, default=32)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=80)
    ap.add_argument("--teacher-batch", type=int, default=2)
    ap.add_argument("--anchor-batch", type=int, default=128)
    ap.add_argument("--chunk-blocks", type=int, default=128)
    ap.add_argument("--loss-mode", default="topk")
    ap.add_argument("--teacher-top-k", type=int, default=0)
    ap.add_argument("--teacher-top-p", type=float, default=1.0)
    ap.add_argument("--ja-nothink-weight", type=float, default=0.0)
    ap.add_argument("--ja-think-hf-id", default="higa2515/ja-think-qwen38-27b")
    ap.add_argument("--ja-think-revision", default="")
    ap.add_argument("--seed", type=int, default=5001)
    ap.add_argument("--optimizer-precision", choices=["fp32_master", "bf16"], default="fp32_master")
    ap.add_argument("--dpace-target", default="overlap")
    ap.add_argument("--select-metric", default="sampling_tau")
    ap.add_argument("--reinit-mtp-fusion", action="store_true")
    ap.add_argument("--max-pos-offset", type=int, default=0)
    ap.add_argument("--max-wall-min", type=float, default=-1.0)
    ap.add_argument("--warm-start-gdrive", default="gdrive:qsa-dfly2-archive/dfly2-p4/best.safetensors")
    ap.add_argument("--gdrive-dest", default="")
    ap.add_argument("--no-warm-start", action="store_true")
    ns = ap.parse_args()
    if not ns.dry_run:
        print("Use 'modal run scripts/modal_train_phase5.py ...' to execute remotely, or pass --dry-run.", file=sys.stderr)
        sys.exit(2)
    r_id, st, ev, sv, vs, wu, mw = _resolve_params(
        ns.smoke, ns.run_id, ns.steps, ns.eval_every, ns.save_every, ns.val_samples, ns.warmup_steps, ns.max_wall_min,
    )
    cfg = vars(ns) | {
        "run_id": r_id, "steps": st, "eval_every": ev, "save_every": sv,
        "val_samples": vs, "warmup_steps": wu, "max_wall_min": mw,
    }
    _print_dry_run(cfg, smoke=ns.smoke)
