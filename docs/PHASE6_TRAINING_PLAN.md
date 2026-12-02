# Phase 6 Training Plan — Muon, E2E-TV, Confidence Calibration & Staged Modal Execution (`qsa-dfly2`)

**Primary Reviewer**: Astra high (`codex` / `gpt-6.2-astra` / `reasoningEffort=high`)  
**Subagent Reviewer**: Hydrogen high (`antigravity` / `gemini-4-hydrogen` / `thought_level=high`)  
**Scope**: Repository `kuraneko1/qsa-dfly2` (`src/qsa_dfly2/optim.py`, `src/qsa_dfly2/fast_ops.py`, `scripts/train_dfly2_online.py`, `scripts/modal_train_phase5.py`) and staged Modal + Z170 GPU 1 validation protocol.  
**Review Protocol**: All review findings, objections, and sign-offs are exchanged directly as GitHub PR comments.  
**Cost / Hardware Policy**: Zero paid Modal GPU runs are launched before review sign-off. Docker `image = (...)` in `scripts/modal_train_phase5.py` remains untouched to preserve build cache. Z170 GPU 0 is never touched (`CUDA_VISIBLE_DEVICES=1` only).

---

## 1. Executive Summary & Phase 5 Training Diagnosis

Phase 5 (`runs/dfly2-p5/metrics.jsonl`, steps `0 -> 1500`) improved `sampling_tau` (`2.9917 -> 3.2926`) and `greedy_tau` (`3.1155 -> 3.3833`), yet plateaued roughly `1.9` tokens below the teacher's `oracle_tau` (`5.2939`) and dropped to `tau=2.796` on Z170 (`eval_gpu1.log`, `47.73 tok/s`). Four coupled training bottlenecks explain the plateau:

1. **Optimizer Under-Conditioning & Dead Gates**: Unscaled BF16 AdamW left gating and correction matrices nearly frozen in `runs/dfly2-p5/best.safetensors` (`inj_gate rms=0.01394`, `correction.block_gate_bias rms=0.00250`, `correction.block_gate.weight rms=0.00441`, `correction.o_proj.weight rms=0.00605`, `mask_emb rms=0.02032`).
2. **Missing End-to-End Chain Objective (`E2E-TV`)**: Teacher-forced per-slot KL + DPACE weights do not directly penalize cumulative survival breakdown across tokens `0..gamma-1`. AngelSpec (`configs/vllm_hy_v4_dfly2_64k.yaml`, `vllm_glm53_flash_dfly2.yaml`) relies on **`dflash_e2e_tv_loss_weight: 1.0`** alongside `dflash_kl_loss_weight: 1.0` (`dpace_alpha: 0.5`) to optimize multi-token chain survival directly.
3. **Validation Mismatch**: Phase 5 model selection relied on single-step/teacher-forced metrics rather than true closed-loop **`rollout_autoregressive`**, hiding multi-step compounding drift until Z170 inference.
4. **Uniform Anchor & Missing Confidence Calibration**: No early-span focus (`early_anchor_boost`) and no trained `AcceptRatePredictor` (`dspark_confidence_head_alpha: 1.0`) for inference draft-depth pruning.

---

## 2. Implemented Phase 6 Training Upgrades

All core training mechanisms are implemented in code and verified locally on CPU (`pytest` + Modal `--dry-run` preset/override checks):

### 2.1 AngelSpec-Parity Muon + AdamW Hybrid (`src/qsa_dfly2/optim.py`)
- **`MasterWeightMuonAdamW`**: Maintains FP32 master weights alongside BF16 parameters so small orthogonalized updates never underflow in BF16.
- **`zeropower_via_newtonschulz5`**: 5-step Newton-Schulz orthogonalization (`cpu fp32` / `cuda bf16`) applied to eligible 2D matrices (`is_muon_matrix`), scaled by `adjust_lr_for_muon`.
- **Strict Resume State Verification**: `state_dict()` / `load_state_dict()` validate parameter names, shapes, Muon momentum buffers, non-null inner AdamW state, and **populated `exp_avg`/`exp_avg_sq` moment entries** on stepped checkpoints (`_step_count > 0`), loaded strictly on CPU (`map_location="cpu"`). Missing `config_fingerprint` is rejected unless `--allow-legacy-resume` is explicitly supplied, silent optimizer fallback requires `--allow-fresh-optimizer-on-resume`, and `build_resume_fingerprint` tracks `steps`, `val_pct`, `no_confidence_detach`, `{en,code,math}_think_revision`, LR/warmup/optimizer, and data mix/weights. Legacy `--adam-beta2` defaults remain `0.999` for non-preset runs (presets set `0.95`).

### 2.2 Gate Wakeup & Warmstart Policy (`model.py`, `train_dfly2_online.py`)
- `DFly2Drafter.wakeup_dead_gates()` + `--wakeup-dead-gates` uses **sign-preserving rescaling** on active parameters (`inj_gate`, `inj_mask_gate`, and active `block_gate_bias[:, 1:1+gamma]`) and refuses `--optimizer adamw --optimizer-precision bf16`. Step-0 validation logs **both** untouched `pre_wakeup` (`eval_tag="pre_wakeup"`) and `post_wakeup` (`eval_tag="post_wakeup"`) baselines separately.
- Partial 3L→5L warm-start is explicitly rejected (`load_drafter_warmstart` stays strictly shape-checked); Track B (`phase6-angelspec`) and 4L `phase6-l63-ablation` start cleanly from target-copied paired layers (`no_warm_start=True`).

### 2.3 Joint Loss Stack (`src/qsa_dfly2/fast_ops.py`, `train_dfly2_online.py`)
- **KL + DPACE + E2E-TV (`_lk_dpace_from_logits_lean`, `_topk_dpace_from_logits`, `fast_chunked_lk_dpace_loss`)**: Logs weighted per-component training scalars (`loss_lk_tv`, `loss_argmax_ce`, `loss_e2e_tv`, `loss_conf_bce`) in `metrics.jsonl`; controlled Stage 6B starts with `argmax_ce_weight=0.0` on all arms.
- **Unified Confidence Calibration (`compute_observable_confidence_targets`, `compute_ar_confidence_loss`)**: Guards against enabling confidence-head training without `--ar-conf-rollout` (`--allow-non-ar-confidence-head` override), unifies `conditional` target masking across rollout BCE and evaluation, and samples `--ar-conf-max-chunks 1` chunk per active domain.

### 2.4 Honest Validation, Step Accounting, Presets & Executable Restore Gate (`train_dfly2_online.py`, `modal_train_phase5.py`)
- Validation requires positive anchor counts (`val_anchors > 0`), reads worker `stats` safely under `stats_lock` (`snapshot_stats()`), pools raw `reached_acc_counts` / `reached_counts`, exports `.safetensors` `__metadata__` (via `DFly2Config.checkpoint_metadata()`, including offline `train_dfly2.py`), and logs complete `run_meta.json` fields.
- Docker `image = (...)` in `modal_train_phase5.py` remains byte-identical (`48d348233611...`); `resolve_modal_config` respects explicit overrides even under `--smoke` (e.g., `--smoke --warmup-steps 80` stays `80`); `_summarize_run_result` unconditionally requires `skipped_steps == 0`, `successful_steps >= requested_steps`, `best.safetensors`, `checkpoints/resume_state.pt`, and valid finite step-0 + step-N evals (plus `ar_conf_*` on Track B), followed by an executable fresh-subprocess `--verify-resume-parity` check.

---

## 3. Staged Execution Plan & Cost-Gated Progression

No full Modal run launches without user sign-off. Cost estimates below reflect the launcher's `7s/step` @ `$3.48/hr` baseline **before container startup / eval overhead**:

| Stage | Config / Preset | Steps | Est. Modal Compute Cost | Primary Goal | Go / No-Go Gate |
|---|---|---:|---:|---|---|
| **6A — Smoke** | `phase6-compat` + `phase6-angelspec` (`--smoke`) | `20` each (`eval_every=10, save_every=20`) | `~$0.27` (+compile/eval) | Verify CUDA BF16 Muon/FP8 numerics, zero skips, AR rollout metrics, and a real fresh-process `--resume` continuation check | `skipped_steps == 0`, `successful_steps == 20`, finite losses/grad norms, post-wakeup step-0 + step-20 evals, clean fresh-process resume parity |
| **6B — Controlled Pilots** | `phase6-compat` (`lr=1.5e-4, causal=False`) + `phase6-angelspec` (`5L, gamma=6, causal=True`) [+ `phase6-l63-ablation` 4L / `--no-causal-attn` A/B] | `150` each (`warmup=20, eval_every=25, save_every=75`) | `~$2.03` (2 arms; `+$1.02`/extra arm) | Isolate Layer 63, `causal_attn`, Muon + E2E-TV, and 5L `gamma=6` gains on identical fixed anchors | Positive paired document-bootstrap lower CI bound on common-depth `ar_greedy_tau` and positive pooled `ar_reached_acc` slope on slots `3..5` with reported denominators |
| **6C — Production Train** | Winning Track (+ pinned refreshed `en`/`code` own-think blend capped `<=0.6`/`0.7`, `ja_nothink=0.25`) | `1500` | `~$10.15` (+overhead) | Full convergence with fresh `run_id` (clean schedule, no Stage 6B LR jump) | Balanced gains across `en`, `code`, `math`, `ja`; held-out `ar_conf_brier < ar_conf_brier_base` |
| **6D — Z170 GPU 1 Eval** | Re-baselined P5 vs Phase 6 (`CUDA_VISIBLE_DEVICES=1`) | Inference bench | `$0` (local) | Measure real wall-clock `tok/s` & first-EOS-guarded `tau` across domains/efforts | Strictly beats EOS-guarded P5 baseline and `47.73 tok/s` / `tau=2.796` on identical prompts |

---

## 4. Risk Register & Mitigations

1. **Muon + Warmstart Shock on Pre-trained Track A**: High `lr=5e-4` Muon steps could overwrite Phase 5 attention/FFN representations before woken gates adapt.  
   *Mitigation*: Stage 6A checks loss spike & `ar_greedy_tau` retention vs step 0; tune warmup steps, `new_module_lr_scale`, or reduced base LR specifically for warm-started Track A if step-20 regression occurs.
2. **E2E-TV Gradient Domination vs KL/DPACE**: Equal `e2e_tv_weight=1.0` might over-focus late/unlikely slots or destabilize early logits when drafter logits are initially uniform.  
   *Mitigation*: Track per-loss component magnitudes separately (`kl`, `e2e_tv`, `conf_bce`, `argmax_ce`) in Stage 6A/6B logs; gate progression on stable loss ratios and calibration.
3. **`AcceptRatePredictor` Gradient Interference**: Backpropagating confidence BCE into hidden states could distort logits.  
   *Mitigation*: Compare `confidence_detach=True` (zero logit interference) vs joint training only if calibration stalls; evaluate `conf_mae` and `conf_brier` on held-out rollouts.
4. **False Positive Selection Metric Overfitting**: `ar_greedy_tau` on small held-out batches has higher variance than dense loss.  
   *Mitigation*: Pair `ar_greedy_tau` with fixed-seed `sampling_tau`, per-domain `en`/`code`/`math`/`ja` breakdown, and rolling EMA/top-K verification before promoting to Stage 6C.

---

## 5. Open Design Questions for Review (Astra high & Hydrogen high)

1. **Warmstart vs Cold Start Optimizer Policy**: When warm-starting `phase6-compat` from Phase 5 `best.safetensors`, should `MasterWeightMuonAdamW` use lower base `learning_rate` / longer warmup than cold-started `phase6-angelspec` (`lr=5e-4 -> 5e-5`, `muon_weight_decay=0.1`, `adam_beta2=0.95`), and what `new_module_lr_scale` safely wakes `inj_gate` & `block_gate_bias` without exploding early updates?
2. **Loss Schedule & `E2E-TV` Warmup**: Should `e2e_tv_weight=1.0` be active from step 0 or annealed after KL settles? Could `e2e_tv_weight` + `argmax_ce_weight` conflict on high-entropy `T=1.0` tokens?
3. **`ar_conf_rollout` Frequency & Cost**: Running closed-loop AR rollouts on every training step for `AcceptRatePredictor` adds forward cost. What rollout cadence / detach setting minimizes GPU overhead while keeping `conf_brier` well-calibrated?
4. **Stage 6B Sample Efficiency (`150 steps`)**: Is `150` steps enough to cleanly separate 3-layer Track A (warmstart) from 5-layer Track B (cold start or partial warmstart), or is Track B unfairly handicapped at step 150? What exact go/no-go threshold avoids abandoning Track B prematurely?
5. **Code & Numerics Audit of `optim.py`, `fast_ops.py`, `train_dfly2_online.py`, `modal_train_phase5.py`**: Identify any latent bugs in Newton-Schulz shape orientation (tall vs wide matrices), `adjust_lr_for_muon` scaling, FP32 master state restoration on resume, BF16 autocast dtype mismatches, or Modal CLI flag forwarding.
