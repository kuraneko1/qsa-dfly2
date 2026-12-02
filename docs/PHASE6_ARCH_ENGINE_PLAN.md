# Phase 6 Architecture & Z170 Engine Plan (`qsa-dfly2` + Deferred `~/Strata-dfly2`)

**Primary Reviewer**: Opus 5.5 high (`claudeAgent` / `claude-opus-5-5` / `effort=high`)  
**Subagent Reviewer**: Hydrogen high (`antigravity` / `gemini-4-hydrogen` / `thought_level=high`)  
**Scope**: Repository `kuraneko1/qsa-dfly2` (`src/qsa_dfly2/model.py`, `src/qsa_dfly2/fast_ops.py`) and planned Z170 C++ engine changes (`~/Strata-dfly2` — **blueprint only; zero C++ edits in this PR**).  
**Review Protocol**: All review findings, objections, and sign-offs are exchanged directly as GitHub PR comments.

---

## 1. Executive Summary & AngelSpec Gap Diagnosis

Evaluating Phase 5 (`runs/dfly2-p5/best.safetensors` & Z170 `eval_gpu1.log`) against `Tencent/AngelSpec` exposes why DFly2's current Z170 acceptance (`tau=2.796`, `47.73 tok/s`) trails AngelSpec-class drafters (`Hy4 flash` 5 layers: Long `3.63 / 3.46`, Agentic `4.11 / 3.88`, ALB `5.41 / 5.22`, CodeSpan 64K `4.12 / 4.03`; `GLM-5.3`: Long `3.85 / 3.36`, Agentic `4.03 / 3.68`, ALB `5.49 / 4.77`; `DS-V4.1`: Long `3.74 / 3.32`, Agentic `4.06 / 3.75`):

1. **Starved / Near-Dead Gates in Phase 5 (`runs/dfly2-p5/best.safetensors`, 51 tensors, 1405.4M params)**:
   - `inj_gate`: `rms=0.01394`, `mean=+0.00010`
   - `correction.block_gate_bias`: `rms=0.00250`
   - `correction.block_gate.weight`: `rms=0.00441`
   - `correction.o_proj.weight`: `rms=0.00605`
   - `mask_emb`: `rms=0.02032`
   Zero/tiny initialization combined with unscaled BF16 AdamW updates left multi-layer hidden injection and `IntraBlockCorrection` nearly dormant.
2. **Shallow & Top-Blind Paired Layer Placement**:
   - Qwen3.8-27B is a hybrid `64`-layer model (`48` GDN + `16` QSA layers).
   - Phase 5 / current Z170 C++ engine extracts only **3 paired layers** — hardcoded `kc[12], kc[13], kc[14]` in `qsa27b_engine.cu:1583` — completely omitting **Layer 63** (the final layer immediately preceding `lm_head`).
   - AngelSpec's `dfly2_hy_v4_flash_draft_config.json` and `dfly2_glm53_flash_draft_config.json` instead use **5 paired layers**, larger draft blocks (`dflash_block_size: 7..8`), `mtp_fusion: slot0`, `enable_hidden_correction: true`, `dflash_causal_attn: true`, and `enable_confidence_head: true` (`AcceptRatePredictor`).
3. **Engine Blind Spots in `~/Strata-dfly2/engine/src/qsa27b/`**:
   - `dfly2_drafter.cuh` hardcodes `DFly2LayerWeights layers[3]`, `H=24, HKV=4, HD=256, N=5120, FF=17408, n_rot=64, gamma=5`.
   - Cost-model early stop (`draft_thresh=0.30f`) uses raw `softmax[d_tok]` entropy rather than a trained calibrated `confidence_head`, causing sub-optimal draft depth selection.
   - Verification lacked explicit EOS-repetition loop guards on `<|im_end|>`, permitting pathological runs such as `math_think_14_low` (`first_eos=66/256`, artificial `tau=3.803`).

---

## 2. Two-Track Architecture Implemented in `src/qsa_dfly2/model.py`

To avoid gating architecture discovery on C++ kernel rewrites while maintaining exact upgrade paths, `model.py` supports two clean tracks with full unit-test parity (`tests/test_phase6_angelspec.py`):

### Track A — `phase6-compat` (Drop-in Engine-Compatible Upgrade)
- Keeps the 3-layer paired geometry (`gamma=5`) and default `DFly2Config` schema **100% `strict=True` weight-compatible** with Phase 5 checkpoints and the untouched current Z170 C++ engine (`DFly2LayerWeights layers[3]`).
- Isolates the impact of `wakeup_dead_gates()`, Muon optimization, E2E-TV loss, and refreshed own-model data without waiting for any C++ modification.

### Track B — `phase6-angelspec` (5-Layer AngelSpec-Parity Architecture)
Extends `DFly2Config` and `DFly2Drafter` (all backward-compatible via config defaults):
- **5-Layer Coverage Including Final Layer**: Scales paired layers from 3 to 5 ending at Layer 63 (candidate baseline: `[47, 51, 55, 59, 63]`) with configurable `gamma=6` (`block_size=7`: 1 anchor + 6 draft tokens).
- **MTP Fusion & Gate Initialization (`mtp_fusion_mode`, `inj_gate_init`, `block_gate_bias_init`)**: Supports `broadcast` / `slot0` / legacy fusion patterns plus explicit non-dead initialization of `inj_gate`, `inj_mask_gate`, and `block_gate_bias`.
- **Causal Intra-Block Attention Toggle (`causal_attn`)**: `_gqa_sdpa` and `DFly2GQAAttention` support folded `[B, 1, l_q, kv_len]` attention masks so `causal_attn=True` (AngelSpec `dflash_causal_attn: true`) cleanly prevents future-slot leakage inside a block while preserving KV-context attention.
- **Calibrated Acceptance Predictor (`AcceptRatePredictor` / `enable_confidence_head`, `confidence_detach`)**: Lightweight head (`confidence_head`) predicting per-slot acceptance probability in `predict_confidence()`, decoupled optionally via `confidence_detach` so confidence calibration need not perturb draft logits.
- **Health & Rollout Primitives**:
  - `DFly2Drafter.wakeup_dead_gates()`: revives starved Phase 5 `inj_gate` / `block_gate_bias` when warm-starting.
  - `DFly2Drafter.weight_health_stats()`: logs tensor RMS/norm health of gates, correction projections, and confidence head across training.
  - `DFly2Drafter.rollout_autoregressive()`: executes true multi-step closed-loop block drafting on the drafter's own hidden/KV state, eliminating the train/eval gap of single-step teacher-forced validation (`ar_greedy_chain_metrics`).

---

## 3. Z170 C++ Inference Engine Upgrade Blueprint (`~/Strata-dfly2` — Plan Only)

> [!IMPORTANT]
> **Strict Isolation Constraint**: `~/Strata-dfly2` is currently on branch `feat/qsa-mla-m14` with 3 uncommitted files (`dfly2_drafter.cuh`, `qsa27b_engine.cu`, `qsa27b_kernels.cuh`). No edits to `~/Strata-dfly2` are permitted in this PR. Once Track B proves clear `ar_greedy_tau` superiority in Modal Stage 6B/6C, the follow-up engine PR will target `CUDA_VISIBLE_DEVICES=1` only (never GPU 0).

### 3.1 Required C++ Kernel & Engine Changes
1. **Dynamic Paired Layer Table (`dfly2_drafter.cuh`, `qsa27b_engine.cu:1583`)**:
   - Replace fixed `DFly2LayerWeights layers[3]` with `MAX_DFLY2_LAYERS = 8` and runtime `num_draft_layers` loaded from model metadata.
   - Replace hardcoded QSA cache tap `kc[12], kc[13], kc[14]` with a configurable layer-index mapping supporting mixed/final layers up to Layer 63 (verify exact QSA vs GDN hidden/KV buffer layout in `qsa27b_engine.cu` when Layer 63 is sampled).
2. **Parameterized `gamma` (`5 -> 6..7`) & Causal Intra-Block Mask (`qsa27b_kernels.cuh`)**:
   - Remove compile-time `gamma=5` assumptions in workspace scratchpad sizing and speculative verify batch layout (`block_size = gamma + 1`).
   - Mirror Python `_gqa_sdpa` `[B, 1, l_q, kv_len]` masking in `qsa27b_kernels.cuh` if `causal_attn=true` wins Track B A/B testing; assert bitwise/tolerance parity against PyTorch reference before benchmarking.
3. **Fusion & Gate Export Parity (`inj_mask_gate`, `mtp_fusion_mode`, `block_gate_bias`)**:
   - Update checkpoint export and `dfly2_drafter.cuh` loader to ingest `inj_mask_gate`, `mtp_fusion_mode` (`slot0` / `broadcast`), and `confidence_head` weights with explicit `quant_mode` tagging.
4. **Calibrated `AcceptRatePredictor` Integration**:
   - Replace heuristic `draft_thresh=0.30f` raw `softmax[d_tok]` thresholding with `confidence_head` cumulative survival stop rule: abort remaining draft steps early when predicted slot acceptance drops below hardware compute-to-verify breakeven threshold, while retaining adaptive fallback (`8..256`).
5. **EOS-Repetition Loop Guard in Verification / Benchmarking**:
   - Explicitly stop verification and metrics accumulation upon clean `<|im_end|>` emission (or bounded repetitive EOS detection) so EOS loops can never corrupt `tau` or stall generation loops.

### 3.2 Latency, Quantization & Compute Breakeven Model
- Moving from `3 layers, gamma=5` (`~47.73 tok/s` at `tau=2.796` on GPU 1) to `5 layers, gamma=6` increases drafter step cost proportionally unless balanced by quantization (keeping `dfly2_drafter.cuh` quant modes competitive) and earlier target-layer KV reuse.
- Breakeven condition on Z170 GPU 1: net tokens/sec improves only if `(tau_trackB / tau_trackA)` outpaces `(T_verify + T_draft_5L6) / (T_verify + T_draft_3L5)`. Stage 6B/6C Modal `ar_greedy_tau` + `oracle_tau` delta provides the gating estimate before writing C++ code.

---

## 4. Open Design Questions for Review (Opus 5.5 high & Hydrogen high)

1. **Paired Layer Placement on Hybrid GDN + QSA (`64` layers)**: Given Qwen3.8-27B alternates `48` GDN and `16` QSA layers, is `[47, 51, 55, 59, 63]` optimal (concentrated in the upper semantic/prediction stack), or should a lower/broader spread (e.g., tapping earlier QSA layers alongside Layer 63) be tested in Stage 6B? And in C++, does tapping GDN vs QSA hidden states require separate projection adapters vs uniform RMSNorm?
2. **`causal_attn=True` vs Bidirectional Block Attention**: Should `phase6-angelspec` commit strictly to `causal_attn=True` (following AngelSpec `dflash_causal_attn: true`), or A/B both in Stage 6B? Does causal intra-block masking hurt future-context compatibility inside a single verify block?
3. **`gamma=6` (`block_size=7`) vs `gamma=7` (`block_size=8`)**: Given Phase 5 `oracle_tau=5.2939`, is `gamma=6` the latency sweet spot on a single desktop GPU (Z170 GPU 1), or does `gamma=7` pay off once `AcceptRatePredictor` prunes low-confidence tails dynamically?
4. **Warm-Start vs Clean Init for 5-Layer Track B**: Does `load_drafter_warmstart` (partially loading 3-layer P5 into 5-layer Track B) accelerate convergence or introduce layer-scale mismatch with freshly initialized layers + `wakeup_dead_gates`?
5. **C++ Engine Risk Surface**: Which piece of the Z170 C++ blueprint (`MAX_DFLY2_LAYERS`, GDN vs QSA buffer tapping at Layer 63, quantized `block_gate`/correction kernels, or `AcceptRatePredictor`) presents the highest correctness or latency regression risk on `feat/qsa-mla-m14`?
