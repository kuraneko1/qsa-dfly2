# Phase 6 Architecture & Z170 Engine Plan (`qsa-dfly2` + Deferred `~/Strata-dfly2`)

**Primary Reviewer**: Opus 5.5 high (`claudeAgent` / `claude-opus-5-5` / `effort=high`)  
**Subagent Reviewer**: Hydrogen high (`antigravity` / `gemini-4-hydrogen` / `thought_level=high`)  
**Scope**: Repository `kuraneko1/qsa-dfly2` (`src/qsa_dfly2/model.py`, `src/qsa_dfly2/fast_ops.py`) and planned Z170 C++ engine changes (`~/Strata-dfly2` — **blueprint only; zero C++ edits in this PR**).  
**Review Protocol**: All review findings, objections, and sign-offs are exchanged directly as GitHub PR comments.

---

## 1. Executive Summary & AngelSpec Gap Diagnosis

Evaluating Phase 5 (`runs/dfly2-p5/best.safetensors` & Z170 `eval_gpu1.log`) against `Tencent/AngelSpec` (`https://github.com/Tencent/AngelSpec` README reference tables: `Hy4 flash` 5 layers: Long `3.63 / 3.46`, Agentic `4.11 / 3.88`, ALB `5.41 / 5.22`, CodeSpan 64K `4.12 / 4.03`; `GLM-5.3`: Long `3.85 / 3.36`, Agentic `4.03 / 3.68`, ALB `5.49 / 4.77`; `DS-V4.1`: Long `3.74 / 3.32`, Agentic `4.06 / 3.75`) exposes why DFly2's current Z170 acceptance (`tau=2.796`, `47.73 tok/s`) trails AngelSpec-class drafters:

1. **Starved / Near-Dead Gates in Phase 5 (`runs/dfly2-p5/best.safetensors`, 51 tensors, 1405.4M params)**:
   - `inj_gate`: `rms=0.01394`, `mean=+0.00010` (learned signed per-channel pattern compressed by Adam step-size limits)
   - `correction.block_gate_bias`: `rms=0.00250` (dormant partly due to double zero-initialization of `block_gate.weight=0` and `o_proj.weight=0`)
   - `correction.block_gate.weight`: `rms=0.00441`
   - `correction.o_proj.weight`: `rms=0.00605` (grew to ~80% of standard fan-in `6144` init std `~0.0074`, i.e., active)
   - `mask_emb`: `rms=0.02032`
2. **Shallow & Top-Blind Paired Layer Placement**:
   - Qwen3.8-27B is a hybrid `64`-layer model (`48` GDN + `16` QSA layers; every `l % 4 == 3` is a QSA layer, so `[47, 51, 55, 59, 63]` map cleanly to QSA KV indices `[11, 12, 13, 14, 15]` with zero GDN adapters needed).
   - Phase 5 / M15 C++ extracted only **3 paired layers** (`[51, 55, 59]` = `kc[12], kc[13], kc[14]`), omitting **Layer 63** (`kc[15]`, immediately before `lm_head`).
   - AngelSpec reference configs (`Tencent/AngelSpec` `dfly2_hy_v4_flash_draft_config.json`, `dfly2_glm53_flash_draft_config.json`) use **5 paired layers**, larger blocks (`dflash_block_size: 7..8`), `enable_hidden_correction: true`, `dflash_causal_attn: true`, and `enable_confidence_head: true` (`AcceptRatePredictor`).
3. **Baseline & Engine Caveats (`~/Strata-dfly2/engine/src/qsa27b/`)**:
   - Re-baselining P5 with strict first-EOS stopping (`<|im_end|>`) is mandatory because `math_think_14` forced fixed 256 tokens past early EOS (token `28` for `xhigh`, token `66` for `low`), invalidating raw comparisons.

---

## 2. Three-Arm Architecture Implemented in `src/qsa_dfly2/model.py` & Presets

### Track A — `phase6-compat` (Drop-in Engine-Compatible Upgrade)
- Keeps the 3-layer paired geometry (`[51, 55, 59]`, `gamma=5`) and default `DFly2Config` schema **100% `strict=True` weight-compatible** with Phase 5 checkpoints.

### Layer-63 Isolation Arm — `phase6-l63-ablation` (`[51, 55, 59, 63]`, `gamma=5`, `slot0`)
- Cheap 4-layer ablation isolating the effect of tapping **Layer 63** (`kc[15]`) independently of changing `gamma`, fusion, `causal_attn`, or confidence head.

### Track B — `phase6-angelspec` (5-Layer AngelSpec-Parity Architecture)
Extends `DFly2Config` and `DFly2Drafter` (starting from clean target-copied init + FP32-master Muon; partial 3L->5L warm-start is intentionally disabled):
- **5-Layer Coverage Including Final Layer**: `[47, 51, 55, 59, 63]` (`kc[11..15]`) with `gamma=6` (`block_size=7`: 1 anchor + 6 draft tokens; `~2.15B` params vs `1.41B` 3L). `context_corr_layer_idx` resolves `-1` to the final paired layer (`4`, Layer 63). `parse_paired_layers` validates `0 <= l <= 63`, `l % 4 == 3`, and strictly increasing order at startup.
- **MTP Fusion & Gate Wakeup (`mtp_fusion_mode`, `inj_gate_init`, `block_gate_bias_init`)**: Supports `slot0` / `slot1` / `broadcast` (`inj_mask_gate`). `wakeup_dead_gates()` now rescales **sign-preservingly** when existing RMS exceeds `1e-4` and inspects **only active `block_gate_bias` columns `[:, 1 : 1 + cfg.gamma]`** (matching `weight_health_stats()`).
- **Intra-Block Attention Toggle (`causal_attn`)**: `_gqa_sdpa` supports folded `[B, 1, l_q, kv_len]` masks; `phase6-angelspec` sets `causal_attn=True` (A/B testable via `--no-causal-attn` in Stage 6B as an inductive-bias toggle — note backbone mask slots never contain future ground-truth tokens and `IntraBlockCorrection` is already causal).
- **Calibrated Acceptance Predictor (`AcceptRatePredictor`, `confidence_semantics="conditional"`)**: Unified conditional probability $P(\text{accept}_k \mid \text{prefix}_{<k}\text{ accepted})$ across TF training, AR rollout BCE (`compute_ar_confidence_loss` with `data_ids` / `cont` masking via `compute_observable_confidence_targets`), validation `ar_greedy_chain_metrics`, and C++ metadata export (`save_weights(..., metadata=build_checkpoint_metadata(cfg))`).
- **Intra-Block AR Rollout (`DFly2Drafter.rollout_autoregressive()`)**: Runs parallel `forward_block` once and executes autoregressive `IntraBlockCorrection.forward_slot` over the drafter's own predicted tokens within the single block, matching serving-time drafting inside a round.

---

## 3. Z170 C++ Inference Engine Upgrade Blueprint (`~/Strata-dfly2` — Tracked Separately)

> [!IMPORTANT]
> **Parity Contract & Isolation**: Python checkpoints export explicit `.safetensors` `__metadata__` (`paired_layers`, `gamma`, `context_corr_layer_idx`, `mtp_fusion_mode`, `causal_attn`, `enable_confidence_head`, `confidence_semantics`). Keep gates (`inj_gate`, `inj_mask_gate`, `block_gate_bias`) and `confidence_head.proj` **unquantized (FP32/FP16)**. Execute `confidence_head` on pre-`out_norm` slot hidden states *before* `lm_head` GEMV so early stops save the vocabulary projection. Require Python↔C++ golden-tensor parity (including short `<2048` masked contexts and `causal_attn`) and EOS-guarded P5 re-baselining on `CUDA_VISIBLE_DEVICES=1` before promoting 5-layer Track B weights.

### 3.1 Verification & Latency Breakeven Contract
Moving from 3L/`gamma=5` (`1.41B`) to 5L/`gamma=6` (`2.15B`) raises both draft cost (~`+53%` weights plus step-6 projection) and verification logits/commit cost. Measured Z170 GPU 1 target-verify latency (`--bench-tg 999`) confirms `T=6: 60.8ms QSA / 61.9ms MLA`, `T=7 (gamma=6): 69.9ms QSA / 71.1ms MLA`, and `T=8 (gamma=7): 82.5ms QSA / 83.7ms MLA`, making `gamma=6` (`T=7`) the measured latency sweet spot before promoting Stage 6B/6C `ar_greedy_tau` gains. Also align `dfly2_drafter.cuh` with exported `confidence_semantics` (`"conditional"` vs `"cumulative"`) and run PyTorch↔C++ numerical parity for `causal_attn` before shipping Track B checkpoints.

---

## 4. Open Design Questions for Review (Opus 5.5 high & Hydrogen high)

1. **Paired Layer Placement on Hybrid GDN + QSA (`64` layers)**: Given Qwen3.8-27B alternates `48` GDN and `16` QSA layers, is `[47, 51, 55, 59, 63]` optimal (concentrated in the upper semantic/prediction stack), or should a lower/broader spread (e.g., tapping earlier QSA layers alongside Layer 63) be tested in Stage 6B? And in C++, does tapping GDN vs QSA hidden states require separate projection adapters vs uniform RMSNorm?
2. **`causal_attn=True` vs Bidirectional Block Attention**: Should `phase6-angelspec` commit strictly to `causal_attn=True` (following AngelSpec `dflash_causal_attn: true`), or A/B both in Stage 6B? Does causal intra-block masking hurt future-context compatibility inside a single verify block?
3. **`gamma=6` (`block_size=7`) vs `gamma=7` (`block_size=8`)**: Given Phase 5 `oracle_tau=5.2939`, is `gamma=6` the latency sweet spot on a single desktop GPU (Z170 GPU 1), or does `gamma=7` pay off once `AcceptRatePredictor` prunes low-confidence tails dynamically?
4. **Warm-Start vs Clean Init for 5-Layer Track B**: Does `load_drafter_warmstart` (partially loading 3-layer P5 into 5-layer Track B) accelerate convergence or introduce layer-scale mismatch with freshly initialized layers + `wakeup_dead_gates`?
5. **C++ Engine Risk Surface**: Which piece of the Z170 C++ blueprint (`MAX_DFLY2_LAYERS`, GDN vs QSA buffer tapping at Layer 63, quantized `block_gate`/correction kernels, or `AcceptRatePredictor`) presents the highest correctness or latency regression risk on `feat/qsa-mla-m14`?
