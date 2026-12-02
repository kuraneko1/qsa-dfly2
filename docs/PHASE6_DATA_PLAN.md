# Phase 6 Data Plan — Own-Trajectory Multi-Domain & Mixed-Effort Distillation (`qsa-dfly2`)

**Primary Reviewer**: Opus 5.5 high (`claudeAgent` / `claude-opus-5-5` / `effort=high`)  
**Subagent Reviewer**: Hydrogen high (`antigravity` / `gemini-4-hydrogen` / `thought_level=high`)  
**Scope**: Repository `kuraneko1/qsa-dfly2` (data curation, `src/qsa_dfly2/data_v2.py`, `scripts/gen_domain_think_vllm.py`, and dataset gates before Modal Stage 6B/6C training).  
**Review Protocol**: All review findings, objections, and sign-offs are exchanged directly as GitHub PR comments.

---

## 1. Executive Summary & Root-Cause Diagnosis of Phase 5

Phase 5 (`runs/dfly2-p5/metrics.jsonl`, steps `0 -> 1500`) lifted overall speculative acceptance (`sampling_tau: 2.9917 -> 3.2926`, `greedy_tau: 3.1155 -> 3.3833` vs teacher oracle `5.2939`), leaving roughly **1.9 tokens/step of uncaptured oracle headroom** and exposing stark domain asymmetry:

| Domain | Step 0 `sampling_tau` | Step 1500 `sampling_tau` | Net Gain | Root Cause Diagnosis |
|---|---:|---:|---:|---|
| `math` | `3.6556` | `4.0399` | `+0.3843` | Strongest alignment; largely clean self-consistent math chains |
| `ja` | `2.7762` | `3.1316` | `+0.3554` | Own Qwen3.8-27B generated `ja` trajectories (`conv_own_ja`) lifted `ja` past `code` and `en` |
| `code` | `2.8295` | `3.0791` | `+0.2496` | Relied on external/mismatched distributions rather than on-policy Qwen3.8-27B completions |
| `en` | `2.7057` | `2.9199` | `+0.2142` | Weakest domain despite large token share — third-party English completions mismatch Qwen3.8-27B's thinking cadence and formatting |

Two critical empirical findings from Z170 diagnostics (`runs/dfly2-p5/bench_p5_diag.jsonl`, `runs/dfly2-p5/eval_gpu1.log`: overall `tau=2.796`, `47.73 tok/s`) directly shape Phase 6 data strategy:

1. **Why `ja` unexpectedly outperformed `en` and `code`**: `ja` benefited from own-model Qwen3.8-27B self-generated reasoning data (`conv_own_ja`), proving that **distributional on-policy match with Qwen3.8-27B's actual `<think>...</think>` phrasing** matters more than raw generic corpus volume.
2. **Why `low` vs `xhigh` behaved differently on Z170 — and why 4 separate training runs are NOT needed**:
   - Inspecting `Qwen/Qwen3.8-27B`'s official `chat_template.jinja` confirms the model supports **strictly 3 `reasoning_effort` levels**: `xhigh` (default, injects `"Reasoning effort is set to xhigh..."`), `medium` (empty system instruction), and `low` (injects `"Reasoning effort is set to low..."`), plus `enable_thinking=False` (`NoThink`, emitting `<think>\n\n</think>\n\n`). There is **no `high` tier** in the template (any other value hits `raise_exception`).
   - On `math_think_14` (`bench_p5_diag.jsonl`), the apparently high `tau=3.803` (`65.11 tok/s`) under `low` (`p5_q4_v2`) vs `xhigh` (`tau=2.008–2.065`) was **not genuine stronger reasoning drafting**: `math_think_14_low` entered an EOS repetition loop (`first_eos=66/256`, failing to stop cleanly on `<|im_end|>`), where trivially repeating EOS tokens artificially inflated mean accepted length. By contrast, on non-looping `ja_think_00` (`first_eos=None/256`), `xhigh` (`default=1.762`, `th0=2.090`, `th15=2.016`) slightly **beat** `low` (`default=1.723`, `th0=1.917`).
   - Because DFly2 trains by **full-distribution distillation (KL + TV / E2E-TV)** rather than memorizing a single deterministic 1-best token per prompt, we do **not** need four separate models (`greedy`, `low`, `medium`, `xhigh`). Instead, one unified run combining mixed-effort prompting, `NoThink` coverage, and a controlled greedy trajectory fraction (`--greedy-ratio 0.10-0.15`) trains a single drafter across every deployment regime.

---

## 2. Codebase Changes Already Landed (Baseline for This Plan)

The following Phase 6 data infrastructure is already implemented and covered by `pytest` (`59 passed`, including `tests/test_phase6_angelspec.py`):

- **`src/qsa_dfly2/data_v2.py`**:
  - Extracted generic `conv_own_think()` from `conv_own_ja()` (preserving `conv_own_ja` backward compatibility) to ingest own-model generated thinking datasets uniformly across languages/domains.
  - Extended `make_sources` and `build_domain_streams` with optional overrides:
    - `en_think_hf_id` / `en_own_weight`
    - `code_think_hf_id` / `code_own_weight`
    - `math_think_hf_id` / `math_own_weight`
  - Extended `sample_anchors` with `early_boost` and `early_window` to overweight anchors near the start of generated responses (immediately after `<think>` and early prefix transitions, where Phase 5 under-sampled short/initial spans relative to long interiors).
- **`scripts/gen_domain_think_vllm.py`**:
  - New continuous vLLM V1 datagen pipeline covering `en`, `code`, `math`, and `ja`, reusing loop detectors, stream accounting, and upload helpers from `scripts/gen_ja_think_vllm.py`.
  - Adds `parse_effort_mix`, `pick_reasoning_effort`, `collect_domain_prompts`, and `render_prompt_for_effort`.
  - Default CLI configuration: `--mode think` (`think` / `nothink`), `--effort-mix "xhigh:0.55,medium:0.20,low:0.25"`, `--top-k 20`, `--quantization fp8`, and `--greedy-ratio` documented for recommended `0.10-0.15` hybrid greedy+sampling trajectory coverage.
- **`scripts/train_dfly2_online.py` & `scripts/modal_train_phase5.py`**:
  - Wired `--early-anchor-boost` and multi-domain `--*-think-hf-id` / own-weight flags cleanly into `resolve_modal_config`, `PHASE6_PRESETS`, and resume fingerprinting (maintaining legacy Phase 5 fingerprint compatibility when Phase 6 overrides are unset).

---

## 3. Data Strategy & Composition Design

### 3.1 Multi-Domain Own-Trajectory Refresh (`en` & `code` Priority)
To close the `en` (`2.9199`) and `code` (`3.0791`) deficit vs `math` (`4.0399`) and `ja` (`3.1316`):
1. **Primary hypothesis**: Replacing/blending external third-party `en` and `code` traces with self-generated Qwen3.8-27B trajectories via `scripts/gen_domain_think_vllm.py` eliminates teacher/reference formatting drift (step-by-step scaffolding, markdown/code fence conventions, tool/reasoning transitions, stop behavior).
2. **Domain weighting & stream routing**:
   - Use `en_think_hf_id` + `en_own_weight` and `code_think_hf_id` + `code_own_weight` in `data_v2.py` to ramp own-trajectory fraction cleanly alongside existing curated corpora without silent schema breaks.
   - Maintain balanced cross-domain mini-batches (`en`, `code`, `math`, `ja`) using length-sorted / balanced stream packing already tested in `tests/test_data_v2.py` (`test_sort_domains_by_length_and_equal_balance`, `test_p0_r2_pack_and_blend_80_20_ratio`).

### 3.2 Unified Effort Conditioning (`xhigh` / `medium` / `low` / `NoThink`)
- Default generation mix: **`xhigh:0.55,medium:0.20,low:0.25`** in `think` mode, paired with existing `NoThink` allocation (`ja_nothink_weight` / `--mode nothink`).
- Rationale:
  - `xhigh` (`55%`): Primary complex reasoning mode (`default` template setting when users do not override effort); captures deep multi-step chains and self-correction phrases.
  - `low` (`25%`): Teaches concise thinking transitions, faster exit to `</think>`, and clean `<|im_end|>` termination — directly preventing uncalibrated `low` loop regimes like `math_think_14_low`.
  - `medium` (`20%`): Covers the empty-system-instruction template branch so the drafter never relies on the explicit `"Reasoning effort is set to ..."` system string as a crutch.
  - `NoThink`: Preserves immediate `<think>\n\n</think>\n\n` prefill transition accuracy for latency-sensitive short queries.

### 3.3 Hybrid Trajectory Sampling (`T=1.0` + `greedy_ratio=0.10-0.15`)
- Pure `T=1.0` trajectory generation covers rich branching probabilities for sampling decoding (`T=1.0, top_k=20`), whereas deployed Z170 benchmarks frequently evaluate greedy (`T=0`) or low-temperature decoding.
- Generating `10–15%` of trajectories greedily (`--greedy-ratio 0.10` to `0.15`) exposes the drafter to the exact `T=0` teacher prefix manifold (especially repetitive syntax in `code` and canonical phrasing in `en`) while retaining `85–90%` `T=1.0` coverage for entropy/distribution fidelity.
- Note for joint review with Training Plan: this pairs directly with KL + E2E-TV (+ optional mild `argmax_ce_weight`) rather than high-weight hard CE that would crush non-greedy calibration.

### 3.4 Early-Token Anchor Focusing (`early_boost`)
- In long `<think>` chains (thousands of tokens), uniform random anchor sampling rarely visits the first `16–64` generated tokens of `<think>` and early formatting tokens.
- Yet an early miss at slot `0..5` breaks speculative momentum from the very first generation step.
- Setting `early_boost` (e.g., `0.25` via `--early-anchor-boost`) inside `sample_anchors(..., early_boost, early_window)` guarantees structured coverage of opening generation spans without starving deep-context positions.

---

## 4. Data Generation, Decontamination & Validation Gates

Before feeding newly generated `en` / `code` / `ja` / `math` shards into Stage 6B/6C Modal runs:

1. **EOS & Repetition Loop Filtering**:
   - Reuse and audit `gen_ja_think_vllm.py` loop detectors (`test_loop_detectors` in `tests/test_gen_ja_think.py`) across **all** generated domains, explicitly logging reject counts for repetitive n-gram loops and multi-EOS emission.
   - Verify generated traces terminate cleanly with `<|im_end|>` rather than trailing max-length cutoffs inside unbroken loops.
2. **Held-Out Split & Anti-Leakage Decontamination**:
   - Preserve deterministic `~1%` hash-based held-out split (`test_heldout_is_stable_and_about_one_percent`).
   - Run exact & normalized prompt decontamination checking all datagen prompt pools (`collect_domain_prompts`) against local Z170 eval prompts (`math_think_14`, `ja_think_00`, `code`, `en` benchmark prompts) and between training vs held-out shards.
3. **Tokenization & Anchor Mask Integrity**:
   - Enforce `doc_to_row` completion-masking invariants (`test_encode_chat_masks_only_the_completion`, `test_doc_to_row_rejects_fragmented_or_unanchored_masks`, `test_p0_3_build_anchor_pools_doc_and_horizon_masking`).
   - Verify `render_prompt_for_effort` reproduces the exact Jinja chat template bytes for `xhigh`, `medium`, `low`, and `nothink`.
4. **Hard Pre-Training Acceptance Gate**:
   - Reject any shard where: (a) actual effort proportions deviate >5% from target `0.55 / 0.20 / 0.25`, (b) truncation/loop rejection rate exceeds budget without root-cause inspection, (c) held-out teacher cross-entropy or domain length histograms show anomalous spikes, or (d) any prompt overlaps held-out eval suites.

---

## 5. Open Design Questions for Review (Opus 5.5 high & Hydrogen high)

1. **Effort Mix Calibration**: Is `xhigh:0.55,medium:0.20,low:0.25` plus existing `NoThink` weight right, or does the absence of an instruction string in `medium` require more/less than `20%` weight? Should effort tags also be logged per-domain in validation (`tau_xhigh`, `tau_low`, `tau_nothink`)?
2. **Greedy Ratio vs Training Loss Interaction**: Between `--greedy-ratio 0.10-0.15` at datagen time vs pure `T=1.0` trajectories + `argmax_ce_weight` at training time, what combination avoids biasing the draft head's sampling distribution while maximizing greedy `tau`?
3. **Early Anchor Window & Schedule**: What `early_window` size and `--early-anchor-boost` magnitude (and potential decay across Stage 6C) best balance opening-token cold-start accuracy vs long-context KV cache utilization?
4. **En & Code Prompt Diversity**: What prompt-source bottlenecks or sequence-length biases could limit `collect_domain_prompts` for `en` and `code` (e.g., short chat vs multi-file/agentic code context matching AngelSpec's CodeSpan/Agentic workloads)?
