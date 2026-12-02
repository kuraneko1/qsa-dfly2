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

Two critical empirical findings from separate Z170 diagnostic logs (`runs/dfly2-p5/eval_gpu1.log` reporting `tau=2.796`, `47.73 tok/s`, and `runs/dfly2-p5/bench_p5_diag.jsonl`, measured across different prompt configs before `--stop-eos` existed) directly shape Phase 6 data strategy:

1. **Why `ja` unexpectedly outperformed `en` and `code`**: `ja` benefited from own-model Qwen3.8-27B self-generated reasoning data (`conv_own_ja`), proving that **distributional on-policy match with Qwen3.8-27B's actual `<think>...</think>` phrasing** matters more than raw generic corpus volume.
2. **Why `low` vs `xhigh` behaved differently on Z170 — and why 4 separate training runs are NOT needed**:
   - Inspecting `Qwen/Qwen3.8-27B`'s official `chat_template.jinja` confirms the model supports **strictly 3 `reasoning_effort` levels**: `xhigh` (default, injects `"Reasoning effort is set to xhigh..."`), `medium` (empty system instruction), and `low` (injects `"Reasoning effort is set to low..."`), plus `enable_thinking=False` (`NoThink`, emitting `<think>\n\n</think>\n\n`). There is **no `high` tier** in the template (any other value hits `raise_exception`).
   - On `math_think_14` (`bench_p5_diag.jsonl`), **both** `xhigh` (`first_eos=28/256`) and `low` (`p5_q4_v2`, `tau=3.803` / `65.11 tok/s`, `first_eos=66/256`) emitted `<|im_end|>` early while the old benchmark forced a fixed 256 tokens without stopping at EOS. Generating past EOS turns the remainder of the sequence into trivial post-stop tokens that invalidate raw `math_think_14` numbers. On clean non-EOS-terminated `ja_think_00` (`first_eos=None/256`), `xhigh` (`default=1.762`, `th0=2.090`, `th15=2.016`) slightly beat `low` (`default=1.723`, `th0=1.917`), while on clean Z170 runs Phase 5 still trailed native MTP `k=3` across domains. Z170 C++ `--stop-eos` is now implemented (stopping EOS id `248046`), and clean baseline re-measurement is running before Stage 6B/6C comparisons.
   - Because DFly2 trains by **full-distribution distillation (KL + TV / E2E-TV)** rather than memorizing a single deterministic 1-best token per prompt, we do **not** need four separate models (`greedy`, `low`, `medium`, `xhigh`). Instead, one unified run combining mixed-effort prompting, `NoThink` coverage (`ja_nothink_weight=0.25` plus future own `en`/`code` NoThink slices), and a controlled greedy trajectory fraction (`--greedy-ratio 0.10` restricted to `low,medium,none`) trains a single drafter across every deployment regime.

---

## 2. Codebase Changes Landed & Hardened After PR #5 Review

- **`src/qsa_dfly2/data_v2.py`**:
  - Extracted generic `conv_own_think()` from `conv_own_ja()` (preserving `conv_own_ja` backward compatibility) to ingest own-model generated thinking **and `NoThink`** JSONL shards (`mode=="nothink"` does not require `has_think_close` and accepts `n_answer_tokens >= 1`).
  - Extended `make_sources` and `build_domain_streams` with optional overrides (`en_think_hf_id`/`en_own_weight`, `code_think_hf_id`/`code_own_weight`, `math_think_hf_id`/`math_own_weight`); fixed `_blend_own` so `own_weight <= 0.0` preserves the existing curated/agent/long-context sources instead of silently replacing `100%` of the domain.
  - Extended `sample_anchors` with `early_boost` and `early_window`, computing offsets relative to **each assistant turn start** (supporting multi-turn corpora such as `ukisai`) rather than only index 0 of the row.
- **`scripts/gen_domain_think_vllm.py`**:
  - Continuous vLLM V1 datagen pipeline covering `en`, `code`, `math`, and `ja`, reusing loop detectors and helpers from `scripts/gen_ja_think_vllm.py`.
  - Uses deterministic prompt-ID hashing for `pick_reasoning_effort` and `pick_is_greedy(..., greedy_efforts=("low", "medium", "none"))`, `decontaminate_prompts`, `clamp_max_tokens(prompt_len, max_tokens, max_model_len)` to avoid overflowing `max_model_len`, `--gdrive-dest none` / `--no-gdrive` for local pilots, and logs full effort/stop/loop/trunc/`>8192` counts plus `validate_manifest_gates` warnings in `manifest.json`.
- **`scripts/train_dfly2_online.py` & `scripts/modal_train_phase5.py`**:
  - Wired all `{en,code,math}_think_hf_id`, `*_own_weight`, `early_anchor_boost`, and `early_anchor_window` fields into `build_resume_fingerprint`, exposed `stream.stats` document truncation counts inside validation `metrics.jsonl` (`data_stats`), set `ja_nothink_weight=0.25` and `early_anchor_boost=0.10` (over `early_anchor_window=256`) in Phase 6 presets, and fixed explicit CLI override handling (`--early-anchor-boost 0` stays `0.0`).

---

## 3. Data Strategy & Composition Design

### 3.1 Multi-Domain Own-Trajectory Refresh (`en` & `code` Priority)
To close the `en` (`2.9199`) and `code` (`3.0791`) deficit vs `math` (`4.0399`) and `ja` (`3.1316`):
1. **Prompt diversity constraint**: Single-turn `collect_domain_prompts` (`en`/`code`) does not yet replicate multi-turn agent (`ukisai`) or long-context (`whittle`) contexts. Until on-policy completions are regenerated preserving those full multi-turn/long-context prompts, cap own-data blend weights at **`en_own_weight <= 0.6`** and **`code_own_weight <= 0.7`** (`_blend_own`).
2. **Domain weighting & stream routing**: Use length-sorted balanced domain streaming (`data_v2.py` + `tests/test_data_v2.py`) while monitoring `data_stats` truncation rates (`len(doc.ids) > 8192`) in validation logs when long `xhigh` traces exceed `--seq-len 8192`.

### 3.2 Unified Effort Conditioning (`xhigh` / `medium` / `low` / `NoThink`)
- Default generation mix: **`xhigh:0.55,medium:0.20,low:0.25`** in `think` mode, paired with active `NoThink` allocation (`ja_nothink_weight=0.25` in Phase 6 presets, plus ~15% own `en`/`code` `NoThink` target once generated).

### 3.3 Hybrid Trajectory Sampling (`T=1.0` + `greedy_ratio=0.10`)
- Deterministic greedy trajectory slice `--greedy-ratio 0.10` restricted by default to `--greedy-efforts low,medium,none` (`pick_is_greedy`), keeping long `xhigh` traces on `T=1.0, top_k=20, top_p=0.95` to minimize repetitive-loop abort waste, alongside `argmax_ce_weight=0.0` (optional `<= 0.05` if tested later).

### 3.4 Early-Token Anchor Focusing (`early_boost=0.10` floor, `early_window=256`)
- `sample_anchors` enforces `early_boost=0.10` strictly as a **minimum floor** across every assistant turn start (`early_window=256`): short `low`-effort and `NoThink` traces whose uniform early fraction already exceeds `10%` stay uniformly sampled (never downsampled), while long `>256`-token reasoning traces receive at least `10%` early-window focus.

---

## 4. Data Generation, Decontamination & Validation Gates (Stage 6C Prereqs)

1. **EOS & Repetition Loop Filtering**: Loop detectors + clean `<|im_end|>` check (`finish_reason == "stop"`), plus logging per-effort counts and `effort_stop_counts` (trainable rows after loop/truncation filtering) in `manifest.json`.
2. **Held-Out Split, Anti-Leakage Decontamination & Revision Pinning**: Deterministic `~1%` hash held-out split (`is_heldout`), fail-fast normalized prompt-hash removal (`--decontam-file` raises `FileNotFoundError` if path is missing), and mandatory HF revision pinning (`--en-think-revision`, `--code-think-revision`, `--math-think-revision` hashed into `resume_state.pt` before Stage 6C training).
3. **Manifest & `>8192` Truncation Policy (`validate_manifest_gates`)**: Audits **post-filter `effort_stop_counts`** shares (>5% deviation), loop/truncation rates, and `>8192`-token overflow (>20%), failing by default unless `--allow-gate-warnings` is passed. Run a **500-prompt/domain pilot** first: if `>8192` overflow exceeds `20%` on `xhigh`, Stage 6C must either tighten `--max-tokens` / `xhigh` share before full datagen or enable `16384` training buckets explicitly before ingesting long shards.
4. **3-Parallel Colab G4 Execution Plan**: Full sub-domain DFly-SFT prompt recipes, reuse of existing JA shards (`higa2515/ja-think-qwen38-27b` + `ja-think-qwen38-27b-t10`), immutable local CPU pool building, decontamination, and collision-free 3-worker sharding are detailed in [`docs/PHASE6_DATAGEN_COLAB_PLAN.md`](PHASE6_DATAGEN_COLAB_PLAN.md).

---

## 5. Open Design Questions for Review (Opus 5.5 high & Hydrogen high)

1. **Effort Mix Calibration**: Is `xhigh:0.55,medium:0.20,low:0.25` plus existing `NoThink` weight right, or does the absence of an instruction string in `medium` require more/less than `20%` weight? Should effort tags also be logged per-domain in validation (`tau_xhigh`, `tau_low`, `tau_nothink`)?
2. **Greedy Ratio vs Training Loss Interaction**: Between `--greedy-ratio 0.10-0.15` at datagen time vs pure `T=1.0` trajectories + `argmax_ce_weight` at training time, what combination avoids biasing the draft head's sampling distribution while maximizing greedy `tau`?
3. **Early Anchor Window & Schedule**: What `early_window` size and `--early-anchor-boost` magnitude (and potential decay across Stage 6C) best balance opening-token cold-start accuracy vs long-context KV cache utilization?
4. **En & Code Prompt Diversity**: What prompt-source bottlenecks or sequence-length biases could limit `collect_domain_prompts` for `en` and `code` (e.g., short chat vs multi-file/agentic code context matching AngelSpec's CodeSpan/Agentic workloads)?
