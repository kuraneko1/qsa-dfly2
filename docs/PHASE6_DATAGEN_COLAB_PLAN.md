# Phase 6 Datagen Plan — 3-Parallel Colab G4 On-Policy DFly-SFT Approximation (`qsa-dfly2`)

**Primary Reviewer**: Astra high (`codex` / `gpt-6.2-astra` / `reasoningEffort=high`; fallback to Neon high only on rate limit)  
**Target Environment**: 3× concurrent Google Colab G4 instances (RTX PRO 6000 96GB Blackwell, vLLM FP8 continuous streaming) + Google Drive (`rclone`) persistence  
**Scope**: Pre-generation prompt pool design, DFly-SFT-approximated sub-domain & Think/NoThink recipe, collision-free 3-worker Colab execution architecture, decontamination, and HuggingFace publication gating for **Stage 6C** (`qsa-dfly2`).  
**Cost / Stage Guardrail**: Stage 6A (20-step smoke) and Stage 6B (150-step controlled pilots) continue to use existing `data_v2.py` sources for an apples-to-apples comparison with Phase 5. This on-policy datagen pipeline feeds **Stage 6C (1,500+ step production)** and can begin in parallel via a **500-prompt/domain pilot** once reviewed.

---

## 1. Goal & Alignment with Official DFly2 (`Tencent/AngelSpec` & arXiv:2611.34776 Table 5 `DFly-SFT`)

Official DFly2 (`Tencent/AngelSpec`, arXiv:2611.34776, Table 5) trains on **DFly-SFT** (989,861 conversations / 7.42B tokens across 10 capability domains from public datasets, capped at 32,768 tokens, longest-first per domain, globally deduplicated and n-gram decontaminated against the 12 DeepSpec eval benchmarks):

| DFly-SFT Domain Category | Sample Mix | Approx. Token Share | Explicit Think Ratio | Sub-Domains (Table 5) |
|---|---:|---:|---:|---|
| **Code** | **31.8%** | **~39.5%** (2.93B) | 37.9%–94.7% | Competitive 11.1% (94.7% think), Engineering 9.6% (46.9% think), Function-level 11.1% (37.9% think) |
| **Math** | **27.3%** | **~40.3%** (2.99B) | 20.2%–98.6% | Advanced 19.2% (98.6% think), Word problems 8.1% (20.2% think) |
| **General / English** | **40.9%** | **~20.2%** (1.50B) | 37.4%–85.7% | Knowledge & STEM 15.2% (51.3%), Writing 10.1% (40.1%), Instruction following 7.1% (85.7%), Text transformation 6.1% (37.4%), Logical reasoning 2.5% (65.0%) |
| **Total DFly-SFT** | **100.0%** | **7.42B tokens** | **61.6% Think / 38.4% NoThink** | 34.9% >8K tokens, median length 3,621 tokens |

In addition, `Tencent/AngelSpec` (`tools/generate_data.py`) regenerates trajectories **on-policy** from the target model with mixed `reasoning_effort` tiers rather than trusting third-party teacher formatting. Phase 5 confirmed why this matters: `ja` (with own Qwen3.8-27B trajectories) outperformed `en` and `code`, which still suffered from third-party format/BPE mismatch and `xhigh` bias.

Our Phase 6 datagen recipe approximates DFly-SFT on `Qwen/Qwen3.8-27B` while incorporating:
1. **Cross-domain Think + NoThink balance** (~64% Think / ~36% NoThink overall, extending NoThink beyond `ja` into `code`, `math`, and `en` function/word-problem/chat sub-domains).
2. **Mixed `reasoning_effort` tiers** (`xhigh`, `medium`, `low`) matching `Qwen/Qwen3.8-27B`'s official `chat_template.jinja` plus controlled `greedy_ratio=0.10` strictly on `low,medium,nothink` (never `xhigh`, avoiding repetitive loop aborts).
3. **Strict multi-turn & long-context retention** via own-data caps in `data_v2.py` (`en_own_weight <= 0.60`, `code_own_weight <= 0.70`, `math_own_weight <= 0.70`).

---

## 2. Reuse of Existing On-Policy Assets (Zero Redundant Regeneration)

Japanese (`ja`) already has substantial clean Qwen3.8-27B on-policy assets on HuggingFace / local archive:
- `higa2515/ja-think-qwen38-27b` (private HF, 10 shards, `sha=8c8e0f8ca144`): `think` / `xhigh`.
- `higa2515/ja-think-qwen38-27b-t10` (private HF, 22 shards, `sha=251b6754b122`; 10,100 rows locally verified in `qsa-dfly2-datagen/runs/ja-think-t10-final` with **9,975 clean stops = 98.8% stop rate**, sourced from the 9-source `JA_PROMPT_SOURCES`): `think` / `low`.
- `Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K`: existing JA NoThink (text re-tokenized, suffers occasional non-canonical BPE splits).

Therefore, we do **not** regenerate `ja` `xhigh` or `low` from scratch. Instead:
- Generate only a targeted **JA supplement (`ja-supp`, 8,000 prompts)**: 50% `think`/`medium` + 50% exact-token-ID `nothink`, using the upgraded 9-source `JA_PROMPT_SOURCES` (ported from `qsa-dfly2-datagen/scripts/gen_ja_think_vllm.py`) and deduplicated against prompt hashes from `higa2515/ja-think-qwen38-27b` and `higa2515/ja-think-qwen38-27b-t10` so there is zero overlap.
- Merge clean `stop` shards from `ja-think-qwen38-27b` + `ja-think-qwen38-27b-t10` + `ja-supp` offline into one unified pinned dataset **`higa2515/p6-ja-qwen38-27b`** (containing `xhigh` + `medium` + `low` + exact-ID `NoThink`), while keeping `ja_nothink_weight` blendable if supplemental `Takenoko` diversity is desired.
- Preserve existing multi-turn agent (`ukisai/Qwen3.8-27B-multi-turn-agent-sft`) and long-context (`logic65/whittle-distill-qwen3.8-27b`, `DaoCloud/Qwen3.8-27B-Drafter-SFT`) coverage in `en` and `code` by enforcing `en_own_weight <= 0.60`, `code_own_weight <= 0.70`, and `math_own_weight <= 0.70` so 30%–40% of each domain remains multi-turn/long-context base trajectories.

---

## 3. Prompt Sources & DFly-SFT Sub-Domain Mapping (All Verified Live & Ungated on HF)

All HuggingFace datasets and split/column schemas below were verified live (`gated=False`) before planning (`AI-MO/NuminaMath-CoT` returned HTTP 404 on `default/train` and is dropped; `open-r1/codeforces` returned 501 on `datasets-server` first-rows preview so `PrimeIntellect/verifiable-coding-problems` + `Nemotron code` carry competitive coding reliably without preview dependency).

| Domain | Target Prompts | Overall Mode Split | Think Effort Mix (`xhigh / medium / low`) | Sub-Domain Sources (Weight, HF ID, Config/Split, Prompt Column, Source Think Ratio) |
|---|---:|---:|---:|---|
| **`code`** | **15,000** | **65% Think / 35% NoThink** | `0.50 / 0.25 / 0.25` | • **Competitive / Algo (25%)**: `PrimeIntellect/verifiable-coding-problems` (`default/train`, `prompt`) — 90% Think / 10% NoThink<br>• **Mixed Comp + Eng (25%)**: `nvidia/Nemotron-Post-Training-Dataset-v1` (`default/code`, `messages`) — 70% Think / 30% NoThink<br>• **Repo Engineering (15%)**: `SWE-bench/SWE-smith-trajectories` (`default/xml`, `messages`, first user/repo prompt clamped `<= 4096` tok) — 55% Think / 45% NoThink<br>• **Function-Level (20%)**: `ise-uiuc/Magicoder-Evol-Instruct-110K` (`default/train`, `instruction`) — 45% Think / 55% NoThink<br>• **Func / Debug QA (15%)**: `m-a-p/CodeFeedback-Filtered-Instruction` (`default/train`, `query`) — 50% Think / 50% NoThink |
| **`math`** | **12,000** | **75% Think / 25% NoThink** | `0.55 / 0.20 / 0.25` | • **Advanced Comp (35%)**: `open-r1/OpenR1-Math-220k` (`default/train`, `problem`) — 95% Think / 5% NoThink<br>• **Olympiad / Hard (30%)**: `nvidia/OpenMathReasoning` (`default/cot`, `problem`) — 95% Think / 5% NoThink<br>• **Broad Math (20%)**: `nvidia/Nemotron-Post-Training-Dataset-v1` (`default/math`, `messages`) — 65% Think / 35% NoThink<br>• **Word Problems (15%)**: `openai/gsm8k` (`main/train`, `question`) — 20% Think / 80% NoThink *(matches DFly-SFT Table 5 20.2%)* |
| **`en`** | **15,000** | **55% Think / 45% NoThink** | `0.45 / 0.25 / 0.30` | • **Knowledge & STEM (25%)**: `nvidia/Nemotron-Post-Training-Dataset-v1` (`default/stem`, `messages`) — 55% Think / 45% NoThink<br>• **Writing / Transform / Logic (20%)**: `nvidia/Nemotron-Post-Training-Dataset-v1` (`default/chat`, `messages`) — 45% Think / 55% NoThink<br>• **Agentic / Tool / Instr (15%)**: `nvidia/Nemotron-Post-Training-Dataset-v1` (`default/tool_calling`, `messages`, system+first user clamped `<= 4096` tok) — 75% Think / 25% NoThink<br>• **Instr / Writing / STEM (15%)**: `allenai/tulu-3-sft-mixture` (`default/train`, `messages`) — 60% Think / 40% NoThink<br>• **AngelSpec General Mix (15%)**: `mlabonne/open-perfectblend` (`default/train`, `conversations`) — 50% Think / 50% NoThink<br>• **Dialogue / Writing (10%)**: `HuggingFaceH4/ultrachat_200k` (`default/train_sft`, `messages`) — 40% Think / 60% NoThink |
| **`ja-supp`** | **8,000** | **50% Think (`medium`) / 50% NoThink** | `0.00 / 1.00 / 0.00` *(existing HF provides `xhigh` & `low`)* | • Ported 9-source `JA_PROMPT_SOURCES` (`llm-jp/magpie-sft-v1.0` 0.25, `Takenoko` 0.15, `llm-jp-instructions` 0.03, `wizardlm8x22b-logical-math-coding-sft-ja` 0.25, `magpie-japanese-math-instruction-17k` 0.09, `AceReason-Math-Japanese` 0.08, `ja-stackoverflow` 0.13, `python-code-instructions-japanese` 0.07, `Japanese-Code-Review-OSS` 0.05), hashed & subtracted against existing `ja-think-qwen38-27b` + `ja-think-qwen38-27b-t10` |
| **New Total** | **50,000** | **~63.8% Think / ~36.2% NoThink** | Blended + `--greedy-ratio 0.10` (`low,medium,none` only) | Merged JA (~25K–28K) + Code (15K) + Math (12K) + EN (15K) yields balanced ~70K own trajectories closely mirroring DFly-SFT's **61.6% Think / 38.4% NoThink** |

*(Note: Optional future domain weight re-balancing `--domain-weights` in `train_dfly2_online.py` can match DFly-SFT's `Code ~32% / Math ~27% / EN+JA ~41%` vs current equal 25%×4; raised below as Open Question #2 for Astra review.)*

---

## 4. Prompt Pool Pre-Building, Length Stratification, Truncation Budget & Anti-Contamination

### 4.1 Immutable Local CPU Pool Pre-Builder (`scripts/build_p6_prompt_pools.py`)
Instead of having Colab workers fetch HuggingFace datasets and write `prompts_pool.json` dynamically (which introduces multi-worker race conditions and non-reproducibility), a local CPU script prepares frozen prompt pools before any GPU boots:
1. Extracts clean `(prompt, optional_system_prompt)` items per sub-domain (preserving tool schemas/system context where needed for `tool_calling` / `SWE-smith` without leaking assistant outputs).
2. Pre-assigns deterministic per-item metadata right in `prompts_pool.json`:
   - `id` (SHA-1 prefix including domain & prompt hash),
   - `mode` (`"think"` or `"nothink"` according to sub-domain Think ratio above),
   - `reasoning_effort` (`"xhigh"`, `"medium"`, `"low"`, or `"none"`),
   - `is_greedy` (`greedy_ratio=0.10` strictly on `("low", "medium", "none")`),
   - `max_tokens_cap` (clamped against `prompt_len` and `max_model_len`),
   - `worker_slot` (only as initial default partition; resume still skips any ID already saved across all worker shards).

### 4.2 Prompt Length Stratification & Per-Effort `max_tokens` Policy
- **Prompt length filter & stratification**: Compute exact Qwen3.8-27B token length locally; keep prompts in `[8, 3072]` tokens for standard sources and `[8, 4096]` tokens for `SWE-smith` / `tool_calling`. Within each source, sample **50% uniformly** across lengths and **50% from the upper length quartile** so long-context / structured prompts match DFly-SFT's long-form emphasis without consuming the entire `8192` budget before the assistant responds.
- **Per-effort `max_tokens` policy (Decision Item #1 for Astra Review)**:
  - **Option A (8K-aligned, recommended default for `seq_len=8192` Stage 6C)**: `xhigh <= 7680` (with total sequence clamp `prompt_len + max_tokens <= 8192`), `medium <= 4096`, `low <= 2048`, `nothink <= 2048`. Minimizes wasted compute on sequences that would otherwise be truncated during Stage 6C training (`seq_len=8192`).
  - **Option B (16K-ready, Option for long-context expansion)**: `xhigh <= 12288`, `medium <= 6144`, `low <= 3072`, `nothink <= 3072`, paired with measuring `over_8192_rate` in the 500-prompt/domain pilot and either clamping `xhigh` or explicitly enabling `16384` training buckets if overflow exceeds 20%.
  - **Pilot validation check**: The 500-prompt/domain pilot measures true natural-EOS `n_comp_tokens` distribution and `trunc_rate` on `code`/`math`/`en` so Option A vs Option B is settled empirically before full production runs.

### 4.3 Global Deduplication & Decontamination (`configs/decontam_eval_prompts.jsonl`)
Before writing `prompts_pool.json`, the pool builder runs:
1. Exact + normalized whitespace/case SHA-1 deduplication across all candidate pools **and** against `higa2515/ja-think-qwen38-27b` + `ja-think-qwen38-27b-t10`.
2. Normalized SHA-1 + character/token **13-gram overlap decontamination** against a merged `configs/decontam_eval_prompts.jsonl` combining:
   - `configs/draft_vocab/ab_prompts_16.json`,
   - Z170 Strata 12-prompt benchmark suite (`math_think_*`, `code_think_*`, `ja_think_*`, `en_*`),
   - Public evaluation benchmarks mirrored in `Tencent/AngelSpec` (`gsm8k`, `math500`, `humaneval`, `mbpp`, `livecodebench`, `mtbench`),
   - Held-out (`is_heldout(key, val_pct=1.0) == True`) and base-source prompts where recoverable (`dao`, `whittle`, `mero`, `jonas`, `ukisai`).

---

## 5. 3-Parallel Colab G4 Execution Architecture (Collision-Free & Preemption-Safe)

### 5.1 Five Concrete Concurrency Bugs in Existing Scripts That Must Be Fixed First
Inspecting `scripts/gen_domain_think_vllm.py` and `qsa-dfly2-datagen/colab/launch_gen_ja_think.sh` reveals 5 blockers that prevent safely running 3 concurrent Colab G4 workers today:
1. **`prompts_pool.json` write race on GDrive**: If multiple workers call `collect_domain_prompts` concurrently, two VMs can upload conflicting `prompts_pool.json` files. *Fix*: Pre-build and upload frozen `prompts_pool.json` once locally (`P0`), and pass `--require-frozen-pool` in Colab workers (read-only on `prompts_pool.json`).
2. **`shard_0000.jsonl` filename collisions**: All workers start at `shard_0000.jsonl` if no remote shard exists yet, overwriting each other on GDrive. *Fix*: Add `--worker-id W --num-workers K` to `gen_domain_think_vllm.py` (or `--pool-file`) so worker `W` writes strictly worker-namespaced `shard_w{W}_{idx:04d}.jsonl` and reads `shard_w{W}_*.jsonl` for its own shard index counter.
3. **Duplicate prompt generation across workers**: Two parallel workers on the same domain would generate the exact same prompts. *Fix*: Static deterministic modulo/slice partitioning (`idx % num_workers == worker_id` when running multiple workers on the same domain, or distinct `worker_slot` tags in frozen pool) **plus** resume-time scanning of `id`s across **all** `shard_*.jsonl` and `shard_w*_*.jsonl` on GDrive so rebalanced workers never regenerate an already-completed prompt ID.
4. **`manifest.json` clobber**: Only the last finishing worker's `manifest.json` would survive. *Fix*: Each worker writes `manifest_w{W}.json`; offline publisher computes global cross-worker `manifest.json` and global `validate_manifest_gates`.
5. **`cleanup_extra_sessions` in `launch_gen_ja_think.sh` killing sibling VMs**: Lines 86–96 stop all Colab sessions matching `${BASE_SESSION}(-[a-z0-9]+)?`. Sharing a `BASE_SESSION` across 3 workers would kill the other 2 VMs! *Fix*: New launcher `colab/launch_gen_domain_parallel.sh` uses completely disjoint session names per worker (e.g., `p6gen-w0`, `p6gen-w1`, `p6gen-w2`) and runs 3s staggered `colab new` retries independently per worker prefix.

*(Also: `gen_domain_think_vllm.py` currently accepts only a single `--mode think|nothink` per process, whereas DFly-SFT mixes Think and NoThink within each domain! Updating `gen_domain_think_vllm.py` to honor per-item `mode`, `reasoning_effort`, `is_greedy`, and `max_tokens` from the frozen `prompts_pool.json` avoids restarting vLLM twice per domain and gives mixed Think/NoThink trajectories in a single pass.)*

### 5.2 Execution Schedule (Zero Paid Runs Without Sign-Off)

| Step | Work & Assignment across 3 Parallel Colab G4 Instances | Est. Wall Time | Gate Before Proceeding |
|---|---|---:|---|
| **P0 — Local Prep (CPU only)** | Implement hardened pool builder + multi-worker `gen_domain_think_vllm.py` + `colab/launch_gen_domain_parallel.sh`; build & decontaminate frozen `prompts_pool.json` for `code` (15K), `math` (12K), `en` (15K), `ja-supp` (8K); upload immutable pools to `gdrive:qsa-dfly2-archive/p6-{domain}-qwen38-27b/`. | ~5–10 min ($0) | Automated unit tests + pool stats audit (Think/NoThink shares, 0 decontam hits, max prompt length). |
| **P1 — 3-Parallel Pilot (500 prompts/domain)** | **Worker 0**: `code` (500) \| **Worker 1**: `math` (500) \| **Worker 2**: `en` (500), using `colab/launch_gen_domain_parallel.sh --smoke-pilot`. | ~20–30 min | Check `stop_rate`, `trunc_rate <= 0.25`, `loop_rate <= 0.05`, `over_8192_rate`, realized `effort × mode × greedy` shares, actual `tok/s`, and `n_answer_tokens < 21` drop rate (`data_v2.conv_own_think`). |
| **P2 — 3-Parallel Production (Waves 1 & 2)** | **Wave 1**: VM-A `code` (`w0`, 15K) \| VM-B `math` (`w0`, 12K) \| VM-C `en` (`w0`, 15K).<br>**Wave 2 (Work Stealing / Finish)**: As `math` (12K) / `en` (15K) finish first, freed G4 instances run `ja-supp` (8K) and/or join remaining `code` via `--worker-id 1` (each VM auto-checkpoints every shard to GDrive + supports seamless preemption resume with `--max-wall-min`). | ~12–15 hrs wall-clock total | All shards uploaded to GDrive, `total_saved == len(prompts_pool.json)` across all 4 domains. |
| **P3 — Offline Validation & Pinned HF Publish** | Generalized `scripts/publish_domain_think_hf.py` (building on `qsa-dfly2-datagen/scripts/publish_ja_think_hf.py`) pulls GDrive shards, verifies schema + zero duplicate IDs across workers + global `validate_manifest_gates` + `conv_own_think` & `has_valid_anchor(gamma=6)` yields, merges `ja-supp` with clean stops from `ja-think-qwen38-27b` & `ja-think-qwen38-27b-t10`, publishes private HF repos `higa2515/p6-{code,math,en,ja}-qwen38-27b`, and records pinned git SHAs (`--{code,math,en,ja}-think-revision`) before Stage 6C. | ~15 min ($0) | Zero validation errors; `validate_manifest_gates == []`; pinned HF commit SHAs written into Stage 6C launch config. |

---

## 6. Open Design Questions for Astra High Review

1. **Per-Effort `max_tokens` Cap (Option A vs Option B)**: For Stage 6C trained at `seq_len=8192`, should the frozen pool enforce Option A (`xhigh <= 7680`, total clamped `<= 8192`) to eliminate wasted >8K generation compute on Colab, or Option B (`xhigh <= 12288`) to let natural EOS distributions show up first (potentially dropping or enabling `16384` buckets)?
2. **Domain Weights (`--domain-weights`)**: Currently `train_dfly2_online.py` treats all 4 domains (`math`, `code`, `en`, `ja`) with equal 25% weight (`--domain-loss-balance equal`). Should Stage 6C add optional `--domain-weights` (e.g., `code:0.30,math:0.25,en:0.25,ja:0.20` or keeping `0.25` each) to mirror `DFly-SFT`'s token budget closer?
3. **Sub-Domain Prompt Extraction & Contamination Edge Cases**: Are there schema/prompt-extraction pitfalls in `SWE-bench/SWE-smith-trajectories` (large XML/tool system headers), `nvidia/Nemotron-Post-Training-Dataset-v1` (`tool_calling` system tool schemas), `PrimeIntellect/verifiable-coding-problems`, `nvidia/OpenMathReasoning`, or `mlabonne/open-perfectblend` (single-turn extraction vs multi-turn preservation, or chat template parity when tool definitions exist in `system`)?
4. **3-Parallel Colab Architecture & `conv_own_think` Filtering**:
   - Can GDrive eventual consistency, `rclone` concurrent retries, or Colab Pro+ 3-GPU simultaneous quota cause silent failures or double-work in the proposed `--worker-id W` sharding? (Should we recommend `--gdrive-dest` per-domain or atomic `.tmp` upload + rename?)
   - Does mixing `mode="think"` (with system effort instructions) and `mode="nothink"` inside a single vLLM V1 continuous batch hurt prefix cache efficiency or cause any `apply_chat_template` mismatch vs `data_v2.py`?
   - For `math/low` and `gsm8k`-derived think responses where final answers after `</think>` can be short (e.g., `\boxed{42}` = 4–10 tokens), should `data_v2.conv_own_think` relax `min_ans` from `21` to `3` in think mode before Stage 6C?
