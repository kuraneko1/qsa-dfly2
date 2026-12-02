# Phase 6 Datagen Plan — 3-Parallel Colab G4 On-Policy DFly-SFT Approximation (`qsa-dfly2`)

**Review Status**: Audited on PR #5 (`#issuecomment-7349507173`, Astra high partial findings + Neon high full audit); all pre-implementation review findings below are locked into this specification before coding the parallel pipeline.  
**Target Environment**: 3× concurrent Google Colab G4 instances (RTX PRO 6000 96GB Blackwell, vLLM FP8 continuous streaming) + Google Drive (`rclone`) persistence  
**Scope**: Pre-generation prompt pool design, DFly-SFT-approximated sub-domain & Think/NoThink recipe, collision-free 3-worker Colab execution architecture, decontamination, and HuggingFace publication gating for **Stage 6C** (`qsa-dfly2`).  
**Cost / Stage Guardrail**: Stage 6A (20-step smoke) and Stage 6B (150-step controlled pilots) continue to use existing `data_v2.py` sources for an apples-to-apples comparison with Phase 5. This on-policy datagen pipeline feeds **Stage 6C (1,500+ step production)** and can begin in parallel via a **500-prompt/domain pilot** once the P0 code updates land.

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
1. **Cross-domain Think + NoThink balance** (**62.44% Think / 37.56% NoThink** across the 50,000 newly generated prompts, matching DFly-SFT's **61.6% / 38.4%** within 0.8 percentage points).
2. **Mixed `reasoning_effort` tiers** (`xhigh`, `medium`, `low`) matching `Qwen/Qwen3.8-27B`'s official `chat_template.jinja` plus controlled `greedy_ratio=0.10` strictly on `low,medium,nothink` (never `xhigh`, avoiding repetitive loop aborts).
3. **Strict multi-turn & long-context retention** via own-data caps in `data_v2.py` (`en_own_weight <= 0.60`, `code_own_weight <= 0.70`, `math_own_weight <= 0.70`).

---

## 2. Reuse of Existing On-Policy Assets (Verified Live Counts & Schema Normalization)

Japanese (`ja`) already has substantial clean Qwen3.8-27B on-policy assets on HuggingFace (audited live on HF):
- `higa2515/ja-think-qwen38-27b` (private HF, 10 shards, `sha=8c8e0f8ca144`): **5,000 rows** (`T=0.6` / `T=0.0`, `think` / `xhigh`), stored in a legacy **16-key schema** lacking `mode`, `reasoning_effort`, `top_p`, `top_k`, `domain`, and `is_greedy`. Offline merge must normalize missing fields (`mode="think"`, `reasoning_effort="xhigh"`, `is_greedy=(temperature == 0.0)`).
- `higa2515/ja-think-qwen38-27b-t10` (private HF, 22 files: 21 `data/shard_*.jsonl` + root `daocloud_ja.jsonl`, `sha=251b6754b122`): **10,100 rows** (`think` / `low`, sourced from `JA_PROMPT_SOURCES`, locally verified in `qsa-dfly2-datagen/runs/ja-think-t10-final` with **9,975 clean stops = 98.8% stop rate**).
- Across those two pinned legacy JA datasets: **582** normalized prompts overlap, leaving **13,952** distinct surviving rows at `min_ans=21` (**13,961** at `min_ans=3`).
- `Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K`: existing JA NoThink (text re-tokenized, kept blendable via `ja_nothink_weight` if extra diversity is desired).

Therefore, we do **not** regenerate `ja` `xhigh` or `low` from scratch. Instead:
- Generate only a targeted **JA supplement (`ja-supp`, 8,000 prompts)**: 50% `think`/`medium` + 50% exact-token-ID `nothink`, using the weight-normalized 9-source `JA_PROMPT_SOURCES` (sum strictly `1.00`, ported from `qsa-dfly2-datagen/scripts/gen_ja_think_vllm.py`) and deduplicated against prompt hashes from `higa2515/ja-think-qwen38-27b` and `higa2515/ja-think-qwen38-27b-t10` so there is zero overlap.
- Merge clean normalized `stop` rows from `ja-think-qwen38-27b` + `ja-think-qwen38-27b-t10` + `ja-supp` offline into one unified pinned dataset **`higa2515/p6-ja-qwen38-27b`** (~**21.6K** merged JA rows, ~81.8% Think / ~18.2% NoThink; combined with 42K new Code/Math/EN = ~**60K–62K** total clean own trajectories across all 4 domains).
- Preserve existing multi-turn agent (`ukisai/Qwen3.8-27B-multi-turn-agent-sft`) and long-context (`logic65/whittle-distill-qwen3.8-27b`, `DaoCloud/Qwen3.8-27B-Drafter-SFT`) coverage in `en` and `code` by enforcing `en_own_weight <= 0.60`, `code_own_weight <= 0.70`, and `math_own_weight <= 0.70` so 30%–40% of each domain remains multi-turn/long-context base trajectories.

---

## 3. Prompt Sources & DFly-SFT Sub-Domain Mapping (All Verified Live & Ungated on HF)

All HuggingFace datasets and split/column schemas below were verified live (`gated=False`) before planning (`AI-MO/NuminaMath-CoT` returned HTTP 404 on `default/train` and is dropped; `open-r1/codeforces` returned 501 on `datasets-server` first-rows preview so `PrimeIntellect/verifiable-coding-problems` + `Nemotron code` carry competitive coding cleanly).

| Domain | Target Prompts | Exact Sub-Source Weighted Mode Split | Think Effort Mix (`xhigh / medium / low`) | Sub-Domain Sources (Weight, HF ID, Config/Split, Prompt Extraction, Source Think Ratio) |
|---|---:|---:|---:|---|
| **`code`** | **15,000** | **64.75% Think / 35.25% NoThink** | `0.50 / 0.25 / 0.25` | • **Competitive / Algo (25%)**: `PrimeIntellect/verifiable-coding-problems` (`default/train`, `prompt`) — 90% Think / 10% NoThink<br>• **Mixed Comp + Eng (25%)**: `nvidia/Nemotron-Post-Training-Dataset-v1` (`default/code`, `messages`) — 70% Think / 30% NoThink<br>• **Repo Engineering (15%)**: `SWE-bench/SWE-smith-trajectories` (`default/xml`, `resolved==True`, `json.loads(messages)`, preserve XML `system` without `tools=`, `<= 4096` tok) — 55% Think / 45% NoThink<br>• **Function-Level (20%)**: `ise-uiuc/Magicoder-Evol-Instruct-110K` (`default/train`, `instruction`) — 45% Think / 55% NoThink<br>• **Func / Debug QA (15%)**: `m-a-p/CodeFeedback-Filtered-Instruction` (`default/train`, `query`) — 50% Think / 50% NoThink |
| **`math`** | **12,000** | **77.75% Think / 22.25% NoThink** | `0.55 / 0.20 / 0.25` | • **Advanced Comp (35%)**: `open-r1/OpenR1-Math-220k` (`default/train`, `problem`) — 95% Think / 5% NoThink<br>• **Olympiad / Hard (30%)**: `nvidia/OpenMathReasoning` (`default/cot`, `problem`) — 95% Think / 5% NoThink<br>• **Broad Math (20%)**: `nvidia/Nemotron-Post-Training-Dataset-v1` (`default/math`, `messages`) — 65% Think / 35% NoThink<br>• **Word Problems (15%)**: `openai/gsm8k` (`main/train`, `question`) — 20% Think / 80% NoThink *(matches DFly-SFT Table 5 20.2%)* |
| **`en`** | **15,000** | **54.50% Think / 45.50% NoThink** | `0.45 / 0.25 / 0.30` | • **Knowledge & STEM (25%)**: `nvidia/Nemotron-Post-Training-Dataset-v1` (`default/stem`, `messages`) — 55% Think / 45% NoThink<br>• **Writing / Transform / Logic (20%)**: `nvidia/Nemotron-Post-Training-Dataset-v1` (`default/chat`, `messages`) — 45% Think / 55% NoThink<br>• **Agentic / Tool / Instr (15%)**: `nvidia/Nemotron-Post-Training-Dataset-v1` (`default/tool_calling`, `messages`, plus `tools = json.loads(metadata).get("tools")` passed to `apply_chat_template`, `<= 4096` tok) — 75% Think / 25% NoThink<br>• **Instr / Writing / STEM (15%)**: `allenai/tulu-3-sft-mixture` (`default/train`, `messages`) — 60% Think / 40% NoThink<br>• **AngelSpec General Mix (15%)**: `mlabonne/open-perfectblend` (`default/train`, `conversations`) — 50% Think / 50% NoThink<br>• **Dialogue / Writing (10%)**: `HuggingFaceH4/ultrachat_200k` (`default/train_sft`, `messages`) — 40% Think / 60% NoThink |
| **`ja-supp`** | **8,000** | **50.00% Think (`medium`) / 50.00% NoThink** | `0.00 / 1.00 / 0.00` *(existing HF provides `xhigh` & `low`)* | • Weight-normalized 9-source `JA_PROMPT_SOURCES` summing to `1.00`: `llm-jp/magpie-sft-v1.0` (`0.23`), `Takenoko` (`0.14`), `llm-jp-instructions` (`0.03`), `wizardlm8x22b-logical-math-coding-sft-ja` (`0.22`), `magpie-japanese-math-instruction-17k` (`0.08`), `AceReason-Math-Japanese` (`0.07`), `ja-stackoverflow` (`0.12`), `python-code-instructions-japanese` (`0.06`), `Japanese-Code-Review-OSS` (`0.05`); hashed & subtracted against existing `ja-think-qwen38-27b` + `ja-think-qwen38-27b-t10` |
| **New Total** | **50,000** | **62.44% Think / 37.56% NoThink** | Blended + `--greedy-ratio 0.10` (`low,medium,none` only) | Merged JA (~21.6K) + Code (15K) + Math (12K) + EN (15K) yields ~**60K–62K** own trajectories alongside equal `0.25 × 4` base/own blends |

---

## 4. Prompt Pool Pre-Building, Schema Parsing, Length Stratification & Anti-Contamination

### 4.1 Immutable Local CPU Pool Pre-Builder (`scripts/build_p6_prompt_pools.py`)
Colab workers never query HuggingFace datasets dynamically to build `prompts_pool.json` (which introduces multi-worker races and source-order collapse). A local CPU builder prepares frozen pools before any GPU boots:
1. **Schema-aware prompt & tool extraction**:
   - **`SWE-bench/SWE-smith-trajectories` (`default/xml`)**: `messages` is stored as a **serialized JSON string** (`json.loads(row["messages"])` required). Filter to `resolved == True` trajectories and extract the XML `system` instructions + initial `user` task without `tools=`.
   - **`nvidia/Nemotron-Post-Training-Dataset-v1` (`default/tool_calling`)**: Extract `tools = json.loads(row["metadata"]).get("tools")` alongside `system` + first `user` turn. Live verification against `Qwen/Qwen3.8-27B`'s `chat_template.jinja` confirms `tokenizer.apply_chat_template(msgs, tools=tools, enable_thinking=..., reasoning_effort=...)` renders `<tools>` declarations cleanly.
2. **Sorted-dataset streaming diversity**: Live probing showed small-buffer `.shuffle(buffer_size=2048)` collapses source diversity on ordered HF datasets (e.g., `allenai/tulu-3-sft-mixture` yields 200/200 `oasst1` and `PrimeIntellect/verifiable-coding-problems` yields 200/200 `apps`). The pool builder **bans small-buffer streaming shuffle** on sorted multi-source datasets and instead uses parquet shard shuffling plus **sub-source-stratified reservoir sampling** across underlying `source` tags.
3. **Deterministic pre-stamped per-item fields**:
   - `id` (domain-scoped SHA-1 prefix), `domain`, `source`, `subsource`,
   - `prompt`, optional `system`, optional `tools`,
   - `mode` (`"think"` or `"nothink"` per sub-source Think ratio),
   - `reasoning_effort` (`"xhigh"`, `"medium"`, `"low"`, or `"none"`),
   - `is_greedy` (`greedy_ratio=0.10` strictly on `("low", "medium", "none")`),
   - `max_tokens_cap` (clamped against `prompt_len` and `max_model_len`),
   - `chunk_id` (fixed disjoint chunk index for parallel workers).

### 4.2 Prompt Length Stratification & Locked `max_tokens` Policy (Decision 6.1)
- **Prompt length filter & stratification**: Compute exact Qwen3.8-27B token length locally; keep prompts in `[8, 3072]` tokens for standard sources and `[8, 4096]` tokens for `SWE-smith` / `tool_calling`. Within each source, sample **50% uniformly** across lengths and **50% from the upper length quartile** so long-context / structured prompts match DFly-SFT's long-form emphasis without starving completion budget.
- **Locked Policy for Section 6.1 (`Option B` in P1 Pilot -> empirical gate for P2)**:
  - Run the **P1 500-prompt/domain Pilot** with **Option B caps** (`xhigh <= 12288`, `medium <= 6144`, `low <= 3072`, `nothink <= 3072`, with `max_model_len = 20480`) so natural 8.5K–11K `xhigh` trajectories are **not** artificially truncated into discarded `finish_reason="length"` rows.
  - Decide P2 Full Production empirically from the Pilot's measured `over_8192_rate` (≤20% threshold) and natural-EOS length histogram: if `over_8192_rate <= 0.20` (or if `16384` buckets are enabled for Stage 6C), retain Option B; otherwise tighten `xhigh` cap / share before P2.

### 4.3 Global Deduplication & Cross-Source `is_heldout` Decontamination (Decision 6.3)
Before writing `prompts_pool.json`, the pool builder runs normalized SHA-1 + 13-gram overlap removal against a merged `configs/decontam_eval_prompts.jsonl` combining:
- `configs/draft_vocab/ab_prompts_16.json`,
- Z170 Strata 12-prompt benchmark suite (`math_think_*`, `code_think_*`, `ja_think_*`, `en_*`),
- Public evaluation benchmarks mirrored in `Tencent/AngelSpec` (`gsm8k`, `math500`, `humaneval`, `mbpp`, `livecodebench`, `mtbench`),
- **Mandatory cross-source `is_heldout(val_pct=1.0)` blocklist**: Because `Takenoko`, `open-perfectblend` (`dao_en` `opb` + `ultrachat`), `gsm8k` (`whittle_math` `gsm`), and `evolinstruct` (`dao_code`) overlap prompt distributions already in `data_v2.py` (where ~1% of docs are reserved as held-out `val`), `build_p6_prompt_pools.py` extracts and blocks `is_heldout(key, val_pct=1.0) == True` prompts from base `data_v2` sources (`Takenoko`, `dao`, `whittle`, `mero`, `jonas`, `ukisai`, `ja-think-*`) so regenerated trajectories can never leak held-out validation prompts into Stage 6C training.

### 4.4 Domain Weighting & `conv_own_think` Relaxation Before Stage 6C (Decisions 6.2 & 6.4)
- **Domain weights (Section 6.2)**: Keep equal `0.25 × 4` domain loss weighting (`--domain-loss-balance equal`) as the Stage 6B and initial Stage 6C baseline for clean comparability; implement `--domain-weights` only as an optional fingerprint-tracked loss multiplier inside `domain_chunk_divisor` (scaling `ar_denom` consistently and enforcing `ja >= 0.20`) if post-6C ablations re-weight toward DFly-SFT (`code:0.30, math:0.25, en:0.25, ja:0.20`).
- **Relax `conv_own_think` `min_ans` from `21` to `3` before Stage 6C (Section 6.4)**: Live Qwen3.8-27B tokenization confirms that `min_ans=21` drops valid think-mode completions such as `\n\n42<|im_end|>` (4 tok), `\n\n\boxed{42}<|im_end|>` (8 tok), and concise `<tool_call>` JSON turns (15 tok), while empty answers (`\n\n<|im_end|>` = 2 tok) are still rejected at `min_ans=3`.

---

## 5. 3-Parallel Colab G4 Execution Architecture (Collision-Free & Preemption-Safe)

### 5.1 Pre-Implementation Fixes Required Before P1 Pilot (Resolving Concurrency & Gate Gaps)
To safely run 3 concurrent Colab G4 VMs without collisions, overlap bugs, or silently skipped gate checks:
1. **Immutable frozen pool (`--require-frozen-pool`)**: Colab VMs read pre-built `prompts_pool.json` exclusively; they never generate or upload `prompts_pool.json`.
2. **Disjoint fixed chunk partitioning (`--chunks START-END`) — fixing the Wave-2 modulo overlap bug**: Adding `--worker-id 1` mid-run under dynamic modulo (`idx % num_workers`) causes Wave-2 workers to regenerate prompts still queued on Wave-1 workers. Instead, `prompts_pool.json` pre-assigns sequential 1,000-prompt (or 500-prompt) chunk IDs (`chunk_id`), and each VM claims an explicit disjoint range via `--chunks START-END` (e.g. VM-A runs `code --chunks 0-9`, and a freed Wave-2 VM-B joins with `code --chunks 10-14` without any overlap).
3. **Per-worker GDrive subfolders & atomic local writes**: Each worker writes shards into a worker-isolated subdir `w{WORKER_ID}/shard_w{WORKER_ID}_{idx:04d}.jsonl` via local `.tmp -> os.replace` before uploading to `${GDRIVE_DEST}/w{WORKER_ID}/` with `RCLONE_NET_FLAGS` (`--timeout=60s --contimeout=30s --retries=3`), and uploads `manifest_w{WORKER_ID}.json` at shutdown/exit (`--max-wall-min` graceful checkpointing included).
4. **Cross-worker union resume & isolated Colab sessions**: On resume, `gen_domain_think_vllm.py` scans completed `id`s across **all** local and remote `w*/*.jsonl` / `shard_*.jsonl` shards before dequeuing its `--chunks` range. New launcher `colab/launch_gen_domain_parallel.sh` enforces distinct `BASE_SESSION` prefixes (`p6gen-w0`, `p6gen-w1`, `p6gen-w2`) and isolated `LOCAL_RUN_DIR` per VM so `cleanup_extra_sessions` never kills sibling VMs, with 20–30s staggered VM acquisition to respect Colab quota backoff.
5. **Single-pass mixed Think+NoThink support & Manifest Gate completion (B7)**: Update `gen_domain_think_vllm.py` to honor per-item `mode`, `reasoning_effort`, `is_greedy`, `max_tokens_cap`, `system`, and `tools` cleanly (prefix-cache safe in vLLM V1); update `validate_manifest_gates` so `"mixed"` runs still validate `effort_stop_counts` shares across think rows; log per-`(effort, mode, greedy)` stop counts plus `max_tokens` and `max_model_len` in manifests; and default `--decontam-file configs/decontam_eval_prompts.jsonl`.

### 5.2 Execution Schedule (Zero Paid Runs Without Sign-Off)

| Step | Work & Assignment across 3 Parallel Colab G4 Instances | Est. Wall Time | Gate Before Proceeding |
|---|---|---:|---|
| **P0 — Local Prep & Code** | Implement `build_p6_prompt_pools.py`, `decontam_eval_prompts.jsonl`, updated `gen_domain_think_vllm.py` (`--chunks`, `--worker-id`, `w{W}/`, mixed mode, tools/system, manifest B7 fields), `colab/launch_gen_domain_parallel.sh`, `publish_domain_think_hf.py`, and `min_ans=3` for Stage 6C; build & upload frozen pools to GDrive. | ~15–20 min ($0) | Unit tests + pool stats audit (Think/NoThink shares, 0 decontam/heldout hits, max prompt length, sorted-source stratification). |
| **P1 — 3-Parallel Pilot (500 prompts/domain)** | **VM-A**: `code` (500) \| **VM-B**: `math` (500) \| **VM-C**: `en` (500), using **Option B** caps via `colab/launch_gen_domain_parallel.sh --smoke-pilot`. | ~20–30 min | Check `stop_rate`, `trunc_rate <= 0.25`, `loop_rate <= 0.05`, **`over_8192_rate` (decides Option B vs tightened P2 caps)**, realized `effort × mode × greedy` shares, and `min_ans` survival. |
| **P2 — 3-Parallel Production (Waves 1 & 2)** | **Wave 1**: VM-A `code --chunks 0-9` \| VM-B `math --chunks 0-11` \| VM-C `en --chunks 0-14`.<br>**Wave 2 (Disjoint Work Stealing)**: As `math` / `en` finish, freed VMs take disjoint `ja-supp --chunks 0-7` and remaining `code --chunks 10-14` (`--max-wall-min` graceful checkpoint/resume). | ~12–15 hrs wall-clock total | All shards uploaded to GDrive `w*/`, `total_saved == len(prompts_pool.json)` across all 4 domains. |
| **P3 — Offline Validation & Pinned HF Publish** | `scripts/publish_domain_think_hf.py` pulls all GDrive `w*/` shards, normalizes + merges `ja-supp` with clean stops from `ja-think-qwen38-27b` & `ja-think-qwen38-27b-t10`, checks schema + zero duplicate IDs + global `validate_manifest_gates == []` + `conv_own_think` & `has_valid_anchor(gamma=6)`, publishes private HF repos `higa2515/p6-{code,math,en,ja}-qwen38-27b`, and records pinned git SHAs (`--{code,math,en,ja}-think-revision`) for Stage 6C. | ~15 min ($0) | Zero validation errors; `validate_manifest_gates == []`; pinned HF commit SHAs written into Stage 6C launch config. |
