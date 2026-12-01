# Phase 5 設計・検証・Modal RTX-PRO-6000 実行計画（Sampling T=1.0 / Thinking-ON 本番整合）

本ドキュメントは、実運用推論プロファイルに完全整合させた DFly2 Phase 5 学習計画、PR #3 レビュー（Codex AstraHigh / Neon High）で指摘された P0/P1 修正内容、および本番エンジン連携ゲートをまとめた計画書です。

---

## 1. 実運用ターゲットプロファイル

| 項目 | 本番設定 | 備考 |
|---|---|---|
| **ターゲットモデル** | `higa2515/Qwen3.8-27B-QSA-BF16`（全語彙サイズ `248,320`） | 64 層（GDN 48 + QSA 16、`interval=4`）、`paired_layers=(51, 55, 59)`、$\gamma=5$ |
| **思考モード** | **Thinking ON**（`enable_thinking=True`, `reasoning_effort="xhigh"`） | 本番運用は `<think>...</think>` あり（NoThink は原則使わない） |
| **デコード設定** | `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0` | **Greedy（`T=0.0`）は原則不使用** |
| **ドラフト語彙制約** | `configs/draft_vocab/draft_vocab_48k_v2.txt`（48,128 語ショートリスト） | 学習はフル語彙（248,320）、推論／検証時に 48K マスク適用 |

---

## 2. PR #3 レビュー指摘への修正済み事項と監査対象

1. **`src/qsa_dfly2/fast_ops.py`**
   - `_filtered_sampling_probs`: `temperature` → 任意 `vocab_mask` → `top_k=20` → softmax → `top_p=0.95` → 再正規化。
   - `sampling_acceptance_metrics(..., return_shortlist_mass=True)`: 48K マスク下の期待受理長 $\tau$（teacher-forced proxy）に加え、48K ショートリスト内の Teacher 確率質量 `shortlist_mass`（`v48k_mass`）を記録。
   - `maybe_enable_fp8_teacher(granularity="per_row")`: `16` 倍数次元ガード（`in_features % 16 == 0 and out_features % 16 == 0`）と未量子化テンソル再量子化防止を追加し、実効量子化方式 `_fp8_teacher_granularity_used` を `run_meta.json` へ記録。
2. **`src/qsa_dfly2/data_v2.py`**
   - `has_valid_anchor(msk, gamma=5)` による連続 $\gamma + 1$ トークン保証、`Source.key_fn` による `split="val"` トークン化前除外。
   - `conv_think_messages`: 空 `<think>\n\n</think>`（`reasoning == ""`）を除外し、`role == "system"` がある場合はプロンプトに保持。
   - `make_sources(ja_nothink_weight=...)`: Python API の後方互換既定値は `0.4`（`build_domain_streams` 含む）、Trainer CLI / Modal / Colab の既定値は `0.0`（`ja_think` 100%）。
3. **`scripts/train_dfly2_online.py` & `scripts/train_dfly2.py`**
   - **Step 0 `best.safetensors` 保存**: Step 0 baseline 評価直後に `best.safetensors` を保存し、`best_step` を追跡（悪化時に最終重みで上書きしない）。
   - **安全な再開・保存**: `_atomic_torch_save`、`build_resume_fingerprint` による A/B 設定不一致時の誤再開防止、`weights_only=False` 明示、Step ループの `--max-wall-min` 予算上限停止、`StratifiedTokenStream.next_seq(timeout=120s)` タイムアウト。
   - **Manifest 競合解消**: `write_manifest` から `.gdrive_stage`, `checkpoints`, `cache`, `*.tmp` を除外し、`gdrive_uploader.wait_idle()` の後に最終 `write_manifest` を実行。最終 Drive アップロード失敗時は例外送出。
   - **Validation 重複抑制 & `--reinit-mtp-fusion` 修正**: `val_cache` 構築時の同一文書重複除去（SHA1 ハッシュ）、`--reinit-mtp-fusion` 時の `inj_gate.zero_()` リセット＋`mtp.*` 不在時エラー化。
   - **最適化・損失**: `build_optimizer_param_groups`（1D / Norm / Bias / `inj_gate` / `mask_emb` は `weight_decay=0.0`）、`sort_domains_by_length`、`domain_chunk_divisor` (`equal`)、`dpace_target="overlap"`、`select_metric="sampling_tau"`。
4. **`scripts/modal_train_phase5.py`**
   - **GPU & 実コスト**: Modal `RTX-PRO-6000` (96GB) + `cpu=4` + `memory=32768`（実効合計 **約 $3.48/時** = GPU $3.03 + CPU/RAM 約 $0.45）。
   - **イメージ依存修正**: `torch` + `torchao` を `cu128` index へ統一固定し、`accelerate>=1.0`・`transformers>=5.0` 等と `causal-conv1d` へ `/tmp/torch-constraints.txt` を適用。CPU ビルド時は `CUDA_ARCH_FLAGS`＋`torch.version.cuda`＋`torchao` FP8 API を確認し、GPU コンテナ起動直後に `sm_120` と `get_device_capability(0)` を実機検証。
   - **予算管理＆定期永続化**: スモーク用 `run_smoke`（`timeout=45m` / `--max-wall-min 35` / `warmup_steps=10`、45分タイムアウト時の要求リソース基準目安 約 $2.61、CPU/RAM 実使用超過分は追加課金）と本番用 `run_train`（`timeout=6h` / `--max-wall-min 330`、6時間タイムアウト時の要求リソース基準目安 約 $20.88）を分離。stdout 監視で Step 1 / `[ckpt]`（原子保存完了後）/ 15 分ごとに `vol.commit()` 実行＋`warm_path` アトミック保存＋起動前 `HF_TOKEN` 事前検証＋`manifest.json` による完走確認（`--smoke` での途中停止・0-step 再利用を検知して失敗扱い）。
5. **`scripts/gen_ja_think_vllm.py` & `colab/launch_gen_ja_think.sh`**
   - `T=1.0, top_p=0.95, top_k=20, greedy_ratio=0.0`、`reasoning_effort="xhigh"` 明示、レコード単位の `top_p`/`top_k`/`reasoning_effort` メタ記録、`RequestOutputKind.DELTA`、`16384`/`20480`、Drive 経由跨ぎ VM 再開。

---

## 3. Hard Gates（進行条件）

- **Stage 0（`--smoke`）開始前条件**: 上記コード修正＋CPU テスト通過（達成）。ただし既存 `ja_think`（5,000 行）は主に旧 `T=0.6` 生成であり、1% held-out は約 27 件（`val_samples=16` でドメインあたり 4 文書、`32` で 8 文書）である点に留意。
- **Stage 2（1500-step 本番学習）開始前の必須ゲート**:
  1. **【最重大】本番推論エンジン（`IKISUGI`）側の `T=1.0` Speculative Sampling 対応確認**:
     公開版 `IKISUGI` `main`（`deed563`, `engine/src/qsa27b/qsa27b_engine.cu:1924-1947`）では `do_sample == true`（`temperature > 0`）時に DFly2 分岐（`else if (dfly2.loaded)`）を通らずターゲット単独 1 トークン生成となる。Stage 2 の前に本番エンジン側で **Thinking ON / `xhigh`・`T=1.0, top_k=20, top_p=0.95` で DFly2 提案・Speculative Sampling 検証（棄却時残差分布再サンプル込み）が動作すること** を必ず確認する。
  2. **真の逐次自己回帰受理長の検証**:
     学習中の `sampling_tau` は Teacher-Forced 代理指標（2 手目以降も記録 prefix 依存）のため、Stage 1 末尾までに **`IntraBlockCorrection.forward_slot` を使った逐次ロールアウト評価** または実エンジン上で同一プロンプト・複数 seed の実受理長（`tau`）と `tok/s` を warm-start と直接比較する。

---

## 4. Modal 段階的実行計画（Starter 無料枠 $30/月 以内）

### Stage 0: 20-step スモークテスト＆キャッシュ構築（実効 ~$0.8–$1.2）
```bash
modal run scripts/modal_train_phase5.py --smoke
```
- **確認項目**: 依存読込・`fp8_teacher_granularity_used == "per_row"`・Step 0/10/20 の `sampling_tau` と `v48k_mass`・`t_T` / `t_D` / Peak VRAM・全 wall time・`dfly2-phase5` Volume キャッシュ再利用。

### Stage 1: 短時間アブレーション（各 30 step, `--warmup-steps 10`, 目安 ~$0.4–$0.6 / run）
Stage 0 のキャッシュ上で以下のみに絞って比較（`--teacher-batch 4` は可変長 `v2` バケットのパディング増で非効率なため対象外）：
1. **A1（損失比較）**: 既定（未切断 Teacher `T=1.0` + `topk=128` 近似） vs `--loss-mode exact`（全語彙厳密 KL+TV の速度・VRAM・`sampling_tau` 差を確認）。
   ※ `--teacher-top-k 20 --teacher-top-p 0.95` は推論時に Drafter へ再度 `top_p=0.95` を掛けると二重切断になりやすいため既定採用は避け、必要時の参考比較に留める。
2. **A2（MTP 初期化比較、任意）**: Phase 4 `best.safetensors` そのまま vs `--reinit-mtp-fusion`（`inj_gate=0` リセット込み）。
3. **Stage 1 末尾チェック**: 上記 IKISUGI `T=1.0` エンジン対応＋`forward_slot` 実ロールアウト評価で warm-start 比の受理長向上を確認して Stage 2 へ Go 判定。

### Stage 2: Phase 5 本番 1500-step 学習（実効 ~5.5–6.0 時間 / 約 **$19–$21**）
```bash
modal run scripts/modal_train_phase5.py --steps 1500
```
- Timeout `6h`（6時間タイムアウト時の要求リソース基準目安 約 $20.88、CPU/RAM 実使用超過分は追加課金）、Trainer 側 `--max-wall-min 330`（5.5h 到達で正常中断＋`resume_state.pt` 原子保存）。
- 合計見積：**Stage 0 (~$1) + Stage 1 (~$1.5) + Stage 2 (~$20) ≒ $22.5**（$30 枠内）。

### Stage 3: 次期改善テーマ
- 長文外挿（`--max-pos-offset 65536`＋長文実文書評価）、`T=1.0, top_k=20, top_p=0.95` での `ja_think` 追加生成、Thinking-ON 向け 48K ドラフト語彙の再集計。
- **IKISUGI 連携について**: 現在 Z170 上で MLA 化作業に使用中のため `/home/ryu/projects/IKISUGI` への反映は Stage 2 前まで保留とし、独立に動作する Stage 0（`--smoke`）を先に通す。

---

## 5. RTX PRO 6000（`sm_120`）向け追加最適化（反映済み）

1. **Blackwell `cu128` + `sm_120` ロック**: `scripts/modal_train_phase5.py` で `torch`・`torchao` を `https://download.pytorch.org/whl/cu128` へ先行固定し、`/tmp/torch-constraints.txt` をメイン依存および `causal-conv1d` へ適用して `cu126` 混在や上書きを遮断。CPU ビルド時は `CUDA_ARCH_FLAGS`＋`torch.version.cuda`＋`torchao` FP8 API を検証し、GPU コンテナ起動直後に `sm_120` 対応を実機確認。
2. **コンパイルキャッシュ再利用**: `TORCHINDUCTOR_FX_GRAPH_CACHE=1` と `TORCHINDUCTOR_AUTOGRAD_CACHE=1` を `/vol/cache/torchinductor` と併用し、Modal 再起動間のグラフ再コンパイル時間を短縮。
3. **GDDR7 帯域削減**:
   - `src/qsa_dfly2/fast_ops.py`: `gather_block_kv_fixed` で `[H_kv, S, D]` を先に 1 回だけ `SHD` 転置してから `index_select` し、巨大な `[A, H_kv, K, D]` 中間コピーなしに直接 SDPA `BSHD` ストライドを生成。
   - `scripts/modal_train_phase5.py`: `--chunk-blocks 128`（`anchor_batch=128` 1 回分）を既定化し、248K 語彙 `lm_head` の読み出し回数を半減。
   - `scripts/train_dfly2_online.py`: `torch.set_float32_matmul_precision("high")` を設定し、`val_cache` 構築時の 27B 教師実行を長さソート＋`teacher_batch` バッチ化で最適化（実測短縮幅は Stage 0 で確認）。
