# Phase 5 設計・検証・Modal RTX-PRO-6000 実行計画（Sampling T=1.0 / Thinking-ON 本番整合）

本ドキュメントは、実運用推論プロファイルに完全整合させた DFly2 Phase 5 学習計画および `main`（`04c0d99`, `d3bdef6`, `f153830`）の実装監査ポイントをまとめたレビュー用計画書です。

---

## 1. 実運用ターゲットプロファイル

| 項目 | 本番設定 | 備考 |
|---|---|---|
| **ターゲットモデル** | `higa2515/Qwen3.8-27B-QSA-BF16`（実機推論は Q4_K_M / FP8 等） | 64 層（GDN 48 + QSA 16、`interval=4`）、`paired_layers=(51, 55, 59)`、$\gamma=5$ |
| **思考モード** | **Thinking ON**（`enable_thinking=True`, `reasoning_effort="xhigh"`） | 本番運用は `<think>...</think>` あり（NoThink は原則使わない） |
| **デコード設定** | `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0` | **Greedy（`T=0.0`）は原則不使用** |
| **ドラフト語彙制約** | `configs/draft_vocab/draft_vocab_48k_v2.txt`（48K ショートリスト） | 学習はフル 15 万語彙、推論／検証時に 48K マスク適用 |

---

## 2. `main` に反映済みの実装と監査対象（`04c0d99`, `d3bdef6`, `f153830`）

1. **`src/qsa_dfly2/fast_ops.py`**
   - `_filtered_sampling_probs`: `temperature` スケーリング → 任意 `vocab_mask` → `top_k` → softmax → `top_p`（累積確立切断＋再正規化、vLLM/HF 標準順 `top_k -> top_p`）。
   - `sampling_acceptance_metrics`: 上記フィルタ適用後の Teacher 分布 $p$ と Drafter 分布 $q$（48K `draft_vocab_mask` 付き）の確率重なり $\alpha_k = \sum \min(p_k, q_k)$ と期待受理長 $\tau = 1 + \sum_{k=1}^\gamma \prod_{j \le k} \alpha_j$ を算出。
   - `_topk_dpace_from_logits` / `_lk_dpace_from_logits_lean` / `fast_chunked_lk_dpace_loss`:
     - `dpace_target="overlap"`（Sampling 実運用向け既定）、`"teacher_argmax"`、`"data"` の切替に対応。
     - `teacher_top_k` / `teacher_top_p` オプションにより、Teacher の `top_k=20, top_p=0.95` 切断分布上での蒸留実験も可能。
   - `maybe_enable_fp8_teacher(granularity="per_row")`: `torchao` の `PerRow()` 量子化を優先使用（右パディング入りバッチの量子化誤差隔離）。
2. **`src/qsa_dfly2/data_v2.py`**
   - `has_valid_anchor(msk, gamma=5)`: インデックス `>= 1` に連続 $\gamma + 1$ トークンの生成区間がある文書のみ保持。
   - `Source.key_fn`＋`iter_docs`: `conv(row, tok)` 前に `is_heldout` 判定して `split="val"` を高速化（学習・検証 1% 厳密分離）。
   - `make_sources(ja_nothink_weight=0.0)` / `build_domain_streams`: 既定 `ja_nothink_weight=0.0`（`ja` ドメインは自前 `ja-think-qwen38-27b` 100%）、その他 `code`（`whittle_code`, `dao_code`, `mero_code`, `jonas_code`）、`math`（`whittle_math`, `mero_math`, `jonas_math`）、`en`（`dao_en`, `mero_en`, `jonas_en`, `whittle_en`, `ukisai`）を均等層別。
3. **`scripts/train_dfly2_online.py`**
   - `build_optimizer_param_groups`: 1D パラメータ、`norm`、`bias`、`inj_gate`、`mask_emb` を `weight_decay=0.0` に分離し、2D 行列重みのみ `--weight-decay 0.01` を適用（旧 1 グループ `resume_state.pt` 読込時のフォールバックあり）。
   - `sort_domains_by_length`: ステップ内の 4 ドメインをバケット長でソートし、`teacher_batch=2` の交差パディングを最小化。
   - `domain_chunk_divisor`: `--domain-loss-balance equal` で各ドメインの有効勾配重みをチャンク数に依存せず均等化。
   - `_load_mtp_fusion_from_hf`（`--reinit-mtp-fusion` 対応）: `model.safetensors.index.json` / shard から直接 `mtp.*` 融合重みを取得可能。
   - `run_validation`: `sampling_tau`（`--eval-temperature 1.0 --eval-top-k 20 --eval-top-p 0.95`＋`--eval-draft-vocab`）を主選定指標（`--select-metric sampling_tau`）とし、`greedy_tau` / `oracle_greedy_tau` / `teacher_data_agree` / `raw_val_tau` を併記。
4. **`scripts/modal_train_phase5.py`**
   - **GPU**: Modal `RTX-PRO-6000`（96GB Blackwell, ~$3.03/hr）、`cpu=8`, `memory=65536`, `timeout=8h`。
   - **コンテナイメージ**: `nvidia/cuda:12.8.1-devel-ubuntu24.04` + Python 3.12 + PyTorch (`cu128`) + `transformers>=5.0`, `datasets`, `safetensors`, `torchao`, `flash-linear-attention`, `hf_transfer`, `rclone`。
   - **永続ストレージ**: Modal Volume `dfly2-phase5`（`/vol`）に `HF_HOME=/vol/cache/huggingface`, `TORCHINDUCTOR_CACHE_DIR=/vol/cache/torchinductor`, `TRITON_CACHE_DIR=/vol/cache/triton`, `/vol/warmstart/best.safetensors`, `/vol/runs/{run_id}` を保存。`finally: vol.commit()` 保証＋`checkpoints/resume_state.pt` 存在時の自動レジューム。
   - **認証情報**: ローカルの `HF_TOKEN` と base64 化 `~/.config/rclone/rclone.conf` を `modal.Secret.from_dict` でランタイム注入（イメージ焼き込みなし）。
5. **`scripts/gen_ja_think_vllm.py` & `colab/launch_gen_ja_think.sh`**
   - `--temperature 1.0 --top-p 0.95 --top-k 20 --greedy-ratio 0.0`、`RequestOutputKind.DELTA`（`OutputAccumulator`）、`16384`/`20480` コンテキスト長、Drive 経由 `prompts_pool.json` 跨ぎ VM 再開に対応。

---

## 3. Modal 段階的実行計画（Starter 無料枠 $30/月 以内）

### Stage 0: 20-step スモークテスト＆キャッシュ構築（目安 ~$0.6）
```bash
modal run scripts/modal_train_phase5.py --smoke
```
- **目的**: Blackwell (`sm_120`) + Modal 環境で PyTorch cu128 / `torchao` PerRow FP8 / `flash-linear-attention` / `torch.compile` が正常動作するか検証。
- Phase 4 `best.safetensors` から warm-start し、Step 0 / 10 / 20 でベースラインの `sampling_tau`・ドメイン別内訳・`t_T` / `t_D` / Peak VRAM を確認。
- 同時に `/vol/cache` に 27B モデルと compile キャッシュを構築。

### Stage 1: 短時間アブレーション（各 20–50 steps、目安 ~$0.3–$0.4 / run）
Stage 0 でキャッシュ済み Volume を使い、以下を比較（1 実験ずつ少額で確認）：
1. **A1（Nucleus 蒸留比較）**: 既定（フル分布 + Top-K 128 近似） vs `--teacher-top-k 20 --teacher-top-p 0.95`（本番の選択範囲内だけに集中させる効果検証） vs `--loss-mode exact`。
2. **A2（スループット比較）**: 現行（`teacher_batch=2`, `anchor_batch=128`） vs `--teacher-batch 4 --anchor-batch 256`（96GB VRAM 空き余裕を活用した高速化余地の測定）。
3. **A3（初期化・MTP 結合比較）**: Phase 4 warm-start そのまま vs `--reinit-mtp-fusion`（`inj_*` 再初期化）。

### Stage 2: Phase 5 本番 1500-step 学習（目安 ~$16）
Stage 1 で最も `sampling_tau` と安定性が高かった設定で完走させる：
- `--steps 1500 --eval-every 100 --save-every 250 --val-samples 32`
- `--lr 8e-5 --weight-decay 0.01 (no_decay 分離) --warmup-steps 80`（cosine decay 10%）
- `--dpace-target overlap --select-metric sampling_tau --domain-loss-balance equal`
- `--eval-draft-vocab /app/configs/draft_vocab/draft_vocab_48k_v2.txt`
- 合計見積：**Stage 0 ($0.6) + Stage 1 (~$1.5) + Stage 2 ($16) ≒ $18〜$19**（$30 無料枠内）。

### Stage 3: Phase 5 完了後の次期精度改善テーマ
- **長文外挿**: `--max-pos-offset 65536` を有効にした後半ファインチューニング。
- **実自己回帰評価**: `IntraBlockCorrection.forward_slot` を使った逐次ロールアウトでの `sampling_tau` 実測（Teacher Forcing `forward_parallel` との乖離把握と Scheduled Sampling 検討）。
- **JA `<think>` データ増強**: JA ドメインが遅れる場合、`T=1.0, top_k=20, top_p=0.95` 設定で `higa2515/ja-think-qwen38-27b` を追生成（現状 5,000 行は主に旧 `T=0.6` / `greedy 0.15` 生成）。

---

## 4. Codex AstraHigh & Neon High へのレビュー観点（Q1–Q5）

本 PR のコメントにて、以下の 5 観点から具体的な指摘（**P0: 実行前必須修正 / P1: 精度・安全性上の重要懸念 / P2: 改善提案**）および **Go / No-Go 判定** を求めます：

- **Q1（Speculative Sampling 数学・損失・評価の妥当性）**:
  `_filtered_sampling_probs`・`sampling_acceptance_metrics` の確率式（`top_k=20 -> top_p=0.95` 順序、48K マスク適用位置）および `dpace_target="overlap"` / `--teacher-top-k 20 --teacher-top-p 0.95` の妥当性。`_topk_dpace_from_logits`（`topk=128` 近似）との整合性、`forward_parallel` 評価と実推論 `forward_slot` 逐次生成の差（Exposure Bias）への影響。
- **Q2（データミックス・Thinking-ON 整合・テンプレート）**:
  `ja_nothink_weight=0.0`（`ja_think` 100%、現状 ~5,000 行は旧 `T=0.6` 生成）のエポック繰り返し／過学習リスク、および `code`/`math`/`en` 全ソース（`whittle`, `dao`, `mero`, `jonas`, `ukisai`）において Thinking ON・公式チャットテンプレート・トークン境界の不整合や偏りがないか。特に再トークナイズ系（`mero`, `ukisai`）の悪影響有無。
- **Q3（最適化・モデル構造・短文／長文学習）**:
  `build_optimizer_param_groups` の対象分け漏れ有無（`DFly2Drafter` / `IntraBlockCorrection` 全パラメータ確認）、Phase 4 チェックポイントから `lr=8e-5` warm-start する際の妥当性、`domain_loss_balance="equal"` 時のドメイン間バランス、`fp8_teacher` (`per_row`) と 48K `draft_vocab_48k_v2.txt`（Thinking ON 時および日本語トークン含むカバレッジ）の懸念点。
- **Q4（Modal `RTX-PRO-6000` 実行スクリプトの信頼性・コスト・依存関係）**:
  `scripts/modal_train_phase5.py` における依存バージョン互換（`cuda:12.8.1` + `torch` cu128 + `torchao` + `flash-linear-attention` + `transformers>=5.0`）、`torch.compile` 静的/動的バケット長（`1024..16384`）で再コンパイル多発・キャッシュ肥大化や timeout が起きないか、Volume `commit` / `resume` / `rclone` / `HF_TOKEN` 周りの失敗モード。
- **Q5（総合判定とアクションリスト）**:
  Stage 0（`--smoke`）に進んでよいかの **Go / No-Go**、および P0 / P1 / P2 優先度別の推奨対応。
