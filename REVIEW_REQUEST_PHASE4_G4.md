# Phase 4 DFly2 学習コードレビュー依頼（G4 Blackwell 最大効率 & 学習手法の妥当性）

## 1. リポジトリ & 対象コミット
- **GitHub Repository**: `https://github.com/kuraneko1/qsa-dfly2`（Private, branch: `main`）
- **対象モデル**: `higa2515/Qwen3.8-27B-QSA-BF16`（48 GDN + 16 QSA v2 Sparse Attention 層）向け 3 層 DFly2 ドラフター（ペア層 `[51, 55, 59]`, $\gamma=5$, ブロック長 6, 約 1.31B params）
- **実行ターゲット GPU**: **Colab G4 — NVIDIA RTX PRO 6000 Blackwell Server Edition**（`sm_120`, 96GB GDDR7, 1,597 GB/s, 500 TFLOPS BF16 / 1,000 TFLOPS FP8）

## 2. レビュー対象ファイル（全 4 ファイル）
1. `src/qsa_dfly2/model.py`
   - `DFly2Drafter.forward()`（`torch.compile` 用統合エントリポイント）
   - `DFly2Block.forward()` / `AttentiveHiddenCorrection.forward_parallel()`（`F.scaled_dot_product_attention(..., enable_gqa=True)` 化）
2. `src/qsa_dfly2/fast_ops.py`
   - `gather_block_kv_fixed`（静的シェイプ KV Gather）
   - `fast_chunked_lk_dpace_loss`（`loss_mode="topk"`, `topk=128`, `chunk_blocks=64`）
   - `maybe_enable_fp8_teacher`（`Float8DynamicActivationFloat8WeightConfig` W8A8 FP8 on `sm_89+`）
   - `maybe_enable_fp8_drafter`（`Float8LinearConfig` on `sm_89+`）
3. `scripts/train_dfly2_online.py`
   - `StratifiedTokenStream`（80% On-policy Qwen3.8-27B 生成データ + 20% QSA 長文コーパスの 4 ドメイン均等ストリーム：`DaoCloud/Qwen3.8-27B-Drafter-SFT`, `logic65/whittle-distill-qwen3.8-27b`, `Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K`, `OpenR1-Math-220k`, `fineweb-edu`, `fineweb-2/wiki ja`）
   - `loss_mask` / `answer_start` / `<|im_start|>assistant` による **85% Assistant 応答集中アンカーサンプリング**
   - `run_teacher_batch_on_gpu`（`--teacher-batch 2` バッチ推論）＋非同期 `torch.cuda.Event` 計測
4. `colab/launch_phase4_1pct.sh`
   - 実行ハイパーパラメータ（`STEPS=1500`, `LR=8e-5`, `WARMUP_STEPS=80`, `SEQ_LEN=8192`, `ANCHORS_PER_SEQ=1024`, `ANCHOR_BATCH=128`, `TEACHER_BATCH=2`, `DATA_MIX=onpolicy`, `MAX_POS_OFFSET=262144`）
   - Phase 3 Step 650（`gdrive:qsa-dfly2-archive/dfly2-p3/best.safetensors`）からの Warm Start

## 3. 現状の実測ベースライン（参考値）
- **Phase 3（旧コード：Off-policy、`B=1` Teacher、`torch.compile` がサブメソッド直呼びで素通り）@ Colab G4**:
  - `10.5 s/step`（`t_T=6.3–7.4s`, `t_D=3.8s`, `vram=39.1 GB / 96 GB`）
  - 650 steps（`19.2M` unique teacher tok）到達時 `val_tau = 2.2307`（`math=3.254, code=2.344, en=1.672, ja=1.653`）
- **新コード（`enable_gqa=True` + 真の `torch.compile(drafter)` + `B=2` Teacher）@ A100-80GB 疎通実測**:
  - 初回コンパイル約 350 秒後、定常 `t_D = 4.5s`（`anchors_per_seq=512`）、実確保 `vram = 39.3 GB`

## 4. レビュー観点（最優先 2 点）
### 観点 A：G4（Blackwell 96GB `sm_120`）での「最大学習効率・CCU コスパ」
- `B=2` Teacher を `B=4`（4 ドメイン一括）にすべきか、VRAM 96GB 内でどこまで `anchor_batch` / `anchors_per_seq` / `teacher_batch` を詰められるか
- `gather_block_kv_fixed` の HBM コピー帯域（毎ステップ数十〜百 GB）や `apply_partial_rope` のボトルネックを削減できるか
- `torch.compile(raw_drafter)` の初回 350 秒コンパイル短縮（`mode`, `dynamic=False`, autotune 設定等）や、`lm`（Teacher）側への `torch.compile` 適用の是非
- `Float8DynamicActivationFloat8WeightConfig`（Teacher）と `Float8LinearConfig`（Drafter）の `sm_120` での精度・速度・落とし穴
- `fast_chunked_lk_dpace_loss`（`topk=128` vs `exact`、chunk サイズ）の計算効率

### 観点 B：DFly2 ドラフター学習方法の妥当性（論文 `arXiv:2611.34776v1` 基準）
- 80% On-policy + 20% QSA 長文ミックスと 85% Assistant 集中 `loss_mask` サンプリングに分布バイアス・バグ・エッジケースがないか（特に `DaoCloud` の `loss_mask` と `Takenoko` JA の `<think>` なしフォーマット混在）
- `pos_delta`（最大 262K ランダム RoPE オフセット）を `ctx_k` と `cos_blk/sin_blk` に掛ける実装の数学的正しさ（KV キャッシュの元 RoPE との整合性・二重回転リスク等がないか！）
- `LK-DPACE` 損失（`kl_w = lam.clamp(min=0.25)`, `dpace_alpha=0.5`, `topk=128` 近似）と `LR=8e-5` / Cosine 減衰 / Warm Start の妥当性
- 1,500 steps × `anchors_per_seq=1024` の学習スケジュールで本当に `tau` が伸びるか、他に致命的な改善ポイントがないか

## 5. レビュー結果の返却場所・フォーマット
- **返却先ファイル**: `https://github.com/kuraneko1/qsa-dfly2` の **`docs/REVIEW_RESULT_PHASE4_G4.md`**
- **返却方法**: `main` ブランチへ直接 commit & push（またはブランチを切って PR 作成）
- **記載フォーマット**:
  1. **P0（致命的バグ・数学的誤り・OOM/精度劣化要因）** — ファイル名・行番号・原因・具体的修正コード案
  2. **P1（G4 学習効率・CCU コスパを大きく改善する最適化）** — 期待スピードアップ・実装案
  3. **P2（学習手法・ハイパーパラメータ・データ設計の改善提案）** — 妥当性評価と推奨設定
  4. **総評（このまま Phase 4 G4 を回して良いか：GO / FIX-THEN-GO）**
