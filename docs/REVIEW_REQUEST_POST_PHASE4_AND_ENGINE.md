# Phase 4 完了レポート ＆ DFly2 vs Built-in MTP / 次期学習・エンジン実装 総合レビュー依頼

## 1. レビュー対象リポジトリ・コミット
1. **学習・蒸留パイプライン（Private）**: `https://github.com/kuraneko1/qsa-dfly2`（ブランチ: `main` @ `86aeb93`）
   - 主対象: `src/qsa_dfly2/model.py`, `src/qsa_dfly2/fast_ops.py`, `scripts/train_dfly2_online.py`, `colab/launch_phase4_1pct.sh`, `docs/PHASE5_G4_OPTIMIZATION_NOTES.md`
2. **ネイティブ CUDA 推論エンジン（Public）**: `https://github.com/kuraneko1/IKISUGI`（ブランチ: `main` @ `ef0e70b67`）
   - 主対象: `engine/src/qsa27b/dfly2_drafter.cuh`, `engine/src/qsa27b/qsa27b_engine.cu`, `engine/src/qsa27b/qsa27b_kernels.cuh`, `engine/src/qsa27b/qsa27b_hmma.cuh`

## 2. プロジェクト背景・ハードウェア環境
- **ターゲットモデル**: **Qwen3.8-27B QSA v2**（48 Gated DeltaNet + 16 QSA v2 Sparse Attention 層、`vocab=248,320`、`hidden=5120`、`H=24 / HKV=4 / HD=256`、`rope_dim=64`）
  - 学習教師: `higa2515/Qwen3.8-27B-QSA-BF16`（G4 上で W8A8 FP8、`_qsa_indexer` は FP32 維持）
  - 実機推論: `Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf`（`blk.64.*` に Qwen3.8 公式内蔵 MTP 1 層 Q6_K/Q8_0 を含む）
- **学習環境**: Colab G4（`NVIDIA RTX PRO 6000 Blackwell Server Edition`, 95.0 GiB GDDR7, `sm_120`, `torch 2.14.1+cu130`、残高 `818.46 CCU`）
- **ローカル推論・検証環境**: Z170 PC GPU1（`Tesla PG500-216` 32GB / Volta `sm_70`, HBM2 `~1,134 GB/s`）＋ 20 TiB Google Drive ＋ Z170 SATA（空き `844 GB`）

---

## 3. Phase 4 学習結果レポート（完了・Z170 回収・SHA256 検証済み）

### 3.1 学習設定・計算効率
- **初期化**: Phase 3 Step 650 `best.safetensors` からの Warm Start
- **設定**: `STEPS=1500`、`SEQ_LEN=8192`、`teacher_batch=2`、`anchors_per_seq=1024`、`anchor_batch=128`、`chunk_blocks=64`、`loss_mode=topk(128)`（tail-aware）、`MAX_POS_OFFSET=0`、`LR=8e-5`（warmup 80 → cosine `8e-6`）、4 ドメイン均等（`math`/`code`/`en`/`ja`）、80/20 On-policy + QSA 長文、応答 85%（5 先境界＆同一文書マスク適用）
- **G4 実測スループット**:
  - 定常 **`12.70 ± 0.05 s/step`**（`t_T=7.5s` [59%], `t_D=5.1s` [41%]）、**`1,613 draft_tok/s`** / **`2,580 teacher_tok/s`**
  - GPU 稼働 **`100%`**、VRAM 常駐 `39.46 GB` / **ピーク `52.72 GB`** / 予約 `65.6 GB`（空き ~32 GB）
  - 総消費: **`~78.4 CCU`**（途中 Step 300 で `AsyncGDriveUploader` 適用により 100 step ごとの 6〜14 分アイドルを 9 秒へ短縮）

### 3.2 検証セット `val_tau` 推移（BF16 教師・全 128 アンカー評価）
※Step 301 再開時に `--seed 4097` としたため、Step 400〜1500 は同一の新規 12 本検証セット上で評価。

| Step | 全体 `val_tau` | `math` | `code` | `en` | `ja` | Slot 1 → 5 受理率 |
|---:|---:|---:|---:|---:|---:|---|
| 0（Phase 3 best） | `1.9857` | `1.992` | `2.268` | `2.066` | `1.618` | `52.8% → 20.6%` |
| 100 | `2.1292` | `1.994` | `2.248` | `2.019` | `2.255` | `56.8% → 24.7%` |
| 200 | `2.1813` | `2.150` | `2.402` | `2.111` | `2.062` | `59.2% → 27.4%` |
| 300 | `2.2577` | `2.255` | `2.510` | `2.190` | `2.075` | `61.1% → 28.5%` |
| 400（新検証セット） | `2.3477` | `2.586` | `2.245` | `1.839` | `2.720` | `60.0% → 31.0%` |
| 700 | `2.5608` | `2.807` | `2.385` | `1.914` | `3.137` | `63.7% → 35.6%` |
| 1000 | `2.6137` | `2.910` | `2.434` | `1.964` | `3.146` | `64.9% → 36.6%` |
| **1300（BEST）** | **`2.6168`** | **`2.922`** | **`2.455`** | **`1.983`** | **`3.107`** | **`64.9% → 36.8%`** |
| 1500（Final） | `2.6105` | `2.929` | `2.465` | `1.985` | `3.063` | `64.9% → 36.6%` |

---

## 4. Z170 実機推論ベンチマーク ＆ DFly2 vs Built-in MTP 詳細比較

環境: Z170 GPU1（`Tesla PG500-216` 32GB `sm_70`）、`IKISUGI`（`strata-qsa27b`）、`Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf`、`ctx=8192`。

### 4.1 ターゲット検証コスト（`VERIFY_T=1..6` 実測）
- `T=1`: `25.75 ms` (`38.8 tok/s`)
- `T=2`: `31.76 ms` (`1.23×`)
- `T=3`: `37.95 ms` (`1.47×`)
- `T=4`: `45.96 ms` (`1.78×`)
- `T=5`: `53.63 ms` (`2.08×`)
- `T=6`: `60.40 ms` (`2.35×`)

### 4.2 6 プロンプト横断比較（Plain vs DFly2 Phase 4 vs Built-in MTP `blk.64`）

| プロンプト | Plain | DFly2-P4 (FP16, `th=0.55`) | Built-in MTP (`k=2`) | Built-in MTP (`k=3`) |
|---|---:|---:|---:|---:|
| **Code BinSearch 128t** | `38.04` | `53.32` (`τ=3.00`) | `65.33` (`τ=2.84`) | **`67.53 tok/s`** (`τ=3.58`, `1.78×`) |
| **Math 17*23 `<think>` 96t** | `38.15` | `48.34` (`τ=2.85`) | `59.23` (`τ=2.75`) | **`61.49 tok/s`** (`τ=3.38`, `1.61×`) |
| **Reasoning Prime `<think>` 96t** | `37.94` | `39.02` (`τ=1.67`) | `55.39` (`τ=2.31`) | **`55.45 tok/s`** (`τ=2.62`, `1.46×`) |
| **JA Tech（非思考 128t）** | `37.66` | `37.36` (`τ=1.42`) | **`46.90 tok/s`** (`τ=1.98`, `1.25×`) | `45.31` (`τ=2.04`) |
| **JA Python（非思考 128t）** | `37.86` | `39.71` (`τ=1.72`) | `54.99` (`τ=2.37`) | **`55.39 tok/s`** (`τ=2.69`, `1.46×`) |
| **JA Culture（`<think>` 128t）** | `37.89` | `38.22` (`τ=1.63`) | `55.92` (`τ=2.33`) | **`57.31 tok/s`** (`τ=2.63`, `1.51×`) |
| **6 項目平均** | **`37.92`** | `42.66` (`1.12×`) | `56.29` (`1.48×`) | **`57.08 tok/s` (`1.51×`)** |

### 4.3 `--profile` 内訳比較 ＆ Milestone 13（`--dfly2-q8` + `th=0.30`）改善実測

**Code BinSearch 128t**:
- **DFly2 FP16 (`th=0.55`)**: `bb=5.01ms | corr=2.34ms | head=4.89ms | verify=43.17ms | sum=55.58ms` → `54.59 tok/s` (`82/92`, `τ=3.158`)
- **DFly2 FP16 (`th=0.30`)**: `bb=5.01ms | corr=2.55ms | head=5.31ms | verify=45.00ms | sum=58.04ms` → `54.68 tok/s` (`88/109`, `τ=3.200`)
- **DFly2 Q8_0 (`--dfly2-q8`, `th=0.30`, `1.39 GiB`)**: `bb=3.47ms | corr=1.33ms | head=5.31ms | verify=45.31ms | sum=55.58ms` → **`57.10 tok/s`** (`88/109`, `τ=3.200`, 精度劣化ゼロ)
- **DFly2 FP16 (`th=0.0`)**: `mean_tau = 3.909`（`96/149` — 純粋受理長は MTP `k=3` の `3.686` を上回るが、`T=6` 検証＋FP16 ドラフト負荷で `52.15 tok/s` に低下）
- **Built-in MTP `k=3` (`+0.33 GiB` Q6_K/Q8_0)**: `mtp_layer=2.08ms | head=4.43ms | verify=45.36ms | commit+kv=0.56ms | sum=52.43ms` → **`69.20 tok/s`** (`94/99`, `τ=3.686`)

**Math `<think>` 96t**:
- **DFly2 FP16 (`th=0.55`)**: `48.34 tok/s` (`τ=2.846`)
- **DFly2 Q8_0 (`th=0.30`)**: `bb=3.44ms | corr=1.44ms | head=5.74ms | verify=47.87ms | sum=58.65ms` → **`52.82 tok/s`** (`60/84`, `τ=3.222`)

**JA Culture `<think>` 128t**:
- **DFly2 FP16 (`th=0.55`)**: `bb=4.94ms | corr=1.34ms | head=2.80ms | verify=33.20ms`、平均提出 `0.93` 本、78/128 tok が通常バックオフ → `38.22 tok/s` (`19/28`, `τ=1.633`)
- **Built-in MTP `k=3`**: `mtp_layer=1.76ms | head=3.75ms | verify=38.83ms`、平均提出 `1.90` 本、バックオフ 0 → **`57.84 tok/s`** (`80/93`, `τ=2.633`)

---

## 5. 今回レビューしてほしい 3 つの重点テーマ

### テーマ A: なぜ Built-in MTP と DFly2 でここまで差がついたか（根本原因の切り分け）
1. **アーキテクチャ・実装上のバグや訓練/推論の非対称性が残っていないか**
   - 例: `dfly2_drafter.cuh` の推論計算（`inj_proj`, `mask_emb`, `k_dfly2_prep_qkv_blk`, `k_dfly2_block_attn_part_f16`, `refine_slot`, `snap_top_blocks` の現在ブロック和集合一致、RoPE 位置、`ZeroCenteredRMSNorm` の `+1` 畳み込み）と `src/qsa_dfly2/model.py` の間に微妙な不一致がないか？
   - **重要確認**: Phase 4 で学習側に追加した **P0-1（現在ブロック和集合）** が `dfly2_drafter.cuh` の `k_dfly2_block_attn_part_f16` 側と完全一致しているか？
2. **学習データ量（49M tok vs 数兆 tok）・日本語 `<think>` 欠如・BF16 教師 vs Q4_K_M ターゲットの量子化ズレ** のうち、どの要因が最も大きく効いているか？
3. **なぜ `Code` では `th=0.0` で `τ=3.909` 出るのに `JA` では `τ=1.63` 止まりなのか**（学習データの問題か、検証時の `draft_thresh` / `adaptive_spec` の問題か、実装パリティの問題か）。

### テーマ B: DFly2 で `τ` を伸ばし MTP を超えるための Phase 5 学習戦略
1. **データ設計**: 日本語 `<think>` On-policy データ不足の解消法、80/20 比率・ドメイン配分・`whittle`/`DaoCloud`/`Takenoko` の改善案。
2. **BF16 教師 vs Q4_K_M 配備ターゲットのギャップ対策**: 4bit 量子化ターゲットに対してドラフターの受理率を上げる方法（温度・label smoothing・QAT/Q4 ターゲット蒸留・`loss_mode=exact` vs `topk`）。
3. **SpecZip（`arXiv:2611.35534`）導入の妥当性**: `last_hidden` + QSA 3 層 KV を PCA-RWF 16× 圧縮して G4 でキャッシュ生成 → Z170 PG500 32GB（CCU 0 円）でマルチエポック学習する案は現実的か（特に QSA KV + index の圧縮・復元コストと train-serve mismatch の観点）。
4. **DFly2 アーキテクチャ自体の見直し**: 3 層 vs 1〜2 層、`IntraBlockCorrection` の必要性、MTP 初期化重みの活かし方、長文（32K〜256K）での MTP との優位性境界。

### テーマ C: `IKISUGI` 現エンジン実装（`sm_70` Volta）のボトルネック＆バグ監査
1. **DFly2 ドラフトのさらなる高速化**:
   - 現在 Q8_0 で `backbone=3.47ms + corr=1.33ms + draft_head(5x)=5.31ms = 10.11ms`。
   - Q4_0 / Q4_K 化、DFly2 側の CUDA Graph 化、`draft_head`（248K 語彙の `lm_head` を最大 5 回呼んで `5.31ms` 消費している！）のバッチ化・語彙枝刈り（Top-K / short-list）や並列化の現実的な短縮幅。
2. **`VERIFY_T=2..6` の短縮余地**:
   - 現在 `T=1: 25.75ms → T=4: 45.96ms → T=6: 60.40ms`。Volta `sm_70` において、なぜ `T=6` が `2.35×` かかっているのか（`native_mmvq` / `native_mmvq_il` / `k_gdn_seq` / `k_qsa_sparse_attn_part_f16` / `lm_head` のどこが律速か）と、現実的にどこまで削れるか。
3. **Built-in MTP（Milestone 12）実装の監査**:
   - `qsa27b_engine.cu` の `mtp_kv_only` / `mtp_round` / `k_mtp_dense_attn_part_f16` に潜在バグ（長文 chunk 境界、RoPE 位置、adaptive back-off 時の KV 同期、VRAM/CUDA Graph 化余地）がないか。

---

## 6. 返却場所・形式
- **返却先ファイル**: `docs/REVIEW_RESULT_POST_PHASE4_AND_ENGINE.md`（`kuraneko1/qsa-dfly2` の `main` ブランチへ commit & push してください）
- **構成**:
  1. エグゼクティブサマリー（DFly2 vs MTP の差の主因トップ 3 と、DFly2 で逆転するための最短ロードマップ）
  2. テーマ A（実装パリティ監査・MTP との差の原因分解）
  3. テーマ B（Phase 5 学習・データ・SpecZip 設計の具体案）
  4. テーマ C（`IKISUGI` エンジンのコード監査・ボトルネック改善案・優先度付きアクション表）
