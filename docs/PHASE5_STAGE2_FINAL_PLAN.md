# Phase 5 Stage 2 最終実行計画（1,500-step / `ja-think-qwen38-27b-t10` / Modal RTX-PRO-6000）

本ドキュメントは、PR #3（`9c73031`）マージ後の RTX-PRO-6000 向け実装・パイロット学習結果・新規 `T=1.0` 日本語データセット監査結果を踏まえた **Phase 5 Stage 2（1,500-step 本学習）の最終計画書** です。  
Stage 2 本学習の起動前に、**Astra High / Opus 5.5 Xhigh / Neon High** による三者独立レビュー（PR レビュー）を実施します。

---

## 1. 目的・実運用ターゲットプロファイル

| 項目 | 本番ターゲット仕様 | 備考 |
|---|---|---|
| **ターゲットモデル** | `higa2515/Qwen3.8-27B-QSA-BF16`（語彙 `248,320`） | 64 層（GDN 48 + QSA 16、`interval=4`）、`paired_layers=(51, 55, 59)`、$\gamma=5$ |
| **思考モード** | **Thinking ON**（主に `reasoning_effort="low"`、一部 `xhigh`） | `<think>...</think>` あり |
| **デコード設定** | `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0` | Greedy（`T=0.0`）は原則不使用 |
| **評価・配備ショートリスト** | [`configs/draft_vocab/draft_vocab_48k_v2.txt`](../configs/draft_vocab/draft_vocab_48k_v2.txt)（48,128 語） | 学習損失は全 248,320 語彙、検証指標 `sampling_tau` 算出・推論配備時に 48K マスク適用 |

---

## 2. これまでの検証実績（PR #3 以降 `946d85c..HEAD` と実測）

### 2.1 コード改修（`946d85c..HEAD`）
- **`946d85c`**（[`src/qsa_dfly2/model.py`](../src/qsa_dfly2/model.py) / [`scripts/modal_train_phase5.py`](../scripts/modal_train_phase5.py)）:
  - `_gqa_sdpa()` を導入し、GQA のクエリヘッドをクエリ長方向へ折り畳むことで PyTorch `2.11.0+cu128` における Math SDPA フォールバック（`90.29 GiB` OOM）を解消。ピーク VRAM を **`46.8–48.6 GB` / 96 GB** へ低減。
  - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` および `HF_XET_HIGH_PERFORMANCE=1` を有効化。
- **`2ad67ee`**（[`src/qsa_dfly2/fast_ops.py`](../src/qsa_dfly2/fast_ops.py) / [`scripts/train_dfly2_online.py`](../scripts/train_dfly2_online.py)）:
  - `_build_quant_config(set_inductor_config=False)` を追加し、`torchao` の `Float8DynamicActivationFloat8WeightConfig` がグローバルの `inductor_cfg.coordinate_descent_tuning` を勝手に `True` に書き換える問題（Step 1 で 32 分間スタック）を解消。明示的に `coordinate_descent_tuning = False` / `coordinate_descent_check_all_directions = False` を固定。
- **`a4f8d17`**（[`scripts/train_dfly2_online.py`](../scripts/train_dfly2_online.py) / [`scripts/modal_train_phase5.py`](../scripts/modal_train_phase5.py)）:
  - `rclone_upload_file` へ `timeout_sec=300.0` と `--timeout=60s --contimeout=30s --retries=2` を追加。
  - `AsyncGDriveUploader.last_uploaded_best_step` により、最終 `finally:` ブロックでの `best.safetensors`（`2.81 GB`）重複アップロード（終了後ハング原因）をスキップ。
  - `_resolve_warm_start_path()` を追加し、`/vol/...` 直接パス指定およびリモートパスごとの SHA1 ハッシュキャッシュファイル名に対応（Phase 4 重みとのキャッシュ衝突を防止）。
- **`d4cf9a6`（本 PR 含み）**（[`src/qsa_dfly2/data_v2.py`](../src/qsa_dfly2/data_v2.py) / [`scripts/train_dfly2_online.py`](../scripts/train_dfly2_online.py) / [`scripts/modal_train_phase5.py`](../scripts/modal_train_phase5.py)）:
  - `--ja-think-hf-id`（既定値 `higa2515/ja-think-qwen38-27b` 後方互換維持）と `--seed`（Modal ランナー固定値 `5001` を引数化）を公開。
  - `build_resume_fingerprint` と `run_meta.json` に `ja_think_hf_id`（および `run_meta.json` に `seed`）を記録し、データセット切替時の誤再開を防止。

### 2.2 Modal `RTX-PRO-6000` 実測ベンチマーク
1. **Stage 0 スモーク（`dfly2-p5-smoke`, 20 step, `topk=128`, `lr=8e-5`, `val_samples=16`）**:
   - 全 20 step 正常完走（`366.37s`, Peak VRAM `46.83 GB`, `fp8_teacher_granularity_used="per_row"`, `fp8_drafter=True`, `fla_enabled=True`, `coordesc=False`）。
   - `sampling_tau`: Step 0 `2.8845` (`v48k_mass=0.9859`) → Step 10 `2.8366` → Step 20 `2.8311`（Step 0 `best.safetensors` 保全確認）。
2. **Stage 1 A1 損失比較（30 step, `lr=8e-5`, `warmup=10`, `val_samples=24`, seed `5001`）**:
   - `topk=128`: `6.834 s/step` (`t_T=4.68s, t_D=2.11s`), Peak VRAM `46.83 GB`, Step 0 `2.8114` → Step 30 `2.7569`。
   - `exact`: `7.043 s/step` (`t_T=4.68s, t_D=2.33s`), Peak VRAM `48.61 GB`（`+0.21 s/step` / `+1.78 GB` のみ）、Step 0 `2.8114` → Step 30 `2.7569`。
   - **判断**: 248,320 全語彙に対して近似バイアスのない **`--loss-mode exact` を採用**。
3. **250-step Exact パイロット（`dfly2-p5-pilot`, `--loss-mode exact`, `lr=5e-5`, `warmup=30`, `val_samples=32`, `eval_every=50`）**:
   - **`31.03 min` (`1861.71s`)・`6.614 s/step`（`avg_t_T=4.33s, avg_t_D=2.11s`）・Peak VRAM `48.61 GB`** で全 250 step 単調改善完走（`2.79M` teacher tokens, `3.84M` draft tokens）。
   - `sampling_tau` 推移：Step 0 **`2.7399`** → Step 50 `2.7744` → Step 100 `2.7986` → Step 150 `2.8200` → Step 200 `2.8406` → **Step 250 `2.8429` (`+0.1030`)**
     - ドメイン別（Step 0 → 250）: `math`: `3.2443 → 3.3655 (+0.1212)` / `code`: `2.5140 → 2.5477 (+0.0337)` / `en`: `3.1497 → 3.3079 (+0.1582)` / `ja`: `2.0518 → 2.1504 (+0.0986)`
     - スロット別受理率（Step 250）: `[0.7093, 0.5893, 0.5029, 0.4429, 0.3964]`（`greedy_tau=2.9536`, `v48k_mass=0.9876`）
   - 重み（`best.safetensors`, `2,810,849,232 bytes`, SHA256 `8015d4a3a3818a5c5a465ff50cdd5593d2898650a6d4dbc1e5e3bdc277a11b99`）はローカル・Google Drive・Modal Volume（`/vol/runs/dfly2-p5-pilot/best.safetensors`）の 3 箇所で回収・照合済み。
   - **漸近線分析の示唆**: 累積学習率（$\sum \text{lr}$）補正後の曲線では `math`/`en`/`code` はまだほぼ線形で未飽和である一方、`ja` のみ旧 `T=0.6` 5,000 件データの天井（`~2.23`）が見え始めていたため、先に `T=1.0` JA コーパス拡充を実施した。

---

## 3. 新規データセット `higa2515/ja-think-qwen38-27b-t10` と Option B 採用理由

### 3.1 自前 On-Policy JA `T=1.0` シャード（採用：`data/shard_0000..0020.jsonl`）
Colab G4 上で公式 `Qwen/Qwen3.8-27B` FP8（vLLM V1, `T=1.0, top_p=0.95, top_k=20, greedy_ratio=0.0, reasoning_effort="low", max_tokens=16384, max_model_len=20480`）により生成し、Private HF Dataset [`higa2515/ja-think-qwen38-27b-t10`](https://huggingface.co/datasets/higa2515/ja-think-qwen38-27b-t10) として公開・検証済み：
- **シャード・件数**: 21 shards / 総 **`10,100` 件**（20 キー統一スキーマ、ID 重複 0）
- **Phase 5 `data_v2` 歩留まり**:
  - `conv_own_ja` + `has_valid_anchor(gamma=5)` 通過：**`9,968` 件（`98.69%`）**（旧 2,725 件の約 **3.66 倍**）
  - 1% held-out 検証文書：`99` 件
- **トークン長・停止理由**:
  - 総生成トークン数：**`18,073,397` トークン**
  - シーケンス長分布：`p50=1,251`、`p90=3,686`、`p99=16,480`、`>8,192 = 318 (3.1%)`、`>16,384 = 107`
  - `stop`: `9,975` / `length`: `102` / `exact_loop_abort`: `17` / `soft_loop_abort`: `6`（ループ中断率 **0.23%**）
- **プロンプト構成（9 ソース）**: 一般 JA 会話（`magpie-sft-v1.0` 2,285, `Japanese-SFT` 1,375, `llm-jp-instructions` 257）＋ 論理/数学/コード（`wizardlm8x22b-logical-math-coding-sft-ja` 2,314, `magpie-japanese-math` 829, `AceReason-Math-Japanese` 734, `ja-stackoverflow` 1,203, `python-code-instructions-japanese` 636, `Japanese-Code-Review-OSS` 467）。
- **実読込疎通**: `src/qsa_dfly2/data_v2.py` の `make_sources(..., ja_nothink_weight=0.0, ja_think_hf_id="higa2515/ja-think-qwen38-27b-t10")` にて `split="train"` (`20/20`) および `split="val"` (`16/16` 重複ゼロ) の正常ストリーミング・アンカー生成を確認済み。

### 3.2 Option B 採用理由（リポジトリ直下 `daocloud_ja.jsonl` の除外）
同 HF リポジトリのルートに追加配置された `daocloud_ja.jsonl`（`2,222` 件 / `3.50M tok`）を全件監査した結果、**Stage 2 には混ぜず Option B（自前 `data/shard_*.jsonl` のみ使用）** を採用する：
1. **中韓・他言語の大量誤混入**: `p_query_ja / p_answer_ja` 抽出に起因し、回答にひらがな・カタカナが存在しない行が **`565 / 2,222`（25.4%）** 存在（ハングル含む `199` 件、`aya:zho` `90`、`aya:kor` `75`、`nemotron_chat` 韓中 `312` 等）。
2. **既存学習データとの重複**: `716 / 2,222` 件が既存 `data_v2` の `DaoCloud`（`chat`/`opb`/`structured`/`opencodeinstruct`）と重複しており、別 ID で混ぜると held-out 検証リークの恐れがある。
3. **スキーマ・生成温度不一致**: 28 キー別スキーマかつ `temperature` / `finish_reason` が全件 `None`（現行 `conv_own_ja` では `0 / 2,222` となり、HF `README.md` の `data_files: data/shard_*.jsonl` により自動除外される）。
4. **量的な十分性**: Stage 2（`1,500 step`）で消費する JA 文書数は `1,500` 本（`9,968` 件の **0.15 epoch 未満**）であり、純度 100%・`T=1.0` 統一の自前シャードのみで十分に賄える。

---

## 4. Stage 2 最終実行計画（`1,500 step` / リアルタイム監視＆任意途中停止前提）

### 4.1 起動コマンド
```bash
modal run scripts/modal_train_phase5.py \
  --run-id dfly2-p5 \
  --steps 1500 \
  --eval-every 50 \
  --save-every 250 \
  --val-samples 32 \
  --lr 5e-5 \
  --warmup-steps 50 \
  --loss-mode exact \
  --seed 5002 \
  --ja-think-hf-id higa2515/ja-think-qwen38-27b-t10 \
  --warm-start-gdrive /vol/runs/dfly2-p5-pilot/best.safetensors \
  --gdrive-dest gdrive:qsa-dfly2-archive/dfly2-p5
```

### 4.2 設定根拠・リソース予算・途中停止時の挙動
- **初期化とシード分離**:
  - Pilot 完了重み `/vol/runs/dfly2-p5-pilot/best.safetensors` から warm-start し、`--seed 5002` を指定することで Pilot（`seed=5001`）の先頭 250 step と同じ順序・同一データ列を踏み直すことを防ぐ（`split="val"` も `1%` ハッシュ分離のため学習データとのリークなし）。
  - Pilot では `val_samples=32` 評価が安定して 2.1s で完了した。Stage 2 では新 JA データの 99 件 held-out のうち 8 件（4 ドメイン × 各 8 件 = 計 32 件）で各 eval を行う（Step 0 で基準 `best_tau` を必ず測定・保存する）。
- **学習率・損失**:
  - `--loss-mode exact`（全 248,320 語彙 KL+TV、D-PACE `alpha=0.5`, `dpace_target="overlap"`, `equal` ドメイン勾配均等化）。
  - `--lr 5e-5`（`warmup=50` → cosine 下限 `5e-6`, `steps=1500`）。Optimizer 状態は新データ切替（特に JA `T=1.0` 大幅拡充）に合わせてリセットし、`warmup=50` で安全に立ち上げる。
- **リアルタイム監視＆途中停止対応**:
  - ユーザーによるリアルタイムログ監視および任意タイミングでの途中停止を前提とし、**`--eval-every 50`** を設定する（`1 eval ≈ 2.1s`、全 30 回でも合計 `+63s` / 約 `+$0.06` の極小オーバーヘッド）。
  - これにより **約 5.5 分ごと** に 4 ドメインの `sampling_tau` / `greedy_tau` / `domain_sampling_tau` が出力され、スコア更新時は即座に `best.safetensors` 原子保存 → `manifest.json` 原子更新 → `vol.commit()` → Google Drive 非同期アップロードが走る。
  - `--save-every 250` により約 27 分ごとに `checkpoints/resume_state.pt` も原子保存＋`vol.commit()` される。
  - **途中停止（`modal app stop` / Ctrl+C 等）時の留意点**:
    - 現状の `train_dfly2_online.py` には `SIGTERM`/`SIGINT` を捕捉して即座に重み保存するカスタムハンドラはなく、`modal app stop` でコンテナが即停止した場合は進行中ステップおよび最終 `finally:` の `final.safetensors` 保存はスキップされる。
    - ただし直前の `[ckpt]` 出力時点（最大 50 step = 約 5.5 分前）の `best.safetensors` と `manifest.json` はすでに `vol.commit()` 済み（かつ Drive 送信済み）であるため、改善途中の最良モデルは失われない。
- **所要時間・費用見積（Modal Starter `$30/月` 枠）**:
  - 実効レート約 `$3.48/時`（`RTX-PRO-6000` + `4vCPU` + `32GiB`）、約 `6.6–7.0 s/step` ベースで **1,500 step 完走時 約 2.8–3.0 時間 / 実効約 `$9.7–$10.5`**（Modal timeout `360m`、Trainer `--max-wall-min 330m`、Peak VRAM ~`48.6 GB`）。途中停止した場合はその時点までの分のみ課金。
- **意図的保留事項（本計画の範囲外）**:
  - 本番推論エンジン `IKISUGI`（Z170）の `T=1.0` Speculative Sampling 対応および `forward_slot` 実ロールアウト / 実機ベンチは、Z170 上の別タスク（MLA 化）完了後に別フェーズとして実施する。

---

## 5. 三者レビュー（Astra High / Opus 5.5 Xhigh / Neon High）重点確認事項

1. **学習コード全体の健全性（`946d85c..HEAD`）**:
   - [`src/qsa_dfly2/model.py`](../src/qsa_dfly2/model.py)、[`src/qsa_dfly2/fast_ops.py`](../src/qsa_dfly2/fast_ops.py)、[`src/qsa_dfly2/data_v2.py`](../src/qsa_dfly2/data_v2.py)、[`scripts/train_dfly2_online.py`](../scripts/train_dfly2_online.py)、[`scripts/train_dfly2.py`](../scripts/train_dfly2.py)、[`scripts/modal_train_phase5.py`](../scripts/modal_train_phase5.py) に P0/P1 バグ・メモリリーク・数値不整合・再開破損リスクが残っていないか。
2. **リアルタイム監視・任意途中停止の安全性**:
   - `eval_every=50`、`save_every=250`、`vol.commit()`、`AsyncGDriveUploader`、`SIGTERM` 非捕捉時の挙動を含め、ユーザーの運用（「途中で止めるなら途中で止める」）に対して十分な安全性・可観測性があるか（起動前に直すべき P0/P1 改善点がないか）。
3. **ハイパーパラメータ・データ設計の妥当性**:
   - `steps=1500, lr=5e-5, warmup=50, seed=5002, exact`、Pilot `best.safetensors` からの warm-start（optimizer リセット）、`ja-think-t10`（`reasoning_effort=low`）と他ドメイン（`xhigh`）の混在、Option B（`daocloud_ja.jsonl` 除外）の妥当性、`val_samples=32` の統計的妥当性。
4. **最終判定（Go / Conditional Go / No-Go）**:
   - Stage 2 起動前に解消必須の P0/P1 があるかを明記すること。
