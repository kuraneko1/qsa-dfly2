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
   - Step 250 重み（`best.safetensors`, `2,810,849,232 bytes`, SHA256 `8015d4a3a3818a5c5a465ff50cdd5593d2898650a6d4dbc1e5e3bdc277a11b99`）について、Round 1 レビュー時に Drive 側へ Step 50 旧重み（`ccdc5bcd…`）が残留していた不具合と Volume `.gdrive_stage` の `8.4 GB` 孤児を検知・掃除した上で、Step 250 重みを Drive へ再アップロード＆SHA256 完全一致を再確認済み（ローカル / Modal Volume / Drive の 3 箇所整合完了）。
   - **漸近線分析の示唆**: 累積学習率（$\sum \text{lr}$）補正後の曲線では `math`/`en`/`code` はまだほぼ線形で未飽和である一方、`ja` のみ旧 `T=0.6` 5,000 件データの天井（`~2.23`）が見え始めていた（併せて BF16 純更新による小 LR 領域での丸め停滞も一因と判明）ため、`T=1.0` JA コーパス拡充と FP32 Master Weight オプティマイザ導入の両輪で Stage 2 に臨む。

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

### 4.1 起動コマンド（`--detach` ＋ Modal Volume 専念）
```bash
modal run --detach scripts/modal_train_phase5.py \
  --run-id dfly2-p5 \
  --steps 1500 \
  --eval-every 50 \
  --save-every 250 \
  --val-samples 32 \
  --lr 5e-5 \
  --warmup-steps 50 \
  --loss-mode exact \
  --optimizer-precision fp32_master \
  --seed 5002 \
  --ja-think-hf-id higa2515/ja-think-qwen38-27b-t10 \
  --ja-think-revision 251b6754b122d9390a52bbb43c5cd798cf119d12 \
  --warm-start-gdrive /vol/runs/dfly2-p5-pilot/best.safetensors
```
- **Google Drive 同期を外した理由**: Round 1 で Drive 実効帯域が `≲2.1 MB/s` と遅く 2.81 GB 転送が途中タイムアウト／最終不整合を起こしやすい実測が得られたため、Stage 2 は最も高速・堅牢な **Modal Volume（`/vol/runs/dfly2-p5`）専念** で実行し、完走／停止後に手元へ `modal volume get dfly2-phase5 runs/dfly2-p5/best.safetensors` → `sha256sum` 照合 → `rclone copyto` で安全に Drive アーカイブする。
- **端末切断・スリープ対策**: `--detach` 指定によりローカル端末が切れても 3 時間の Modal ランが落ちない（`modal app logs <app-id>` でリアルタイム監視）。

### 4.2 Round 1 / Round 2 三者レビュー（Astra High / Opus 5.5 Xhigh / Neon High）からの修正反映
Round 1 全員 Conditional Go の P1/P2 指摘および Round 2（Opus 5.5 Xhigh: Go / Neon High: Go / Astra High: No-Go P1 2件）の指摘を受け、以下をすべて実装・検証済み：
1. **BF16 小 LR 丸め消失の解消（`MasterWeightAdamW`）**: Pilot 実重み解析で `lr=5e-6` 時に 87.9% の要素が half-ULP 以下で動けなくなる問題に対し、AdamW 更新のみ FP32 Master Copy 上で行う `--optimizer-precision fp32_master` を実装（Forward/Backward/`Float8Linear`/`torch.compile` グラフ無変更。Pilot 実測 Peak `48.61 GB` に対し FP32 master 常駐増分は `+10.5–11.2 GiB` の見積もりで Peak 見積もり 約 **`60 GB / 95 GB`**、`~9 ms/step` 増は理論見積もりであり実機値は Step 1 ログで確認）。`MasterWeightAdamW.state_dict()` の master 重みは CPU へ直接コピーして保存時一時 VRAM 増を抑制。
2. **Drive 非同期パイプライン堅牢化（コード側修正）**: `AsyncGDriveUploader` のステージング先を `/vol` からコンテナローカル `/tmp/<ts>_<seq>/` 固有ディレクトリへ分離（`vol.commit()` 競合および同一 ms 競合を根絶）、`_pending` 上書き時に旧バッチを削除、`best.safetensors` 失敗時は後続 `manifest.json` を送らないバッチ abort、サイズ比例タイムアウト（`max(300, bytes / 1.5e6)`）、`stopped` 時の Drive 同期対応＋最終失敗時の `upload_failed` 例外クラッシュ回避を実装。
3. **非有限（NaN/Inf）勾配・損失ガード**: `clip_and_step_optimizer` で厳密 FP32 勾配ノルムと損失の `isfinite` を判定し、非有限時は `opt.step()` をスキップして `[warn]` 出力（5 回連続時のみ異常終了）。`[step ...]` ログに `lr` と `gnorm` を追加し、`manifest.json` の非有限 `last_loss` は `None` へ正規化。
4. **途中停止・上書き防止・再開整合（Round 2 強化含む）**:
   - `modal_train_phase5.py` に `resume_state.pt` なしで既存 `best.safetensors` を上書きしないガードを追加。
   - `vol.commit()` 完了時に `[modal] vol.commit OK (trigger=..., elapsed=...s)` を出力し、正常終了・`STOP` 時の最終 `finally: vol.commit()` は **3 回リトライ＋失敗時は例外を送出**（トレーナー側失敗時は元の例外を保持）。
   - `best_tau` / `best_step` は **`save_weights()` 完了後にのみ確定**し、保存失敗時の旧重み SHA256 ＋ 新スコア混在を防止。
   - `build_resume_fingerprint` へ `ja_think_revision`・`optimizer_precision`・`seed` を追加（旧 checkpoint 互換補完付き `normalize_resume_fingerprint` 実装）。再開時は `verify_resume_best_manifest` により `best.safetensors` の SHA256 と `manifest.json` の厳密一致を検証し、モデル・Optimizer 復元後に一時テンソル参照を即時解放（`gc.collect()`＋`empty_cache()`）して GPU 残留を防止。また `run_meta.json` の初期重みパス・SHA256・`initial_started_at` を resume 時も保持。
   - HF Dataset を `--ja-think-revision 251b6754b122d9390a52bbb43c5cd798cf119d12` で固定し、`_atomic_torch_save` の失敗時 `.tmp` 削除も追加。

### 4.3 設定根拠・リソース予算・監視／停止手順
- **初期化とシード分離**:
  - Pilot 完了重み `/vol/runs/dfly2-p5-pilot/best.safetensors` から warm-start し、`--seed 5002` を指定（注意：`shuffle(buffer_size=512)` による読込順変更のためファイル数の少ない小ソースでは一部重複し得る）。
  - `val_stream` は `seed+7` を使うため、Stage 2（`seed=5002`＋新 `ja-think-t10`）の検証 32 文書は Pilot（`seed=5001`）と異なる。したがって Stage 2 Step 0 のスコアと Pilot Step 250 の直接比較は不可。各ドメイン 8 文書（計 32 件）は 32 GiB ホスト RAM 内で固定比較でき、Stage 2 完了後には新 `ja` held-out 全 99 件等による事後拡大評価を実施する。
- **起動直後ログチェックポイント**:
  1. Warm-start 元重みの SHA256 先頭が `8015d4a3a381…` であること。
  2. Step 1 の `gnorm` が有限で、実測 Peak VRAM が見積もり範囲（`≲62 GB / 95 GB`）に収まっていること。
  3. Step 250 の `resume_state.pt`（サイズ約 `18.3–19.7 GB`、保存に約 `16–20s/回`）保存後に `[modal] vol.commit OK (trigger=ckpt)` が出ること。
- **リアルタイム監視＆任意途中停止手順**:
  - **監視コマンド**: `modal app logs <app-id>`（`--eval-every 50` により約 5.5 分ごとに 4 ドメイン評価・改善時 `[ckpt]` 保存・`[modal] vol.commit OK` が出力される。eval 本体は `~2.1s`、best 更新時は保存・SHA256 含め `9–14s`／回、全 30 回で計 **約 5〜7 分 / `~$0.3〜$0.4`**）。
  - **第一手段（グレースフル停止 — 推奨）**:
    ```bash
    modal container list
    modal container exec <container-id> touch /vol/runs/dfly2-p5/STOP
    ```
    同一コンテナ内のファイルシステムに直接作成するため即座に検知され、進行中 step の境界で `final.safetensors`・`resume_state.pt`・`manifest.json (status="stopped")` を保存し、`[modal] vol.commit OK (trigger=finally)` を完了して正常終了（exit 0）する（※コンテナ外からの `modal volume put` は稼働コンテナが `vol.reload()` しないため使わないこと）。
  - **Step 250 未満（`resume_state.pt` 生成前）に停止した場合の再開**: Step 250 到達前に停止すると `resume_state.pt` は存在しないため、同一 `--run-id` での再起動は既存 `best.safetensors` 上書き保護で停止する。途中保存された `best.safetensors` からやり直す場合は新しい `--run-id`（例：`dfly2-p5-r2`）＋ `--warm-start-gdrive /vol/runs/dfly2-p5/best.safetensors` で起動する。
  - **緊急手段（強制停止）**:
    ログ上で **`[modal] vol.commit OK (trigger=ckpt)`**（または `periodic`）を確認した直後に `modal app stop <app-id>` を実行する（`modal app stop` はローカル/リモートに **`SIGINT`** を送出し、`KeyboardInterrupt` → 子プロセス終了待機 → `finally: vol.commit()` を経由して停止する。直近コミット済み `best.safetensors` は保全されるが、未保存分の `resume_state.pt` までは進まない）。
- **所要時間・費用見積（Modal Starter `$30/月` 枠）**:
  - 実効レート約 `$3.48/時`（`RTX-PRO-6000` + `4vCPU` + `32GiB`）、Pilot 実測 `6.6–7.0 s/step` ＋ モデル読込・eval/ckpt 込みで **1,500 step 完走時 約 2.9–3.1 時間 / 実効約 `$10〜$11`**（Modal timeout `360m`、Trainer `--max-wall-min 330m`、Peak VRAM 実測は Pilot `48.61 GB`・Stage 2 新規 run 見積もり 約 **`60 GB / 95 GB`**）。途中停止した場合はその時点までの分のみ課金。
- **意図的保留事項（本計画の範囲外）**:
  - 本番推論エンジン `IKISUGI`（Z170）の `T=1.0` Speculative Sampling 対応および `forward_slot` 実ロールアウト / 実機ベンチは、Z170 上の別タスク（MLA 化）完了後に別フェーズとして実施する。

---

## 5. Round 2 再レビュー結果と最終反映（PR #4 マージ・起動）

- **Round 2 判定（`2d00ad5`）**: Opus 5.5 Xhigh（**Go**・P0/P1=0）、Neon High（**Go**・P0/P1=0）、Astra High（**No-Go**・P0=0 / P1=2）。
- **追加反映**: 上記 Astra P1 2 件（最終 `vol.commit()` 3 回リトライ＆失敗送出、`save_weights` 成功後のみ `best_tau`/`best_step` 更新および resume 時 `manifest.json` SHA256 整合検証）と、3 者で重なった P2（`MasterWeightAdamW.state_dict()` の `.cpu()` 化、resume 時不要テンソル解放、staging の固有バッチディレクトリ化、`last_loss` 非有限 `None` 正規化、`run_meta.json` の初期重み情報保持、本計画書の記述精度向上）を反映・テスト済み。ユーザー承認のもと PR #4 を `main` へマージし、§4.1 の `--detach` コマンドで Stage 2 を起動する。
