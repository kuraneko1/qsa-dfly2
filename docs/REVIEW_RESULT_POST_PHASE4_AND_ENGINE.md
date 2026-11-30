# Phase 4 完了後 総合レビュー結果（DFly2 vs Built-in MTP・Phase 5 学習戦略・IKISUGI エンジン監査）

- **監査対象**:
  - `kuraneko1/qsa-dfly2` (`main` @ `92a03cc`)
  - `kuraneko1/IKISUGI` (`main` @ `ef0e70b`)
- **レビュー日**: 2026-12-01

---

## 1. エグゼクティブサマリー

### 1.1 Built-in MTP と DFly2 に差がついた主因トップ 3

| 順位 | 主因 | 影響の大きさ（実測根拠） | 性質 |
|---:|---|---|---|
| **1** | **推論エンジン側の「ドラフト時間 + `VERIFY_T=4..6` 検証コスト」の構造的ペナルティ** | `Code BinSearch` では DFly2 (`th=0.0`) が **`τ=3.909`** で Built-in MTP `k=3` (`τ=3.686`) を**上回っている**にもかかわらず、`tok/s` は **`52.15` vs `69.20 tok/s`** と大敗。原因は (a) ドラフト時間 `10.11 ms` (Q8_0) vs MTP `6.51 ms`（特に 248K 語彙 `lm_head` 5 回呼出の **`5.31 ms`**）、(b) `T=6` 検証 `60.40 ms` vs `T=4` `45.96 ms`（`qsa27b_engine.cu` が `native_mmvq_il` を `T<=4` にハードコードし、かつ Volta `sm_70` で `STRATA_SM70_TABLE=1` 未有効化）。 | エンジン実装（即効性最大） |
| **2** | **日本語 `<think>` On-policy データ欠如 ＋ `train_dfly2_online.py` のチャットテンプレート不整合** | `JA Culture <think>` で DFly2 は **`τ=1.63`** vs MTP **`2.63`**。`ja_onpolicy`（`Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K`）は 10K 件の非思考主体であり、さらに `_infinite_messages_chat_stream()`（`train_dfly2_online.py:320-326`）が `reasoning_content` を読まず、Qwen3.8 標準の `<think>\n</think>\n\n` プレフィックスも落としている。一方で `val_cache` は非思考 JA + Wiki/FineWeb を測っていたため `ja val_tau=3.107` と過大評価され、実機ギャップを見落とした。 | データ・学習パイプライン |
| **3** | **推論コントローラ (`draft_thresh=0.55` ＋ 過小評価 `ema_ver_ms`) による日本語での自爆バックオフ** | `JA Culture` の DFly2 は平均提出 `0.93` 本・**78/128 tok が通常バックオフ**。日本語散文は元来エントロピーが高く `d_p ∈ [0.30, 0.54]` が頻出するが、`draft_thresh=0.55` が Slot 1 で即打ち切るため「`backbone 5ms + corr/head 2.5ms` を払って `n_draft=0` (`T=1`)」を連発し、指数バックオフが発動して Plain (`37.89`) に張り付いた。加えて BF16/FP8 教師 vs Unsloth UD-Q4_K_M ターゲットの量子化ズレが高エントロピー日本語で top-1 argmax 反転を増幅している。 | 推論制御 ＋ 量子化ズレ |

> **パリティ監査の結論**: `dfly2_drafter.cuh` + `qsa27b_kernels.cuh` の DFly2 計算本体（P0-1 現在ブロック和集合・RoPE 位置・`ZeroCenteredRMSNorm` `+1` 畳み込み・`inj_proj`・`refine_slot`）は `src/qsa_dfly2/model.py` + `fast_ops.py` と**数学的に完全一致**しており、Phase 4 での MTP との差の原因は DFly2 パリティバグではない。ただし、**長文 (`ctx > 2048`) で発火するターゲット QSA v2 Indexer の重大バグ (`k_qsa_v2_k_pool_dyn`)** を発見したため、長文ベンチ前に必ず修正が必要。

### 1.2 DFly2 で Built-in MTP (`57.08 tok/s` 平均 / `67.5 tok/s` Code) を逆転する最短ロードマップ

1. **Step 1（CCU 0 円・1〜2 日：`IKISUGI` エンジン即効パッチ）**
   - `draft_head` に **Top-32K〜48K 語彙ショートリスト（Q4_0/Q4_K, ~94–138 MB VRAM）**を導入し `draft_head(5x)` を **`5.31 ms → ~0.8 ms`** へ圧縮（`-4.5 ms/round`）。
   - DFly2 重みを **Q4_0/Q4_K 化** ＋ 重複 `native_quantize_q8_1` 削減（30 回/round → 9 回）で `backbone + corr` を **`4.80 ms → ~2.6 ms`** へ圧縮（`-2.2 ms/round`）。
   - `qsa27b_engine.cu` の `q8_il` `T<=4` 制限を `T<=8` へ拡張 ＋ `STRATA_SM70_TABLE=1` / `STRATA_MMVQ_IL_WIDE=1`（`sm_70` テーブル追加）＋ `qsa27b_hmma.cuh` への `TraitQ6K` 追加で `VERIFY_T=4..6` を **`46–60 ms → ~36–46 ms`** へ圧縮。
   - `draft_thresh` を `0.25–0.30` に下げ、`ema_ver_ms` 初期値を実測値へ修正、`s=1` の sunk-cost 打ち切りを解消。
   - **期待効果（Phase 4 重みのまま）**: `Code BinSearch` は `57.1 → ~72–78 tok/s`（**MTP `69.2 tok/s` を既に逆転**）、`Math` も `52.8 → ~64–68 tok/s` へ到達。
2. **Step 2（CCU ~40–60・2〜3 日：日本語 `<think>` ＋ Q4_K_M 整合 Phase 5 学習）**
   - `train_dfly2_online.py` の `_infinite_messages_chat_stream`（`<think>` / `reasoning_content`）と `whittle_code` フィルタを修正。
   - Z170 夜間バッチ（Built-in MTP `57 tok/s` で 10 時間 ≒ 2M tok、CCU 0 円）＋ G4 FP8 バッチ生成で **日本語 `<think>` On-policy データ（10–20M tok）**を補強し、Q4_K_M 生成軌跡を混ぜる。
   - **ハイブリッド SpecZip**（`last_hidden` + **Pre-RoPE** `K/V` を PCA-RWF 圧縮 ＋ **Teacher Top-64 logits + logZ** を直接保存 ＋ Top-512 インデックスをビットマップ/zstd 圧縮）で G4 から 100M tok キャッシュを生成し、**Z170 PG500 32GB (CCU 0 円)** でマルチエポック＋損失/温度/2層化アブレーションを回す。
   - **期待効果**: `JA` 系の実機 `τ` を `1.42–1.72 → 2.4–3.0` へ引き上げ、6 プロンプト平均で **`65–72 tok/s`**（MTP `57.08 tok/s` を全項目で上回り、さらに 32K–256K 長文では MTP の $O(L)$ Dense Attention に対して $O(1)$ Sparse で圧倒）。

---

## 2. テーマ A: なぜ Built-in MTP と DFly2 に差がついたか

### 2.1 訓練 / 推論パリティ厳密監査（行番号対照表）

`qsa-dfly2`（`src/qsa_dfly2/model.py`, `src/qsa_dfly2/fast_ops.py`, `scripts/train_dfly2_online.py`）と `IKISUGI`（`engine/src/qsa27b/dfly2_drafter.cuh`, `qsa27b_kernels.cuh`, `qsa27b_engine.cu`）の全計算経路を突き合わせた結果を以下に示す。

| 監査項目 | 学習側 (`qsa-dfly2`) | 推論側 (`IKISUGI`) | 判定 | 備考 |
|---|---|---|---|---|
| **ZeroCenteredRMSNorm (`+1` 畳み込み)** | `model.py:45-56` (`1.0 + weight`) | `dfly2_drafter.cuh:243-245, 338-339, 347-348, 353-354, 362-363, 370, 373` (`add_one=true`) | **一致 (OK)** | 全 10 種の RMSNorm 重みに `+1` 適用、`mask_emb`/`inj_gate`/`block_gate`/`block_gate_bias` は `add_one=false` で正確。 |
| **Slot-0 `last_hidden` 注入 (`inj_proj`, `inj_gate`)** | `model.py:393-402`, `train_dfly2_online.py:718-724, 794-795` (`lm.layers[-1]` 出力・`out_norm` 前) | `dfly2_drafter.cuh:446-455`, `qsa27b_engine.cu:847, 915, 984-988` (`x[row]`・`out_norm` 前) | **一致 (OK)** | `anchor_emb + inj_gate * inj_proj([norm(emb); norm(hid)])` 完全一致。 |
| **Backbone RoPE 位置** | `train_dfly2_online.py:817` (`anchors + 0..5`), `model.py:64-71, 126-127`, `train_dfly2.py:133-142` (`base=1e7`, `rope_dim=64`, split-half) | `qsa27b_kernels.cuh:983-1017` (`pos = anchor + s`, `s=0..5`, `base=1e7f`, `n_rot=64`, split-half) | **一致 (OK)** | 回転符号・周波数式ともに完全一致。 |
| **P0-1 現在ブロック和集合（重複なし・因果境界）** | `fast_ops.py:45-61` (`row=A-1`, `current=row//4`, `ranked` から `current` を `-1` で除外し末尾に 1 回追加、`<= row`) | `qsa27b_kernels.cuh:1085-1101, 1161-1175` (`top_blocks` は `n_completed=(A-1)/4` 未満のみ + `sp==0` で `tail_start=((A-1)/4)*4 .. A-1`) | **一致 (OK)** | `snap_top_blocks` は `pos-1` (= `anchor-1`) 由来（`qsa27b_engine.cu:753-766, 914-920`）。`decode_one` フォールバック時も更新される（`889-892`）。 |
| **Backbone ブロック内双方向 Attention + Output Gate** | `model.py:111-114, 129-145` (`is_causal=False`, `out * sigmoid(gate)`) | `qsa27b_kernels.cuh:1102-1113` (全 `B=6` スロット参照), `977-978` (`o * d_sigm(gate)`) | **一致 (OK)** | GQA `H=24 / HKV=4` (`kvh = h / 6`) も一致。 |
| **`IntraBlockCorrection` (`k_pre/v_pre`, `refine_slot`)** | `model.py:241-251, 299-344` (`h_blk` から `k_pre/v_pre` 事前計算、slot `s` は `0..s` 参照、`q` RoPE=`anchor+s`、`tanh(block_gate(z) + bias[:, s])`) | `dfly2_drafter.cuh:485-530`, `qsa27b_kernels.cuh:1123-1231` (`j=0..slot_idx`, `pos=anchor+slot_idx`, `tanhf(gate_lin[h] + bias[h*16+slot_idx])`) | **一致 (OK)** | `s=1` は `d_tok_emb=emb(anchor_tok)`、`s=2..5` は `emb(cand[s-1])`（`qsa27b_engine.cu:984-1000`）で `prev_pos=anchors+0..4` と一致。 |
| **最終 Norm + `lm_head`** | `train_dfly2_online.py:595-597, 982-983` (`lm.norm` → `lm_head`) | `qsa27b_engine.cu:1007-1008` (`m->out_norm` → `m->lm_head`) | **一致 (OK)** | `dfly2` 固有の出力 Norm なしでターゲット共有。 |
| **【発見バグ】ターゲット QSA v2 Indexer (`ctx > 2048`)** | 教師は `modeling_qsa.py` の `indexer.k_norm`（1 回のみ `+1`） | **`qsa27b_kernels.cuh:706, 709`** (`k_qsa_v2_k_pool_dyn`) vs **`741, 747`** (`k_qsa_v2_k_pool`) | **不一致 (BUG)** | `k_qsa_v2_k_pool_dyn` が (1) `1.0f + k_norm_w[tid]` で **GGUF 済みの `+1` を二重加算**、(2) `rope_pos = b*4 + 3`（prefill 側の `k_qsa_v2_k_pool:747` は `b*4 + 0`）。`ctx <= 2048` の trivial topk 経路では隠蔽されるが、**2048 tok 超のデコードで QSA Indexer が破損**する。 |
| **【発見バグ】JA チャットテンプレート / `whittle_code` フィルタ** | **`train_dfly2_online.py:320-326`** (`_infinite_messages_chat_stream`), **`395`** (`whittle_code`) | 実機は Qwen3.8 標準 `<think>...</think>` 形式 | **不一致 (BUG)** | `320-326` が `reasoning_content` を無視し `<think>\n</think>\n\n` も欠落。`395` の `whittle_code` に `source_filter="code"` が抜けており `whittle_math` と同一分布を引いている。 |

### 2.2 支配要因の定量切り分け

なぜ `Code` では DFly2 (`th=0.0`) が **`τ=3.909`**（MTP `k=3` の `3.686` 超え）を出すのに、`tok/s` と `JA` 系で大敗したのか。要因を 5 つに分解すると支配構造が明確になる。

1. **ドラフト＋検証のラウンドコスト差（`Code` / `Math` 敗北の 100% 支配要因）**
   実測プロファイルから 1 ラウンドあたりの実効スループット $\text{tok/s} = \tau / (T_{\text{draft}} + T_{\text{verify}} + T_{\text{commit}})$ を比較すると：
   - **Built-in MTP `k=3` (`Code`)**: $\tau = 3.686$ / $(2.08 + 4.43 + 45.36 + 0.56)\text{ ms} = 3.686 / 52.43\text{ ms} = \mathbf{70.3\text{ tok/s}}$（実測 `69.20`）
   - **DFly2 Q8_0 `th=0.30` (`Code`)**: $\tau = 3.200$ / $(3.47 + 1.33 + 5.31 + 45.31)\text{ ms} = 3.200 / 55.58\text{ ms} = \mathbf{57.6\text{ tok/s}}$（実測 `57.10`）
   - **DFly2 `th=0.0` (`Code`, Q8_0 仮定)**: $\tau = 3.909$ / $(10.11 + 60.40)\text{ ms} = 3.909 / 70.51\text{ ms} = \mathbf{55.4\text{ tok/s}}$
   - **帰結**: 現在の `IKISUGI` では `T=6` 検証が `60.40 ms`（`T=1` の `2.35×`）、`draft` が `10.11 ms` かかるため、**仮に DFly2 が `τ=4.8` を出しても MTP `69.2 tok/s` に届かない計算**（$4.8 / 0.0705 = 68.1$）。つまり **Code/Math での逆転は「学習」より先に「エンジン側の `draft 10.11ms → ~3.5ms` と `T=6 60.4ms → ~44ms`」が必須条件**。

2. **日本語 `<think>` 欠如 ＋ 学習テンプレート不整合（`JA` 系 `τ` 低下の最大要因）**
   - Phase 4 学習は 49.2M 教師トークン（うち `ja` は 12.3M tok）。その 80% を占める `Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K` は 10K 件（非思考 SFT 主体）で、かつ `train_dfly2_online.py:325` が `<think>\n</think>\n\n` や `reasoning_content` を落としている。
   - 一方、Built-in MTP (`blk.64`) は Qwen3.8 本体の数兆トークン事前学習・事後学習（日本語 `<think>` 含む）で同時訓練されている。
   - さらに Phase 4 の `val_tau` (`ja=3.107`) は (a) **Teacher-Forcing**（`forward_parallel` に正解 `prev_embs` を供給し、実推論での Slot 1 誤り連鎖＝exposure bias を無視）、(b) **確率重複 $\sum \min(p, q)$**（Greedy top-1 一致率ではない）、(c) **非思考 Wiki/FineWeb 混在**の 3 点で実機 `JA <think>` よりも大幅に甘く出ていた。

3. **推論コントローラ (`draft_thresh=0.55` & `ema_ver_ms` 過小初期値) による `JA` 系の二次崩壊**
   - `qsa27b_engine.cu:974, 1027` の `draft_thresh=0.55` は、日本語の高エントロピートークン（`d_p ≈ 0.30–0.54`）で Slot 1 を即打ち切る。しかし DFly2 は Slot 1 の前に **`backbone` (`3.47–5.01 ms`) を既に支払済み（サンクコスト）** であり、`n_draft=0` で `T=1` 検証に落とすと 1 トークンに `33.2 ms`（Plain `25.8 ms` より 29% 遅い）かけてしまい、`qsa27b_engine.cu:1446-1451` の指数バックオフが即発火する（`JA Culture` で 78/128 tok が Plain 落ち）。
   - さらに `qsa27b_engine.cu:370-371` の初期値が `ema_slot_ms=1.0`, `ema_ver_ms[1..6]={26.8, 30.8, 33.2, 35.6, 38.2, 41.0}` と実測（`slot ≈ 1.9–2.1ms`, `ver[6] = 60.4ms`）から大きく乖離している。

4. **BF16/FP8 教師 vs Unsloth UD-Q4_K_M ターゲットの量子化ズレ（中〜大要因、高エントロピー域で顕著）**
   - `Code` のような低エントロピー領域（`p_max > 0.85`）では Q4_K_M の重み量子化誤差で argmax が反転しにくいため `τ=3.909` がそのまま出る。
   - 対して日本語散文（`p_max ≈ 0.35–0.55`、助詞・漢字変換の僅差候補が多数）では、Q4_K_M による logit 摂動で Greedy top-1 が 10–15% 程度反転し、これが 5 スロットで幾何級数的に効く（$0.88^5 \approx 0.53$）。
   - Built-in MTP も事前学習は BF16 だが、データ量（数兆 tok）と 1 層ごとのターゲット隠れ状態への高い適応度により、日本語の分布自体の精度が高いため差が開いた。

5. **学習データ量（49M tok vs 数兆 tok）**
   - `Code` で 49M tok（うち code 12.3M tok）だけで既に `τ=3.909` に達している事実が示す通り、**ドラフター蒸留そのものは数兆トークンを必要としない**（100M–300M tok の良質な On-policy データで十分 MTP を超えられる）。Phase 4 で足りなかったのは「総トークン数の桁」より「日本語 `<think>` の質・テンプレート整合・Q4 軌跡カバレッジ」である。

### 2.3 テーマ A 優先度付きアクション表

| 優先度 | 対象ファイル・行番号 | アクション | 期待効果 |
|---|---|---|---|
| **P0** | `IKISUGI/engine/src/qsa27b/qsa27b_kernels.cuh:706, 709` | `k_qsa_v2_k_pool_dyn` の `(1.0f + k_norm_w[tid])` を `k_norm_w[tid]` へ修正し、`rope_pos` を `k_qsa_v2_k_pool:747` と一致させる（`modeling_qsa.py` 準拠で `b * kQsaBlock` か `b * kQsaBlock + 3` か統一）。 | `ctx > 2048` での QSA v2 Indexer 破損を完全防止（長文 32K–256K の前提条件） |
| **P0** | `qsa-dfly2/scripts/train_dfly2_online.py:320-326, 395` | `_infinite_messages_chat_stream` を `tokenizer.apply_chat_template` 準拠（`reasoning_content` → `<think>` 対応）に修正。`whittle_code` に `source_filter="code"` を追加。 | `JA` 系のフォーマットズレ解消と `code` 品質向上 |
| **P1** | `IKISUGI/engine/src/qsa27b/qsa27b_engine.cu:370-371, 974, 1027-1041` | `draft_thresh` のデフォルトを `0.25–0.30` へ変更し、`s=1` はサンクコスト（`backbone` 支払済）を考慮して `d_p >= (ver[2]-ver[1])/ver[1] ≈ 0.23` なら提出するよう修正。`ema_ver_ms` 初期値を実測値へ更新。 | `JA Culture` の 78/128 バックオフ解消、`JA` 実機速度を即時改善 |
| **P1** | `qsa-dfly2/scripts/train_dfly2_online.py:766-785, 830-880` | 検証セットに固定の **JA `<think>` 評価シーケンス** と **自己回帰 Greedy 受理長（`forward_slot` 相当）** 指標を追加。 | `val_tau` と Z170 実機 `τ` の乖離を解消 |

---

## 3. テーマ B: DFly2 で `τ` を伸ばし MTP を超えるための Phase 5 学習戦略

### 3.1 データ設計（日本語 `<think>` 強化・ドメイン配分・ソース刷新）

1. **日本語 `<think>` On-policy データの自社生成（最重要・低コスト）**
   - `Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K` 単体では件数・`<think>` 比率ともに不足。
   - **Z170 夜間バッチ（CCU 0 円）**: Built-in MTP `k=3` (`57 tok/s`) を使えば、10 時間で **~2.0M トークン**（約 2,000〜3,000 本の日本語 `<think>` 応答）を **実配備の Q4_K_M ターゲット自身から直接生成**できる。
   - **Colab G4 一括生成（低 CCU）**: `Qwen3.8-27B-QSA`（FP8 / vLLM or SGLang `batch=64`）で日本語プロンプト（技術解説・日本語 Python/CUDA 質問・数学推論・一般教養・長文要約）を 1〜2 時間回せば **10–15M tok** の高品質な日本語 `<think>` On-policy コーパスが即座に揃う。
2. **ドメイン配分と比率の見直し**
   - Phase 4 は `math:code:en:ja = 25:25:25:25`、かつ各ドメイン 80% On-policy / 20% Raw QSA 長文。
   - Phase 5 推奨配分: **`ja_think` 30% / `code` 25% / `math` 20% / `en_chat` 15% / `long_qsa_doc (8K–16K)` 10%**。
   - Raw QSA 長文（`fineweb-edu`, `fineweb-2`, `wikipedia.ja`）は `20% → 10%` に絞ってよい（長文 Sparse Attention の位置汎化は 10% でも十分維持でき、応答トークンの密度が上がる）。
   - `train_dfly2_online.py:394-396` の `whittle` / `DaoCloud` 併用では、`whittle_code` に `source_filter="code"` を明示し、重複サンプリングを排除する。

### 3.2 BF16/FP8 教師 vs Q4_K_M 配備ターゲットのギャップ対策

| 手法 | 実装箇所・コスト | 効果と評価 |
|---|---|---|
| **① Q4_K_M 生成ロールアウトを学習データに混入（20–30%）** | Z170 夜間生成（CCU 0 円）＋ G4 教師で soft logits 付与 | **最優先・効果大**。prefix 分布（実際に Q4_K_M が選ぶトークン列）を配備ターゲットに一致させつつ、教師ラベルは滑らかな確率分布を維持できる。 |
| **② `loss_mode=exact` への切替** | `fast_ops.py:157, 179-186`（設定変更のみ） | `topk=128` でも既に全語彙 FP32 `logsumexp`（`fast_ops.py:110, 118`）を計算しているため、20 step ベンチで速度差が 5% 以内なら近似誤差ゼロの `exact` を採用すべき。 |
| **③ 軽度な温度シャープ化（$T=0.85$–$0.90$）＋ Top-1 補助 CE (`+ 0.1 * CE_argmax`)** | `fast_ops.py:72-84` | 配備は Greedy (`k_argmax`) のため、高エントロピー日本語で top-1/top-2 の識別力を高める補助項が有効。過度な $T < 0.7$ は分布崩壊を招くため $T \in [0.85, 0.95]$ でアブレーション。 |
| **④ ドラフター重みの QAT（最終 10–15% ステップ）** | `model.py` Linear に Fake-Quant (Q4_0 / Q4_K) 適用 | テーマ C で DFly2 を **Q4_0 / Q4_K** 量子化配備する場合、量子化劣化（通常 `-0.05〜-0.10 τ`）をほぼゼロに抑え込める。 |

### 3.3 SpecZip (`arXiv:2611.35534`) G4 キャッシュ → Z170 PG500 32GB 学習の妥当性と 4 つの注意点

結論から言うと、**「素の SpecZip をそのまま適用する」と QSA DFly2 固有の 3 つの罠にハマるが、以下の「ハイブリッド SpecZip」設計に修正すれば、Z170 PG500 32GB（CCU 0 円）でのマルチエポック学習は極めて現実的かつ高 ROI** である。

#### 実現性の検証（Z170 PG500 32GB VRAM・速度）
- **VRAM 収支**: DFly2 3 層 FP16 重み (`1.4 GB`) + FP32 Master/AdamW 状態 (`8.4 GB`) + Frozen `lm_head` FP16 (`2.54 GB`, 下記ハイブリッドなら**さらに削減可**) + 活性化 (`anchor_batch=64`, `chunk_blocks=32` で `~6–8 GB`) = **合計 `18–20 GB` / 32 GB**（余裕あり）。
- **速度**: PG500 (`sm_70`) は FP16 Tensor Core 125 TFLOPS を持つため、教師なしドラフター学習のみなら 1 step あたり `~12–18 秒` で回る。CCU 0 円で 24 時間回せるため、ハイパラ・損失・2層化アブレーションを無制限に検証可能。

#### QSA DFly2 で必ず対処すべき 4 つの注意点（落とし穴と対策）

1. **【罠 1】Post-RoPE `K` は PCA 圧縮すると壊れる**
   - `train_dfly2_online.py:701` は `apply_partial_rope` 適用**後**の `captured_k` を取得している。RoPE 回転後の `K` はトークン位置ごとに `0..63` 次元が回転するため定常な主成分基底が崩れ、PCA 16× 圧縮で注意スコアが劣化する。
   - **対策**: **Pre-RoPE `K`**（`k_norm` 後・`apply_partial_rope` 前）を PCA-RWF 圧縮して保存し、Z170 側で GPU 展開した直後に `apply_partial_rope` を適用する。
2. **【罠 2】QSA `top_blocks` の容量見積もり過小評価（`~1 KB/tok` → 生では `3.0 KB/tok`）**
   - `3 層 × 512 ブロック × 2B (uint16)` = 生で **`3.0 KB/tok`**。
   - **対策**: `SEQ_LEN=8192` では最大 2,048 ブロックなので、(a) 位置 `0..2047` は trivial top-k（保存 0 バイト）、(b) 位置 `2048..8191` は **2048-bit ビットマップ（256 B/層/tok = 0.75 KB/tok）** または隣接トークン差分 + `zstd` で **`~0.15–0.25 KB/tok`** まで圧縮できる（50M tok でわずか `7.5–12.5 GB`）。
3. **【罠 3】PCA 復元 `last_hidden` から `t_logits = lm_head(norm(h_hat))` を計算すると教師分布が歪む**
   - 16× 圧縮された `last_hidden` は `inj_proj` 入力（第 1 層射影除去で吸収可能）には耐えるが、248K 語彙の `lm_head` に通すと微細なコサイン誤差が top-1/top-2 の逆転を起こし、蒸留ターゲット自体が劣化する。
   - **対策（ハイブリッド SpecZip — 最推奨）**: G4 キャッシュ生成時に **`last_hidden` (PCA-RWF 16×, `0.64 KB/tok`) + Pre-RoPE `K/V` (PCA-RWF 8–12×, `1.0–1.5 KB/tok`) + `top_blocks` ビットマップ (`0.20 KB/tok`)** に加えて、**正確な Teacher Top-64 logits (`64 × (3B id + 2B fp16) + 2B logZ = 0.32 KB/tok`)** を直接保存する。
   - **二重の恩恵**: (1) 教師確率分布の劣化が **0.0%**、(2) Z170 側で毎ステップ走っていた教師側の `lm_head` 行列積（`248K × 5120`）が完全に不要になり、Z170 学習がさらに高速化する。合計容量は **`~2.2–2.6 KB/tok`**（50M tok ≒ `110–130 GB`、150M tok ≒ `330–390 GB` → Z170 SATA 空き `844 GB` に十分収まる）。
4. **【罠 4】Volta `sm_70` の数値安定性（BF16 非対応）**
   - PG500 には BF16 ハードウェアがないため **FP16 + `GradScaler`** が必須。`ZeroCenteredRMSNorm`（`model.py:54`）と損失計算（`fast_ops.py:72-146`）は既に FP32 化されているが、`dfly2` の `SDPA` や残差加算での FP16 オーバーフローに注意し、初期 100 step で NaN 監視を行うこと。

### 3.4 DFly2 アーキテクチャ自体の改善余地

1. **3 層 → 2 層化（`paired_layers=(55, 59)`）のアブレーション（Z170 SpecZip で 0 CCU 検証）**
   - 現行 3 層（`51, 55, 59`）は Q8_0 で `backbone=3.47 ms`（Q4_0 なら `~1.9 ms`）。2 層化すると `backbone` がさらに 33% 減（Q4_0 で **`~1.3 ms`**）、VRAM も `-33%` になる。
   - 仮に 2 層化で `τ` の低下が `-0.10` 以内なら、トータル `tok/s` は 2 層の方が高くなる可能性が高い。
2. **`IntraBlockCorrection` の ON/OFF トレードオフ検証**
   - `IntraBlockCorrection` は逐次スロット依存を作るため、`draft_head` を 1 回のバッチ呼出 (`T=5`) にまとめることを阻害している。
   - ただしテーマ C の **Top-32K/48K `draft_head` ショートリスト**を入れれば 5 回逐次呼出でも `~0.8 ms` まで縮むため、**`IntraBlockCorrection` は維持しつつショートリスト化するのが本命**。
3. **長文（32K–256K）での MTP に対する決定的な構造優位性**
   - Built-in MTP (`blk.64`) は 1 層 **Dense Causal Attention**（`qsa27b_kernels.cuh:1364`）のため、256K コンテキストでは MTP 用 KV キャッシュだけで `+1.0 GB` VRAM を消費し、`k=3` ドラフトごとに全 256K KV を 3 回スキャンして Attention だけで **`~2.7 ms`** 追加発生する。
   - DFly2 はターゲット QSA の Top-512 ブロック（2,048 tok）を完全共有するため、**追加 KV VRAM ゼロ・Attention 計算量 $O(1)$**。長文になるほど DFly2 が MTP を引き離す構造になっている。

### 3.5 テーマ B 優先度付きアクション表

| 優先度 | 対象 | アクション | コスト / 期待効果 |
|---|---|---|---|
| **P0** | `train_dfly2_online.py` + データ | `_infinite_messages_chat_stream` 修正 ＋ 日本語 `<think>` On-policy データ（Z170 Q4_K_M 夜間生成 2M tok + G4 FP8 バッチ生成 10–15M tok）投入 | ~10–15 CCU / `JA` 実機 `τ`: `1.6 → 2.5+` |
| **P1** | Phase 5 G4 オンライン高速化 | `PHASE5_G4_OPTIMIZATION_NOTES.md` の `teacher_batch=4` + `anchor_batch=256` + `loss_mode=exact` を 20 step 検証 | 0.5 CCU / G4 学習スループット `+15–25%` |
| **P1** | ハイブリッド SpecZip 構築 | Pre-RoPE K/V + `last_hidden` PCA-RWF + Teacher Top-64 logits + Top-512 bitmap キャッシュを G4 で 100M tok 生成 → Z170 PG500 32GB でマルチエポック学習 | ~40–50 CCU（1 回限り）/ 以後 Z170 で **CCU 0 円** の無制限実験基盤 |
| **P2** | `model.py` / `fast_ops.py` | Z170 SpecZip 上で (1) 2 層 vs 3 層、(2) 温度 $T=0.85$ + Top-1 補助 CE、(3) Q4 Fake-Quant QAT をアブレーション | 0 CCU / `τ` 最大化とドラフト 2 層軽量化の見極め |

---

## 4. テーマ C: `IKISUGI` 現エンジン実装（`sm_70` Volta）のボトルネック＆バグ監査

### 4.1 DFly2 ドラフト高速化（現状 Q8_0 `10.11 ms` → 目標 `~3.0–4.0 ms`）

現状（`Code BinSearch` `--dfly2-q8`）の内訳は **`backbone=3.47 ms + corr=1.33 ms + draft_head(5x)=5.31 ms = 10.11 ms`**。

1. **`draft_head (5x)` の `5.31 ms` が全ドラフト時間の 52.5% を占める原因と対策**
   - `qsa27b_engine.cu:1008`: `mm(m->lm_head, h, logits, 1)` をスロット `s=1..5` で最大 5 回呼んでいる。
   - `m->lm_head` は `[248320, 5120]` の Q6_K（**`1.044 GB`**）。PG500 の実効 HBM2 帯域 `~980 GB/s` で 1 回読むだけで **`~1.06 ms`**、5 回で **`5.31 ms`** と完全に帯域律速。
   - **対策（最優先・`-4.5 ms/round`）**: **語彙ショートリスト Draft Head（Top-32K〜48K 頻度順サブセット、Q4_0 or Q4_K）** をロード時に構築して `dfly2_round`（および `mtp_round`！）のドラフト提案専用に使う。
     - Top-32K × 5120 (Q4_0, `18 B/32 elems`) = **`94 MB`**（Top-48K でも **`141 MB`**）→ 1 回 **`~0.12–0.16 ms`**、5 回合計 **`~0.7–0.8 ms`**！
     - 検証 (`forward_tokens`) は元のフル 248K `lm_head` を使うため、**出力の数学的等価性（ロスレス性）は 100% 保証**される。Top-48K に ASCII・コード記号・頻出日本語トークン・`<think>`/`</think>` を含めればカバレッジは 99% 超（`native_mmvq.hpp:117` にも既に draft head subset の設計思想がある）。
2. **DFly2 重みの Q4_0 / Q4_K 化（`-1.8〜2.2 ms/round`、VRAM `-0.65 GiB`）**
   - `dfly2_drafter.cuh:262-311` は現在 `use_q8`（Q8_0, `1.39 GiB`）のみ実装。`native_mmvq` は既に `Q4_0` (type `2`, `18 B/32 elems`) と `Q4_K` (type `12`, `144 B/256 elems`) をサポートしているため、ロード時量子化を Q4_0 / Q4_K へ拡張するだけで `1.39 GiB → ~0.74 GiB`、`backbone + corr` は **`4.80 ms → ~2.6–2.9 ms`** へ短縮できる（精度が気になる `inj_proj` / `corr.o_proj` のみ Q8_0 維持の混合量子化も容易）。
3. **重複 `native_quantize_q8_1` 呼出の排除 ＋ `native_mmvq_pair` 融合（`-0.3〜0.5 ms/round`）**
   - `dfly2_drafter.cuh:423-429` の `gemm_f16()` は呼出のたびに `native_quantize_q8_1(xin, q8_buf, ...)` を走らせている。
   - 結果として、同一入力に対して `q_proj`/`k_proj`/`v_proj` で 3 回（`461-463`）、`gate_proj`/`up_proj` で 2 回（`477-478`）、`k_blk_proj`/`v_blk_proj` で 2 回（`486-487`）、`corr` の `swiglu_gate`/`swiglu_up`/`q_proj` で 3 回×5 スロット（`505, 506, 513`）と、**1 ラウンドで計 25〜30 回の無駄な量子化カーネル**が起動している。
   - `Engine::prep()` / `Engine::apply()` と同様に分離し、さらに `gate_proj` + `up_proj` を `native_mmvq_pair`（`native_mmvq.hpp:152`, Q8_0 2–8 列対応）で 1 カーネル融合できる。
4. **DFly2 側の CUDA Graph 化（`-0.4〜0.8 ms/round`）**
   - `dfly2_drafter.cuh:440-530` は現在 `anchor` を値渡ししているため CUDA Graph 化されておらず、1 ラウンドあたり 100+ カーネルのホスト起動オーバーヘッドが発生している。`d_pos` デバイスポインタ渡しに変更すれば `forward_backbone` と各スロット `refine_slot + draft_head` を丸ごと CUDA Graph キャプチャできる。

### 4.2 `VERIFY_T=2..6` のボトルネック解剖と短縮余地（現状 `T=1: 25.75ms → T=6: 60.40ms`）

実測で `T=1 → T=6` が **`2.35×`** に膨らんでいる最大の原因をコードから特定した。

| 発見箇所（ファイル・行番号） | 問題の内容 | `T=2..6` への影響と改善策 |
|---|---|---|
| **`qsa27b_engine.cu:575, 616, 631, 816`** ＋ **`native_mmvq.cu:3867-3876, 3940, 3958`** | **【最重要発見】`native_mmvq_il` が `sm_70` で未有効化かつ `T<=4` にハードコードされている**。<br>(1) `native_mmvq.cu:3940, 3958` では Volta `sm_70` は環境変数 `STRATA_SM70_TABLE=1` がないと `il_arch_ok() == false` で `native_mmvq_il` が全オフ。<br>(2) `qsa27b_engine.cu:575` (`q8_il` 確保) と `616, 631, 816` が **`T <= 4` にハードコード**されており、`T=5, 6` は常に非インターリーブ `native_mmvq` へフォールバックしている（`native_mmvq.hpp:158` と `native_mmvq.cu:3867` は `ncols=5..8` の `CP=8` を既にサポート済み）。<br>(3) `native_mmvq.cu:3770` の `kIl58Arch` に `cc=70` エントリがない。 | `q8_il` 確保と分岐を `T <= kMaxMmvqT (8)` へ拡張し、`kIl58Arch` に `sm_70` テーブルを追加＋`STRATA_SM70_TABLE=1` / `STRATA_MMVQ_IL_WIDE=1` を有効化。Volta は INT8 TC 非搭載で DP4A 律速になりやすいため、インターリーブ化による活性化ロード統合が直接効く。 |
| **`qsa27b_hmma.cuh:38-97, 211-213`** ＋ **`qsa27b_engine.cu:613, 1238`** | **`--hmma` がデフォルト OFF、かつ `TraitQ6K` 未対応・スケール二重復号あり**。<br>(1) `hmma_verify_supported` (`qsa27b_hmma.cuh:212`) は `Q4_K(12), Q5_K(13), IQ4_XS(23)` のみで **`Q6_K(14)` (`lm_head` 等) 非対応**。`T=6` の `lm_head` だけで `~5–6 ms` 消費。<br>(2) `TraitQ4K::unpack8` / `TraitQ5K::unpack8`（`38-97`）が `s=0..15` のループ内で毎回 `d, dmin, sc_v, mn_v` を復号しており、32 要素ブロックあたり**2 倍の重複復号**。<br>(3) `qsa27b_engine.cu:613-623` で `use_hmma_verify=true` の時も常に `k_to_f16` と `native_quantize_q8_1` の**両方**を毎層走らせている。 | (1) `TraitQ6K` を追加して `lm_head` を Volta 125 TFLOPS HMMA.884 に乗せる（`T=6` `lm_head` を `~5.5ms → ~2.0ms` へ）。<br>(2) `s` ループを 2 ステップ（32 要素）単位にまとめてスケール復号を半減＋次スーパーブロックのプリフェッチ検討。<br>(3) `--hmma` で `T=4..6` を実測し、DP4A (`native_mmvq_il`) と速い方を `T` ごとに自動選択（例: `T=1..3` は `mmvq_il`、`T=4..6` は `hmma`）。 |
| **`qsa27b_engine.cu:864-866`** ＋ **`qsa27b_kernels.cuh:780-808`** | **`ctx > 2048` で CUDA Graph が完全無効化される**。<br>`can_graph` の条件に `((pos + T - 1) / kQsaBlock <= kQsaTopBlocks)` があるため、2048 tok を超えた瞬間に全 64 層の CUDA Graph が切れ、1 ラウンドあたり `~2–4 ms` の起動オーバーヘッドが発生する。 | `k_qsa_v2_score`（`qsa27b_engine.cu:745`）のグリッドを `rows8(max_completed)` ではなく固定グリッド（内部で `b < n_completed` ストライドループ）に変更し、**2048 tok 超でも CUDA Graph を維持**する。 |
| **`qsa27b_kernels.cuh:290-356`** (`k_gdn_seq`) | 48 GDN 層は BF16 状態 `S` をレジスタに 1 回ロードして `T` ステップ回す設計で帯域効率は良好。ただし `T=6` では 48 層 × 6 ステップ × 3 `__syncthreads()` = 864 バリア。 | `VERIFY_T=2..6` の主律速は 48 GDN + 16 QSA の線形射影（DP4A 飽和）と `lm_head` であり、`k_gdn_seq` の優先度は上記 3 点の後。 |

- **現実的な短縮見込み**: 上記 3 点（`mmvq_il` `T=5..6` 有効化 ＋ `hmma` `TraitQ6K` / スケール最適化）により、PG500 での `VERIFY_T=4` は `45.96 ms → ~36–39 ms`、`VERIFY_T=6` は **`60.40 ms → ~44–48 ms`**（`T=1` 比 `~1.75–1.85×`）まで圧縮可能。

### 4.3 Milestone 12 Built-in MTP 実装のバグ・改善監査

| 重要度 | 箇所（ファイル・行番号） | 内容 | 対策 |
|---|---|---|---|
| **中 (バグ)** | `qsa27b_kernels.cuh:1364` (`k_mtp_dense_attn_part_f16`) | `for (int j = sp; j <= pos; j += kQsaAttnSplits)` に **`j < ctx` の境界チェックがない**（`k_attn_prep_f16:667` には `pos < ctx` がある）。生成が `ctx` に達すると `kc_mtp` / `vc_mtp` を OOB リードする。 | `const int j_max = min(pos, ctx - 1);` でガードする。 |
| **中 (無駄計算)** | `qsa27b_engine.cu:936, 939-941` (`mtp_kv_only`) | KV キャッシュ補充専用の `mtp_kv_only` が、**一切使わない `m->mtp.wq`（12,288 行の Q6_K/Q8_0 GEMM）** と 24 ヘッド分の Q prep を毎回計算して捨てている。Prefill 時と毎ラウンドの `commit+kv` 両方で無駄コスト。 | `apply(m->mtp.wq, ...)` を削除し、`HKV=4` ブロックのみ回す `k_attn_kv_prep_f16` を呼ぶ（`mtp_kv_only` の計算量 ~75% 削減）。 |
| **低 (制御ズレ)** | `qsa27b_engine.cu:370-371, 1159-1161` | `ema_slot_ms=1.0`, `ema_ver_ms[1..6]={26.8..41.0}` の初期値が実測（MTP 1 スロット `~2.1ms`, `T=4` `46.0ms`）より過小で、序盤の `adaptive_spec` が過剰に長い `k` を選びやすい。 | 実測値で初期化し、DFly2 用と MTP 用で `ema_slot_ms` を分離する。 |
| **低 (最適化余地)** | `qsa27b_engine.cu:1094-1147` (`mtp_round`) | `mtp_round` の 1 層推論＋`lm_head` が CUDA Graph 未対応。また `draft_head` 248K 語彙呼出（`4.43 ms/round`）も DFly2 と同じく Top-32K/48K ショートリスト化で **`~0.5 ms`** まで縮む。 | `mtp_round` にもショートリスト `draft_head` と CUDA Graph を適用すれば、MTP 自体も `69 → ~78 tok/s` まで伸びる（ただし 32K+ 長文では Dense Attention $O(L)$ の壁が残る）。 |
| **確認済 (OK)** | `qsa27b_engine.cu:946-954, 1191-1198, 1367-1380` | 長文 chunk 境界（`n_pairs = min(nt, n - 1 - i)`）、`n_acc == 0` 時の `kc_mtp[pos-1]` 整合、`adaptive_spec` plain fallback 時の `mtp_kv_only(..., prev_pos - 1)` 同期、`st_gdn` とのストリーム競合はいずれも**正常動作を確認**。 | 変更不要。 |

### 4.4 テーマ C 優先度付きアクション表

| 優先度 | 対象ファイル・行番号 | アクション | 期待短縮幅（1 ラウンドあたり） |
|---|---|---|---|
| **P0** | `qsa27b_engine.cu:1008, 1132` (+ 新規ショートリスト構築) | 頻度順 Top-32K〜48K 語彙の **Q4_0/Q4_K Draft Head サブセット**（~94–141 MB）をロード時生成し、ドラフト提案専用に使用。 | **`-4.5 ms`** (`draft_head` `5.31ms → ~0.8ms`) |
| **P0** | `qsa27b_kernels.cuh:706, 709, 1364` | `k_qsa_v2_k_pool_dyn` の二重 `+1` & RoPE 位置バグ修正 ＋ `k_mtp_dense_attn_part_f16` の `j < ctx` ガード追加。 | 正当性修正（`ctx > 2048` 必須） |
| **P0** | `qsa27b_engine.cu:575, 616, 631, 816` + `native_mmvq.cu:3770` | `q8_il` を `T<=8` へ拡張、`kIl58Arch` へ `sm_70` 追加、`STRATA_SM70_TABLE=1` / `STRATA_MMVQ_IL_WIDE=1` で `VERIFY_T=2..6` をベンチ。 | **`-8〜14 ms`** (`T=6` `60.4ms → ~46–52ms`) |
| **P1** | `dfly2_drafter.cuh:262-311, 423-530` | DFly2 の **Q4_0 / Q4_K 量子化** ＋ `prep_q8`/`apply_q8` 分離（重複量子化 25–30 回/round 削減）＋ CUDA Graph 化。 | **`-2.5〜3.0 ms`** (`bb+corr` `4.80ms → ~2.0–2.5ms`) |
| **P1** | `qsa27b_hmma.cuh:38-97, 211-225` + `qsa27b_engine.cu:613` | `TraitQ6K` 追加（`lm_head` HMMA 化）＋ `Q4_K`/`Q5_K` スケール復号ホイスト ＋ `T` に応じた `mmvq_il` / `hmma` 自動ディスパッチ。 | **`-4〜8 ms`** (`T=4..6` 追加圧縮) |
| **P2** | `qsa27b_engine.cu:865, 936-941` | `k_qsa_v2_score` の固定グリッド化で `ctx > 2048` CUDA Graph を有効化。`mtp_kv_only` の無駄な `wq` GEMM を削除。 | 長文で `-2〜4 ms/round`、MTP `commit+kv` `-75%` |

---

## 5. 総括：逆転の定量シミュレーション

テーマ C の P0/P1 改善だけで、`Code BinSearch` における DFly2（Phase 4 重みそのまま）は：
- ドラフト時間: `10.11 ms` → **`~3.3 ms`**（`bb+corr 2.5ms + draft_head 0.8ms`）
- `VERIFY_T=6`: `60.40 ms` → **`~46.0 ms`**
- 1 ラウンド合計: **`49.3 ms`**（`τ=3.909` で **`~79.3 tok/s`**、`th=0.30` `τ=3.20` でも `T=4.5` 相当 `~42 ms` → **`~76 tok/s`**）となり、現行 Built-in MTP `k=3` (`69.20 tok/s`) を明確に上回る。

ここにテーマ B（日本語 `<think>` On-policy ＋ Q4_K_M 軌跡 ＋ ハイブリッド SpecZip による Z170 マルチエポック学習）を加えることで、弱点だった `JA` 系の `τ` を `1.42–1.72 → 2.4–3.0` へ引き上げ、短文から 256K 長文まで一貫して Built-in MTP を超える構成が完成する。
