# Phase 4 完了後 総合レビュー結果・セカンドオピニオン（DFly2 vs Built-in MTP・Phase 5 学習戦略・IKISUGI エンジン監査）

> **ファイル配置について**: 依頼書の指定先 `docs/REVIEW_RESULT_POST_PHASE4_AND_ENGINE.md` には、本レビューの作業中に同じ依頼への別レビュー（`2830219`、228 行）が `main` に push された。**それを上書きせず、本レビューは別ファイルとして保存した。** 2 つのレビューの一致点・相違点・統合の提案は §0.4 にまとめた。

- **対象**: `kuraneko1/qsa-dfly2` `main` @ `92a03cc`、`kuraneko1/IKISUGI` `main` @ `ef0e70b`
- **パリティ基準として参照したもの**: `kuraneko1/qsa-indexer-forge` の `qsa/modeling_qsa.py`・`qsa/indexer.py`（QSA 参照実装）、`kuraneko1/Qwen3.8-27B-QSA-llama.cpp` の `conversion/qwen.py`（GGUF 変換時の norm `+1` 焼き込み）と `src/models/qwen35.cpp`
- **方法**: コードの静的精査（行番号は上記コミット時点）と、依頼書 §3–4 の実測値の分解。**このレビュー環境には GPU がないので、新しい実機計測は一切していない。** 将来の速度・τ はすべて試算（式は付録 A）なので、各アクションに検証手順を付けた。
- **表記**: `tok/s` は生成スループット、`τ` は 1 ラウンドあたりの受理トークン数（ボーナス 1 を含む）、`V(T)` は T トークン verify の所要時間。

---

## 0. エグゼクティブサマリー

### 0.1 結論

1. **DFly2 本体の訓練と推論の間に、致命的な不一致は見つからなかった。** P0-1（現在ブロック和集合）、RoPE 位置、ZeroCenteredRMSNorm の `+1`、ゲート付き Q、`refine_slot`（ctx attn＋prefix attn＋tanh ゲート bias 列）、`snap_top_blocks` の行選択（`n_kept-1` 行）は、いずれも `model.py` / `fast_ops.py` / `train_dfly2_online.py` と一致している（§A-1）。
2. 差は 3 つの要因の掛け算で説明できる。**① ドラフター品質（データ量と分布）、② エンジンのドラフト実行方式と制御、③ Volta の verify コスト構造。** Code では差の約 7 割が受理率、約 3 割がドラフト時間による。JA では DFly2 は実質 plain デコードに退化している。実測 `τ=1.63` は閾値ポリシーで上限 `1+0.93=1.93` に抑えられた値で、ドラフター固有の τ ではない（§A-3）。
3. 一方で、**ベンチには現れていないエンジンの実バグを 2 件（P0）見つけた**（§C-4）。
   - decode/verify 経路の QSA Indexer ブロックキー pooling（`k_qsa_v2_k_pool_dyn`）で `+1` が二重に掛かり、RoPE 位置も 3 ずれている。ctx > 2048 でターゲット品質と Index Share の両方に効く。
   - ピン留めステージングバッファ `h_embd_pin` に書き込み競合がある。MTP の prefill/decode と、3 チャンク以上の prefill で入力埋め込みが壊れ得る。
   
   今回のベンチは ctx < 2048 かつ 1 チャンクなので、どちらの影響も受けていない。

### 0.2 差の主因トップ 3

| # | 主因 | 根拠（実測値） | 寄与（試算） |
|---|---|---|---|
| **1** | **ドラフターの品質不足**。学習量が小さい（教師 49M tok、ドラフトスロット 30.7M に対し 1.41B パラメータ）。**日本語 `<think>` とターゲットの greedy 軌跡が学習データにない**。`val_tau`（T=1 の確率的受理、教師強制）が実機の判定（greedy 完全一致）とずれている | Code（th=0.3）で提出したドラフトの受理率が **DFly2 80.7%（88/109）、MTP 95.0%（94/99）**。`val_tau` では ja=3.11 が最高なのに、実機では JA が最低という逆転 | **Code の差の約 71%**（対数比）。JA の主因 |
| **2** | **エンジンのドラフト実行方式と制御**。248K 語彙の lm_head を**スロットごとに逐次 5 回＋毎回 host 同期**。0.55 の確信度閾値と**最大 256 トークンの指数バックオフ**。`ema_ver_ms` の初期値が楽観的（T=6 を 41 ms と仮定、実測 60.4 ms） | draft は DFly2 **10.11 ms（head が 53%）**、MTP 6.51 ms。JA Culture は 1 ラウンドあたり**平均提出 0.93 本**で、**128 tok 中 78 tok が plain** | **Code の差の約 29%**。JA では plain への退化を直接引き起こしている |
| **3** | **Volta の verify は T に対して重く伸びる**（T=6 で 2.35×、1 トークンあたり +6.9 ms）。そのため DFly2 の「長いブロック」が速度に結びつかない | mmvq は重みの読み出し量が T に依存しないのに、時間は T に線形に増える → **INT(dp4a) 演算律速**。th=0 で τ=3.909 > MTP 3.686 なのに **52.15 tok/s** | 長いドラフトを常に不利にする構造要因（両方式に効くが、DFly2 により不利） |

> BF16/FP8 教師と Q4_K_M ターゲットの量子化ズレは、**両方式に効く二次要因**と判断した。MTP も Qwen が BF16 dense モデルで学習したものなのに、Q4_K_M 上で 95% 受理されている。大きさは §A-4 の方法で測ること。

### 0.3 DFly2 で MTP を逆転する最短ロードマップ

| Step | 内容 | コスト | 期待値（試算、付録 A）。Code BinSearch: DFly2 / MTP k=3 |
|---|---|---|---|
| **S0 計測の正規化**（1–2 日） | JA を `--draft-thresh 0 --no-adaptive-spec` で回し**固有 τ** を測る。`VERIFY_T` を `--hmma` / `--fast-multi` / `--gemm-t` / `STRATA_SM70_TABLE=1` の組み合わせで再測定。`val` に greedy τ を追加（§B-3） | 0 CCU | 判断材料（現状 57.1 / 69.2） |
| **S1 エンジン即効**（~1 週） | short-list head（32K 語彙）、GPU 側 embedding と draft ループの Graph 化、閾値の online 校正、バックオフ上限 32、`ema_ver_ms` を起動時に実測で初期化、P0 バグ 2 件の修正 | 0 CCU | **~63 / ~76**（MTP にも短縮 head を適用した場合） |
| **S2 verify の Tensor Core 化**（1–2 週） | HMMA verify を Q6_K/Q8_0 まで拡張し、ソフトウェアパイプライン化。**T=6 ≤ 33–35 ms** を目標 | 0 CCU | **th=0 で ~103 / ~112** |
| **S3 Phase 5 学習** | JA `<think>` の on-policy データ、greedy 軌跡、**Q4_K_M 特徴での蒸留**（Z170 で抽出）、greedy CE 項、データ 3–5×、anchors/seq 4× | ~100–200 CCU（または Z170） | **τ(th=0) 4.3–4.6 で ~115–125 tok/s → MTP を超える** |
| **S4 構造**（S1 と並行で試作可） | **MTP-anchored DFly2**（slot 1 を MTP、slot 2–5 を DFly2）、parallel draft + 1 回 refine（head を 2 回に削減）、γ=7、32K の実長文で学習 | — | slot 1 の受理率が支配的に効く。**32K 超では S2 の段階で逆転し得る**（§B-6） |

短文コンテキストでは、MTP はエンジン改善（S1/S2）の恩恵を DFly2 と同等に受ける。**このためエンジン改善だけでは逆転できない。逆転の決め手は S3（学習）と S4（MTP-anchored）。** 長文（≥ 16–32K）では、MTP の dense attention コストが線形に増えるので、DFly2 の有界コストが構造的な優位になる。ただし DFly2 の 8K 超での τ はまだ検証していない。

### 0.4 同じパスの既存レビュー（`2830219`）との関係

**一致している点**（独立した 2 つのレビューが同じ結論。確度が高い）:

- DFly2 本体のパリティは一致していて、差の原因はパリティバグではない。
- `k_qsa_v2_k_pool_dyn` に `+1` の二重適用と RoPE 位置ずれのバグがある（ctx > 2048 で発火）。
- 248K 語彙の draft head が最大のドラフトコストで、short-list head が最優先。
- JA `<think>` データの欠如と chat template の不整合。
- `draft_thresh=0.55` と `ema_ver_ms` の楽観的な初期値が、JA で plain デコードへの退化を招いている。
- HMMA verify に Q6_K を追加すべき。ctx > 2048 で CUDA Graph が無効になる。
- SpecZip は「RoPE 前の K で保存し、教師ターゲットは top-k logits で保存する」形に修正して使うべき。

**相違点**（判断が必要なもの）:

| # | 論点 | `2830219` | 本レビュー（根拠） |
|---|---|---|---|
| 1 | `k_qsa_v2_k_pool_dyn` の RoPE 位置の正解 | 「`b*4` か `b*4+3` のどちらかに統一」と未確定 | **`b*4`（ブロック先頭）に確定。** 参照実装 `qsa-indexer-forge/qsa/modeling_qsa.py:84-86`・`qsa/indexer.py:126-132`、llama.cpp `src/models/qwen35.cpp:818,878-879` のすべてがブロック先頭位置で回している。prefill 経路の `k_qsa_v2_k_pool:747` も `b*4` で正しい |
| 2 | エンジン改善だけで逆転できるか | §1.2・§5 で「Step 1 だけで Code 72–79 tok/s となり、MTP 69.2 を逆転」 | **比較相手が改善前の MTP。** short-list head と verify の改善は MTP にも同じだけ効く（`2830219` 自身も §4.3 で MTP → ~78 と試算）。同じ条件で比べると逆転しない（付録 A）。**逆転には S3（学習）か S4（MTP-anchored）が必要** |
| 3 | Code の差の支配要因 | 「ラウンドコストが 100%」 | これは th=0 で比べた場合の話。DFly2 の実運用点 th=0.3 では、受理率の差（80.7% vs 95.0%）が対数比で約 71%。どちらの動作点にも当てはまる結論は「**コストと受理率の両方を直さないと逆転しない**」 |
| 4 | データ量 | 「桁の問題ではない」 | Phase 4 の val は LR が下限になるまで単調に伸びていて、飽和の証拠はない。とはいえ両レビューとも 100–300M tok 規模を推奨しているので、実務上の差は小さい |
| 5 | MTP のバックオフ時の KV 同期 | `qsa27b_engine.cu:1367-1380` を「正常動作を確認」 | 同期のロジックは正しい。ただし**ピン留めバッファ `h_embd_pin` の書き込み競合（C-P0-2）**があり、MTP KV が非決定的に汚れ得る。prefill が 2 チャンク以上だと確実に壊れる |
| 6 | DFly2 の Q4 化 | P1 で mmvq のまま Q4_0/Q4_K 化 | Volta の mmvq（dp4a）は M=6 で INT 律速なので、Q4 化の効果は 1.3× 程度と見積もる。**HMMA 化を先に**やり、メモリ律速にしてから Q4 化する（C-1） |

**`2830219` にあって本レビューになかった有効な指摘**（本レビューでもコードで確認した。採用を推奨）:

- **sm_70 では `native_mmvq_il` が `STRATA_SM70_TABLE=1` なしだと無効**（`IKISUGI/engine/src/kernels/cuda/native_mmvq.cu` の `il_arch_ok()`: `major == 7 && minor == 0 && sm70_opt_in()`）。そのため、エンジンが T=2..4 で行っている IL 量子化（`qsa27b_engine.cu:616-618`）は使われず、無駄になっている。本レビューの S0 計測にこの条件を追加した。
- `mtp_kv_only` が、使わない Q 射影（`apply(m->mtp.wq, …)` と 24 ヘッド分の Q prep）を計算している（`qsa27b_engine.cu:936,939-941`）。KV だけで足りる。
- `gemm_f16` が同じ入力を GEMM ごとに再量子化している（`dfly2_drafter.cuh:425-426`）。q/k/v、gate/up、k_blk/v_blk で量子化を共有できる。
- `k_mtp_dense_attn_part_f16` に `j<ctx` のガードがない（本レビュー C-P2-1 と同じ趣旨）。

**本レビューにだけある主な指摘**:

- C-P0-2（`h_embd_pin` の競合）
- A-P4（`MAX_POS_OFFSET` が数学的に無効）
- A-P6（`mtp_fusion` が `None` だった可能性）
- §B-3（greedy 指標のコード、D-PACE を教師 argmax 基準に）
- C-P1-4（MTP の hidden 規約 pre-norm / post-norm の A/B）
- C-P1-3（全スロット算出後に T を選ぶ方式と、`p̂` の online 校正）
- C-P1-6（バックオフのプローブ）
- S4（MTP-anchored DFly2）
- B-2 の 1（IKISUGI で Q4_K_M 特徴をダンプして蒸留）
- C-2 の HMMA カーネルの具体的な改良点（レジスタでのダブルバッファ、`m8n8k4`）

**統合の提案**: 1 ファイルにまとめるなら、`2830219` を骨格にして、上の「本レビューにだけある主な指摘」と相違点 #1–#3 の訂正を追記するのが最短。

---

## テーマ A：Built-in MTP と DFly2 の差の原因

### A-1. 訓練/推論パリティ監査（DFly2 本体）

| # | 項目 | 学習側（qsa-dfly2） | 推論側（IKISUGI） | 判定 |
|---|---|---|---|---|
| 1 | ZeroCenteredRMSNorm `(1+w)` | `src/qsa_dfly2/model.py:45-56` | ロード時に `+1` を焼き込み: `dfly2_drafter.cuh:338-339,347-348,353-354,362-363,370,373`。`k_rms` は `w` をそのまま乗算: `qsa27b_kernels.cuh:58-67` | ✅ 一致（`inj_gate` と `block_gate*` に `+1` を付けないのも正しい） |
| 2 | ゲート付き Q（ヘッド単位で `[q;gate]` が交互に並ぶ） | `model.py:111-114,143-144` | `k_dfly2_prep_qkv_blk` `qsa27b_kernels.cuh:992,1009-1011`、merge の `d_sigm(gate)` `:977` | ✅ |
| 3 | partial RoPE（NEOX 方式、64 次元、θ=1e7） | `train_dfly2.py:133-143`、`model.py:64-71` | `qsa27b_kernels.cuh:1001-1008`、`:1034-1041` | ✅（学習側は cos/sin を bf16 に丸めている。推論側は fp32 で、精度は推論側のほうが良い） |
| 4 | ブロック位置 `A..A+5`（アンカー = 未処理トークン位置） | `train_dfly2_online.py:817` | `dfly2_round` が `anchor=pos` を渡す: `qsa27b_engine.cu:988` | ✅ |
| 5 | slot 0 の注入（`emb + gate⊙W[norm(emb);norm(h_{A-1})]`、emb が先） | `model.py:393-397`、`h_prev=last_hidden[A-1]` `train_dfly2_online.py:795` | `dfly2_drafter.cuh:446-450`、`d_last_h` は row `n_kept-1` `qsa27b_engine.cu:913-915` | ✅ |
| 6 | `last_hidden` の種類（**最終 norm 前**の残差） | `lm.layers[-1]` の forward hook `train_dfly2_online.py:718-724` | 最終 `k_add` 後の `x` `qsa27b_engine.cu:842-848` | ✅（どちらも pre-norm） |
| 7 | mask slot 1..5 ← `mask_emb[0..4]` | `model.py:401-402` | `dfly2_drafter.cuh:455` | ✅ |
| 8 | **P0-1: 現在ブロック和集合**（row `A-1` の top-512 ∪ `{⌊(A-1)/4⌋}` の `≤A-1` 部分、重複なし） | `fast_ops.py:45-55` | top ループ `qsa27b_kernels.cuh:1085-1095` ＋ tail `:1097-1101`。snapshot は row `A-1` の top-k のみ（`n_completed=(A-1)/4` なので現在ブロックは**決して含まれない** `:788-792,815`） | ✅ 一致（下記の注参照） |
| 9 | ブロック内 attention（非因果、6 スロットすべてが全 6 位置を見る） | `model.py:132-141` | `qsa27b_kernels.cuh:1102-1112` | ✅ |
| 10 | snapshot の行選択 | row `A-1` | verify は全行を保存 `qsa27b_engine.cu:755-759` → `commit_verify` が row `n_kept-1` を採用 `:913-920`。plain decode は row `T-1` `:760-764` | ✅（Phase 3 以前の懸念は解消済み） |
| 11 | correction の入力順 `[norm_h(h_k); norm_e(e_{k-1})]` | `model.py:267,313` | `dfly2_drafter.cuh:502-503` | ✅ |
| 12 | correction の ctx attn（層 59 = idx 2、RoPE 位置 `A+k`） | `model.py:270-279,423`、`cos_blk[:,:,1:]` | `kc[14]`, `snap_top_blocks[2]` `qsa27b_engine.cu:1003-1004`、`anchor+slot_idx` `dfly2_drafter.cuh:515` | ✅ |
| 13 | prefix attn（`k_pre/v_pre` は **norm 前の** backbone 出力 `h_blk` から作り、`j≤k` を見る） | `model.py:241-251,282-287` | `dfly2_drafter.cuh:485-490`、`qsa27b_kernels.cuh:1217-1227` | ✅ |
| 14 | tanh ゲートの bias 列（slot k は列 k を使う、0 列目ではない） | `model.py:290,340` | `gate_bias[h*16+slot_idx]` `qsa27b_kernels.cuh:1229` | ✅ |
| 15 | `prev_emb`（slot 1 = アンカー、slot k = y_{k-1}） | `train_dfly2_online.py:822-823` | `qsa27b_engine.cu:984-985,998-1001` | ✅（学習は教師強制、推論は drafted。後述の exposure bias） |

> **注（#8 の微差）**: 参照実装（`qsa-indexer-forge/qsa/indexer.py`）では、`A-1 ≡ 3 (mod 4)` のとき現在ブロックが「完了ブロック」としてスコア対象になり、top-512 に入り得る。その場合、学習側の和集合は「他 511 ブロック＋現在ブロック」になる。エンジンは「他 512 ブロック＋現在ブロック」になる。差は 2052 中 1 ブロックで、ctx > 2048 のときだけ起きる。実害はない。

**実装パリティ以外で、学習と推論の非対称がある箇所**（いずれも致命的ではない。対策は §B）:

| ID | 内容 | 該当箇所 | 影響度 |
|---|---|---|---|
| A-P1 | **教師 = FP8 W8A8 化した BF16 モデル、配備ターゲット = Q4_K_M。** last_hidden・ペア層 KV・logits のすべてが分布ごとずれる | `train_dfly2_online.py:625-627`、`fast_ops.py:191-214` | 中（要計測 §A-4） |
| A-P2 | **embedding と lm_head の量子化ズレ。** 学習は BF16 の `embed_tokens`/`lm_head`、推論は GGUF の量子化 `token_embd`（host でデコード）と `output.weight`（通常 Q6_K） | `train_dfly2_online.py:593-594` ↔ `qsa27b_engine.cu:137-160,283,1007-1008` | 小（数行で解消できる） |
| A-P3 | **exposure bias。** correction は教師強制（正解トークン）で学習し、推論では drafted トークンで動く。しかも prefix attn の K/V は**ドラフトトークンを見ない**（`h_blk` 由来）ので、slot k は直前 1 トークン以外の drafted 列を知らない | `model.py:282-287`、`train_dfly2_online.py:822-823` | 中（slot 3 以降が効く） |
| A-P4 | **`MAX_POS_OFFSET` は数学的に無効。** ctx K と block 位置を同じ δ だけ回すだけで、RoPE は相対位置しか見ないので attention は不変（bf16 丸め以外）。8K を超える相対距離は学習できない | `train_dfly2_online.py:797-815,817` | 長文の汎化では重要（§B-6） |
| A-P5 | `--dfly2-q8` では `k_pre/v_pre` の入力が **norm 前の残差 `h_blk`** のまま Q8_1 量子化される。巨大活性次元があると同じ 32 要素ブロックの他要素が 0 に潰れる | `dfly2_drafter.cuh:426,486-487` | 小（Code では劣化ゼロを確認済み。JA でも要確認） |
| A-P6 | **`mtp_fusion` は Phase 1–4 で `None` だった可能性が高い。** HF の Qwen3.5/3.8 クラスは `mtp.*` 重みを読み込み時に捨てるので、`getattr(model,"mtp")` が `None` になり、`inj_proj` はランダム初期化 | `train_dfly2_online.py:615-623` | 小〜中（初期化の質。§B-5 で活用） |
| A-P7 | ctx > 2048 でターゲットの Indexer（decode/verify 経路）が参照実装と違うブロックを選ぶ。Index Share で渡すコンテキスト集合が、学習時の分布からずれる | §C-4 C-P0-1 | 長文で大きい（今回のベンチには影響なし） |

### A-2. 再発防止：パリティのゴールデンテスト

上の表は静的に確認したもの。今後の変更で崩れないよう、以下のテストを追加することを推奨する（P1、半日）。

1. `model.py` で固定シード・固定入力（`anchor_emb`, `h_prev`, 3 層の ctx K/V＋`top_blocks`, `prev_embs`）の `forward_block` と `forward_slot` の出力を `.safetensors` にダンプする。
2. IKISUGI に `--dfly2-golden <file>` を追加し、`forward_backbone` → `refine_slot(1..5)` の出力と比較する。基準は FP16 で max rel err < 2e-2、cos > 0.9995。
3. ケース: `A%4 ∈ {0,1,2,3}`、`A < 2048` と `A > 2048`（top-512 経路）、`n_sel=0`。

### A-3. 差の定量分解

`tok/s = τ / (t_draft + V(T̄) + t_commit)` で分解した。

**Code BinSearch（DFly2 Q8 th=0.30 vs MTP k=3）**

| | DFly2 | MTP | 比 |
|---|---:|---:|---:|
| τ | 3.200（88/109、40 ラウンド） | 3.686（94/99、35 ラウンド） | 0.868 |
| 提出本数/ラウンド | 2.73 | 2.83 | ≈ |
| 提出ドラフトの受理率 | **80.7%** | **95.0%** | — |
| draft | **10.11 ms**（bb 3.47 + corr 1.33 + head 5.31） | 6.51 ms（layer 2.08 + head 4.43） | +3.60 ms |
| verify | 45.31 | 45.36 | ≈ |
| 1 ラウンド合計 | 55.58 | 52.43 | 0.943（コスト比） |
| tok/s | 57.10 | 69.20 | **0.825** |

- `ln(0.868) = −0.141`（受理率）、`ln(0.943) = −0.059`（コスト）。**差の約 71% が受理率、約 29% がドラフト時間。**
- ドラフト時間 10.11 ms の内訳は **head 53% > backbone 34% > corr 13%**。DFly2 は 1 ラウンドで平均 ~3.7 スロット分の head を計算しているが、提出は 2.73 本。閾値やコストモデルで捨てるスロットの head も払っている。
- th=0.0 では τ=3.909 で MTP を超える（提出 ~4.5 本/ラウンド）。しかし T≈5.5 の verify（~57 ms）で 52.15 tok/s に落ちる。**「長いドラフトほど損」になるのは主因 3（verify の T スケール）による。**

**JA Culture `<think>`（DFly2 FP16 th=0.55 vs MTP k=3）**

- DFly2 の 1 ラウンド = 4.94 + 1.34 + 2.80 + 33.2 = **42.3 ms で 1.633 tok → 25.9 ms/tok**。plain（約 26.3 ms/tok）とほぼ同じ。そのため外側の指数バックオフが作動し、**128 tok 中 78 tok が plain** になった。結果の 38.2 tok/s は plain と同じ水準。
- **τ=1.633 は上限 1+0.93=1.93 に抑えられた値**で、提出したドラフトの受理率は 68%。MTP も平均提出 1.90 本（k=3 でも閾値で切られている）で、受理率は 86%。
- つまり JA の差は、「ドラフターの確信度が低い → 閾値で切られる → 提出が少ない → コストモデルとバックオフが spec を止める」という連鎖でほぼ全部説明できる。**ドラフター固有の JA τ はまだ測られていない**（S0 の最優先計測）。

### A-4. Q: Code では th=0.0 で τ=3.909 なのに、JA では τ=1.63 止まりなのはなぜか

**答え: 3 つの要因が重なっている。比較している条件自体が同じではない。**

1. **閾値条件が違う**（ポリシーの問題、寄与大）。3.909 は th=0.0、1.63 は th=0.55＋adaptive＋バックオフでの値。th=0.55 のもとでは τ ≤ 1+提出本数 になる。JA は高エントロピー（助詞や同義語の揺れ）なので、**ターゲット自身の分布が平坦**になる。このため、argmax が一致していてもドラフターの最大確率 `d_p` は小さくなる。**greedy 受理の予測量として、`d_p` は JA で系統的に過小になる。**
2. **JA 学習データの分布が実機とずれている**（データの問題、寄与大）。JA ドメインの 80% は `Takenoko…-10K`（1 万会話）、20% は FineWeb-2/Wikipedia で、**`<think>` 付きの日本語応答がない**。`_infinite_messages_chat_stream`（`train_dfly2_online.py:308-333`）は Qwen3.x の chat template（非思考時の空 `<think>\n\n</think>\n\n`）も付けていない。一方、`val_tau` の ja は 3 系列だけで、検証セットを入れ替えた Step 400 で 2.075 → 2.720 と跳ねた。**ノイズが支配的で、実機 JA の予測量になっていない。**
3. **実装パリティの問題ではない**（§A-1 で全項目一致）。ctx < 2048 では Indexer のバグ（C-P0-1）も効かない。

**BF16 vs Q4_K_M の切り分け方法**（S0、0 CCU）: 各ドメイン 32 系列 × 2K tok について、①HF 教師（BF16 と、学習で使った FP8 W8A8）、②IKISUGI Q4_K_M（verify の logits を全行ダンプ）の **top-1 一致率**を測る。この一致率 `a_q` が、完全な教師模倣ドラフターの per-slot 受理率の上限になる（5 スロット連鎖なら `a_q^5`）。予想は Code/Math で 97–99%、JA 散文で 92–96%。`a_q < 95%` のドメインがあれば、B-2 の Q4 特徴蒸留を最優先にする。

### A-5. 要因の重みづけ（依頼書 A-2 への回答）

| 要因 | 判定 | 理由 |
|---|---|---|
| 学習データ量（49M vs 数兆） | **大（1 位）** | 1.41B パラメータに対し、教師付きドラフトスロットは 30.7M（0.022/param）。Phase 4 の val τ は LR が下限 8e-6 に落ちるまで単調に伸びていた（1.99 → 2.61）。容量よりデータと LR スケジュールが律速。MTP は事前学習・事後学習ですべての位置に MTP loss を受けている |
| 日本語 `<think>` の欠如 | **大（JA に限れば 1 位）** | JA τ の上限を決めているのは確信度で、確信度は分布の一致度で決まる。`<think>` 付き日本語推論文は 1 トークンも学習していない |
| 評価指標・損失のズレ（T=1 確率受理 vs greedy） | **中〜大** | 実機は `target_picks == cand` の完全一致（`qsa27b_engine.cu:1056`）。val も損失も T=1 の分布一致を見ている（`train_dfly2.py:146-163`）。D-PACE の重みの元はデータセットトークン（`fast_ops.py:139-141`, `train_dfly2_online.py:827`）で、教師 argmax ではない |
| ドラフト時間（bb/corr/head） | **中（Code の差の約 29%）** | head 5.31 ms が最大。短縮できる幅は §C-1 で約 −6 ms |
| verify の T スケール | **中（構造的）** | DFly2 の長ブロックの利点を相殺する。§C-2 |
| BF16/FP8 vs Q4_K_M | **小〜中（要計測）** | 両方式に効く。MTP は BF16 dense で学習されたのに 95% 受理 |
| 実装パリティ | **小（短文ベンチでは差なし）** | §A-1 の通り。長文では C-P0-1 が効く |

### A-6. テーマ A アクション表

| ID | 優先度 | 対象 | 内容 | 期待効果 | 工数 |
|---|---|---|---|---|---|
| A-1 | **P0** | 計測 | JA 3 種を `--draft-thresh 0 --no-adaptive-spec --profile` で測り、DFly2 の**固有 τ と slot 別受理率**を得る（MTP も同条件で） | JA の差がデータ起因かポリシー起因かが確定する | 1 h |
| A-2 | **P0** | `train_dfly2.py:146-163` | greedy 指標（slot 別 argmax 一致、`τ_greedy`）を val に追加する（§B-3 にコード） | 実機と相関する指標で最良チェックポイントを選べる | 0.5 h |
| A-3 | P1 | `train_dfly2_online.py:766`、`--val-samples` | val をドメインあたり 3 → 32 系列に増やし、Phase 間で固定する。さらに**エンジン整合 eval**（Q4_K_M の greedy 生成文で教師強制）を別に持つ | val のノイズ ±0.3 → ±0.05 | 0.5 日 |
| A-4 | P1 | 計測 | BF16/FP8/Q4_K_M の top-1 一致率をドメイン別に測る（§A-4） | 量子化ズレの寄与が確定する | 0.5 日 |
| A-5 | P1 | テスト | パリティのゴールデンテスト（§A-2） | 今後の退行を防ぐ | 0.5 日 |
| A-6 | P1 | `train_dfly2_online.py:615-623` | `mtp_fusion is None` をログで確認する。`None` なら safetensors から `mtp.*` を直接読む（または GGUF の `blk.64.nextn.*` をデコード） | §B-5 の MTP 初期化の前提 | 1 h |

---

## テーマ B：DFly2 の τ を伸ばして MTP を超える Phase 5 学習戦略

### B-1. データ設計

**現状の問題**（`train_dfly2_online.py:391-406`）:

- JA = 80% `Takenoko…-10K`（1 万会話。1 会話あたり約 1.5K tok と仮定すると Phase 4 で約 0.65 epoch 消費しており、Phase 5 を 4× にすると 3 周目に入る）＋ 20% Web/Wiki。`<think>` 付き日本語がない。
- `whittle-distill` を math と code の両方に `source_filter` なしで流している（2 本のストリームが同じ分布）。code は QSA 長文枠が 0%。
- 4 ドメインを均等配分している。配備時の利用比率や、改善余地の大きさに合っていない。
- 生成の多くはサンプリング系と推測される。一方、エンジンは greedy。

**推奨配分（Phase 5）**

| ドメイン | 比率 | 内訳 |
|---|---:|---|
| **JA** | **35%** | `<think>` ON 50% / OFF 50%（OFF は公式 chat template の空 think ブロック込み）。Magpie 方式（Qwen3.8 自身に日本語プロンプトを生成させる。ライセンス上もクリーン）で作ったプロンプト＋既存の日本語指示データ（ライセンスは要確認）。**応答はターゲットで生成** |
| Code | 25% | DaoCloud code ＋ whittle の code（`source_filter` を修正）＋ 長文リポジトリ文脈 10% |
| Math/推論 | 15% | whittle math ＋ OpenR1（`<think>`） |
| EN 一般 | 15% | DaoCloud ＋ FineWeb-Edu |
| 長文（≥32K） | 10% | QSA 回復データや長文書類。**seq_len 32K の実長文**で（`MAX_POS_OFFSET` では代用できない。A-P4） |

**生成方法の分担**

- **バルク**（50–100M tok）は G4 上の vLLM/SGLang で BF16/FP8 の Qwen3.8-27B（dense）からバッチ生成する。温度は 0.6–0.7 を 70%、**greedy を 30%**。
  - 目安は 2–4K tok/s、50M tok で 4–7 h。Phase 4 の実績単価（約 15 CCU/h）で 60–105 CCU。
- **JA `<think>` の重点データ**（10–20M tok）は Z170 上の QSA llama.cpp（Q4_K_M）を並列スロット server で動かし、**配備ターゲット自身の on-policy** で生成する（0 CCU）。
  - 並列 8–16 で集約 150–300 tok/s と仮定すると 1–2 日（要実測）。
- 学習の**入力特徴（hidden/KV/index）は §B-2 の Q4 特徴抽出に一本化**する。BF16 で生成した文でも、Q4 の特徴で教師強制すれば配備時との整合が取れる。

**anchors/seq を増やす**（設定変更のみ、即効）

- Phase 4 は 8192 tok に対して 1024 anchors（位置の 12.5%）。教師 forward が step 時間の 59% を占めるので、**anchors/seq を 4096 にすると、教師 1 tok あたりの教師信号が 4 倍**になる。
- 試算では step は 12.7 → 約 28 s、draft_tok/s/CCU は約 1.8×。同じ系列内の anchor は相関するが、別位置なので情報量はある。
- キャッシュ方式（§B-4）なら教師コストはゼロなので、**全位置を anchor にする**のが自然。

### B-2. BF16（FP8）教師 vs Q4_K_M 配備ターゲットのギャップ対策

効果の大きい順に並べる。

1. **Q4_K_M 特徴での蒸留（推奨・本命）**。IKISUGI の prefill 経路に `--dump-features` を足し、次をダンプする。
   - 全位置の `x`（最終 norm 前の残差 = 推論で `d_last_h` に入るもの）
   - `kc/vc[12..14]`（L51/55/59 の KV）
   - anchor 行の `top_blocks`（ctx > 2048 のときのみ）
   - 教師 logits は ①ダンプした `x` に `output_norm` と、GGUF の `output.weight` をデコードした Q6_K 重みを掛けて PyTorch で計算するか、②prefill 時に top-128 logits＋logZ を直接ダンプする。
   - これで last_hidden・KV・index・logits のすべてが**配備ターゲットと完全に一致**し、FP8 教師も不要になる。
   - Z170 PG500 の PP 実測は 970 tok/s（PP2048）なので、100M tok で約 29 h、**0 CCU**。
   - **前提**: C-P0-1（pooling バグ）を先に直すこと。prefill 経路（`k_qsa_v2_k_pool`）自体は正しいが、短い最終チャンク（T ≤ 8）は dyn 経路を通る。
2. **最小対策（2 行）**。学習の `emb_w` と `head_w` を、GGUF の `token_embd`/`output.weight` をデコードしたテンソルに差し替える（`train_dfly2_online.py:593-594`）。A-P2 が解消する。
3. **FP8 教師は「速度のための近似」と明記して使い分ける**。キャッシュ方式で教師を 1 回しか回さないなら、BF16 に戻すコストは小さい（G4 で BF16 27B は 54 GB に収まる）。

**損失の観点**:

- label smoothing は greedy 受理には効かない。
- 量子化対応（QAT）は、ドラフターを Q8 で使う限り不要（劣化ゼロを確認済み）。Q4 化するときだけ検討する。
- `loss_mode=exact` と `topk(128)` は、greedy 受理に対して実質同等。速度で選べばよい（`topk` は教師側の保存も軽い。§B-4）。

### B-3. 損失と評価指標を greedy 配備に合わせる

**(a) greedy 指標**（A-2。`train_dfly2.py` に追加）

```python
@torch.no_grad()
def compute_greedy_metrics(draft_hidden, teacher_hidden, lm_head_weight, target_norm):
    d = F.linear(target_norm(draft_hidden).to(lm_head_weight.dtype), lm_head_weight).argmax(-1)
    t = F.linear(target_norm(teacher_hidden).to(lm_head_weight.dtype), lm_head_weight).argmax(-1)
    match = (d == t).float()                      # [A, gamma]
    surv = torch.cumprod(match, dim=-1)
    return (1.0 + surv.sum(-1)).mean().item(), match.mean(0).tolist()
```

ベストチェックポイントは `τ_greedy` で選ぶ（現状の `sum min(p,q)` は併記用にする）。

**(b) greedy CE 項**（`fast_ops.py:_topk_dpace_from_logits`。追加計算はほぼゼロ）

- `t_idx[...,0]` は教師の argmax で、`log_q_k[...,0]` はその draft 側の log 確率。`slot_loss += λ_g * (-log_q_k[...,0])`（λ_g = 0.2–0.3）とする。
- **D-PACE の `dpace_p` も、データセットトークン（`target_ids`、`train_dfly2_online.py:827`）ではなく教師 argmax の確率に替える**（`fast_ops.py:139-141`）。greedy 配備では、受理するかどうかは教師 argmax で決まるため。
- データが greedy 軌跡（B-1）なら、両者はほぼ一致する。

**(c) exposure bias 対策**（A-P3）

- correction の `prev_embs` を、確率 p_ss（0 → 0.3 へ漸増）で backbone 自身の argmax トークンに置き換える（scheduled sampling）。
- §B-5 の「parallel draft + refine」を採用するなら、この方式が学習と推論で一致する正解になる。

### B-4. SpecZip（`arXiv:2611.35534`）と Z170 マルチエポック学習の実現性

**※論文本文は確認していない。`PHASE5_G4_OPTIMIZATION_NOTES.md` §3 の要約に基づいて評価した。**

**結論: 実現可能で、強く推奨する。ただし「何を、どう圧縮するか」を DFly2 向けに変える必要がある。**

| キャッシュ項目 | 用途 | 推奨形式 | KB/tok | 注意点 |
|---|---|---|---:|---|
| 教師 logits | 損失のターゲット | **top-128（値 fp16＋id 24bit）＋ logZ（fp32）**。`topk` 損失に必要な情報は**これで厳密に揃う** | ~0.65 | **hidden を PCA 圧縮して logits を再計算すると、教師そのものが摂動する**（僅差の top-1 が入れ替わる）。教師ターゲットは logits で持つべき |
| last_hidden（`A-1`） | slot 0 注入の入力 | SpecZip PCA-RWF 16× | ~0.64 | 入力側なので多少の誤差は許容できる（SpecZip の想定領域） |
| ペア層 KV（3 層） | ctx attention | **K は RoPE 前**（`k_norm` 後）に保存し、ロード時に RoPE を掛け直す。rope 64 次元は無圧縮、残り 192 次元は per-head PCA で rank 64–96、V は rank 96–128。どちらも FP8 e4m3（チャネル別スケール） | ~2.5–3.5 | RoPE 後の K を PCA すると位置成分が混ざって効率が落ちる。16× は softmax を通るので危険。**4× 前後から始め、τ のパリティを確認してから**上げる |
| `top_blocks` | Index Share | anchor 行のみ、int16 × 512 × 3 | ~0.3（8 tok に 1 anchor の場合） | ctx ≤ 2048 では不要（全ブロック） |
| **合計** | | | **~4–5** | 100M tok で約 0.4–0.5 TB（Z170 SATA の空き 844 GB に収まる）。生の BF16 なら 23.5 KB/tok |

**train-serve mismatch の検証プロトコル**（導入の可否を決める条件）:

- 同じデータ・同じ初期値で、オンライン学習とキャッシュ学習を 300 step ずつ回す。
- 固定の eval で `τ_greedy` を比べ、**キャッシュ ≥ オンラインの 99%** なら採用する。
- KV の圧縮率は 2× → 4× → 6× の順に段階的に上げる。

**Z170 PG500（Volta、32 GB）での学習の注意点**:

- **BF16 と FP8 は使えない**（sm_70）。FP16 AMP＋動的 loss scaling にする。最初にキャッシュ内の `max|h|` が 6e4 未満であることを確認する（超える場合は残差を fp32 で保持）。
- **CUDA 13 系は Volta をサポートしない。** sm_70 を含む CUDA 12.x 系の PyTorch で環境を固定する（導入時に `torch.cuda.get_arch_list()` に `sm_70` が含まれることを確認）。FLA は不要（教師を回さないため）。FlashAttention 2 は使えないが、SDPA の mem-efficient 経路で足りる（ctx 2052 × 6 クエリ）。
- **メモリ**: FP32 master＋grad＋8-bit AdamW（bitsandbytes）で約 14 GB。凍結 lm_head/emb（FP16）が約 5 GB。activation（anchor_batch 64＋checkpointing）が 6–8 GB。**合計 25–27 GB で 32 GB に収まる。** 通常の AdamW では約 23 GB＋α で厳しい。
- **スループット**（試算）: anchor 1 個あたり約 88 GFLOP（backbone 40、lm_head の draft fwd/bwd＋教師分 38、その他）。V100 で実効 25–40 TFLOPS とすると、**1.0–1.6M anchors/h** になり、Phase 4 相当（6.1M anchors）で 4–6 h/epoch。教師 logits をキャッシュすれば教師側の lm_head（約 14%）は不要。
  - **short-list head（§C-1）を学習でも使うと、lm_head の FLOPs が 7.6 分の 1 になる**（ただし short-list 外の教師 argmax は「other」バケットにする）。
- **利点**: 3 層 vs 2 層、FFN 幅、correction の有無、γ、損失の λ などの**アブレーションを 0 CCU で並べられる**。キャッシュ化の最大の価値はここにある。

**CCU 試算**（残 818 CCU）:

| 方式 | 内容 | CCU |
|---|---|---|
| 現行オンライン | 200M tok | 約 320 |
| G4 で教師 1 回＋キャッシュ | 教師パス（59%）のみ G4 | 約 190 |
| **推奨: Z170 で Q4 特徴抽出＋Z170 学習** | G4 は JA/バルク生成のみ | **生成 60–105**（学習 0） |

### B-5. DFly2 アーキテクチャの見直し

| 候補 | 狙い | 試算効果 | 推奨 |
|---|---|---|---|
| **MTP-anchored DFly2**（slot 1 を MTP の 1 ステップ、slot 2..γ を DFly2。correction には MTP の y_1 を入れる） | τ = 1 + Σ_k Π_{j≤k} p_j なので、**slot 1 の受理率がすべての項に掛かる**。p_1 を ~0.8 → ~0.95 にすると τ は最大で約 +19%。MTP 層の計算（~0.7 ms）は backbone と並列に走らせられる | 大 | **S4 の最優先試作。** まずは学習なしでエンジンだけで試し、効果が出たら y_1 = MTP 出力の条件で微調整する |
| **parallel draft + 1 回 refine** | backbone → **一括 head（5 行）** → argmax ŷ → correction を**一括**（`e(ŷ_{k-1})`）→ 一括 head。head は 5 回 → 2 回、corr も一括、**host 同期は 1 回** | draft −4〜5 ms | 学習側も ŷ 条件にする（B-3c）。short-list と組み合わせると draft は 2.5–3.5 ms |
| **correction の prefix KV に drafted トークンを入れる**（`[h_j; e(y_j)]` から K/V を作る） | A-P3 の解消。slot k が y_1..y_{k-1} 全体を見られる | slot 3 以降の受理率が改善 | 追加コストはスロットあたり GEMV 2 本（約 21M パラメータ）で小さい |
| **3 層 → 2 層（L55/59）、FFN 17408 → 8192** | backbone が −33〜−60% | head と verify が速くなった後（S1/S2 後）は、draft の大半が backbone になる | Z170 キャッシュでアブレーションする |
| **IntraBlockCorrection の要否** | 現状は draft の 13% | — | 維持する。ただし上の 2 つの改良版にする |
| **MTP 重みでの初期化** | A-P6。slot 0 注入（`fc`、`pre_fc_norm_*`）を MTP の学習済み重みから始める | 初期 τ が上がり、学習が速くなる | safetensors か GGUF から読み込む。MTP の hidden の規約（pre-norm か post-norm か、C-P1-4）に注意 |
| **γ = 7** | verify が安くなった後（S2）の上限引き上げ | τ の上限 6 → 8 | `MAX_BLOCK_SLOTS=16`、カーネルは `B` 可変なので対応済み |

### B-6. 長文（32K〜256K）で MTP に勝てる境界

- **MTP の draft コストは ctx に比例する**。`k_mtp_dense_attn_part_f16`（`qsa27b_kernels.cuh:1343-1383`）は全位置 `0..pos` を dense に走査し、1 トークンごとに block 全体の reduction（`__syncthreads` 2 回）をする。
  - 1 反復あたり 0.5–1.0 µs と見積もると、1 ステップあたり L/8 反復。k=3 のラウンドで **32K: +6–12 ms、128K: +25–50 ms、256K: +50–100 ms**。
  - MTP 専用の KV も 4 KiB/tok 必要（32K で 128 MiB、256K で 1 GiB）。
- **DFly2 は Index Share で ctx 2052 tok/層に固定**されているので、draft コストは ctx > 2K でほぼ一定（+1–2 ms で頭打ち）。追加 KV もゼロ。
- **境界の試算**: S2 後の MTP の 1 ラウンド（約 33 ms）に +6–12 ms が乗る **16–32K 付近で DFly2 が逆転**する。ただし、DFly2 は 8K を超える相対距離を学習していない（A-P4）。**長文 10% を実長文 32K で学習**し（B-1）、ctx 8K/32K/64K での `τ_greedy` を確認することが条件になる。
- 公平のため補足すると、MTP にも層 63 の `top_blocks` を流用した疎 attention を入れれば、コスト増は抑えられる（学習なしの近似なので受理率は要検証）。

### B-7. Phase 5 推奨構成

```
データ     : JA 35% (think ON/OFF 半々) / code 25% / math 15% / en 15% / 長文32K 10%
             on-policy 生成 (temp 0.6–0.7 を 70%, greedy を 30%), JA think は Z170 の Q4_K_M で生成
教師特徴   : IKISUGI --dump-features (Q4_K_M) → 圧縮キャッシュ (§B-4)
学習       : Z170 PG500 FP16 AMP + 8bit AdamW, 全位置 anchor, 2–3 epoch
             (または G4 BF16 で同じキャッシュを読む)
初期値     : Phase 4 best (step 1300) + inj を MTP fusion 重みで上書きするかを比較
損失       : topk(128) LK + D-PACE(教師 argmax 基準) + greedy CE λ=0.2, scheduled sampling 0→0.3
LR         : 8e-5 → cosine 下限 8e-6 は継続。データ量に応じて step を延長
評価       : τ_greedy (ドメインあたり 32 系列, Q4 greedy 軌跡) + エンジン実測 6 プロンプト
規模       : 教師 150–300M tok 相当 (Phase 4 の 3–6×)
```

### B-8. テーマ B アクション表

| ID | 優先度 | 内容 | 期待効果 | コスト |
|---|---|---|---|---|
| B-1 | **P0** | greedy 指標を追加し、ベストを `τ_greedy` で選ぶ（B-3a） | 指標が実機と整合する | 0.5 h |
| B-2 | **P0** | `emb_w`/`head_w` を GGUF からデコードした重みに替える（B-2 の 2） | A-P2 が解消する | 1 h |
| B-3 | **P0** | JA `<think>` on-policy データ（Z170 Q4_K_M で 10–20M tok） | JA の τ（主因 1） | 0 CCU、1–2 日 |
| B-4 | P1 | IKISUGI `--dump-features`＋圧縮キャッシュ＋パリティ検証（B-4） | Q4 との整合＋0 CCU で反復できる | 3–5 日 |
| B-5 | P1 | greedy CE＋D-PACE を argmax 基準に＋scheduled sampling | slot 別受理率 | 0.5 日 |
| B-6 | P1 | anchors/seq 4096（オンラインを続ける場合） | 教師 1 tok あたりの信号 4× | 設定のみ |
| B-7 | P1 | バルク on-policy 生成（G4 vLLM、50–100M tok、greedy 30%） | データ量（主因 1） | 60–105 CCU |
| B-8 | P1 | MTP fusion 重みでの初期化（A-6 の確認後） | 学習の立ち上がり | 2 h |
| B-9 | P2 | アーキテクチャのアブレーション（2 層、FFN 8192、prefix に drafted token、γ=7） | draft コスト −30〜60% | Z170、0 CCU |
| B-10 | P2 | 長文 32K の実データ 10% | 32K 超での優位 | — |

---

## テーマ C：IKISUGI エンジン（sm_70）のボトルネックとバグ監査

### C-1. DFly2 ドラフト（現状 Q8 で 10.11 ms）のさらなる短縮

| 施策 | 対象 | 内容 | 試算 | 備考 |
|---|---|---|---|---|
| **short-list draft head** | `qsa27b_engine.cu:1007-1008` | 生成コーパスでの頻度上位 32K（〜64K）語の `output.weight` の行を抜き出し、連続行列として持つ（Q8_0 で 0.17 GB）。argmax は部分集合上で取り、表引きで元の id に戻す。`conversion/qwen.py` の `d2t` と同じ発想 | head **5.31 → ~0.9 ms**（約 0.2 ms/slot） | 被覆率（教師 argmax が部分集合に入る率）をドメイン別に測る。JA を含めて 97% 以上が目安。被覆外は「そのスロットで打ち切り」。MTP にもそのまま使える |
| **GPU 側 embedding＋draft ループの Graph 化** | `:998-1001,1016-1023` | `token_embd`（Q4_K で約 0.7 GB）を VRAM に常駐させ、argmax → 行 gather → デコードをデバイス上で行う。スロットごとの H2D と `cudaStreamSynchronize` をなくす。閾値とコストモデルの判定もデバイス側（または全スロット算出後に 1 回）で行う | 0.1–0.2 ms/slot と backbone の起動オーバーヘッドで、**−1〜1.5 ms** | C-P0-2（ステージング競合）も根本的に消える |
| **parallel draft + refine** | `dfly2_drafter.cuh:494-530` | B-5 の通り。head は 2 回（一括）、corr は M=5 で 1 回 | head 2 回で ~0.4 ms（short-list 併用時）、corr 1.33 → ~0.4 ms | 再学習が必要（B-3c） |
| **backbone を Tensor Core（HMMA）化** | `dfly2_drafter.cuh:423-436` | Q8_0 の M=6 は mmvq（dp4a）で INT 律速になり、実効 343 GB/s（理論の約 30%）。C-2 の HMMA verify カーネルに Q8_0 trait を足して共用する | bb **3.47 → ~1.5 ms**。FP16 の cuBLAS M=6（5.01 ms）より速い | Q4_0/Q4_K 化は Volta の mmvq では INT 律速のため 1.3× 程度。HMMA 化を先にやる |
| **Q4 化** | `dfly2_drafter.cuh:262-311` | HMMA 化の後なら、メモリ律速になるので約 2× 効く | bb ~0.8–1.0 ms | τ の劣化を要検証（JA を含めて） |

**合計の目安**: 10.11 ms → **S1 で約 5.2 ms、S1＋HMMA で約 3 ms、parallel+refine 込みで約 2.5 ms**。

### C-2. `VERIFY_T=2..6` の律速箇所と圧縮の余地

**診断**

- 増分は T1→2: +6.0、2→3: +6.2、3→4: +8.0、4→5: +7.7、5→6: +6.8 ms で、ほぼ一定。
- mmvq は `b6_rows=1` と multi-column レイアウトで**重みを 1 回しか読まない**ので、メモリトラフィックは T に依存しない。それでも線形に増えるのは、**列ごとの整数演算（Q4_K/Q5_K/Q6_K の展開＋dp4a）が支配している**ためで、実効は約 3.9 TMAC/s。
- T=1 の 25.75 ms も、重み読み出しの下限（約 16.5 GB ÷ 実効 0.9–1.1 TB/s ≒ 15–18 ms）の約 65% にとどまる。

**内訳の推定**（要 Nsight で確定）

| 部位 | 1 トークンあたりの増分（推定） | 根拠 |
|---|---:|---|
| 64 層の重み GEMV（mmvq） | **5.5–6.5 ms** | 上記の INT 律速 |
| lm_head（Q6_K、248K×5120）T 行 | 0.25–0.35 ms | 1.27 GMAC/tok、Q6_K は HMMA 非対応 |
| GDN の逐次再帰（`k_gdn_seq` で T を逐次処理） | 0.1–0.25 ms | 48 層 × 逐次ステップのレイテンシ |
| QSA 疎 attention（`k_qsa_sparse_attn_part_f16`） | 短文で約 0.05 ms、ctx > 2K で 0.3–0.6 ms | 1 トークンごとに block 全体で reduction（`:920-930`）するレイテンシ律速の設計 |
| argmax など | ほぼ 0 | 64 分割で並列 |

**圧縮の余地**: 目標は **T=6 ≤ 1.3 × T=1（≈ 33–35 ms）**。

- 根拠: FP16 HMMA で 6 tok × 27 GMAC ≈ 0.32 TFLOP → V100 のピークで約 2.6 ms。重みのデコードは T で償却されるので、メモリ律速に近づけられる。

**手順**:

1. **まず計測**（S0）。`--bench-tg 999` を次の 4 条件で取る。
   - (a) 現行
   - (b) `--hmma`
   - (c) `--fast-multi`
   - (d) `--gemm-t 1`（verify も prefill GEMM 経路に回す。パリティは要確認）
   - (e) `STRATA_SM70_TABLE=1`（sm_70 では IL mmvq がこれなしだと無効。`2830219` の指摘で、本レビューでも確認済み）
   
   コストモデルの初期値 `ema_ver_ms = {26.8, 30.8, …, 41.0}`（`qsa27b_engine.cu:371`）は HMMA を使っていた頃の値に見えるので、(b) との差を確認する。
2. **既存 `k_hmma_verify_gemm` の改良**（`qsa27b_hmma.cuh:122-201`）:
   - Volta には `cp.async` がないので、**レジスタでダブルバッファ**する（次のスーパーブロックの LDG を、現ブロックの MMA より前に発行する）。いまは load → `__syncthreads` → unpack → MMA → `__syncthreads` の直列で、DRAM レイテンシがそのまま見えている（`:149-187`）。
   - スケールのデコードを (行, サブブロック) ごとに 1 回へ移す。いまは 8 要素ごとに毎回 `d/dmin/sc` をデコードしている（`:39-52`）。
   - `wmma 16×16×16` をやめ、`mma.sync.m8n8k4`（HMMA.884 ネイティブ、N=8）にする。T ≤ 6 で 16 列中 10 列が無駄になっているのを、8 列中 2 列まで減らせる。
   - 8 warp/CTA、128 行/CTA で W のロード効率（いまは 36/64 レーン）と占有率を上げる。
   - **Q6_K と Q8_0 の trait を追加する**（lm_head と一部の ffn_down/attn_v。現状は非対応で mmvq にフォールバック `:211-213`）。
3. **QSA/DFly2/MTP の attention カーネルを warp 並列にする**。1 warp が複数トークンを担当し、q はレジスタに置き、reduction は shuffle のみにする。1 トークンごとに block 全体で `__syncthreads` 2 回、という現設計を改める。長文で 4–8× 速くなる見込み（C-P1-5 と共通）。

### C-3. Built-in MTP（Milestone 12）実装の監査

| 項目 | 判定 | 詳細 |
|---|---|---|
| RoPE 位置 | ✅ | position p の MTP は `(h_p, e(t_{p+1}))` で RoPE 位置は p（`mtp_p = pos-1+(s-1)` `qsa27b_engine.cu:1098`、prefill `:952`）。vLLM の EAGLE/MTP proposer と同じ規約 |
| chunk 境界 | ✅（ロジック）／❌（データ競合） | `n_pairs=min(nt, n-1-i)` で、チャンク末尾は次チャンクの先頭トークンと組む（`:950-953`）。ロジックは正しい。**ただし C-P0-2 の競合でチャンク 0 の MTP KV が壊れ得る** |
| verify 後の KV 同期 | ✅ | s=1 で `pos-1` を正しい hidden で書く（`:1101`）。commit 後、受理分を target hidden で書き直す（`:1191-1197`）。棄却位置は次ラウンドで上書きされ、`pos` を超える位置は読まれない |
| バックオフ時の KV 同期 | ✅（ロジック）／❌（データ競合） | `mtp_kv_only(&prev_tok, h_save, 1, prev_pos-1)`（`:1371-1373`）は意味的に正しい。直後の `decode_one` が `h_embd_pin` を上書きする競合がある（C-P0-2） |
| hidden の規約 | ⚠️ **要 A/B** | エンジンは step 1 に **pre-norm** の `d_last_h`、step ≥2 に `shared_head_norm` 前の `d_mtp_x` を入れている（`:1101`）。vLLM/SGLang の Qwen3-Next 系 MTP は、**ターゲットの最終 norm 後**の hidden を渡し、連鎖ステップでも MTP の `norm` 後の hidden を使う。`hnorm(RMSNorm(x)⊙w_f)` と `hnorm(x)` は `w_f` が非一様なので異なる。**受理率 95% でも上振れの余地がある**（C-P1-4） |
| 長文コスト | ❌ | dense attention が O(L)（B-6）。MTP 用の KV も ctx 比例 |
| CUDA Graph | 未対応 | 1 スロットあたり約 25 起動＋H2D 2 回＋DtoH 2 回＋同期。GPU 側 embedding（C-1）を入れれば、スロット単位で Graph 化できる（`d_pos` はデバイス読み出しで対応済み） |
| VRAM | ✅ | +0.33 GiB（重み）＋ KV 4 KiB/tok |

### C-4. エンジンの新規バグ・リスク一覧

#### C-P0-1: decode/verify 経路の Indexer ブロックキー pooling が参照実装と不一致

- **箇所**: `IKISUGI/engine/src/qsa27b/qsa27b_kernels.cuh:706,709,714`（`k_qsa_v2_k_pool_dyn`）。`qsa27b_engine.cu:723-728` から T ≤ 8（decode・verify・短い最終 prefill チャンク）のときに使われる。
- **内容**:
  1. `buf = v·inv·(1.0f + k_norm_w)`。**GGUF の `indexer.k_norm.weight` は変換時に `+1` 済み**（`Qwen3.8-27B-QSA-llama.cpp/conversion/qwen.py:905-906`）なので、実効的には `(2+w)` になり、ほぼ 2 倍にスケールされる。prefill 経路（`k_qsa_v2_k_pool` `:741`）は `k_norm_w` をそのまま使っていて正しい。
  2. RoPE 位置が `b*4+3`。参照実装は**ブロック先頭の `b*4`**（`qsa-indexer-forge/qsa/modeling_qsa.py:84-86`、`qsa/indexer.py:126-132`、llama.cpp の `qwen35.cpp:818,878-879`）。prefill 経路（`:747`）は `p0=b*4` で正しい。
  3. `__sincosf` を使っている（大きな角度で精度が落ちる）。
- **影響**: 生成中にできたブロックの pooled key だけが約 2 倍で、3 位置ずれる。ReLU の和スコアが膨らむので、**ctx > 2048 で top-512 が生成済みブロックに偏り、プロンプト側のブロックが押し出される。** ターゲットの長文品質（リコール）が落ち、DFly2 の Index Share の分布も学習時からずれる。今回のベンチ（ctx < 2048 は trivial top-k 経路で pooled key を使わない）には影響しない。
- **修正**:
  ```cuda
  buf[tid] = v * inv * k_norm_w[tid];          // GGUF は +1 焼き込み済み
  const int rope_pos = b * kQsaBlock;          // 参照実装: ブロック先頭位置
  ... sincosf(ang, &s, &c);                    // prefill 経路と同じ精度
  ```
  検証として、ctx 4K/8K のプロンプトで、`k_qsa_v2_k_pool`（prefill）と dyn 経路（1 トークンずつ decode で再構築）の pooled key が bit 単位で近いことを確認する。qsa-bench-240 の長文リコールも回す。

#### C-P0-2: ピン留めステージング `h_embd_pin` の書き込み競合

- **箇所**: `qsa27b_engine.cu:859-860`（forward_tokens）、`:927-928`（mtp_kv_only）、`:1096-1097`、`:984-985,998-999`、`:1371-1373`、`:946-953`。
- **内容**: ピン留めメモリからの `cudaMemcpyAsync` は、**ストリーム上でコピーが実行される時点で**ホストのバッファを読む。次の 3 パターンで、ホストが実行前にバッファを上書きし得る。
  1. **MTP の prefill（2 チャンク以上）**: チャンク 0 の `mtp_kv_only` の H2D は、チャンク 0 の 64 層（約 1 s）の後ろに並ぶ。その間にチャンク 1 の `dequant_embd` がバッファを上書きするので、**チャンク 0 の MTP KV が次チャンクのトークン埋め込みで作られる**。
  2. **prefill が 3 チャンク以上**（MTP なしでも）: ホストが GPU より 2 チャンク先行すると、**ターゲット自身の入力埋め込みが壊れる**。起動キューが満杯になると押し戻しがかかるので、実際には隠れていることが多い。保証はない。
  3. **MTP の decode**: `mtp_kv_only` の H2D の直後に、次ラウンドやバックオフの `dequant_embd` が行 0 を上書きする。数 µs の窓で非決定的に MTP KV が汚れる。
- **修正**（どちらか）:
  - (a) H2D の後に `cudaEventRecord(ev_h2d)` を打ち、書き込み前に `cudaEventSynchronize(ev_h2d)` する。2 面ダブルバッファにすれば性能影響はほぼない。
  - (b) **推奨**: `token_embd` を VRAM に常駐させ、デバイス側で gather する（C-1 と同時に解決）。

#### その他

| ID | 優先度 | 箇所 | 内容 | 対策 |
|---|---|---|---|---|
| C-P1-1 | P1 | `qsa27b_engine.cu:864-866,738-749` | **ctx > 2048 で CUDA Graph が無効**になる（trivial と本物の top-k の分岐をホスト側の `p0` で決めているため）。1 forward あたり約 1,300 起動に戻り、数 ms の悪化になる見込み（**全方式共通、長い会話で効く**） | `k_qsa_v2_select_topk` は `n_completed ≤ top_k` の trivial 分岐を内蔵済みなので、**常に本物の経路を `grid=rows8(max_blks)` で起動する**（score は `b ≥ n_completed` で早期 return 済み `:789-792`）。これで Graph が使える。短文では indexer の q 射影と score の分だけ約 0.2 ms の無駄計算が増えるので、気になるならカーネル側で `d_pos` を見て trivial 分岐する |
| C-P1-2 | P1 | `qsa27b_engine.cu:369-371` | `ema_ver_ms` の初期値が実測より楽観的（T=5/6 で 38.2/41.0、実測 53.6/60.4）。EMA は使った T しか更新しないので、**th=0 で長いドラフトを過大評価**する | 起動時に `VERIFY_T=1..6` を各 2 回測って初期化する（約 1 s） |
| C-P1-3 | P1 | `:1030-1041,1155-1166` | コストモデルが算出済み（sunk）の slot s のコストを `cost_cur` に入れておらず、早めに打ち切る側に偏る。`d_p`（ドラフターの最大確率）は greedy 受理確率として校正されていない（JA で過小） | **全スロットを算出してから** `argmax_T E[τ_T]/(C_draft+V(T))` で T を決める（short-list で全スロット算出が安くなる前提）。`p̂` は slot×`d_p` ビンごとの受理率から online で校正する（Beta(1,1) 平滑） |
| C-P1-4 | P1 | `:1101,1131` | MTP に入れる hidden の規約（pre-norm か post-norm か） | A/B 試験: step 1 に `out_norm(d_last_h)`、step ≥2 に `shared_head_norm(d_mtp_x)`。JA と Code で τ を比べる |
| C-P1-5 | P1 | `qsa27b_kernels.cuh:920-930,1073-1083,1364-1375` | attention カーネルが 1 トークンごとに block 全体の reduction をする設計（レイテンシ律速） | warp 並列化（C-2 の 3） |
| C-P1-6 | P1 | `qsa27b_engine.cu:1446-1455,1389-1398` | 指数バックオフは最大 256 トークン。プローブがないので、内容が変わっても（`</think>` 後のコードなど）spec に戻れない | 上限を 32 にし、16 トークンごとに 1 ラウンドだけプローブする。`</think>` や ``` で状態をリセットする |
| C-P2-1 | P2 | `run()` | `prompt+n_gen+γ` が `ctx` を超えたときのチェックがない。`k_attn_prep` は `pos<ctx` で書き込まないが、attention は `≤pos` を読むので範囲外参照になる | `pos + kMaxVerify + 1 ≤ ctx` で打ち切る |
| C-P2-2 | P2 | `dfly2_drafter.cuh:486-487` | A-P5（Q8 で `k_pre/v_pre` の入力が生の残差） | `h_blk` の 32 要素ブロック内の最大/中央値の比を記録する。大きければその 2 GEMM だけ FP16 で計算する |
| C-P2-3 | P2 | `qsa27b_kernels.cuh:870-883` | top-k の同点（ReLU で 0 が多い）を atomic の順序で埋めるので、長文で非決定的になる | 同点はインデックス順で決定的に埋める（再現性テスト用） |
| C-P2-4 | P2 | `qsa27b_engine.cu:883-893` | ページング可能なホストメモリへの DtoH（`ver_n_sel`、`snap_n_sel`）が暗黙の同期になる | ピン留めバッファとイベントにする（GPU 側 embedding 化の後で効く） |

### C-5. テーマ C 優先度付きアクション表

| 順 | ID | 優先度 | 内容 | 期待効果（試算） | 工数 |
|---|---|---|---|---|---|
| 1 | C-P0-1 | **P0** | Indexer の dyn pooling を修正（`+1` 二重適用・RoPE 位置） | 長文の正しさ（ターゲットと Index Share） | 1 h＋検証 |
| 2 | C-P0-2 | **P0** | `h_embd_pin` の競合を修正（イベント待ち、または GPU 側 embedding） | MTP KV と長い prefill の正しさ | 2 h |
| 3 | S0 | **P0** | `VERIFY_T` を `--hmma`/`--fast-multi`/`--gemm-t` で再計測し、Nsight で T=1 と T=6 を比較 | C-2 の方針が確定する | 0.5 日 |
| 4 | C-1a | P1 | short-list head（DFly2 と MTP で共用） | DFly2 −4.4 ms、MTP −3.5 ms/ラウンド | 2–3 日 |
| 5 | C-P1-2/3 | P1 | `ema_ver_ms` を実測で初期化、全スロット算出後に T を選ぶ、`p̂` を online 校正 | JA の提出本数が増え、plain への退化を防ぐ | 1 日 |
| 6 | C-P1-6 | P1 | バックオフ上限 32＋プローブ | JA で plain 固定を回避 | 2 h |
| 7 | C-1b | P1 | GPU 側 embedding＋draft の Graph 化 | −1〜1.5 ms/ラウンド | 2–3 日 |
| 8 | C-2 | P1 | HMMA verify v2（パイプライン化、Q6_K/Q8_0、m8n8k4） | **T=6: 60 → 33–35 ms**（全方式、最大のレバー） | 1–2 週 |
| 9 | C-P1-1 | P1 | ctx > 2048 でも Graph を使えるようにする | 長い会話で数 ms/forward | 1 日 |
| 10 | C-P1-4 | P1 | MTP の hidden 規約を A/B | MTP の受理率が上振れし得る | 2 h |
| 11 | S4-a | P1 | **MTP-anchored DFly2** の試作（slot 1 = MTP） | τ 最大 +19%（slot 1 律速の解消） | 2–3 日 |
| 12 | C-1c | P2 | backbone の HMMA Q8 化、Q4 化 | bb 3.47 → 1.0–1.5 ms | C-2 と共通 |
| 13 | C-P1-5 | P2 | attention カーネルの warp 並列化 | 長文の draft/verify/MTP で 4–8× | 3–5 日 |
| 14 | C-P2-* | P2 | 範囲チェック、Q8 外れ値の監視、top-k の決定性、DtoH のピン留め | 堅牢性 | 各 1–2 h |

---

## 付録 A：試算の前提と計算

- **式**: `tok/s = τ / (t_draft + V(T̄) + t_commit)`。T̄ = 1 + 平均提出本数。
- **現行の V(T)**（実測）: {25.75, 31.76, 37.95, 45.96, 53.63, 60.40} ms
- **HMMA v2 の目標** `V'(T) = 25.75 + 1.4·(T−1)`: {25.75, 27.15, 28.55, 29.95, 31.35, 32.75} ms
- **short-list head**: 0.2 ms/slot（Q8_0 で 32K 行 ≈ 0.17 GB）
- **GPU 側 embedding**: corr 1.33 → 0.96 ms（同期の削減）

| シナリオ（Code BinSearch） | DFly2 | MTP k=3 |
|---|---|---|
| 現状 | 57.1（τ 3.20、55.58 ms） | 69.2（τ 3.686、52.43 ms） |
| S1（short-list ＋ 同期削減） | 3.47+0.96+0.74+45.31+0.16 = 50.6 ms → **~63** | 2.08+0.6+45.36+0.56 = 48.6 ms → **~76** |
| S1+S2（th=0.3） | 5.17+29.6+0.16 = 34.9 ms → **~92** | 2.68+29.7+0.56 = 32.9 ms → **~112** |
| S1+S2（DFly2 th=0、τ 3.909、T̄=5.5） | 5.8+32.05+0.16 = 38.0 ms → **~103** | — |
| S1+S2+S3（τ 4.5 / 4.8、T=6 固定） | 38 ms → **~118 / ~126** | MTP k=5（τ 4.2 と仮定）37.2 ms → ~113 |
| +S4（parallel+refine＋bb HMMA で draft 2.5 ms） | 35.4 ms → **~127 / ~136** | — |

JA は固有 τ が未計測（A-1）なので、ここでは試算しない。S0 の計測後に同じ式で更新すること。

## 付録 B：次回レビューに欲しいデータ

1. JA 3 プロンプトの `--draft-thresh 0 --no-adaptive-spec --profile` 結果（DFly2 と MTP）と slot 別受理率
2. `VERIFY_T=1..6` の 5 条件（現行、`--hmma`、`--fast-multi`、`--gemm-t 1`、`STRATA_SM70_TABLE=1`）と、T=1/T=6 の Nsight Systems カーネル別内訳
3. BF16 / FP8 / Q4_K_M の top-1 一致率（ドメイン別）
4. 修正後 C-P0-1 での ctx 8K/32K のリコール（qsa-bench-240）、および DFly2 と MTP の τ と tok/s
5. Phase 5 キャッシュ学習のパリティ（オンライン vs キャッシュの `τ_greedy`、300 step）
