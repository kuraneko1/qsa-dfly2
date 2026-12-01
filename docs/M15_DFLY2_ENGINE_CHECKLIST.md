# Milestone 15: DFly2 エンジン最適化 実測チェックリスト（Z170 GPU1）

作成日時: 2026-12-01 09:34 JST  
対象バイナリ: `~/Strata-dfly2/engine/build-sm70/strata-qsa27b`（ビルド済み）  
対象ショートリスト: `/mnt/data2/qsa27b/draft_vocab_48k.txt`（48,128 語彙: spec=513, ja=16,000, en_code=31,615）

## 1. 実装・ビルド済み項目（実測待ち）
- `--dfly2-q4`: DFly2 バックボーン＋補正層のオンロード Q4_0 量子化（`1.39 GiB → ~0.74 GiB`、`small_mmvq<Q40Block, 4>` → `launch_multi` 経由）
- `--draft-vocab-file /mnt/data2/qsa27b/draft_vocab_48k.txt`: 248,320 語彙 `lm_head`（1.04 GB Q6_K）から 48,128 語彙の Q4_0 `draft_head`（132 MiB）をオンロード構築し、DFly2 / MTP のドラフト時のみ使用（verify は完全 248K 語彙で 100% 無劣化）
- 48K GPU 埋め込みギャザー（Q8_0, ~250 MiB, `k_gather_embd_q8_0`）: スロット別ピン留めオフセット `h_embd_pin + t * N` で Data Race 対策済み
- `refine_slot` / `refine_slot_mla` の `corr_z` 量子化キャッシュミス修正（`q_proj` を `swiglu_down` の直前へ移動）＋ `forward_backbone_mla` の `reuse_in` 修正

## 2. GPU1 空き次第に実行するベンチマーク比較（`CUDA_VISIBLE_DEVICES=1` 厳守）
比較対象（Code BinSearch 128t / Math `<think>` 96t / JA Culture `<think>` 128t）:
1. `DFly2 Q8_0`（従来 M14 ベースライン: Code `61.33 tok/s`, `bb=3.41 / corr=1.19 / head=4.78 / ver=38.55 ms`）
2. `DFly2 Q4_0 + --draft-vocab-file 48k`（`--draft-thresh 0.30` / `0.35` / `0.0`）
3. `MTP k=3`（従来 M14: Code `74.92` / JA `62.02 tok/s`）vs `MTP k=3 + --draft-vocab-file 48k`

### 実測時の確認ポイント
- **出力トークン完全一致（Exact Match）**: 248K フル語彙版と SHA256 が 100% 一致すること
- **内訳プロファイル（`--profile`）**: `bb` / `corr` / `head` / `ver` の各 ms と `mean_tau`
- **`draft_thresh` バイアス確認**: 48K 上の `softmax` 分母で `d_p` が高めに出て過剰ドラフトしないか（`0.30` vs `0.35` で速度・`mean_tau` を比較）
- **Q4_0 による受理長劣化の有無**: `DFly2 Q8_0` と `DFly2 Q4_0` で `mean_tau` に有意な低下がないか

## 3. 実測後にプロファイルを見て判断する追加最適化
1. **DFly2 バックボーン＋補正層の CUDA Graph 化（推定 `-1.0 ms/round`）**: 現状 1 ラウンド 120〜150 回の生カーネル起動を削減
2. **スロット間の `cudaStreamSynchronize` 削減（最大 5 回 → 1 回/round）**: 固定 `k` パスまたは GPU 側しきい値判定でスロット間同期を撤廃
3. **バックボーン `B=6` のカーネル最適化**: `Q4_0`（素 `launch_multi`）と `Q4_K`（`mmvq_il` 対応）または FP16 TensorCore（`B=6`）の速度差を確認
4. **Verify 側 `lm_head(T=6)` の確認**: `native_mmvq_il` vs `--hmma`（cuBLAS TensorCore）の比較

## 4. Z170 GPU1 実測結果（2026-12-01 09:45 JST, Code 128t, `--ctx 8192`）
全構成 **SHA256 `d54bd0badea41c09` で 100% ビット完全一致（Lossless）**。

| 構成 | 本番速度 | `backbone` | `corr` | `draft_head` | ドラフト計 | `verify` | 重み | `mean_tau` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| M14: DFly2 Q8_0（従来） | `52.98 tok/s` | `3.29 ms` | `0.97 ms` | `3.92 ms` | `8.18 ms` | `34.08 ms` | `1.39 GiB` | `2.383` |
| **M15: DFly2 Q4_0 + 48K + CUDA Graph（最速）** | **`58.08 tok/s`** (`+9.6%`) | **`2.80 ms`** | **`0.74 ms`** | **`0.59 ms`** | **`4.13 ms`** | `34.32 ms` | **`0.74 GiB`** | **`2.435`** |
| M15: DFly2 Q4_K (`mmvq_il`) + 48K + Graph | `57.74 tok/s` | `2.89 ms` | `0.78 ms` | `0.59 ms` | `4.26 ms` | `34.32 ms` | `0.74 GiB` | `2.435` |
| M15: MTP `k=3` + 48K `draft_head` | `65.64 tok/s` (`+6.9%`) | — | — | — | — | — | `0.33 GiB` | `2.844` |

### 確定判断
- ドラフトコストは **`8.18 ms → 4.13 ms`（半減）**、VRAM も **`1.39 → 0.74 GiB`（半減）**。1 ラウンドの 88.9% が Verify 本体（`34.32 ms`）となり、エンジン側の足枷は物理床まで外し切った。
- Verify 本体の `forward_tokens` は元の厳密 `dequant_embd` を維持（GPU Q8_0 埋め込みはドラフト専用）することで全パターン 100% ビット一致を担保。
- `--hmma` は `verify=302 ms` で不採用確認済み。
