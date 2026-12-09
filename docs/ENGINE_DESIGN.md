# 推論エンジン統合設計（llama.cpp QSA 先行 → Strata 将来統合）

> **アーカイブ注記（旧設計メモ）:** 本文書は Phase 1 時点の初期エンジン設計メモ（3 層 `[51, 55, 59]`、`gamma=5`、テンソル接頭辞 `dfly2.blk.{i}.*`、専用 fork 前提）であり、最終公開版の仕様とは異なります。最終 Phase 6c（`5 層 [47, 51, 55, 59, 63]`、`gamma=6`、`48,128` 語 `d2t` ショートリスト、`dfly2.*` KV メタデータ＋接頭辞なし `blk.{i}.*` GGUF テンソル）および本家 `llama.cpp` 向けサイドカーパッチ群 **`0001`–`0027`**（[`kuraneko1/llama.cpp-qsa-sidecar`](https://github.com/kuraneko1/llama.cpp-qsa-sidecar)、配布 GGUF: [`higa2515/Qwen3.8-27B-QSA-DFly2-GGUF`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2-GGUF)）の現行仕様・実測結果については、[`ARCHITECTURE.md`](ARCHITECTURE.md) および [`EVALUATION.md`](EVALUATION.md) を参照してください。

本ドキュメントでは、`kuraneko1/Qwen3.8-27B-QSA-llama.cpp` へ DFly2 を最小依存で組み込む設計と、将来の **Strata** 統合を見据えた共通フォーマット・境界設計を定義する。

---

## 1. 既存 `Qwen3.8-27B-QSA-llama.cpp` の活用ポイント

既存実装（`src/models/qwen35.cpp` および `ggml/src/ggml-cuda/qsa-attn.cu`）には、DFly2 に必要な構成要素がすでにほぼ揃っている：

1. **ブロック選択ノード**: `build_qsa_blk_select(hybrid, block_input, cur, inp_pos, sections, il)` が `top_blocks`（`int32` ブロック ID テンソル）を生成する。
2. **ブロック疎アテンションカーネル**: `build_attn_qsa_blk(inp, block_input, Qcur, Kcur, Vcur, top_blocks, kq_scale, il)` が `FLASH_ATTN_EXT` ノードの `src[5]` に `top_blocks` を載せ、`ggml_cuda_qsa_attn`（CUDA sm70 対応済み）でブロック疎アテンションを実行する。
3. **最終層隠れ状態の保持**: 既存の MTP パスがすでにターゲット最終層の隠れ状態を取り出す導線を持っている。

---

## 2. llama.cpp への最小変更設計

### 2.1 コンテキスト状態への追加（`llama_memory_hybrid_idx_context`）
ターゲットの検証パス（または Prefill の最終トークン）実行時、ペアリング対象の 3 層 $L \in \{L_0, L_1, L_2\}$（例: `[51, 55, 59]`）について、最後の確定トークン（row $A-1$）の `top_blocks`（長さ 512 の `int32` 配列）をデバイスバッファにコピーして保持する。

- 必要追加 VRAM: `3 layers × 512 blocks × 4 bytes = 6 KiB`（実質ゼロ）。
- ターゲット KV キャッシュ (`k_l[L_i]`, `v_l[L_i]`) は一切複製せず、ポインタ参照のみ行う。

### 2.2 DFly2 ドラフターグラフ（`build_dfly2_draft`）
1 回のドラフトステップ（入力トークン数 $B = 1 + \gamma$、デフォルト $B=6$）の計算グラフ：

1. **入力構築**:
   - スロット 0（Anchor）: `emb(y_A)` + ゼロ初期化ゲート付き `W_inj([norm(emb(y_A)), norm(h_last)])`
   - スロット $1..\gamma$（Mask）: 学習済み `dfly2.mask_emb`（または単一マスク埋め込み + 位置/スロット埋め込み）
2. **各ドラフト層 $i = 0, 1, 2$**:
   - `Q_blk`, `K_blk`, `V_blk` を $B$ トークン分のみ計算し、`q_norm` / `k_norm` / partial RoPE（位置 $A, A+1, \dots, A+\gamma$）を適用。
   - **コンテキスト＋ブロック結合アテンション**:
     - コンテキスト側: `k_l[L_i]`, `v_l[L_i]` に対して `saved_top_blocks[i]` を `src[5]` として参照（既存 `ggml_cuda_qsa_attn` を拡張し、末尾の $B$ スロット分の `K_blk, V_blk` を同時に attend する 2-part FlashAttention / online softmax 結合を行う）。
     - ※ 最も実装がシンプルな初期版（Step 3a）では、コンテキスト側を `ggml_cuda_qsa_attn`（LSE 出力付き）で計算し、ブロック内 $B \times B$ アテンションを別計算して **Log-Sum-Exp (LSE) マージ** する構成にすると、既存 `qsa-attn.cu` への変更が最小で済む。
   - `attn_output_gate` + `o_proj` → Residual → Dense SwiGLU FFN → Residual。
3. **Intra-block Correction（スロット $k=1..\gamma$ 逐次）**:
   - $B$ は 6 程度と極小なので、$k=1..\gamma$ のループは軽量。
   - 初期版は SwiGLU 補正のみでも動作確認可能とし、続けて Context Attention（最終ペア層の `saved_top_blocks` + `k_l/v_l` 参照）＋ Prefix Attention を追加。
4. **Logits & Sampling**:
   - ターゲット共有の `output_norm` + `output`（LM Head）で $\gamma$ 個のドラフトトークンを生成。

### 2.3 検証ループ（Verification Loop）
- 既存の MTP 検証ループを汎用化し、`n_draft = γ`（例: 5）トークンを 1 回のターゲット `llama_decode` で一括検証する。
- 受理長 $a \in \{0, \dots, \gamma\}$ が確定したら：
  - KV キャッシュと GDN 再帰状態を $a + 1$ トークン分（受理トークン + ボーナストークン）の位置へロールバック／確定。
  - 確定した最後尾トークン（新しい row $A-1$）に対応する `top_blocks` と `h_last` を次ラウンドの DFly2 入力としてスナップショット保存。

---

## 3. 共通 GGUF 仕様（llama.cpp / Strata 共通）

将来の Strata 統合時にモデルファイルを再変換せずに済むよう、GGUF メタデータとテンソル名を最初から固定する。ドラフターは **単体 GGUF（サイドカー方式）** または **ターゲット GGUF への結合方式** の両方をサポートできる命名にする。

### 3.1 GGUF メタデータキー
```text
dfly2.architecture          = "qwen35_qsa_gqa"
dfly2.num_layers            = 3                   # uint32
dfly2.paired_layers         = [51, 55, 59]        # uint32 array (target QSA layer indices)
dfly2.draft_length          = 5                   # uint32 (gamma)
dfly2.has_context_corr      = true                # bool (Intra-block context attn)
dfly2.intermediate_size     = 17408               # uint32
dfly2.use_target_lm_head    = true                # bool
```

### 3.2 テンソル命名規約
```text
dfly2.mask_emb.weight                         # [hidden_size] or [gamma, hidden_size]
dfly2.inj.norm_emb.weight                     # [hidden_size]
dfly2.inj.norm_hid.weight                     # [hidden_size]
dfly2.inj.proj.weight                         # [hidden_size, 2 * hidden_size]
dfly2.inj.gate                                # [1] or [hidden_size] (zero-init)

# i = 0 .. num_layers - 1
dfly2.blk.{i}.attn_norm.weight
dfly2.blk.{i}.attn_q.weight                   # (with gate if attn_output_gate=true)
dfly2.blk.{i}.attn_k.weight
dfly2.blk.{i}.attn_v.weight
dfly2.blk.{i}.attn_output.weight
dfly2.blk.{i}.attn_q_norm.weight
dfly2.blk.{i}.attn_k_norm.weight
dfly2.blk.{i}.ffn_norm.weight
dfly2.blk.{i}.ffn_gate.weight
dfly2.blk.{i}.ffn_up.weight
dfly2.blk.{i}.ffn_down.weight

# Intra-block correction
dfly2.corr.norm_h.weight
dfly2.corr.norm_e.weight
dfly2.corr.swiglu_gate.weight
dfly2.corr.swiglu_up.weight
dfly2.corr.swiglu_down.weight
dfly2.corr.q_proj.weight                      # (if has_context_corr)
dfly2.corr.gate_proj.weight                   # (if has_context_corr)
dfly2.corr.o_proj.weight                      # (if has_context_corr)
```

---

## 4. Strata 将来統合に向けた抽象境界

Strata 側への移植をスムーズにするため、ドラフター実行ロジックはエンジン固有のメモリ構造に直接依存せず、以下の 4 つの読み取り専用ビューだけを受け取る設計にする：

```cpp
struct dfly2_target_view {
    // 各ドラフト層 i に対応するターゲット QSA 層の KV キャッシュ参照
    const void * k_cache[MAX_DFLY2_LAYERS];
    const void * v_cache[MAX_DFLY2_LAYERS];
    // row A-1 で確定した Top-512 ブロック ID (int32[n_top_blocks])
    const int32_t * top_blocks[MAX_DFLY2_LAYERS];
    int32_t n_top_blocks;
    // ターゲット最終層 (Layer 63) の隠れ状態 [hidden_size]
    const void * last_hidden;
    // アンカー位置 A
    int32_t anchor_pos;
};
```

このビュー構造を保つことで、`llama.cpp`（GGML グラフ）と `Strata`（独自 CUDA/カーネル実行系）の間で、重みフォーマット・数式・検証テストベクタをそのまま共有できる。
