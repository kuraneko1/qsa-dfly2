# Architecture: GQA DFly2 Drafter for Qwen3.8-27B QSA (Phase 6c / Step 3100)

本設計書は、公開チェックポイント [`higa2515/Qwen3.8-27B-QSA-DFly2`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2)（`config.json`）および `src/qsa_dfly2/model.py` の **Phase 6c（5 層, $\gamma=6$）実装**と一致させたアーキテクチャ仕様です。

## 1. ターゲットモデルとの対応

- **Target:** `Qwen3.8-27B-QSA`（64 層 = 48 Gated DeltaNet + 16 QSA Full-Attention: `3, 7, ..., 63` + 内蔵 MTP 1 層 `blk.64`）
- **Paired Target QSA Layers (5 層):** `paired_layers = [47, 51, 55, 59, 63]`
- **Core Dimensions:** `hidden_size = 5120`, `intermediate_size = 17408`, `num_attention_heads = 24`, `num_key_value_heads = 4`（GQA 6:1）, `head_dim = 256`, `rope_dim = 64`（partial NEOX RoPE）, `attn_output_gate = true`, `rms_norm_eps = 1e-6`
- **総パラメータ数:** **`2,149,947,777`（約 2.15B、`best.safetensors` = `4,299,903,770` bytes BF16）**
  - 独自 `embed_tokens` および `lm_head` は持たず、ターゲットの埋め込み・最終 RMSNorm・LM head（推論時は 48k 縮小語彙 `draft_vocab_48k_v2.txt`）を共有します。

## 2. ブロック並列ドラフト構造（$\gamma = 6$, ブロック長 $L_{\text{blk}} = 7$）

1. **Gated Anchor Fusion (`mtp_fusion_mode = "broadcast"`):**
   - アンカー位置のトークン埋め込み $\mathbf{e}_0$ とターゲット最終隠れ状態 $\mathbf{h}_{\text{prev}}$ を RMSNorm 後に結合・射影（`inj_proj`: $2d \to d$）し、`inj_gate`（初期値 `0.25`）でアンカーへ加算、さらに `inj_mask_gate`（初期値 `0.25`）で全 $\gamma=6$ 個の `mask_emb` スロットへブロードキャスト加算します。
2. **5 層 DFly2 バックボーン（KV Share + Index Share, `causal_attn = true`）:**
   - 各層 $l \in \{0..4\}$ が対応ターゲット層 `paired_layers[l]` のキャッシュ済み K/V と QSA 選択セル（最大 `512` ブロック + 現在ブロック = `2,052` トークン）を直接参照します（Draft KV キャッシュ `0 MiB`・Draft Prefill `0 ms`）。
   - 各層の Attention は Qwen3.8 準拠の sigmoid output gate（`q_proj`: $5120 \to 12288$）と SwiGLU FFN（`17408`）を持ちます。
3. **`IntraBlockCorrection` (`context_corr_layer_idx = 4`):**
   - スロット $k \in \{1..6\}$ を逐次ロールアウトし、直前トークン埋め込み $\mathbf{e}_{k-1}$ とバックボーン出力 $\mathbf{h}_k$ を結合（`2d = 10240`）して以下を適用します：
     - **SwiGLU 補正 (`CorrSwiGLU`):** `2d (10240) -> d (5120) -> d (5120)`
     - **Context Cross-Attention + Block Prefix Attention:** 層 4（`tgt 63`）のコンテキスト KV と、ブロック内プレフィックス `0..k`（inclusive）へ注意を向け、per-head ゲート $\mathbf{g}_{h,k} = \tanh((W_{\text{bg}}\mathbf{z}_k)_h + b_{\text{bg}}[h,k])$（`block_gate_bias_init = 0.25`）で合成後、`o_proj`（0 初期化）で残差加算。
4. **Confidence Head (`AcceptRatePredictor`, L2-norm + conditional):**
   - `enable_confidence_head = true`, `confidence_detach = true`, `confidence_semantics = "conditional"`。補正後隠れ状態を L2 正規化して線形射影し、スロット受理確率を予測します。

## 3. 学習損失・最適化（Phase 6c 実装準拠）

実学習（`src/qsa_dfly2/fast_ops.py` + `scripts/train_dfly2_online.py`）では以下を合算します：
- **Hybrid LK Loss (`loss_mode = "exact"`):** ターゲット全 248k 語彙分布 $p_k$ とドラフタ分布 $q_k$ に対し $\lambda_k\,\mathrm{KL}(p_k \| q_k) + (1-\lambda_k)\,\mathrm{TV}(p_k, q_k)$（$\lambda_k = \exp(-3\cdot\mathrm{sg}(\mathrm{overlap}_k))$）
- **D-PACE (`dpace_target = "overlap"`) + E2E TV (`e2e_tv_weight = 1.0`):** プレフィックス生存積 $1 - \frac{1}{\gamma}\sum_{k=1}^{\gamma}\prod_{j=1}^{k}\mathrm{overlap}_j$
- **AR Masked Confidence BCE (`confidence_head_weight = 1.0`, `ar_conf_rollout = true`):** 自己回帰ロールアウト上の greedy argmax 一致ラベルに対する条件付き BCE
- **最適化:** `Muon`（`fp32_master`, `lr=5e-4`, WSD スケジュール `warmup=80`, `decay=700`, `min_ratio=0.1`）
