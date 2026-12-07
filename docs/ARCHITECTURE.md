# Architecture: GQA DFly2 Drafter for Qwen3.8-27B QSA (Phase 6c / Step 3100)

本設計書は、DFly2 原論文（[arXiv:2611.34776](https://arxiv.org/abs/2611.34776)）を Qwen Sparse Attention（QSA, [arXiv:2608.30320](https://arxiv.org/abs/2608.30320)）へ適応した公開チェックポイント [`higa2515/Qwen3.8-27B-QSA-DFly2`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2)（`config.json`）および `src/qsa_dfly2/model.py` の **Phase 6c（5 層, $\gamma=6$）実装**と一致させたアーキテクチャ仕様です。

## 1. ターゲットモデルとの対応

- **Target:** [`higa2515/Qwen3.8-27B-QSA-BF16`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-BF16)（ベース [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B): 64 層 = 48 Gated DeltaNet + 16 QSA Full-Attention `3, 7, ..., 63` + 内蔵 MTP 1 層 `blk.64`）
- **Paired Target QSA Layers (5 層):** `paired_layers = [47, 51, 55, 59, 63]`
- **Core Dimensions:** `hidden_size = 5120`, `intermediate_size = 17408`, `num_attention_heads = 24`, `num_key_value_heads = 4`（GQA 6:1）, `head_dim = 256`, `rope_dim = 64`（partial NEOX RoPE）, `attn_output_gate = true`, `rms_norm_eps = 1e-6`
- **総パラメータ数:** **`2,149,947,777`（約 2.15B、`best.safetensors` = `4,299,903,770` bytes BF16）**
  - 独自 `embed_tokens` および `lm_head` は持たず、ターゲットの埋め込み・最終 `ZeroCenteredRMSNorm`・LM head（推論時は 48,128 語縮小語彙 `configs/draft_vocab/draft_vocab_48k_v2.txt`）を共有します。

## 2. ブロック並列ドラフト構造（$\gamma = 6$, ブロック長 $L_{\text{blk}} = 7$）

1. **Gated Anchor Fusion (`mtp_fusion_mode = "broadcast"`):**
   - アンカー位置のトークン埋め込み $\mathbf{e}_0$ とターゲット最終隠れ状態 $\mathbf{h}_{\text{prev}}$ にそれぞれ `ZeroCenteredRMSNorm`（$1+w$）を適用した $[\mathrm{inj\_norm\_emb}(\mathbf{e}_0);\,\mathrm{inj\_norm\_hid}(\mathbf{h}_{\text{prev}})]$ を結合・射影（`inj_proj`: $2d \to d$）し、`inj_gate`（初期値 `0.25`）でアンカーへ加算、さらに `inj_mask_gate`（初期値 `0.25`）で全 $\gamma=6$ 個の `mask_emb` スロットへブロードキャスト加算します。
2. **5 層 DFly2 バックボーン（KV Share + Index Share, `causal_attn = true`）:**
   - 各層 $l \in \{0..4\}$ が対応ターゲット層 `paired_layers[l]` のキャッシュ済み K/V と QSA 選択セル（最大 `512` ブロック + 現在ブロック = `2,052` トークン）を直接参照します（Draft KV キャッシュ `0 MiB`・Draft Prefill `0 ms`）。
   - 各層の Attention は Qwen3.8 準拠の sigmoid output gate（`q_proj`: $5120 \to 12288$）と SwiGLU FFN（`17408`）を持ちます。
3. **`IntraBlockCorrection` (`context_corr_layer_idx = 4`):**
   - スロット $k \in \{1..6\}$ を逐次ロールアウトし、結合前に個別の `ZeroCenteredRMSNorm`（`norm_h`, `norm_e`）を適用したうえで **$\mathbf{z}_k = [\mathrm{norm}_h(\mathbf{h}_k);\,\mathrm{norm}_e(\mathbf{e}_{k-1})]$（$\mathbf{h}_k$ が先頭前半 $d$、直前トークン埋め込み $\mathbf{e}_{k-1}$ が後半 $d$、計 $2d = 10240$）** の順で結合して以下を適用します：
     - **SwiGLU 補正 (`CorrSwiGLU`):** `2d (10240) -> d (5120) -> d (5120)` を $\mathbf{h}_k$ に残差加算
     - **Context Cross-Attention + Block Prefix Attention:** 層 4（`tgt 63`）のコンテキスト KV と、バックボーン出力から事前計算したブロック内プレフィックス `0..k`（inclusive）へ注意を向け、per-head ゲート $\mathbf{g}_{h,k} = \tanh((W_{\text{bg}}\mathbf{z}_k)_h + b_{\text{bg}}[h,k])$（`block_gate_bias_init = 0.25`）で合成後、`o_proj`（0 初期化）で残差加算。
4. **Confidence Head (`AcceptRatePredictor`, L2-norm + conditional):**
   - `enable_confidence_head = true`, `confidence_detach = true`, `confidence_semantics = "conditional"`。補正後隠れ状態を L2 正規化して線形射影し、スロットごとの条件付き受理確率を予測します。

## 3. 学習損失・最適化（Phase 6c 実装準拠）

実学習（`src/qsa_dfly2/fast_ops.py` + `scripts/train_dfly2_online.py`）では以下の損失項を合算します：
- **Hybrid LK Loss (`loss_mode = "exact"`, [arXiv:2602.23881](https://arxiv.org/abs/2602.23881)):** ターゲット全 248,320 語彙分布 $p_k$ とドラフタ分布 $q_k$（重なり $\mathrm{overlap}_k = \sum_v \min(p_{k,v}, q_{k,v})$）に対し、スロットごとの蒸留損失 $\mathcal{L}_{\text{LK},k} = \lambda_k\,\mathrm{KL}(p_k \| q_k) + (1-\lambda_k)\,\mathrm{TV}(p_k, q_k)$（$\lambda_k = \exp(-3\cdot\mathrm{sg}(\mathrm{overlap}_k))$, $\mathrm{TV} = 1 - \mathrm{overlap}_k$）を計算します。
- **D-PACE 乗算スロット重み (`dpace_target = "overlap"`, [arXiv:2605.18810](https://arxiv.org/abs/2605.18810)):** 平滑化生存率 $\tilde{q}_k = \alpha + (1-\alpha)\,\mathrm{sg}(\mathrm{overlap}_k)$（$\alpha=0.5$）の累積積 $c_k = \prod_{j=1}^{k}\tilde{q}_j$ から正規化位置重み $w_k \propto \sum_{m=k}^{\gamma} c_m$（$\sum_{k=1}^{\gamma} w_k = 1$）を構成し、各スロット損失へ**乗算**して $\mathcal{L}_{\text{LK-DPACE}} = \sum_{k=1}^{\gamma} w_k \mathcal{L}_{\text{LK},k}$ とします。
- **E2E TV 加算損失 (`e2e_tv_weight = 1.0`):** 上記の乗算重み付けとは独立した**加算**損失項として、微分可能なプレフィックス生存積 $\mathcal{L}_{\text{E2E-TV}} = 1 - \frac{1}{\gamma}\sum_{k=1}^{\gamma}\prod_{j=1}^{k}\mathrm{overlap}_j$ を直接最小化します。
- **AR Masked Confidence BCE (`confidence_head_weight = 1.0`, `ar_conf_rollout = true`):** 自己回帰ロールアウト上の greedy argmax 一致ラベルに対する条件付き BCE。
- **最適化:** `Muon`（`fp32_master`, `lr=5e-4`, WSD スケジュール `warmup=80`, `decay=700`, `min_ratio=0.1`）。
