# DFly2 × Qwen3.8-27B QSA アーキテクチャ設計

本ドキュメントでは、Tencent の **DFly2**（arXiv:2611.34776）を **Qwen3.8-27B QSA**（GQA + Dense FFN + 16層独立 QSA）へ適応させるための詳細設計を定義する。

---

## 1. 原論文ターゲットと Qwen3.8-27B QSA の対比

| 項目 | 原論文（DS-V4.1 / GLM-5.3 / Hy4 flash） | 本プロジェクト（Qwen3.8-27B QSA v2） |
|---|---|---|
| レイヤー構成 | DSA + Linear/Sliding (MoE) | GDN 48層 + QSA 16層（`interval=4`: `3,7,...,63`）+ MTP 1層 |
| KV キャッシュ形式 | MLA 圧縮 Latent ($\mathbf{c}_s$) | **GQA 生 K/V**（`n_kv_heads=4`, `head_dim=256`, `n_q_heads=24`） |
| スパース選択単位 | Top-k 単一位置 or 4-token プール | **4-token ブロック × Top-512（$K=2,048$）+ 現在ブロック** |
| Indexer 構造 | 共有クエリ Latent 由来など | 各 QSA 層に独立 MQA Indexer（4Q / 1K, `dim=128`, `rope=64`） |
| FFN 構造 | MoE（一部エキスパートをランダム抽出） | **Dense SwiGLU**（`hidden=5120`, `intermediate=17408`） |
| Attention 出力ゲート | ターゲット依存 | `attn_output_gate=true`（Qwen3.8 固有） |

---

## 2. コア機構の GQA 適応

### 2.1 KV Share（Up-projection 不要の直接共有）
原論文では MLA Latent $\mathbf{C}_{\mathcal{R}_i}^{L_i}$ にドラフター独自の $W_i^{UK}, W_i^{UV}$ を掛けるが、Qwen3.8-27B QSA はペア層 $L_i$ の KV キャッシュにすでにローテーション済み $K_{\mathcal{R}_i}^{L_i}, V_{\mathcal{R}_i}^{L_i}$ を保持している。

したがって、ドラフト層 $i$（ブロック長 $B = 1 + \gamma$：アンカー1 + ドラフトスロット $\gamma$）の Key / Value は次式で直接構成できる：

$$
K_i = \bigl[\, K_{\mathcal{R}_i}^{(L_i)} \;;\; \mathrm{RoPE}\!\left(\mathrm{Norm}_i^K(W_i^K H_{\text{blk}})\right) \,\bigr], \qquad
V_i = \bigl[\, V_{\mathcal{R}_i}^{(L_i)} \;;\; W_i^V H_{\text{blk}} \,\bigr]
$$

- **追加 KV メモリ**: 0 bytes（ドラフターはコンテキスト KV を一切保存しない）。
- **Prefill コスト**: 0 FLOPs（ドラフターは Prefill に参加しない）。
- **既存 Prefix Cache**: 100% 維持（ターゲットのキャッシュヒットがそのままドラフターのヒットになる）。

### 2.2 Index Share（4-token ブロック Top-512 の再利用）
ターゲットの検証パス（row $A-1$）において、各ペア層 $L_i$ の QSA Indexer が算出したブロック集合を $\mathcal{S}_{A-1}^{(L_i)}$（最大 512 ブロック = 2,048 トークン、現在ブロック含む）とする。

$$
\mathcal{R}_i = \mathcal{S}_{A-1}^{(L_i)}
$$

- GLM-5.3-Flash / Hy4 flash と同様、現在ブロックおよび近傍トークンも Indexer のスコア対象に含まれるため、DS-V4.1-Flash のような別枠の near window $\mathcal{N}$ は不要（ただし Phase 0 の実測で直近 $w$ トークン強制追加が有効か検証する）。
- 1回のブロック並列ドラフトで参照するコンテキスト長 $m = |\mathcal{R}_i|$ は常に $\le 2,048$ で一定。

### 2.3 ペアリング層選定と初期化
Qwen3.8-27B QSA の 16 個の QSA 層はすべて独立した Indexer を持つ（0-indexed: `3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63`）。

- **標準構成（3層ドラフター）**:
  - 候補 A（デフォルト）: **`L = [51, 55, 59]`**（最終層手前の深い意味表現＋独立した3視点の Top-512 選択）
  - 候補 B（比較用）: **`L = [55, 59, 63]`**（最終 QSA 層 63 を直接含む構成）
- **重みコピー初期化**:
  - Attention: ペア層 $L_i$ の `q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_norm`, `k_norm`（および `attn_output_gate` 込みの Q 出力）をそのままコピーして学習開始。これにより、学習初期からターゲット KV 空間と整合したクエリが出力される。
  - FFN:
    - **Full Dense コピー案（推奨ベースライン）**: ペア層 $L_i$ の `gate_proj`, `up_proj`, `down_proj` をそのままコピー（3層合計 ~1.05B パラメータ、27B の約 3.9%、Q4 量子化で約 0.55GB）。
    - **軽量案（必要時）**: `intermediate_size` を 17408 → 8192 等へ圧縮（SVD または重要チャネル選択初期化）し、ドラフトレイテンシをさらに削減。
  - Embedding & LM Head: ターゲットモデルと共有（学習時は凍結）。

### 2.4 Last-layer Hidden Injection
ターゲットの最終層（Layer 63）出力隠れ状態 $\mathbf{h}_{A-1}^{\text{last}}$ は KV キャッシュに含まれないが、アンカー生成の直前情報を持つ（既存 MTP が使っているものと同じ）。

$$
\mathbf{h}_{\text{anchor}} \leftarrow \mathrm{Emb}(y_A) + \alpha_{\text{inj}} \cdot W_{\text{inj}}\bigl[\,\mathrm{Norm}(\mathrm{Emb}(y_A)) \;;\; \mathrm{Norm}(\mathbf{h}_{A-1}^{\text{last}})\,\bigr]
$$

- ゲート $\alpha_{\text{inj}}$（または出力射影 $W_{\text{inj}}$）を **0 初期化** し、学習初期の安定性を確保する。

### 2.5 Intra-block Correction（GQA 適応版）
ブロック並列フォーワード後の各スロット $k = 1, \dots, \gamma$ に対し、前スロットで確定したドラフトトークン $y_{k-1}$ を使って逐次補正を行う（式11）：

$$
\mathbf{z}_k = \bigl[\,\mathrm{Norm}(\mathbf{h}_k) \;;\; \mathrm{Norm}(\mathrm{Emb}(y_{k-1}))\,\bigr]
$$

$$
\mathbf{h}_k \leftarrow \mathbf{h}_k + \mathrm{SwiGLU}(\mathbf{z}_k) + W_c^O \Bigl[\, \mathrm{Attn}\bigl(\mathbf{q}_k, K_{\mathcal{R}_{i^*}}^{(L_{i^*})}, V_{\mathcal{R}_{i^*}}^{(L_{i^*})}\bigr) + \mathbf{g}_k \odot \mathrm{Attn}\bigl(\mathbf{q}_k, \mathbf{h}_{0:k}\bigr) \,\Bigr]
$$

- $i^*$ は最終ドラフト層（例: $L_2 = 59$ または $63$）の共有 KV と Index を再利用。
- $W_c^O$ と per-head gate $\mathbf{g}_k$ は **0 初期化**。
- 推論エンジン側での実装負荷を下げるため、Phase 1 では「SwiGLU のみ（context attn なし）」と「Full（式11）」の両方をアブレーション比較し、実測レイテンシ対受理長 $\tau$ のバランスを確認する。

---

## 3. 学習レシピ

- **ブロック長**: $\gamma = 5$（アンカー含め 6 スロット、原論文と同じ。推論コスト次第で $\gamma = 7$ も検証）。
- **損失関数（式12）**:
  - スロット別蒸留損失: LK Loss $\ell_k = \lambda_k \mathrm{KL}(p_k \| \hat{p}_k) + (1 - \lambda_k)\mathrm{TV}(p_k, \hat{p}_k)$
  - スロット重み: D-PACE 重み $w_k$（前スロットまでの受理確率から算出、stop-gradient）
- **学習時の Index 供給**: 凍結した QSA v2 Indexer でオフライン/オンラインに $\mathcal{S}_{A-1}^{(L_i)}$ を算出し、推論時と完全に同一の分布で学習する。
- **最適化**: Muon（2D 行列）+ AdamW（Norm・ゲート・バイアス）、Cosine decay。
- **データミックス**: 短文〜32K 長文（コード・推論・エージェント・チャット混合）+ 既存の `27b-qsa-回復` 長文リコールデータの一部を混ぜて長文受理率を底上げする。
