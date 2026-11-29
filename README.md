# qsa-dfly2

**Qwen3.8-27B QSA**（Full Attention 16層を Qwen Sparse Attention + 学習済み v2 Indexer に置換したモデル）に、Tencent の最新ブロック並列投機的デコーディング手法 **DFly2**（[arXiv:2611.34776](https://arxiv.org/abs/2611.34776)）を組み合わせるプロジェクト。

まずは依存関係の少ないカスタム `llama.cpp`（[kuraneko1/Qwen3.8-27B-QSA-llama.cpp](https://github.com/kuraneko1/Qwen3.8-27B-QSA-llama.cpp)）へ統合してエンドツーエンドで実測し、GGUF フォーマットおよびドラフター抽象境界を共通化したうえで将来的に **Strata** へ統合する。

## なぜ Qwen3.8-27B QSA × DFly2 なのか

- **KV キャッシュ追加ゼロ（KV Share）**: ターゲットの QSA 層がすでに保持している GQA の K/V（4 KV heads × 256 dim）をドラフターが直接参照する。原論文の MLA ターゲットと異なり Up-projection すら不要。
- **インデクサ計算ゼロ（Index Share）**: 検証パス（row $A-1$）で各ペア層の QSA Indexer が選んだ Top-512 ブロック（2,048 トークン）をドラフトブロック全体で再利用する。
- **長文・エージェント耐性**: コンテキスト長にかかわらずドラフターの参照幅は一定（最大 ~2,048 + ブロック長）であり、Prefill 参加ゼロ・既存 Prefix Cache 再利用も維持される。

## ターゲット資産・インフラ構成

| 区分 | 環境 / 資産 | 用途・備考 |
|---|---|---|
| ターゲットモデル | `higa2515/Qwen3.8-27B-QSA-BF16` / `GGUF` (v2 Indexer) | 64層（GDN 48 + QSA 16: `3,7,...,63`）+ MTP 1層 |
| Indexer 学習資産 | `~/projects/qsa-indexer-forge` | `QSAIndexer` / `modeling_qsa.py` / 16k-64k データ |
| 推論エンジン (Phase 1) | `kuraneko1/Qwen3.8-27B-QSA-llama.cpp` | `qwen35.cpp` + `ggml-cuda/qsa-attn.cu` |
| 推論エンジン (将来) | `Strata` | 共通 GGUF 仕様 (`dfly2.*`) で後から統合 |
| Z170 PC | **GPU1 専用** (`CUDA_VISIBLE_DEVICES=1`, PG500-216 32GB) ※GPU0 は別エージェント使用中のため厳禁 | 推論・GGUF 変換・ベンチマーク |
| Ubuntu PC | RTX 4070 12GB / `gh` / `colab` CLI | 開発・GitHub 管理・Colab 実行制御 |
| Google Colab | `colab` CLI v0.8.0 (残高 1000.00 CU) | クラウド GPU での Phase 0 検証・学習実験 |

## ロードマップ

- **Phase 0（学習前検証）**: QSA v2 Indexer のブロック内 Top-k Mass Coverage（論文 Section 3.3）を実測し、row $A-1$ の選択が $\gamma=5\text{〜}7$ スロット先までどれだけ維持されるか確認する（`scripts/measure_index_coverage.py`）。
- **Phase 1（PyTorch 実装 & スモーク学習）**: GQA 版 DFly2 ドラフター（`src/qsa_dfly2/model.py`）の学習ループ（LK 損失 + D-PACE + Muon）を Colab / クラウド GPU 上で動作検証。
- **Phase 2（本学習 & オフライン評価）**: 長文・推論・コード混合データで学習し、平均受理長 $\tau$ を既存 MTP (draft 2) と比較。
- **Phase 3（`llama.cpp` QSA エンジン統合）**: `docs/ENGINE_DESIGN.md` に基づき GGUF 出力 (`dfly2.*`) と `qwen35.cpp` / `ggml_cuda_qsa_attn` への DFly2 グラフ統合を実装。
- **Phase 4（Strata 統合）**: 共通仕様の GGUF を Strata 側ドラフター実行パスへ接続。

## ディレクトリ構成

```text
qsa-dfly2/
├── README.md
├── pyproject.toml
├── configs/
│   └── dfly2_qwen38_27b_qsa.yaml     # モデル・ペアリング層・学習設定
├── docs/
│   ├── ARCHITECTURE.md               # GQA版 DFly2 の数式・初期化・損失設計
│   └── ENGINE_DESIGN.md              # llama.cpp QSA 統合 & Strata 将来統合設計
├── src/qsa_dfly2/
│   ├── __init__.py
│   └── model.py                      # GQA版 DFly2 ドラフター PyTorch 実装骨子
├── scripts/
│   └── measure_index_coverage.py     # Phase 0: ブロック内 Top-k Mass Coverage 計測
├── colab/                            # Colab 実行用スクリプト・設定置き場
└── tests/                            # 単体テスト（形状・マスク・パリティ検証）
```
