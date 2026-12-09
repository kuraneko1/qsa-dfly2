# qsa-dfly2

> **English TL;DR:** Online distillation & evaluation toolkit for a 5-layer block-parallel **DFly2** drafter (2.15B, zero draft KV cache, zero draft prefill) targeting **Qwen3.8-27B QSA**. Reaches **1.46×–1.52×** over QSA baseline on a single V100 32GB (`57.49 t/s` 8k avg, `48.60 t/s` 27.4k) with universal `ggml` ops; built-in MTP remains faster today (`63.68 / 58.63 t/s`, `1.68×–1.76×`).

**Qwen3.8-27B QSA**（ベース [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) の Full Attention 16 層に Qwen Sparse Attention [[arXiv:2608.30320](https://arxiv.org/abs/2608.30320)] + v2 Indexer を組み込んだモデル）向けに、ブロック並列投機的デコーディング手法 **DFly2**（[arXiv:2611.34776](https://arxiv.org/abs/2611.34776)）の 5 層サイドカードラフタをオンライン蒸留し、Hugging Face / GGUF / `llama.cpp` へ接続するための学習・評価リポジトリです。

モデル重みや大規模データセット本体は含みません。学習済み BF16 チェックポイント（Step 3100）および GGUF・`llama.cpp` パッチは下記に公開しています。

> [!IMPORTANT]
> **Research Preview**: 本リポジトリはコミュニティによる Qwen3.8-27B QSA への DFly2 適応（Step 3100 チェックポイント）の再現・継続学習用コードです。単体 V100 32GB の `llama.cpp`（汎用 `ggml` op のみ）では **QSA ベースライン比 1.46×–1.52×**（8k 平均 `57.49 t/s`、27.4k `48.60 t/s`）を達成していますが、Qwen3.8 内蔵の **MTP (`blk.64`)**（`63.68 / 58.63 t/s`, 1.68×–1.76×）にはまだ届いていません。論文の核心である **Draft KV キャッシュ 0 MiB・Draft Prefill 0 ms・Target KV + QSA Top-K 共有** がエンドツーエンドで成立することを実証し、さらなる継続学習の土台として公開しています。

## 公開資産

- **BF16 チェックポイント (Step 3100):** [`higa2515/Qwen3.8-27B-QSA-DFly2`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2)
- **変換済み GGUF (`Q4_K_M` / `Q8_0` / `BF16` + QSA Indexer):** [`higa2515/Qwen3.8-27B-QSA-DFly2-GGUF`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2-GGUF)
- **ベースモデル (QSA BF16 / GGUF):** [`higa2515/Qwen3.8-27B-QSA-BF16`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-BF16) · [`higa2515/Qwen3.8-27B-QSA-GGUF`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-GGUF)
- **`llama.cpp` パッチ (`0001`–`0027`, 汎用 `ggml` op のみ):** [`kuraneko1/llama.cpp-qsa-sidecar`](https://github.com/kuraneko1/llama.cpp-qsa-sidecar)
- **オンポリシー学習データセット (Phase 6c 4 ドメイン + Phase 5 JA):** [`higa2515/p6-math-qwen38-27b`](https://huggingface.co/datasets/higa2515/p6-math-qwen38-27b) · [`higa2515/p6-code-qwen38-27b`](https://huggingface.co/datasets/higa2515/p6-code-qwen38-27b) · [`higa2515/p6-en-qwen38-27b`](https://huggingface.co/datasets/higa2515/p6-en-qwen38-27b) · [`higa2515/p6-ja-qwen38-27b`](https://huggingface.co/datasets/higa2515/p6-ja-qwen38-27b) · [`higa2515/ja-think-qwen38-27b`](https://huggingface.co/datasets/higa2515/ja-think-qwen38-27b)
- **QSA Indexer 学習リポジトリ:** [`kuraneko1/qsa-indexer-forge`](https://github.com/kuraneko1/qsa-indexer-forge)

## 目次

- [なぜ QSA × DFly2 なのか](#なぜ-qsa--dfly2-なのか)
- [できること](#できること)
- [ドキュメント](#ドキュメント)
- [これまで実施した学習（Phase 0 → Phase 6c Step 3100）](#これまで実施した学習phase-0--phase-6c-step-3100)
- [Quick start: ローカル環境での検証](#quick-start-ローカル環境での検証)
- [学習を継続・新規実行する](#学習を継続新規実行する)
- [GGUF 変換と `llama.cpp` 実行](#gguf-変換と-llamacpp-実行)
- [実測値・切り分け・Logit Lens の入口](#実測値切り分けlogit-lens-の入口)
- [リポジトリ構成](#リポジトリ構成)
- [License & Credits](#license--credits)

## なぜ QSA × DFly2 なのか

- **Draft KV キャッシュ追加ゼロ（KV Share）:** ターゲットの QSA 5 層（`[47, 51, 55, 59, 63]`）が保持する GQA K/V（4 KV heads × 256 dim、Hadamard 回転 `q8_0` 対応）をドラフタが直接参照します。
- **インデクサ追加計算ゼロ（Index Share）:** 検証パスでターゲットの QSA Indexer が選んだ Top-K セル（`t_qsa_sel`）をドラフトブロック全体で再利用します。
- **Draft Prefill ゼロ:** 独自 KV を持たないため、長文プロンプトでもドラフタ側の Prefill 時間が 0 ms になり、既存 Prefix Cache もそのまま維持されます。

## できること

- Phase 0 のブロック内 Top-K Mass Coverage を実測する（`scripts/measure_index_coverage.py`）
- 48,128 語の縮小ドラフト語彙（`configs/draft_vocab/draft_vocab_48k_v2.txt`）を構築・A/B 評価する（`scripts/build_draft_vocab.py`）
- 凍結した `Qwen3.8-27B-QSA-BF16` 教師モデルから、4 ドメイン均衡（`math / code / en / ja`）・最大 16,384 token のオンライン蒸留を実行する（`scripts/train_dfly2_online.py`, `scripts/modal_train_phase5.py`）
- WSD スケジュール（`resume_state_pre_decay.pt` からのステップ延長）または公開 `best.safetensors`（`--init-weights`）から継続学習を実行する
- 学習済み BF16 重みを `llama.cpp-qsa-sidecar` パッチ（`0001`–`0027`）で GGUF 変換・量子化し、単体 GPU で推論評価する

## ドキュメント

詳細な読み順と設計資料は **[ドキュメント目次](docs/README.md)** を参照してください。

| 文書 | 内容 |
|---|---|
| [学習履歴・継続学習ガイド](docs/TRAINING_AND_CONTINUATION.md) | Phase 0〜6c（Step 3100）の全学習設定・収束指標・継続学習 3 パターン・次期改善指針 |
| [評価・切り分け・Logit Lens](docs/EVALUATION.md) | V100 32GB 実測、量子化/QSA 切り分け、層別 Logit Lens、DMTP 実測、限界 |
| [アーキテクチャ設計](docs/ARCHITECTURE.md) | GQA 版 DFly2 の数式、ペアリング層 `[47,51,55,59,63]`、`IntraBlockCorrection`、損失設計 |
| [48k ドラフト語彙設計](docs/DRAFT_VOCAB_V2.md) | 248,320 → 48,128 語彙圧縮の選定基準とカバー率検証（アーカイブ注記付き） |
| [`llama.cpp` サイドカー統合設計](docs/LLAMACPP_SIDECAR_DESIGN.md) | GGUF 仕様（`dfly2.*` KV メタデータ＋接頭辞なし `blk.{i}.*` テンソル）、KV / QSA Top-K 共有グラフ原案（旧設計メモ） |
| [エンジン設計メモ](docs/ENGINE_DESIGN.md) | Phase 1 時点の初期推論パス・KV エイリアシング設計メモ（旧設計メモ） |
| [Phase 0 Coverage 計測結果](docs/PHASE0_COVERAGE_RESULTS.md) | QSA v2 Indexer のブロック内 Top-K 維持率の実測（旧設計メモ） |
| [Training Monitor WebUI](webui/) | JSONL ベースのリアルタイム学習モニター WebUI + iOS PWA Web Push 通知 |
| [Credits & Attributions](CREDITS.md) | 参照論文・公開チェックポイント・データセット・推論エンジンの出典一覧 |

## これまで実施した学習（Phase 0 → Phase 6c Step 3100）

| Phase | 目的・実施内容 | 主な成果・結論 |
|---|---|---|
| **Phase 0** | QSA v2 Indexer のブロック内 Top-K Mass Coverage 検証 | アンカー行の Top-K 選択が $\gamma=5\text{〜}7$ スロット先まで高く維持されることを確認 |
| **Phase 1–4** | GQA 版 DFly2 PyTorch 実装（`src/qsa_dfly2/model.py`）、オンライン蒸留パイプライン、再開パリティ検証 | Muon + FP32 master weight、`torch.compile`、`fla` + `causal_conv1d`、W8A8 FP8 教師を確立 |
| **Phase 5** | 48,128 語の縮小語彙（`configs/draft_vocab/draft_vocab_48k_v2.txt`）構築、4 ドメイン均衡バッチ、16k オンライン蒸留パイロット | LM head 計算量を約 5.16× 削減し、Modal Blackwell 上での長時間学習を安定化 |
| **Phase 6c** | 本学習 `dfly2-p6c-angelspec-v2`（**Step 3100**, `gamma=6`, `IntraBlockCorrection` + `L2-norm Confidence Head`） | 教師 31.3M / ドラフト 57.0M tokens 学習、val `ar_greedy_tau = 3.993`（loss `1.345`）、HF 公開 |

Step 3100（`dfly2-p6c-angelspec-v2`）の主要条件：
- **GPU / 環境:** NVIDIA RTX PRO 6000 Blackwell (`sm_120`, CUDA 12.8, PyTorch 2.11, FP8 per-row teacher + FP8 drafter)
- **モデル:** 5 層（`paired_layers = [47, 51, 55, 59, 63]`, `gamma = 6`, `causal_attn = true`, `mtp_fusion_mode = broadcast`, `IntraBlockCorrection`, `confidence_head` L2-norm + AR conditional BCE）
- **最適化:** Muon（`fp32_master`, `lr = 5e-4`, WSD `warmup = 80` / `decay = 700` / `min_ratio = 0.1`, `muon_wd = 0.1`, `momentum = 0.95`, `ns_steps = 5`, `new_module_lr_scale = 2.0`）
- **データ:** 4 ドメイン均等（`math / code / en / ja`, `seqs_per_step = 4`, `seq_buckets = 1024..16384`, `anchors_per_seq = 1024`, 63 プロンプトの decontamination 済み val 1%）

詳細は [学習履歴・継続学習ガイド](docs/TRAINING_AND_CONTINUATION.md) を参照してください。

## Quick start: ローカル環境での検証

Python 3.10+ と PyTorch 2.4+ を使用します。単体テストは 27B モデルや GPU なしで実行できます。

```bash
git clone https://github.com/kuraneko1/qsa-dfly2.git
cd qsa-dfly2
pip install -e ".[dev]"
pytest -q tests/
```

Modal 実行設定のドライラン確認（リモート課金なし）：

```bash
pip install -e ".[dev,modal]"
python3 scripts/modal_train_phase5.py --preset phase6-c-angelspec --smoke --dry-run
```

## 学習を継続・新規実行する

### 1. 公開 BF16 重み（`best.safetensors`）から継続学習する（外部環境向け・推奨）

Phase 6c 本学習で使用した 4 ドメインのオンポリシー生成データセット（`higa2515/p6-{math,code,en,ja}-qwen38-27b`）および Phase 5 既定の `higa2515/ja-think-qwen38-27b` はすべて Hugging Face Datasets に公開されているため、外部環境からも本学習と同一のデータ比率でそのまま継続学習できます。

```bash
pip install -U "huggingface_hub>=0.34"
hf download higa2515/Qwen3.8-27B-QSA-DFly2 best.safetensors config.json draft_vocab_48k_v2.txt \
  --local-dir ./ckpt-step3100

python3 scripts/train_dfly2_online.py \
  --model-id higa2515/Qwen3.8-27B-QSA-BF16 \
  --init-weights ./ckpt-step3100/best.safetensors \
  --out-dir ./runs/dfly2-cont-step3100 \
  --steps 3000 --lr 1.5e-4 --lr-schedule wsd --warmup-steps 150 --lr-decay-steps 600 --lr-min-ratio 0.1 \
  --optimizer muon --optimizer-precision fp32_master --adam-beta2 0.95 \
  --seq-len 16384 --anchors-per-seq 1024 --anchor-batch 128 --early-anchor-boost 0.1 \
  --paired-layers 47,51,55,59,63 --gamma 6 --causal-attn --mtp-fusion-mode broadcast \
  --enable-confidence-head --confidence-semantics conditional --confidence-head-weight 1.0 --ar-conf-rollout \
  --loss-mode exact --e2e-tv-weight 1.0 --dpace-target overlap --select-metric ar_greedy_tau \
  --ja-think-hf-id higa2515/p6-ja-qwen38-27b \
  --en-think-hf-id higa2515/p6-en-qwen38-27b --en-own-weight 0.6 \
  --code-think-hf-id higa2515/p6-code-qwen38-27b --code-own-weight 0.7 \
  --math-think-hf-id higa2515/p6-math-qwen38-27b --math-own-weight 0.7 \
  --fp8-teacher --compile --val-samples 64 \
  --eval-draft-vocab configs/draft_vocab/draft_vocab_48k_v2.txt
```

### 2. Modal 上で WSD Pre-decay チェックポイントからステップ延長する（同一 Modal Volume 保有時）

WSD スケジュールの decay 突入前に自動保存される `resume_state_pre_decay.pt` を使い、Optimizer 状態（FP32 master + Muon momentum）を維持したままプラトー LR で総ステップ数を延長します。

```bash
modal run scripts/modal_train_phase5.py \
  --preset phase6-c-angelspec \
  --run-id dfly2-p6c-angelspec-v2 \
  --steps 6000 \
  --lr-decay-steps 1000 \
  --allow-step-extension \
  --resume-from-pre-decay \
  --ja-think-hf-id higa2515/p6-ja-qwen38-27b --ja-think-revision 55074f8a44d4a27f2e7ee65b39ceb9a2b81bec8e \
  --en-think-hf-id higa2515/p6-en-qwen38-27b --en-think-revision be077315f8a4c8efd07fdeb0fde5bdc303005f05 \
  --code-think-hf-id higa2515/p6-code-qwen38-27b --code-think-revision d0bbe7e52c670c60096184d5d65c7ad501196ba9 \
  --math-think-hf-id higa2515/p6-math-qwen38-27b --math-think-revision a77f137721a5da475e2bad01e3a3347d54712388
```

全オプション・推奨データ比率・Logit Lens にもとづくアーキテクチャ改善案は [学習履歴・継続学習ガイド](docs/TRAINING_AND_CONTINUATION.md) にまとめています。

## GGUF 変換と `llama.cpp` 実行

[`kuraneko1/llama.cpp-qsa-sidecar`](https://github.com/kuraneko1/llama.cpp-qsa-sidecar)（パッチ `0001`–`0027`）を適用した `llama.cpp` で変換・量子化・推論します（生成される DFly2 GGUF は `dfly2.*` KV メタデータと接頭辞なし `blk.{i}.*` / `d2t` テンソルを持ちます）。

```bash
# BF16 -> GGUF -> Q4_K_M / Q8_0
# パッチ済み llama.cpp ディレクトリ内で実行（ckpt-step3100 のパスは環境に合わせて指定）
python3 convert_dfly2_to_gguf.py /path/to/qsa-dfly2/ckpt-step3100/best.safetensors \
  --draft-vocab /path/to/qsa-dfly2/ckpt-step3100/draft_vocab_48k_v2.txt \
  --outfile dfly2-p6c-BF16.gguf --outtype bf16
./build/bin/llama-quantize dfly2-p6c-BF16.gguf dfly2-p6c-Q4_K_M.gguf Q4_K_M

# 推論（QSA Indexer Q8_0 + DFly2 Q4_K_M）
# -m には未マージの dense Qwen3.8-27B GGUF（例: unsloth/Qwen3.8-27B-GGUF）または
# scripts/qsa-strip-indexer.py 適用済みファイルを指定してください
# （注意: 内蔵 MTP や DMTP を併用する場合は blk.64 が必要なため --drop-nextn を付けないでください）
./build/bin/llama-server -m Qwen3.8-27B-Q4_K_M.gguf \
  --qsa-indexer qsa-indexer-v2-q8_0.gguf \
  --spec-type draft-dfly2 -md dfly2-p6c-Q4_K_M.gguf -ngld 99 \
  --spec-draft-n-max 3 -c 40960 -ctk q8_0 -ctv q8_0 -ngl 99 -np 1 -fa on
```

262k フルコンテキスト（`-c 262144`）で動かす場合は `--spec-draft-n-ubatch 128` を追加してください（Patches `0026`–`0027` の `f16_extra` 削減と DFly2 結合重み重複排除により、単体 V100 32GB で **27.1 GiB / 空き 4.6 GiB** にて動作します。詳細は [`VERIFICATION.md`](https://github.com/kuraneko1/llama.cpp-qsa-sidecar/blob/main/VERIFICATION.md)）。

`-m` には [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) などの未マージ dense GGUF をそのまま渡せます。マージ済み QSA GGUF から Indexer を分離する場合はサイドカー側の `scripts/qsa-strip-indexer.py` を使用してください（MTP / DMTP 実行時は `--drop-nextn` を指定しないこと）。

## 実測値・切り分け・Logit Lens の入口

V100 32GB 単体（`llama.cpp-qsa-sidecar` Patch `0020` で速度計測、Patch `0027` で 262k VRAM 検証 + `qsa-indexer-v2-q8_0.gguf`, 汎用 `ggml` op のみ）の要約です。**DMTP**（Draft Multi-Token Prediction, [arXiv:2611.37561](https://arxiv.org/abs/2611.37561)）はスロット 1 をターゲット内蔵 MTP（`blk.64`）、スロット `2..N` を DFly2 で生成するハイブリッド構成（`LLAMA_DFLY2_DMTP=1`）です。

| 構成 | 8k 平均 (`math / code / ja`) | 27.4k (`-c 40960`, `q8_0` KV) | Needle `AURORA-9421` |
|---|---:|---:|:---:|
| QSA baseline | `37.83 t/s` | `33.22 t/s` | PASS |
| **QSA + DFly2 `n_max=3`** | **`57.49 t/s`** (`65.70 / 58.91 / 47.86`, **1.52×**) | **`48.60 t/s`** (`51.71 ms/rnd`, **1.46×**) | PASS |
| QSA + DMTP `n_max=3` (`LLAMA_DFLY2_DMTP=1`) | `57.96 t/s` (`66.62 / 57.97 / 49.29`, 1.53×) | `46.76 t/s` (`53.74 ms/rnd`, 1.41×) | PASS |
| QSA + 内蔵 MTP `n_max=3`（参考） | `63.68 t/s` (`71.42 / 64.93 / 54.68`, 1.68×) | `58.63 t/s` (`54.30 ms/rnd`, 1.76×) | PASS |

- **切り分け結果 (`code`, 8k):** `Q4_K_M` 量子化ロスは `-0.04 tau`、QSA 疎化ロスは `-0.03 tau` に過ぎず、MTP との差（`tau 2.51` vs `2.94`）の大半は Step 3100 時点のドラフタモデル側。
- **Logit Lens 知見 (`code`, `Q8_0`):** バックボーン前半 `L0`–`L3` が `15%→25%` で停滞し `L4` で急に立ち上がる点、および `s2`–`s4` における `IntraBlockCorrection` 修正量の約 9 割を `CorrSwiGLU`（`+25〜+33pt`）が担い Cross/Prefix Attention の寄与が小さい点を確認。

- **262k VRAM 検証（Patch `0027`, `-c 262144 -ctk q8_0 -ctv q8_0 -fa on`）:** Base Dense は単体 32GB で OOM となる条件で、QSA + DFly2 `Q4_K_M` は **`27.1 GiB`（空き `4.6 GiB`）** に収束（[`VERIFICATION.md`](https://github.com/kuraneko1/llama.cpp-qsa-sidecar/blob/main/VERIFICATION.md)）。

詳細は [評価・切り分け・Logit Lens](docs/EVALUATION.md) を参照してください。

## リポジトリ構成

```text
src/qsa_dfly2/        GQA版 DFly2 モデル実装・KV共有・IntraBlockCorrection・損失関数
scripts/              オンライン蒸留 (train_dfly2_online.py), Modal ランナー, 語彙構築, データ生成
configs/              基本設定 YAML、decontamination 評価プロンプト、48,128 語ドラフト語彙
colab/                Colab 向けデータ生成・実験ランチャー
webui/                JSONL ベースのリアルタイム学習モニター WebUI + iOS PWA Web Push
tests/                モデル形状・データパイプライン・Phase 6 プリセット・再開パリティの単体テスト
docs/                 アーキテクチャ、学習履歴・継続ガイド、評価・Logit Lens、llama.cpp 統合設計
```

## License & Credits

コードと文書は [Apache-2.0](LICENSE) です。DFly2 原論文・AngelSpec・Hy4-Flash・`fla`・`llama.cpp` などの出典・ライセンス帰属は [CREDITS.md](CREDITS.md) を参照してください。
