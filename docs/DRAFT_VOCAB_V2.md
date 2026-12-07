# Draft-head ショートリスト v2（`draft_vocab_48k_v2.txt`）

> **アーカイブ注記（旧設計メモ）:** 本文書後半の A/B 速度実測は Phase 4 時点の中間モデル（`dfly2-p4`, `gamma=5`）およびカスタム検証バイナリによる記録です。この **`48,128` 語ショートリスト（`draft_vocab_48k_v2.txt`）自体は最終 Phase 6c でもそのまま採用**されており、最終版（`5 層 [47, 51, 55, 59, 63]`、`gamma=6`、GGUF 内 `d2t` テンソル＋`dfly2.*` KV メタデータ＋接頭辞なし `blk.{i}.*` テンソル）および `llama.cpp` パッチ群 **`0001`–`0020`**（[`kuraneko1/llama.cpp-qsa-sidecar`](https://github.com/kuraneko1/llama.cpp-qsa-sidecar)、[`higa2515/Qwen3.8-27B-QSA-DFly2-GGUF`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2-GGUF)）の現行仕様とベンチマークは [`ARCHITECTURE.md`](ARCHITECTURE.md) および [`EVALUATION.md`](EVALUATION.md) を参照してください。

- **ファイル**: [`configs/draft_vocab/draft_vocab_48k_v2.txt`](../configs/draft_vocab/draft_vocab_48k_v2.txt)（48,128 ID、1 行 1 ID、昇順）
- **評価レポート**: [`configs/draft_vocab/draft_vocab_48k_v2.report.json`](../configs/draft_vocab/draft_vocab_48k_v2.report.json)
- **ビルダー**: [`scripts/build_draft_vocab.py`](../scripts/build_draft_vocab.py)（テスト: [`tests/test_build_draft_vocab.py`](../tests/test_build_draft_vocab.py)）
- **使い方（IKISUGI M15）**: `--draft-vocab-file ./models/qsa27b/draft_vocab_48k_v2.txt`。サイズが同じなので、VRAM と `draft_head` の時間は v1 と変わらない。
- **V100 32GB での A/B 結果（末尾の節）**: MTP k=3 は全体で +13%（51.3 → 58.1 tok/s）、日本語では +11〜23%。DFly2 は +3%（44.0 → 45.4 tok/s）。

## なぜ作り直したか

M15 の v1（`draft_vocab_48k.txt`、spec 513 + JA 16,000 + EN/Code 31,615）には、**ID 151,643〜199,999 のトークンが 1 つも入っていなかった**。Qwen3.8 の 248K 語彙では、この範囲は普通の BPE トークンで、日本語の頻出マージ（`として` `など` `こと` `場合` `できる`）が集まっている。Qwen2/3 時代の「151,643 以降は special」という前提が残っていたとみられる。v1 からはコードフェンス ```` ``` ```` も漏れていた。

逆に、v1 は「末尾 512 ID」を special 枠にしていたが、そのうち 243 個は GGUF のパディング行（ID 248,077 以降）で、生成されることがない。

ショートリストの外にあるトークンは、ドラフターがどれだけ正確でも必ず不受理になる。そのため、リストのカバー率がそのまま τ の上限になる。

## 作り方

1. **入力は completion トークンだけ**。プロンプト、system、tool の観測トークンは含めない。

   | ソース | ドメイン | 使った量 |
   |---|---|---|
   | 自前 `ja-think-qwen38-27b` | `ja_think` | clean 2,725 件 |
   | Takenoko 10K | `ja_nothink` | 全件 |
   | meromorphic | code / math / general | 1 シャード 6,000 件 |
   | whittle | code / math / general / agent | 4 シャード |
   | DaoCloud | code / general / multilingual | 1 シャード |
   | JonasLoos | code / math / general | 1 シャード、stop のみ |
   | ukisai | agent | 4,000 件 |

   whittle は教師の top-1（`topk_ids[:,0]`）も別ストリームとして数える。greedy の検証でリストに入っている必要があるのは、まさにこの argmax なので。
2. **スコア**: `Σ_d w_d · mean_{s∈d} count_s(t)/total_s`。ストリームごとに正規化するので、大きなソースがドメインを支配しない。

   | ドメイン | 重み |
   |---|---|
   | `ja_think` | 0.22 |
   | `ja_nothink` | 0.18 |
   | `code` | 0.22 |
   | `math` | 0.13 |
   | `general` | 0.13 |
   | `agent` | 0.10 |
   | `multilingual`（DaoCloud の aya：ヒンディー語、テルグ語など） | 0.02 |
3. **強制的に含める ID**: バイトの基底トークン 0〜255 と、tokenizer の added/special 33 個（248,044〜248,076）。パディング行は選ばない。
4. **評価は公平に行う**: 文書を半分に分け、片方でリストを作り、もう片方で測る。出荷するリストは全文書で作り直したもの。

## held-out 評価（文書の半分で作成、もう半分で測定）

`τ上限` は「ドラフターが完璧でも、リスト外のトークンで止まる」という仮定で計算した τ の上限。g はドラフト長で、リストがなければ上限は 1+g。

| ドメイン | v1 カバー率 | **v2 カバー率** | v1 τ上限 g=5 | **v2 τ上限 g=5** | v1 τ上限 g=3 | **v2 τ上限 g=3** |
|---|---|---|---|---|---|---|
| ja_think | 76.38% | **98.69%** | 3.620 | **5.823** | 2.865 | **3.926** |
| ja_nothink | 63.63% | **99.50%** | 2.731 | **5.929** | 2.362 | **3.971** |
| code | 94.46% | **98.09%** | 5.264 | **5.737** | 3.689 | **3.891** |
| math | 93.97% | **99.69%** | 5.186 | **5.955** | 3.659 | **3.982** |
| general | 91.46% | **96.64%** | 4.902 | **5.550** | 3.528 | **3.811** |
| agent | 93.29% | **97.72%** | 5.102 | **5.695** | 3.621 | **3.872** |
| 教師 argmax（whittle） | 92.25% | **97.05%** | — | — | — | — |
| JA プロンプト（コピー対象） | 75.39% | **98.68%** | — | — | — | — |

サイズを変えた場合（v2 の作り方、held-out）:

| サイズ | ja_think | ja_nothink | code | general | agent |
|---|---|---|---|---|---|
| 32,768 | 97.61% | 98.89% | 96.42% | 93.80% | 95.66% |
| 40,960 | 98.28% | 99.29% | 97.42% | 95.53% | 96.93% |
| **48,128** | **98.69%** | **99.50%** | **98.09%** | **96.64%** | **97.72%** |
| 65,536 | 99.27% | 99.76% | 99.01% | 98.22% | 98.93% |

48K で残っている取りこぼしは、ほとんどが固有名詞、コードの識別子、非 JA/EN 言語のロングテール。

## 注意点と次の計測

- **τ上限は実際の τ ではない**。上限が上がっても、実際の τ が同じだけ伸びるとは限らない。取りこぼしていたのは頻出トークンなので、日本語では実際の τ にも大きく効くはず。ただし、これは V100 32GB での実測でしか確かめられない。
- **再学習は要らない**。Phase 4 の DFly2 は 248K の全語彙で学習しているので、リストだけ差し替えられる。MTP も同じリストを使って比べること。
- **`draft_thresh` は測り直す**。48K 上の softmax の分母が変わるので、`d_p` の分布も変わる。比較は `--draft-thresh 0 --no-adaptive-spec`（固有 τ）と、運用する閾値の両方で行う。
- 推奨する A/B：v1 / v2 × {DFly2, MTP k=3} × {JA Culture `<think>`, JA Tech NoThink, JA Python NoThink, Code}。出力が full-vocab 版と SHA256 で一致することも確認する（verify は 248K のままなので、一致するはず）。
- **作り直すとき**：自前 JA の生成が進んだり、NoThink の生成が加わったりしたら、`--data-dir` に追加してビルダーを再実行する（約 1 分）。

## V100 32GB 単体での A/B 実測（2026-12-01, Phase 4 時点）

### 条件

| 項目 | 内容 |
|---|---|
| バイナリ | `strata-qsa27b`（環境変数 `STRATA_QSA27B_BIN`、V100 `sm_70` ビルド） |
| ターゲット | `v2-check-20261120/Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf`（GQA 版、`--ctx 8192`） |
| ドラフター | DFly2：`dfly2-p4/best.safetensors` を `--dfly2-q4` で。MTP：`--mtp-k 3` |
| プロンプト | 16 本（[`configs/draft_vocab/ab_prompts_16.json`](../configs/draft_vocab/ab_prompts_16.json)）。JA think 4、JA NoThink 4、JA Python 3、EN Code 3、Math/Reasoning think 2。すべて 256 トークン生成 |
| テンプレート | Qwen3.8 公式の `chat_template.jinja`。think では既定の xhigh 指示が system turn に入り、NoThink は system なし |
| 構成 | plain ×2、{DFly2, MTP} × {full 語彙, v1, v2} × {既定の制御（`draft_thresh=0.30` + adaptive）, `--draft-thresh 0 --no-adaptive-spec`}。full 語彙は th=0 のみ。合計 192 本で、エラーは 0 |

再実行の手順：[`scripts/bench_draft_vocab_ab.py`](../scripts/bench_draft_vocab_ab.py) で計測し、[`scripts/report_draft_vocab_ab.py`](../scripts/report_draft_vocab_ab.py) で集計する。

### 既定の制御での速度（tok/s、括弧内は τ）

plain は全ドメインで 38.0 tok/s。

| ドメイン | DFly2 v1 | **DFly2 v2** | MTP v1 | **MTP v2** | MTP の v1→v2 |
|---|---|---|---|---|---|
| JA think | 39.96 (1.52) | **41.02 (1.57)** | 49.40 (2.02) | **54.97 (2.24)** | **+11%** |
| JA NoThink | 40.87 (1.57) | **42.21 (1.64)** | 44.72 (1.83) | **55.06 (2.24)** | **+23%** |
| JA Python | 44.50 (1.83) | **48.73 (1.99)** | 49.47 (2.23) | **60.49 (2.72)** | **+22%** |
| EN Code | 52.66 (2.20) | 52.32 (2.21) | 62.91 (2.95) | **65.42 (3.04)** | +4% |
| Math think | 44.69 (1.82) | 44.73 (1.80) | 53.63 (2.32) | **55.94 (2.40)** | +4% |
| **全体** | 44.01 (1.77) | **45.35 (1.83)** | 51.31 (2.19) | **58.11 (2.47)** | **+13%** |

### 固有 τ（`--draft-thresh 0 --no-adaptive-spec`、全体）

| 方式 | full 語彙 | v1 | v2 | v2 の回復率（v2 / full） |
|---|---|---|---|---|
| DFly2（γ=5） | 2.027 | 1.877 | **2.010** | 99% |
| MTP k=3 | 2.648 | 2.220 | **2.592** | 98% |

- **v2 は v1 での τ の損失をほぼ全部取り戻した**。v1 では MTP の固有 τ が full 語彙の 84% まで落ちていた。v2 に替えると、MTP は全体で +13%、日本語では +11〜23% 速くなる。**DFly2 と MTP のどちらも、既定のリストを v2 に替えることを推奨する。**
- **DFly2 での効果が +3% にとどまるのは、ドラフター自体の受理率が低いから**。full 語彙・th=0 でも、1 ラウンドあたりの受理数は DFly2 が 1.03（5 スロット）、MTP が 1.65（3 スロット）だった。DFly2 が上回ったのは Code BinSearch の 1 本だけ（固有 τ 3.34 対 3.05）。JA、Math、その他の Code はすべて MTP が上だった。リストの問題を外すと、残る差はドラフターの学習側にある。
- **DFly2 の既定の制御は τ を大きく削っている**。Code BinSearch では th=0 で 3.34 だったものが、既定の制御では 2.63 になる。th=0 だと T=6 の verify を毎回払うので遅いが（28〜31 tok/s）、閾値の設計には見直しの余地がある。
- **出力がビット単位で一致しないケースがある（ショートリストとは無関係）**。plain は 2 回とも完全に一致した。しかし投機デコードの出力は、16 本中 8〜11 本で plain と途中から分かれた。分岐位置の中央値は約 90 トークンで、同じプロンプトならドラフターやリストが違ってもほぼ同じ位置で分かれる（例：151、84、135、167、60）。T>1 の verify と T=1 の数値差で、僅差の argmax が反転しているとみられる。M15 の「100% ビット一致」は、一部のプロンプトでしか成り立っていない。
- **テンプレート**：公式テンプレートは、think モードで system turn に `Reasoning effort is set to xhigh...` を自動で入れる（`reasoning_effort` の既定値は xhigh。medium では何も入らない）。自前 JA データ、DaoCloud、JonasLoos の system prompt もこれだった。M15 の 6 プロンプトの suite は system なしなので medium 相当で、学習データ（xhigh）とずれている。
