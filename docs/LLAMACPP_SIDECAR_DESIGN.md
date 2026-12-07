# llama.cpp サイドカー設計: QSA indexer と DFly2 を別ファイルで読み込む

> **アーカイブ注記（旧設計メモ）:** 本文書はサイドカー実装着手時点（2026-12-05）の設計原案（3 分割パッチ案 `P1`–`P3`・F32 Indexer 試算など）です。最終出荷版は **Phase 6c 最終仕様**（`5 層 [47, 51, 55, 59, 63]`、`gamma=6`、`48,128` 語 `d2t` ショートリスト、`dfly2.*` KV メタデータ＋接頭辞なし `blk.{i}.*` GGUF テンソル）に基づき、**Patches `0001`–`0020`** として [`kuraneko1/llama.cpp-qsa-sidecar`](https://github.com/kuraneko1/llama.cpp-qsa-sidecar)（配布 GGUF・`Q8_0` Indexer を含む: [`higa2515/Qwen3.8-27B-QSA-DFly2-GGUF`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2-GGUF)）で公開済みです。現行モデル仕様と実測ベンチマークは [`ARCHITECTURE.md`](ARCHITECTURE.md) および [`EVALUATION.md`](EVALUATION.md) を参照してください。

- 作成: 2026-12-05
- 対象: 本家 llama.cpp `b13004`（`a105b19`）に当てるパッチ（最終公開版は Patches `0001`–`0020`）
- 位置づけ: [`ENGINE_DESIGN.md`](ENGINE_DESIGN.md) は fork（Qwen3.8-27B-QSA-llama.cpp）への組み込みを前提にした旧設計。llama.cpp に関してはこの文書が置き換える。

---

## 1. 目的と範囲

**目的**: マージ済みの QSA GGUF でなくても、普通の Qwen3.8-27B GGUF に QSA と DFly2 を足して使えるようにする。

```sh
llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf \
  --qsa-indexer qsa-indexer-v2.gguf \
  -md dfly2-p6c-Q8_0.gguf --spec-type draft-dfly2
```

- 本体: 任意の Qwen3.8-27B GGUF（unsloth などの量子化版）。MTP 層あり（65層）と、なし（64層）の両方に対応する。
- 別ファイル1: QSA indexer GGUF。どの量子化の本体にも共通で使える。
- 別ファイル2: DFly2 GGUF。
- 従来のマージ済み QSA GGUF も、そのまま読めること。
- **全世代最適化**: NVIDIA Volta（sm_70）から Blackwell（sm_120）までを同じコードで動かし、速くする。特定の世代専用のカーネルは作らない（§5）。
- **V100 向けに書いたもの（IKISUGI/Strata、fork のカーネル、V100 の都合で選んだ型）を、全世代版の土台にしない**（§5、§6）。

**範囲外**: IKISUGI エンジン。AMD / Metal / Vulkan の最適化（標準の ggml 演算の組み合わせなので動く可能性はあるが、検証対象にしない）。学習側の変更。

---

## 2. 本家に既にある土台（b13004 で確認）

| 機能 | 本家の場所 | この設計での使い道 |
|---|---|---|
| Qwen3.8 本体と MTP | `src/models/qwen35.cpp` | ターゲット本体 |
| QSA の部品（indexer キャッシュ、ブロック選択、選んだ部分だけの attention） | `src/models/qwen4exp.cpp` の `build_inp_kpool` / `build_qsa_sel` / `build_attn_qsa`、`src/llama-memory-hybrid-idx.*` | qwen35 で QSA を動かす（P2） |
| 選んだ KV 行だけを読む Flash Attention | `ggml_flash_attn_ext_rows`（`src/llama-graph.cpp`） | DFly2 がターゲットの KV を読むとき |
| ターゲットの KV キャッシュを共有するドラフト | Gemma4Assistant（`share` コールバック、`mem_other`、`ctx_other`） | DFly2 の層をターゲットの層に対応づける |
| ターゲットの隠れ状態をドラフトへ渡す | `h_nextn` デバイスバッファ、`llama_set_ctx_state_src` | 最終隠れ状態の受け渡し |
| ブロック単位で下書きするドラフト | `src/models/dflash*.cpp`、`common/speculative.cpp` | DFly2 ドライバの雛形 |
| 下書き語彙の対応表 | `src/models/eagle3.cpp` の `d2t` | 48k 語彙 |
| Flash Attention の F32 累積 | `build_attn_mha` の `ggml_prec_set_acc(cur, GGML_PREC_F32)` | 既定で F32 |

本家の QSA（qwen4exp 用）と私たちの v2 indexer の違いは1点だけである。v2 は、トークンごとの indexer キーに先に RMS 正規化（`k_norm.pre_weight`）をかけてから、ブロックで平均する。それ以外（ブロック平均 → 正規化 → RoPE、ヘッドごとの ReLU した内積の和、上位ブロック＋末尾の未完成ブロック）は同じ考え方である。細部の一致は §7 のテストで確認する。

---

## 3. ファイル形式

### 3.1 QSA indexer GGUF（F32、約210MB）

- `general.type = "adapter"`、`adapter.type = "qsa_indexer"`
- 設定（KV）
  - `qwen35.attention.indexer.head_count = 4`
  - `qwen35.attention.indexer.key_length = 128`
  - `qwen35.attention.indexer.top_k = 2048`（2048トークン = 512ブロック）
  - `qsa.block_size = 4`
  - `qsa.layers = [3, 7, 11, ..., 63]`（16層）
  - `qsa.indexer.version = "v2"`
  - 照合用: `qsa.target.architecture = "qwen35"`、`qsa.target.embedding_length = 5120`、`qsa.target.n_layer_trunk = 64`
  - 出どころ: `qsa.source.repo`、`qsa.source.sha256`
- テンソル（16層 × 5本、すべて F32。名前はマージ済み GGUF と同じ）

| テンソル | 形 |
|---|---|
| `blk.{L}.indexer.q_proj.weight` | [5120, 512] |
| `blk.{L}.indexer.k_proj.weight` | [5120, 128] |
| `blk.{L}.indexer.q_norm.weight` | [128] |
| `blk.{L}.indexer.k_norm.pre_weight` | [128] |
| `blk.{L}.indexer.k_norm.weight` | [128] |

- 正規化の重みは、マージ済み GGUF と同じく `1 + w` を F32 で計算してから保存する（§6 N3）。
- `compress_ratios` はファイルに固定長で持たない。読み込み時に `qsa.layers` と `qsa.block_size` から、本体の層数（64 か 65）に合わせて作る。MTP 層には indexer を付けない（密な attention のまま）。

### 3.2 DFly2 GGUF

- `general.architecture = "dfly2"`
- 設定（KV）
  - 構造: `dfly2.paired_layers = [47, 51, 55, 59, 63]`、`dfly2.gamma = 6`、`dfly2.causal_attn = true`、`dfly2.context_corr_layer = 4`、`dfly2.fusion_mode = "broadcast"`
  - attention: `head_count = 24`、`head_count_kv = 4`、`key_length = 256`、`rope_dim = 64`、`output_gate = true`
  - FFN: `feed_forward_length = 17408`、`rms_eps = 1e-6`
  - conf head: `dfly2.confidence.enabled = true`、`semantics = "conditional"`、`input_norm = "l2"`
  - 語彙: `dfly2.draft_vocab_size = 48128`
  - 照合用: `dfly2.target.architecture = "qwen35"`、`embedding_length = 5120`、`vocab_size = 248320`
  - 出どころ: `dfly2.source.run = "dfly2-p6c-angelspec-v2"`、`step = 3100`、`sha256`
- 埋め込み（`token_embd`）、出力層（`output`）、最後の正規化（`output_norm`）は入れない。ターゲットのものを `ctx_other` から借りる。

| 学習時の名前（safetensors） | GGUF の名前 | 形 | 保存型 |
|---|---|---|---|
| `mask_emb` | `mask_emb` | [6, 5120] | F32 |
| `inj_norm_emb.weight` / `inj_norm_hid.weight` | `inj.norm_emb.weight` / `inj.norm_hid.weight` | [5120] | F32（1+w） |
| `inj_proj.weight` | `inj.proj.weight` | [5120, 10240] | 行列 |
| `inj_gate` / `inj_mask_gate` | `inj.gate` / `inj.mask_gate` | [5120] | F32 |
| `layers.{i}.input_layernorm.weight` | `blk.{i}.attn_norm.weight` | [5120] | F32（1+w） |
| `layers.{i}.self_attn.q_proj.weight` | `blk.{i}.attn_q.weight`（q と出力ゲート） | [12288, 5120] | 行列 |
| `layers.{i}.self_attn.k_proj` / `v_proj` | `blk.{i}.attn_k.weight` / `attn_v.weight` | [1024, 5120] | 行列 |
| `layers.{i}.self_attn.o_proj.weight` | `blk.{i}.attn_output.weight` | [5120, 6144] | 行列 |
| `layers.{i}.self_attn.q_norm` / `k_norm` | `blk.{i}.attn_q_norm.weight` / `attn_k_norm.weight` | [256] | F32（1+w） |
| `layers.{i}.post_attention_layernorm.weight` | `blk.{i}.ffn_norm.weight` | [5120] | F32（1+w） |
| `layers.{i}.mlp.gate_proj` / `up_proj` / `down_proj` | `blk.{i}.ffn_gate` / `ffn_up` / `ffn_down` | [17408, 5120] / [5120, 17408] | 行列 |
| `correction.norm_h` / `norm_e` | `corr.norm_h.weight` / `corr.norm_e.weight` | [5120] | F32（1+w） |
| `correction.swiglu_gate` / `swiglu_up` / `swiglu_down` | `corr.swiglu_gate` / `swiglu_up` / `swiglu_down` | [5120, 10240] / [5120, 5120] | 行列 |
| `correction.q_proj` / `q_norm` | `corr.q_proj.weight` / `corr.q_norm.weight` | [6144, 10240] / [256] | 行列 / F32（1+w） |
| `correction.k_blk_proj` / `v_blk_proj` / `k_blk_norm` | `corr.k_blk_proj` / `corr.v_blk_proj` / `corr.k_blk_norm` | [1024, 5120] / [256] | 行列 / F32（1+w） |
| `correction.block_gate.weight` / `block_gate_bias` | `corr.block_gate.weight` / `corr.block_gate_bias` | [24, 10240] / [24, 16] | 行列 / F32 |
| `correction.o_proj.weight` | `corr.o_proj.weight` | [5120, 6144] | 行列 |
| `confidence_head.proj.weight` / `bias` | `conf.proj.weight` / `conf.proj.bias` | [1, 5120] / [1] | F32 |
| （`draft_vocab_48k_v2.txt`） | `d2t` | [48128] | I32 |

- 「行列」は、BF16（原本）、Q8_0（全世代向けの既定）、Q4_K の3種類で配布する。FP16 版は作らない（§6 N5）。
- `F32（1+w）` は、zero-centered RMSNorm の重み w を `1 + w` に畳み込んで F32 で保存する、という意味である。DFly2 の正規化はすべて zero-centered（`model.py` の `ZeroCenteredRMSNorm`）であることを確認済み。畳み込みの丸め方は §6 N3 に従う。
- `attn_q` の中の q とゲートの並び順は、変換スクリプトを書く前に `model.py` で確認する。

---

## 4. パッチ構成

パッチは3本に分ける。順に当てられ、それぞれ単独でテストできるようにする。本家に出せる形を保つ。

### P1. 別ファイルの読み込み（モデルを問わない汎用の仕組み）

- `llama_model_params` に別ファイルのパスの一覧を足す。CLI は `--qsa-indexer FILE`（内部では汎用の別ファイル読み込みとして扱う）。
- `llama_model_loader` で、本体を開いたあとに別ファイルを追加のファイルとして開く（分割 GGUF と同じ扱い）。
  - テンソルを `weights_map` に足す。本体と同じ名前があればエラーにする（マージ済み GGUF に indexer を重ねた場合も含む）。
  - 設定は、`adapter.type` ごとに許可したキーだけを本体に重ねる。
  - 照合用の設定を本体の hparams と比べ、合わなければ、どこが合わないかを書いたエラーで止める。
- 読み込み後は、マージ済み QSA GGUF を読んだ場合と同じ状態になる。今の graft スクリプトがファイルを書き換えてやっていることを、実行時にやる形である。
- indexer のテンソルは、その層と同じデバイスに置く（層分割や部分オフロードでも同じ）。mmap も本体と同じ扱いにする。

### P2. qwen35 で QSA を動かす

- `load_arch_hparams`: indexer の設定を「任意」で読む。あれば QSA を有効にする。
- `load_arch_tensors`: indexer の5本のテンソルを「無くてもよい」で作る。`k_norm.pre_weight` もここで作る。
- メモリ: qwen35 で indexer があれば `llama_memory_hybrid_idx` を使う。本家では今、Qwen4exp と Kimi-K31 だけが使っている。
- 計算: qwen4exp の QSA の部品を共通の関数に切り出し、qwen35 の16層から呼ぶ。v2 用に「キーの先行正規化」をオプションとして足す。
- 選択の規則は PyTorch の参照実装（`higa2515/Qwen3.8-27B-QSA-BF16` の `indexer.py` / `modeling_qsa.py`）に合わせる。
  - 完全に観測済みのブロックから、スコア上位 512（= ceil(2048/4)）個を選ぶ。
  - クエリ自身のブロックは常に読む。
  - ブロックの数が 512 以下なら、実質的に全部を読む。
- 画像や動画を含むリクエストは、参照実装と同じく密な attention にする（`multimodal_policy = dense`）。シーケンス単位で切り替えるのが難しければ、少なくとも黙って QSA を当てないこと。
- indexer のキーのキャッシュの型は F32 を既定にする（§6 N1）。fork が使っている型と、F16 にした場合の差を測ってから変える。
- `--qsa-dense` は最初の版では作らない（2026-12-05 決定）。

### P3. DFly2 本体

**構成**
- 新しいアーキテクチャ `dfly2` を足し、`-md` で読み込む。`ctx_other`（ターゲットのコンテキスト）を必須にする。
- 投機デコードの新しい種類 `COMMON_SPECULATIVE_TYPE_DRAFT_DFLY2`（`--spec-type draft-dfly2`）を足す。ドライバは DFlash を雛形にする。受理するかどうかの判定は本家のものをそのまま使い、greedy とサンプリングの両方に対応する。

**KV の共有**
- ドラフトの KV キャッシュは、ターゲットの attention キャッシュの「ビュー」にする（`mem_other`）。ドラフトの層 i をターゲットの層 `paired_layers[i]` に対応づける（`share` コールバック）。
- ターゲットのメモリは hybrid（GDN の再帰状態＋attention）なので、その attention 部分を取り出して渡せるように拡張する。Gemma4Assistant は iswa にしか対応していない。
- **ドラフトは共有キャッシュに書き込まない。** ドラフト自身の7トークン分（先頭＋空き6個）の K/V は、計算グラフの中だけで持つ。

**選択の共有**
- ターゲットのコンテキストに「選択を書き出す層」（= `paired_layers`）を設定できるようにする。
- その層で選ばれたセル番号（上位ブロック × 4 ＋ 末尾ブロック、約2051行）を、バッチの全行分デバイス上に残す。5層 × 最大8行で約330KB。
- ドラフトは、受理が止まった位置の行を読み、`ggml_flash_attn_ext_rows` の読み出し行として使う。

**最終隠れ状態**
- ターゲットで `llama_set_embeddings_nextn_dev(true)` を有効にし、ドラフトは `llama_set_ctx_state_src` でその行を読む。
- `h_nextn` が DFly2 の学習時の入力（最終層の出力で、最後の正規化の前）と同じものかは、実装の最初に確認する。

**1回の下書き（位置 A〜A+6 の7トークン、1グラフで完結）**
1. 先頭: ターゲットの `token_embd` から y_A の埋め込みを取る。空き6個は `mask_emb`。
2. 注入（broadcast）: `fused = inj.proj([norm_emb(x0); norm_hid(h_last)])`。先頭に `inj.gate * fused`、空き6個に `inj.mask_gate * fused` を足す。
3. 5層それぞれ: 正規化 → q（出力ゲート込み）/ k / v → q_norm / k_norm → RoPE（64次元、ターゲットと同じ方式）→ 読む先は「ターゲットの層 `paired_layers[i]` の選ばれた行」と「ブロック内7トークン（causal）」→ ゲート → 出力射影 → 残差 → FFN（SwiGLU）→ 残差。
   - 初版は、選ばれた行を集めてブロックの K/V とつなげ、1回の Flash Attention で計算する。部品が単純で、全世代で動く。速さが足りなければ、2回に分けて計算し LSE で合成する形に替える。
4. 補正: 空き1〜6を順に処理する。各空きで、ターゲットの `output_norm` と縮小した出力層で語彙のスコアを出し、argmax で選んだトークンを次の空きの入力にする。この順次処理もグラフの中で行う。順序と式は `model.py` の `rollout_autoregressive` を正とする。
5. 出力: 6トークン（`d2t` でターゲットの語彙番号に戻す）、空きごとの確率（サンプリング時の判定用）、conf head の受理確率。

**縮小した出力層**
- 初期化のときに一度だけ、ターゲットの `output` から `d2t` の48128行を取り出し、ドラフト側に置く。型はターゲットの出力層と同じ。出力層の計算が約5分の1になる。

**conf head**
- `conf.proj(L2正規化(h))` → sigmoid で、空きごとの条件付き受理確率を出す。累積がしきい値を下回った空きで下書きを打ち切る（`--dfly2-conf-min`）。

**変換と量子化**
- `convert_dfly2_to_gguf.py`: safetensors＋`config.json`＋語彙ファイルから GGUF を作る。§3.2 の表のとおり。
- `convert_qsa_indexer_to_gguf.py`: indexer の safetensors から GGUF を作る。
- `llama-quantize` を dfly2 に対応させる。量子化するのは2次元の行列だけ。

### P4（必要になった場合だけ）速度用のカーネル

§5 のルール2を満たすものだけを足す。候補は「選んだ行を集めて FA」の融合と、補正の順次処理の融合。

---

## 5. 全世代最適化の方針

- **ルール0: V100 向けに書いたものを、全世代版にしない。**
  - IKISUGI/Strata と fork（Qwen3.8-27B-QSA-llama.cpp）は V100 向けに書かれている。そこから次のものを持ち込まない。
    - カーネル（`ggml-cuda/qsa-attn*`、DFly2 の CUDA 実装など）
    - V100 向けの高速経路や起動条件
    - 環境変数のスイッチ
    - V100 に BF16 がないために選んだ型（FP16 のキャッシュや中間値など）
  - fork は「何を計算するか」（意味）の参照と、数値の比較相手としてだけ使う。
  - 「どう計算するか」は、本家の汎用部品と ggml の世代ごとの選択に任せる。
- **ルール1: P1〜P3 は既存の ggml 演算だけで組む。** `get_rows`、`mul_mat`、`flash_attn_ext(_rows)`、`rope`、`rms_norm`、`argmax`、`top_k` などである。世代ごとの速い実装（量子化行列積の MMQ/MMVQ、Flash Attention の wmma/mma/tile、cuBLAS）は ggml が GPU の世代を見て選ぶので、それに乗る。
- **ルール2: 新しいカーネルは ggml の演算として足す。** CPU 実装（正解）と CUDA 実装を持ち、CUDA 実装は Volta〜Blackwell の全部でビルドでき、動くこと。特定の世代だけの速い版を置く場合も、ほかの世代で動く汎用版を必ず持つ。`test-backend-ops` にテストを足す。
- **ルール3: 本家の既定のアーキテクチャ一覧（`70`〜`120a`）でビルドできること。** `build.sh` は `native` と全世代の2通りを用意する。
- **ルール4: グラフの形を変えない。** 下書き1回は1グラフで、ノード数を一定にする。CUDA Graph でまとめて実行できるようにするためである。
- **ルール5: 複数の世代で測る。**
  - V100（sm_70、V100 32GB (sm_70)）
  - RTX 4070 (sm_89)。12GB なので、27B は一部を CPU に逃がすか、小さい量子化で測る。
  - Modal 上の A100（sm_80）、H100（sm_90）、RTX PRO 6000（sm_120）
  - 速度の合否は、世代ごとに「同じ GPU での本家 MTP との比」で判定する。絶対値は世代で違うからである。

---

## 6. BF16 と FP16 の方針

この節の目的は、FP16 か BF16 かを選ぶことではない。

- 型とカーネルの選び方は、ggml の世代ごとの既定に任せる。
- こちらで固定するのは、参照実装の意味から必要な箇所（F32）だけにする。
- V100 の都合（BF16 がない）で決めた型を、全世代に持ち込まない（§5 ルール0）。

### 6.1 前提

- BF16 は指数8ビット（範囲は FP32 と同じ）、仮数7ビット。FP16 は指数5ビット（最大 65504、正規数の最小は約 6.1e-5）、仮数10ビット。BF16 から FP16 に変えると、大きい値は inf に、小さい値は 0 か非正規化数になる。
- Qwen3.8 と DFly2 の原本は BF16 である。ただし学習時は、教師もドラフターも行列積を FP8（torchao、行ごとのスケール）で計算していた（`run_meta.json` の `fp8_teacher` / `fp8_drafter`）。推論で BF16 や Q8_0 を使うのは、学習時より精度が高い方向なので問題にしない。Q4_K では受理長の差を測る。
- BF16 の速い演算（Tensor Core）は Ampere（sm_80）以降にしかない。Volta と Turing にはない。本家の cuBLAS 経路は、そういう GPU で BF16 の重みを大きいバッチで掛けるとき、F32 計算に切り替える。
- 本家の Flash Attention は F32 で累積する。一方、量子化した重みを大きいバッチで掛ける cuBLAS 経路は、明示しない限り F16 で計算する。
- 量子化行列積では活性化を Q8_1 に量子化し、そのスケールは FP16 で持つ。Q8_0 や Q4_K の重みのスケールも FP16 である。
- llama.cpp の GDN の再帰状態は F32 である。IKISUGI #4 で問題になった BF16 への丸めは、ここでは起きない。KV キャッシュの既定は F16 である。

### 6.2 ルール

- **N1:** 活性化、残差、正規化、softmax、indexer のスコア、top-k、conf head、受け渡す隠れ状態は F32 で持つ。
- **N2:** DFly2 と QSA 部分の行列積と attention は、`ggml_prec_set_acc(node, GGML_PREC_F32)` で F32 累積を明示する。全世代で共通にする。速度で問題が出たらノード単位で緩めるが、§7 の精度テストを通ったものだけにする。
- **N3: 正規化の重みは、学習時と同じ丸めで畳み込み、F32 で保存する。**
  - DFly2 の学習時の正規化は `out.to(x.dtype) * (1.0 + self.weight.to(x.dtype))` で、活性化が BF16 なので `1 + w` も BF16 で計算されていた。1 の付近の BF16 の刻みは 2⁻⁷（約 0.0078）なので、学習中のドラフターは「BF16 に丸めた `1 + w`」を見ていたことになる。
  - そこで DFly2 は `F32(bf16(1 + bf16(w)))` を保存する。F32 で `1 + w` を計算すると、学習時の値から最大で刻みの半分ずれる。
  - どちらが PyTorch の参照実装に近いかは、§7 の合格条件3で両方を比べて確定する。
  - QSA indexer は学習時から F32 なので、今の graft スクリプトと同じく F32 で `1 + w` にする。
  - どちらの場合も、FP16 で `1 + w` を計算しない。
- **N4:** ゲート、バイアス、`mask_emb`、conf head、1次元のテンソルは量子化せず F32 にする。
- **N5:** 配布する重みは BF16（原本）、Q8_0（全世代向けの既定）、Q4_K の3種類にする。FP16 版は作らない。作る場合は、変換時に範囲チェック（最大値が 65504 未満であること、0 や非正規化数になる値の割合）を通したものだけにする。
- **N6:** Volta と Turing で BF16 版を読むときは、本家の自動切り替えに任せる。読み込み時に、黙って FP16 に変換することはしない。
- **N7:** KV キャッシュは既定の F16 のままにする。ペア層（47〜63）の K/V の最大値を測り、FP16 に収まることを確かめる。Ampere 以降では `-ctk bf16 -ctv bf16` も試験の対象にする。
- **N8: FP16 を通る箇所を測る。** ターゲットとドラフトの各行列積の入力と出力の最大値を、14プロンプトと長文で記録する（`llama-eval-callback` 相当）。特に、SwiGLU の出力（`ffn_down` の入力）と、残差の値が大きいチャンネルを見る。65504 に近いものがあれば、その演算を F32 に固定する。
- **N9: 型ごとに一致を確かめる。** CPU の F32 を基準にして、CUDA の sm_70（BF16 なし）と sm_89（BF16 あり）で、出力の誤差、選ばれるブロックの一致率、greedy で選ぶトークンの一致を見る。同点のときは番号の小さい方を選ぶ、という規則を PyTorch 側と揃える。

---

## 7. 合格の条件

1. 本体＋indexer GGUF の結果が、同じビルドで読んだマージ済み QSA GGUF の結果と一致する（出力と、選ばれるブロック）。
2. indexer が選ぶブロックが、PyTorch の参照実装（BF16）とどれだけ一致するか。fork（Qwen3.8-27B-QSA-llama.cpp）とも比べる。
3. DFly2 に `model.py` と同じ入力（K/V、選択、最終隠れ状態）を与えて、出力の誤差と、greedy で選ぶトークンが一致する。
4. 14プロンプトでの受理長が、学習時の評価（τ 3.99。math 4.88 / code 4.39 / en 3.39 / ja 3.32）に近い。Q4_K_M と Q8_0 の本体の両方で測る。
5. 速度: 普通の生成、本家の MTP、DFly2 を、§5 の各世代で比べる。
6. greedy で、普通の生成と出力が一致するか。ずれた場合は、件数と理由を記録する。
7. §6 の N7 / N8 の測定で、FP16 の範囲を超える箇所がない（あれば F32 に固定したうえで再測定する）。

---

## 8. 進め方

| 段階 | 内容 | 担当 |
|---|---|---|
| 0 | 本家を `b13004` に固定。本体だけの場合と MTP を使った場合の速度、§6 N8 の最大値を先に測る | 私（計測） |
| 1 | P1＋P2、`convert_qsa_indexer_to_gguf.py` → 合格条件 1、2 | 実装・レビュー・実測 |
| 2 | `convert_dfly2_to_gguf.py`＋P3 → 合格条件 3〜7 | 実装・レビュー・実測 |
| 3 | 必要なら P4 | Sonnet High |
| 4 | パッチと `build.sh` を GitHub、GGUF を HF の新しいリポジトリに置き、モデルカードを書く | 私 |

---

## 9. 未決事項（すべて解決済み）

- ~~`--qsa-dense` は必要か~~ → **解決済み:** 最初の版では作らない方針どおり省略（2026-12-05）。QSA 無効化比較は `--qsa-indexer` 未指定のベース GGUF で直接測定可能（[`EVALUATION.md`](EVALUATION.md) §2）。
- ~~パッチの置き場所（推奨: GitHub の新しいリポジトリ）~~ → **解決済み:** [`kuraneko1/llama.cpp-qsa-sidecar`](https://github.com/kuraneko1/llama.cpp-qsa-sidecar)（Patches `0001`–`0020`、変換スクリプト `convert_dfly2_to_gguf.py` / `convert_qsa_indexer_to_gguf.py` / `scripts/qsa-strip-indexer.py` 同梱）にて公開。
- ~~indexer GGUF の公開先（推奨: DFly2 と同じ新しい HF リポジトリ）~~ → **解決済み:** [`higa2515/Qwen3.8-27B-QSA-DFly2-GGUF`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2-GGUF) にて QSA Indexer v2（`Q8_0` / `F32`）および DFly2（`Q4_K_M` / `Q8_0` / `BF16`）を同梱公開。
- ~~本家への提出を目指すか~~ → **解決済み:** 汎用 `ggml` op のみで構成した独立パッチ群（`0001`–`0020`）として [`kuraneko1/llama.cpp-qsa-sidecar`](https://github.com/kuraneko1/llama.cpp-qsa-sidecar) で保守・配布し、上流提案可能な粒度で管理。

---

## 10. 参考

- [`ARCHITECTURE.md`](ARCHITECTURE.md): DFly2 の式と構造
- `src/qsa_dfly2/model.py`: 参照実装（`forward_block`、`rollout_autoregressive`）
- Qwen3.8-27B-QSA-llama.cpp の `deploy/qsa27b-24gb/gguf_qsa_graft.py`: indexer のテンソル名と `1 + w` の扱い
- 本家 llama.cpp `b13004`: `src/models/qwen35.cpp`、`src/models/qwen4exp.cpp`、`src/models/gemma4-assistant.cpp`、`src/models/dflash*.cpp`、`src/models/eagle3.cpp`、`common/speculative.cpp`、`ggml/src/ggml-cuda/ggml-cuda.cu`（`ggml_cuda_mul_mat_cublas`）
