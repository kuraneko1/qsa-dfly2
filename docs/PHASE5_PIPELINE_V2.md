# Phase 5 学習パイプライン v2（`--data-mix v2`）

Phase 4 の online 蒸留パイプラインにあった、データと学習目標の不整合を直したもの。実装は [`src/qsa_dfly2/data_v2.py`](../src/qsa_dfly2/data_v2.py) と [`scripts/train_dfly2_online.py`](../scripts/train_dfly2_online.py) にある。`--data-mix v2` が新しい既定値で、Phase 4 は `--data-mix onpolicy` で再現できる。

## 直したこと

| # | Phase 4 の問題 | v2 での対処 |
|---|---|---|
| 1 | **文書の後半がプロンプトなしで学習されていた。** 文書を連結して 8,192 トークンごとに切り、余りを次の行の先頭に回していた。教師はその後半部分を、プロンプトのない状態で位置 0 から処理していた。トークンに占める割合は、JA の長さ分布で 35%、distill 系の長さ分布で約 52%（シミュレーション値） | **1 行に 1 文書だけ入れ、必ず冒頭から始める。** `--seq-len` で切り詰め、長さに応じたバケット（1K/2K/4K/8K/16K）に右パディングする。教師は causal なので、パディングより前の位置には影響しない |
| 2 | **前の文書が文脈に入っていた。** 教師の GDN 状態と QSA のブロック選択が、無関係な前の文書の影響を受けていた。そのため「プロンプトが短く、コンテキストがまだ小さい」本番の状況（JA 128t ベンチの状況）がほとんど学習されていなかった | 行の中には 1 文書しかないので、新しい会話と同じ状態になる |
| 3 | **テンプレートがずれていた。** Takenoko は `<|im_start|>role\n...` と手書きで組み立てていて、NoThink の `<think>\n\n</think>\n\n` がなかった。think の system 指示もなかった | **公式の `chat_template.jinja` と同じ形式で描画する。** think には既定の xhigh 指示が入り、NoThink では生成プロンプトが空の think ブロックで終わり、system turn はない。vLLM が作った自前 JA のプロンプト ID を **3,000/3,000 行で完全に再現**し、公式テンプレートとも **12/12 で文字列が一致**した |
| 4 | **アンカーの 15% が、モデルが生成していない位置だった。** user のプロンプトや Web テキストの位置を含んでいた。位置 64 より前のアンカーもなかった | **アンカーは生成トークンだけから取る。** アンカー自身とその後の γ 個のラベルが、すべて生成トークンである位置に限る。応答の最初のトークン（本番の最初の DFly2 ラウンド）から取り、重複なしでサンプリングする。1 行あたりのチャンク数は可変で、損失の正規化はステップごとに実際のチャンク数で行う |
| 5 | **生の Web テキストが 20% 混ざっていた**（fineweb、wikipedia。ターゲットの出力ではない） | 外した |
| 6 | **評価用の文書が学習にも入っていた。** val は学習ストリームの先頭から取っていたので、後の epoch で同じ文書が学習に回っていた | **文書のハッシュで約 1% を held-out にし、学習には一切入れない**（`--val-pct`）。val はその held-out 分だけから作る |
| 7 | **D-PACE の重みがデータのトークンを基準にしていた。** データの 85% は T=0.6 のサンプリング出力なので、greedy の verify で比べるトークン（教師の argmax）と一致しない位置がある | `--dpace-target teacher_argmax`（既定）。`data`（Phase 4 と同じ）と `overlap`（Σmin(p,q)：sampling 運用向け）も選べる。補助項として `--argmax-ce-weight`（既定 0。試すなら 0.1〜0.3）も追加した |
| 8 | **val の τ が実機より甘かった。** 確率的受理（Σmin(p,q)）を teacher-forcing で測っていた | **`greedy_tau` を追加した。** スロット k は「ドラフターの argmax == 教師の argmax」のとき受理とする。連鎖は「データのトークン == 教師の argmax」の間だけ続ける（そのときデータの prefix がそのまま greedy の prefix になる）。サンプリングで作ったデータでは途中で切れることがあるので、やや保守的な値になる。best.safetensors はこの値で選ぶ（`--select-metric`）。`--eval-draft-vocab` を渡すと、ドラフターの argmax をエンジンのショートリスト内に制限して測れる |

## データ構成（ドメインごと、行単位で均等に層別）

| ドメイン | ソース（重み） |
|---|---|
| ja | 自前 `ja-think-qwen38-27b`（0.6、clean 行のみ）、Takenoko NoThink（0.4） |
| code | whittle code、DaoCloud opencodeinstruct、meromorphic code（各 1.0）、JonasLoos code（0.5） |
| math | whittle math/gsm、meromorphic math（各 1.0）、JonasLoos math（0.5） |
| en | DaoCloud opb/chat/structured、meromorphic science/logic、whittle chat/longctx/agent/json（各 1.0）、JonasLoos chat（0.5）、ukisai（0.7） |

- **トークン ID がそのまま使えるソース**：自前 JA、whittle、DaoCloud、JonasLoos。生成時のトークン列と完全に一致する。
- **テキストからトークン化し直すソース**：Takenoko、meromorphic、ukisai。モデルは BPE の正規形ではない分割でトークンを出すことがあるので、文書によっては数トークンずれる。自前 JA で試すと、境界の形式は正規形と一致したが、文書全体が完全に一致したのは 40% だった。
- DaoCloud の aya（多言語）は外した。プロンプトが `--seq-len` を超えて生成トークンが残らない文書（ukisai や longctx の一部）は捨てる。

## 使い方

```bash
# まず CPU だけでデータを点検する（教師は不要）
python scripts/inspect_data_v2.py --tokenizer Qwen/Qwen3.8-27B --rows 200 \
    [--local-dir DATA] [--chat-template chat_template.jinja]
```

```bash
# 学習（G4）
python scripts/train_dfly2_online.py --data-mix v2 --seq-len 8192 \
    --anchors-per-seq 1024 --anchor-batch 128 --teacher-batch 2 \
    --dpace-target teacher_argmax --select-metric greedy_tau \
    --eval-draft-vocab configs/draft_vocab/draft_vocab_48k_v2.txt \
    --fp8-teacher --fp8-drafter --compile ...
```

- Colab の起動スクリプト `colab/launch_phase4_1pct.sh` は `DATA_MIX=v2` で切り替えられる（既定は Phase 4 再現の `onpolicy`）。`data_v2.py` もアップロードするように直した。`launch_phase3.sh` には `--data-mix onpolicy` を明示した。
- 自前 JA データセットは private なので、Colab では `HF_TOKEN` が必要。
- `--eval-draft-vocab` のファイルは `feat/draft-vocab-v2` ブランチにある。Colab には別途アップロードする。
- **16K にする場合**：`--seq-len 16384` にすると、JA think で切り詰めにより失うトークンが 8.2% から 1.0% に減る。ただし VRAM と教師の時間は増える。
- **教師の効率**：バケットの充填率は 0.69〜0.80 だった（手元のサンプルで測定）。詰め込み方式より教師の計算効率は約 25% 下がるが、これは正しさとの引き換え。

## 確認したこと（CPU のみ）

- 単体テスト：[`tests/test_data_v2.py`](../tests/test_data_v2.py) の 12 件を含め、全 19 件が通過（`PYTHONPATH=src pytest tests`）。
  - 確認した内容：テンプレートの形、think ブロックの分割、生成トークンだけのマスク、1 文書 1 行とバケット化、アンカーの開始位置、重複なしサンプリング、held-out の安定性、greedy 連鎖の数え方、D-PACE の基準と CE の切り替え。
- 実データ：手元に落としたサンプル（7 ソース）でストリームが流れること。train と val の分離。上記のテンプレート完全一致。
- `symtable` で未定義名がないことを確認。`--help` が動くことも確認。

## まだやっていないこと

1. **GPU での実行（最優先）**。27B の教師を使った学習ループは、まだ v2 で 1 ステップも回していない。最初に `--steps 20 --eval-every 10` 程度で、次を確認すること。
   - 速度（`t_T` と `t_D`）
   - VRAM
   - `greedy_tau` の初期値。Phase 4 の `best.safetensors` を `--init-weights` にしたときの値は、Z170 の実測値（full 語彙・th=0 で τ≈2.03）と近いはず
2. **教師を本番のターゲットに揃える**（FP8 W8A8 → Q4_K_M を dequant した重み）。まず top-1 一致率を測る（レビューの §4）。
3. **SpecZip のオフラインキャッシュ**（Step ③）。キャッシュの生成側でも `data_v2.build_domain_streams` の行をそのまま使える設計にしてある。
4. **ショートリスト空間での最終 fine-tune**（学習の最後の 10〜20%）。今入っているのは評価側の制限（`--eval-draft-vocab`）だけ。
5. **データの追加**：自前 JA NoThink の生成と、日本語のコード・数学のプロンプト。ただしその前に、生成スクリプトのスループットを直す（`RequestOutputKind.DELTA` と `max_tokens` の見直し）。
