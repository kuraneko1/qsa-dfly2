# Phase 4 G4 学習コードレビュー

対象は [`bd5d5ce`](https://github.com/kuraneko1/qsa-dfly2/commit/bd5d5ce2896e1b75aa01a2d195a39e952a10486f)。**判定は FIX-THEN-GO。** G4 を長時間確保する前に、QSA の参照位置、損失の勾配配分、応答境界、起動・完了条件を直したい。B=4 や FP8 の採否は、その後の同一サンプルでの比較で決められる。

4 ファイルとそこから呼ばれる RoPE・評価・保存関数を静的に確認した。CPU（NumPy）で QSA の参照集合、D-PACE 重み、RoPE の内積を検算し、ランチャーの dry-run 設定部で既定値を確認した。27B の重みは実行しておらず、G4 の速度、ピーク VRAM、実消費 CCU、学習後の τ は未測定。Phase 3/G4 の 10.5 秒/step・39.1 GiB と新コード/A100 の初回約 350 秒・定常 `t_D=4.5s` は、[依頼書](../REVIEW_REQUEST_PHASE4_G4.md)の異なる条件での測定値として扱った。以下の行リンクはレビュー時点に固定した。

## P0（致命的バグ・数学的誤り・OOM/精度劣化要因）

### 1. 教師が必ず残す現在ブロックが、ドラフターから欠ける

[train_dfly2_online.py L515–535](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L515-L535)、[train_dfly2_online.py L626–635](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L626-L635)、[fast_ops.py L36–55](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/fast_ops.py#L36-L55)。教師は row `A-1` で「観測済み完全ブロックの上位集合」と「同じ4トークンブロックのうち row まで」の和集合を取る。フックは indexer の valid を捨て、gather は top-k のトークンを `< A` で切るだけ。候補が少ないときは `-inf` の同順位から選ばれたブロックが偶然残り得る。長い prefix では現在ブロックが完全に抜け得る。例えば `A=4099`、上位512個がブロック0〜511なら、教師が見る4096〜4098の3個が全て欠ける。`A=4096` でも、直前の完全ブロックが上位外なら4092〜4095が欠ける。修正前後でこの2例を CPU の集合演算で確認した。[教師の選択処理](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-BF16/blob/main/modeling_qsa.py)・[indexer](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-BF16/blob/main/indexer.py)・[DFly2 §4 式(8)](https://arxiv.org/html/2611.34776v1#S4)

**修正案**。可能なら教師が実際に使った選択を受け取る。再構成する場合は、選ばれた値の有効性を保持し、固定幅を `(512+1)×4` とする。下はフックと gather の対応する抜粋。

```python
# フック内。invalid な同順位候補には -1 を保存
values, picked = scores.topk(kb, dim=-1)
captured_top[layer_idx] = picked.masked_fill(~values.isfinite(), -1).int()

# gather 内。top_blocks_fixed は [anchors, 512] に -1 でパディング済み
row = anchors.long() - 1
current = row // block_size
ranked = top_blocks_fixed.long()
# 現在ブロックは末尾でちょうど一度だけ加える
ranked = ranked.masked_fill(ranked == current[:, None], -1)
blocks = torch.cat((ranked, current[:, None]), dim=1)
offsets = torch.arange(block_size, device=blocks.device)
tok_idx = (blocks[..., None] * block_size + offsets).flatten(1)
valid = (tok_idx >= 0) & (tok_idx <= row[:, None]) & (tok_idx < seq_len)
# index_select では clamp した添字を使い、view の長さは tok_idx.size(1) を使う
```

照合は `A % 4 = 0,1,2,3`、有効ブロック数が512の前後、同点、上位と現在ブロックの重複で行う。教師の許可トークン集合と完全一致し、重複・未来トークンが0件であること。旧版の「直近4トークンを常に連結」も、ブロック境界をまたぐためそのまま流用できない。

### 2. LK の係数が逆向きで、D-PACE の平滑化も異なる

[fast_ops.py L71–87](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/fast_ops.py#L71-L87)、[fast_ops.py L98–124](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/fast_ops.py#L98-L124)、[model.py L431–475](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/model.py#L431-L475)。現状は重なり `a=Σ min(p,q)` が増すほど KL を強くする。さらに `a<0.25` では係数和が1を超える。LK 原著の式(5)は低い重なりで KL を重くし、整合するほど TV を重くする。`a=0.1 / 0.9` で現コードの KL 係数は `0.25 / 0.90`、参照式（η=3）は `0.741 / 0.067`。設定を `exact` に変えただけでも係数は直らない。[DFly2 式(12)](https://arxiv.org/html/2611.34776v1#S4)・[LK §4.2](https://arxiv.org/html/2602.23881v1#S4.SS2)・[AngelSpec の LK](https://github.com/Tencent/AngelSpec/blob/9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee/angelspec/models/ops/loss.py#L285-L298)

D-PACE の `cumprod → 逆向き累積和` と勾配停止は適切。現状の `max(q,0.5)` は低確率スロット間の違いを消す。参照式は `0.5+0.5q`。5スロットの正解確率を `[.1,.2,.3,.4,.5]` とすると、正規化後の最終スロットの重みは現状0.01754、参照式0.03732となった。[D-PACE §3.3](https://arxiv.org/html/2605.18810v1#S3.SS3)・[AngelSpec の位置重み](https://github.com/Tencent/AngelSpec/blob/9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee/angelspec/models/dflash.py#L85-L98)

**修正案**。全語彙の参照経路、top-k 経路、テスト用の `model.py` を共通化する。以下は AngelSpec と同様に各サンプル・各スロットで λ を計算する例。LK 原著のスロットごとのバッチ集約を採る場合は、チャンク分割に依存しないよう有効位置だけで `a` を集約する。D-PACE に渡すのは、現行どおり各予測スロットのラベルに対する生徒の全語彙確率 q(y)。同じブロック内で有効なラベルだけを集計する。

```python
accept = overlap.detach().float().clamp(0, 1)
kl_weight = torch.exp(-3.0 * accept)
slot_loss = kl_weight * kl + (1 - kl_weight) * tv

with torch.no_grad():
    smooth = dpace_alpha + (1 - dpace_alpha) * dpace_p.float()
    prefix = smooth.cumprod(dim=-1)
    weight = prefix.flip([-1]).cumsum(-1).flip([-1])
# 全スロット有効なら、下はブロック単位の式(12)
loss = ((weight * slot_loss).sum(-1) / weight.sum(-1).clamp_min(1e-6)).mean()
```

`topk=128` では教師だけを上位集合で再正規化し、生徒は全語彙で正規化する。仮に生徒＝教師でも、教師上位集合の確率質量が `m<1` ならコードの `TV=1-m, KL=-log(m)`。例えば2語 `[0.6,0.4]`、k=1 では全語彙の両損失が0でも近似は0.4と0.5108になる。これは独立した近似誤差で、語彙トップ128と QSA のコンテキストトップ512は別物。まず小バッチの全語彙で値・勾配を固定し、`k=V` の一致、128/256 の質量分位点、勾配方向、最終受理長の差を確認する。必要なら教師・生徒とも全語彙 logZ を使い、上位集合の外を「その他」1クラスにまとめる方法を比較する。これも尾部の内訳を捨てる近似である。

### 3. 応答アンカーを選んでも、その先の5ラベルが応答とは限らない

[train_dfly2_online.py L202–219](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L202-L219)、[train_dfly2_online.py L226–248](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L226-L248)、[train_dfly2_online.py L637–648](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L637-L648)、[train_dfly2_online.py L715–743](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L715-L743)。DaoCloud の `loss_mask[i]` と Whittle の `answer_start` は教師が生成した**トークン位置**を示す。一方、選ぶのは `mask[A]`、損失に入るのは `A+1…A+5`。応答末尾を選ぶと次の user や次文書に勾配が流れ、最初の応答トークンを予測する境界は集中サンプルから外れる。さらに pack が元会話 ID を落とすため、異なる会話を跨いだブロックや、前会話が教師の文脈に混入したサンプルを検出できない。[train_dfly2_online.py L185–219](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L185-L219)、[train_dfly2_online.py L251–277](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L251-L277)。[DaoCloud データカード](https://huggingface.co/datasets/DaoCloud/Qwen3.8-27B-Drafter-SFT)・[Whittle データ定義](https://huggingface.co/datasets/logic65/whittle-distill-qwen3.8-27b)

**修正案**。各系列に元トークンごとの会話 ID と mask の種類（応答・raw 全文・不明）を持たせる。以下は5スロット全てを使えるアンカーを選ぶ例。短い応答も残す場合は各スロットの valid を loss に渡し、境界以後の D-PACE prefix を打ち切って重みを再正規化する。15% の一様枠にも会話境界を適用する。

```python
# msk, doc_id は同じ系列上。A-1 の hidden、anchor、5ラベルを同一会話に限定
a = torch.arange(lo, len(msk) - gamma)
label = a[:, None] + torch.arange(1, gamma + 1)
same_doc = (doc_id[label] == doc_id[a - 1, None]).all(-1)
same_doc &= doc_id[a] == doc_id[a - 1]
uniform_pool = a[same_doc]
assistant_pool = a[same_doc & msk[label].all(-1)]
```

raw 全文には意図的な一様抽出を明示し、壊れた mask・未知のチャット書式は計数して隔離する。31/32個の閾値、応答長1/5/6、複数ターン、`<|im_end|>`、全 False、区切りのない pack、文書の途中から始まるチャンクで確認する。教師の GDN 状態と attention まで会話間で分離するには、個別 forward または両者が境界リセットに対応する pack が必要。アンカーの選別だけで教師の文脈混入は解消しない。

### 4. 中断・例外・前回の成果物でも「完了」し、VM を停止できる

[train_dfly2_online.py L659–665](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L659-L665)、[train_dfly2_online.py L852–898](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L852-L898)、[train_dfly2_online.py L106–117](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L106-L117)、[launch_phase4_1pct.sh L285–339](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/colab/launch_phase4_1pct.sh#L285-L339)。optimizer 更新前に `last_step` を進め、例外でも `finally` で `phase=done` を追記する。STOP も同じ記録になる。watcher は追記型ログに過去の `done` が一つでもあれば回収し、必須 SHA がなくてもサイズで検証を通す。Drive へのアップロード失敗は警告だけ。同じ既定 `RUN_ID` で再実行すると、古い best と古い manifest が互いに一致した場合にも成功する。ローカルの `resume_state.pt` と final は既定の Drive 回収対象外。

**修正案**。実行ごとの ID を metrics・manifest・保存先に通し、optimizer 成功後に `completed_step` を更新する。停止要求・例外・自然完走を分け、書き込み・回収に失敗した状態を残す。例えば以下の制御にする（`emit` は当該実行の状態記録）。

```python
except Exception:
    emit("failed", run_id, completed_step)
    raise
else:
    phase = "done" if completed_step == args.steps else "stopped"
    # done を出す前に保存・必須ファイルの upload 成功を確認
    persist_and_verify(run_id, completed_step)
    emit(phase, run_id, completed_step)
finally:
    stream.close()
```

watcher は現在の実行の最新レコード・予定 step・プロセス終了結果を照合し、今回の best の SHA-256 が1件存在して一致した後にだけ自動停止する。best が中間 step で選ばれるのは正常なので、最終完走 step と best 選択 step を別フィールドにする。最初の評価前に失敗、評価後に OOM、STOP、古い done 行、欠落 SHA、転送失敗をそれぞれ試せる。

### 5. 起動する計算予算が依頼より1,000 step 多い

[launch_phase4_1pct.sh L11–31](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/colab/launch_phase4_1pct.sh#L11-L31)、[launch_phase4_1pct.sh L47–61](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/colab/launch_phase4_1pct.sh#L47-L61)、[launch_phase4_1pct.sh L237–256](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/colab/launch_phase4_1pct.sh#L237-L256)。依頼書は1,500 step、実際の無指定 dry-run は **2,500**。同じ速度なら学習部分だけで約1.67倍の CCU を使い、cosine の進み方も変わる。**修正案**は既定を `STEPS="${STEPS:-1500}"` とし、dry-run に `teacher_batch`、`data_mix`、系列長と上限 token 数を表示すること。修正前に設定を検査するには `STEPS=1500 bash colab/launch_phase4_1pct.sh --dry-run` を使える。

### 6. 学習の制御画面に固定認証値が埋め込まれている

[launch_phase4_1pct.sh L273–282](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/colab/launch_phase4_1pct.sh#L273-L282)。全インターフェイスで待ち受ける WebUI に、ソースで共有される固定トークンを渡す。制御には学習停止も含まれる。**修正案**は既存値を失効し、起動ごとに秘密を生成して保護された経路で渡し、トンネルが同一ホストなら `--host 127.0.0.1` に限定すること。monitor 側も秘密を引数・ログに残さずに受け取れるようにし、ファイル権限とログ出力も合わせて直す。[monitor の認証処理](../scripts/monitor_webui.py)・[GitHub の認証情報失効ガイド](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository)

## P1（G4 学習効率・CCU コスパを改善する最適化）

**最初の比較条件**は同じ4系列・同じアンカー・同じ重みで、`teacher_batch=2, anchor_batch=128, anchors_per_seq=1024, chunk_blocks=64`。OOM や数値差の切り分けには小さい設定も使う。G4 の96 GB は GDDR7、仕様帯域は1,597 GB/s。依頼書の39 GiB台はある時点の allocated 値で、一時領域を含むピークや予約量を示さない。新しい構成の空き容量はこの値から外挿できない。[GPU 仕様](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/)・[train_dfly2_online.py L757–789](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L757-L789)

| 優先 | ボトルネックと変更案 | 短縮余地と採否の測り方 |
|---|---|---|
| 1 | **実効 Teacher batch**。[train_dfly2_online.py L343–355](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L343-L355)、[train_dfly2_online.py L548–577](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L548-L577)、[train_dfly2_online.py L685–705](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L685-L705)。グループに1本でも異長があると全て B=1 に戻る。raw は4,096〜8,192を通し、長い文字列の残りを捨てる。token 単位で余りを繰り越し、同長系列をグループ化し、元ドメインに結果を戻す。教師がパディングで dense に切り替わるため、ゼロ埋め＋mask を安易に採用しない。 | 全系列同長なら B=1/2/4 で4/2/1 forward。これは呼出数で、8K prefill のトークン当たり計算量はほぼ同じ。B=4 の速度優位は未確定。`B 実績×系列長` ヒストグラム、教師 tok/s、teacher・次の drafter backward を含むピークを比較。仮に旧10.5秒のうち6.8秒の教師が1.25倍速くなれば全体は約1.15倍。これは感度計算で、新G4の予測値ではない。[教師の dense 切替条件](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-BF16/blob/main/modeling_qsa.py) |
| 2 | **KV コピー**。[fast_ops.py L36–55](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/fast_ops.py#L36-L55)、[model.py L126–141](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/model.py#L126-L141)、[train_dfly2_online.py L626–640](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L626-L640)。BF16、A=128、4 KV heads、2,048位置、D=256 で K **片方**が512 MiB。K+V×3層で3 GiB/micro。32 micro で最終 gather 出力だけで **96 GiB/step**。さらに `index_select → transpose → contiguous` が中間結果を再コピーし、SDPA の直前にブロック KV を `cat` する。 | 直接 `[A,H,K,D]` に書く gather で、3層合計で約96 GiB/step の再レイアウト用の読み＋同量の書きを省ける計算。実 DRAM 転送はキャッシュで変わる。まず直接 gather、その後に選択済み index を受ける block-sparse attention を比較する。マスク、重複、勾配、端数アンカーの一致を先に検査。 |
| 3 | **RoPE**。[model.py L64–71](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/model.py#L64-L71)、[train_dfly2_online.py L617–640](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L617-L640)。固定周波数のテキストでは共通オフセットを0にすると、約半数の micro で生じる512 MiB/層の K 再構成を避けられる。θ・次元・配列順の一致は P2 参照。 | 現行寸法では期待約24 GiB/step の追加 K 出力書き込みを除去（読出しと中間演算は別）。オフセットを残す実験なら micro ごとの全 K 回転を避け、1系列に同じ Δ を与えて元 K を一度だけ回転する。block 用 cos/sin は教師由来の周波数で表を共有して gather。 |
| 4 | **GQA の実カーネル**。[model.py L129–141](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/model.py#L129-L141)、[model.py L241–251](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/model.py#L241-L251)、[model.py L277–287](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/model.py#L277-L287)、[model.py L328–337](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/model.py#L328-L337)。backbone と補正の context 側は `enable_gqa` を使う。24Q/4KV は条件を満たすが、bool mask・head_dim=256・stride・dtype・backward とインストール版で dispatch が決まる。短い6行の prefix と serving の slot 側には明示的な repeat が残る。 | 長い側で KV の6倍展開を避けられるかを profiler のカーネル名・allocation で判別。`sdpa_kernel` で候補を個別検査し、明示 repeat の参照経路と forward/gradient を比較。短い prefix の最適化は優先度が低い。[PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) |
| 5 | **語彙ヘッド**。[fast_ops.py L90–124](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/fast_ops.py#L90-L124)、[fast_ops.py L139–166](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/fast_ops.py#L139-L166)。top-k でも教師と生徒の `5120→248320` の全語彙投影は残り、生徒は FP32 の全語彙 logsumexp、教師は全語彙の topk を実行する。64 blocks×5＝320行で、片側 logits は BF16 約152 MiB、FP32 約303 MiB。チャンクの loss を加算して最後に backward するため、前チャンクが必要とする保存テンソルは残る。 | `chunk_blocks=16/32/64` で loss・有効 slot/s・ピークを比較。チャンク半減で単一一時テンソルは半分、学習ピーク全体の半減は保証されない。重複アンカーが多ければ、1系列で要求された教師位置を一意化し、分割投影して top-k 値・ID（必要に応じて正確な logZ）だけを再利用。さらに必要なら checkpoint/recompute や語彙タイル化した loss/backward を比較する。 |
| 6 | **同期・フック・コンパイル**。[train_dfly2_online.py L493–495](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L493-L495)、[model.py L409–428](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/model.py#L409-L428)、[train_dfly2_online.py L515–545](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L515-L545)、[train_dfly2_online.py L696–762](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L696-L762)。新しい `drafter(...)` は backbone＋補正をコンパイル経路に載せる。gather と大語彙 loss は外側。CUDA Event の回収は末尾だが `loss.item()` が32 micro 全てでホストを待たせる。教師 pre-hook は実 forward と別に K/V・indexer・全行 top-k を再計算する。 | `accum += loss.detach()` を GPU スカラーで行い、step 末に一度だけ読み出す。教師の実 forward から計算済み K/V・選択を出力し、可能なら必要な行だけを保持する。フックと Python 可変状態を抱えた `lm` 全体の compile は後回しにし、純粋で形状の揃う層を候補にする。 |

**コンパイルの損益分岐**。`mode="default", dynamic=False` は固定形状での比較候補。可変長の教師まで固定すると形状ごとの再コンパイルになり得る。train＋backward と eval/no-grad を別々にウォームアップし、`TORCH_LOGS=recompiles,graph_breaks` を確認する。`reduce-overhead` の CUDA graph は追加メモリ、`max-autotune` は探索時間も測る。初回差が仮に350秒なら、1,500 step で回収するには定常で **0.233秒/step 超**を節約する必要がある。再起動時は同じ SM・PyTorch・Triton・設定でキャッシュを再利用し、転送込みの cold/warm wall time を記録する。[PyTorch compile cache](https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html)

**FP8 は教師とドラフターを個別に判定する**。[fast_ops.py L169–207](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/fast_ops.py#L169-L207)、[train_dfly2_online.py L432–447](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L432-L447)、[train_dfly2_online.py L476–497](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L476-L497)。教師は `lm` の Linear を動的 W8A8 に変換し、共有出力 head は事前に保持した BF16 重みを使う。ターゲットが FP32 維持を指定する `_qsa_indexer` まで一括変換の対象になり得る。indexer を除外し、正規化・GDN の高精度経路は対象モデルの要件を保つ。ドラフターは16整列の Linear を変換し、出力24の block gate は除外される。FP8 は GEMM の選択であり、optimizer の更新精度は別途確認する。BF16 パラメータ＋fused AdamW の小さい更新が丸められる割合を測り、必要な場合だけ FP32 master/state を比較する。[torchao 教師量子化](https://docs.pytorch.org/ao/stable/api_reference/generated/torchao.quantization.Float8DynamicActivationFloat8WeightConfig.html)・[ドラフター学習設定](https://docs.pytorch.org/ao/stable/api_reference/generated/torchao.float8.Float8LinearConfig.html)

`cc >= (8,9)` と変換関数の成功だけでは G4 の forward/backward や実際の変換範囲までは分からない。A100 の teacher fallback は INT8 weight-only でも True を返す。run_meta は変換前の要求フラグを記録する。実モード・変換層数・カーネル・torch/CUDA/torchao/FLA/Transformers/モデル revision を記録し、部分変換後の例外なら既知の重みから再構築する。セットアップが明示的に入れるのは FLA で、torchao の有無とバージョンは VM に依存する。固定入力で BF16/BF16 → FP8/BF16 → BF16/FP8 → FP8/FP8 を比較。BF16 教師との logit KL、top-1・index 集合の一致率、drafter の有限勾配・更新量・τ を取り、配備精度の教師でも確認する。両経路を一度に変えると精度差の原因を特定できない。

**G4 の試走と CCU 集計**。同一の入力リプレイで B=1/2/4 を先に比較し、勝った B で `anchor_batch=64/128/256` を比較する。`anchors_per_seq` はこの間1,024に固定し、512と1,024の比較は学習量の実験として別に行う。各形状をウォームアップ後、例として20 step以上で p50/p95・教師/ドラフター/optimizer/データ待ち・実系列長・教師 tok/s・有効ラベル/s を取る。各候補で `reset_peak_memory_stats()`、`max_memory_allocated()`、`max_memory_reserved()` とデバイス空きメモリを記録し、評価と初回 optimizer step を含めて余裕を見る。[train_dfly2_online.py L650–652](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L650-L652) の床除算は非整除時にアンカーを捨て、指定数が batch 未満なら過剰処理するので、固定形状比較では正の整数と割り切れを検証する。

最終指標は **同じ検証受理長に到達するまでに消費した CCU**。補助指標は実教師 token/CCU、有効 draft slot/CCU。Colab の実消費差分を使い、確保後セットアップ、compile、評価、保存、転送待ちも分母に含める。なお Teacher グループ内の各サンプルは batched tensor の view で、最後のループ変数も残る。次の教師 forward のピークが高ければ、使い終えた view まで解放して再計測する。学習部の `dt` は当該 step 後の eval・保存を含まない。[train_dfly2_online.py L774–801](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L774-L801)、[train_dfly2_online.py L852–877](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L852-L877)。再開時には optimizer checkpoint を永続化する価値と転送 CCU も計る。既存セッション再利用の判定は65 GiB以上だけなので、G4 比較では GPU 名・CC=(12,0)・実メモリを記録する。複数の確保要求の競合や監視通信の連続失敗も余分な CCU の原因となる。実行ごとの所有セッションだけを識別し、失敗通知と期限付き回収を設ける。[launch_phase4_1pct.sh L93–165](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/colab/launch_phase4_1pct.sh#L93-L165)、[launch_phase4_1pct.sh L285–343](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/colab/launch_phase4_1pct.sh#L285-L343)。

## P2（学習手法・ハイパーパラメータ・データ設計）

### 論文から引き継げる部分と、この実装で検証する部分

DFly2 v1 の §4・§5.1・表5は、教師を凍結して paired layer の選択と KV を使い、γ=5 の各予測分布を1段階で蒸留する。学習は DFly-SFT の989,861会話・7.42B token・10ドメイン、上限32K、global batch 256、Muon、3 epoch。80/20、応答85%、ランダム262Kオフセット、top-128、今回の AdamW/LR は、この QSA 移植の選択である。論文の長文評価は実際の長い文脈で行う。[DFly2 v1 §4・§5.1](https://arxiv.org/html/2611.34776v1#S5.SS1)

3層 `[51,55,59]` と γ=5 は妥当な出発点。Phase 0 の16K/32Kでこの3層の slot 5 の index スコア質量カバー率は概ね91〜94%。この値は参照位置選択の指標で、τ は別途必要。GQA の post-RoPE K と V の直接共有、Dense SwiGLU、凍結 head は本ターゲットへの適応。アンカー `y[A]`、hidden/top の row `A-1`、teacher hidden `A…A+4` とラベル `A+1…A+5` の時間対応は正しい。backbone のブロック入力は anchor＋学習 mask だけで、正解の直前トークンは並列補正にだけ入る。[model.py L381–428](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/model.py#L381-L428)、[model.py L263–296](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/model.py#L263-L296)、[train_dfly2_online.py L614–647](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L614-L647)。[Phase 0 集計](PHASE0_COVERAGE_RESULTS.md)

補正が使う context は `ctx_ks[-1]` 固定。既定の `context_corr_layer_idx=2` と3層では一致するが、層を変える実験で設定が無視される。設定値を参照し、同じ previous tokens を与えた `forward_parallel` と5回の `forward_slot` の logits、eager と compile の損失・勾配を比較してから serving へ移す。[model.py L33–38](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/model.py#L33-L38)、[model.py L299–344](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/model.py#L299-L344)、[model.py L420–428](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/model.py#L420-L428)。

### 「80/20」「4ドメイン均等」「応答85%」の分母を定義する

| キュー | 現在の投入スケジュール（生成器が yield する単位） | 分布への影響 |
|---|---|---|
| math | Whittle 全 kind 4回、OpenR1 1回 | Whittle の math/gsm 絞り込みがなく、code/chat/agent も入る。 |
| code | DaoCloud の source を文字列で絞り3回、Whittle 全 kind 1回 | 両方ともベース Qwen の生成側。QSA 長文枠は0%。 |
| en | DaoCloud 全 source 4回、FineWeb-Edu 1回 | DaoCloud は多言語・コードを含み、code キューとも元データを共有。 |
| ja | Takenoko 非思考型チャット4回、日本語 Web/Wiki 1回 | 非思考回答の coverage には適切。推論トレースの比率は他ドメインと異なる。 |

[train_dfly2_online.py L175–182](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L175-L182)、[train_dfly2_online.py L284–329](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L284-L329)。全件が通り各ドメイン1系列ずつなら、生成データの名目比は `(0.8+1+0.8+0.8)/4=85%`、QSA 枠は15%。実際は worker が短い系列を破棄し、長い系列を切り捨てるため、採用件数比・token 比・有効 slot 比はそれぞれ変わる。さらに4ドメインの二次データが同じ周期に集中し、最初の3件/ドメインを使う既定 val は、無棄却なら二次データを含まない。OpenR1、FineWeb 等はコーパス上の prefix、DaoCloud 等は **元の Qwen3.8-27B が生成した** prefix。QSA 教師が全件をオンライン forward しても、prefix の生成器は変わらない。長文で QSA 固有の受理長が目的なら、凍結した配備用 QSA 自身の rollout を独立に評価し、一部を訓練に加える比較が必要。[DaoCloud](https://huggingface.co/datasets/DaoCloud/Qwen3.8-27B-Drafter-SFT)・[Whittle](https://huggingface.co/datasets/logic65/whittle-distill-qwen3.8-27b)・[Takenoko](https://huggingface.co/datasets/Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K)

推奨は、まず採用後の**系列数**で4ドメインと80/20を定義し、各系列を可能な限り同じ token 数に揃えること。code に長文コード枠を置くか、他キューで20%を補うかを明記する。Whittle は非空の `source` が `kind` を隠す現行の検索を避け、実際の `kind`（math/gsm/code 等）で振り分ける。DaoCloud は `primary_id`、他は元会話・episode ID を使って **pack より前に** train/val を排他的に分割する。stream の seed が異なってもレコード重複は防げない。source/role/言語/think 有無、入力・採用・棄却数、実 token/slot 数、系列内の元文書数と真の prefix 長を記録する。[train_dfly2_online.py L193–215](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L193-L215)、[train_dfly2_online.py L336–364](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L336-L364)、[train_dfly2_online.py L584–605](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L584-L605)。

応答枠は既定で `int(128×.85)=108`。残る20個も応答を引けるため、実応答アンカー率は候補中の応答率を `f` として `108/128+(20/128)f`（候補32個以上の場合）。復元抽出で同じ位置も重なる。候補32個未満なら全て一様。ヘッダーが見つからない場合や mask が欠けた場合は全 True なので、raw と解析失敗が統計上区別できない。初期値として85%を試してよいが、母集団・不足時の方針を決め、実応答 slot 率・重複率をドメイン別に測る。短い応答は不足時だけ復元抽出、十分な候補では系列単位で無復元抽出も比較する。[train_dfly2_online.py L206–219](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L206-L219)、[train_dfly2_online.py L226–248](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L226-L248)、[train_dfly2_online.py L717–730](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L717-L730)。

Takenoko の回答に `<think>` がないこと自体は問題にならない。判定は `<|im_start|>assistant\n` と end に依存する。手組みテンプレートが配備 tokenizer の `enable_thinking=False` の実際の列と一致するかを、役割境界・空の思考タグ・特殊 token の重複まで ID 単位で比較する。DaoCloud の既存 mask は正規入力として使い、Whittle の `0 <= answer_start <= len(ids)`、mask の真偽値・長さ、語彙 ID と tokenizer revision を検査する。worker の例外無視、永続リトライ、無期限の queue 待ちは、フィルタ不一致で教師をアイドルのまま課金させる。キューにタイムアウトを付け、ドメイン別の最終供給時刻・例外・通過件数を表示する。モデルを載せる前に全入力元から小片を検査するとよい。[train_dfly2_online.py L169–172](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L169-L172)、[train_dfly2_online.py L193–223](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L193-L223)、[train_dfly2_online.py L251–280](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L251-L280)、[train_dfly2_online.py L336–367](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L336-L367)。

### RoPE オフセットは固定周波数なら相殺される

[train_dfly2_online.py L519–529](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L519-L529)、[train_dfly2_online.py L617–640](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L617-L640)、[model.py L59–71](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/model.py#L59-L71)、[model.py L122–129](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/src/qsa_dfly2/model.py#L122-L129)。フックは `k_norm(k_proj(h))` を教師の cos/sin で回して `K_t=R(t)k` とする。オフセット分だけ追加した `R(Δ)K_t=R(t+Δ)k` は正しく、元の位置での回転をもう一度掛ける誤りはない。ブロック側の Q/K も `R(j+Δ)` なので、同じ周波数なら `(R(j+Δ)q)ᵀ R(t+Δ)k=(R(j)q)ᵀ R(t)k`。V と非回転次元はそのまま。公開 text config の default RoPE、θ=10⁷、64/256次元はヘルパーの既定値と一致し、テキストで各 M-RoPE 軸が同じ位置を取る条件に合う。[RoPE ヘルパー](../scripts/train_dfly2.py#L133-L142)・[教師 config](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-BF16/blob/main/config.json)

CPU の倍精度例（64次元、t=73、j=158、Δ=250,000）で内積の差は約 `1.1e-12`。実装では教師 K と回転表が BF16 なので丸め差が加わる。ハードコードの θ、将来の RoPE scaling、異なる position IDs、画像の複数軸ではこの前提を再確認する。教師自身の表・元 K と直接計算した shifted K を G4 で比較し、`Δ=0/大` の drafter logits を BF16 再計算のばらつきと照合する。**初期推奨は `MAX_POS_OFFSET=0`**。一様なシフトは相対距離、indexer の候補数、教師が読んだ8K文脈を変えない。長距離挙動の評価には実16K/32K以上を使い、8K/16K/32Kの長さ別バケットは教師のメモリを測りながら段階導入する。

### Warm start と1,500 step で評価できること

| 予算 | 教師入力トークン上限（4系列すべて8,192） | 抽出アンカー | draft の予測 slot（重複込み） |
|---|---:|---:|---:|
| 指定の1,500 step | 49,152,000 | 6,144,000 | 30,720,000 |
| 既定の2,500 step | 81,920,000 | 10,240,000 | 51,200,000 |

[train_dfly2_online.py L650–652](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L650-L652)、[train_dfly2_online.py L685–694](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L685-L694)、[train_dfly2_online.py L764–789](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L764-L789)、[launch_phase4_1pct.sh L10–35](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/colab/launch_phase4_1pct.sh#L10-L35)。1,500 step は7.42Bコーパスの最大約0.66%（1周を分母）、7.5K/系列なら約45M。カウンターは読んだ系列長の合計であり、重複排除済み token 数ではない。1024アンカーは同一 context から多数の相関した教師信号を得る設定で、独立した4,096会話/step にはならない。

- **設定案**。Phase 3 の best を起点に `LR=8e-5`、warmup 80/1,500（5.33%）、cosine 終端 `8e-6`、clip 1.0、AdamW/WD 0.01 は小規模継続学習の比較基準として妥当。明示した初期ファイルが欠ける場合は即時エラーとし、コピー元 manifest の SHA・best 選択 step・config を照合する。`best.safetensors` というファイル名だけでは step 650 由来を確認できない。今回は optimizer を新規に始める warm start。修正済み loss に切替後、最初の100〜200 step で同じ重みから `4e-5 / 8e-5` の短い比較を行う。[train_dfly2_online.py L480–507](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L480-L507)、[train_dfly2_online.py L667–677](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L667-L677)、[launch_phase4_1pct.sh L201–224](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/colab/launch_phase4_1pct.sh#L201-L224)。
- **τ の読み方**。現メトリクスは teacher-forced な各 slot の全語彙 overlap から `1+Σ cumprod(overlap)` を算出する T=1 の代理値。学習 τ は最後の micro の先頭32個（応答候補があれば集中枠のみ）、評価は昇順128個から先頭64個を評価するので、後者は長文の後半を系統的に落とす。評価アンカーを上下全域から固定数だけ取り、全件を分割集計する。応答境界と QSA 選択を修正した後、同一の独立 val で Phase 3 best を **step 0** に再測定する。新 val との差から旧 `2.2307` の伸びは判定できない。[train_dfly2_online.py L722–749](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L722-L749)、[train_dfly2_online.py L802–835](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L802-L835)・[評価関数](../scripts/train_dfly2.py#L145-L163)。
- **比較設計**。既定3系列/ドメインは疎通向け。BF16 教師に固定した holdout で math/code/en/ja、thinking の有無、prefix 長、slot 別に同じ prompt のペア差と区間推定を出す。加えて実際に draft→verify を回し、greedy と配備時の sampling で emitted tokens/verify（bonus を含む定義を統一）・decode tok/s を測る。1,500 step で改善するかは測定で決まる。1024と512の比較は同じ教師 token 数と同じ CCU の両方を示す。学習の乱数にも `torch.manual_seed(args.seed)` 等を適用し、評価アンカー・元データ ID・revision を保存する。現行 seed は主にデータストリーム用で、offset やアンカーの乱数は固定されない。[train_dfly2_online.py L585–605](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L585-L605)、[train_dfly2_online.py L617–619](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L617-L619)、[train_dfly2_online.py L723–729](https://github.com/kuraneko1/qsa-dfly2/blob/bd5d5ce2896e1b75aa01a2d195a39e952a10486f/scripts/train_dfly2_online.py#L723-L729)。

## 総評（FIX-THEN-GO）

**指定コミットで1,500 step の本学習は保留。** 最初の修正対象は、教師と同じスパース位置集合、LK/D-PACE の係数、文書・応答境界、実行予算と完了・回収判定。管理画面の固定認証値も交換する。その後、次の順で判断できる。

1. **数理・データ**。教師 mask と集合が一致し、全語彙で `p=q` の loss が数値誤差内の0、正解確率から計算した D-PACE 重みが参照式と一致すること。境界テスト、データ由来の実測比率、warm-start SHA を確認する。
2. **G4 短時間試走**。同じ4系列で B=2/4、BF16/FP8、peak VRAM と実 CCU を比較。初回 compile・評価・保存も通し、完走と強制中断を区別して回収できることを確認する。
3. **本学習**。同じ val の step 0 と短期継続後を比較し、配備教師での受理長と domain 別結果に改善の見込みがある構成にだけ残りの予算を使う。B=4、FP8両方、1024アンカーの組合せが最も安いかどうかは、この段階の実測で決める。
