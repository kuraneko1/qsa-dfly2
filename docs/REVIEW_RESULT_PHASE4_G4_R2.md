# Phase 4 G4 学習コード 第2弾（修正後）再レビュー結果

**最終判定: `FIX-THEN-GO`**（ただし残存ブロッカーは局所的な **P0 1件**＋本学習前修正推奨の **P1 1件**のみ。どちらも10分以内で修正可能であり、修正後はそのまま G4 本番投入可）

- **対象リポジトリ / コミット**: `kuraneko1/qsa-dfly2` (`main` @ [`2bf9ab6`](https://github.com/kuraneko1/qsa-dfly2/commit/2bf9ab6), 差分 `704b58a..2bf9ab6`)
- **検証内容**: 対象 6 ファイルおよび依存先（`scripts/train_dfly2.py`, `scripts/monitor_webui.py`）の静的精査、`bash -n` 構文検査・`--dry-run` 実行、`tests/test_p0_fixes.py`（3/3 PASS）に加え、CPU 上で `gather_block_kv_fixed` 境界条件、`_topk_dpace_from_logits` 極端テール勾配、`write_manifest` 実出力スキーマ、および `launch_phase4_1pct.sh` の `ssh` シェル展開を実測検証。

---

## 1. 前回 P0（1〜6）の検証結果テーブル

| ID | 指摘内容 | 判定 | 検証結果・根拠 |
|---|---|---|---|
| **P0-1** | QSA 現在ブロック欠落・無効スコア混入 | **CLOSED** | `gather_block_kv_fixed` の固定長 `(512+1)*4=2052` 化、現在ブロック和集合＋重複排除、`make_qsa_pre_hook` の `torch.where(torch.isfinite(vals), idx, -1)` を確認。`A%4 ∈ {0,1,2,3}`・`kb <,=,> max_k`・全 `-1` で教師集合と完全一致（重複 0・未来 0）を CPU 実測済み。 |
| **P0-2** | LK 係数逆転・D-PACE 平滑化・`topk` 残余質量 | **CLOSED**（軽微注意あり） | `model.py` / `fast_ops.py` ともに `kl_w = exp(-3 * accept)` と `q_tilde = alpha + (1 - alpha) * q` へ統一され、`p == q → 0.0` を `exact`/`topk` 両方で確認。通常領域の勾配は `exact` と `cos >= 0.988` で一致（極端な `q_tail < 1e-7` での FP32 桁落ちは P1-R2-2 参照）。 |
| **P0-3** | 応答アンカーの `A+1..A+5` 境界跨ぎ・`doc_id` 欠落 | **PARTIAL（新 P1 リグレッションあり）** | `build_anchor_pools` の `[A-1..A+5]` 同一 `doc_id` 制約と `msk[A+1..A+5]` 全一致は訓練・検証ともに正しく機能。一方、テキスト系ストリームを 1 文書単位 yield に変えたことで、8,192 パック済み pretokenized ストリームとの混在時に **80/20 比率が実効 ~95/5 に崩れる**リグレッションが発生（P1-R2-1）。 |
| **P0-4** | 中断/例外/旧成果物での誤「完了」・VM 停止 | **OPEN（新 P0 リグレッション）** | トレーナー側の `run_id`・`completed_step`・`failed`/`stopped`/`upload_failed` 分離は適切。しかし **`launch_phase4_1pct.sh` L347–356 の Z170 検証スクリプトに致命的バグが 2 重に存在**し、完走しても 100% 検証失敗→Colab VM が自動停止されない（P0-R2-1）。 |
| **P0-5** | デフォルト予算 `2500` step 不一致・`--dry-run` 不足 | **CLOSED** | `STEPS=1500`, `MAX_POS_OFFSET=0`, `TEACHER_BATCH=2`, `ANCHORS_PER_SEQ=1024`, `ANCHOR_BATCH=128` へ統一され、`--dry-run` 出力も必要項目を網羅。先頭コメントの古い `2500 steps` 表記のみ残存（P2）。 |
| **P0-6** | WebUI 固定トークン露出・全 IF バインド | **CLOSED** | 両ランチャーからハードコードトークンを削除し、`--host 127.0.0.1` 限定＋`~/.config/qsa-dfly2/webui_token`（`0600` 確認済み）からの読み込みに変更済み。`ps aux` 上の `--token` 引数露出と履歴内旧トークンのローテーション運用のみ留意（P2）。 |

---

## 2. 残存する P0 / P1 指摘（優先度順）

### [P0-R2-1] `launch_phase4_1pct.sh` Z170 検証ブロックの二重バグ（完走後に 100% 失敗し Colab VM が止まらない）

- **箇所**: `colab/launch_phase4_1pct.sh` L339–358、`scripts/train_dfly2.py` L117–121
- **問題 1（`manifest.json` スキーマ不一致）**:
  `train_dfly2.py` の `write_manifest()` は以下の構造で出力する。
  ```json
  {
    "updated_utc": "...",
    "summary": { "run_id": "dfly2-p4-...", "completed_step": 1500, ... },
    "files": [ ... ]
  }
  ```
  つまり `run_id` と `completed_step` はトップレベルではなく **`m["summary"]` の内側**にある。しかし `launch_phase4_1pct.sh` L347–348 は `m.get('run_id')` / `m.get('completed_step', -1)` を読んでいるため、実測で常に `None` / `-1` となり **100% `AssertionError` で失敗**する。
- **問題 2（`ssh "..."` 内のダブルクォート展開破壊）**:
  L344–358 は外側の `"..."` 内で `python3 -c \" ... {m.get(\"run_id\")} ... \"` と記述している。ローカル bash が `\"` をすべて `"` に展開してリモートへ渡すため、リモート側 bash は `{m.get("` の位置で `python3 -c "..."` 文字列を途中終了してしまい、`run_id` がクォート外の識別子として Python に渡る。実際に同構造を再現実行したところ、**スキーマが一致していても `NameError: name 'run_id' is not defined`（exit code 1）で 100% クラッシュ**することを確認した。
- **影響**: 1,500 step 完走・Google Drive アップロード成功後でも Z170 検証が必ず失敗し、`colab stop` が実行されず G4 VM が生きたまま CCU を消費し続ける。
- **修正案**: `ssh` のコマンド渡しをシングルクォート heredoc（`bash -s -- ...`）に変更し、`manifest["summary"]` を参照する。

```bash
    if ssh -o BatchMode=yes "${Z170_HOST}" bash -s -- "${Z170_DIR}" "${GDRIVE_DEST}" "${RUN_EXEC_ID}" "${STEPS}" << 'SSHEOF'
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
Z170_DIR="$1"
GDRIVE_DEST="$2"
RUN_EXEC_ID="$3"
STEPS="$4"
mkdir -p "${Z170_DIR}"
rclone copyto "${GDRIVE_DEST}/manifest.json" "${Z170_DIR}/manifest.json"
rclone copyto "${GDRIVE_DEST}/best.safetensors" "${Z170_DIR}/best.safetensors"
python3 - "${Z170_DIR}" "${RUN_EXEC_ID}" "${STEPS}" << 'PYEOF'
import hashlib, json, os, sys
z170_dir, run_exec_id, target_steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = json.load(open(os.path.join(z170_dir, "manifest.json"), encoding="utf-8"))
s = m.get("summary", {})
assert s.get("run_id") == run_exec_id, f"run_id mismatch: {s.get('run_id')} != {run_exec_id}"
assert int(s.get("completed_step", -1)) >= target_steps, f"incomplete step: {s.get('completed_step')}"
p = os.path.join(z170_dir, "best.safetensors")
sz = os.path.getsize(p)
assert sz > 2_000_000_000, f"too small: {sz}"
exp = [f["sha256"] for f in m.get("files", []) if f.get("path") == "best.safetensors"]
assert exp and len(exp[0]) == 64, f"missing mandatory sha256 in manifest.json: {exp}"
h = hashlib.sha256()
with open(p, "rb") as fp:
    for ch in iter(lambda: fp.read(8 * 1024 * 1024), b""):
        h.update(ch)
assert h.hexdigest() == exp[0], f"sha256 mismatch: {h.hexdigest()} != {exp[0]}"
print(f"Z170_VERIFIED_OK run_id={s.get('run_id')} step={s.get('completed_step')} size={sz/1e9:.2f}GB")
PYEOF
SSHEOF
    then
```

---

### [P1-R2-1] `StratifiedTokenStream` のパッキング単位不一致による 80/20 実効比率の崩壊（本学習前の修正を強く推奨）

- **箇所**: `scripts/train_dfly2_online.py` L132–164, L225–249, L267–355
- **原因**: P0-3 対応で `_infinite_packed_stream` / `_infinite_messages_chat_stream` を「1 文書（1 会話）単位 yield」に変更し、トークン単位の繰り越しパッキングを `_worker` へ移動した。一方、`_infinite_pretokenized_stream` は **既に `seq_len=8192` にパック済みの 3-tuple** を 1 item として yield する。
- **何が起きるか**:
  - `math` (`_blend_streams(whittle_math, math_qsa, secondary_every=5)`) および `en` (`_blend_streams(dao_en, en_qsa, secondary_every=5)`) では、Primary は 1 回の `next()` で即座に 8,192 トークン 1 系列を `_emit` するのに対し、Secondary（OpenR1 / FineWeb-Edu）は 1 回の `next()` で 1 文書（典型 ~1,000〜2,000 トークン）しか返さず、`buf_ids` が 8,192 に達するまで `_emit` されない。
  - その結果、Secondary が 1 系列を出力するまでに `secondary_every=5` が 4〜8 周し、**`math`/`en` の QSA 長文枠が設計上の 20% から実効 ~3〜5% に激減**する。
  - `ja` は Primary/Secondary ともに文字列 yield のため同一 `buf_ids` に混在パックされる（`doc_id` は分離されるが他ドメインと挙動が非対称）。
- **修正案**: テキスト系ストリームを `_blend_streams` に渡す**前**に 8,192 トークン単位の `(ids, msk, doc)` 3-tuple へパックするラッパー（例: `_pack_text_to_seq_stream(text_iter, tokenizer, seq_len, asst_prefix, im_end_id, doc_id_offset)`）を通す。これにより全 4 ドメインが厳密に「8,192 トークン系列単位」で 80/20 ブレンドされる。
- **補足（前回 P2 の残存）**: `code` キューは依然 `dao_code`（3）+ `whittle_code`（1）で QSA 長文枠 0%、`whittle_math`/`whittle_code` には `source_filter` が未指定のまま。意図的な設計であればその旨を明記しておけばよい。

---

### [P1-R2-2] `_topk_dpace_from_logits` の極端テール領域での FP32 桁落ちと `exact` との費用対効果

- **箇所**: `src/qsa_dfly2/fast_ops.py` L103–147
- **実測結果**:
  - `p_tail ≈ 0.1` の教師に対し、生徒の top-128 集中度を変えた CPU 検証では、`shift <= 16.0`（`q_tail >= ~1e-6`）までは `exact` 損失との勾配コサイン類似度が **`0.988〜1.000`** で完全に健全。
  - ただし `shift >= 18.0`（`q_tail < 1e-7`）に入ると、`q_tail = (1.0 - q_k.sum(dim=-1)).clamp_min(0.0)` が FP32 の桁落ちで `0.0` に丸められ、`clamp_min(1e-12)` のクランプ領域に入って tail 項の勾配が消失する（`norm=1.5e-9` vs `exact 3.7e-4`, `cos=0.137`）。NaN/Inf は発生しないため学習が壊れることはないが、理論的な境界挙動として認識しておく必要がある。
- **計算効率の観点**: 今回の tail-aware 化により、`_topk_dpace_from_logits` も教師・生徒ともに全語彙（248,320）の FP32 キャスト＋全語彙 `logsumexp`＋教師側全語彙 `topk` を実行し、backward 用に全語彙 `d_f32`（`chunk_blocks=64` で 303 MiB）を保持する。結果として **`loss_mode="exact"` との速度・VRAM 差が以前より縮小**している可能性が高い。G4 上で 10 step 比較し、差が小さければ近似誤差ゼロの `exact` 採用も有力。

---

### [P1-R2-3] G4（RTX PRO 6000 Blackwell 96GB / `sm_120`）での残存ボトルネック・OOM リスク・運用堅牢性

1. **KV gather のコピーと SDPA カーネルディスパッチ**:
   - `gather_block_kv_fixed` は依然 `index_select → view → transpose → contiguous` で中間コピーを発生させている（BF16, `A=128, H=4, K=2052, D=256`, 3 層で ~3 GiB/micro、32 micro で ~96 GiB/step 出力）。
   - さらに固定長 `2052`（非 16/64 倍数）＋ `bool` 型 `attn_mask` を `F.scaled_dot_product_attention(..., enable_gqa=True)` に渡しているため、`sm_120` では FlashAttention ではなく `efficient_attention` または `math` カーネルへフォールバックし得る。本番投入後の第 1 プロファイル対象。
2. **FP8 実適用状態の記録不足と `sm_120` 初回確認**:
   - `run_meta.json` は CLI の要求フラグ（`args.fp8_teacher`, `args.fp8_drafter`）を記録しており、`maybe_enable_fp8_*` の実際の成否や変換層数、`torchao` バージョンが残らない。
   - `maybe_enable_fp8_drafter` の `Float8LinearConfig()` + `torch.compile` は Blackwell (`sm_120`) の PyTorch / `torchao` バージョン依存で稀にグラフブレイクやカーネル未対応が起きるため、初回 5–10 step のログで `FP8 Teacher enabled: True` / `FP8 Drafter enabled: True` と `t_T` / `t_D` / `peak_vram_gb` を必ず確認すること。
3. **`--init-weights` 指定時のファイル欠損サイレント無視** (`scripts/train_dfly2_online.py` L495):
   - `if args.init_weights is not None and args.init_weights.exists():` となっており、明示指定した重みが存在しない場合に例外を出さずスクラッチ初期化で続行してしまう。`if args.init_weights is not None: if not args.init_weights.exists(): raise FileNotFoundError(...)` とするのが安全。
4. **OOM リスク見積り**:
   - G4 96 GB に対し、FP8 教師（~28 GB）＋ BF16 ドラフター＋AdamW 状態（~5 GB）＋ `B=2, L=8192` 教師活性＋ `anchor_batch=128, chunk_blocks=64`（KV gather 3 GiB ＋ logits/backward）で定常ピークは概ね 55–70 GB に収まる見込み。ただし `torch.compile` 初回（train と eval で別グラフ）＋ `B=2` 教師の予約メモリが一時的に上振れする余地があるため、`Step 0 eval → Step 1〜5` を通した `peak_vram_gb` / `reserved_vram_gb` の実測確認を推奨（万一 85 GB 超なら `chunk_blocks=32` へ落とせば即回避可能）。

---

### [P2] 軽微な整備事項（ブロッカーではない）

- `colab/launch_phase4_1pct.sh` L2–4 のヘッダコメントに旧設定 `~75M unique tokens` / `2500 steps` が残存（実動作は `STEPS=1500` で正常）。
- `scripts/train_dfly2_online.py` L446 の `phase="load_teacher"` メトリクスに `run_id` が含まれていない（watcher は `done` 監視なので実害なし）。
- `colab/launch_phase4_1pct.sh` L289 の `--token "${WEBUI_TOKEN}"` はローカル単一ユーザー環境では実用上問題ないが、`ps aux` に露出するため将来的に環境変数渡しにするとよりクリーン。また git 履歴に旧トークンが残っているため、`~/.config/qsa-dfly2/webui_token` が新規値にローテーション済みであることを確認すること。
- `colab/launch_phase3.sh` L138 は `webui_token` 未作成時に `set -e` で終了するため、Phase 3 ランチャーを再利用する場合は Phase 4 同様の自動生成ロジックに揃えるとよい。

---

## 3. 学習手法の妥当性と本番投入判断

Phase 3 Step 650 からの Warm Start（`LR=8e-5`, `warmup=80`, Cosine 下限 `8e-6`, `STEPS=1500`, `MAX_POS_OFFSET=0`, 4 ドメイン均等, 応答 85%, Step 0 ベースライン検証あり）は、**1,500 step（最大 ~49.2M 教師トークン / 30.7M draft スロット）の継続蒸留として妥当**。

特に今回、
- QSA 教師と完全一致する参照集合（P0-1）
- 論文準拠の LK + D-PACE 損失（P0-2）
- 同一文書・5 ホライズン応答境界マスク（P0-3）
- 全 128 アンカー均等評価＋Step 0 ベースライン計測（P1）
- 厳密 8,192 パッキングによる `teacher_batch=2` 維持（P1）

が揃ったことで、Phase 3 までのバイアス（現在ブロック欠落・LK 逆重み・境界跨ぎ・後半切り捨て評価）を取り除いたクリーンな評価・学習が可能になっている。

### 本番投入前の最小アクション（2 点）
1. **[必須 / P0-R2-1]** `colab/launch_phase4_1pct.sh` L339–358 を上記の heredoc 方式＋`m["summary"]` 参照へ修正し、ダミー `manifest.json` に対して検証ロジック単体が PASS することを確認する。
2. **[推奨 / P1-R2-1]** `scripts/train_dfly2_online.py` のテキスト系ストリームを 8,192 パック済み 3-tuple 化してから `_blend_streams` へ渡すように修正し、`math`・`en` の 80/20 比率を回復する（併せて `--init-weights` 欠損時の `FileNotFoundError` 追加も推奨）。

上記 2 点の修正コミット後、そのまま G4 本番へ投入して問題ない（起動後、Step 0 eval と Step 1–5 の `FP8 enabled` / `t_T` / `t_D` / `peak_vram_gb` を 1 度目視確認することを推奨）。
