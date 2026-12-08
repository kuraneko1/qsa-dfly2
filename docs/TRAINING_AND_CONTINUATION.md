# 学習履歴・継続学習ガイド（Phase 0 → Phase 6c Step 3100 → 次期学習）

本ガイドでは、公開チェックポイント [`higa2515/Qwen3.8-27B-QSA-DFly2`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2)（`dfly2-p6c-angelspec-v2`, Step 3100）に至るまでの全学習内容と、そこから学習を継続・改善するための具体的な手順をまとめます。

## 1. これまで実施した学習の全体履歴

### Phase 0: 学習前検証（QSA Index Share 成立確認）
- スクリプト: `scripts/measure_index_coverage.py`
- 結果（[PHASE0_COVERAGE_RESULTS.md](PHASE0_COVERAGE_RESULTS.md)）: QSA v2 Indexer がアンカー位置で選んだ Top-512 ブロック（2,048 トークン）が、後続 $\gamma=5\text{〜}7$ スロットの注意重み質量を高率でカバーすることを確認。

### Phase 1–4: GQA 版 DFly2 実装と学習基盤の確立
- 5 層 DFly2 バックボーン（ターゲット QSA 層 `[47, 51, 55, 59, 63]` と KV 共有）＋ `Gated Anchor Fusion`（`mtp_fusion_mode=broadcast`）＋ `IntraBlockCorrection`（SwiGLU + コンテキスト Cross-Attention + ブロック内 Prefix Attention）を `src/qsa_dfly2/model.py` に実装。
- オンライン蒸留（`scripts/train_dfly2_online.py`）に **Muon (`fp32_master`)**・**W8A8 FP8 教師 (`torchao`)**・**`fla` Triton GDN + native `causal_conv1d`**・**`resume_state.pt` 厳密再開パリティ検証**を組み込み。

### Phase 5: 48k 縮小語彙と 4 ドメイン均衡オンライン蒸留
- Qwen3.8 の 248,320 語彙から高頻度 48,128 語（`configs/draft_vocab/draft_vocab_48k_v2.txt`）を抽出し、LM head 計算量を **約 5.16× 削減**（[DRAFT_VOCAB_V2.md](DRAFT_VOCAB_V2.md)）。
- 1 step = 4 ドメイン均衡バッチ（`math` 1 + `code` 1 + `en` 1 + `ja` 1）により、ステップ間のドメイン勾配分散を抑制。

### Phase 6c: 本学習 `dfly2-p6c-angelspec-v2`（Step 3100・公開版）

`runs/dfly2-p6c-angelspec-v2/run_meta.json` および `manifest.json` に記録された実測パラメータです。

| 項目 | 設定・実測値 |
|---|---|
| Run ID / Preset | `dfly2-p6c-angelspec-v2` (`phase6-c-angelspec`) |
| ハードウェア / 環境 | NVIDIA RTX PRO 6000 Blackwell (`sm_120`), CUDA 12.8, PyTorch 2.11.0+cu128, `torch.compile=true`, `fla=true`, `causal_conv1d=true` |
| 教師モデル | `higa2515/Qwen3.8-27B-QSA-BF16`（凍結, `fp8_teacher=per_row`） |
| ドラフタ構成 | 5 層（`paired_layers=[47,51,55,59,63]`, `d=5120`, `n_ff=17408`, `n_head=24`, `n_kv=4`, `head_dim=256`, `rope_dim=64`, `gamma=6`, `causal_attn=true`） |
| 補正 & 信頼度ヘッド | `IntraBlockCorrection`（`context_corr_layer_idx=4`, `block_gate_bias_init=0.25`）+ L2-norm `confidence_head`（`conditional`, `detach=true`, `ar_conf_rollout=true`） |
| 損失関数 | Exact Hybrid LK（KL + TV、248k 全語彙）+ `e2e_tv_weight=1.0` + `dpace_target=overlap` + `confidence_head_weight=1.0` |
| 最適化 | `Muon` (`fp32_master`, `lr=5e-4`, `muon_wd=0.1`, `momentum=0.95`, `ns_steps=5`, `adam_beta2=0.95`, `new_module_lr_scale=2.0`) |
| LR スケジュール | WSD（`warmup=80`, `lr_decay_steps=700`, `lr_min_ratio=0.1`, `allow_step_extension=true`） |
| バッチ / 系列長 | `seqs_per_step=4`（4 ドメイン均等）, `seq_buckets=1024,2048,4096,8192,16384`, `anchors_per_seq=1024`, `anchor_batch=128`, `early_anchor_boost=0.1` |
| 公開オンポリシーデータセット | [`higa2515/p6-math-qwen38-27b`](https://huggingface.co/datasets/higa2515/p6-math-qwen38-27b) (`a77f1377`), [`p6-code-qwen38-27b`](https://huggingface.co/datasets/higa2515/p6-code-qwen38-27b) (`d0bbe7e5`), [`p6-en-qwen38-27b`](https://huggingface.co/datasets/higa2515/p6-en-qwen38-27b) (`be077315`), [`p6-ja-qwen38-27b`](https://huggingface.co/datasets/higa2515/p6-ja-qwen38-27b) (`55074f8a`) |
| Validation 分離 | `val_pct=1.0`（各ドメイン 16 文書、63 評価プロンプトをハッシュ除外済み） |
| **最終結果 (Step 3100)** | `successful_steps=3100` (`skipped=0`), `best_step=3100`, `last_loss=1.3448`, `best_tau=3.993` (`ar_greedy_tau`), 教師 `31.30M` / ドラフト `56.97M` tokens |
| `best.safetensors` SHA256 | `d913760e8a0c31399ff31fce0eeb731a273d87c423487379e935a878c3b3c772` (`4,299,903,770` bytes) |

---

## 2. 学習を継続する 3 つのパターン

### パターン A: Modal 上で WSD Pre-decay からステップ延長する（最も綺麗）
WSD 学習では decay 開始直前のチェックポイント `checkpoints/resume_state_pre_decay.pt` が自動保存されます。`--resume-from-pre-decay --allow-step-extension` を指定すると、**decay 前のプラトー LR と完全な Optimizer 状態（FP32 master + Muon momentum）を復元**し、そのまま総ステップ数（例: `6000` や `10000`）へ延長できます。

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

> リモート GPU でのスモーク＋再開パリティ検証を行う場合は `--steps 2 --smoke` を指定してください（設定確認のみなら `--smoke --dry-run`）。4 つの `higa2515/p6-*-qwen38-27b` データセット（および上記の固定 revision SHA）はすべて公開されているため、そのまま再現可能です。

### パターン B: 公開済み `best.safetensors` から別環境で継続学習する
Modal Volume の `resume_state.pt` を持たない場合、Hugging Face 上の `best.safetensors` を `--init-weights` として読み込み、新ランで継続学習します（Optimizer 状態は初期化されるため、ピーク LR は `--lr 1.5e-4`〜`3e-4` 程度に控えめにし、`--warmup-steps 80`〜`150` を推奨）。

> **データセット指定:** Phase 6c 本学習で使用した 4 つのオンポリシーデータセット（`higa2515/p6-{ja,en,code,math}-qwen38-27b`）および既定の [`higa2515/ja-think-qwen38-27b`](https://huggingface.co/datasets/higa2515/ja-think-qwen38-27b) はすべて公開済みです。下記コマンドでは Phase 6c 本学習と同じブレンド比率（`ja 100%`・`en 60%`・`code 70%`・`math 70%`）を指定しています（自前生成データを使う場合は `--data-local-dir` または独自 HF ID に差し替え可能です）。

```bash
hf download higa2515/Qwen3.8-27B-QSA-DFly2 best.safetensors config.json draft_vocab_48k_v2.txt \
  --local-dir ./ckpt-step3100

python3 scripts/train_dfly2_online.py \
  --model-id higa2515/Qwen3.8-27B-QSA-BF16 \
  --init-weights ./ckpt-step3100/best.safetensors \
  --out-dir ./runs/dfly2-p6c-cont \
  --steps 4000 \
  --lr 1.5e-4 --lr-schedule wsd --warmup-steps 150 --lr-decay-steps 800 --lr-min-ratio 0.1 \
  --optimizer muon --optimizer-precision fp32_master \
  --muon-weight-decay 0.1 --muon-momentum 0.95 --muon-ns-steps 5 --adam-beta2 0.95 \
  --seq-len 16384 --anchors-per-seq 1024 --anchor-batch 128 --early-anchor-boost 0.1 \
  --paired-layers 47,51,55,59,63 --gamma 6 --causal-attn --mtp-fusion-mode broadcast \
  --enable-confidence-head --confidence-semantics conditional --confidence-head-weight 1.0 --ar-conf-rollout \
  --loss-mode exact --e2e-tv-weight 1.0 --dpace-target overlap --select-metric ar_greedy_tau \
  --ja-think-hf-id higa2515/p6-ja-qwen38-27b \
  --en-think-hf-id higa2515/p6-en-qwen38-27b --en-own-weight 0.6 \
  --code-think-hf-id higa2515/p6-code-qwen38-27b --code-own-weight 0.7 \
  --math-think-hf-id higa2515/p6-math-qwen38-27b --math-own-weight 0.7 \
  --fp8-teacher --compile --val-samples 64 \
  --eval-draft-vocab ./ckpt-step3100/draft_vocab_48k_v2.txt
```

### パターン C: 同一マシンで中断から厳密再開する
中断されたランの `checkpoints/resume_state.pt` が手元にある場合は `--resume` を渡します。

> **重要:** `verify_resume_fingerprint()` は不変ハイパーパラメータ（`--paired-layers`, `--gamma`, `--seq-len`, `--optimizer`, `--loss-mode` 等）の一致を厳密に検証します。再開時は**元ランと同一の不変フラグをすべて渡したうえで**、`--steps`（および任意で `--lr`, `--lr-decay-steps`, `--lr-min-ratio`）のみ変更してください。

```bash
python3 scripts/train_dfly2_online.py \
  --resume ./runs/dfly2-p6c-cont/checkpoints/resume_state.pt \
  --out-dir ./runs/dfly2-p6c-cont \
  --steps 6000 --allow-step-extension
# ※ 実際の実行時は、上記コマンドの末尾にパターン B と同一の不変フラグ（--paired-layers, --gamma, --seq-len 等）をすべて併記
```

---

## 3. Logit Lens・切り分け結果から見えた次期学習の改善指針

Step 3100 に対する実測切り分けと層別 Logit Lens（[EVALUATION.md](EVALUATION.md)）から、**MTP (`code 64.93 t/s, tau=2.94`) を超えるための具体的な次期学習ポイント**が特定されています。

1. **総トークン数・ステップ数の拡大（31M → 150M–300M+ tokens）:** Step 3100 は `best_step = 3100` のまま上昇途中で終了しており、まだ収束しきっていません。まずは WSD 延長で 10,000〜20,000 step まで伸ばすのが最も再現性の高い手です。
2. **Code / 日本語ドメインの強化と語彙拡充:** 現状の 48k 語彙は英語・数式寄り（`math s1=83.8%`）に対し、`code s1=60.0%`・`ja s1=56.1%` が明確なボトルネック。Code / JA のデータ比率引き上げと、日本語サブワードの 48k→64k 語彙見直しが直接効きます。
3. **アーキテクチャ改訂（次期メジャー版向け）:**
   - **バックボーン `L0`–`L3` への Deep Supervision:** Logit Lens で `L0`–`L3` が `15%→25%` で停滞し `L4` のみに仕事が集中しているため、中間層への補助損失を追加して 5 層全体の表現力を引き出す。
   - **`IntraBlockCorrection` の `CorrSwiGLU` 強化:** `s2`–`s4` の修正量の約 9 割（`+25〜+33pt`）を `CorrSwiGLU` が担い、Cross/Prefix Attention の寄与は `0〜5pt` にとどまっているため、SwiGLU の容量増強または 2 段化が最優先。
