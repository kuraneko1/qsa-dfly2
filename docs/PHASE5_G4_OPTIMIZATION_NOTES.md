# Phase 4 G4 実測ベースライン & Phase 5 高速化メモ

## 1. Phase 4 G4 実測ベースライン（2026-11-30, `3db90c0`）
- **ハードウェア**: Colab G4 (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, 95.0 GiB GDDR7, `sm_120`)
- **環境**: `torch 2.14.1+cu130`, `CUDA 13.0`, `flash-linear-attention`, W8A8 FP8 Teacher (`_qsa_indexer` FP32 維持), FP8 Drafter, `torch.compile(drafter)`
- **設定**: `STEPS=1500`, `SEQ_LEN=8192`, `teacher_batch=2`, `anchors_per_seq=1024`, `anchor_batch=128`, `chunk_blocks=64`, `loss_mode=topk (128)`, `MAX_POS_OFFSET=0`, `data_mix=onpolicy` (80/20)
- **実測値（定常 Step 2〜31）**:
  - **ステップ時間**: **`12.70 ± 0.05 s/step`**（`t_T=7.5s` [59%], `t_D=5.1s` [41%]）
  - **スループット**: **`1,613 draft_tok/s`** / **`2,580 teacher_tok/s`**（A100 `650 draft_tok/s` の約 2.5 倍）
  - **GPU 稼働**: `100%` 張り付き（データ待ちゼロ）、`2400 MHz`、`455 W / 600 W`
  - **VRAM**: 常駐 `39.46 GB` / **ピーク `52.72 GB`** / 予約 `65.6 GB`（上限 `97.9 GB` → **約 32 GB の空き余裕あり**）
  - **初回コンパイル時間**: Step 0 eval + Step 1 train+backward 合計約 8 分（`t_D=465.0s`）
  - **完走見込み**: 1,500 step ≒ 約 5.25 時間（49.2M 教師トークン / 30.7M draft スロット）

## 2. Phase 5 向け高速化バックログ（推定 +15〜25% の追加短縮余地）

Phase 4 時点で VRAM に約 32 GB の余裕があり、次回（Phase 5 以降）は以下の順でベンチマーク（同一 4 系列リプレイ 20 step 計測）してから採用判断する。

### 優先度 1（設定変更のみで即検証可能・最大 ROI）
1. **`teacher_batch=4`（4 ドメイン一括 1 forward）**:
   - 現状 `B=2` × 2 回 = `7.5s`。空き VRAM 32 GB を活かして `B=4` にした際の `t_T` と `peak_vram_gb` を比較。
2. **`anchor_batch=256`（micro-step 数半減: 32 → 16）**:
   - 現状 `anchor_batch=128` で `t_D=5.1s`。空き VRAM 32 GB を活かして `256` での `t_D` と `peak_vram_gb` を比較（必要なら `chunk_blocks=32` と組み合わせ）。
3. **`loss_mode=exact` vs `topk=128` 実測比較**:
   - Tail-aware `topk` は全語彙 FP32 `logsumexp` を伴うため、`exact` との速度差・VRAM 差が小さければ近似誤差ゼロの `exact` へ切り替えを検討。

### 優先度 2（カーネル・フック実装改善）
4. **`gather_block_kv_fixed` の中間コピー削減**:
   - 現状 `index_select → view → transpose → contiguous` で 3 層合計約 96 GiB/step の再レイアウト読み書きが発生。直接 `[A, H, K, D]` に書き出す gather または Triton カーネル化を検討。
5. **SDPA カーネルディスパッチ確認（`sm_120`）**:
   - 固定長 `K=2052`（非 16/64 倍数）＋ `bool` マスクで `efficient_attention` / `math` に落ちていないかプロファイラで確認。`2056` パディングやマスク形式調整で FlashAttention 経路に乗るか検証。
6. **教師 pre-hook の K/V・indexer 二重計算の除去**:
   - 現状 `make_qsa_pre_hook` が教師 forward 本体とは別に `k_proj`/`v_proj`/`_qsa_indexer`/`topk` を再計算している。教師実 forward の計算済み出力を直接キャプチャできれば `t_T` をさらに削れる。
7. **`causal-conv1d` ビルド済み wheel 対応**:
   - `471dd8e` で `--only-binary=:all:` の自動導入を追加済み。`torch 2.14+cu130` 向け wheel が公開されれば自動で有効化される。
8. **`torch.compile` キャッシュ永続化（Google Drive / ローカル再利用）**:
   - 同一 G4 (`sm_120`) + 同一 PyTorch 環境での再起動時に初回コンパイル（約 8 分）を短縮。
