# ドキュメント目次 (`qsa-dfly2`)

目的別の読み順です。

## はじめて読むとき
1. [ルート README](../README.md) — 全体像、公開資産、Quick start、主要ベンチマーク
2. [アーキテクチャ設計](ARCHITECTURE.md) — Qwen3.8-27B QSA 向け 5 層 GQA 版 DFly2 の数式と設計（Phase 6c 最終仕様）
3. [評価・切り分け・Logit Lens](EVALUATION.md) — V100 32GB 実測（Patches `0001`–`0020`）、量子化/QSA 切り分け、層別 Logit Lens 解析、DMTP 実測
4. [Credits & Attributions](../CREDITS.md) — 参照論文・公開チェックポイント・データセット・ライセンス一覧

## 学習を再現・継続・監視するとき
5. [学習履歴・継続学習ガイド](TRAINING_AND_CONTINUATION.md) — Phase 0〜6c（Step 3100）の全設定、継続学習手順、次期改善指針
6. [Training Monitor WebUI](../webui/README.md)（[`webui/`](../webui/)） — JSONL ベースのリアルタイム学習曲線・ログ・PWA Web Push 通知モニター
7. [48k ドラフト語彙設計（アーカイブ注記付き）](DRAFT_VOCAB_V2.md) — 48,128 語ショートリスト `configs/draft_vocab/draft_vocab_48k_v2.txt` の構築手法と初期 A/B 評価
8. [Phase 0 Coverage 計測結果（旧設計メモ）](PHASE0_COVERAGE_RESULTS.md) — QSA v2 Indexer のブロック内 Top-K 維持率の事前検証

## 推論エンジン（`llama.cpp` / GGUF）へ接続するとき
9. [`llama.cpp` サイドカー統合設計（旧設計メモ）](LLAMACPP_SIDECAR_DESIGN.md) — `dfly2.*` KV メタデータ＋接頭辞なしテンソル（`blk.{i}.*` / `d2t`）の GGUF 仕様と推論グラフ原案（最終実装は [`kuraneko1/llama.cpp-qsa-sidecar`](https://github.com/kuraneko1/llama.cpp-qsa-sidecar) Patches `0001`–`0020`）
10. [エンジン設計メモ（旧設計メモ）](ENGINE_DESIGN.md) — Phase 1 時点の fork 前提 3 層推論パス・KV エイリアシング初期原案
