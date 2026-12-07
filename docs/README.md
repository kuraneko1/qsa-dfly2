# ドキュメント目次 (`qsa-dfly2`)

目的別の読み順です。

## はじめて読むとき
1. [ルート README](../README.md) — 全体像、公開資産、Quick start、主要ベンチマーク
2. [アーキテクチャ設計](ARCHITECTURE.md) — Qwen3.8-27B QSA 向け 5 層 GQA 版 DFly2 の数式と設計（Phase 6c 準拠）
3. [評価・切り分け・Logit Lens](EVALUATION.md) — V100 32GB 実測、量子化/QSA 切り分け、層別 Logit Lens 解析

## 学習を再現・継続するとき
4. [学習履歴・継続学習ガイド](TRAINING_AND_CONTINUATION.md) — Phase 0〜6c（Step 3100）の全設定、継続学習手順、次期改善指針
5. [48k ドラフト語彙設計](DRAFT_VOCAB_V2.md) — `draft_vocab_48k_v2.txt` の構築手法と A/B 評価
6. [Phase 0 Coverage 計測結果](PHASE0_COVERAGE_RESULTS.md) — QSA v2 Indexer のブロック内 Top-K 維持率

## 推論エンジン（`llama.cpp` / GGUF）へ接続するとき
7. [`llama.cpp` サイドカー統合設計](LLAMACPP_SIDECAR_DESIGN.md) — `dfly2.*` GGUF 仕様と推論グラフ設計
8. [エンジン設計メモ](ENGINE_DESIGN.md) — 推論パス・KV エイリアシング設計の原案
