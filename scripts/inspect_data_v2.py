#!/usr/bin/env python3
"""Inspect the Phase 5 (``--data-mix v2``) rows before spending GPU time on them. CPU only, no teacher.

Per domain: row-length buckets, padding fill, share of generated tokens, anchor chunks a training step would get,
per-source truncation/drop counts, and the decoded prompt/completion boundary of the first row.  With
``--chat-template`` (Qwen/Qwen3.8-27B chat_template.jinja) it also checks data_v2.render_prompt against the
official template.

  python scripts/inspect_data_v2.py --tokenizer Qwen/Qwen3.8-27B --rows 200 [--local-dir DATA] [--chat-template F]
"""
from __future__ import annotations

import argparse
import collections
import itertools
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from qsa_dfly2 import data_v2 as dv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--rows", type=int, default=200, help="rows per domain")
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--seq-buckets", type=str, default="1024,2048,4096,8192,16384")
    ap.add_argument("--anchors-per-seq", type=int, default=1024)
    ap.add_argument("--anchor-batch", type=int, default=128)
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--val-pct", type=float, default=1.0)
    ap.add_argument("--local-dir", type=str, default=None)
    ap.add_argument("--chat-template", type=Path, default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    if args.chat_template is not None:
        tmpl = args.chat_template.read_text(encoding="utf-8")
        n_ok = n = 0
        for think in (True, False):
            for effort in ("xhigh", "medium", "low"):
                for system in (None, "You are terse."):
                    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": "質問"}]
                    off = tok.apply_chat_template(msgs, chat_template=tmpl, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=think, reasoning_effort=effort)
                    n += 1
                    n_ok += off == dv.render_prompt("質問", think, effort, system)
        print(f"[template] render_prompt == official chat_template: {n_ok}/{n}")

    buckets = tuple(int(x) for x in args.seq_buckets.split(",") if x.strip())
    stats: dict = {}
    streams = dv.build_domain_streams(tok, args.seq_len, gamma=5, seed=1, split=args.split, val_pct=args.val_pct,
                                      buckets=buckets, local_dir=args.local_dir, stats=stats)
    for dom, it in streams.items():
        rows = list(itertools.islice(it, args.rows))
        if not rows:
            print(f"[{dom}] no rows")
            continue
        lens = collections.Counter(len(r[0]) for r in rows)
        real = sum(sum(1 for d in r[2] if d >= 0) for r in rows)
        gen = sum(sum(r[1]) for r in rows)
        chunks = []
        for ids, msk, doc in rows:
            pool = dv.anchor_pool_v2(torch.tensor(msk), torch.tensor(doc), 5)
            chunks.append(dv.sample_anchors(pool, args.anchors_per_seq, args.anchor_batch).numel() // args.anchor_batch)
        print(f"[{dom}] rows={len(rows)} buckets={dict(sorted(lens.items()))} fill={real / sum(len(r[0]) for r in rows):.2f} "
              f"generated/real={gen / max(1, real):.2f} anchor_chunks/row mean={sum(chunks) / len(chunks):.2f} "
              f"zero-anchor rows={sum(1 for c in chunks if c == 0)}")
        ids, msk, _ = rows[0]
        b = msk.index(True)
        print(f"    first row boundary: ...{tok.decode(ids[max(0, b - 12):b])!r} || {tok.decode(ids[b:b + 12])!r}...")
    print("[sources] docs / rows kept / generated tokens / truncated at seq_len:")
    for s, st in sorted(stats.items()):
        print(f"    {s:16s} {st}")


if __name__ == "__main__":
    main()
