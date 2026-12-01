#!/usr/bin/env python3
"""Build the draft-head vocabulary shortlist (``--draft-vocab-file``) from Qwen3.8-27B's own outputs.

Why: the M15 list (``draft_vocab_48k.txt``) contained no ids in 151,643..199,999 - the range where Qwen3.8's
248K vocab keeps most common Japanese merges (として, など, こと, 場合, 日本語 ...).  On our JA <think> corpus it
covered only 69% of answer tokens, capping a perfect drafter at tau=3.04 (gamma=5).  Any token outside the list is
a guaranteed rejection, so the list must be chosen from what the *target emits*, per domain, with the Qwen3.8
tokenizer.

Method
  1. Completion tokens only (no prompts, no system/tool text), grouped into streams (source x domain).
     whittle also contributes its teacher top-1 ids (``topk_ids[:, 0]``) as a separate stream: under greedy
     verification the argmax is exactly what has to be inside the list.
  2. score(t) = sum_d w_d * mean_{streams s in d} count_s(t) / total_s   (per-stream normalisation, so one big
     source cannot drown a domain).
  3. Forced ids: byte-level base tokens 0..255 and the tokenizer's added/special tokens (248044..248076).
     GGUF padding ids (> last added token) are never selected.
  4. Honest evaluation: documents are split in half; the list is built on one half and coverage / tau ceilings are
     measured on the other half.  The shipped list is then rebuilt from all documents.

The engine (qsa27b_engine.cu load_model) reads whitespace-separated ids, de-duplicates, pads to a multiple of 256
with the lowest unused ids and sorts; --size should therefore be a multiple of 256.

Expected --data-dir layout (files as published on the HF Hub):
  ja_think/shard_*.jsonl      higa2515/ja-think-qwen38-27b            (own JA <think>, vLLM input_ids)
  takenoko/train.jsonl        Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K   (JA NoThink, text)
  mero/*.parquet              meromorphic/Qwen3.8-27B-Distillation-40K       (text, <think> inline)
  whittle/*.parquet           logic65/whittle-distill-qwen3.8-27b            (input_ids + topk_ids)
  dao/*.parquet               DaoCloud/Qwen3.8-27B-Drafter-SFT               (input_ids + loss_mask)
  jonas/*.parquet             JonasLoos/Qwen3.8-27B-thinking-completions     (completion_ids)
  ukisai/*.parquet            ukisai/Qwen3.8-27B-multi-turn-agent-sft        (multi-turn text)
Any subset of these may be present.

Example
  python scripts/build_draft_vocab.py --data-dir DATA --tokenizer /path/to/Qwen3.8-27B \
      --size 48128 --out configs/draft_vocab/draft_vocab_48k_v2.txt \
      --compare /mnt/data2/qsa27b/draft_vocab_48k.txt --report-json configs/draft_vocab/draft_vocab_48k_v2.report.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

VOCAB_SIZE = 248320  # GGUF output.weight rows for Qwen3.8-27B (tokenizer: 248044 base + 33 added + padding)

DOMAIN_WEIGHTS = {
    "ja_think": 0.22,
    "ja_nothink": 0.18,
    "code": 0.22,
    "math": 0.13,
    "general": 0.13,
    "agent": 0.10,
    # Non-JA/EN languages (DaoCloud "aya": Hindi, Telugu, Punjabi, ...): kept visible in the report but nearly
    # unweighted, so their long tail does not take slots from the deployment languages.
    "multilingual": 0.02,
}

MERO_DOMAIN = {"code": "code", "math": "math", "science": "general", "logic": "general"}
WHITTLE_DOMAIN = {
    "code": "code", "math": "math", "gsm": "math", "chat": "general", "longctx": "general",
    "agentx": "agent", "agent1": "agent", "json": "agent",
}
DAO_DOMAIN = {"opencodeinstruct": "code", "aya": "multilingual"}  # everything else -> general
JONAS_DOMAIN = {"code": "code", "math": "math", "chat": "general"}


class Doc:
    __slots__ = ("stream", "domain", "ids", "prompt")

    def __init__(self, stream: str, domain: str, ids, prompt=None):
        self.stream = stream
        self.domain = domain
        self.ids = np.asarray(ids, dtype=np.int32)
        self.prompt = None if prompt is None else np.asarray(prompt, dtype=np.int32)


def _read_parquet(path: str, columns: list[str]) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path, columns=columns).to_pylist()


def _tokenize_texts(tok, texts: list[str], batch: int = 256) -> list[list[int]]:
    out: list[list[int]] = []
    for i in range(0, len(texts), batch):
        out.extend(tok(texts[i : i + batch], add_special_tokens=False)["input_ids"])
    return out


def load_docs(data_dir: Path, tok, caps: dict[str, int]) -> list[Doc]:
    docs: list[Doc] = []

    # 1. own JA <think> (vLLM token ids; clean rows only)
    for f in sorted(glob.glob(str(data_dir / "ja_think" / "shard_*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("finish_reason") != "stop" or not r.get("has_think_close"):
                    continue
                p = int(r["n_prompt_tokens"])
                docs.append(Doc("ja_think", "ja_think", r["input_ids"][p:], prompt=r["input_ids"][:p]))

    # 2. Takenoko JA NoThink (text)
    tk = data_dir / "takenoko" / "train.jsonl"
    if tk.exists():
        texts = []
        with open(tk, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                for m in r.get("messages") or []:
                    if m.get("role") == "assistant" and m.get("content"):
                        texts.append(m["content"])
        texts = texts[: caps.get("takenoko", len(texts))]
        for ids in _tokenize_texts(tok, texts):
            docs.append(Doc("takenoko", "ja_nothink", ids))

    # 3. meromorphic (text, <think> inline in assistant content)
    texts, doms = [], []
    for f in sorted(glob.glob(str(data_dir / "mero" / "*.parquet"))):
        for r in _read_parquet(f, ["messages", "domain"]):
            dom = MERO_DOMAIN.get(r.get("domain"), "general")
            for m in r["messages"]:
                if m.get("role") == "assistant" and m.get("content"):
                    texts.append(m["content"])
                    doms.append(dom)
    n = min(len(texts), caps.get("mero", len(texts)))
    for ids, dom in zip(_tokenize_texts(tok, texts[:n]), doms[:n]):
        docs.append(Doc(f"mero_{dom}", dom, ids))

    # 4. whittle (input_ids + teacher top-k ids)
    for f in sorted(glob.glob(str(data_dir / "whittle" / "*.parquet"))):
        for r in _read_parquet(f, ["kind", "input_ids", "n_prompt_tokens", "topk_ids"]):
            dom = WHITTLE_DOMAIN.get(r.get("kind"), "general")
            p = int(r["n_prompt_tokens"])
            docs.append(Doc(f"whittle_{dom}", dom, r["input_ids"][p:]))
            tk_ids = r.get("topk_ids") or []
            arg = [row[0] for row in tk_ids if row]
            if arg:
                docs.append(Doc(f"whittle_argmax_{dom}", dom, arg))

    # 5. DaoCloud (input_ids + loss_mask; system prompt is masked out)
    cnt = 0
    for f in sorted(glob.glob(str(data_dir / "dao" / "*.parquet"))):
        for r in _read_parquet(f, ["input_ids", "loss_mask", "source"]):
            if cnt >= caps.get("dao", 1 << 30):
                break
            ids = np.asarray(r["input_ids"], dtype=np.int32)
            msk = np.asarray(r["loss_mask"], dtype=bool)
            dom = DAO_DOMAIN.get(r.get("source"), "general")
            docs.append(Doc(f"dao_{dom}", dom, ids[msk]))
            cnt += 1

    # 6. JonasLoos (completion ids, finished rows only)
    for f in sorted(glob.glob(str(data_dir / "jonas" / "*.parquet"))):
        for r in _read_parquet(f, ["domain", "finish", "completion_ids"]):
            if r.get("finish") != "stop":
                continue
            dom = JONAS_DOMAIN.get(r.get("domain"), "general")
            docs.append(Doc(f"jonas_{dom}", dom, r["completion_ids"]))

    # 7. ukisai multi-turn agent (assistant turns only; tool / user observations excluded)
    texts = []
    for f in sorted(glob.glob(str(data_dir / "ukisai" / "*.parquet"))):
        for r in _read_parquet(f, ["conversations"]):
            turns = [m["content"] for m in r["conversations"] if m.get("role") == "assistant" and m.get("content")]
            if turns:
                texts.append("\n".join(turns))
            if len(texts) >= caps.get("ukisai", 1 << 30):
                break
    for ids in _tokenize_texts(tok, texts):
        docs.append(Doc("ukisai", "agent", ids))

    return docs


def forced_ids(tok) -> np.ndarray:
    added = [i for i in tok.added_tokens_decoder if i < VOCAB_SIZE]
    return np.unique(np.concatenate([np.arange(256, dtype=np.int64), np.asarray(added, dtype=np.int64)]))


def last_real_id(tok) -> int:
    return max(max(tok.added_tokens_decoder), tok.vocab_size - 1)


def build_scores(docs: list[Doc]) -> np.ndarray:
    counts: dict[str, np.ndarray] = {}
    stream_dom: dict[str, str] = {}
    for d in docs:
        if d.ids.size == 0:
            continue
        c = counts.get(d.stream)
        bc = np.bincount(d.ids, minlength=VOCAB_SIZE)[:VOCAB_SIZE]
        counts[d.stream] = bc if c is None else c + bc
        stream_dom[d.stream] = d.domain
    by_dom: dict[str, list[np.ndarray]] = defaultdict(list)
    for s, c in counts.items():
        tot = c.sum()
        if tot > 0:
            by_dom[stream_dom[s]].append(c / tot)
    score = np.zeros(VOCAB_SIZE, dtype=np.float64)
    for dom, freqs in by_dom.items():
        score += DOMAIN_WEIGHTS.get(dom, 0.0) * np.mean(freqs, axis=0)
    return score


def select(score: np.ndarray, forced: np.ndarray, size: int, max_id: int) -> np.ndarray:
    picked = np.zeros(VOCAB_SIZE, dtype=bool)
    picked[forced] = True
    s = score.copy()
    s[max_id + 1 :] = -1.0  # never pick GGUF padding rows
    s[picked] = -1.0
    need = size - int(picked.sum())
    order = np.argsort(-s, kind="stable")
    take = [i for i in order[: need * 2] if s[i] >= 0.0][:need]
    if len(take) < need:  # corpus too small: fill with lowest unused real ids (same rule as the engine pad)
        taken = set(take)
        rest = [i for i in range(max_id + 1) if not picked[i] and i not in taken]
        take += rest[: need - len(take)]
    picked[np.asarray(take, dtype=np.int64)] = True
    return np.flatnonzero(picked)


def tau_cap_stats(inl: np.ndarray, g: int) -> tuple[float, int]:
    n = inl.size
    if n <= g:
        return 0.0, 0
    false_pos = np.flatnonzero(~inl)
    idx = np.arange(n - g)
    if false_pos.size == 0:
        return float((1 + g) * idx.size), idx.size
    j = np.searchsorted(false_pos, idx, side="left")
    nf = np.where(j < false_pos.size, false_pos[np.minimum(j, false_pos.size - 1)], n)
    return float((1 + np.minimum(nf - idx, g)).sum()), idx.size


def evaluate(ids_list: np.ndarray, docs: list[Doc]) -> dict:
    lut = np.zeros(VOCAB_SIZE, dtype=bool)
    lut[ids_list] = True
    agg: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for d in docs:
        if d.ids.size == 0:
            continue
        key = d.domain if not d.stream.startswith("whittle_argmax") else "argmax(whittle)"
        inl = lut[d.ids]
        a = agg[key]
        a["tok"] += inl.size
        a["hit"] += float(inl.sum())
        if key != "argmax(whittle)":
            for g in (3, 5):
                s, m = tau_cap_stats(inl, g)
                a[f"cap{g}_s"] += s
                a[f"cap{g}_n"] += m
        if d.prompt is not None and d.prompt.size:
            pin = lut[d.prompt]
            agg["ja_prompt(copy)"]["tok"] += pin.size
            agg["ja_prompt(copy)"]["hit"] += float(pin.sum())
    out = {}
    for k, a in sorted(agg.items()):
        row = {"tokens": int(a["tok"]), "coverage": round(a["hit"] / max(1.0, a["tok"]), 5)}
        for g in (3, 5):
            if a.get(f"cap{g}_n"):
                row[f"tau_cap_g{g}"] = round(a[f"cap{g}_s"] / a[f"cap{g}_n"], 3)
        out[k] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--tokenizer", type=str, required=True, help="path or HF id of the Qwen3.8-27B tokenizer")
    ap.add_argument("--size", type=int, default=48128, help="list size (multiple of 256)")
    ap.add_argument("--sweep", type=str, default="32768,40960,48128,65536", help="extra sizes for the held-out table")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compare", type=Path, default=None, help="existing list to evaluate on the same held-out docs")
    ap.add_argument("--report-json", type=Path, default=None)
    ap.add_argument("--cap-mero", type=int, default=6000)
    ap.add_argument("--cap-ukisai", type=int, default=4000)
    args = ap.parse_args()
    if args.size % 256:
        raise SystemExit("--size must be a multiple of 256 (the engine pads to 256 otherwise)")

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    docs = load_docs(args.data_dir, tok, {"mero": args.cap_mero, "ukisai": args.cap_ukisai})
    forced = forced_ids(tok)
    max_id = last_real_id(tok)

    per_stream: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for d in docs:
        per_stream[d.stream][0] += 1
        per_stream[d.stream][1] += int(d.ids.size)
    print("[data] streams (docs, tokens):")
    for s, (nd, nt) in sorted(per_stream.items()):
        print(f"  {s:28s} {nd:7d} {nt:12,d}")

    # held-out split: alternate documents within each stream
    seen: dict[str, int] = defaultdict(int)
    build_half, held = [], []
    for d in docs:
        (build_half if seen[d.stream] % 2 == 0 else held).append(d)
        seen[d.stream] += 1

    report: dict = {"forced_ids": int(forced.size), "max_real_id": int(max_id), "domain_weights": DOMAIN_WEIGHTS,
                    "streams": {s: {"docs": v[0], "tokens": v[1]} for s, v in per_stream.items()}, "heldout": {}}
    if args.compare is not None and args.compare.exists():
        old = np.unique(np.asarray([int(x) for x in args.compare.read_text().split()], dtype=np.int64))
        old = old[(old >= 0) & (old < VOCAB_SIZE)]
        report["heldout"][f"current({args.compare.name}, n={old.size})"] = evaluate(old, held)
    score_half = build_scores(build_half)
    sizes = sorted({args.size, *[int(x) for x in args.sweep.split(",") if x.strip()]})
    for sz in sizes:
        report["heldout"][f"v2 n={sz}"] = evaluate(select(score_half, forced, sz, max_id), held)

    for name, table in report["heldout"].items():
        print(f"\n[held-out] {name}")
        for dom, row in table.items():
            caps = " ".join(f"{k}={v}" for k, v in row.items() if k.startswith("tau_cap"))
            print(f"  {dom:18s} cov={row['coverage']:.2%}  {caps}  (tokens={row['tokens']:,})")

    final = select(build_scores(docs), forced, args.size, max_id)
    assert final.size == args.size, final.size
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(str(int(i)) for i in final) + "\n", encoding="utf-8")
    ranges = {"0-255": 0, "256-151642": 0, "151643-199999": 0, "200000-248043": 0, "248044+": 0}
    for i in final:
        if i < 256:
            ranges["0-255"] += 1
        elif i < 151643:
            ranges["256-151642"] += 1
        elif i < 200000:
            ranges["151643-199999"] += 1
        elif i < 248044:
            ranges["200000-248043"] += 1
        else:
            ranges["248044+"] += 1
    report["final"] = {"size": int(final.size), "id_ranges": ranges, "out": str(args.out)}
    print(f"\n[final] wrote {final.size} ids -> {args.out}  ranges={ranges}")
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[final] report -> {args.report_json}")


if __name__ == "__main__":
    main()
