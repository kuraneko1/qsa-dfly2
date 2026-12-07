"""Phase 5 data pipeline (``--data-mix v2``): document-aligned rows, official Qwen3.8 chat format, held-out split.

What it fixes relative to the Phase 4 ``onpolicy`` mix (train_dfly2_online.py):

1. **Orphaned document tails.** Phase 4 concatenated documents and cut every ``seq_len`` tokens, carrying the
   remainder into the next row.  The teacher then saw the tail of a document *without its prompt*, starting at
   position 0 (35-52% of tokens for 4-6K-token documents).  Here every row holds exactly one document, from its
   first token, truncated at ``seq_len`` and right-padded to a length bucket.  Right padding is harmless for a
   causal teacher (GDN scan + causal QSA): positions before the padding are unaffected.
2. **Cross-document contamination.** No other document precedes a row, so the teacher state and the QSA block
   selection match a fresh conversation, including the short-context regime a 128-token benchmark measures.
3. **Chat format.** Prompts are rendered like Qwen/Qwen3.8-27B's ``chat_template.jinja``: think mode carries the
   default ``reasoning_effort=xhigh`` system instruction, NoThink ends the generation prompt with
   ``<think>\\n\\n</think>\\n\\n`` and has no system turn.  Completions are tokenised separately from the prompt
   (prompt ids + generated ids), which is how the generator produced them.
4. **Loss mask = generated tokens only.** Prompts, system text and tool observations are never anchors/labels.
5. **No raw web text.** fineweb / wikipedia are not target outputs and are dropped.
6. **Held-out split.** ~1% of documents (stable hash of a per-document key) are reserved for validation and never
   enter training, so multi-epoch streams cannot leak validation documents.

Sources (HF ids) and how they are read:
  higa2515/ja-think-qwen38-27b               input_ids + loss_mask (vLLM ids), clean rows only    -> ja
  Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K  messages, rendered NoThink                       -> ja
  logic65/whittle-distill-qwen3.8-27b        input_ids + n_prompt_tokens (kind -> domain)          -> code/math/en
  DaoCloud/Qwen3.8-27B-Drafter-SFT           input_ids + loss_mask (source -> domain, aya dropped) -> code/en
  meromorphic/Qwen3.8-27B-Distillation-40K   messages with inline <think>, rendered think          -> code/math/en
  JonasLoos/Qwen3.8-27B-thinking-completions prompt_ids + completion_ids (finish == stop)          -> code/math/en
  ukisai/Qwen3.8-27B-multi-turn-agent-sft    conversations with inline <think>, rendered think      -> en (agent)

``local_dir`` (same layout as scripts/build_draft_vocab.py: ja_think/, takenoko/, whittle/, dao/, mero/, jonas/,
ukisai/) replaces the Hub for offline smoke tests or pre-downloaded Colab data.
"""
from __future__ import annotations

import functools
import glob
import hashlib
import os
import random
import time
from dataclasses import dataclass
from typing import Callable, Iterator

PAD_ID = 248044  # <|endoftext|>; never a label (mask False), only fills bucket padding
DEFAULT_BUCKETS = (1024, 2048, 4096, 8192, 16384)
DEFAULT_JA_THINK_HF_ID = "higa2515/ja-think-qwen38-27b"

REASONING_INSTRUCTIONS = {
    "xhigh": (
        "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
        "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
    ),
    "medium": "",
    "low": (
        "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion "
        "without unnecessary elaboration."
    ),
}


# --------------------------------------------------------------------------------------------------------------
# Chat format (single user turn, optional system), mirroring Qwen/Qwen3.8-27B chat_template.jinja
# --------------------------------------------------------------------------------------------------------------
def render_prompt(user: str, think: bool, reasoning_effort: str = "xhigh", system: str | None = None) -> str:
    instr = REASONING_INSTRUCTIONS[reasoning_effort] if think else ""
    sys_text = (system or "").strip()
    out = ""
    if sys_text:
        out += "<|im_start|>system\n" + (instr + "\n\n" if instr else "") + sys_text + "<|im_end|>\n"
    elif instr:
        out += "<|im_start|>system\n" + instr + "<|im_end|>\n"
    out += "<|im_start|>user\n" + user.strip() + "<|im_end|>\n<|im_start|>assistant\n"
    out += "<think>\n" if think else "<think>\n\n</think>\n\n"
    return out


def split_think(content: str) -> tuple[str | None, str]:
    """Split assistant text with an inline ``<think>...</think>`` block into (reasoning, answer)."""
    c = content or ""
    if "</think>" not in c:
        return None, c.strip()
    head, answer = c.split("</think>", 1)
    reasoning = head.replace("<think>", "", 1)
    return reasoning.strip(), answer.strip()


def completion_text(reasoning: str | None, answer: str, think: bool) -> str:
    """Text the model generates after the generation prompt (ends with its EOS ``<|im_end|>``)."""
    if think:
        return (reasoning or "").strip() + "\n</think>\n\n" + answer.strip() + "<|im_end|>"
    return answer.strip() + "<|im_end|>"


@dataclass
class Doc:
    ids: list[int]
    mask: list[bool]  # True on generated tokens only
    source: str
    key: str


def encode_chat(tok, key: str, source: str, user: str, reasoning: str | None, answer: str, think: bool,
                reasoning_effort: str = "xhigh", system: str | None = None) -> Doc:
    p = tok.encode(render_prompt(user, think, reasoning_effort, system), add_special_tokens=False)
    c = tok.encode(completion_text(reasoning, answer, think), add_special_tokens=False)
    return Doc(p + c, [False] * len(p) + [True] * len(c), source, key)


def is_heldout(key: str, val_pct: float) -> bool:
    if val_pct <= 0:
        return False
    h = int(hashlib.sha1(key.encode("utf-8", "ignore")).hexdigest()[:8], 16) % 10000
    return h < int(round(val_pct * 100))


# --------------------------------------------------------------------------------------------------------------
# Per-source row converters (pure functions; return None to skip a row)
# --------------------------------------------------------------------------------------------------------------
def conv_own_think(source: str = "ja_think") -> Callable[[dict, object], Doc | None]:
    """Converter for self-generated on-policy Qwen3.8-27B JSONL shards (JA/EN/Code/Math, think & nothink)."""

    def _conv(row: dict, tok=None) -> Doc | None:
        if row.get("finish_reason") != "stop":
            return None
        is_nothink = str(row.get("mode") or "think").strip().lower() == "nothink"
        if not is_nothink and not row.get("has_think_close"):
            return None
        ids, msk = row.get("input_ids"), row.get("loss_mask")
        if not ids or not msk or len(ids) != len(msk):
            return None
        min_ans = 1 if is_nothink else 3
        if int(row.get("n_answer_tokens") or 0) < min_ans:
            return None
        return Doc(list(ids), [bool(x) for x in msk], source, str(row.get("id")))

    return _conv


conv_own_ja = conv_own_think("ja_think")


def conv_takenoko(row: dict, tok) -> Doc | None:
    msgs = row.get("messages") or []
    user = next((m.get("content") for m in msgs if m.get("role") == "user"), None)
    ans = next((m.get("content") for m in msgs if m.get("role") == "assistant"), None)
    if not user or not ans:
        return None
    reasoning, answer = split_think(ans)
    if reasoning:  # a stray think block: keep it as think-mode data
        return encode_chat(tok, str(row.get("id")), "takenoko", user, reasoning, answer, think=True)
    return encode_chat(tok, str(row.get("id")), "takenoko", user, None, answer, think=False)


def conv_pretok(ids_key: str = "input_ids", n_prompt_key: str = "n_prompt_tokens", key_field: str = "id",
                source: str = "whittle") -> Callable[[dict, object], Doc | None]:
    def _conv(row: dict, tok=None) -> Doc | None:
        ids = row.get(ids_key)
        if not ids:
            return None
        p = row.get(n_prompt_key)
        if p is None:
            p = row.get("answer_start")
        if p is None:
            return None
        p = int(p)
        return Doc(list(ids), [i >= p for i in range(len(ids))], source, str(row.get(key_field)))
    return _conv


def conv_dao(row: dict, tok=None, source: str = "dao") -> Doc | None:
    ids, msk = row.get("input_ids"), row.get("loss_mask")
    if not ids or not msk or len(ids) != len(msk):
        return None
    return Doc(list(ids), [bool(x) for x in msk], source, str(row.get("primary_id") or row.get("row_id")))


def conv_jonas(row: dict, tok=None, source: str = "jonas") -> Doc | None:
    if row.get("finish") != "stop":
        return None
    p, c = row.get("prompt_ids") or [], row.get("completion_ids") or []
    if not p or not c:
        return None
    return Doc(list(p) + list(c), [False] * len(p) + [True] * len(c), source, str(row.get("id")))


def _first_user_key(row: dict, msg_key: str) -> str | None:
    k = row.get("trial_name") or row.get("id")
    if k:
        return str(k)
    msgs = row.get(msg_key) or []
    user = next((m.get("content") for m in msgs if m.get("role") == "user"), None)
    if not user:
        return None
    return hashlib.sha1(user.encode("utf-8", "ignore")).hexdigest()


def conv_think_messages(
    source: str,
    msg_key: str = "messages",
    reasoning_effort: str = "xhigh",
) -> Callable[[dict, object], Doc | None]:
    """meromorphic / ukisai: optional system + first user turn + first assistant turn with non-empty think block."""
    def _conv(row: dict, tok) -> Doc | None:
        msgs = row.get(msg_key) or []
        sys_msg = next(
            (m.get("content") for m in msgs if m.get("role") == "system" and isinstance(m.get("content"), str) and m.get("content").strip()),
            None,
        )
        user = next((m.get("content") for m in msgs if m.get("role") == "user"), None)
        ans = next((m.get("content") for m in msgs if m.get("role") == "assistant"), None)
        if not user or not ans:
            return None
        reasoning, answer = split_think(ans)
        if not reasoning:
            return None
        if sys_msg:
            xhigh = REASONING_INSTRUCTIONS.get("xhigh", "")
            if xhigh and sys_msg.strip().startswith(xhigh):
                sys_msg = sys_msg.strip()[len(xhigh):].strip() or None
        key = _first_user_key(row, msg_key) or hashlib.sha1(user.encode("utf-8", "ignore")).hexdigest()
        return encode_chat(tok, key, source, user, reasoning, answer, think=True,
                           reasoning_effort=reasoning_effort, system=sys_msg)
    return _conv


def _find_subseq(seq: list[int], sub: list[int], start: int = 0) -> int:
    """Return first index >= ``start`` where ``sub`` appears contiguously in ``seq``, or -1."""
    m = len(sub)
    if m == 0:
        return start if 0 <= start <= len(seq) else -1
    limit = len(seq) - m + 1
    first = sub[0]
    for i in range(max(0, start), limit):
        if seq[i] == first and seq[i : i + m] == sub:
            return i
    return -1


def extract_user_turn_ids(ids: list[int], user_prefix: list[int], im_end_id: int) -> list[int] | None:
    """Extract the first user turn's token IDs bounded by ``user_prefix`` and ``im_end_id``."""
    if not ids or not user_prefix:
        return None
    pos = _find_subseq(ids, user_prefix)
    if pos < 0:
        return None
    val_start = pos + len(user_prefix)
    for j in range(val_start, len(ids)):
        if ids[j] == im_end_id:
            return ids[val_start:j]
    return ids[val_start:]


def user_prompt_hash_from_ids(ids: list[int], user_prefix: list[int], im_end_id: int, tokenizer) -> str | None:
    """Return normalized SHA-1 of the first user turn extracted from tokenized ``ids``."""
    turn_ids = extract_user_turn_ids(ids, user_prefix, im_end_id)
    if not turn_ids:
        return None
    if hasattr(tokenizer, "decode"):
        text = str(tokenizer.decode(turn_ids, skip_special_tokens=False) or "")
        norm = " ".join(text.split()).lower()
        if not norm:
            return None
        return hashlib.sha1(norm.encode("utf-8", "ignore")).hexdigest()
    raw = ",".join(str(x) for x in turn_ids)
    return hashlib.sha1(raw.encode("utf-8", "ignore")).hexdigest()


def infer_effort_bucket_from_ids(ids: list[int], mask: list[bool], tokenizer) -> str:
    """Classify a v2 document row into ``none`` / ``low`` / ``medium`` / ``xhigh`` from its prompt prefix."""
    p_end = next((i for i, m in enumerate(mask) if m), len(ids))
    prefix = list(ids[:p_end])
    if hasattr(tokenizer, "encode"):
        close_toks = list(tokenizer.encode("</think>", add_special_tokens=False))
        if close_toks and _find_subseq(prefix, close_toks) >= 0:
            return "none"
        if hasattr(tokenizer, "decode"):
            ptxt = str(tokenizer.decode(prefix, skip_special_tokens=False) or "")
            if REASONING_INSTRUCTIONS["xhigh"] in ptxt or "Reasoning effort is set to xhigh." in ptxt:
                return "xhigh"
            if REASONING_INSTRUCTIONS["low"] in ptxt or "Reasoning effort is set to low." in ptxt:
                return "low"
            return "medium"
        xhigh_toks = list(tokenizer.encode("Reasoning effort is set to xhigh.", add_special_tokens=False))
        if xhigh_toks and _find_subseq(prefix, xhigh_toks) >= 0:
            return "xhigh"
        low_toks = list(tokenizer.encode("Reasoning effort is set to low.", add_special_tokens=False))
        if low_toks and _find_subseq(prefix, low_toks) >= 0:
            return "low"
        return "medium"
    if hasattr(tokenizer, "decode"):
        ptxt = str(tokenizer.decode(prefix, skip_special_tokens=False) or "")
        if "</think>" in ptxt:
            return "none"
        if "Reasoning effort is set to xhigh." in ptxt:
            return "xhigh"
        if "Reasoning effort is set to low." in ptxt:
            return "low"
    return "medium"


# --------------------------------------------------------------------------------------------------------------
# Document -> fixed-shape training row
# --------------------------------------------------------------------------------------------------------------
def has_valid_anchor(msk: list[bool], gamma: int = 5) -> bool:
    """Whether msk contains at least one valid anchor (index >= 1 with gamma + 1 contiguous True tokens)."""
    need = gamma + 1
    run = 0
    for flag in msk[1:]:
        if flag:
            run += 1
            if run >= need:
                return True
        else:
            run = 0
    return False


def doc_to_row(doc: Doc, seq_len: int, buckets: tuple[int, ...] = DEFAULT_BUCKETS, gamma: int = 5,
               pad_id: int = PAD_ID) -> tuple[list[int], list[bool], list[int]] | None:
    """One document per row: truncate at seq_len, right-pad to the smallest bucket >= its length.

    Returns (ids, mask, doc_id) with doc_id = 0 on real tokens and -1 on padding, or None when the truncated
    document has no valid anchor (at least gamma + 1 contiguous generated tokens starting at index >= 1).
    """
    ids, msk = doc.ids[:seq_len], doc.mask[:seq_len]
    if not has_valid_anchor(msk, gamma):
        return None
    n = len(ids)
    sizes = sorted(b for b in buckets if b <= seq_len) or [seq_len]
    if sizes[-1] != seq_len:
        sizes.append(seq_len)
    tgt = next(b for b in sizes if b >= n)
    pad = tgt - n
    return ids + [pad_id] * pad, msk + [False] * pad, [0] * n + [-1] * pad


# --------------------------------------------------------------------------------------------------------------
# Streaming sources
# --------------------------------------------------------------------------------------------------------------
@dataclass
class Source:
    name: str
    hf_id: str
    local_sub: str
    local_glob: str
    conv: Callable[[dict, object], Doc | None]
    columns: tuple[str, ...]  # parquet column projection on the Hub; () for JSON-lines sources
    keep: Callable[[dict], bool] | None = None
    key_fn: Callable[[dict], str | None] | None = None
    revision: str | None = None


def _rows_once(src: Source, seed: int, epoch: int, local_dir: str | None) -> Iterator[dict]:
    from datasets import load_dataset

    if local_dir:
        files = sorted(glob.glob(os.path.join(local_dir, src.local_sub, src.local_glob)))
        if not files:
            return
        builder = "json" if files[0].endswith(".jsonl") else "parquet"
        ds = load_dataset(builder, data_files=files, split="train", streaming=True)
    else:
        # column projection only for parquet-backed sources (whittle carries large top-k columns we do not need)
        kw = {"columns": list(src.columns)} if src.columns else {}
        if src.revision:
            kw["revision"] = src.revision
        ds = load_dataset(src.hf_id, split="train", streaming=True, **kw)
    ds = ds.shuffle(seed=seed + epoch * 997, buffer_size=512)
    yield from ds


def iter_docs(src: Source, tok, seed: int, split: str, val_pct: float, local_dir: str | None = None,
              max_epochs: int | None = None) -> Iterator[Doc]:
    """Infinite (or max_epochs) stream of Docs for one source, restricted to the train or val split."""
    epoch = 0
    consecutive_errors = 0
    while max_epochs is None or epoch < max_epochs:
        got = 0
        had_error = False
        try:
            for row in _rows_once(src, seed, epoch, local_dir):
                if src.keep is not None and not src.keep(row):
                    continue
                if src.key_fn is not None:
                    k = src.key_fn(row)
                    if k is not None and is_heldout(k, val_pct) != (split == "val"):
                        continue
                doc = src.conv(row, tok)
                if doc is None:
                    continue
                if is_heldout(doc.key, val_pct) != (split == "val"):
                    continue
                got += 1
                consecutive_errors = 0
                yield doc
        except Exception as e:  # network hiccups on the Hub: retry with exponential backoff
            err_l = f"{type(e).__name__}: {e}".lower()
            if any(k in err_l for k in ("401", "403", "unauthorized", "gated", "repositorynotfound", "not found")):
                print(
                    f"[data_v2] fatal auth/not-found error on {src.name} ({type(e).__name__}: {e}); source disabled",
                    flush=True,
                )
                return
            had_error = True
            consecutive_errors += 1
            backoff = min(60.0, 2.0 * (2 ** min(consecutive_errors - 1, 5)))
            print(
                f"[data_v2] warning on {src.name} (epoch={epoch}, err#{consecutive_errors}): {e} (sleep {backoff:.1f}s)",
                flush=True,
            )
            time.sleep(backoff)
        if not had_error:
            consecutive_errors = 0
            if got == 0 and epoch >= 1:
                print(f"[data_v2] {src.name}: no rows for split={split}; source disabled", flush=True)
                return
        epoch += 1


WHITTLE_DOMAIN = {"code": "code", "math": "math", "gsm": "math", "chat": "en", "longctx": "en",
                  "agentx": "en", "agent1": "en", "json": "en"}
DAO_DOMAIN = {"opencodeinstruct": "code", "opb": "en", "chat": "en", "structured": "en"}  # aya: dropped
MERO_DOMAIN = {"code": "code", "math": "math", "science": "en", "logic": "en"}
JONAS_DOMAIN = {"code": "code", "math": "math", "chat": "en"}


def make_sources(ja_nothink_weight: float = 0.4,
                 ja_think_hf_id: str = DEFAULT_JA_THINK_HF_ID,
                 ja_think_revision: str | None = None,
                 en_think_hf_id: str = "",
                 en_own_weight: float = 0.0,
                 en_think_revision: str | None = None,
                 code_think_hf_id: str = "",
                 code_own_weight: float = 0.0,
                 code_think_revision: str | None = None,
                 math_think_hf_id: str = "",
                 math_own_weight: float = 0.0,
                 math_think_revision: str | None = None) -> dict[str, list[tuple[Source, float]]]:
    """Domain -> [(source, weight)] for the four trainer domains (math / code / en / ja)."""
    w_nt = max(0.0, min(1.0, float(ja_nothink_weight)))
    ja_hf_id = (ja_think_hf_id or DEFAULT_JA_THINK_HF_ID).strip() or DEFAULT_JA_THINK_HF_ID
    ja_rev = (ja_think_revision or "").strip() or None

    def _id_key(r: dict) -> str | None:
        v = r.get("id")
        return str(v) if v is not None else None

    def _dao_key(r: dict) -> str | None:
        v = r.get("primary_id") or r.get("row_id")
        return str(v) if v is not None else None

    def whittle(dom):
        return Source(f"whittle_{dom}", "logic65/whittle-distill-qwen3.8-27b", "whittle", "*.parquet",
                      conv_pretok(source=f"whittle_{dom}"), ("id", "kind", "input_ids", "n_prompt_tokens", "answer_start"),
                      keep=lambda r, d=dom: WHITTLE_DOMAIN.get(r.get("kind")) == d,
                      key_fn=_id_key)

    def dao(dom):
        return Source(f"dao_{dom}", "DaoCloud/Qwen3.8-27B-Drafter-SFT", "dao", "*.parquet",
                      functools.partial(conv_dao, source=f"dao_{dom}"),
                      ("input_ids", "loss_mask", "source", "row_id", "primary_id"),
                      keep=lambda r, d=dom: DAO_DOMAIN.get(r.get("source")) == d,
                      key_fn=_dao_key)

    def mero(dom):
        return Source(f"mero_{dom}", "meromorphic/Qwen3.8-27B-Distillation-40K", "mero", "*.parquet",
                      conv_think_messages(f"mero_{dom}", reasoning_effort="medium"), ("messages", "domain"),
                      keep=lambda r, d=dom: MERO_DOMAIN.get(r.get("domain")) == d,
                      key_fn=lambda r: _first_user_key(r, "messages"))

    def jonas(dom):
        return Source(f"jonas_{dom}", "JonasLoos/Qwen3.8-27B-thinking-completions", "jonas", "train-*.parquet",
                      functools.partial(conv_jonas, source=f"jonas_{dom}"),
                      ("id", "domain", "finish", "prompt_ids", "completion_ids"),
                      keep=lambda r, d=dom: JONAS_DOMAIN.get(r.get("domain")) == d,
                      key_fn=_id_key)

    own_ja = Source("ja_think", ja_hf_id, "ja_think", "shard_*.jsonl", conv_own_ja, (),
                    key_fn=_id_key, revision=ja_rev)
    takenoko = Source("takenoko", "Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K", "takenoko", "*.jsonl",
                      conv_takenoko, (), key_fn=_id_key)
    ukisai = Source("ukisai", "ukisai/Qwen3.8-27B-multi-turn-agent-sft", "ukisai", "*.parquet",
                    conv_think_messages("ukisai", msg_key="conversations"), ("conversations", "trial_name"),
                    key_fn=lambda r: _first_user_key(r, "conversations"))
    if w_nt <= 0.0:
        ja_sources = [(own_ja, 1.0)]
    elif w_nt >= 1.0:
        ja_sources = [(takenoko, 1.0)]
    else:
        ja_sources = [(own_ja, round(1.0 - w_nt, 6)), (takenoko, round(w_nt, 6))]

    def _blend_own(
        dom: str,
        hf_id: str,
        own_w: float,
        base: list[tuple[Source, float]],
        revision: str | None = None,
    ) -> list[tuple[Source, float]]:
        clean_id = (hf_id or "").strip()
        w_val = float(own_w)
        if not clean_id or w_val <= 0.0:
            return base
        src_name = f"{dom}_think"
        clean_rev = (revision or "").strip() or None
        own_src = Source(
            src_name, clean_id, src_name, "shard_*.jsonl", conv_own_think(src_name), (),
            key_fn=_id_key, revision=clean_rev,
        )
        w = min(1.0, w_val)
        if w >= 1.0:
            return [(own_src, 1.0)]
        base_tot = max(1e-12, sum(float(bw) for _, bw in base))
        scaled = [(s, round(float(bw) * (1.0 - w) / base_tot, 6)) for s, bw in base]
        return [(own_src, round(w, 6))] + scaled

    code_base = [(whittle("code"), 1.0), (dao("code"), 1.0), (mero("code"), 1.0), (jonas("code"), 0.5)]
    math_base = [(whittle("math"), 1.0), (mero("math"), 1.0), (jonas("math"), 0.5)]
    en_base = [(dao("en"), 1.0), (mero("en"), 1.0), (jonas("en"), 0.5), (whittle("en"), 1.0), (ukisai, 0.7)]
    return {
        "ja": ja_sources,
        "code": _blend_own("code", code_think_hf_id, code_own_weight, code_base, code_think_revision),
        "math": _blend_own("math", math_think_hf_id, math_own_weight, math_base, math_think_revision),
        "en": _blend_own("en", en_think_hf_id, en_own_weight, en_base, en_think_revision),
    }


def domain_row_stream(dom_sources: list[tuple[Source, float]], tok, seq_len: int, buckets: tuple[int, ...],
                      gamma: int, seed: int, split: str, val_pct: float, local_dir: str | None = None,
                      stats: dict | None = None, stats_lock=None) -> Iterator[tuple[list[int], list[bool], list[int]]]:
    """Weighted interleave of a domain's sources, yielding doc-aligned rows."""
    from contextlib import nullcontext

    rng = random.Random(seed)
    its = [iter_docs(s, tok, seed + 31 * i, split, val_pct, local_dir) for i, (s, _) in enumerate(dom_sources)]
    w = [float(x) for _, x in dom_sources]
    alive = list(range(len(its)))
    lock_ctx = stats_lock if stats_lock is not None else nullcontext()
    while alive:
        i = rng.choices(alive, weights=[w[k] for k in alive])[0]
        try:
            doc = next(its[i])
        except StopIteration:
            alive.remove(i)
            continue
        row = doc_to_row(doc, seq_len, buckets, gamma)
        if stats is not None:
            row_gen_tok = sum(row[1]) if row is not None else 0
            is_trunc = len(doc.ids) > seq_len
            with lock_ctx:
                st = stats.setdefault(doc.source, {"docs": 0, "rows": 0, "gen_tok": 0, "truncated": 0})
                st["docs"] += 1
                if is_trunc:
                    st["truncated"] += 1
                if row is not None:
                    st["rows"] += 1
                    st["gen_tok"] += row_gen_tok
        if row is not None:
            yield row


def build_domain_streams(tok, seq_len: int, gamma: int = 5, seed: int = 2026, split: str = "train",
                         val_pct: float = 1.0, buckets: tuple[int, ...] = DEFAULT_BUCKETS,
                         local_dir: str | None = None, stats: dict | None = None, stats_lock=None,
                         ja_nothink_weight: float = 0.4,
                         ja_think_hf_id: str = DEFAULT_JA_THINK_HF_ID,
                         ja_think_revision: str | None = None,
                         en_think_hf_id: str = "",
                         en_own_weight: float = 0.0,
                         en_think_revision: str | None = None,
                         code_think_hf_id: str = "",
                         code_own_weight: float = 0.0,
                         code_think_revision: str | None = None,
                         math_think_hf_id: str = "",
                         math_own_weight: float = 0.0,
                         math_think_revision: str | None = None) -> dict[str, Iterator]:
    srcs = make_sources(ja_nothink_weight=ja_nothink_weight, ja_think_hf_id=ja_think_hf_id,
                        ja_think_revision=ja_think_revision,
                        en_think_hf_id=en_think_hf_id, en_own_weight=en_own_weight,
                        en_think_revision=en_think_revision,
                        code_think_hf_id=code_think_hf_id, code_own_weight=code_own_weight,
                        code_think_revision=code_think_revision,
                        math_think_hf_id=math_think_hf_id, math_own_weight=math_own_weight,
                        math_think_revision=math_think_revision)
    return {
        dom: domain_row_stream(
            lst, tok, seq_len, buckets, gamma, seed + 101 * k, split, val_pct, local_dir, stats, stats_lock=stats_lock
        )
        for k, (dom, lst) in enumerate(srcs.items())
    }


# --------------------------------------------------------------------------------------------------------------
# Anchors
# --------------------------------------------------------------------------------------------------------------
def anchor_pool_v2(mask, doc_id, gamma: int = 5):
    """Anchors A whose token and the next gamma labels are all generated tokens of the (single) document.

    Unlike the Phase 4 pool there is no lower bound of 64 and no 15% share of non-assistant anchors: the first
    generated token (deployment's first DFly2 round, with a short fresh context) is a valid anchor.
    """
    import torch

    n = int(mask.shape[0])
    if n < gamma + 2:
        return torch.empty(0, dtype=torch.long)
    cand = torch.arange(1, n - gamma, dtype=torch.long)
    offs = torch.arange(0, gamma + 1, dtype=torch.long)
    win = cand.unsqueeze(1) + offs.unsqueeze(0)
    ok = mask[win].all(dim=-1) & (doc_id[win] >= 0).all(dim=-1)
    return cand[ok]


def sample_anchors(pool, anchors_per_seq: int, anchor_batch: int, generator=None,
                   early_boost: float = 0.0, early_window: int = 256):
    """Without replacement, a multiple of anchor_batch, at most anchors_per_seq; optional early-response boost."""
    import torch

    boost = float(early_boost)
    if not (0.0 <= boost <= 1.0):
        raise ValueError(f"early_boost must be in [0, 1], got {early_boost}")
    n = int(pool.numel())
    if n == 0:
        return pool
    if n < anchor_batch:
        idx = torch.randint(0, n, (anchor_batch,), generator=generator)
        return pool[idx]
    k = min(anchors_per_seq, (n // anchor_batch) * anchor_batch)
    if boost <= 0.0:
        return pool[torch.randperm(n, generator=generator)[:k]]

    origin_sorted, _ = torch.sort(pool)
    if origin_sorted.numel() > 1:
        gap = (origin_sorted[1:] - origin_sorted[:-1]) > 1
        turn_starts = torch.cat((origin_sorted[:1], origin_sorted[1:][gap]))
    else:
        turn_starts = origin_sorted[:1]
    start_idx = (torch.searchsorted(turn_starts, pool, right=True) - 1).clamp(min=0)
    turn_offsets = pool - turn_starts[start_idx]
    early_mask = turn_offsets < int(early_window)
    early_pool = pool[early_mask]
    late_pool = pool[~early_mask]
    # Treat early_boost as a minimum floor so short/low-effort/NoThink traces are never downsampled below uniform.
    if early_pool.numel() == 0 or (int(early_pool.numel()) / n) >= boost:
        return pool[torch.randperm(n, generator=generator)[:k]]
    n_early = min(int(early_pool.numel()), int(round(k * boost)))
    n_late = min(int(late_pool.numel()), k - n_early)
    if n_early + n_late < k:
        n_early = min(int(early_pool.numel()), k - n_late)

    parts = []
    if n_early > 0:
        parts.append(early_pool[torch.randperm(int(early_pool.numel()), generator=generator)[:n_early]])
    if n_late > 0:
        parts.append(late_pool[torch.randperm(int(late_pool.numel()), generator=generator)[:n_late]])
    chosen = torch.cat(parts, dim=0)
    return chosen[torch.randperm(chosen.numel(), generator=generator)]
