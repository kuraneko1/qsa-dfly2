#!/usr/bin/env python3
"""Build immutable, decontaminated, low-first frozen prompt pools for 3-parallel Colab G4 datagen.

Prepares local CPU ``prompts_pool.json`` + ``pool_report.json`` per domain (``code``, ``math``, ``en``,
``ja-supp``) aligned with DFly2 ``DFly-SFT`` sub-domains while balancing Qwen3.8-27B's 4 serving modes
(``low`` daily driver, ``medium``, ``xhigh``, ``nothink``) after blending with existing xhigh-heavy corpora.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Callable, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qsa_dfly2 import data_v2  # noqa: E402
from gen_ja_think_vllm import _extract_user_prompt  # noqa: E402

DEFAULT_MODEL_ID = "Qwen/Qwen3.8-27B"
DEFAULT_DECONTAM_FILE = REPO_ROOT / "configs" / "decontam_eval_prompts.jsonl"
DEFAULT_LOCAL_JA_T10_DIR = Path("/home/ryu/projects/qsa-dfly2-datagen/runs/ja-think-t10-final")

EFFORT_MAX_TOKENS_OPTION_B: dict[str, int] = {
    "xhigh": 12288,
    "medium": 6144,
    "low": 3072,
    "none": 3072,
}

EFFORT_MAX_TOKENS_OPTION_A: dict[str, int] = {
    "xhigh": 7680,
    "medium": 4096,
    "low": 2048,
    "none": 2048,
}

# Weight-normalized 9-source Japanese prompt recipe (strict sum = 1.000, weighted think_prob = 0.5001)
JA_PROMPT_SOURCES_NORMALIZED: tuple[tuple[str, str | None, str, float, float], ...] = (
    ("llm-jp/magpie-sft-v1.0", None, "train", 0.245, 0.48),
    ("Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K", None, "train", 0.140, 0.35),
    ("llm-jp/llm-jp-instructions", None, "train", 0.005, 0.40),
    ("llm-jp/wizardlm8x22b-logical-math-coding-sft-ja", None, "train", 0.220, 0.55),
    ("Kendamarron/magpie-japanese-math-instruction-17k-qwen2.5-bakeneko-32b-instruct", None, "train", 0.080, 0.65),
    ("SousiOmine/AceReason-Math-Japanese", None, "train", 0.070, 0.65),
    ("p1atdev/ja-stackoverflow", "simple", "train", 0.130, 0.45),
    ("ronantakizawa/python-code-instructions-japanese", None, "train", 0.060, 0.45),
    ("Takenoko12345678/Japanese-Code-Review-OSS", None, "train", 0.050, 0.55),
)


@dataclass(frozen=True)
class SourceSpec:
    dataset: str
    config: str | None
    split: str
    weight: float
    think_prob: float
    kind: str = "generic"  # generic | swe_smith | nemotron_tools | ja
    subsource_col: str | None = None
    max_subsource_share: float = 1.0
    max_prompt_tokens: int = 3072
    parquet_shuffled: bool = False
    max_scan_rows: int = 120_000
    columns: tuple[str, ...] = ()


DOMAIN_SPECS: dict[str, dict] = {
    "code": {
        "target_prompts": 15000,
        "effort_mix": (("low", 0.50), ("medium", 0.35), ("xhigh", 0.15)),
        "sources": (
            SourceSpec(
                "PrimeIntellect/verifiable-coding-problems", "default", "train",
                weight=0.25, think_prob=0.90, subsource_col="source",
                max_subsource_share=0.35, parquet_shuffled=True, max_scan_rows=180_000,
                columns=("source", "prompt"),
            ),
            SourceSpec(
                "open-r1/codeforces", "verifiable-prompts", "train",
                weight=0.10, think_prob=0.90, parquet_shuffled=True,
                columns=("prompt",),
            ),
            SourceSpec(
                "nvidia/OpenCodeInstruct", None, "train",
                weight=0.15, think_prob=0.60, subsource_col="domain",
                max_subsource_share=0.90, parquet_shuffled=True,
                columns=("domain", "input"),
            ),
            SourceSpec(
                "SWE-bench/SWE-smith-trajectories", "default", "xml",
                weight=0.15, think_prob=0.55, kind="swe_smith",
                max_prompt_tokens=4096, parquet_shuffled=True, max_scan_rows=80_000,
                columns=("resolved", "messages"),
            ),
            SourceSpec(
                "ise-uiuc/Magicoder-Evol-Instruct-110K", None, "train",
                weight=0.20, think_prob=0.45, parquet_shuffled=True,
            ),
            SourceSpec(
                "m-a-p/CodeFeedback-Filtered-Instruction", None, "train",
                weight=0.15, think_prob=0.50, subsource_col="lang",
                max_subsource_share=0.75, parquet_shuffled=True,
            ),
        ),
    },
    "math": {
        "target_prompts": 12000,
        "effort_mix": (("low", 0.50), ("medium", 0.35), ("xhigh", 0.15)),
        "sources": (
            SourceSpec(
                "open-r1/OpenR1-Math-220k", "default", "train",
                weight=0.35, think_prob=0.95, subsource_col="source",
                max_subsource_share=0.75, parquet_shuffled=True,
                columns=("source", "problem"),
            ),
            SourceSpec(
                "nvidia/OpenMathReasoning", "default", "cot",
                weight=0.30, think_prob=0.95, subsource_col="problem_source",
                max_subsource_share=0.75, parquet_shuffled=True, max_scan_rows=180_000,
                columns=("problem_source", "problem"),
            ),
            SourceSpec(
                "nvidia/Nemotron-Post-Training-Dataset-v1", "default", "math",
                weight=0.20, think_prob=0.65, parquet_shuffled=True, max_scan_rows=180_000,
                columns=("messages",),
            ),
            SourceSpec(
                "openai/gsm8k", "main", "train",
                weight=0.15, think_prob=0.20,
                columns=("question",),
            ),
        ),
    },
    "en": {
        "target_prompts": 15000,
        "effort_mix": (("low", 0.55), ("medium", 0.35), ("xhigh", 0.10)),
        "sources": (
            SourceSpec(
                "nvidia/Nemotron-Post-Training-Dataset-v1", "default", "stem",
                weight=0.25, think_prob=0.55, parquet_shuffled=True, max_scan_rows=220_000,
                columns=("messages",),
            ),
            SourceSpec(
                "argilla/magpie-ultra-v0.1", None, "train",
                weight=0.15, think_prob=0.45, subsource_col="primary_tag",
                max_subsource_share=0.30, parquet_shuffled=True, max_scan_rows=55_000,
                columns=("primary_tag", "instruction"),
            ),
            SourceSpec(
                "nvidia/Nemotron-Post-Training-Dataset-v1", "default", "tool_calling",
                weight=0.15, think_prob=0.75, kind="nemotron_tools",
                max_prompt_tokens=4096, parquet_shuffled=True,
                columns=("messages", "metadata"),
            ),
            SourceSpec(
                "allenai/tulu-3-sft-mixture", "default", "train",
                weight=0.15, think_prob=0.60, subsource_col="source",
                max_subsource_share=0.20, parquet_shuffled=True, max_scan_rows=180_000,
                columns=("source", "messages"),
            ),
            SourceSpec(
                "mlabonne/open-perfectblend", "default", "train",
                weight=0.15, think_prob=0.50, subsource_col="source",
                max_subsource_share=0.20, parquet_shuffled=True,
                columns=("source", "conversations"),
            ),
            SourceSpec(
                "HuggingFaceH4/ultrachat_200k", "default", "train_sft",
                weight=0.15, think_prob=0.40, parquet_shuffled=True,
                columns=("messages",),
            ),
        ),
    },
    "ja-supp": {
        "target_prompts": 8000,
        "effort_mix": (("medium", 1.00),),
        "sources": tuple(
            SourceSpec(
                ds, cfg, sp, weight=w, think_prob=tp, kind="ja", parquet_shuffled=True,
            )
            for ds, cfg, sp, w, tp in JA_PROMPT_SOURCES_NORMALIZED
        ),
    },
}


def normalize_text(text: str) -> str:
    return " ".join((text or "").split()).lower()


def norm_sha1(text: str) -> str:
    return hashlib.sha1(normalize_text(text).encode("utf-8", "ignore")).hexdigest()


def _has_cjk(text: str) -> bool:
    return any("\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff" for ch in text)


def _extract_word_13grams(norm: str) -> set[str]:
    words = re.findall(r"[a-z0-9_]+", norm)
    if len(words) < 13:
        return set()
    return {" ".join(words[i : i + 13]) for i in range(len(words) - 12)}


def _extract_cjk_24grams(norm: str) -> set[str]:
    if not _has_cjk(norm):
        return set()
    compact = re.sub(r"\s+", "", norm)
    if len(compact) < 24:
        return set()
    return {compact[i : i + 24] for i in range(len(compact) - 23)}


class DecontamIndex:
    """Fast SHA-1 + 13-word-gram + 24-CJK-char-gram decontamination matcher."""

    def __init__(self) -> None:
        self.exact_hashes: set[str] = set()
        self.word_13grams: set[str] = set()
        self.cjk_24grams: set[str] = set()

    def add_text(self, text: str, *, include_ngrams: bool = True) -> None:
        norm = normalize_text(text)
        if not norm:
            return
        self.exact_hashes.add(hashlib.sha1(norm.encode("utf-8", "ignore")).hexdigest())
        if include_ngrams:
            self.word_13grams.update(_extract_word_13grams(norm))
            self.cjk_24grams.update(_extract_cjk_24grams(norm))

    def add_hash(self, digest: str) -> None:
        if digest:
            self.exact_hashes.add(digest)

    def match_reason(self, text: str) -> str | None:
        norm = normalize_text(text)
        if not norm:
            return "empty"
        h = hashlib.sha1(norm.encode("utf-8", "ignore")).hexdigest()
        if h in self.exact_hashes:
            return "sha1"
        if self.word_13grams:
            for ng in _extract_word_13grams(norm):
                if ng in self.word_13grams:
                    return "word13"
        if self.cjk_24grams:
            for cg in _extract_cjk_24grams(norm):
                if cg in self.cjk_24grams:
                    return "cjk24"
        return None


def load_decontam_index(decontam_path: Path | None) -> tuple[DecontamIndex, int]:
    idx = DecontamIndex()
    if decontam_path is None:
        return idx, 0
    if not decontam_path.exists():
        raise FileNotFoundError(f"Decontamination file not found: {decontam_path}")
    count = 0
    for line in decontam_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("{"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    val = obj.get("prompt") or obj.get("text") or obj.get("question")
                    if isinstance(val, str) and val.strip():
                        idx.add_text(val, include_ngrams=True)
                        count += 1
                        continue
            except json.JSONDecodeError:
                pass
        idx.add_text(s, include_ngrams=True)
        count += 1
    return idx, count


def extract_prompt_item(row: dict, spec: SourceSpec) -> dict | None:
    """Extract normalized ``{prompt, system, tools, subsource}`` respecting dataset-specific schemas."""
    default_sub = f"{spec.dataset}/{spec.split}" if spec.split != "train" else spec.dataset
    sub_val = str(row.get(spec.subsource_col) or "unknown").strip() if spec.subsource_col else default_sub
    if spec.kind == "swe_smith":
        if row.get("resolved") is not True:
            return None
        raw_msgs = row.get("messages")
        if isinstance(raw_msgs, str):
            try:
                msgs = json.loads(raw_msgs)
            except json.JSONDecodeError:
                return None
        else:
            msgs = raw_msgs
        if not isinstance(msgs, list):
            return None
        sys_txt = None
        user_txt = None
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "").lower()
            c = m.get("content")
            if role == "system" and sys_txt is None and isinstance(c, str) and c.strip():
                sys_txt = c.strip()
            elif role == "user" and isinstance(c, str) and c.strip():
                user_txt = c.strip()
                break
        if not user_txt or len(user_txt) < 10:
            return None
        return {"prompt": user_txt, "system": sys_txt, "tools": None, "subsource": sub_val}

    if spec.kind == "nemotron_tools":
        msgs = row.get("messages")
        if not isinstance(msgs, list):
            return None
        sys_txt = None
        user_txt = None
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "").lower()
            c = m.get("content")
            if role == "system" and sys_txt is None and isinstance(c, str) and c.strip():
                sys_txt = c.strip()
            elif role == "user" and isinstance(c, str) and c.strip():
                user_txt = c.strip()
                break
        if not user_txt or len(user_txt) < 10 or user_txt == "-":
            return None
        tools = None
        meta = row.get("metadata")
        if isinstance(meta, str) and meta.strip():
            try:
                meta = json.loads(meta)
            except json.JSONDecodeError:
                meta = {}
        if isinstance(meta, dict):
            raw_tools = meta.get("tools")
            if isinstance(raw_tools, str) and raw_tools.strip():
                try:
                    raw_tools = json.loads(raw_tools)
                except json.JSONDecodeError:
                    raw_tools = None
            if isinstance(raw_tools, list) and raw_tools:
                tools = raw_tools
        return {"prompt": user_txt, "system": sys_txt, "tools": tools, "subsource": sub_val}

    if spec.kind == "ja":
        txt = _extract_user_prompt(row)
        if not txt or len(txt) < 10 or not _has_cjk(txt):
            return None
        return {"prompt": txt, "system": None, "tools": None, "subsource": sub_val}

    # generic schema: messages / conversations -> explicit columns
    sys_txt = None
    user_txt = None
    for key in ("conversations", "messages"):
        msgs = row.get(key)
        if isinstance(msgs, str):
            try:
                msgs = json.loads(msgs)
            except json.JSONDecodeError:
                msgs = None
        if isinstance(msgs, list) and msgs:
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role") or m.get("from") or "").lower()
                c = m.get("content") or m.get("value") or ""
                if role == "system" and sys_txt is None and isinstance(c, str) and c.strip():
                    sys_txt = c.strip()
                elif role in ("user", "human") and isinstance(c, str) and c.strip():
                    user_txt = c.strip()
                    break
            break
    if not user_txt:
        for col in ("problem", "question", "prompt", "query", "input"):
            val = row.get(col)
            if isinstance(val, str) and val.strip():
                user_txt = val.strip()
                break
    if not user_txt:
        inst = row.get("instruction")
        if isinstance(inst, str) and inst.strip():
            inp = row.get("input")
            user_txt = f"{inst.strip()}\n\n{inp.strip()}" if isinstance(inp, str) and inp.strip() else inst.strip()
    if not user_txt or len(user_txt) < 10 or user_txt in ("-", "N/A"):
        return None
    return {"prompt": user_txt, "system": sys_txt, "tools": None, "subsource": sub_val}


def measure_prompt_tokens(
    tokenizer,
    user_prompt: str,
    *,
    mode: str = "think",
    effort: str = "xhigh",
    system: str | None = None,
    tools: list | None = None,
) -> int:
    """Measure exact token length with Qwen/Qwen3.8-27B's official chat template."""
    msgs: list[dict] = []
    if system and system.strip():
        msgs.append({"role": "system", "content": system.strip()})
    msgs.append({"role": "user", "content": user_prompt})
    kw: dict = {"tokenize": False, "add_generation_prompt": True}
    if tools:
        kw["tools"] = tools
    if mode == "nothink":
        kw["enable_thinking"] = False
    else:
        kw["enable_thinking"] = True
        kw["reasoning_effort"] = effort
    try:
        rendered = tokenizer.apply_chat_template(msgs, **kw)
    except TypeError:
        kw.pop("reasoning_effort", None)
        if not tools:
            return len(tokenizer.encode(data_v2.render_prompt(user_prompt, mode != "nothink", effort, system), add_special_tokens=False))
        rendered = tokenizer.apply_chat_template(msgs, **kw)
    return len(tokenizer.encode(rendered, add_special_tokens=False))


def open_source_stream(spec: SourceSpec, seed: int) -> Iterable[dict]:
    """Open an ungated HF stream with parquet column projection and shard+buffer shuffling."""
    from datasets import load_dataset

    kw: dict = {"split": spec.split, "streaming": True}
    if spec.columns:
        kw["columns"] = list(spec.columns)
    try:
        ds = load_dataset(spec.dataset, spec.config, **kw) if spec.config else load_dataset(spec.dataset, **kw)
    except Exception:
        kw.pop("columns", None)
        ds = load_dataset(spec.dataset, spec.config, **kw) if spec.config else load_dataset(spec.dataset, **kw)
    buf = 1024 if spec.parquet_shuffled else 512
    return ds.shuffle(seed=seed, buffer_size=buf)


def collect_legacy_ja_hashes(
    decontam: DecontamIndex,
    local_t10_dir: Path | None = DEFAULT_LOCAL_JA_T10_DIR,
) -> dict[str, int]:
    """Add all prompts from existing JA datasets so ``ja-supp`` avoids regenerating them."""
    stats = {"ja_think_v1": 0, "ja_think_t10": 0}
    if local_t10_dir is not None and local_t10_dir.is_dir():
        for sp in sorted(local_t10_dir.glob("shard_*.jsonl")):
            for line in sp.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                p = row.get("prompt")
                if isinstance(p, str) and p.strip():
                    decontam.add_text(p, include_ngrams=False)
                    stats["ja_think_t10"] += 1
    else:
        try:
            from datasets import load_dataset

            for row in load_dataset("higa2515/ja-think-qwen38-27b-t10", revision="251b6754b122", split="train", streaming=True):
                p = row.get("prompt")
                if isinstance(p, str) and p.strip():
                    decontam.add_text(p, include_ngrams=False)
                    stats["ja_think_t10"] += 1
        except Exception as e:
            print(f"[warn:ja_think_t10] {e}", flush=True)

    try:
        from datasets import load_dataset

        for row in load_dataset("higa2515/ja-think-qwen38-27b", revision="8c8e0f8ca144", split="train", streaming=True):
            p = row.get("prompt")
            if isinstance(p, str) and p.strip():
                decontam.add_text(p, include_ngrams=False)
                stats["ja_think_v1"] += 1
    except Exception as e:
        print(f"[warn:ja_think_v1] {e}", flush=True)
    return stats


def _extract_user_from_decoded(txt: str) -> str | None:
    m = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", txt, re.S)
    if m:
        return m[-1].strip()
    return None


def _extract_user_for_heldout(row: dict, tokenizer) -> str | None:
    if "messages" in row or "conversations" in row:
        item = extract_prompt_item(row, SourceSpec("base", None, "train", 1.0, 0.5))
        if item:
            return item["prompt"]
    if "prompt_ids" in row and isinstance(row.get("prompt_ids"), list):
        dec = tokenizer.decode(row["prompt_ids"], skip_special_tokens=False)
        return _extract_user_from_decoded(dec)
    if "input_ids" in row and isinstance(row.get("input_ids"), list):
        n_p = row.get("n_prompt_tokens")
        if n_p is None:
            n_p = row.get("answer_start")
        if n_p is None and isinstance(row.get("loss_mask"), list) and True in row["loss_mask"]:
            n_p = row["loss_mask"].index(True)
        p_ids = row["input_ids"][: int(n_p)] if n_p is not None else row["input_ids"][:512]
        dec = tokenizer.decode(p_ids, skip_special_tokens=False)
        return _extract_user_from_decoded(dec)
    return None


def collect_base_heldout_hashes(
    decontam: DecontamIndex,
    tokenizer,
    *,
    val_pct: float = 1.0,
    max_rows_per_source: int = 60_000,
) -> dict[str, int]:
    """Block ``is_heldout(val_pct=1.0)`` prompts from base ``data_v2`` sources to prevent cross-source val leakage."""
    from datasets import load_dataset

    srcs = data_v2.make_sources(ja_nothink_weight=0.5)
    seen_srcs: dict[str, data_v2.Source] = {}
    for lst in srcs.values():
        for src, _ in lst:
            if src.hf_id not in seen_srcs:
                seen_srcs[src.hf_id] = src

    fast_overrides: dict[str, dict] = {
        "DaoCloud/Qwen3.8-27B-Drafter-SFT": {
            "config": "prompts",
            "columns": ["primary_id", "messages"],
            "max_rows": 400_000,
        },
        "JonasLoos/Qwen3.8-27B-thinking-completions": {
            "columns": ["id", "prompt_ids"],
            "max_rows": max_rows_per_source,
        },
        "logic65/whittle-distill-qwen3.8-27b": {
            "columns": ["id", "input_ids", "n_prompt_tokens", "answer_start"],
            "max_rows": max_rows_per_source,
        },
        "meromorphic/Qwen3.8-27B-Distillation-40K": {
            "columns": ["messages"],
            "max_rows": max_rows_per_source,
        },
        "ukisai/Qwen3.8-27B-multi-turn-agent-sft": {
            "columns": ["conversations", "trial_name"],
            "max_rows": max_rows_per_source,
        },
    }

    blocked: dict[str, int] = {}
    for hf_id, src in seen_srcs.items():
        if hf_id == "higa2515/ja-think-qwen38-27b":
            continue
        cnt = 0
        scanned = 0
        ov = fast_overrides.get(hf_id, {})
        max_rows = int(ov.get("max_rows", max_rows_per_source))
        try:
            kw: dict = {"split": "train", "streaming": True}
            cols = ov.get("columns", list(src.columns) if src.columns else [])
            if cols:
                kw["columns"] = list(cols)
            cfg = ov.get("config")
            ds = load_dataset(hf_id, cfg, **kw) if cfg else load_dataset(hf_id, **kw)
            for idx, row in enumerate(ds):
                if idx >= max_rows:
                    break
                scanned += 1
                if hf_id == "DaoCloud/Qwen3.8-27B-Drafter-SFT":
                    key = row.get("primary_id") or row.get("row_id")
                else:
                    key = src.key_fn(row) if src.key_fn is not None else None
                if key is not None and not data_v2.is_heldout(str(key), val_pct):
                    continue
                u_txt = _extract_user_for_heldout(row, tokenizer)
                if key is None:
                    if not u_txt:
                        continue
                    raw_sha1 = hashlib.sha1(u_txt.encode("utf-8", "ignore")).hexdigest()
                    if not (
                        data_v2.is_heldout(raw_sha1, val_pct)
                        or data_v2.is_heldout(norm_sha1(u_txt), val_pct)
                    ):
                        continue
                if u_txt and len(u_txt) >= 10:
                    decontam.add_text(u_txt, include_ngrams=False)
                    cnt += 1

            # JonasLoos also has an explicit heldout split (179 rows)
            if hf_id == "JonasLoos/Qwen3.8-27B-thinking-completions":
                for row in load_dataset(hf_id, split="heldout", streaming=True, columns=["prompt_ids"]):
                    scanned += 1
                    u_txt = _extract_user_for_heldout(row, tokenizer)
                    if u_txt and len(u_txt) >= 10:
                        decontam.add_text(u_txt, include_ngrams=False)
                        cnt += 1
        except Exception as e:
            print(f"[heldout-scan] warning on {hf_id}: {e}", flush=True)
        print(f"[heldout-scan] {hf_id}: scanned={scanned}, blocked={cnt}", flush=True)
        blocked[hf_id] = cnt
    return blocked


def stratify_select(candidates: list[dict], target_n: int, rng: random.Random) -> list[dict]:
    """Select 50% from the upper length quartile and 50% uniformly from remaining candidates."""
    if target_n <= 0 or not candidates:
        return []
    if len(candidates) <= target_n:
        out = list(candidates)
        rng.shuffle(out)
        return out
    ordered = sorted(candidates, key=lambda r: int(r["prompt_tokens"]))
    q75 = (3 * len(ordered)) // 4
    upper = ordered[q75:]
    n_upper = min(len(upper), target_n // 2)
    upper_picks = rng.sample(upper, n_upper)
    picked_ids = {id(x) for x in upper_picks}
    rest = [x for x in ordered if id(x) not in picked_ids]
    n_rest = min(len(rest), target_n - len(upper_picks))
    rest_picks = rng.sample(rest, n_rest)
    combined = upper_picks + rest_picks
    rng.shuffle(combined)
    return combined


def clamp_max_tokens(prompt_len: int, max_tokens: int, max_model_len: int, safety_margin: int = 16) -> int:
    avail = int(max_model_len) - int(prompt_len) - int(safety_margin)
    return 0 if avail <= 0 else min(int(max_tokens), avail)


def pick_is_greedy(
    prompt_id: str,
    greedy_ratio: float,
    effort: str,
    greedy_efforts: tuple[str, ...] = ("low", "medium", "none"),
) -> bool:
    ratio = float(greedy_ratio)
    if ratio <= 0.0 or (greedy_efforts and effort not in greedy_efforts):
        return False
    if ratio >= 1.0:
        return True
    digest = hashlib.sha1(f"greedy:{prompt_id}".encode("utf-8", "ignore")).hexdigest()[:8]
    u = int(digest, 16) / float(0x100000000)
    return u < ratio


def _balanced_choices(labels_and_weights: tuple[tuple[str, float], ...], n: int, rng: random.Random) -> list[str]:
    if n <= 0:
        return []
    tot = sum(w for _, w in labels_and_weights)
    exact = [(lbl, n * (w / tot)) for lbl, w in labels_and_weights]
    counts = {lbl: int(math.floor(val)) for lbl, val in exact}
    rem = n - sum(counts.values())
    for lbl, _ in sorted(exact, key=lambda kv: kv[1] - counts[kv[0]], reverse=True)[:rem]:
        counts[lbl] += 1
    out: list[str] = []
    for lbl, cnt in counts.items():
        out.extend([lbl] * cnt)
    rng.shuffle(out)
    return out


def assign_metadata_and_chunks(
    domain: str,
    items: list[dict],
    effort_mix: tuple[tuple[str, float], ...],
    *,
    seed: int,
    chunk_size: int = 500,
    greedy_ratio: float = 0.10,
    greedy_efforts: tuple[str, ...] = ("low", "medium", "none"),
    max_tokens_by_effort: dict[str, int] = EFFORT_MAX_TOKENS_OPTION_B,
    max_model_len: int = 20480,
) -> list[dict]:
    """Assign exact per-source Think/NoThink modes, balanced Think efforts, greedy flags, and fixed chunk IDs."""
    rng = random.Random(seed)
    by_think: list[dict] = []
    by_nothink: list[dict] = []

    # Exact rounding within each source (keyed by source + think_prob to prevent split collisions)
    by_src: dict[tuple[str, float], list[dict]] = {}
    for it in items:
        by_src.setdefault((str(it["source"]), float(it["_think_prob"])), []).append(it)
    for (_, tp), src_items in by_src.items():
        rng.shuffle(src_items)
        n_think = int(round(len(src_items) * tp))
        by_think.extend(src_items[:n_think])
        by_nothink.extend(src_items[n_think:])

    rng.shuffle(by_think)
    rng.shuffle(by_nothink)
    think_efforts = _balanced_choices(effort_mix, len(by_think), rng)

    out: list[dict] = []
    for idx_t, it in enumerate(by_think):
        eff = think_efforts[idx_t]
        rec = {
            "id": it["id"],
            "domain": domain,
            "source": it["source"],
            "subsource": it["subsource"],
            "prompt": it["prompt"],
            "prompt_tokens": int(it["prompt_tokens"]),
            "mode": "think",
            "reasoning_effort": eff,
            "is_greedy": pick_is_greedy(it["id"], greedy_ratio, eff, greedy_efforts),
            "max_tokens_cap": clamp_max_tokens(
                int(it["prompt_tokens"]), int(max_tokens_by_effort[eff]), max_model_len
            ),
        }
        if it.get("system"):
            rec["system"] = it["system"]
        if it.get("tools"):
            rec["tools"] = it["tools"]
        out.append(rec)

    for it in by_nothink:
        rec = {
            "id": it["id"],
            "domain": domain,
            "source": it["source"],
            "subsource": it["subsource"],
            "prompt": it["prompt"],
            "prompt_tokens": int(it["prompt_tokens"]),
            "mode": "nothink",
            "reasoning_effort": "none",
            "is_greedy": pick_is_greedy(it["id"], greedy_ratio, "none", greedy_efforts),
            "max_tokens_cap": clamp_max_tokens(
                int(it["prompt_tokens"]), int(max_tokens_by_effort["none"]), max_model_len
            ),
        }
        if it.get("system"):
            rec["system"] = it["system"]
        if it.get("tools"):
            rec["tools"] = it["tools"]
        out.append(rec)

    rng.shuffle(out)
    csize = max(1, int(chunk_size))
    for i, rec in enumerate(out):
        rec["chunk_id"] = i // csize
    return out


def collect_candidates_for_source(
    spec: SourceSpec,
    target_n: int,
    *,
    domain: str,
    tokenizer,
    decontam: DecontamIndex,
    global_seen_hashes: set[str],
    seed: int,
    stream_fn: Callable[[SourceSpec, int], Iterable[dict]] = open_source_stream,
    reservoir_mult: float = 2.6,
) -> tuple[list[dict], dict[str, int]]:
    """Stream candidates for a single ``SourceSpec`` with sub-source quota enforcement & decontam."""
    rng = random.Random(seed)
    want_pool = max(target_n, int(math.ceil(target_n * reservoir_mult)))
    sub_cap = (
        max(1, int(math.ceil(want_pool * spec.max_subsource_share)))
        if spec.subsource_col and spec.max_subsource_share < 1.0
        else want_pool + 1
    )

    stats = {"scanned": 0, "skipped_schema": 0, "decontam": 0, "dup": 0, "len_out": 0, "subcap_skip": 0}
    candidates: list[dict] = []
    overflow_subcap: list[dict] = []
    sub_counts: Counter[str] = Counter()

    for row in stream_fn(spec, seed):
        stats["scanned"] += 1
        if stats["scanned"] > spec.max_scan_rows:
            break
        item = extract_prompt_item(row, spec)
        if item is None:
            stats["skipped_schema"] += 1
            continue
        p_txt = item["prompt"]
        # Fast coarse character filter before running tokenizer
        if len(p_txt) > spec.max_prompt_tokens * 6 + 16000:
            stats["len_out"] += 1
            continue
        p_hash = norm_sha1(p_txt)
        if p_hash in global_seen_hashes:
            stats["dup"] += 1
            continue
        if decontam.match_reason(p_txt) is not None:
            stats["decontam"] += 1
            continue

        ptok = measure_prompt_tokens(
            tokenizer,
            p_txt,
            mode="think",
            effort="xhigh",
            system=item.get("system"),
            tools=item.get("tools"),
        )
        if ptok < 8 or ptok > spec.max_prompt_tokens:
            stats["len_out"] += 1
            continue

        global_seen_hashes.add(p_hash)
        rec = {
            "id": hashlib.sha1(f"{domain}:{p_hash}".encode("utf-8")).hexdigest()[:16],
            "source": f"{spec.dataset}/{spec.split}" if spec.split != "train" else spec.dataset,
            "subsource": item["subsource"],
            "prompt": p_txt,
            "system": item.get("system"),
            "tools": item.get("tools"),
            "prompt_tokens": ptok,
            "_think_prob": spec.think_prob,
        }
        if sub_counts[item["subsource"]] >= sub_cap:
            stats["subcap_skip"] += 1
            if len(overflow_subcap) < target_n:
                overflow_subcap.append(rec)
            continue
        sub_counts[item["subsource"]] += 1
        candidates.append(rec)
        if len(candidates) >= want_pool:
            break

    if len(candidates) < target_n and overflow_subcap:
        need = target_n - len(candidates)
        rng.shuffle(overflow_subcap)
        candidates.extend(overflow_subcap[:need])

    selected = stratify_select(candidates, target_n, rng)
    return selected, stats


def build_domain_pool(
    domain: str,
    target_total: int,
    specs: tuple[SourceSpec, ...],
    effort_mix: tuple[tuple[str, float], ...],
    *,
    tokenizer,
    decontam: DecontamIndex,
    global_seen_hashes: set[str],
    seed: int,
    chunk_size: int = 500,
    greedy_ratio: float = 0.10,
    max_tokens_by_effort: dict[str, int] = EFFORT_MAX_TOKENS_OPTION_B,
    stream_fn: Callable[[SourceSpec, int], Iterable[dict]] = open_source_stream,
) -> tuple[list[dict], dict]:
    """Collect, stratify, balance, and chunk one domain's frozen prompt pool."""
    tot_w = sum(s.weight for s in specs)
    exact = [(i, target_total * (s.weight / tot_w)) for i, s in enumerate(specs)]
    targets = {i: int(math.floor(v)) for i, v in exact}
    rem = target_total - sum(targets.values())
    for i, _ in sorted(exact, key=lambda kv: kv[1] - targets[kv[0]], reverse=True)[:rem]:
        targets[i] += 1

    raw_items: list[dict] = []
    source_stats: dict[str, dict] = {}
    non_exhausted: list[tuple[int, SourceSpec, str]] = []
    for i, spec in enumerate(specs):
        tgt_n = targets[i]
        sel, st = collect_candidates_for_source(
            spec,
            tgt_n,
            domain=domain,
            tokenizer=tokenizer,
            decontam=decontam,
            global_seen_hashes=global_seen_hashes,
            seed=seed + i * 131,
            stream_fn=stream_fn,
        )
        raw_items.extend(sel)
        key = f"{spec.dataset}[{spec.config or '-'}/{spec.split}]"
        source_stats[key] = {"target": tgt_n, "selected": len(sel), **st}
        print(f"[pool:{domain}] {key}: selected {len(sel)}/{tgt_n} (stats={st})", flush=True)
        if len(sel) >= tgt_n and tgt_n > 0:
            non_exhausted.append((i, spec, key))

    if len(raw_items) < target_total and non_exhausted:
        shortfall = target_total - len(raw_items)
        for i, spec, key in sorted(non_exhausted, key=lambda item: item[1].weight, reverse=True):
            if shortfall <= 0:
                break
            extra, st_extra = collect_candidates_for_source(
                spec,
                shortfall,
                domain=domain,
                tokenizer=tokenizer,
                decontam=decontam,
                global_seen_hashes=global_seen_hashes,
                seed=seed + 50_000 + i * 131,
                stream_fn=stream_fn,
            )
            if extra:
                raw_items.extend(extra)
                shortfall -= len(extra)
                source_stats[key]["selected"] += len(extra)
                source_stats[key]["backfill"] = source_stats[key].get("backfill", 0) + len(extra)
                print(
                    f"[pool:{domain}:backfill] {key}: +{len(extra)} (remaining_shortfall={shortfall}, stats={st_extra})",
                    flush=True,
                )

    pool = assign_metadata_and_chunks(
        domain,
        raw_items,
        effort_mix,
        seed=seed + 991,
        chunk_size=chunk_size,
        greedy_ratio=greedy_ratio,
        max_tokens_by_effort=max_tokens_by_effort,
    )

    lens = sorted(r["prompt_tokens"] for r in pool)
    mode_counts = Counter(r["mode"] for r in pool)
    eff_counts = Counter(r["reasoning_effort"] for r in pool)
    greedy_counts = Counter(r["reasoning_effort"] for r in pool if r["is_greedy"])
    sub_counts = Counter(r["subsource"] for r in pool)
    chunk_counts = Counter(r["chunk_id"] for r in pool)

    def _pct(p: float) -> int:
        if not lens:
            return 0
        return lens[min(len(lens) - 1, int(round((p / 100.0) * (len(lens) - 1))))]

    report = {
        "domain": domain,
        "target_prompts": target_total,
        "total_prompts": len(pool),
        "n_chunks": len(chunk_counts),
        "chunk_size": chunk_size,
        "chunk_0_count": chunk_counts.get(0, 0),
        "mode_counts": dict(mode_counts),
        "think_share": round(mode_counts.get("think", 0) / max(1, len(pool)), 4),
        "effort_counts": dict(eff_counts),
        "greedy_total": sum(greedy_counts.values()),
        "greedy_by_effort": dict(greedy_counts),
        "prompt_tokens": {
            "min": lens[0] if lens else 0,
            "p50": _pct(50),
            "p90": _pct(90),
            "p99": _pct(99),
            "max": lens[-1] if lens else 0,
        },
        "top_subsources": dict(sub_counts.most_common(12)),
        "source_stats": source_stats,
    }
    return pool, report


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    p = argparse.ArgumentParser(description="Build immutable frozen Phase 6 prompt pools on CPU")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "p6_prompt_pools")
    p.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--decontam-file", type=Path, default=DEFAULT_DECONTAM_FILE)
    p.add_argument("--local-ja-t10-dir", type=Path, default=DEFAULT_LOCAL_JA_T10_DIR)
    p.add_argument("--domains", type=str, default="code,math,en,ja-supp")
    p.add_argument("--scale", type=float, default=1.0, help="Optional scale factor (e.g. 0.05 for tiny dry check)")
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--greedy-ratio", type=float, default=0.10)
    p.add_argument("--max-tokens-policy", choices=["option_b", "option_a"], default="option_b")
    p.add_argument("--skip-base-heldout", action="store_true")
    p.add_argument("--seed", type=int, default=202612)
    args = p.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    decontam, n_eval = load_decontam_index(args.decontam_file)
    print(f"[decontam] loaded {n_eval} eval benchmark prompts from {args.decontam_file}", flush=True)

    legacy_stats = collect_legacy_ja_hashes(decontam, args.local_ja_t10_dir)
    print(f"[decontam] added legacy JA hashes: {legacy_stats}", flush=True)

    heldout_stats: dict[str, int] = {}
    if not args.skip_base_heldout:
        heldout_stats = collect_base_heldout_hashes(decontam, tokenizer, val_pct=1.0)
        print(f"[decontam] added base data_v2 is_heldout hashes: {heldout_stats}", flush=True)

    tok_policy = EFFORT_MAX_TOKENS_OPTION_B if args.max_tokens_policy == "option_b" else EFFORT_MAX_TOKENS_OPTION_A
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    global_seen: set[str] = set()
    summary: dict[str, dict] = {}

    for k, dom in enumerate(domains):
        if dom not in DOMAIN_SPECS:
            raise ValueError(f"Unknown domain {dom!r}; expected one of {tuple(DOMAIN_SPECS)}")
        spec_cfg = DOMAIN_SPECS[dom]
        target_n = max(1, int(round(spec_cfg["target_prompts"] * float(args.scale))))
        pool, report = build_domain_pool(
            dom,
            target_n,
            spec_cfg["sources"],
            spec_cfg["effort_mix"],
            tokenizer=tokenizer,
            decontam=decontam,
            global_seen_hashes=global_seen,
            seed=args.seed + k * 7919,
            chunk_size=args.chunk_size,
            greedy_ratio=args.greedy_ratio,
            max_tokens_by_effort=tok_policy,
        )
        report["decontam_eval_count"] = n_eval
        report["legacy_ja_blocked"] = legacy_stats
        report["base_heldout_blocked"] = heldout_stats
        dom_dir = args.out_dir / dom
        _atomic_write_json(dom_dir / "prompts_pool.json", pool)
        _atomic_write_json(dom_dir / "pool_report.json", report)
        summary[dom] = {k2: v2 for k2, v2 in report.items() if k2 != "source_stats"}
        print(f"[pool:{dom}] WROTE {len(pool)} prompts ({report['n_chunks']} chunks) to {dom_dir}", flush=True)

    _atomic_write_json(args.out_dir / "summary_report.json", summary)
    print(f"[all-done] wrote summary to {args.out_dir / 'summary_report.json'}", flush=True)


if __name__ == "__main__":
    main()
