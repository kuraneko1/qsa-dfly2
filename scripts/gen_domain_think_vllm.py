#!/usr/bin/env python3
"""Multi-domain On-Policy (<think> / NoThink / mixed) corpus generator for Qwen/Qwen3.8-27B via vLLM V1.

Supports frozen CPU-built prompt pools (``--require-frozen-pool``), collision-free parallel
Colab workers via disjoint ``--chunks START-END`` + worker-namespaced ``--worker-id w0`` output
directories/GDrive subdirs, mixed Think/NoThink + per-item ``system`` / ``tools`` formatting,
atomic shard writes, ``--max-wall-min`` graceful checkpointing, and cross-worker union resume.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gen_ja_think_vllm import (  # noqa: E402
    OutputAccumulator,
    _extract_user_prompt,
    calc_tail_compress_ratio,
    collect_ja_prompts,
    detect_exact_loop,
    detect_soft_loop,
    query_gpu_vram_gb,
    split_think_and_count,
)

SUPPORTED_DOMAINS = ("en", "code", "math", "ja", "ja-supp")
VALID_EFFORTS = ("xhigh", "medium", "low")
VALID_GREEDY_EFFORTS = ("xhigh", "medium", "low", "none")
RCLONE_NET_FLAGS = ("--timeout=60s", "--contimeout=30s", "--retries=3")
DEFAULT_DECONTAM_FILE = REPO_ROOT / "configs" / "decontam_eval_prompts.jsonl"


def parse_effort_mix(spec: str) -> list[tuple[str, float]]:
    """Parse ``'low:0.50,medium:0.35,xhigh:0.15'`` into normalized weights."""
    text = (spec or "").strip()
    if not text:
        raise ValueError("effort_mix cannot be empty")
    items: list[tuple[str, float]] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            eff, w_str = part.split(":", 1)
            eff = eff.strip()
            w = float(w_str.strip())
        else:
            eff, w = part, 1.0
        if eff not in VALID_EFFORTS:
            raise ValueError(f"Unsupported reasoning_effort {eff!r}; expected one of {VALID_EFFORTS}")
        if w < 0.0:
            raise ValueError(f"Negative weight {w} in effort_mix {spec!r}")
        if w > 0.0:
            items.append((eff, w))
    if not items:
        raise ValueError(f"No positive weights in effort_mix {spec!r}")
    total = sum(w for _, w in items)
    return [(eff, w / total) for eff, w in items]


def parse_greedy_efforts(spec: str) -> tuple[str, ...]:
    """Parse comma-separated effort levels allowed to use T=0 greedy generation."""
    text = (spec or "").strip()
    if not text:
        return ()
    out: list[str] = []
    for part in text.split(","):
        eff = part.strip()
        if not eff:
            continue
        if eff not in VALID_GREEDY_EFFORTS:
            raise ValueError(f"Unsupported greedy effort {eff!r}; expected one of {VALID_GREEDY_EFFORTS}")
        if eff not in out:
            out.append(eff)
    return tuple(out)


def parse_effort_max_tokens(spec: str) -> dict[str, int]:
    """Parse comma-separated ``effort:tokens`` overrides (e.g. ``'low:6144,medium:8192,xhigh:12288,none:4096'``)."""
    text = (spec or "").strip()
    if not text:
        return {}
    out: dict[str, int] = {}
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid effort_max_tokens entry {item!r}; expected 'effort:tokens'")
        eff_raw, tok_raw = item.split(":", 1)
        eff = eff_raw.strip()
        if eff not in VALID_GREEDY_EFFORTS:
            raise ValueError(f"Unsupported effort {eff!r} in effort_max_tokens; expected one of {VALID_GREEDY_EFFORTS}")
        toks = int(tok_raw.strip())
        if toks < 64:
            raise ValueError(f"effort_max_tokens[{eff!r}]={toks} must be >= 64")
        out[eff] = toks
    return out


def parse_chunk_range(spec: str) -> tuple[int, int] | None:
    """Parse inclusive chunk range ``'0-0'``, ``'1-19'``, or ``'5'``."""
    text = (spec or "").strip()
    if not text:
        return None
    if "-" in text:
        a_s, b_s = text.split("-", 1)
        lo, hi = int(a_s.strip()), int(b_s.strip())
    else:
        lo = hi = int(text)
    if lo < 0 or hi < lo:
        raise ValueError(f"Invalid chunk range {spec!r}: expected 0 <= start <= end")
    return lo, hi


def filter_pool_by_chunks(
    pool: list[dict],
    chunk_range: tuple[int, int] | None,
    chunk_size: int = 500,
) -> list[dict]:
    """Deterministically slice ``pool`` to prompts belonging to inclusive ``chunk_range``."""
    if chunk_range is None:
        return list(pool)
    lo, hi = chunk_range
    csize = max(1, int(chunk_size))
    out: list[dict] = []
    for idx, item in enumerate(pool):
        cid = int(item["chunk_id"]) if "chunk_id" in item and item["chunk_id"] is not None else (idx // csize)
        if lo <= cid <= hi:
            out.append(item)
    return out


def pick_reasoning_effort(prompt_id: str, effort_weights: list[tuple[str, float]]) -> str:
    """Deterministically map a prompt ID to a reasoning effort matching ``effort_weights``."""
    if len(effort_weights) == 1:
        return effort_weights[0][0]
    digest = hashlib.sha1(prompt_id.encode("utf-8", "ignore")).hexdigest()[:8]
    u = int(digest, 16) / float(0x100000000)
    cum = 0.0
    for eff, w in effort_weights:
        cum += w
        if u < cum:
            return eff
    return effort_weights[-1][0]


def pick_is_greedy(
    prompt_id: str,
    greedy_ratio: float,
    effort: str,
    greedy_efforts: tuple[str, ...] = ("low", "medium", "none"),
) -> bool:
    """Deterministically decide whether ``prompt_id`` uses T=0 greedy decoding (reproducible across resumes)."""
    ratio = float(greedy_ratio)
    if ratio <= 0.0 or (greedy_efforts and effort not in greedy_efforts):
        return False
    if ratio >= 1.0:
        return True
    digest = hashlib.sha1(f"greedy:{prompt_id}".encode("utf-8", "ignore")).hexdigest()[:8]
    u = int(digest, 16) / float(0x100000000)
    return u < ratio


def _norm_prompt_hash(text: str) -> str:
    return hashlib.sha1(" ".join(text.split()).lower().encode("utf-8", "ignore")).hexdigest()


def load_decontam_texts(path: Path | None) -> list[str]:
    """Load blocked prompts from a JSON, JSONL, or plain-text file."""
    if path is None:
        return []
    if not path.exists():
        raise FileNotFoundError(f"Decontamination file not found: {path}")
    raw = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return []
    texts: list[str] = []
    if raw.startswith("[") or raw.startswith("{"):
        try:
            obj = json.loads(raw)
            rows = obj if isinstance(obj, list) else obj.get("prompts", [obj])
            for r in rows:
                if isinstance(r, str):
                    texts.append(r)
                elif isinstance(r, dict):
                    val = r.get("prompt") or r.get("text") or r.get("question")
                    if isinstance(val, str):
                        texts.append(val)
            return texts
        except json.JSONDecodeError:
            pass
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("{"):
            try:
                r = json.loads(s)
                if isinstance(r, dict):
                    val = r.get("prompt") or r.get("text") or r.get("question")
                    if isinstance(val, str):
                        texts.append(val)
                        continue
            except json.JSONDecodeError:
                pass
        texts.append(s)
    return texts


def decontaminate_prompts(pool: list[dict], blocked_texts: list[str] | tuple[str, ...]) -> tuple[list[dict], int]:
    """Drop prompts matching normalized SHA-1 of held-out/eval texts."""
    if not blocked_texts:
        return pool, 0
    blocked = {_norm_prompt_hash(t) for t in blocked_texts if isinstance(t, str) and t.strip()}
    if not blocked:
        return pool, 0
    kept = [item for item in pool if _norm_prompt_hash(str(item.get("prompt", ""))) not in blocked]
    return kept, len(pool) - len(kept)


def clamp_max_tokens(prompt_len: int, max_tokens: int, max_model_len: int, safety_margin: int = 16) -> int:
    """Clamp per-request max_tokens so prompt + output cannot exceed vLLM max_model_len."""
    avail = int(max_model_len) - int(prompt_len) - int(safety_margin)
    if avail <= 0:
        return 0
    return min(int(max_tokens), avail)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def validate_manifest_gates(
    manifest: dict,
    effort_weights: list[tuple[str, float]],
    *,
    max_effort_dev: float = 0.05,
    max_trunc_rate: float = 0.25,
    max_loop_rate: float = 0.05,
    max_over_8192_rate: float = 0.20,
) -> list[str]:
    """Audit post-datagen manifest stats against acceptance thresholds; return list of gate warnings."""
    warnings: list[str] = []
    n_run = max(
        1,
        int(manifest.get("total_stop_this_run", 0))
        + int(manifest.get("total_trunc_this_run", 0))
        + int(manifest.get("total_exact_loop_this_run", 0))
        + int(manifest.get("total_soft_loop_this_run", 0)),
    )
    trunc_rate = int(manifest.get("total_trunc_this_run", 0)) / n_run
    loop_rate = (
        int(manifest.get("total_exact_loop_this_run", 0)) + int(manifest.get("total_soft_loop_this_run", 0))
    ) / n_run
    over_8192_rate = int(manifest.get("n_over_8192_this_run", 0)) / n_run
    if trunc_rate > max_trunc_rate:
        warnings.append(f"trunc_rate={trunc_rate:.3f} exceeds {max_trunc_rate:.3f}")
    if loop_rate > max_loop_rate:
        warnings.append(f"loop_rate={loop_rate:.3f} exceeds {max_loop_rate:.3f}")
    if over_8192_rate > max_over_8192_rate:
        warnings.append(f"over_8192_rate={over_8192_rate:.3f} exceeds {max_over_8192_rate:.3f}")

    mode = str(manifest.get("mode", "think"))
    raw_eff_counts = manifest.get("effort_counts") or {}
    stop_eff_counts = manifest.get("effort_stop_counts") or {}
    use_counts = stop_eff_counts if sum(int(v) for v in stop_eff_counts.values()) > 0 else raw_eff_counts

    if mode in ("think", "mixed"):
        # For mixed runs, check effort distribution across think rows (eff != "none")
        target_weights = list(effort_weights)
        if manifest.get("pool_think_effort_weights"):
            pw = manifest["pool_think_effort_weights"]
            tot_pw = sum(float(v) for k, v in pw.items() if k != "none" and float(v) > 0.0)
            if tot_pw > 0.0:
                target_weights = [(str(k), float(v) / tot_pw) for k, v in pw.items() if k != "none" and float(v) > 0.0]
        think_counts = {k: int(v) for k, v in use_counts.items() if str(k) != "none"} if mode == "mixed" else {
            str(k): int(v) for k, v in use_counts.items()
        }
        tot_eff = sum(think_counts.values())
        if tot_eff > 0:
            for eff, target_w in target_weights:
                actual_w = int(think_counts.get(eff, 0)) / tot_eff
                if abs(actual_w - target_w) > max_effort_dev:
                    warnings.append(
                        f"effort {eff!r} share {actual_w:.3f} deviates > {max_effort_dev:.2f} from target {target_w:.3f}"
                    )
    return warnings


def _collect_prompts_from_specs(
    domain: str,
    specs: list[tuple[str, str | None, str, float]],
    num_prompts: int,
    seed: int,
    *,
    min_len: int = 10,
) -> list[dict]:
    from datasets import load_dataset

    rng = random.Random(seed)
    seen_hash: set[str] = set()
    pool: list[dict] = []

    for ds_name, cfg, split, share in specs:
        target_n = max(1, int(round(num_prompts * share)))
        got = 0
        try:
            ds = (
                load_dataset(ds_name, cfg, split=split, streaming=True)
                if cfg
                else load_dataset(ds_name, split=split, streaming=True)
            )
            ds = ds.shuffle(seed=seed, buffer_size=2048)
            for row in ds:
                txt = _extract_user_prompt(row)
                if not txt:
                    for key in ("problem", "query", "input"):
                        val = row.get(key)
                        if isinstance(val, str) and min_len <= len(val.strip()) <= 6000:
                            txt = val.strip()
                            break
                if not txt or len(txt) < min_len:
                    continue
                h = hashlib.sha1(txt.encode("utf-8")).hexdigest()
                if h in seen_hash:
                    continue
                seen_hash.add(h)
                pool.append({"id": h[:16], "source": ds_name, "domain": domain, "prompt": txt})
                got += 1
                if got >= target_n:
                    break
            print(f"[prompts:{domain}] {ds_name}: collected {got}/{target_n}", flush=True)
        except Exception as exc:
            print(f"[prompts:{domain}] warning on {ds_name}: {exc}", flush=True)

    rng.shuffle(pool)
    pool = pool[:num_prompts]
    print(f"[prompts:{domain}] total deduplicated prompts: {len(pool)}", flush=True)
    return pool


def collect_domain_prompts(domain: str, num_prompts: int, seed: int) -> list[dict]:
    """Collect deduplicated prompts from ungated HF datasets for ``domain``."""
    if domain not in SUPPORTED_DOMAINS:
        raise ValueError(f"Unsupported domain {domain!r}; expected one of {SUPPORTED_DOMAINS}")
    if domain in ("ja", "ja-supp"):
        pool = collect_ja_prompts(num_prompts, seed)
        for item in pool:
            item.setdefault("domain", domain)
        return pool
    if domain == "en":
        specs = [
            ("HuggingFaceH4/ultrachat_200k", None, "train_sft", 0.35),
            ("argilla/magpie-ultra-v0.1", None, "train", 0.35),
            ("mlabonne/open-perfectblend", None, "train", 0.30),
        ]
        return _collect_prompts_from_specs("en", specs, num_prompts, seed)
    if domain == "code":
        specs = [
            ("ise-uiuc/Magicoder-Evol-Instruct-110K", None, "train", 0.40),
            ("m-a-p/CodeFeedback-Filtered-Instruction", None, "train", 0.30),
            ("nvidia/OpenCodeInstruct", None, "train", 0.30),
        ]
        return _collect_prompts_from_specs("code", specs, num_prompts, seed)
    specs = [
        ("open-r1/OpenR1-Math-220k", "default", "train", 0.65),
        ("openai/gsm8k", "main", "train", 0.35),
    ]
    return _collect_prompts_from_specs("math", specs, num_prompts, seed)


def render_prompt_for_effort(
    tokenizer,
    user_prompt: str,
    mode: str,
    effort: str,
    *,
    system: str | None = None,
    tools: list | None = None,
) -> str:
    """Render official Qwen3.8 chat prompt supporting xhigh/medium/low thinking or nothink + system/tools."""
    msgs: list[dict] = []
    if isinstance(system, str) and system.strip():
        msgs.append({"role": "system", "content": system.strip()})
    msgs.append({"role": "user", "content": user_prompt})
    extra_kw: dict = {"tools": tools} if tools else {}

    if mode != "think":
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False, **extra_kw
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
    try:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
            reasoning_effort=effort,
            **extra_kw,
        )
    except TypeError:
        if not tools and effort != "xhigh":
            from qsa_dfly2.data_v2 import render_prompt

            return render_prompt(user_prompt, think=True, reasoning_effort=effort, system=system)
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True, **extra_kw
            )
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def rclone_copy_safe(src: Path, gdrive_dest: str, unlink_after: bool = False) -> bool:
    if not gdrive_dest:
        return True
    cmd = ["rclone", "copyto", *RCLONE_NET_FLAGS, "--drive-chunk-size=128M", str(src), f"{gdrive_dest}/{src.name}"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0:
        print(f"[gdrive] uploaded {src.name} -> {gdrive_dest}/{src.name}", flush=True)
        if unlink_after:
            src.unlink(missing_ok=True)
        return True
    print(f"[gdrive] ERROR uploading {src.name}: {r.stderr.strip()[:300]}", flush=True)
    return False


def try_restore_remote_safe(gdrive_dest: str, filename: str, dst_path: Path) -> bool:
    if not gdrive_dest:
        return False
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_suffix(dst_path.suffix + ".tmp")
    r = subprocess.run(
        ["rclone", "copyto", *RCLONE_NET_FLAGS, f"{gdrive_dest}/{filename}", str(tmp)],
        capture_output=True,
        text=True,
    )
    if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
        os.replace(tmp, dst_path)
        return True
    tmp.unlink(missing_ok=True)
    return False


def list_remote_all_shards(gdrive_dest: str) -> list[str]:
    """List relative ``shard_*.jsonl`` paths across root and ``w*/`` subfolders on GDrive."""
    if not gdrive_dest:
        return []
    r = subprocess.run(["rclone", "lsf", *RCLONE_NET_FLAGS, "-R", "--files-only", gdrive_dest], capture_output=True, text=True)
    if r.returncode != 0:
        return []
    out: list[str] = []
    for raw in r.stdout.splitlines():
        rel = raw.strip()
        if rel.endswith(".jsonl") and Path(rel).name.startswith("shard_"):
            out.append(rel)
    return sorted(out)


def scan_completed_ids(gdrive_dest: str, out_dir: Path) -> tuple[set[str], dict[str, int]]:
    """Collect completed prompt IDs across all local & remote shards + compute per-subdir max shard idx."""
    done_ids: set[str] = set()
    max_shard_idx: dict[str, int] = {}

    def _absorb(path: Path, scope: str) -> None:
        m = Path(path).stem
        if "_" in m:
            try:
                num = int(m.split("_")[-1])
                max_shard_idx[scope] = max(max_shard_idx.get(scope, -1), num)
            except ValueError:
                pass
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                if "id" in rec:
                    done_ids.add(rec["id"])
            except Exception:
                pass

    for lp in sorted(out_dir.rglob("shard_*.jsonl")):
        if "_resume_scan" in lp.parts:
            continue
        rel = lp.relative_to(out_dir)
        scope = str(rel.parent) if rel.parent != Path(".") else ""
        _absorb(lp, scope)

    if gdrive_dest:
        remote_shards = list_remote_all_shards(gdrive_dest)
        scan_dir = out_dir / "_resume_scan"
        scan_dir.mkdir(parents=True, exist_ok=True)
        for rel in remote_shards:
            rel_p = Path(rel)
            scope = str(rel_p.parent) if rel_p.parent != Path(".") else ""
            # Record max shard index cleanly even if already scanned locally
            if "_" in rel_p.stem:
                try:
                    num = int(rel_p.stem.split("_")[-1])
                    max_shard_idx[scope] = max(max_shard_idx.get(scope, -1), num)
                except ValueError:
                    pass
            local_cached = out_dir / rel
            if local_cached.is_file():
                continue
            tmp_p = scan_dir / rel.replace("/", "__")
            if try_restore_remote_safe(gdrive_dest, rel, tmp_p):
                _absorb(tmp_p, scope)
                tmp_p.unlink(missing_ok=True)
    return done_ids, max_shard_idx


def main() -> None:
    p = argparse.ArgumentParser(
        description="Generate Qwen3.8-27B multi-domain On-Policy corpus via vLLM V1 continuous streaming"
    )
    p.add_argument("--domain", type=str, required=True, choices=list(SUPPORTED_DOMAINS))
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3.8-27B")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--pool-file", type=Path, default=None, help="Optional explicit prompts_pool.json path")
    p.add_argument("--require-frozen-pool", action="store_true", help="Fail instead of generating prompts_pool.json dynamically")
    p.add_argument("--worker-id", type=str, default="", help="Optional parallel worker tag (e.g. 'w0') isolating shards/manifest")
    p.add_argument("--chunks", type=str, default="", help="Optional inclusive chunk_id slice 'START-END' (e.g. '0-0' or '1-29')")
    p.add_argument("--max-wall-min", type=float, default=0.0, help="Graceful enqueue deadline in minutes (0 = no limit)")
    p.add_argument("--gdrive-dest", type=str, default="")
    p.add_argument("--num-prompts", type=int, default=15000)
    p.add_argument("--shard-size", type=int, default=500)
    p.add_argument("--max-tokens", type=int, default=12288)
    p.add_argument("--max-model-len", type=int, default=20480)
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--max-num-batched-tokens", type=int, default=16384)
    p.add_argument("--queue-depth", type=int, default=256)
    p.add_argument("--kv-cache-dtype", type=str, default="fp8", choices=["fp8", "auto"])
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--greedy-ratio", type=float, default=0.10,
                   help="Fraction of eligible prompts sampled greedily (T=0)")
    p.add_argument("--greedy-efforts", type=str, default="low,medium,none",
                   help="Comma-separated effort modes eligible for T=0 greedy generation")
    p.add_argument("--decontam-file", type=Path, default=None,
                   help="Optional JSON/JSONL/text file of held-out/eval prompts to exclude from generation")
    p.add_argument("--no-gdrive", action="store_true",
                   help="Disable rclone preflight/restore/upload even if --gdrive-dest is non-empty")
    p.add_argument("--allow-gate-warnings", action="store_true",
                   help="Write manifest and exit 0 even when post-datagen acceptance gate thresholds warn")
    p.add_argument("--mode", type=str, default="mixed", choices=["think", "nothink", "mixed"])
    p.add_argument("--effort-mix", type=str, default="low:0.50,medium:0.35,xhigh:0.15",
                   help="Fallback weighted reasoning_effort mix when pool rows lack per-item effort")
    p.add_argument("--effort-max-tokens", type=str, default="",
                   help="Optional per-effort max_tokens cap override, e.g. 'low:6144,medium:8192,xhigh:12288,none:4096'")
    p.add_argument("--quantization", type=str, default="fp8", choices=["fp8", "none"])
    p.add_argument("--gpu-mem-util", type=float, default=0.93)
    p.add_argument("--log-interval-sec", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=202612)
    args = p.parse_args()

    if args.out_dir is None:
        args.out_dir = Path(f"/content/{args.domain}_think_out")
    gd_raw = str(args.gdrive_dest or "").strip()
    if args.no_gdrive or gd_raw.lower() == "none":
        args.gdrive_dest = ""
    elif not gd_raw:
        args.gdrive_dest = f"gdrive:qsa-dfly2-archive/p6-{args.domain}-qwen38-27b"

    worker_tag = (args.worker_id or "").strip()
    chunk_range = parse_chunk_range(args.chunks)
    effort_weights = parse_effort_mix(args.effort_mix) if args.mode in ("think", "mixed") else [("none", 1.0)]
    greedy_efforts = parse_greedy_efforts(args.greedy_efforts)
    effort_max_tokens = parse_effort_max_tokens(args.effort_max_tokens)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = (args.out_dir / worker_tag) if worker_tag else args.out_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    remote_worker_dest = f"{args.gdrive_dest}/{worker_tag}" if (args.gdrive_dest and worker_tag) else args.gdrive_dest

    if args.gdrive_dest:
        r = subprocess.run(["rclone", *RCLONE_NET_FLAGS, "mkdir", remote_worker_dest], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"FATAL: rclone preflight failed: {r.stderr.strip()}")
        print(f"[gdrive-preflight] OK: {remote_worker_dest}", flush=True)

    pool_path = args.pool_file if args.pool_file is not None else (args.out_dir / "prompts_pool.json")
    if not pool_path.exists() and args.gdrive_dest and try_restore_remote_safe(args.gdrive_dest, "prompts_pool.json", pool_path):
        print(f"[prompts] restored prompts_pool.json from {args.gdrive_dest}", flush=True)

    if pool_path.exists():
        full_pool = json.loads(pool_path.read_text(encoding="utf-8"))
        print(f"[prompts] reloaded {len(full_pool)} prompts from {pool_path}", flush=True)
    elif args.require_frozen_pool:
        raise FileNotFoundError(
            f"FATAL: --require-frozen-pool is set but {pool_path} was not found locally or on {args.gdrive_dest}"
        )
    else:
        full_pool = collect_domain_prompts(args.domain, args.num_prompts, args.seed)
        _atomic_write_text(pool_path, json.dumps(full_pool, ensure_ascii=False))
        if args.gdrive_dest:
            rclone_copy_safe(pool_path, args.gdrive_dest)

    decontam_path = args.decontam_file
    if decontam_path is None and not args.require_frozen_pool and DEFAULT_DECONTAM_FILE.is_file() and args.num_prompts >= 1000:
        decontam_path = DEFAULT_DECONTAM_FILE
    if decontam_path is None and not args.require_frozen_pool and args.num_prompts >= 1000:
        print(f"[warn:{args.domain}] No --decontam-file passed for {args.num_prompts}-prompt run; decontamination skipped", flush=True)
    blocked_texts = load_decontam_texts(decontam_path)
    full_pool, decontam_removed = decontaminate_prompts(full_pool, blocked_texts)
    if decontam_removed:
        print(f"[prompts:{args.domain}] decontaminated {decontam_removed} overlap prompts", flush=True)

    pool = filter_pool_by_chunks(full_pool, chunk_range, chunk_size=args.shard_size)
    if chunk_range is not None:
        print(f"[chunks:{args.domain}] worker={worker_tag or 'default'} chunks={chunk_range[0]}-{chunk_range[1]} selected={len(pool)}/{len(full_pool)}", flush=True)

    done_ids, max_shard_idx = scan_completed_ids(args.gdrive_dest, args.out_dir)
    next_shard_idx = max_shard_idx.get(worker_tag, -1) + 1

    remaining_pool = [item for item in pool if item["id"] not in done_ids]
    total_prompts = len(pool)
    already_done = total_prompts - len(remaining_pool)
    n_shards_est = (total_prompts + args.shard_size - 1) // args.shard_size

    # Compute target think effort distribution from the assigned frozen slice (if pre-assigned)
    slice_think_eff: dict[str, int] = {}
    for it in pool:
        it_mode = str(it.get("mode") or ("nothink" if args.mode == "nothink" else "think")).lower()
        if it_mode == "think":
            ef = str(it.get("reasoning_effort") or pick_reasoning_effort(it["id"], effort_weights))
            slice_think_eff[ef] = slice_think_eff.get(ef, 0) + 1

    print(
        f"[gen:{args.domain}] worker={worker_tag or 'single'} model={args.model_id} mode={args.mode} "
        f"prompts={total_prompts} remaining={len(remaining_pool)} already_done={already_done} "
        f"next_shard={next_shard_idx:04d} T={args.temperature} top_k={args.top_k} top_p={args.top_p}",
        flush=True,
    )
    if not remaining_pool:
        manifest = {
            "status": "done",
            "domain": args.domain,
            "worker_id": worker_tag,
            "chunks": args.chunks,
            "model": args.model_id,
            "mode": args.mode,
            "total_saved": total_prompts,
            "total_stop_this_run": 0,
            "total_trunc_this_run": 0,
            "total_exact_loop_this_run": 0,
            "total_soft_loop_this_run": 0,
            "total_greedy_this_run": 0,
            "n_over_8192_this_run": 0,
            "gate_warnings": [],
        }
        mname = f"manifest_{worker_tag}.json" if worker_tag else "manifest.json"
        mpath = work_dir / mname
        _atomic_write_text(mpath, json.dumps(manifest, indent=2, ensure_ascii=False))
        if remote_worker_dest:
            rclone_copy_safe(mpath, remote_worker_dest)
        print(f"[gen:{args.domain}] ALL DONE (0 remaining prompts).", flush=True)
        return

    from transformers import AutoTokenizer
    from vllm import EngineArgs, LLMEngine, SamplingParams

    try:
        from vllm.sampling_params import RequestOutputKind

        _delta_kind = RequestOutputKind.DELTA
    except Exception:
        _delta_kind = None
    use_delta = _delta_kind is not None

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    think_close_ids = tokenizer.encode("</think>", add_special_tokens=False)
    think_close_tid = think_close_ids[0] if len(think_close_ids) == 1 else None

    ea_kwargs = dict(
        model=args.model_id,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        kv_cache_dtype=args.kv_cache_dtype,
    )
    if args.quantization == "fp8":
        ea_kwargs["quantization"] = "fp8"

    engine = LLMEngine.from_engine_args(EngineArgs(**ea_kwargs))
    stop_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None
    extra_sp = {"output_kind": _delta_kind} if use_delta else {}

    upload_pool = ThreadPoolExecutor(max_workers=2) if remote_worker_dest else None
    upload_futures: list[Future] = []

    pending_idx = 0
    in_flight: dict[str, tuple[dict, float, str, str]] = {}
    accumulators: dict[str, OutputAccumulator] = {}
    prompt_ids_map: dict[str, list[int]] = {}
    next_exact_chk: dict[str, int] = {}
    next_soft_chk: dict[str, int] = {}
    shard_buf: list[dict] = []
    shard_gen_toks = 0
    shard_stop_cnt = 0
    shard_loop_cnt = 0
    shard_t0 = time.time()
    total_saved = already_done
    total_stop = total_trunc = total_exact_loop = total_soft_loop = 0
    total_greedy = total_skipped_long = n_over_8192 = 0
    effort_counts: dict[str, int] = {}
    effort_stop_counts: dict[str, int] = {}
    mode_counts: dict[str, int] = {}
    mode_stop_counts: dict[str, int] = {}
    effort_greedy_stop_counts: dict[str, int] = {}
    total_gen_tokens = window_gen_tokens = 0
    t_start = t_last_log = time.time()
    wall_stopped = False

    def _enqueue_up_to_depth() -> None:
        nonlocal pending_idx, total_skipped_long, wall_stopped
        if args.max_wall_min > 0.0 and (time.time() - t_start) >= float(args.max_wall_min) * 60.0:
            wall_stopped = True
            return
        while pending_idx < len(remaining_pool) and len(in_flight) < args.queue_depth:
            item = remaining_pool[pending_idx]
            pending_idx += 1
            item_mode = str(item.get("mode") or ("nothink" if args.mode == "nothink" else "think")).strip().lower()
            if item_mode not in ("think", "nothink"):
                item_mode = "think"
            if item_mode == "nothink":
                effort = "none"
            else:
                effort = str(item.get("reasoning_effort") or pick_reasoning_effort(item["id"], effort_weights))
            p_str = render_prompt_for_effort(
                tokenizer,
                item["prompt"],
                item_mode,
                effort,
                system=item.get("system"),
                tools=item.get("tools"),
            )
            p_ids = tokenizer.encode(p_str, add_special_tokens=False)
            if effort in effort_max_tokens:
                cap = effort_max_tokens[effort]
            else:
                cap = int(item.get("max_tokens_cap") or args.max_tokens)
            eff_max_toks = clamp_max_tokens(len(p_ids), min(args.max_tokens, cap), args.max_model_len)
            if eff_max_toks < 32:
                total_skipped_long += 1
                continue
            if "is_greedy" in item and item["is_greedy"] is not None:
                is_greedy = bool(item["is_greedy"])
            else:
                is_greedy = pick_is_greedy(item["id"], args.greedy_ratio, effort, greedy_efforts)
            if is_greedy:
                sp = SamplingParams(
                    temperature=0.0, max_tokens=eff_max_toks, stop_token_ids=stop_ids, **extra_sp,
                )
            else:
                sp = SamplingParams(
                    temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                    max_tokens=eff_max_toks, stop_token_ids=stop_ids, **extra_sp,
                )
            req_id = f"req_{pending_idx}_{item['id']}"
            engine.add_request(req_id, p_str, sp)
            in_flight[req_id] = (item, sp.temperature, effort, item_mode)
            accumulators[req_id] = OutputAccumulator(delta_mode=use_delta)
            prompt_ids_map[req_id] = p_ids
            next_exact_chk[req_id] = 1024
            next_soft_chk[req_id] = 2048

    def _flush_shard(force: bool = False) -> None:
        nonlocal next_shard_idx, shard_buf, shard_gen_toks, shard_stop_cnt, shard_loop_cnt, shard_t0
        if not shard_buf or (not force and len(shard_buf) < args.shard_size):
            return
        still_running: list[Future] = []
        for fut in upload_futures:
            if fut.done():
                if not fut.result():
                    raise RuntimeError("Background Google Drive upload failed!")
            else:
                still_running.append(fut)
        upload_futures[:] = still_running

        prefix = f"shard_{worker_tag}_" if worker_tag else "shard_"
        sname = f"{prefix}{next_shard_idx:04d}.jsonl"
        spath = work_dir / sname
        n_buf = len(shard_buf)
        _atomic_write_text(spath, "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in shard_buf))
        dt = max(time.time() - shard_t0, 1e-6)
        print(
            f"[shard:{args.domain}:{worker_tag or 's'} {next_shard_idx:04d}/{n_shards_est}] saved={n_buf} "
            f"stop={shard_stop_cnt}/{n_buf} tok/s={shard_gen_toks/dt:.0f} "
            f"vram={query_gpu_vram_gb():.1f}GB total={total_saved}/{total_prompts}",
            flush=True,
        )
        if upload_pool is not None and remote_worker_dest:
            upload_futures.append(upload_pool.submit(rclone_copy_safe, spath, remote_worker_dest, True))
        next_shard_idx += 1
        shard_buf = []
        shard_gen_toks = 0
        shard_stop_cnt = 0
        shard_loop_cnt = 0
        shard_t0 = time.time()

    def _finalize_record(rid: str, out, finish_reason: str, comp_ratio: float | None = None) -> None:
        nonlocal total_saved, total_stop, total_trunc, total_exact_loop, total_soft_loop
        nonlocal total_greedy, n_over_8192
        nonlocal shard_gen_toks, shard_stop_cnt, shard_loop_cnt
        item, temp, effort, item_mode = in_flight.pop(rid)
        acc = accumulators.pop(rid)
        p_ids_fallback = prompt_ids_map.pop(rid, [])
        next_exact_chk.pop(rid, None)
        next_soft_chk.pop(rid, None)

        prompt_ids = list(out.prompt_token_ids) if getattr(out, "prompt_token_ids", None) else p_ids_fallback
        comp_ids = acc.token_ids
        text = acc.text
        has_think_close, thinking, answer, n_think_toks, n_ans_toks = split_think_and_count(
            text, comp_ids, mode=item_mode, think_close_tid=think_close_tid,
            encode_fn=lambda s: tokenizer.encode(s, add_special_tokens=False),
        )
        ratio = comp_ratio if comp_ratio is not None else calc_tail_compress_ratio(text, max_chars=4096)
        effort_counts[effort] = effort_counts.get(effort, 0) + 1
        mode_counts[item_mode] = mode_counts.get(item_mode, 0) + 1
        is_greedy_rec = temp == 0.0
        if is_greedy_rec:
            total_greedy += 1
        if len(prompt_ids) + len(comp_ids) > 8192:
            n_over_8192 += 1
        if finish_reason == "stop":
            total_stop += 1
            shard_stop_cnt += 1
            effort_stop_counts[effort] = effort_stop_counts.get(effort, 0) + 1
            mode_stop_counts[item_mode] = mode_stop_counts.get(item_mode, 0) + 1
            eg_key = f"{effort}_{'greedy' if is_greedy_rec else 'sample'}"
            effort_greedy_stop_counts[eg_key] = effort_greedy_stop_counts.get(eg_key, 0) + 1
        elif finish_reason == "exact_loop_abort":
            total_exact_loop += 1
            shard_loop_cnt += 1
        elif finish_reason == "soft_loop_abort":
            total_soft_loop += 1
            shard_loop_cnt += 1
        else:
            total_trunc += 1

        rec = {
            "id": item["id"],
            "domain": args.domain,
            "source": item["source"],
            "subsource": item.get("subsource", item["source"]),
            "chunk_id": item.get("chunk_id"),
            "has_system": bool(item.get("system")),
            "has_tools": bool(item.get("tools")),
            "model": args.model_id,
            "mode": item_mode,
            "reasoning_effort": effort,
            "is_greedy": is_greedy_rec,
            "temperature": temp,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "finish_reason": finish_reason,
            "has_think_close": has_think_close,
            "tail_compress_ratio": ratio,
            "prompt": item["prompt"],
            "thinking": thinking,
            "answer": answer,
            "input_ids": prompt_ids + comp_ids,
            "loss_mask": [False] * len(prompt_ids) + [True] * len(comp_ids),
            "n_prompt_tokens": len(prompt_ids),
            "n_comp_tokens": len(comp_ids),
            "n_think_tokens": n_think_toks,
            "n_answer_tokens": n_ans_toks,
        }
        shard_buf.append(rec)
        shard_gen_toks += len(comp_ids)
        total_saved += 1
        if len(shard_buf) >= args.shard_size:
            _flush_shard(force=False)

    _enqueue_up_to_depth()
    while engine.has_unfinished_requests() or (not wall_stopped and pending_idx < len(remaining_pool)):
        if not wall_stopped:
            _enqueue_up_to_depth()
        for out in engine.step():
            rid = out.request_id
            if rid not in in_flight or not out.outputs:
                continue
            if getattr(out, "prompt_token_ids", None):
                prompt_ids_map[rid] = list(out.prompt_token_ids)
            comp = out.outputs[0]
            acc = accumulators[rid]
            delta = acc.update(comp.token_ids, comp.text)
            if delta:
                total_gen_tokens += delta
                window_gen_tokens += delta
            cur_len = len(acc.token_ids)
            if out.finished:
                _finalize_record(rid, out, str(comp.finish_reason or "unknown"))
                continue
            aborted_reason = ""
            measured_ratio: float | None = None
            if cur_len >= next_exact_chk.get(rid, 1024):
                next_exact_chk[rid] = cur_len + 256
                if detect_exact_loop(acc.token_ids):
                    aborted_reason = "exact_loop_abort"
            if not aborted_reason and cur_len >= next_soft_chk.get(rid, 2048):
                next_soft_chk[rid] = cur_len + 512
                is_soft, measured_ratio = detect_soft_loop(acc.tail_text(4096), acc.token_ids)
                if is_soft:
                    aborted_reason = "soft_loop_abort"
            if aborted_reason:
                try:
                    engine.abort_request(rid)
                except Exception:
                    pass
                _finalize_record(rid, out, aborted_reason, comp_ratio=measured_ratio)

        now = time.time()
        if now - t_last_log >= args.log_interval_sec:
            w_dt = max(now - t_last_log, 1e-6)
            print(
                f"[progress:{args.domain}:{worker_tag or 's'}] done={total_saved}/{total_prompts} active={len(in_flight)} "
                f"gen_tok={total_gen_tokens/1e6:.2f}M ({window_gen_tokens/w_dt:.0f} tok/s)",
                flush=True,
            )
            window_gen_tokens = 0
            t_last_log = now

    _flush_shard(force=True)
    for fut in upload_futures:
        if not fut.result():
            raise RuntimeError("Final Google Drive upload failed!")
    if upload_pool is not None:
        upload_pool.shutdown(wait=True)

    run_status = "wall_limit" if (wall_stopped and pending_idx < len(remaining_pool)) else "done"
    manifest = {
        "status": run_status,
        "domain": args.domain,
        "worker_id": worker_tag,
        "chunks": args.chunks,
        "model": args.model_id,
        "mode": args.mode,
        "effort_mix": args.effort_mix,
        "pool_think_effort_weights": slice_think_eff,
        "max_tokens": args.max_tokens,
        "effort_max_tokens": effort_max_tokens,
        "max_model_len": args.max_model_len,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "greedy_ratio": args.greedy_ratio,
        "greedy_efforts": list(greedy_efforts),
        "total_saved": total_saved,
        "total_prompts_in_slice": total_prompts,
        "total_stop_this_run": total_stop,
        "total_trunc_this_run": total_trunc,
        "total_exact_loop_this_run": total_exact_loop,
        "total_soft_loop_this_run": total_soft_loop,
        "total_greedy_this_run": total_greedy,
        "total_skipped_long_this_run": total_skipped_long,
        "n_over_8192_this_run": n_over_8192,
        "decontam_file": str(decontam_path) if decontam_path else None,
        "decontam_removed": decontam_removed,
        "mode_counts": mode_counts,
        "mode_stop_counts": mode_stop_counts,
        "effort_counts": effort_counts,
        "effort_stop_counts": effort_stop_counts,
        "effort_greedy_stop_counts": dict(sorted(effort_greedy_stop_counts.items())),
        "total_gen_tokens_this_run": total_gen_tokens,
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    manifest["gate_warnings"] = validate_manifest_gates(manifest, effort_weights)
    mname = f"manifest_{worker_tag}.json" if worker_tag else "manifest.json"
    mpath = work_dir / mname
    _atomic_write_text(mpath, json.dumps(manifest, indent=2, ensure_ascii=False))
    if remote_worker_dest:
        rclone_copy_safe(mpath, remote_worker_dest)
    print(f"[gen:{args.domain}:{worker_tag or 's'}] {run_status.upper()}: {manifest}", flush=True)
    if manifest["gate_warnings"] and not args.allow_gate_warnings:
        raise RuntimeError(f"Datagen acceptance gates failed: {manifest['gate_warnings']}")


if __name__ == "__main__":
    main()
