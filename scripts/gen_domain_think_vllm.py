#!/usr/bin/env python3
"""Multi-domain On-Policy (<think> / NoThink) corpus generator for Qwen/Qwen3.8-27B via vLLM V1.

Generates clean self-generated T=1.0 top_k=20 top_p=0.95 shards for ``en``, ``code``, ``math``,
or ``ja`` with configurable ``reasoning_effort`` mixes (e.g. ``xhigh:0.6,low:0.4``) so Phase 6
DFly2 trains on purified, mixed-effort trajectories aligned with real Z170 serving.

Output JSONL records are directly consumable by ``qsa_dfly2.data_v2.conv_own_think``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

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
    list_remote_shards,
    load_completed_ids_from_gdrive,
    query_gpu_vram_gb,
    rclone_copy,
    split_think_and_count,
    try_restore_remote_file,
)

SUPPORTED_DOMAINS = ("en", "code", "math", "ja")
VALID_EFFORTS = ("xhigh", "medium", "low")
VALID_GREEDY_EFFORTS = ("xhigh", "medium", "low", "none")


def parse_effort_mix(spec: str) -> list[tuple[str, float]]:
    """Parse ``'xhigh:0.6,low:0.4'`` into normalized cumulative weights."""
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
    raw_eff_counts = manifest.get("effort_counts") or {}
    stop_eff_counts = manifest.get("effort_stop_counts") or {}
    effort_counts = stop_eff_counts if sum(int(v) for v in stop_eff_counts.values()) > 0 else raw_eff_counts
    tot_eff = sum(int(v) for v in effort_counts.values())
    if tot_eff > 0 and manifest.get("mode", "think") == "think":
        for eff, target_w in effort_weights:
            actual_w = int(effort_counts.get(eff, 0)) / tot_eff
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
                    for key in ("problem", "query"):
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
    if domain == "ja":
        pool = collect_ja_prompts(num_prompts, seed)
        for item in pool:
            item.setdefault("domain", "ja")
        return pool
    if domain == "en":
        specs = [
            ("HuggingFaceH4/ultrachat_200k", None, "train_sft", 0.45),
            ("teknium/OpenHermes-2.5", None, "train", 0.35),
            ("argilla/magpie-ultra-v0.1", None, "train", 0.20),
        ]
        return _collect_prompts_from_specs("en", specs, num_prompts, seed)
    if domain == "code":
        specs = [
            ("ise-uiuc/Magicoder-Evol-Instruct-110K", None, "train", 0.45),
            ("m-a-p/CodeFeedback-Filtered-Instruction", None, "train", 0.35),
            ("nvidia/OpenCodeInstruct", None, "train", 0.20),
        ]
        return _collect_prompts_from_specs("code", specs, num_prompts, seed)
    specs = [
        ("open-r1/OpenR1-Math-220k", "default", "train", 0.60),
        ("AI-MO/NuminaMath-CoT", None, "train", 0.40),
    ]
    return _collect_prompts_from_specs("math", specs, num_prompts, seed)


def render_prompt_for_effort(tokenizer, user_prompt: str, mode: str, effort: str) -> str:
    """Render official Qwen3.8 chat prompt supporting xhigh/medium/low thinking or nothink."""
    msgs = [{"role": "user", "content": user_prompt}]
    if mode != "think":
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
            enable_thinking=True, reasoning_effort=effort,
        )
    except TypeError:
        if effort != "xhigh":
            from qsa_dfly2.data_v2 import render_prompt

            return render_prompt(user_prompt, think=True, reasoning_effort=effort)
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Generate Qwen3.8-27B multi-domain On-Policy corpus via vLLM V1 continuous streaming"
    )
    p.add_argument("--domain", type=str, required=True, choices=list(SUPPORTED_DOMAINS))
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3.8-27B")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--gdrive-dest", type=str, default="")
    p.add_argument("--num-prompts", type=int, default=20000)
    p.add_argument("--shard-size", type=int, default=500)
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--max-model-len", type=int, default=20480)
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--max-num-batched-tokens", type=int, default=16384)
    p.add_argument("--queue-depth", type=int, default=256)
    p.add_argument("--kv-cache-dtype", type=str, default="fp8", choices=["fp8", "auto"])
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--greedy-ratio", type=float, default=0.0,
                   help="Fraction of prompts sampled greedily (T=0); recommended 0.10-0.15 for hybrid greedy+sampling trajectory coverage")
    p.add_argument("--greedy-efforts", type=str, default="low,medium,none",
                   help="Comma-separated effort modes eligible for T=0 greedy generation (default avoids xhigh loops)")
    p.add_argument("--decontam-file", type=Path, default=None,
                   help="Optional JSON/JSONL/text file of held-out/eval prompts to exclude from generation")
    p.add_argument("--no-gdrive", action="store_true",
                   help="Disable rclone preflight/restore/upload even if --gdrive-dest is non-empty")
    p.add_argument("--allow-gate-warnings", action="store_true",
                   help="Write manifest and exit 0 even when post-datagen acceptance gate thresholds warn")
    p.add_argument("--mode", type=str, default="think", choices=["think", "nothink"])
    p.add_argument("--effort-mix", type=str, default="xhigh:0.55,medium:0.20,low:0.25",
                   help="Weighted reasoning_effort mix in think mode, e.g. 'xhigh:0.55,medium:0.20,low:0.25'")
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
        args.gdrive_dest = f"gdrive:qsa-dfly2-archive/{args.domain}-think-qwen38-27b-t10"

    effort_weights = parse_effort_mix(args.effort_mix) if args.mode == "think" else [("none", 1.0)]
    greedy_efforts = parse_greedy_efforts(args.greedy_efforts)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.gdrive_dest:
        r = subprocess.run(["rclone", "mkdir", args.gdrive_dest], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"FATAL: rclone preflight failed: {r.stderr.strip()}")
        print(f"[gdrive-preflight] OK: {args.gdrive_dest}", flush=True)

    pool_path = args.out_dir / "prompts_pool.json"
    if not pool_path.exists() and args.gdrive_dest and try_restore_remote_file(args.gdrive_dest, "prompts_pool.json", pool_path):
        print(f"[prompts] restored prompts_pool.json from {args.gdrive_dest}", flush=True)
    if pool_path.exists():
        pool = json.loads(pool_path.read_text(encoding="utf-8"))
        print(f"[prompts] reloaded {len(pool)} prompts from {pool_path}", flush=True)
    else:
        pool = collect_domain_prompts(args.domain, args.num_prompts, args.seed)
        pool_path.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf-8")
        if args.gdrive_dest:
            rclone_copy(pool_path, args.gdrive_dest)

    if args.decontam_file is None and args.num_prompts >= 1000:
        print(
            f"[warn:{args.domain}] No --decontam-file passed for {args.num_prompts}-prompt run; decontamination skipped",
            flush=True,
        )
    blocked_texts = load_decontam_texts(args.decontam_file)
    pool, decontam_removed = decontaminate_prompts(pool, blocked_texts)
    if decontam_removed:
        print(f"[prompts:{args.domain}] decontaminated {decontam_removed} overlap prompts", flush=True)

    remote_shards = list_remote_shards(args.gdrive_dest) if args.gdrive_dest else []
    done_ids = load_completed_ids_from_gdrive(args.gdrive_dest, remote_shards, args.out_dir) if args.gdrive_dest else set()
    next_shard_idx = 0
    if remote_shards:
        nums = []
        for s in remote_shards:
            try:
                nums.append(int(s.replace("shard_", "").replace(".jsonl", "")))
            except ValueError:
                pass
        if nums:
            next_shard_idx = max(nums) + 1
    else:
        local_shards = sorted(args.out_dir.glob("shard_*.jsonl"))
        if local_shards:
            for lp in local_shards:
                for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.strip():
                        try:
                            done_ids.add(json.loads(line)["id"])
                        except Exception:
                            pass
            try:
                next_shard_idx = max(int(lp.stem.split("_")[1]) for lp in local_shards) + 1
            except Exception:
                pass

    remaining_pool = [item for item in pool if item["id"] not in done_ids]
    total_prompts = len(pool)
    already_done = total_prompts - len(remaining_pool)
    n_shards_est = (total_prompts + args.shard_size - 1) // args.shard_size
    print(
        f"[gen:{args.domain}] model={args.model_id} mode={args.mode} effort_mix={args.effort_mix} "
        f"prompts={total_prompts} remaining={len(remaining_pool)} already_done={already_done} "
        f"T={args.temperature} top_k={args.top_k} top_p={args.top_p}",
        flush=True,
    )
    if not remaining_pool:
        print(f"[gen:{args.domain}] ALL DONE: 0 remaining prompts.", flush=True)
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

    upload_pool = ThreadPoolExecutor(max_workers=2) if args.gdrive_dest else None
    upload_futures: list[Future] = []

    pending_idx = 0
    in_flight: dict[str, tuple[dict, float, str]] = {}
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
    total_gen_tokens = window_gen_tokens = 0
    t_start = t_last_log = time.time()

    def _enqueue_up_to_depth() -> None:
        nonlocal pending_idx, total_skipped_long
        while pending_idx < len(remaining_pool) and len(in_flight) < args.queue_depth:
            item = remaining_pool[pending_idx]
            pending_idx += 1
            effort = pick_reasoning_effort(item["id"], effort_weights)
            p_str = render_prompt_for_effort(tokenizer, item["prompt"], args.mode, effort)
            p_ids = tokenizer.encode(p_str, add_special_tokens=False)
            eff_max_toks = clamp_max_tokens(len(p_ids), args.max_tokens, args.max_model_len)
            if eff_max_toks < 32:
                total_skipped_long += 1
                continue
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
            in_flight[req_id] = (item, sp.temperature, effort)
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

        sname = f"shard_{next_shard_idx:04d}.jsonl"
        spath = args.out_dir / sname
        n_buf = len(shard_buf)
        with spath.open("w", encoding="utf-8") as f:
            for rec in shard_buf:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        dt = max(time.time() - shard_t0, 1e-6)
        print(
            f"[shard:{args.domain} {next_shard_idx:04d}/{n_shards_est}] saved={n_buf} "
            f"stop={shard_stop_cnt}/{n_buf} tok/s={shard_gen_toks/dt:.0f} "
            f"vram={query_gpu_vram_gb():.1f}GB total={total_saved}/{total_prompts}",
            flush=True,
        )
        if upload_pool is not None and args.gdrive_dest:
            upload_futures.append(upload_pool.submit(rclone_copy, spath, args.gdrive_dest, True))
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
        item, temp, effort = in_flight.pop(rid)
        acc = accumulators.pop(rid)
        p_ids_fallback = prompt_ids_map.pop(rid, [])
        next_exact_chk.pop(rid, None)
        next_soft_chk.pop(rid, None)

        prompt_ids = list(out.prompt_token_ids) if getattr(out, "prompt_token_ids", None) else p_ids_fallback
        comp_ids = acc.token_ids
        text = acc.text
        has_think_close, thinking, answer, n_think_toks, n_ans_toks = split_think_and_count(
            text, comp_ids, mode=args.mode, think_close_tid=think_close_tid,
            encode_fn=lambda s: tokenizer.encode(s, add_special_tokens=False),
        )
        ratio = comp_ratio if comp_ratio is not None else calc_tail_compress_ratio(text, max_chars=4096)
        effort_counts[effort] = effort_counts.get(effort, 0) + 1
        is_greedy_rec = temp == 0.0
        if is_greedy_rec:
            total_greedy += 1
        if len(prompt_ids) + len(comp_ids) > 8192:
            n_over_8192 += 1
        if finish_reason == "stop":
            total_stop += 1
            shard_stop_cnt += 1
            effort_stop_counts[effort] = effort_stop_counts.get(effort, 0) + 1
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
            "model": args.model_id,
            "mode": args.mode,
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
    while engine.has_unfinished_requests() or pending_idx < len(remaining_pool):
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
                f"[progress:{args.domain}] done={total_saved}/{total_prompts} active={len(in_flight)} "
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

    manifest = {
        "status": "done",
        "domain": args.domain,
        "model": args.model_id,
        "mode": args.mode,
        "effort_mix": args.effort_mix,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "greedy_ratio": args.greedy_ratio,
        "greedy_efforts": list(greedy_efforts),
        "total_saved": total_saved,
        "total_stop_this_run": total_stop,
        "total_trunc_this_run": total_trunc,
        "total_exact_loop_this_run": total_exact_loop,
        "total_soft_loop_this_run": total_soft_loop,
        "total_greedy_this_run": total_greedy,
        "total_skipped_long_this_run": total_skipped_long,
        "n_over_8192_this_run": n_over_8192,
        "decontam_file": str(args.decontam_file) if args.decontam_file else None,
        "decontam_removed": decontam_removed,
        "effort_counts": effort_counts,
        "effort_stop_counts": effort_stop_counts,
        "total_gen_tokens_this_run": total_gen_tokens,
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    manifest["gate_warnings"] = validate_manifest_gates(manifest, effort_weights)
    mpath = args.out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.gdrive_dest:
        rclone_copy(mpath, args.gdrive_dest)
    print(f"[gen:{args.domain}] ALL DONE: {manifest}", flush=True)
    if manifest["gate_warnings"] and not args.allow_gate_warnings:
        raise RuntimeError(f"Datagen acceptance gates failed: {manifest['gate_warnings']}")


if __name__ == "__main__":
    main()
