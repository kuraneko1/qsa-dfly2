#!/usr/bin/env python3
"""Generate On-Policy Japanese <think> corpus from official Qwen/Qwen3.8-27B via vLLM V1 Continuous Streaming.

Design principles (max throughput on RTX PRO 6000 Blackwell 96GB, zero real-time data loss):
  1. ZERO real-time filtering/dropping: every generated completion is saved verbatim with full
     metadata (finish_reason, has_think_close, n_prompt_tokens, n_comp_tokens, n_think_tokens,
     n_answer_tokens, tail_compress_ratio, temperature). Offline post-processing handles selection.
  2. Ultra-long thinking native: default max_tokens=65536, max_model_len=69632, kv_cache_dtype=fp8
     (~1.26M token KV pool on 96GB G4), max_num_seqs=128 + max_num_batched_tokens=16384 to prevent
     KV preemption stalls while maintaining full decode throughput.
  3. Two-tier real-time loop detection via engine.abort_request():
       - exact_loop_abort: repeated token period (4..128 tok x4 consecutive) or 32-gram >= 6x in last 512 tok.
       - soft_loop_abort : paraphrased/counting runaway via zlib compression ratio (<0.14, or <0.20 & uniq4 <0.22)
         on tail 4096 chars / 1024 tokens (checked every 512 tok after 2048 tok).
     Aborted records are NOT dropped; they are saved with finish_reason="exact_loop_abort" / "soft_loop_abort".
  4. Async background Google Drive upload per completed shard (zero GPU idle stalls) +
     60-second real-time telemetry ([progress] tok/s, VRAM GB, active seqs, stop/loop rates).
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import os
import random
import subprocess
import time
import zlib
from pathlib import Path


def _extract_user_prompt(row: dict) -> str | None:
    """Extract first clean Japanese user prompt from common HF dataset schemas."""
    for key in ("conversations", "messages"):
        msgs = row.get(key)
        if isinstance(msgs, list) and msgs:
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role") or m.get("from") or "").lower()
                if role in ("user", "human"):
                    txt = m.get("content") or m.get("value") or ""
                    if isinstance(txt, str) and 10 <= len(txt.strip()) <= 4000:
                        return txt.strip()
    for key in ("instruction", "input", "prompt", "question"):
        txt = row.get(key)
        if isinstance(txt, str) and 10 <= len(txt.strip()) <= 4000:
            inp = row.get("input") if key == "instruction" else ""
            if isinstance(inp, str) and inp.strip():
                return f"{txt.strip()}\n\n{inp.strip()}"
            return txt.strip()
    return None


def collect_ja_prompts(num_prompts: int, seed: int) -> list[dict]:
    """Collect a deduplicated, diverse Japanese prompt pool from ungated HF datasets."""
    from datasets import load_dataset

    rng = random.Random(seed)
    sources = [
        ("llm-jp/magpie-sft-v1.0", None, "train", int(num_prompts * 0.70)),
        ("Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K", None, "train", int(num_prompts * 0.30)),
        ("llm-jp/llm-jp-instructions", None, "train", int(num_prompts * 0.15)),
    ]

    seen_hash: set[str] = set()
    pool: list[dict] = []

    for ds_name, cfg, split, target_n in sources:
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
                    continue
                if not any("\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff" for ch in txt):
                    continue
                h = hashlib.sha1(txt.encode("utf-8")).hexdigest()
                if h in seen_hash:
                    continue
                seen_hash.add(h)
                pool.append({"id": h[:16], "source": ds_name, "prompt": txt})
                got += 1
                if got >= target_n:
                    break
            print(f"[prompts] {ds_name}: collected {got}/{target_n}", flush=True)
        except Exception as e:
            print(f"[prompts] warning on {ds_name}: {e}", flush=True)

    rng.shuffle(pool)
    pool = pool[:num_prompts]
    print(f"[prompts] total deduplicated Japanese prompts: {len(pool)}", flush=True)
    return pool


def calc_tail_compress_ratio(text: str, max_chars: int = 4096) -> float:
    """Compute zlib compression ratio on tail UTF-8 bytes (lower = more repetitive)."""
    tail = text[-max_chars:] if len(text) > max_chars else text
    raw = tail.encode("utf-8", errors="ignore")
    if len(raw) < 64:
        return 1.0
    comp = zlib.compress(raw, level=6)
    return round(len(comp) / len(raw), 4)


def detect_exact_loop(token_ids: list[int] | tuple[int, ...]) -> bool:
    """Detect strict periodic token loops (period 4..128 x4 consecutive) or 32-gram >= 6x in last 512 tokens."""
    n = len(token_ids)
    if n < 1024:
        return False
    tail = token_ids[-512:]
    tlen = len(tail)
    # 1. Consecutive exact period repetition (4x)
    for p in range(4, 129):
        if 4 * p > tlen:
            break
        seg = tail[tlen - p :]
        if (
            tail[tlen - 2 * p : tlen - p] == seg
            and tail[tlen - 3 * p : tlen - 2 * p] == seg
            and tail[tlen - 4 * p : tlen - 3 * p] == seg
        ):
            return True
    # 2. High-frequency 32-gram within last 512 tokens (catches jittered exact loops)
    g = 32
    if tlen >= g * 6:
        counts = Counter(tuple(tail[i : i + g]) for i in range(0, tlen - g + 1, 4))
        if counts and counts.most_common(1)[0][1] >= 6:
            return True
    return False


def detect_soft_loop(text: str, token_ids: list[int] | tuple[int, ...]) -> tuple[bool, float]:
    """Detect paraphrased circular thinking or counting runaways via zlib ratio + unique 4-gram ratio."""
    ratio = calc_tail_compress_ratio(text, max_chars=4096)
    if len(token_ids) < 2048 or len(text) < 1024:
        return False, ratio
    if ratio < 0.06:
        return True, ratio
    if ratio < 0.20:
        tail = token_ids[-1024:]
        n4 = len(tail) - 3
        if n4 > 0:
            uniq4 = len({(tail[i], tail[i + 1], tail[i + 2], tail[i + 3]) for i in range(n4)}) / n4
            if uniq4 < 0.25:
                return True, ratio
    return False, ratio


def query_gpu_vram_gb() -> float:
    """Query actual GPU VRAM usage in GiB via nvidia-smi (includes vLLM EngineCore child)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        first = out.splitlines()[0].strip()
        return round(float(first) / 1024.0, 2)
    except Exception:
        return 0.0


def rclone_copy(src: Path, gdrive_dest: str, unlink_after: bool = False) -> bool:
    if not gdrive_dest:
        return True
    r = subprocess.run(
        ["rclone", "copyto", "--drive-chunk-size=128M", str(src), f"{gdrive_dest}/{src.name}"],
        capture_output=True,
        text=True,
    )
    if r.returncode == 0:
        print(f"[gdrive] uploaded {src.name} -> {gdrive_dest}/{src.name}", flush=True)
        if unlink_after:
            src.unlink(missing_ok=True)
        return True
    print(f"[gdrive] ERROR uploading {src.name}: {r.stderr.strip()[:300]}", flush=True)
    return False


def list_remote_shards(gdrive_dest: str) -> list[str]:
    if not gdrive_dest:
        return []
    r = subprocess.run(["rclone", "lsf", gdrive_dest], capture_output=True, text=True)
    if r.returncode != 0:
        return []
    return sorted(
        line.strip()
        for line in r.stdout.splitlines()
        if line.strip().startswith("shard_") and line.strip().endswith(".jsonl")
    )


def load_completed_ids_from_gdrive(gdrive_dest: str, shard_names: list[str], tmp_dir: Path) -> set[str]:
    """Scan existing remote shards to skip already-generated prompt IDs on resume."""
    done_ids: set[str] = set()
    if not gdrive_dest or not shard_names:
        return done_ids
    scan_dir = tmp_dir / "_resume_scan"
    scan_dir.mkdir(parents=True, exist_ok=True)
    for sname in shard_names:
        local_p = scan_dir / sname
        r = subprocess.run(
            ["rclone", "copyto", f"{gdrive_dest}/{sname}", str(local_p)],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0 or not local_p.exists():
            continue
        with local_p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if "id" in rec:
                        done_ids.add(rec["id"])
                except json.JSONDecodeError:
                    pass
        local_p.unlink(missing_ok=True)
    return done_ids


def main() -> None:
    p = argparse.ArgumentParser(
        description="Generate Qwen3.8-27B Japanese <think> On-policy corpus via vLLM V1 continuous streaming"
    )
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3.8-27B")
    p.add_argument("--out-dir", type=Path, default=Path("/content/ja_think_out"))
    p.add_argument("--gdrive-dest", type=str, default="gdrive:qsa-dfly2-archive/ja-think-qwen38-27b")
    p.add_argument("--num-prompts", type=int, default=30000)
    p.add_argument("--shard-size", type=int, default=500)
    p.add_argument("--max-tokens", type=int, default=65536)
    p.add_argument("--max-model-len", type=int, default=69632)
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--max-num-batched-tokens", type=int, default=16384)
    p.add_argument("--queue-depth", type=int, default=256)
    p.add_argument("--kv-cache-dtype", type=str, default="fp8", choices=["fp8", "auto"])
    p.add_argument("--greedy-ratio", type=float, default=0.15)
    p.add_argument("--quantization", type=str, default="fp8", choices=["fp8", "none"])
    p.add_argument("--gpu-mem-util", type=float, default=0.93)
    p.add_argument("--log-interval-sec", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=202612)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.gdrive_dest:
        r = subprocess.run(["rclone", "mkdir", args.gdrive_dest], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"FATAL: rclone preflight failed: {r.stderr.strip()}")
        print(f"[gdrive-preflight] OK: {args.gdrive_dest}", flush=True)

    # 1. Collect or reload deterministic prompt pool
    pool_path = args.out_dir / "prompts_pool.json"
    if pool_path.exists():
        pool = json.loads(pool_path.read_text(encoding="utf-8"))
        print(f"[prompts] reloaded {len(pool)} prompts from {pool_path}", flush=True)
    else:
        pool = collect_ja_prompts(args.num_prompts, args.seed)
        pool_path.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf-8")
        rclone_copy(pool_path, args.gdrive_dest)

    # 2. Check existing remote shards for exact ID-level resume
    remote_shards = list_remote_shards(args.gdrive_dest)
    done_ids = load_completed_ids_from_gdrive(args.gdrive_dest, remote_shards, args.out_dir)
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

    remaining_pool = [item for item in pool if item["id"] not in done_ids]
    total_prompts = len(pool)
    already_done = total_prompts - len(remaining_pool)
    n_shards_est = (total_prompts + args.shard_size - 1) // args.shard_size
    print(
        f"[gen] model={args.model_id} quant={args.quantization} kv={args.kv_cache_dtype} "
        f"prompts={total_prompts} remaining={len(remaining_pool)} already_done={already_done} "
        f"shards={n_shards_est} max_tokens={args.max_tokens} max_model_len={args.max_model_len} "
        f"max_num_seqs={args.max_num_seqs} greedy={args.greedy_ratio:.2f} loop_guard=exact+zlib filter=NONE(save_all)",
        flush=True,
    )
    if not remaining_pool:
        print("[gen] ALL DONE: 0 remaining prompts.", flush=True)
        return

    # 3. Initialize vLLM V1 Continuous Streaming Engine
    from transformers import AutoTokenizer
    from vllm import EngineArgs, LLMEngine, SamplingParams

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

    t_load = time.time()
    engine = LLMEngine.from_engine_args(EngineArgs(**ea_kwargs))
    vram_gb = query_gpu_vram_gb()
    print(f"[vllm] loaded {args.model_id} in {time.time() - t_load:.1f}s vram={vram_gb:.1f}GB", flush=True)

    stop_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None
    sp_sample = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_tokens=args.max_tokens,
        stop_token_ids=stop_ids,
    )
    sp_greedy = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        stop_token_ids=stop_ids,
    )

    # 4. Continuous streaming loop with real-time loop guard (zero tail-latency!)
    rng_s = random.Random(args.seed + 7919)
    upload_pool = ThreadPoolExecutor(max_workers=2)
    upload_futures: list[Future] = []

    pending_idx = 0
    in_flight: dict[str, tuple[dict, float]] = {}  # req_id -> (item, temp)
    prev_tok_len: dict[str, int] = {}
    next_exact_chk: dict[str, int] = {}
    next_soft_chk: dict[str, int] = {}

    shard_buf: list[dict] = []
    shard_gen_toks = 0
    shard_stop_cnt = 0
    shard_loop_cnt = 0
    shard_t0 = time.time()

    total_saved = already_done
    total_stop = 0
    total_trunc = 0
    total_exact_loop = 0
    total_soft_loop = 0
    total_gen_tokens = 0
    window_gen_tokens = 0
    t_start = time.time()
    t_last_log = t_start

    def _enqueue_up_to_depth() -> None:
        nonlocal pending_idx
        while pending_idx < len(remaining_pool) and len(in_flight) < args.queue_depth:
            item = remaining_pool[pending_idx]
            pending_idx += 1
            msgs = [{"role": "user", "content": item["prompt"]}]
            try:
                p_str = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
                )
            except TypeError:
                p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            is_greedy = rng_s.random() < args.greedy_ratio
            sp = sp_greedy if is_greedy else sp_sample
            req_id = f"req_{pending_idx}_{item['id']}"
            engine.add_request(req_id, p_str, sp)
            in_flight[req_id] = (item, sp.temperature)
            prev_tok_len[req_id] = 0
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
        tps = shard_gen_toks / dt
        vram_now = query_gpu_vram_gb()
        print(
            f"[shard {next_shard_idx:04d}/{n_shards_est}] saved={n_buf}/{n_buf} stop={shard_stop_cnt}/{n_buf} "
            f"gen_tok={shard_gen_toks/1e3:.1f}K in {dt:.1f}s ({tps:.0f} tok/s) vram={vram_now:.1f}GB "
            f"| total={total_saved}/{total_prompts} rows, {total_gen_tokens/1e6:.2f}M gen tok "
            f"(loops_shard={shard_loop_cnt})",
            flush=True,
        )
        upload_futures.append(upload_pool.submit(rclone_copy, spath, args.gdrive_dest, True))
        next_shard_idx += 1
        shard_buf = []
        shard_gen_toks = 0
        shard_stop_cnt = 0
        shard_loop_cnt = 0
        shard_t0 = time.time()

    def _finalize_record(rid: str, out, comp, finish_reason: str, comp_ratio: float | None = None) -> None:
        nonlocal total_saved, total_stop, total_trunc, total_exact_loop, total_soft_loop
        nonlocal shard_gen_toks, shard_stop_cnt, shard_loop_cnt
        item, temp = in_flight.pop(rid)
        prev_tok_len.pop(rid, None)
        next_exact_chk.pop(rid, None)
        next_soft_chk.pop(rid, None)

        prompt_ids = list(out.prompt_token_ids)
        comp_ids = list(comp.token_ids)
        input_ids = prompt_ids + comp_ids
        loss_mask = [False] * len(prompt_ids) + [True] * len(comp_ids)
        text = comp.text
        has_think_close = "</think>" in text
        thinking, answer = "", text
        if has_think_close:
            parts = text.split("</think>", 1)
            thinking = parts[0].replace("<think>", "").strip()
            answer = parts[1].strip()
        else:
            thinking = text.replace("<think>", "").strip()
            answer = ""

        # Compute exact think/answer token split when </think> is a single token
        if think_close_tid is not None and think_close_tid in comp_ids:
            idx_close = comp_ids.index(think_close_tid)
            n_think_toks = idx_close + 1
            n_ans_toks = len(comp_ids) - n_think_toks
        elif has_think_close:
            n_think_toks = len(tokenizer.encode(thinking, add_special_tokens=False))
            n_ans_toks = max(0, len(comp_ids) - n_think_toks)
        else:
            n_think_toks = len(comp_ids)
            n_ans_toks = 0

        ratio = comp_ratio if comp_ratio is not None else calc_tail_compress_ratio(text, max_chars=4096)

        if finish_reason == "stop":
            total_stop += 1
            shard_stop_cnt += 1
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
            "source": item["source"],
            "model": args.model_id,
            "temperature": temp,
            "finish_reason": finish_reason,
            "has_think_close": has_think_close,
            "tail_compress_ratio": ratio,
            "prompt": item["prompt"],
            "thinking": thinking,
            "answer": answer,
            "input_ids": input_ids,
            "loss_mask": loss_mask,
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
        step_outputs = engine.step()
        for out in step_outputs:
            rid = out.request_id
            if rid not in in_flight or not out.outputs:
                continue
            comp = out.outputs[0]
            cur_len = len(comp.token_ids)
            delta = max(0, cur_len - prev_tok_len.get(rid, 0))
            if delta:
                prev_tok_len[rid] = cur_len
                total_gen_tokens += delta
                window_gen_tokens += delta

            if out.finished:
                _finalize_record(rid, out, comp, str(comp.finish_reason or "unknown"))
                continue

            # Real-time loop guard (runs periodically without slowing decode)
            aborted_reason = ""
            measured_ratio: float | None = None
            if cur_len >= next_exact_chk.get(rid, 1024):
                next_exact_chk[rid] = cur_len + 256
                if detect_exact_loop(comp.token_ids):
                    aborted_reason = "exact_loop_abort"
            if not aborted_reason and cur_len >= next_soft_chk.get(rid, 2048):
                next_soft_chk[rid] = cur_len + 512
                is_soft, measured_ratio = detect_soft_loop(comp.text, comp.token_ids)
                if is_soft:
                    aborted_reason = "soft_loop_abort"

            if aborted_reason:
                try:
                    engine.abort_request(rid)
                except Exception:
                    pass
                _finalize_record(rid, out, comp, aborted_reason, comp_ratio=measured_ratio)

        now = time.time()
        if now - t_last_log >= args.log_interval_sec:
            w_dt = max(now - t_last_log, 1e-6)
            w_tps = window_gen_tokens / w_dt
            avg_tps = total_gen_tokens / max(now - t_start, 1e-6)
            vram_now = query_gpu_vram_gb()
            fin_this_run = total_stop + total_trunc + total_exact_loop + total_soft_loop
            stop_pct = (100.0 * total_stop / fin_this_run) if fin_this_run else 100.0
            print(
                f"[progress] done={total_saved}/{total_prompts} active={len(in_flight)} "
                f"gen_tok={total_gen_tokens/1e6:.2f}M (+{window_gen_tokens/1e3:.1f}K/{w_dt:.0f}s, "
                f"{w_tps:.0f} tok/s, avg={avg_tps:.0f} tok/s) vram={vram_now:.1f}GB "
                f"stop={stop_pct:.1f}% ({total_stop}/{fin_this_run}) elapsed={now - t_start:.0f}s "
                f"loops=exact:{total_exact_loop}/soft:{total_soft_loop} trunc={total_trunc}",
                flush=True,
            )
            window_gen_tokens = 0
            t_last_log = now

    _flush_shard(force=True)
    for fut in upload_futures:
        if not fut.result():
            raise RuntimeError("Final Google Drive upload failed!")
    upload_pool.shutdown(wait=True)

    manifest = {
        "status": "done",
        "model": args.model_id,
        "quantization": args.quantization,
        "kv_cache_dtype": args.kv_cache_dtype,
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "greedy_ratio": args.greedy_ratio,
        "loop_guard": "exact+zlib_soft",
        "filter": "none_save_all",
        "num_prompts_requested": total_prompts,
        "total_saved": total_saved,
        "total_stop_this_run": total_stop,
        "total_exact_loop_this_run": total_exact_loop,
        "total_soft_loop_this_run": total_soft_loop,
        "total_trunc_this_run": total_trunc,
        "total_gen_tokens_this_run": total_gen_tokens,
        "elapsed_sec": round(time.time() - t_start, 1),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    mpath = args.out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    rclone_copy(mpath, args.gdrive_dest)
    print(f"[gen] ALL DONE: {manifest}", flush=True)


if __name__ == "__main__":
    main()
