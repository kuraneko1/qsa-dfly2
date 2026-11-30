#!/usr/bin/env python3
"""Generate On-Policy Japanese <think> corpus from official Qwen/Qwen3.8-27B via vLLM FP8 on Colab G4.

Outputs pre-tokenized + text shards (same input_ids + loss_mask contract as DaoCloud/Qwen3.8-27B-Drafter-SFT)
so the corpus can be directly reused across:
  1. QSA v2 Indexer retraining
  2. DFly2 Phase 5 online training
  3. Hybrid SpecZip offline cache generation

Each shard is uploaded to Google Drive immediately upon completion (full resume support).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import time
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
                # Require at least some Japanese characters (Hiragana/Katakana/Kanji)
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


def rclone_copy(src: Path, gdrive_dest: str) -> bool:
    if not gdrive_dest:
        return True
    r = subprocess.run(
        ["rclone", "copyto", "--drive-chunk-size=128M", str(src), f"{gdrive_dest}/{src.name}"],
        capture_output=True, text=True,
    )
    if r.returncode == 0:
        print(f"[gdrive] uploaded {src.name} -> {gdrive_dest}/{src.name}", flush=True)
        return True
    print(f"[gdrive] ERROR uploading {src.name}: {r.stderr.strip()[:300]}", flush=True)
    return False


def list_remote_shards(gdrive_dest: str) -> set[str]:
    if not gdrive_dest:
        return set()
    r = subprocess.run(["rclone", "lsf", gdrive_dest], capture_output=True, text=True)
    if r.returncode != 0:
        return set()
    return {line.strip() for line in r.stdout.splitlines() if line.strip()}


def main() -> None:
    p = argparse.ArgumentParser(description="Generate Qwen3.8-27B Japanese <think> On-policy corpus via vLLM FP8")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3.8-27B")
    p.add_argument("--out-dir", type=Path, default=Path("/content/ja_think_out"))
    p.add_argument("--gdrive-dest", type=str, default="gdrive:qsa-dfly2-archive/ja-think-qwen38-27b")
    p.add_argument("--num-prompts", type=int, default=10000)
    p.add_argument("--shard-size", type=int, default=500)
    p.add_argument("--max-tokens", type=int, default=3072)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--greedy-ratio", type=float, default=0.30, help="Fraction generated with temperature=0.0 (matches greedy serving)")
    p.add_argument("--quantization", type=str, default="fp8", choices=["fp8", "none"])
    p.add_argument("--gpu-mem-util", type=float, default=0.90)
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

    remote_files = list_remote_shards(args.gdrive_dest)
    n_shards = (len(pool) + args.shard_size - 1) // args.shard_size
    print(f"[gen] model={args.model_id} quant={args.quantization} prompts={len(pool)} shards={n_shards} existing_remote={len(remote_files)}", flush=True)

    # 2. Initialize vLLM Engine + Tokenizer
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    llm_kwargs = dict(
        model=args.model_id,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_chunked_prefill=True,
        max_num_seqs=128,
    )
    if args.quantization == "fp8":
        llm_kwargs["quantization"] = "fp8"

    t_load = time.time()
    llm = LLM(**llm_kwargs)
    print(f"[vllm] loaded {args.model_id} in {time.time() - t_load:.1f}s", flush=True)

    sp_sample = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_tokens=args.max_tokens,
        stop_token_ids=[tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None,
    )
    sp_greedy = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        stop_token_ids=[tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None,
    )

    total_rows = 0
    total_gen_tokens = 0
    t_start = time.time()

    for si in range(n_shards):
        shard_name = f"shard_{si:04d}.jsonl"
        shard_path = args.out_dir / shard_name
        if shard_name in remote_files:
            print(f"[shard {si:04d}/{n_shards}] already on Google Drive, skipping.", flush=True)
            continue

        batch_items = pool[si * args.shard_size : (si + 1) * args.shard_size]
        formatted_prompts: list[str] = []
        sampling_list: list[SamplingParams] = []
        rng_s = random.Random(args.seed + si * 131)

        for item in batch_items:
            msgs = [{"role": "user", "content": item["prompt"]}]
            try:
                p_str = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
                )
            except TypeError:
                p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            formatted_prompts.append(p_str)
            is_greedy = rng_s.random() < args.greedy_ratio
            sampling_list.append(sp_greedy if is_greedy else sp_sample)

        t0 = time.time()
        outputs = llm.generate(formatted_prompts, sampling_list, use_tqdm=False)
        dt = max(time.time() - t0, 1e-6)

        shard_gen_toks = 0
        kept = 0
        with shard_path.open("w", encoding="utf-8") as f:
            for item, p_str, out, sp in zip(batch_items, formatted_prompts, outputs, sampling_list):
                if not out.outputs:
                    continue
                comp = out.outputs[0]
                # Keep only complete generations that finished cleanly (not truncated at max_tokens)
                if comp.finish_reason != "stop":
                    continue
                prompt_ids = list(out.prompt_token_ids)
                comp_ids = list(comp.token_ids)
                if len(comp_ids) < 32:
                    continue
                input_ids = prompt_ids + comp_ids
                loss_mask = [False] * len(prompt_ids) + [True] * len(comp_ids)
                text = comp.text
                thinking, answer = "", text
                if "</think>" in text:
                    parts = text.split("</think>", 1)
                    thinking = parts[0].replace("<think>", "").strip()
                    answer = parts[1].strip()
                rec = {
                    "id": item["id"],
                    "source": item["source"],
                    "model": args.model_id,
                    "temperature": sp.temperature,
                    "prompt": item["prompt"],
                    "thinking": thinking,
                    "answer": answer,
                    "input_ids": input_ids,
                    "loss_mask": loss_mask,
                    "n_prompt_tokens": len(prompt_ids),
                    "n_comp_tokens": len(comp_ids),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                shard_gen_toks += len(comp_ids)
                kept += 1

        total_rows += kept
        total_gen_tokens += shard_gen_toks
        tps = shard_gen_toks / dt
        print(
            f"[shard {si:04d}/{n_shards}] kept={kept}/{len(batch_items)} "
            f"gen_tok={shard_gen_toks/1e3:.1f}K in {dt:.1f}s ({tps:.0f} tok/s) "
            f"| total={total_rows} rows, {total_gen_tokens/1e6:.2f}M gen tok",
            flush=True,
        )
        ok = rclone_copy(shard_path, args.gdrive_dest)
        if not ok:
            raise RuntimeError(f"Failed to upload {shard_name} to {args.gdrive_dest}")
        # Free local Colab SSD after verified Drive upload
        shard_path.unlink(missing_ok=True)

    manifest = {
        "status": "done",
        "model": args.model_id,
        "quantization": args.quantization,
        "num_prompts_requested": len(pool),
        "n_shards": n_shards,
        "total_rows_this_run": total_rows,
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
