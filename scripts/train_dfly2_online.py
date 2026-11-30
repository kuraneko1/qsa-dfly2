#!/usr/bin/env python3
"""Phase 3 Fully Optimized Online Distillation Trainer for Qwen3.8-27B QSA DFly2.

Key breakthroughs over offline train_dfly2.py:
1. Zero-disk online distillation: Frozen 27B Teacher (with flash-linear-attention + optional FP8)
   runs forward on-the-fly in VRAM and hands (K, V, top_blocks, h_last) straight to the 3-layer Drafter.
   Scales effortlessly to 50M - 200M+ tokens with 0 GB of SSD cache.
2. Background streaming & tokenization thread: Infinite packed multi-domain stream
   (Math <think> 28%, Code 27%, EN prose 23%, JA prose 22%, + optional --on-policy-jsonl)
   overlaps 100% with GPU compute.
3. Dense multi-anchor utilization: Extracts 256-512 anchors (1,280-2,560 draft tokens) per 8K sequence
   (4x-8x more gradient signal per Teacher forward than Phase 2b).
4. Static-shape KV gather (gather_block_kv_fixed) + torch.compile(drafter) -> compiles ONCE, zero
   dynamic-shape recompilations!
5. Memory-lean Fused LK + D-PACE (--loss-mode exact or topk) + fused AdamW + optional Blackwell FP8.
6. 100% compatible with strata-qsa27b (.safetensors), monitor_webui.py (metrics.jsonl), and HF mirror.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import queue
import random
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as st_load
from safetensors.torch import save_file as st_save

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from qsa_dfly2.fast_ops import (
    fast_chunked_lk_dpace_loss,
    gather_block_kv_fixed,
    maybe_enable_fp8_drafter,
    maybe_enable_fp8_teacher,
)
from qsa_dfly2.model import (
    DFly2Config,
    DFly2Drafter,
    ZeroCenteredRMSNorm,
    apply_partial_rope,
)

# Reuse proven helpers from train_dfly2.py
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from train_dfly2 import (
    append_metric,
    build_rope_cos_sin,
    compute_slot_acceptance_metrics,
    init_drafter_from_bundle,
    save_weights,
    write_manifest,
)


def _infinite_packed_stream(
    ds_name: str,
    config: str | None,
    mode: str,
    target_chars: int,
    seed: int,
) -> Iterator[str]:
    """Infinite looping packed stream from an ungated HuggingFace dataset."""
    from datasets import load_dataset

    epoch = 0
    while True:
        buf, buf_len = [], 0
        try:
            ds = (
                load_dataset(ds_name, config, split="train", streaming=True)
                if config
                else load_dataset(ds_name, split="train", streaming=True)
            )
            if epoch > 0:
                ds = ds.shuffle(seed=seed + epoch * 997, buffer_size=1024)
            for row in ds:
                txt = ""
                if mode == "math_chat" and "problem" in row and "solution" in row:
                    sol = row.get("solution") or ""
                    gens = row.get("generations")
                    if isinstance(gens, list) and gens and isinstance(gens[0], str) and len(gens[0]) > len(sol):
                        sol = gens[0]
                    if "<think>" in sol:
                        txt = f"<|im_start|>user\n{row['problem']}<|im_end|>\n<|im_start|>assistant\n{sol}<|im_end|>"
                    else:
                        txt = (
                            f"<|im_start|>user\n{row['problem']}<|im_end|>\n"
                            f"<|im_start|>assistant\n<think>\n{sol}\n</think>\n{row.get('answer', '')}<|im_end|>"
                        )
                elif mode == "code_chat" and "instruction" in row and "response" in row:
                    txt = (
                        f"<|im_start|>user\n{row['instruction']}<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>\n</think>\n\n{row['response']}<|im_end|>"
                    )
                elif "text" in row and isinstance(row["text"], str):
                    txt = row["text"]
                if len(txt) < 400:
                    continue
                buf.append(txt)
                buf_len += len(txt)
                if buf_len >= target_chars:
                    yield "\n\n".join(buf)
                    buf, buf_len = [], 0
        except Exception as e:
            print(f"[stream] warning on {ds_name} (epoch={epoch}): {e}", flush=True)
            time.sleep(2.0)
        epoch += 1


def _infinite_jsonl_stream(jsonl_path: Path, target_chars: int = 20000) -> Iterator[str]:
    """Infinite packed stream from local on-policy self-generated JSONL rollouts."""
    while True:
        buf, buf_len = [], 0
        with open(jsonl_path, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                txt = obj.get("text") or obj.get("content") or ""
                if len(txt) < 200:
                    continue
                buf.append(txt)
                buf_len += len(txt)
                if buf_len >= target_chars:
                    yield "\n\n".join(buf)
                    buf, buf_len = [], 0
        if buf:
            yield "\n\n".join(buf)


class AsyncTokenStream:
    """Background CPU thread that streams, packs, and tokenizes multi-domain sequences into a Queue."""

    def __init__(
        self,
        tokenizer,
        seq_len: int,
        seed: int = 2026,
        on_policy_jsonl: Path | None = None,
        on_policy_ratio: float = 0.25,
        queue_size: int = 16,
    ) -> None:
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.seed = seed
        self.on_policy_jsonl = on_policy_jsonl
        self.on_policy_ratio = on_policy_ratio
        self.q: "queue.Queue[torch.Tensor]" = queue.Queue(maxsize=queue_size)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self) -> None:
        rng = random.Random(self.seed)
        sources: list[tuple[str, float, Iterator[str]]] = [
            ("math", 0.28, _infinite_packed_stream("open-r1/OpenR1-Math-220k", "default", "math_chat", 26000, self.seed + 1)),
            ("code", 0.27, _infinite_packed_stream("ise-uiuc/Magicoder-Evol-Instruct-110K", None, "code_chat", 24000, self.seed + 2)),
            ("en", 0.23, _infinite_packed_stream("HuggingFaceFW/fineweb-edu", "sample-10BT", "raw", 26000, self.seed + 3)),
            ("ja_web", 0.11, _infinite_packed_stream("HuggingFaceFW/fineweb-2", "jpn_Jpan", "raw", 15000, self.seed + 4)),
            ("ja_wiki", 0.11, _infinite_packed_stream("wikimedia/wikipedia", "20231101.ja", "raw", 15000, self.seed + 5)),
        ]
        if self.on_policy_jsonl is not None and self.on_policy_jsonl.exists():
            scale = max(0.05, 1.0 - self.on_policy_ratio)
            sources = [(n, w * scale, it) for (n, w, it) in sources]
            sources.append(("on_policy", self.on_policy_ratio, _infinite_jsonl_stream(self.on_policy_jsonl, 22000)))

        weights = [w for _, w, _ in sources]
        iters = [it for _, _, it in sources]

        while not self.stop_event.is_set():
            idx = rng.choices(range(len(sources)), weights=weights, k=1)[0]
            try:
                txt = next(iters[idx])
            except Exception:
                continue
            ids = self.tokenizer.encode(txt, add_special_tokens=True)
            if len(ids) < max(512, self.seq_len // 2):
                continue
            t_ids = torch.tensor(ids[: self.seq_len], dtype=torch.long)
            while not self.stop_event.is_set():
                try:
                    self.q.put(t_ids, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next_seq(self) -> torch.Tensor:
        return self.q.get()

    def close(self) -> None:
        self.stop_event.set()


def train_online(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    stop_flag = out_dir / "STOP"
    if stop_flag.exists():
        stop_flag.unlink()

    if args.hf_repo:
        import train_dfly2 as _td
        _td._HF_REPO_ID = args.hf_repo
        _td._HF_PREFIX = args.hf_prefix or out_dir.name

    cfg = DFly2Config()
    t0 = time.time()

    # Check flash-linear-attention availability up front
    fla_ok = False
    try:
        import fla  # noqa: F401
        fla_ok = True
    except Exception:
        pass
    print(f"[online] device={device} dtype={dtype} fla={fla_ok} loss_mode={args.loss_mode} topk={args.topk}", flush=True)

    meta = {
        "mode": "online_phase3",
        "model_id": args.model_id,
        "seq_len": args.seq_len,
        "total_steps": args.steps,
        "seqs_per_step": args.seqs_per_step,
        "anchors_per_seq": args.anchors_per_seq,
        "anchor_batch": args.anchor_batch,
        "max_pos_offset": args.max_pos_offset,
        "loss_mode": args.loss_mode,
        "topk": args.topk,
        "fp8_teacher": args.fp8_teacher,
        "fp8_drafter": args.fp8_drafter,
        "compile": args.compile,
        "fla_enabled": fla_ok,
        "lr": args.lr,
        "warmup_steps": args.warmup_steps,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # 1. Load Frozen 27B Teacher
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    append_metric(metrics_path, {"phase": "load_teacher", "step": 0, "total_steps": args.steps, "elapsed_sec": 0.0}, None)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        dtype=dtype,
        device_map={"": 0} if device.type == "cuda" else None,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    lm = model.model.language_model

    # Extract paired layer weights & frozen embed/lm_head/norm BEFORE optional FP8 quantization of Teacher
    emb_w = lm.embed_tokens.weight.detach().to(device=device, dtype=dtype)
    head_w = model.lm_head.weight.detach().to(device=device, dtype=dtype)
    target_norm = ZeroCenteredRMSNorm(cfg.hidden_size, cfg.rms_norm_eps).to(device=device, dtype=dtype)
    target_norm.weight.data.copy_(lm.norm.weight.detach().to(device=device, dtype=dtype))
    target_norm.requires_grad_(False)

    paired_sd = {}
    for idx, il in enumerate(cfg.paired_layers):
        layer = lm.layers[il]
        paired_sd[idx] = {
            "input_layernorm.weight": layer.input_layernorm.weight.detach().cpu(),
            "post_attention_layernorm.weight": layer.post_attention_layernorm.weight.detach().cpu(),
            "self_attn.q_proj.weight": layer.self_attn.q_proj.weight.detach().cpu(),
            "self_attn.k_proj.weight": layer.self_attn.k_proj.weight.detach().cpu(),
            "self_attn.v_proj.weight": layer.self_attn.v_proj.weight.detach().cpu(),
            "self_attn.o_proj.weight": layer.self_attn.o_proj.weight.detach().cpu(),
            "self_attn.q_norm.weight": layer.self_attn.q_norm.weight.detach().cpu(),
            "self_attn.k_norm.weight": layer.self_attn.k_norm.weight.detach().cpu(),
            "mlp.gate_proj.weight": layer.mlp.gate_proj.weight.detach().cpu(),
            "mlp.up_proj.weight": layer.mlp.up_proj.weight.detach().cpu(),
            "mlp.down_proj.weight": layer.mlp.down_proj.weight.detach().cpu(),
        }
    mtp_fusion = None
    mtp_mod = getattr(model, "mtp", None) or getattr(lm, "mtp", None)
    if mtp_mod is not None and hasattr(mtp_mod, "fc"):
        mtp_fusion = {
            "pre_fc_norm_emb": mtp_mod.pre_fc_norm_embedding.weight.detach().cpu(),
            "pre_fc_norm_hid": mtp_mod.pre_fc_norm_hidden.weight.detach().cpu(),
            "fc": mtp_mod.fc.weight.detach().cpu(),
        }
    bundle = {"paired_layers_sd": paired_sd, "mtp_fusion": mtp_fusion}

    if args.fp8_teacher and device.type == "cuda":
        ok = maybe_enable_fp8_teacher(lm)
        print(f"[online] FP8 Teacher enabled: {ok} (vram={torch.cuda.memory_allocated()/(1024**3):.1f}GB)", flush=True)

    # 2. Initialize 3-layer Drafter (with optional Warm Start & FP8 & static-shape torch.compile)
    raw_drafter = DFly2Drafter(cfg).to(device=device, dtype=dtype)
    init_drafter_from_bundle(raw_drafter, bundle)
    del bundle, paired_sd

    if args.init_weights is not None and args.init_weights.exists():
        raw_drafter.load_state_dict(st_load(str(args.init_weights), device=str(device)), strict=True)
        print(f"[online] Warm-started drafter from {args.init_weights}", flush=True)

    if args.fp8_drafter and device.type == "cuda":
        ok = maybe_enable_fp8_drafter(raw_drafter)
        print(f"[online] FP8 Drafter enabled: {ok}", flush=True)

    drafter = torch.compile(raw_drafter) if (args.compile and device.type == "cuda") else raw_drafter
    if args.compile and device.type == "cuda":
        print("[online] Enabled static-shape torch.compile(drafter)", flush=True)

    opt = torch.optim.AdamW(raw_drafter.parameters(), lr=args.lr, weight_decay=0.01, fused=(device.type == "cuda"))

    start_step = 0
    best_tau = -1.0
    if args.resume is not None and args.resume.exists():
        state = torch.load(args.resume, map_location=device)
        raw_drafter.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start_step = int(state.get("step", 0))
        best_tau = float(state.get("best_tau", -1.0))
        print(f"[online] Resumed from {args.resume} at step {start_step} (best_tau={best_tau:.3f})", flush=True)

    # 3. Register GPU-resident hooks on Teacher QSA layers (ZERO CPU copy!)
    captured_top: dict[int, torch.Tensor] = {}
    captured_k: dict[int, torch.Tensor] = {}
    captured_v: dict[int, torch.Tensor] = {}
    captured_last_h: list[torch.Tensor] = []

    def make_qsa_pre_hook(layer_idx: int):
        def _hook(module, hook_args, hook_kwargs):
            hidden_states = hook_args[0] if hook_args else hook_kwargs["hidden_states"]
            pos_emb = hook_args[1] if len(hook_args) > 1 else hook_kwargs["position_embeddings"]
            cos, sin = pos_emb
            b, l, _ = hidden_states.shape
            k = module.k_norm(module.k_proj(hidden_states).view(b, l, -1, module.head_dim)).transpose(1, 2)
            v = module.v_proj(hidden_states).view(b, l, -1, module.head_dim).transpose(1, 2)
            rope_d = min(cfg.rope_dim, cos.shape[-1])
            k = apply_partial_rope(k, cos[:, None, :, :rope_d].to(k.dtype), sin[:, None, :, :rope_d].to(k.dtype), rope_d)
            captured_k[layer_idx] = k[0].detach().to(dtype)
            captured_v[layer_idx] = v[0].detach().to(dtype)

            indexer = module._qsa_indexer
            scores, _ = indexer(hidden_states.float(), cos[0].float(), sin[0].float())
            nb = scores.shape[-1]
            kb = min(nb, args.top_k_blocks)
            if kb > 0:
                captured_top[layer_idx] = scores.topk(kb, dim=-1).indices[0].to(torch.int32)
            else:
                captured_top[layer_idx] = torch.zeros(l, 1, dtype=torch.int32, device=hidden_states.device)

        return _hook

    def last_layer_hook(module, hook_args, output):
        h = output[0] if isinstance(output, tuple) else output
        captured_last_h.append(h[0].detach().to(dtype))

    for il in cfg.paired_layers:
        lm.layers[il].self_attn.register_forward_pre_hook(make_qsa_pre_hook(il), with_kwargs=True)
    lm.layers[-1].register_forward_hook(last_layer_hook)

    @torch.no_grad()
    def run_teacher_on_gpu(seq_ids_cpu: torch.Tensor) -> dict:
        input_ids = seq_ids_cpu.to(device, non_blocking=True)
        captured_top.clear()
        captured_k.clear()
        captured_v.clear()
        captured_last_h.clear()
        _ = model(input_ids=input_ids.unsqueeze(0), use_cache=False, logits_to_keep=1)
        return {
            "input_ids": input_ids,
            "last_hidden": captured_last_h[0],
            "ks": [captured_k[il] for il in cfg.paired_layers],
            "vs": [captured_v[il] for il in cfg.paired_layers],
            "tops": [captured_top[il] for il in cfg.paired_layers],
        }

    # 4. Start Background Async Token Stream & Build Fixed In-Memory Val Set
    stream = AsyncTokenStream(
        tokenizer=tokenizer,
        seq_len=args.seq_len,
        seed=args.seed,
        on_policy_jsonl=args.on_policy_jsonl,
        on_policy_ratio=args.on_policy_ratio,
        queue_size=16,
    )

    val_cache: list[dict] = []
    print(f"[online] Caching {args.val_samples} fixed validation sequences in pinned CPU RAM...", flush=True)
    for vi in range(args.val_samples):
        seq_cpu = stream.next_seq()
        sample_gpu = run_teacher_on_gpu(seq_cpu)
        val_cache.append(
            {
                "input_ids": sample_gpu["input_ids"].cpu().pin_memory(),
                "last_hidden": sample_gpu["last_hidden"].cpu().pin_memory(),
                "ks": [k.cpu().pin_memory() for k in sample_gpu["ks"]],
                "vs": [v.cpu().pin_memory() for v in sample_gpu["vs"]],
                "tops": [t.cpu().pin_memory() for t in sample_gpu["tops"]],
            }
        )
        del sample_gpu
    torch.cuda.empty_cache()
    print(f"[online] Val set ready ({len(val_cache)} seqs). Starting online training for {args.steps} steps!", flush=True)

    def forward_anchors(sample: dict, anchors: torch.Tensor, is_eval: bool = False):
        input_ids = sample["input_ids"]
        last_hidden = sample["last_hidden"]
        ks, vs, tops = sample["ks"], sample["vs"], sample["tops"]
        seq_len = input_ids.shape[0]

        anchor_emb = F.embedding(input_ids[anchors], emb_w)
        h_prev = last_hidden[anchors - 1]

        pos_delta = 0
        if (not is_eval) and args.max_pos_offset > seq_len and (torch.rand(1).item() < 0.5):
            pos_delta = int(torch.randint(0, args.max_pos_offset - seq_len, (1,)).item())
        if pos_delta > 0:
            d_pos = torch.tensor([[pos_delta]], device=device, dtype=torch.long)
            cos_d, sin_d = build_rope_cos_sin(d_pos, cfg.rope_dim)
            cos_d = cos_d.unsqueeze(1).to(dtype)
            sin_d = sin_d.unsqueeze(1).to(dtype)

        ctx_ks, ctx_vs, ctx_masks = [], [], []
        for i in range(cfg.num_layers):
            ck, cv, cm = gather_block_kv_fixed(
                ks[i], vs[i], tops[i][anchors - 1], anchors=anchors, max_top_k_blocks=args.top_k_blocks, block_size=4
            )
            if pos_delta > 0:
                ck = apply_partial_rope(ck, cos_d, sin_d, cfg.rope_dim)
            ctx_ks.append(ck)
            ctx_vs.append(cv)
            ctx_masks.append(cm)

        blk_pos = anchors.unsqueeze(1) + pos_delta + torch.arange(0, 1 + cfg.gamma, device=device).unsqueeze(0)
        cos_blk, sin_blk = build_rope_cos_sin(blk_pos, cfg.rope_dim)
        cos_blk = cos_blk.unsqueeze(1).to(dtype)
        sin_blk = sin_blk.unsqueeze(1).to(dtype)

        h_blk = drafter.forward_block(anchor_emb, h_prev, ctx_ks, ctx_vs, cos_blk, sin_blk, ctx_masks)

        prev_pos = anchors.unsqueeze(1) + torch.arange(0, cfg.gamma, device=device).unsqueeze(0)
        prev_embs = F.embedding(input_ids[prev_pos], emb_w)
        if raw_drafter.correction is not None:
            draft_h = drafter.correction.forward_parallel(
                h_blk, prev_embs, cos_blk, sin_blk, ctx_k=ctx_ks[-1], ctx_v=ctx_vs[-1], ctx_valid_mask=ctx_masks[-1]
            )
        else:
            draft_h = h_blk[:, 1:]

        teacher_h = last_hidden[prev_pos]
        target_ids = input_ids[prev_pos + 1]
        return draft_h, teacher_h, target_ids

    n_chunks_per_seq = max(1, args.anchors_per_seq // args.anchor_batch)
    total_micro = args.seqs_per_step * n_chunks_per_seq
    total_teacher_tokens = 0
    total_draft_tokens = 0
    last_step = start_step
    last_loss = float("nan")
    last_tau, last_slots = 1.0, [0.0] * cfg.gamma

    try:
        for step in range(start_step + 1, args.steps + 1):
            if stop_flag.exists():
                print(f"[STOP] Graceful stop requested before step {step}.", flush=True)
                break
            last_step = step
            st = time.time()

            if args.warmup_steps > 0 and step <= args.warmup_steps:
                cur_lr = args.lr * (step / max(1, args.warmup_steps))
            else:
                progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
                cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            drafter.train()
            opt.zero_grad(set_to_none=True)
            accum_loss = 0.0
            step_teacher_toks = 0
            t_teacher_sum = 0.0
            t_draft_sum = 0.0
            last_dh, last_th = None, None

            for _ in range(args.seqs_per_step):
                seq_cpu = stream.next_seq()
                step_teacher_toks += int(seq_cpu.shape[0])
                _tt0 = time.time()
                sample_gpu = run_teacher_on_gpu(seq_cpu)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_teacher_sum += time.time() - _tt0
                _td0 = time.time()
                seq_len = int(sample_gpu["input_ids"].shape[0])
                lo = min(64, max(8, seq_len // 8))
                hi = seq_len - cfg.gamma - 2

                for c_idx in range(n_chunks_per_seq):
                    anchors = torch.randint(lo, hi, (args.anchor_batch,), device=device)
                    draft_h, teacher_h, target_ids = forward_anchors(sample_gpu, anchors, is_eval=False)
                    loss = fast_chunked_lk_dpace_loss(
                        draft_h,
                        teacher_h,
                        head_w,
                        target_norm=target_norm,
                        target_ids=target_ids,
                        chunk_blocks=args.chunk_blocks,
                        dpace_alpha=0.5,
                        loss_mode=args.loss_mode,
                        topk=args.topk,
                    ) / total_micro
                    loss.backward()
                    accum_loss += loss.item()
                    if c_idx == n_chunks_per_seq - 1:
                        last_dh, last_th = draft_h.detach(), teacher_h
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_draft_sum += time.time() - _td0
                del sample_gpu

            torch.nn.utils.clip_grad_norm_(raw_drafter.parameters(), 1.0)
            opt.step()

            total_teacher_tokens += step_teacher_toks
            step_draft_toks = total_micro * args.anchor_batch * cfg.gamma
            total_draft_tokens += step_draft_toks
            last_loss = accum_loss

            is_tau_step = (step == 1 or step % 5 == 0 or step == args.steps)
            if is_tau_step and last_dh is not None:
                # Heavy 248K lm_head acceptance metric every 5 steps; loss/tok_s logged EVERY step!
                last_tau, last_slots = compute_slot_acceptance_metrics(last_dh[:64], last_th[:64], head_w, target_norm)
            dt = max(time.time() - st, 1e-6)
            vram_gb = torch.cuda.memory_allocated() / (1024**3) if device.type == "cuda" else 0.0

            rec = {
                "phase": "train",
                "step": step,
                "total_steps": args.steps,
                "loss": round(last_loss, 5),
                "mean_tau": round(last_tau, 4),
                "slot_acc": last_slots,
                "lr": round(cur_lr, 7),
                "tok_per_sec": round(step_draft_toks / dt, 1),
                "teacher_tok_per_sec": round(step_teacher_toks / dt, 1),
                "total_teacher_m_tok": round(total_teacher_tokens / 1e6, 3),
                "vram_gb": round(vram_gb, 2),
                "elapsed_sec": round(time.time() - t0, 2),
            }
            append_metric(metrics_path, rec, None)
            print(
                f"[step {step:05d}/{args.steps}] loss={rec['loss']:.4f} tau={rec['mean_tau']:.3f} "
                f"slots={rec['slot_acc']} draft_tok/s={rec['tok_per_sec']:.0f} "
                f"teacher_tok/s={rec['teacher_tok_per_sec']:.0f} (t_T={t_teacher_sum:.2f}s t_D={t_draft_sum:.2f}s) seen={rec['total_teacher_m_tok']:.2f}M "
                f"vram={vram_gb:.1f}GB",
                flush=True,
            )

            if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps):
                drafter.eval()
                val_taus = []
                with torch.no_grad():
                    for vs_cpu in val_cache:
                        vs_gpu = {
                            "input_ids": vs_cpu["input_ids"].to(device, non_blocking=True),
                            "last_hidden": vs_cpu["last_hidden"].to(device=device, dtype=dtype, non_blocking=True),
                            "ks": [k.to(device=device, dtype=dtype, non_blocking=True) for k in vs_cpu["ks"]],
                            "vs": [v.to(device=device, dtype=dtype, non_blocking=True) for v in vs_cpu["vs"]],
                            "tops": [t.to(device, non_blocking=True) for t in vs_cpu["tops"]],
                        }
                        sl = int(vs_gpu["input_ids"].shape[0])
                        lo_v = min(64, max(8, sl // 8))
                        hi_v = sl - cfg.gamma - 2
                        v_anchors = torch.linspace(lo_v, hi_v, steps=args.anchor_batch, device=device).long()
                        dh_v, th_v, _ = forward_anchors(vs_gpu, v_anchors, is_eval=True)
                        vt, vslots = compute_slot_acceptance_metrics(dh_v[:64], th_v[:64], head_w, target_norm)
                        val_taus.append(vt)
                        del vs_gpu
                val_tau = sum(val_taus) / max(1, len(val_taus))
                append_metric(
                    metrics_path,
                    {
                        "phase": "eval",
                        "step": step,
                        "total_steps": args.steps,
                        "mean_tau": round(val_tau, 4),
                        "slot_acc": vslots,
                        "total_teacher_m_tok": round(total_teacher_tokens / 1e6, 3),
                        "elapsed_sec": round(time.time() - t0, 2),
                    },
                    None,
                )
                print(f"[eval {step:05d}] val_tau={val_tau:.4f} (best={best_tau:.4f})", flush=True)
                if val_tau > best_tau:
                    best_tau = val_tau
                    best_path = save_weights(raw_drafter.state_dict(), out_dir / "best.safetensors")
                    write_manifest(
                        out_dir,
                        cfg,
                        {
                            "last_step": step,
                            "last_loss": last_loss,
                            "best_tau": best_tau,
                            "total_teacher_tokens": total_teacher_tokens,
                            "total_draft_tokens": total_draft_tokens,
                        },
                        None,
                    )
                    # Mirror ONLY best.safetensors + manifest.json to HF private repo
                    from train_dfly2 import mirror_file
                    mirror_file(best_path, None)

            if args.save_every > 0 and step % args.save_every == 0:
                torch.save(
                    {"model": raw_drafter.state_dict(), "optimizer": opt.state_dict(), "step": step, "best_tau": best_tau},
                    ckpt_dir / "resume_state.pt",
                )
    finally:
        stream.close()
        save_weights(raw_drafter.state_dict(), out_dir / "final.safetensors")
        write_manifest(
            out_dir,
            cfg,
            {
                "last_step": last_step,
                "last_loss": last_loss,
                "best_tau": best_tau,
                "total_teacher_tokens": total_teacher_tokens,
                "total_draft_tokens": total_draft_tokens,
            },
            None,
        )
        append_metric(
            metrics_path,
            {"phase": "done", "step": last_step, "total_steps": args.steps, "best_tau": round(best_tau, 4), "elapsed_sec": round(time.time() - t0, 2)},
            None,
        )
        print(f"[online] DONE at step {last_step} (best_tau={best_tau:.4f}, seen={total_teacher_tokens/1e6:.2f}M tok)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 3 Online Distillation Trainer for Qwen3.8-27B QSA DFly2")
    p.add_argument("--model-id", type=str, default="higa2515/Qwen3.8-27B-QSA-BF16")
    p.add_argument("--out-dir", type=Path, default=Path("runs/dfly2-p3"))
    p.add_argument("--init-weights", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--hf-repo", type=str, default=None)
    p.add_argument("--hf-prefix", type=str, default="")
    p.add_argument("--on-policy-jsonl", type=Path, default=None, help="Optional JSONL of Qwen3.8-27B self-generated rollouts")
    p.add_argument("--on-policy-ratio", type=float, default=0.25)
    p.add_argument("--seq-len", type=int, default=8192)
    p.add_argument("--top-k-blocks", type=int, default=512)
    p.add_argument("--max-pos-offset", type=int, default=262144)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seqs-per-step", type=int, default=2, help="Number of 8K sequences forwarded through Teacher per optimizer step")
    p.add_argument("--anchors-per-seq", type=int, default=512, help="Total anchors trained per 8K sequence (dense utilization)")
    p.add_argument("--anchor-batch", type=int, default=128, help="Static anchor batch size per micro-step (keeps torch.compile static)")
    p.add_argument("--chunk-blocks", type=int, default=64)
    p.add_argument("--loss-mode", choices=["exact", "topk"], default="topk")
    p.add_argument("--topk", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--val-samples", type=int, default=16)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--fp8-teacher", action="store_true")
    p.add_argument("--fp8-drafter", action="store_true")
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()
    train_online(args)


if __name__ == "__main__":
    main()
