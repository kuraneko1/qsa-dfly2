"""Phase 1/2: Single-GPU BF16 Full-Model Chunked DFly2 Trainer for Qwen3.8-27B QSA.

Two-stage execution fits BF16 27B target + 1B DFly2 drafter cleanly on a single 80GB GPU
(Colab A100-80GB / H100-80GB) with zero quantization compromise:
  Stage A (extract): Load frozen BF16 27B QSA -> dump paired-layer (K, V, top_blocks)
                     + last_hidden + init_bundle.pt to local SSD -> free 27B.
  Stage B (train):   Initialize DFly2Drafter from init_bundle.pt -> train with
                     Chunked LK + D-PACE (alpha=0.5) -> emit real-time metrics.jsonl.

Local end-to-end verification (no 27B download, runs in seconds on CPU/GPU):
  PYTHONPATH=src python scripts/train_dfly2.py --synthetic-e2e --out-dir /tmp/dfly2-e2e
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from qsa_dfly2.model import (
    DFly2Config,
    DFly2Drafter,
    ZeroCenteredRMSNorm,
    chunked_lk_dpace_loss,
)


def append_metric(metrics_path: Path, record: dict[str, Any]) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def build_rope_cos_sin(
    positions: torch.Tensor, rope_dim: int, rope_theta: float = 10_000_000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute partial RoPE cos/sin for arbitrary positions [..., L]."""
    half = rope_dim // 2
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, half, device=positions.device, dtype=torch.float32) / half)
    )
    freqs = positions.float().unsqueeze(-1) * inv_freq  # [..., L, half]
    emb = torch.cat((freqs, freqs), dim=-1)             # [..., L, rope_dim]
    return emb.cos(), emb.sin()


@torch.no_grad()
def compute_slot_acceptance_metrics(
    draft_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_norm: nn.Module | None,
) -> tuple[float, list[float]]:
    """Compute greedy/distribution overlap acceptance per slot and mean accepted length tau."""
    dh = target_norm(draft_hidden) if target_norm is not None else draft_hidden
    th = target_norm(teacher_hidden) if target_norm is not None else teacher_hidden
    d_logits = F.linear(dh.to(lm_head_weight.dtype), lm_head_weight).float()
    t_logits = F.linear(th.to(lm_head_weight.dtype), lm_head_weight).float()

    p = F.softmax(t_logits, dim=-1)
    q = F.softmax(d_logits, dim=-1)
    # Per-slot expected acceptance probability: sum_v min(p_v, q_v)
    acc = torch.minimum(p, q).sum(dim=-1)  # [N_blocks, gamma]
    slot_means = acc.mean(dim=0).tolist()
    # Expected accepted length including bonus token: 1 + sum_k prod_{i<=k} acc_i
    surv = torch.cumprod(acc, dim=-1)
    mean_tau = (1.0 + surv.sum(dim=-1)).mean().item()
    return mean_tau, [round(x, 4) for x in slot_means]


def gather_block_kv(
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    top_blocks: torch.Tensor,
    block_size: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather target GQA K/V tokens for selected top_blocks.

    Args:
        k_seq, v_seq: [n_kv, T, head_dim]
        top_blocks: [N_anchors, K_blk] int32 block indices (-1 for padding)
    Returns:
        ctx_k, ctx_v: [N_anchors, n_kv, M, head_dim] where M = K_blk * block_size
        valid_mask: [N_anchors, 1, 1, M] bool
    """
    n_kv, seq_len, head_dim = k_seq.shape
    n_anc, k_blk = top_blocks.shape
    offsets = torch.arange(block_size, device=top_blocks.device, dtype=torch.long)
    tok_idx = top_blocks.long().unsqueeze(-1) * block_size + offsets  # [N_anc, K_blk, r]
    tok_idx = tok_idx.reshape(n_anc, k_blk * block_size)
    valid = (tok_idx >= 0) & (tok_idx < seq_len)
    safe_idx = tok_idx.clamp(0, seq_len - 1)  # [N_anc, M]

    flat_idx = safe_idx.reshape(-1)
    ctx_k = k_seq[:, flat_idx, :].view(n_kv, n_anc, -1, head_dim).permute(1, 0, 2, 3).contiguous()
    ctx_v = v_seq[:, flat_idx, :].view(n_kv, n_anc, -1, head_dim).permute(1, 0, 2, 3).contiguous()
    return ctx_k, ctx_v, valid[:, None, None, :]


def run_synthetic_e2e(out_dir: Path, steps: int = 25, device: torch.device = torch.device("cpu")) -> None:
    """End-to-end sanity check of Stage A (dump) -> Stage B (train + metrics.jsonl)."""
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    cfg = DFly2Config(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rope_dim=8,
        paired_layers=(3, 7, 11),
        gamma=5,
    )
    vocab_size = 128
    seq_len = 96
    top_k_blk = 8

    torch.manual_seed(42)
    embed_w = torch.randn(vocab_size, cfg.hidden_size) * 0.05
    lm_head_w = torch.randn(vocab_size, cfg.hidden_size) * 0.05
    final_norm_w = torch.zeros(cfg.hidden_size)

    # Stage A: dump synthetic target features to SSD
    t0 = time.time()
    append_metric(metrics_path, {"phase": "extract_start", "step": 0, "total_steps": steps, "elapsed_sec": 0.0})
    for s_idx in range(4):
        input_ids = torch.randint(0, vocab_size, (seq_len,))
        # Make teacher hidden smoothly correlated with next-token embeddings so drafter can learn fast
        emb_seq = F.embedding(input_ids, embed_w)
        last_hidden = torch.roll(emb_seq, shifts=-1, dims=0) * 8.0
        ks = [torch.randn(cfg.num_key_value_heads, seq_len, cfg.head_dim) for _ in cfg.paired_layers]
        vs = [torch.randn(cfg.num_key_value_heads, seq_len, cfg.head_dim) for _ in cfg.paired_layers]
        n_blk = seq_len // 4
        tops = [
            torch.randint(0, max(1, n_blk - 1), (seq_len, min(top_k_blk, n_blk)), dtype=torch.int32)
            for _ in cfg.paired_layers
        ]
        torch.save(
            {"input_ids": input_ids, "last_hidden": last_hidden, "ks": ks, "vs": vs, "tops": tops},
            cache_dir / f"sample_{s_idx:04d}.pt",
        )
    torch.save(
        {"embed_weight": embed_w, "lm_head_weight": lm_head_w, "final_norm_weight": final_norm_w},
        cache_dir / "init_bundle.pt",
    )
    append_metric(
        metrics_path,
        {"phase": "extract_done", "step": 0, "total_steps": steps, "samples": 4, "elapsed_sec": round(time.time() - t0, 2)},
    )

    # Stage B: train DFly2Drafter from dumped SSD cache
    bundle = torch.load(cache_dir / "init_bundle.pt", map_location=device)
    emb_w = bundle["embed_weight"].to(device)
    head_w = bundle["lm_head_weight"].to(device)
    target_norm = ZeroCenteredRMSNorm(cfg.hidden_size, cfg.rms_norm_eps).to(device)
    target_norm.weight.data.copy_(bundle["final_norm_weight"].to(device))
    target_norm.requires_grad_(False)

    drafter = DFly2Drafter(cfg).to(device)
    if drafter.correction is not None:
        drafter.correction.init_from_paired_attention(drafter.layers[-1].self_attn)
    opt = torch.optim.AdamW(drafter.parameters(), lr=3e-3, weight_decay=0.01)

    sample_files = sorted(cache_dir.glob("sample_*.pt"))
    n_anchors = 12

    for step in range(1, steps + 1):
        st = time.time()
        sample = torch.load(sample_files[(step - 1) % len(sample_files)], map_location=device)
        input_ids = sample["input_ids"]
        last_hidden = sample["last_hidden"]
        ks, vs, tops = sample["ks"], sample["vs"], sample["tops"]

        # Sample anchors A in [16, seq_len - gamma - 2]
        anchors = torch.randint(16, seq_len - cfg.gamma - 2, (n_anchors,), device=device)
        anchor_emb = F.embedding(input_ids[anchors], emb_w)
        h_prev = last_hidden[anchors - 1]  # row A-1 produced anchor at row A

        ctx_ks, ctx_vs, ctx_masks = [], [], []
        for i in range(cfg.num_layers):
            ck, cv, cm = gather_block_kv(ks[i], vs[i], tops[i][anchors - 1], block_size=4)
            ctx_ks.append(ck)
            ctx_vs.append(cv)
            ctx_masks.append(cm)

        blk_pos = anchors.unsqueeze(1) + torch.arange(0, 1 + cfg.gamma, device=device).unsqueeze(0)
        cos_blk, sin_blk = build_rope_cos_sin(blk_pos, cfg.rope_dim)
        cos_blk, sin_blk = cos_blk.unsqueeze(1), sin_blk.unsqueeze(1)

        h_blk = drafter.forward_block(anchor_emb, h_prev, ctx_ks, ctx_vs, cos_blk, sin_blk, ctx_masks)

        # Draft slot k (1..gamma) predicts token at row A+k (standing in for target row A+k-1)
        prev_pos = anchors.unsqueeze(1) + torch.arange(0, cfg.gamma, device=device).unsqueeze(0)
        prev_embs = F.embedding(input_ids[prev_pos], emb_w)
        if drafter.correction is not None:
            draft_h = drafter.correction.forward_parallel(
                h_blk, prev_embs, cos_blk, sin_blk, ctx_k=ctx_ks[-1], ctx_v=ctx_vs[-1], ctx_valid_mask=ctx_masks[-1]
            )
        else:
            draft_h = h_blk[:, 1:]

        teacher_pos = anchors.unsqueeze(1) + torch.arange(0, cfg.gamma, device=device).unsqueeze(0)
        teacher_h = last_hidden[teacher_pos]
        target_ids = input_ids[teacher_pos + 1]

        opt.zero_grad(set_to_none=True)
        loss = chunked_lk_dpace_loss(
            draft_h, teacher_h, head_w, target_norm=target_norm, target_ids=target_ids, chunk_blocks=4, dpace_alpha=0.5
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
        opt.step()

        mean_tau, slot_acc = compute_slot_acceptance_metrics(draft_h.detach(), teacher_h, head_w, target_norm)
        dt = max(time.time() - st, 1e-6)
        vram_gb = torch.cuda.memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
        rec = {
            "phase": "train",
            "step": step,
            "total_steps": steps,
            "loss": round(loss.item(), 5),
            "mean_tau": round(mean_tau, 4),
            "slot_acc": slot_acc,
            "lr": opt.param_groups[0]["lr"],
            "tok_per_sec": round((n_anchors * cfg.gamma) / dt, 1),
            "vram_gb": round(vram_gb, 2),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        append_metric(metrics_path, rec)
        if step == 1 or step % 5 == 0 or step == steps:
            print(f"[step {step:03d}/{steps}] loss={rec['loss']:.4f} tau={rec['mean_tau']:.3f} slots={rec['slot_acc']}")

    torch.save(drafter.state_dict(), out_dir / "dfly2_drafter.pt")
    append_metric(metrics_path, {"phase": "done", "step": steps, "total_steps": steps, "elapsed_sec": round(time.time() - t0, 2)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-GPU BF16 Full-Model DFly2 Trainer")
    parser.add_argument("--synthetic-e2e", action="store_true", help="Run local end-to-end verification with synthetic target")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/smoke"))
    parser.add_argument("--steps", type=int, default=25)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.synthetic_e2e:
        run_synthetic_e2e(args.out_dir, steps=args.steps, device=device)
        return

    raise NotImplementedError(
        "Real HF 27B QSA extraction hook will be connected in the next commit after --synthetic-e2e and WebUI verification."
    )


if __name__ == "__main__":
    main()
