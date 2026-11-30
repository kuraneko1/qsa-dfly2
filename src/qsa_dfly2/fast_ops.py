"""High-throughput fused ops for Phase 4 DFly2 online distillation on Blackwell/Hopper/Ampere GPUs.

Design goals:
- Fixed static shapes for ctx_k/ctx_v/ctx_valid_mask including current block ((max_top_k_blocks + 1) * block_size)
  matching QSA teacher's exact (top-k complete blocks UNION current partial block) selection.
- Exact DFly2 Eq. (12) / LK §4.2 (kl_w = exp(-3 * accept)) + D-PACE §3.3 (alpha + (1 - alpha) * q) loss.
- Tail-aware Top-K Teacher distillation (exact full-vocab logZ + residual "other" mass so p == q => 0 loss).
- FP8 (sm_89+) / INT8 (sm_80) Teacher helpers excluding _qsa_indexer (keeps FP32 per modeling_qsa.py).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from qsa_dfly2.model import dpace_position_weights


def gather_block_kv_fixed(
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    top_blocks: torch.Tensor,
    anchors: torch.Tensor,
    max_top_k_blocks: int = 512,
    block_size: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather selected 4-token blocks + current block into FIXED static shape [A, H_kv, (K_max+1)*B, D].

    Matches QSA teacher row `A - 1` exactly: union of valid top-k completed blocks and the
    current 4-token block `(A - 1) // block_size` truncated at `<= A - 1`, with zero duplicates
    and zero future tokens.
    """
    h_kv, seq_len, head_dim = k_seq.shape
    n_anchors, kb = top_blocks.shape
    device = k_seq.device

    if kb < max_top_k_blocks:
        pad_n = max_top_k_blocks - kb
        pad_blk = torch.full((n_anchors, pad_n), -1, dtype=top_blocks.dtype, device=device)
        ranked = torch.cat((top_blocks, pad_blk), dim=1).long()
    else:
        ranked = top_blocks[:, :max_top_k_blocks].long()

    row = anchors.long() - 1
    current = row // block_size
    # Ensure current block appears exactly once at the end (no duplicate attention weights)
    ranked = ranked.masked_fill(ranked == current.unsqueeze(1), -1)
    blocks = torch.cat((ranked, current.unsqueeze(1)), dim=1)  # [A, K_max + 1]

    n_tok = (max_top_k_blocks + 1) * block_size
    offsets = torch.arange(block_size, device=device, dtype=torch.long)
    tok_idx = (blocks.unsqueeze(-1) * block_size + offsets).reshape(n_anchors, n_tok)

    valid = (tok_idx >= 0) & (tok_idx <= row.unsqueeze(1)) & (tok_idx < seq_len)
    safe_idx = tok_idx.clamp(0, seq_len - 1)

    flat_idx = safe_idx.reshape(-1)
    ctx_k = k_seq.index_select(1, flat_idx).view(h_kv, n_anchors, n_tok, head_dim).transpose(0, 1).contiguous()
    ctx_v = v_seq.index_select(1, flat_idx).view(h_kv, n_anchors, n_tok, head_dim).transpose(0, 1).contiguous()
    ctx_valid_mask = valid.unsqueeze(1).unsqueeze(2)  # [A, 1, 1, (K_max + 1) * B]
    return ctx_k, ctx_v, ctx_valid_mask


def _lk_dpace_from_logits_lean(
    d_logits: torch.Tensor,
    t_logits: torch.Tensor,
    target_ids: torch.Tensor | None = None,
    dpace_alpha: float = 0.5,
) -> torch.Tensor:
    """Exact full-vocab DFly2 Eq. (12) LK + D-PACE loss."""
    log_q = F.log_softmax(d_logits.float(), dim=-1)
    q = log_q.exp()
    with torch.no_grad():
        log_p = F.log_softmax(t_logits.float(), dim=-1)
        p = log_p.exp()

    overlap = torch.minimum(p, q).sum(dim=-1)
    tv = 1.0 - overlap
    kl = (p * (log_p - log_q)).sum(dim=-1)

    accept = overlap.detach().float().clamp(0.0, 1.0)
    kl_w = torch.exp(-3.0 * accept)
    slot_loss = kl_w * kl + (1.0 - kl_w) * tv

    if target_ids is not None:
        target_log_q = log_q.detach().gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        dpace_p = target_log_q.exp()
    else:
        dpace_p = overlap.detach()

    w = dpace_position_weights(dpace_p, alpha=dpace_alpha)
    return (w * slot_loss).sum(dim=-1).mean()


def _topk_dpace_from_logits(
    d_logits: torch.Tensor,
    t_logits: torch.Tensor,
    target_ids: torch.Tensor | None = None,
    topk: int = 128,
    dpace_alpha: float = 0.5,
) -> torch.Tensor:
    """Tail-aware Top-K Teacher LK + D-PACE loss (exact full-vocab logZ + residual tail bucket).

    Using exact full-vocab logZ for both Teacher and Drafter plus a lumped residual probability
    bucket `(1 - sum(topK))` guarantees that `d_logits == t_logits` yields exact 0.0 KL and 0.0 TV.
    """
    with torch.no_grad():
        t_f32 = t_logits.float()
        lse_t = torch.logsumexp(t_f32, dim=-1, keepdim=True)
        k_eff = min(topk, t_f32.shape[-1])
        t_vals, t_idx = torch.topk(t_f32, k=k_eff, dim=-1)
        log_p_k = t_vals - lse_t
        p_k = log_p_k.exp()
        p_tail = (1.0 - p_k.sum(dim=-1)).clamp_min(0.0)

    d_f32 = d_logits.float()
    lse_d = torch.logsumexp(d_f32, dim=-1, keepdim=True)
    log_q_k = d_f32.gather(-1, t_idx) - lse_d
    q_k = log_q_k.exp()
    q_tail = (1.0 - q_k.sum(dim=-1)).clamp_min(0.0)

    overlap = torch.minimum(p_k, q_k).sum(dim=-1) + torch.minimum(p_tail, q_tail)
    tv = (1.0 - overlap).clamp_min(0.0)

    kl_top = (p_k * (log_p_k - log_q_k)).sum(dim=-1)
    eps = 1e-12
    kl_tail = torch.where(
        p_tail > eps,
        p_tail * (torch.log(p_tail.clamp_min(eps)) - torch.log(q_tail.clamp_min(eps))),
        torch.zeros_like(p_tail),
    )
    kl = (kl_top + kl_tail).clamp_min(0.0)

    accept = overlap.detach().float().clamp(0.0, 1.0)
    kl_w = torch.exp(-3.0 * accept)
    slot_loss = kl_w * kl + (1.0 - kl_w) * tv

    if target_ids is not None:
        t_d = d_f32.detach().gather(-1, target_ids.unsqueeze(-1)) - lse_d.detach()
        dpace_p = t_d.squeeze(-1).exp()
    else:
        dpace_p = overlap.detach()

    w = dpace_position_weights(dpace_p, alpha=dpace_alpha)
    return (w * slot_loss).sum(dim=-1).mean()


def fast_chunked_lk_dpace_loss(
    draft_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_norm: nn.Module | None = None,
    target_ids: torch.Tensor | None = None,
    chunk_blocks: int = 64,
    dpace_alpha: float = 0.5,
    loss_mode: str = "exact",
    topk: int = 128,
) -> torch.Tensor:
    """High-throughput chunked LK + D-PACE loss supporting exact and tail-aware topk modes."""
    n_blocks = draft_hidden.shape[0]
    total_loss = draft_hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, n_blocks, chunk_blocks):
        end = min(n_blocks, start + chunk_blocks)
        dh = draft_hidden[start:end]
        th = teacher_hidden[start:end]
        if target_norm is not None:
            dh_n = target_norm(dh)
            with torch.no_grad():
                th_n = target_norm(th)
        else:
            dh_n, th_n = dh, th

        d_logits = F.linear(dh_n.to(lm_head_weight.dtype), lm_head_weight)
        with torch.no_grad():
            t_logits = F.linear(th_n.to(lm_head_weight.dtype), lm_head_weight)
        t_ids = None if target_ids is None else target_ids[start:end]

        if loss_mode == "topk":
            chunk_loss = _topk_dpace_from_logits(
                d_logits, t_logits, target_ids=t_ids, topk=topk, dpace_alpha=dpace_alpha
            )
        else:
            chunk_loss = _lk_dpace_from_logits_lean(
                d_logits, t_logits, target_ids=t_ids, dpace_alpha=dpace_alpha
            )
        total_loss = total_loss + chunk_loss * ((end - start) / n_blocks)
    return total_loss


def maybe_enable_fp8_teacher(model: nn.Module) -> bool:
    """Quantize frozen 27B Teacher Linear layers (excluding _qsa_indexer) to W8A8 FP8 on sm_89+, Int8 on sm_80."""
    def _teacher_filter(mod: nn.Module, fqn: str) -> bool:
        return isinstance(mod, nn.Linear) and ("_qsa_indexer" not in fqn)

    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability()
        if cc < (8, 9):
            try:
                from torchao.quantization import Int8WeightOnlyConfig, quantize_
                quantize_(model, Int8WeightOnlyConfig(), filter_fn=_teacher_filter)
                print(f"[a100-int8] teacher quantized to W8A16 Int8WeightOnly on sm_{cc[0]}{cc[1]} (indexer kept FP32)", flush=True)
                return True
            except Exception as e:
                print(f"[fp8] teacher W8A8 FP8 skipped on sm_{cc[0]}{cc[1]} & Int8 fallback failed ({e}); using BF16", flush=True)
                return False
    try:
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, quantize_
        quantize_(model, Float8DynamicActivationFloat8WeightConfig(), filter_fn=_teacher_filter)
        print("[fp8] teacher W8A8 FP8 enabled (_qsa_indexer excluded -> FP32)", flush=True)
        return True
    except Exception as e:
        print(f"[fp8] teacher W8A8 FP8 skipped ({e})", flush=True)
        return False


def maybe_enable_fp8_drafter(drafter: nn.Module) -> bool:
    """Convert 16-aligned Drafter Linear layers to FP8 dynamic training on sm_89+ (G4/H100); BF16 on A100."""
    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability()
        if cc < (8, 9):
            print(f"[fp8] drafter FP8 skipped on sm_{cc[0]}{cc[1]} (no native FP8 TC; using BF16)", flush=True)
            return False
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
        def _filter(mod: nn.Module, fqn: str) -> bool:
            return isinstance(mod, nn.Linear) and (mod.in_features % 16 == 0) and (mod.out_features % 16 == 0)
        convert_to_float8_training(drafter, config=Float8LinearConfig(), module_filter_fn=_filter)
        return True
    except Exception as e:
        print(f"[fp8] drafter FP8 skipped ({e})", flush=True)
        return False
