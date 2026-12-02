"""High-throughput fused ops for Phase 4 DFly2 online distillation on Blackwell/Hopper/Ampere GPUs.

Design goals:
- Fixed static shapes for ctx_k/ctx_v/ctx_valid_mask including current block ((max_top_k_blocks + 1) * block_size)
  matching QSA teacher's exact (top-k complete blocks UNION current partial block) selection.
- Exact DFly2 Eq. (12) / LK §4.2 (kl_w = exp(-3 * accept)) + D-PACE §3.3 (alpha + (1 - alpha) * q) loss.
- Tail-aware Top-K Teacher distillation (exact full-vocab logZ + residual "other" mass so p == q => 0 loss).
- FP8 (sm_89+) / INT8 (sm_80) Teacher helpers excluding _qsa_indexer (keeps FP32 per modeling_qsa.py).
"""

from __future__ import annotations

import inspect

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

    k_shd = k_seq.transpose(0, 1).contiguous()
    v_shd = v_seq.transpose(0, 1).contiguous()
    flat_idx = safe_idx.reshape(-1)
    ctx_k = k_shd.index_select(0, flat_idx).view(n_anchors, n_tok, h_kv, head_dim).transpose(1, 2)
    ctx_v = v_shd.index_select(0, flat_idx).view(n_anchors, n_tok, h_kv, head_dim).transpose(1, 2)
    ctx_valid_mask = valid.unsqueeze(1).unsqueeze(2)  # [A, 1, 1, (K_max + 1) * B]
    return ctx_k, ctx_v, ctx_valid_mask


def _dpace_reference(
    dpace_target: str,
    target_ids: torch.Tensor | None,
    t_argmax: torch.Tensor,
) -> torch.Tensor | None:
    """Token whose drafter probability drives the D-PACE survival weights (None -> probabilistic overlap).

    "teacher_argmax": greedy verification accepts slot k iff argmax q_k == argmax p_k, so q(argmax p) is the
    right smooth proxy (Phase 5 default).  "data": the dataset token (Phase 4 behaviour; for T=0.6 sampled data it
    is not the token greedy decoding would verify).  "overlap": sum(min(p, q)), the speculative-sampling rate.
    """
    if dpace_target == "teacher_argmax":
        return t_argmax
    if dpace_target == "data":
        return target_ids
    if dpace_target == "overlap":
        return None
    raise ValueError(f"unknown dpace_target: {dpace_target}")


def _filtered_sampling_probs(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    vocab_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Apply temperature, optional vocab mask, top-k, and nucleus (top-p) filtering.

    Returns `(indices, probs)` where `indices` is `[..., k]` when `0 < top_k < V` (sparse fast path)
    or `(None, dense_probs)` otherwise.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    x = logits.float()
    if temperature != 1.0:
        x = x / temperature
    if vocab_mask is not None:
        x = x.masked_fill(~vocab_mask.to(x.device), float("-inf"))
    vocab_sz = x.shape[-1]
    if 0 < top_k < vocab_sz:
        vals, idx = torch.topk(x, k=top_k, dim=-1)
        probs = F.softmax(vals, dim=-1)
        if top_p < 1.0:
            cum = torch.cumsum(probs, dim=-1)
            keep = (cum - probs) < top_p
            probs = torch.where(keep, probs, torch.zeros_like(probs))
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return idx, probs
    probs = F.softmax(x, dim=-1)
    if top_p < 1.0:
        s_probs, s_idx = torch.sort(probs, dim=-1, descending=True)
        cum = torch.cumsum(s_probs, dim=-1)
        keep = (cum - s_probs) < top_p
        s_probs = torch.where(keep, s_probs, torch.zeros_like(s_probs))
        s_probs = s_probs / s_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        probs = torch.zeros_like(probs).scatter(-1, s_idx, s_probs)
    return None, probs


def _lk_dpace_from_logits_lean(
    d_logits: torch.Tensor,
    t_logits: torch.Tensor,
    target_ids: torch.Tensor | None = None,
    dpace_alpha: float = 0.5,
    dpace_target: str = "data",
    argmax_ce_weight: float = 0.0,
    teacher_temp: float = 1.0,
    teacher_top_k: int = 0,
    teacher_top_p: float = 1.0,
    e2e_tv_weight: float = 0.0,
    return_accept_targets: bool = False,
    loss_stats: dict[str, float] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact full-vocab DFly2 Eq. (12) LK + D-PACE + optional E2E-TV loss."""
    if teacher_temp <= 0.0:
        raise ValueError(f"teacher_temp must be > 0, got {teacher_temp}")
    log_q = F.log_softmax(d_logits.float(), dim=-1)
    q = log_q.exp()
    with torch.no_grad():
        if teacher_top_k > 0 or teacher_top_p < 1.0:
            t_idx_f, p_top = _filtered_sampling_probs(
                t_logits, temperature=teacher_temp, top_k=teacher_top_k, top_p=teacher_top_p,
            )
            if t_idx_f is not None:
                p = torch.zeros_like(t_logits.float()).scatter(-1, t_idx_f, p_top)
            else:
                p = p_top
            log_p = None
        else:
            t_f32 = t_logits.float()
            if teacher_temp != 1.0:
                t_f32 = t_f32 / teacher_temp
            log_p = F.log_softmax(t_f32, dim=-1)
            p = log_p.exp()

    overlap = torch.minimum(p, q).sum(dim=-1)
    tv = 1.0 - overlap
    if log_p is not None:
        kl = (p * (log_p - log_q)).sum(dim=-1)
    else:
        kl = torch.where(p > 0, p * (torch.log(p.clamp_min(1e-12)) - log_q), torch.zeros_like(p)).sum(dim=-1)

    accept = overlap.detach().float().clamp(0.0, 1.0)
    kl_w = torch.exp(-3.0 * accept)
    slot_loss = kl_w * kl + (1.0 - kl_w) * tv

    with torch.no_grad():
        t_argmax = t_logits.argmax(dim=-1)
    ce_slot = -float(argmax_ce_weight) * log_q.gather(-1, t_argmax.unsqueeze(-1)).squeeze(-1) if argmax_ce_weight > 0.0 else None

    ref = _dpace_reference(dpace_target, target_ids, t_argmax)
    if ref is not None:
        target_log_q = log_q.detach().gather(-1, ref.unsqueeze(-1)).squeeze(-1)
        dpace_p = target_log_q.exp()
    else:
        dpace_p = accept

    w = dpace_position_weights(dpace_p, alpha=dpace_alpha)
    lk_tv_term = (w * slot_loss).sum(dim=-1).mean()
    loss = lk_tv_term
    ce_val = 0.0
    if ce_slot is not None:
        ce_term = (w * ce_slot).sum(dim=-1).mean()
        loss = loss + ce_term
        ce_val = float(ce_term.detach().item())
    e2e_val = 0.0
    if e2e_tv_weight > 0.0:
        prefix_prod = torch.cumprod(overlap.clamp(1e-7, 1.0), dim=-1)
        e2e_tv = 1.0 - prefix_prod.sum(dim=-1).mean() / max(1, overlap.shape[-1])
        e2e_term = float(e2e_tv_weight) * e2e_tv
        loss = loss + e2e_term
        e2e_val = float(e2e_term.detach().item())
    if loss_stats is not None:
        loss_stats["lk_tv"] = float(lk_tv_term.detach().item())
        loss_stats["argmax_ce"] = ce_val
        loss_stats["e2e_tv"] = e2e_val
    if return_accept_targets:
        greedy_hit = (d_logits.detach().argmax(dim=-1) == t_argmax).float()
        return loss, accept, greedy_hit
    return loss


def _topk_dpace_from_logits(
    d_logits: torch.Tensor,
    t_logits: torch.Tensor,
    target_ids: torch.Tensor | None = None,
    topk: int = 128,
    dpace_alpha: float = 0.5,
    dpace_target: str = "data",
    argmax_ce_weight: float = 0.0,
    teacher_temp: float = 1.0,
    teacher_top_k: int = 0,
    teacher_top_p: float = 1.0,
    e2e_tv_weight: float = 0.0,
    return_accept_targets: bool = False,
    loss_stats: dict[str, float] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tail-aware Top-K Teacher LK + D-PACE + optional E2E-TV loss.

    Using exact full-vocab logZ for both Teacher and Drafter plus a lumped residual probability
    bucket `(1 - sum(topK))` guarantees that `d_logits == t_logits` yields exact 0.0 KL and 0.0 TV.
    """
    if teacher_temp <= 0.0:
        raise ValueError(f"teacher_temp must be > 0, got {teacher_temp}")
    use_nucleus = (teacher_top_k > 0) or (teacher_top_p < 1.0)
    with torch.no_grad():
        t_f32 = t_logits.float()
        if teacher_temp != 1.0:
            t_f32 = t_f32 / teacher_temp
        if use_nucleus:
            if not (0.0 < teacher_top_p <= 1.0):
                raise ValueError(f"teacher_top_p must be in (0, 1], got {teacher_top_p}")
            k_eff = min(teacher_top_k, t_f32.shape[-1]) if teacher_top_k > 0 else min(topk, t_f32.shape[-1])
            t_vals, t_idx = torch.topk(t_f32, k=k_eff, dim=-1)
            p_k = F.softmax(t_vals, dim=-1)
            if teacher_top_p < 1.0:
                cum = torch.cumsum(p_k, dim=-1)
                keep = (cum - p_k) < teacher_top_p
                p_k = torch.where(keep, p_k, torch.zeros_like(p_k))
                p_k = p_k / p_k.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            log_p_k = torch.where(p_k > 0, torch.log(p_k.clamp_min(1e-12)), torch.zeros_like(p_k))
            p_tail = torch.zeros_like(p_k[..., 0])
        else:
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

    if use_nucleus:
        kl_top = torch.where(p_k > 0, p_k * (log_p_k - log_q_k), torch.zeros_like(p_k)).sum(dim=-1)
        kl = kl_top.clamp_min(0.0)
    else:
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

    t_argmax = t_idx[..., 0]  # topk is sorted: column 0 is the teacher argmax
    ce_slot = -float(argmax_ce_weight) * log_q_k[..., 0] if argmax_ce_weight > 0.0 else None

    ref = _dpace_reference(dpace_target, target_ids, t_argmax)
    if ref is not None:
        t_d = d_f32.detach().gather(-1, ref.unsqueeze(-1)) - lse_d.detach()
        dpace_p = t_d.squeeze(-1).exp()
    else:
        dpace_p = accept

    w = dpace_position_weights(dpace_p, alpha=dpace_alpha)
    lk_tv_term = (w * slot_loss).sum(dim=-1).mean()
    loss = lk_tv_term
    ce_val = 0.0
    if ce_slot is not None:
        ce_term = (w * ce_slot).sum(dim=-1).mean()
        loss = loss + ce_term
        ce_val = float(ce_term.detach().item())
    e2e_val = 0.0
    if e2e_tv_weight > 0.0:
        prefix_prod = torch.cumprod(overlap.clamp(1e-7, 1.0), dim=-1)
        e2e_tv = 1.0 - prefix_prod.sum(dim=-1).mean() / max(1, overlap.shape[-1])
        e2e_term = float(e2e_tv_weight) * e2e_tv
        loss = loss + e2e_term
        e2e_val = float(e2e_term.detach().item())
    if loss_stats is not None:
        loss_stats["lk_tv"] = float(lk_tv_term.detach().item())
        loss_stats["argmax_ce"] = ce_val
        loss_stats["e2e_tv"] = e2e_val
    if return_accept_targets:
        greedy_hit = (d_f32.detach().argmax(dim=-1) == t_argmax).float()
        return loss, accept, greedy_hit
    return loss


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
    dpace_target: str = "data",
    argmax_ce_weight: float = 0.0,
    teacher_temp: float = 1.0,
    teacher_top_k: int = 0,
    teacher_top_p: float = 1.0,
    e2e_tv_weight: float = 0.0,
    confidence_logits: torch.Tensor | None = None,
    confidence_head_weight: float = 0.0,
    confidence_target: str = "overlap",
    loss_stats: dict[str, float] | None = None,
) -> torch.Tensor:
    """High-throughput chunked LK + D-PACE + optional E2E-TV + Confidence BCE loss."""
    if confidence_target not in ("overlap", "greedy"):
        raise ValueError(f"confidence_target must be 'overlap' or 'greedy', got {confidence_target!r}")
    want_conf = confidence_logits is not None and confidence_head_weight > 0.0
    n_blocks = draft_hidden.shape[0]
    total_loss = draft_hidden.new_zeros((), dtype=torch.float32)
    if loss_stats is not None:
        for k in ("lk_tv", "argmax_ce", "e2e_tv", "conf_bce"):
            loss_stats.setdefault(k, 0.0)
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

        fn = _topk_dpace_from_logits if loss_mode == "topk" else _lk_dpace_from_logits_lean
        sub_stats: dict[str, float] | None = {} if loss_stats is not None else None
        kwargs = dict(
            target_ids=t_ids,
            dpace_alpha=dpace_alpha,
            dpace_target=dpace_target,
            argmax_ce_weight=argmax_ce_weight,
            teacher_temp=teacher_temp,
            teacher_top_k=teacher_top_k,
            teacher_top_p=teacher_top_p,
            e2e_tv_weight=e2e_tv_weight,
            return_accept_targets=want_conf,
            loss_stats=sub_stats,
        )
        if loss_mode == "topk":
            kwargs["topk"] = topk
        res = fn(d_logits, t_logits, **kwargs)
        chunk_w = (end - start) / n_blocks
        if want_conf:
            chunk_loss, overlap_det, greedy_det = res
            conf_tgt = overlap_det if confidence_target == "overlap" else greedy_det
            conf_loss = F.binary_cross_entropy_with_logits(
                confidence_logits[start:end].float(),
                conf_tgt,
                reduction="mean",
            )
            conf_term = float(confidence_head_weight) * conf_loss
            chunk_loss = chunk_loss + conf_term
            if loss_stats is not None:
                loss_stats["conf_bce"] += float(conf_term.detach().item()) * chunk_w
        else:
            chunk_loss = res
        if loss_stats is not None and sub_stats is not None:
            loss_stats["lk_tv"] += sub_stats.get("lk_tv", 0.0) * chunk_w
            loss_stats["argmax_ce"] += sub_stats.get("argmax_ce", 0.0) * chunk_w
            loss_stats["e2e_tv"] += sub_stats.get("e2e_tv", 0.0) * chunk_w
        total_loss = total_loss + chunk_loss * chunk_w
    return total_loss


@torch.no_grad()
def greedy_chain_metrics(
    draft_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    data_ids: torch.Tensor,
    target_norm: nn.Module | None = None,
    draft_vocab_mask: torch.Tensor | None = None,
    chunk_blocks: int = 64,
    return_oracle: bool = False,
) -> tuple[float, list[float], int] | tuple[float, list[float], int, float, float]:
    """Greedy-verification acceptance length, the quantity the engine actually realises.

    draft_hidden / teacher_hidden: [A, gamma, H] for slots predicting positions A+1..A+gamma; data_ids: [A, gamma]
    the dataset tokens at those positions.  Slot k is accepted iff argmax q_k == argmax p_k (drafter argmax over
    ``draft_vocab_mask`` when given, i.e. the engine's draft-head shortlist; teacher argmax over the full vocab, as
    in verify).  The chain only continues past slot k when the dataset token equals the teacher argmax: then the
    dataset prefix *is* the greedy prefix and the teacher-forced slot k+1 is exactly what the engine would verify
    (so feeding dataset tokens to the correction path equals feeding drafted ones).  On sampled data the chain may
    stop early, which makes this a slight under-estimate.

    Returns (mean_tau incl. the bonus token, per-slot P(chain reaches and accepts slot k), n_anchors), or
    with ``return_oracle=True`` appends (oracle_tau, teacher_data_agree_rate) where oracle_tau is the ceiling for
    a perfect drafter (matching teacher argmax at every slot) given the data-vs-teacher-argmax chain breaks.
    """
    n_blocks, gamma = draft_hidden.shape[0], draft_hidden.shape[1]
    tot_tau = 0.0
    oracle_tot = 0.0
    cont_hits = 0.0
    cont_total = 0
    slot_acc = torch.zeros(gamma, dtype=torch.float64, device=draft_hidden.device)
    for start in range(0, n_blocks, chunk_blocks):
        end = min(n_blocks, start + chunk_blocks)
        dh, th = draft_hidden[start:end], teacher_hidden[start:end]
        if target_norm is not None:
            dh, th = target_norm(dh), target_norm(th)
        d_logits = F.linear(dh.to(lm_head_weight.dtype), lm_head_weight).float()
        if draft_vocab_mask is not None:
            d_logits = d_logits.masked_fill(~draft_vocab_mask.to(d_logits.device), float("-inf"))
        t_logits = F.linear(th.to(lm_head_weight.dtype), lm_head_weight).float()
        d_arg, t_arg = d_logits.argmax(-1), t_logits.argmax(-1)
        acc = d_arg == t_arg
        cont = t_arg == data_ids[start:end].to(t_arg.device)
        # slot k counted iff accepted and every earlier slot was accepted *and* greedy-consistent
        prev_ok = torch.ones_like(acc[:, :1])
        reached = []
        oracle_prev = torch.ones_like(acc[:, 0])
        oracle_reached = []
        for k in range(gamma):
            hit = prev_ok[:, 0] & acc[:, k]
            reached.append(hit)
            prev_ok = (hit & cont[:, k]).unsqueeze(1)
            oracle_reached.append(oracle_prev)
            oracle_prev = oracle_prev & cont[:, k]
        hits = torch.stack(reached, dim=1)
        slot_acc += hits.double().sum(dim=0)
        tot_tau += float((1 + hits.sum(dim=1)).double().sum())
        oracle_tot += float((1 + torch.stack(oracle_reached, dim=1).sum(dim=1)).double().sum())
        cont_hits += float(cont.double().sum())
        cont_total += int(cont.numel())
    n = max(1, n_blocks)
    slots_out = [round(float(x) / n, 4) for x in slot_acc]
    if return_oracle:
        return tot_tau / n, slots_out, n_blocks, oracle_tot / n, cont_hits / max(1, cont_total)
    return tot_tau / n, slots_out, n_blocks


@torch.no_grad()
def sampling_acceptance_metrics(
    draft_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_norm: nn.Module | None = None,
    draft_vocab_mask: torch.Tensor | None = None,
    temperature: float = 1.0,
    top_k: int = 20,
    top_p: float = 0.95,
    chunk_blocks: int = 64,
    return_shortlist_mass: bool = False,
) -> tuple[float, list[float], int] | tuple[float, list[float], int, float]:
    """Speculative-sampling acceptance length under target & draft temperature/top-k/top-p filtering."""
    n_blocks, gamma = draft_hidden.shape[0], draft_hidden.shape[1]
    tot_tau = 0.0
    mass_sum = 0.0
    mass_cnt = 0
    slot_acc = torch.zeros(gamma, dtype=torch.float64, device=draft_hidden.device)
    dmask = None if draft_vocab_mask is None else draft_vocab_mask.to(lm_head_weight.device)
    for start in range(0, n_blocks, chunk_blocks):
        end = min(n_blocks, start + chunk_blocks)
        dh, th = draft_hidden[start:end], teacher_hidden[start:end]
        if target_norm is not None:
            dh, th = target_norm(dh), target_norm(th)
        d_logits = F.linear(dh.to(lm_head_weight.dtype), lm_head_weight)
        t_logits = F.linear(th.to(lm_head_weight.dtype), lm_head_weight)
        t_idx, p_top = _filtered_sampling_probs(
            t_logits, temperature=temperature, top_k=top_k, top_p=top_p, vocab_mask=None,
        )
        d_idx, q_top = _filtered_sampling_probs(
            d_logits, temperature=temperature, top_k=top_k, top_p=top_p, vocab_mask=dmask,
        )
        if t_idx is not None and d_idx is not None:
            match = t_idx.unsqueeze(-1) == d_idx.unsqueeze(-2)
            q_at_t = (match.float() * q_top.unsqueeze(-2)).sum(dim=-1)
            acc = torch.minimum(p_top, q_at_t).sum(dim=-1)
            if return_shortlist_mass:
                mass = (p_top.sum(dim=-1) if dmask is None else (p_top * dmask[t_idx].float()).sum(dim=-1))
                mass_sum += float(mass.double().sum())
                mass_cnt += int(mass.numel())
        else:
            p_full = p_top if t_idx is None else torch.zeros_like(t_logits.float()).scatter(-1, t_idx, p_top)
            q_full = q_top if d_idx is None else torch.zeros_like(d_logits.float()).scatter(-1, d_idx, q_top)
            acc = torch.minimum(p_full, q_full).sum(dim=-1)
            if return_shortlist_mass:
                mass = (p_full.sum(dim=-1) if dmask is None else (p_full * dmask.float()).sum(dim=-1))
                mass_sum += float(mass.double().sum())
                mass_cnt += int(mass.numel())
        acc_d = acc.double()
        slot_acc += acc_d.sum(dim=0)
        tot_tau += float((1.0 + torch.cumprod(acc_d, dim=-1).sum(dim=-1)).sum())
    n = max(1, n_blocks)
    slots_out = [round(float(x) / n, 4) for x in slot_acc]
    if return_shortlist_mass:
        return tot_tau / n, slots_out, n_blocks, (mass_sum / max(1, mass_cnt))
    return tot_tau / n, slots_out, n_blocks


@torch.no_grad()
def compute_observable_confidence_targets(
    pred_ids: torch.Tensor,
    t_arg: torch.Tensor,
    data_ids: torch.Tensor,
    semantics: str = "conditional",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute observable confidence labels and validity mask under teacher-vs-data agreement.

    After the teacher's greedy prediction diverges from the recorded trajectory (`t_arg != data_ids`),
    subsequent cached teacher hidden states are conditioned on `data_ids` rather than `pred_ids`, so
    any unrejected prefix's outcome beyond that divergence point is unobservable and must be masked out.

    - ``"conditional"``: predicts P(accept_k | prefix_{<k} accepted); valid[k] holds iff prefix_{<k} was
      both accepted (`acc`) and remained on the teacher-verified trajectory (`cont`), with target `acc[k]`.
    - ``"cumulative"``: predicts P(all slots <= k accepted); valid[k] holds while on the oracle path OR
      after a verified rejection on an oracle-valid prefix, with target `cumprod(acc)[k]`.
    """
    if semantics not in ("conditional", "cumulative"):
        raise ValueError(f"confidence semantics must be 'conditional' or 'cumulative', got {semantics!r}")
    acc = pred_ids == t_arg
    cont = t_arg == data_ids
    gamma = pred_ids.shape[1]
    if semantics == "conditional":
        valid_cols: list[torch.Tensor] = []
        cur_valid = torch.ones_like(acc[:, 0])
        for k in range(gamma):
            valid_cols.append(cur_valid)
            cur_valid = cur_valid & acc[:, k] & cont[:, k]
        return acc.float(), torch.stack(valid_cols, dim=1)

    valid_cols = []
    oracle_ok = torch.ones_like(acc[:, 0])
    rejected_before = torch.zeros_like(acc[:, 0])
    for k in range(gamma):
        valid_cols.append(oracle_ok | rejected_before)
        rejected_before = rejected_before | (oracle_ok & (~acc[:, k]))
        oracle_ok = oracle_ok & cont[:, k]
    cum_hits = torch.cumprod(acc.long(), dim=-1).float()
    return cum_hits, torch.stack(valid_cols, dim=1)


@torch.no_grad()
def ar_greedy_chain_metrics(
    pred_ids: torch.Tensor,
    teacher_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    data_ids: torch.Tensor,
    target_norm: nn.Module | None = None,
    chunk_blocks: int = 64,
    conf_probs: torch.Tensor | None = None,
    confidence_semantics: str = "conditional",
) -> dict:
    """Evaluate autoregressive intra-block predicted token chains against target greedy argmax."""
    n_blocks, gamma = pred_ids.shape[0], pred_ids.shape[1]
    tot_tau = 0.0
    oracle_tot = 0.0
    slot_acc = torch.zeros(gamma, dtype=torch.float64, device=teacher_hidden.device)
    reached_cnt = torch.zeros(gamma, dtype=torch.float64, device=teacher_hidden.device)
    reached_acc = torch.zeros(gamma, dtype=torch.float64, device=teacher_hidden.device)
    conf_abs_sum = 0.0
    conf_sq_sum = 0.0
    conf_target_sum = 0.0
    conf_valid_cnt = 0

    for start in range(0, n_blocks, chunk_blocks):
        end = min(n_blocks, start + chunk_blocks)
        th = teacher_hidden[start:end]
        if target_norm is not None:
            th = target_norm(th)
        t_arg = F.linear(th.to(lm_head_weight.dtype), lm_head_weight).float().argmax(dim=-1)
        p_ids = pred_ids[start:end].to(t_arg.device)
        d_ids = data_ids[start:end].to(t_arg.device)
        acc = p_ids == t_arg
        cont = t_arg == d_ids

        prev_ok = torch.ones_like(acc[:, 0])
        oracle_prev = torch.ones_like(acc[:, 0])
        reached = []
        oracle_reached = []
        reached_before = []
        for k in range(gamma):
            reached_before.append(prev_ok)
            hit = prev_ok & acc[:, k]
            reached.append(hit)
            prev_ok = hit & cont[:, k]
            oracle_reached.append(oracle_prev)
            oracle_prev = oracle_prev & cont[:, k]
        hits = torch.stack(reached, dim=1)
        r_before = torch.stack(reached_before, dim=1)
        slot_acc += hits.double().sum(dim=0)
        reached_cnt += r_before.double().sum(dim=0)
        reached_acc += hits.double().sum(dim=0)
        tot_tau += float((1 + hits.sum(dim=1)).double().sum())
        oracle_tot += float((1 + torch.stack(oracle_reached, dim=1).sum(dim=1)).double().sum())

        if conf_probs is not None:
            cp = conf_probs[start:end].to(hits.device).float().clamp(0.0, 1.0)
            conf_tgt, conf_valid = compute_observable_confidence_targets(
                p_ids, t_arg, d_ids, semantics=confidence_semantics
            )
            vf = conf_valid.double()
            conf_abs_sum += float(((cp - conf_tgt).abs().double() * vf).sum())
            conf_sq_sum += float(((cp - conf_tgt).pow(2).double() * vf).sum())
            conf_target_sum += float((conf_tgt.double() * vf).sum())
            conf_valid_cnt += int(conf_valid.sum().item())

    n = max(1, n_blocks)
    reached_acc_counts = [float(reached_acc[k]) for k in range(gamma)]
    reached_counts = [float(reached_cnt[k]) for k in range(gamma)]
    out: dict = {
        "tau": tot_tau / n,
        "slot_acc": [round(float(x) / n, 4) for x in slot_acc],
        "reached_acc": [
            round(reached_acc_counts[k] / max(1.0, reached_counts[k]), 4) for k in range(gamma)
        ],
        "reached_acc_counts": reached_acc_counts,
        "reached_counts": reached_counts,
        "oracle_tau": oracle_tot / n,
        "n": n_blocks,
        "conf_abs_sum": conf_abs_sum,
        "conf_sq_sum": conf_sq_sum,
        "conf_target_sum": conf_target_sum,
        "conf_valid_cnt": conf_valid_cnt,
    }
    if conf_probs is not None and conf_valid_cnt > 0:
        out["conf_mae"] = round(conf_abs_sum / conf_valid_cnt, 4)
        out["conf_brier"] = round(conf_sq_sum / conf_valid_cnt, 4)
        mean_y = conf_target_sum / conf_valid_cnt
        out["conf_brier_base"] = round(mean_y * (1.0 - mean_y), 4)
    return out


def _build_quant_config(cls, **kwargs):
    """Instantiate torchao config with set_inductor_config=False so global coordinate-descent tuning stays off."""
    if "set_inductor_config" in inspect.signature(cls).parameters:
        kwargs.setdefault("set_inductor_config", False)
    return cls(**kwargs)


def maybe_enable_fp8_teacher(model: nn.Module, granularity: str = "per_row") -> bool:
    """Quantize 16-aligned frozen 27B Teacher Linear layers (excluding _qsa_indexer) to W8A8 FP8 / Int8."""
    if granularity not in ("per_row", "per_tensor"):
        raise ValueError(f"unknown fp8 teacher granularity: {granularity}")

    def _teacher_filter(mod: nn.Module, fqn: str) -> bool:
        return (
            isinstance(mod, nn.Linear)
            and type(mod.weight.data) is torch.Tensor
            and ("_qsa_indexer" not in fqn)
            and (mod.in_features % 16 == 0)
            and (mod.out_features % 16 == 0)
        )

    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability()
        if cc < (8, 9):
            try:
                from torchao.quantization import Int8WeightOnlyConfig, quantize_
                quantize_(model, _build_quant_config(Int8WeightOnlyConfig), filter_fn=_teacher_filter)
                model._fp8_teacher_granularity_used = "int8_weight_only"
                print(f"[a100-int8] teacher quantized to W8A16 Int8WeightOnly on sm_{cc[0]}{cc[1]} (indexer kept FP32)", flush=True)
                return True
            except Exception as e:
                model._fp8_teacher_granularity_used = "none"
                print(f"[fp8] teacher W8A8 FP8 skipped on sm_{cc[0]}{cc[1]} & Int8 fallback failed ({e}); using BF16", flush=True)
                return False
    try:
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, quantize_
        cfg_kwargs: dict = {}
        used_gran = "per_tensor"
        if granularity == "per_row":
            try:
                try:
                    from torchao.quantization.granularity import PerRow
                except ImportError:
                    from torchao.quantization import PerRow
                cfg_kwargs["granularity"] = PerRow()
                used_gran = "per_row"
            except Exception as ge:
                print(f"[fp8] PerRow granularity unavailable ({ge}); falling back to PerTensor", flush=True)
        try:
            quantize_(model, _build_quant_config(Float8DynamicActivationFloat8WeightConfig, **cfg_kwargs), filter_fn=_teacher_filter)
        except Exception as pe:
            if cfg_kwargs:
                print(f"[fp8] teacher PerRow FP8 failed ({pe}); retrying with default PerTensor", flush=True)
                used_gran = "per_tensor"
                quantize_(model, _build_quant_config(Float8DynamicActivationFloat8WeightConfig), filter_fn=_teacher_filter)
            else:
                raise
        model._fp8_teacher_granularity_used = used_gran
        print(f"[fp8] teacher W8A8 FP8 enabled (granularity={used_gran}, _qsa_indexer excluded -> FP32)", flush=True)
        return True
    except Exception as e:
        model._fp8_teacher_granularity_used = "none"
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
