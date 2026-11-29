"""PyTorch reference implementation of GQA-adapted DFly2 for Qwen3.8-27B QSA.

Key differences from the original MLA+MoE DFly2 paper (arXiv:2611.34776):
- Directly reads the paired target QSA layer's GQA K/V cache (no MLA up-projection).
- Reuses the 4-token block Top-K indices selected by QSAIndexer at row A-1.
- Uses Dense SwiGLU FFN initialized from the paired target QSA layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class DFly2Config:
    hidden_size: int = 5120
    intermediate_size: int = 17408
    num_attention_heads: int = 24
    num_key_value_heads: int = 4
    head_dim: int = 256
    rope_dim: int = 64
    attn_output_gate: bool = True
    rms_norm_eps: float = 1e-6
    paired_layers: tuple[int, ...] = (51, 55, 59)
    gamma: int = 5
    use_last_hidden_injection: bool = True
    use_intra_block_correction: bool = True
    use_intra_block_context_attn: bool = True
    context_corr_layer_idx: int = 2

    @property
    def num_layers(self) -> int:
        return len(self.paired_layers)


class ZeroCenteredRMSNorm(nn.Module):
    """Qwen3.8 style RMSNorm (1 + weight)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(-1, keepdim=True)
        out = x * torch.rsqrt(var + self.eps)
        return out.to(x.dtype) * (1.0 + self.weight.to(x.dtype))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int
) -> torch.Tensor:
    if rope_dim <= 0:
        return x
    x_rope, x_pass = x[..., :rope_dim], x[..., rope_dim:]
    x_rope = x_rope * cos + _rotate_half(x_rope) * sin
    return torch.cat((x_rope, x_pass), dim=-1)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


class DFly2GQAAttention(nn.Module):
    """Block-parallel attention that directly shares paired QSA layer GQA KV."""

    def __init__(self, cfg: DFly2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_q = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_q // self.n_kv
        q_out = self.n_q * self.head_dim * (2 if cfg.attn_output_gate else 1)

        self.q_proj = nn.Linear(cfg.hidden_size, q_out, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_q * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim, cfg.rms_norm_eps)

    def forward(
        self,
        h_blk: torch.Tensor,
        ctx_k: torch.Tensor,
        ctx_v: torch.Tensor,
        cos_blk: torch.Tensor,
        sin_blk: torch.Tensor,
        ctx_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            h_blk: [B, L_blk, hidden] (L_blk = 1 + gamma)
            ctx_k: [B, n_kv, M, head_dim] gathered target K at selected top-k positions
            ctx_v: [B, n_kv, M, head_dim] gathered target V at selected top-k positions
            cos_blk, sin_blk: [B, 1, L_blk, rope_dim]
            ctx_valid_mask: optional [B, 1, 1, M] bool mask (True = valid)
        """
        bsz, l_blk, _ = h_blk.shape
        q_raw = self.q_proj(h_blk)
        if self.cfg.attn_output_gate:
            q_raw = q_raw.view(bsz, l_blk, self.n_q, 2 * self.head_dim)
            q, gate = q_raw.chunk(2, dim=-1)
            gate = gate.reshape(bsz, l_blk, self.n_q * self.head_dim)
        else:
            q = q_raw.view(bsz, l_blk, self.n_q, self.head_dim)
            gate = None

        k_blk = self.k_proj(h_blk).view(bsz, l_blk, self.n_kv, self.head_dim)
        v_blk = self.v_proj(h_blk).view(bsz, l_blk, self.n_kv, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)          # [B, n_q, L_blk, D]
        k_blk = self.k_norm(k_blk).transpose(1, 2)  # [B, n_kv, L_blk, D]
        v_blk = v_blk.transpose(1, 2)

        q = apply_partial_rope(q, cos_blk, sin_blk, self.cfg.rope_dim)
        k_blk = apply_partial_rope(k_blk, cos_blk, sin_blk, self.cfg.rope_dim)

        # Concatenate shared target KV (context) with in-block KV
        k_all = torch.cat((ctx_k, k_blk), dim=2)
        v_all = torch.cat((ctx_v, v_blk), dim=2)
        k_all = _repeat_kv(k_all, self.n_rep)
        v_all = _repeat_kv(v_all, self.n_rep)

        attn_mask = None
        if ctx_valid_mask is not None:
            blk_valid = torch.ones(
                bsz, 1, 1, l_blk, dtype=torch.bool, device=h_blk.device
            )
            attn_mask = torch.cat((ctx_valid_mask, blk_valid), dim=-1)

        out = F.scaled_dot_product_attention(
            q, k_all, v_all, attn_mask=attn_mask, is_causal=False
        )
        out = out.transpose(1, 2).reshape(bsz, l_blk, self.n_q * self.head_dim)
        if gate is not None:
            out = out * torch.sigmoid(gate)
        return self.o_proj(out)


class SwiGLUFFN(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DFly2Layer(nn.Module):
    def __init__(self, cfg: DFly2Config) -> None:
        super().__init__()
        self.input_layernorm = ZeroCenteredRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = DFly2GQAAttention(cfg)
        self.post_attention_layernorm = ZeroCenteredRMSNorm(
            cfg.hidden_size, cfg.rms_norm_eps
        )
        self.mlp = SwiGLUFFN(cfg.hidden_size, cfg.intermediate_size)

    def forward(
        self,
        h_blk: torch.Tensor,
        ctx_k: torch.Tensor,
        ctx_v: torch.Tensor,
        cos_blk: torch.Tensor,
        sin_blk: torch.Tensor,
        ctx_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = h_blk
        h = self.input_layernorm(h_blk)
        h = self.self_attn(h, ctx_k, ctx_v, cos_blk, sin_blk, ctx_valid_mask)
        h = residual + h
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class IntraBlockCorrection(nn.Module):
    """Eq. 11: sequential slot-by-slot refinement with optional shared-context attention."""

    def __init__(self, cfg: DFly2Config) -> None:
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_size
        self.norm_h = ZeroCenteredRMSNorm(h, cfg.rms_norm_eps)
        self.norm_e = ZeroCenteredRMSNorm(h, cfg.rms_norm_eps)
        self.swiglu_gate = nn.Linear(2 * h, h, bias=False)
        self.swiglu_up = nn.Linear(2 * h, h, bias=False)
        self.swiglu_down = nn.Linear(h, h, bias=False)

        if cfg.use_intra_block_context_attn:
            self.n_q = cfg.num_attention_heads
            self.n_kv = cfg.num_key_value_heads
            self.head_dim = cfg.head_dim
            self.n_rep = self.n_q // self.n_kv
            self.q_proj = nn.Linear(2 * h, self.n_q * self.head_dim, bias=False)
            self.k_blk_proj = nn.Linear(h, self.n_kv * self.head_dim, bias=False)
            self.v_blk_proj = nn.Linear(h, self.n_kv * self.head_dim, bias=False)
            self.gate_proj = nn.Linear(2 * h, self.n_q, bias=False)
            self.o_proj = nn.Linear(self.n_q * self.head_dim, h, bias=False)
            # Zero-init output projection and prefix gate per DFly2 paper
            nn.init.zeros_(self.o_proj.weight)
            nn.init.zeros_(self.gate_proj.weight)

    def forward_slot(
        self,
        h_k: torch.Tensor,
        prev_emb: torch.Tensor,
        h_prefix: torch.Tensor,
        ctx_k: torch.Tensor | None = None,
        ctx_v: torch.Tensor | None = None,
        ctx_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Refine single draft slot k.

        Args:
            h_k: [B, hidden]
            prev_emb: [B, hidden] embedding of drafted token at slot k-1
            h_prefix: [B, k+1, hidden] block hidden states up to slot k
        """
        z = torch.cat((self.norm_h(h_k), self.norm_e(prev_emb)), dim=-1)
        delta = self.swiglu_down(F.silu(self.swiglu_gate(z)) * self.swiglu_up(z))
        out = h_k + delta

        if self.cfg.use_intra_block_context_attn and ctx_k is not None and ctx_v is not None:
            bsz = h_k.shape[0]
            q = self.q_proj(z).view(bsz, self.n_q, 1, self.head_dim)
            k_ctx = _repeat_kv(ctx_k, self.n_rep)
            v_ctx = _repeat_kv(ctx_v, self.n_rep)
            ctx_attn = F.scaled_dot_product_attention(
                q, k_ctx, v_ctx, attn_mask=ctx_valid_mask, is_causal=False
            )

            k_pre = _repeat_kv(
                self.k_blk_proj(h_prefix)
                .view(bsz, -1, self.n_kv, self.head_dim)
                .transpose(1, 2),
                self.n_rep,
            )
            v_pre = _repeat_kv(
                self.v_blk_proj(h_prefix)
                .view(bsz, -1, self.n_kv, self.head_dim)
                .transpose(1, 2),
                self.n_rep,
            )
            pre_attn = F.scaled_dot_product_attention(q, k_pre, v_pre, is_causal=False)
            g = torch.sigmoid(self.gate_proj(z)).view(bsz, self.n_q, 1, 1)
            combined = (ctx_attn + g * pre_attn).reshape(bsz, self.n_q * self.head_dim)
            out = out + self.o_proj(combined)

        return out


class DFly2Drafter(nn.Module):
    """Complete GQA-adapted DFly2 block-parallel drafter."""

    def __init__(self, cfg: DFly2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.mask_emb = nn.Parameter(torch.zeros(cfg.gamma, cfg.hidden_size))
        nn.init.normal_(self.mask_emb, mean=0.0, std=0.02)

        if cfg.use_last_hidden_injection:
            self.inj_norm_emb = ZeroCenteredRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.inj_norm_hid = ZeroCenteredRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.inj_proj = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False)
            self.inj_gate = nn.Parameter(torch.zeros(cfg.hidden_size))

        self.layers = nn.ModuleList([DFly2Layer(cfg) for _ in range(cfg.num_layers)])
        self.correction = (
            IntraBlockCorrection(cfg) if cfg.use_intra_block_correction else None
        )

    def forward_block(
        self,
        anchor_emb: torch.Tensor,
        last_hidden: torch.Tensor | None,
        ctx_ks: Sequence[torch.Tensor],
        ctx_vs: Sequence[torch.Tensor],
        cos_blk: torch.Tensor,
        sin_blk: torch.Tensor,
        ctx_valid_masks: Sequence[torch.Tensor | None] | None = None,
    ) -> torch.Tensor:
        """Run parallel block forward pass returning hidden states [B, 1 + gamma, hidden]."""
        bsz = anchor_emb.shape[0]
        if self.cfg.use_last_hidden_injection and last_hidden is not None:
            fused = torch.cat(
                (self.inj_norm_emb(anchor_emb), self.inj_norm_hid(last_hidden)), dim=-1
            )
            anchor = anchor_emb + self.inj_gate.to(anchor_emb.dtype) * self.inj_proj(fused)
        else:
            anchor = anchor_emb

        masks = self.mask_emb.unsqueeze(0).expand(bsz, -1, -1).to(anchor.dtype)
        h = torch.cat((anchor.unsqueeze(1), masks), dim=1)

        for i, layer in enumerate(self.layers):
            vmask = None if ctx_valid_masks is None else ctx_valid_masks[i]
            h = layer(h, ctx_ks[i], ctx_vs[i], cos_blk, sin_blk, vmask)
        return h


def lk_dpace_loss(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
) -> torch.Tensor:
    """LK distillation loss + D-PACE slot weighting (DFly2 Eq. 12).

    Args:
        draft_logits: [B, gamma, V]
        target_logits: [B, gamma, V]
    """
    p = F.softmax(target_logits.float(), dim=-1)
    log_p = F.log_softmax(target_logits.float(), dim=-1)
    q = F.softmax(draft_logits.float(), dim=-1)
    log_q = F.log_softmax(draft_logits.float(), dim=-1)

    # Overlap / acceptance probability per slot: sum_v min(p_v, q_v)
    overlap = torch.minimum(p, q).sum(dim=-1)  # [B, gamma]
    tv = 1.0 - overlap                         # [B, gamma]
    kl = (p * (log_p - log_q)).sum(dim=-1)     # [B, gamma]

    # LK loss mixes KL and TV using overlap (stop-gradient on weight)
    lam = overlap.detach().clamp(0.0, 1.0)
    slot_loss = lam * kl + (1.0 - lam) * tv    # [B, gamma]

    # D-PACE weights: expected remaining accepted length from slot k onward (no grad)
    with torch.no_grad():
        gamma = overlap.shape[1]
        # Survival probability up to slot k
        surv = torch.ones_like(overlap)
        for k in range(1, gamma):
            surv[:, k] = surv[:, k - 1] * overlap[:, k - 1]
        # Remaining expected accepted tokens from k onward
        w = torch.zeros_like(overlap)
        running = torch.zeros_like(overlap[:, 0])
        for k in reversed(range(gamma)):
            running = running + surv[:, k]
            w[:, k] = running
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    return (w * slot_loss).sum(dim=-1).mean()
