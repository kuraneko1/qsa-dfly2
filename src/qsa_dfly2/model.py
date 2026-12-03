"""PyTorch reference implementation of GQA-adapted DFly2 for Qwen3.8-27B QSA.

Key differences from the original MLA+MoE DFly2 paper (arXiv:2611.34776):
- Directly reads the paired target QSA layer's GQA K/V cache (no MLA up-projection).
- Reuses the 4-token block Top-K indices selected by QSAIndexer at row A-1.
- Uses Dense SwiGLU FFN initialized from the paired target QSA layers.
- Aligns AttentiveCorrection (zero-init tanh gate, block_kv_in="hidden", q_in target copy)
  and Chunked LK + D-PACE (alpha=0.5 smoothing floor) with Tencent/AngelSpec.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

MAX_BLOCK_SLOTS = 16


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
    context_corr_layer_idx: int = -1
    mtp_fusion_mode: str = "slot0"
    causal_attn: bool = False
    inj_gate_init: float = 0.0
    block_gate_bias_init: float = 0.0
    enable_confidence_head: bool = False
    confidence_detach: bool = True
    confidence_semantics: str = "conditional"

    def __post_init__(self) -> None:
        if not self.paired_layers:
            raise ValueError("paired_layers must contain at least one layer index")
        if self.context_corr_layer_idx < 0 or self.context_corr_layer_idx >= len(self.paired_layers):
            self.context_corr_layer_idx = len(self.paired_layers) - 1
        if self.mtp_fusion_mode not in ("slot0", "slot1", "broadcast"):
            raise ValueError(
                f"mtp_fusion_mode must be 'slot0', 'slot1', or 'broadcast', got {self.mtp_fusion_mode!r}"
            )
        if self.confidence_semantics not in ("conditional", "cumulative"):
            raise ValueError(
                f"confidence_semantics must be 'conditional' or 'cumulative', got {self.confidence_semantics!r}"
            )
        if self.gamma < 1 or self.gamma > MAX_BLOCK_SLOTS - 1:
            raise ValueError(f"gamma must be in [1, {MAX_BLOCK_SLOTS - 1}], got {self.gamma}")

    @property
    def num_layers(self) -> int:
        return len(self.paired_layers)

    def checkpoint_metadata(self) -> dict[str, str]:
        """Build safetensors string metadata describing topology and training semantics."""
        return {
            "paired_layers": ",".join(str(x) for x in self.paired_layers),
            "gamma": str(self.gamma),
            "context_corr_layer_idx": str(self.context_corr_layer_idx),
            "mtp_fusion_mode": self.mtp_fusion_mode,
            "causal_attn": "true" if self.causal_attn else "false",
            "enable_confidence_head": "true" if self.enable_confidence_head else "false",
            "confidence_semantics": self.confidence_semantics,
            "confidence_input_norm": "l2" if self.enable_confidence_head else "none",
        }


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


def _gqa_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None,
    n_kv: int,
    n_rep: int,
) -> torch.Tensor:
    """Run GQA SDPA via query-head folding so fused BF16 kernels run without KV expansion."""
    bsz, _, l_q, head_dim = q.shape
    if n_rep > 1 and (
        attn_mask is None
        or (attn_mask.ndim == 4 and attn_mask.shape[1] == 1 and attn_mask.shape[2] in (1, l_q))
    ):
        q_folded = q.reshape(bsz, n_kv, n_rep * l_q, head_dim)
        if attn_mask is not None and attn_mask.shape[2] == l_q and l_q > 1:
            attn_mask = attn_mask.repeat(1, 1, n_rep, 1)
        out = F.scaled_dot_product_attention(
            q_folded, k, v, attn_mask=attn_mask, is_causal=False, enable_gqa=False
        )
        return out.reshape(bsz, n_kv * n_rep, l_q, head_dim)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, is_causal=False, enable_gqa=(n_rep > 1)
    )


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

        q = self.q_norm(q).transpose(1, 2)
        k_blk = self.k_norm(k_blk).transpose(1, 2)
        v_blk = v_blk.transpose(1, 2)

        q = apply_partial_rope(q, cos_blk, sin_blk, self.cfg.rope_dim)
        k_blk = apply_partial_rope(k_blk, cos_blk, sin_blk, self.cfg.rope_dim)

        k_all = torch.cat((ctx_k, k_blk), dim=2)
        v_all = torch.cat((ctx_v, v_blk), dim=2)

        attn_mask = None
        if self.cfg.causal_attn:
            ctx_len = ctx_k.shape[2]
            if ctx_valid_mask is not None:
                ctx_mask = ctx_valid_mask.expand(bsz, 1, l_blk, ctx_len)
            else:
                ctx_mask = torch.ones(
                    bsz, 1, l_blk, ctx_len, dtype=torch.bool, device=h_blk.device
                )
            q_idx = torch.arange(l_blk, device=h_blk.device).unsqueeze(1)
            k_idx = torch.arange(l_blk, device=h_blk.device).unsqueeze(0)
            blk_causal = (k_idx <= q_idx).view(1, 1, l_blk, l_blk).expand(bsz, 1, l_blk, l_blk)
            attn_mask = torch.cat((ctx_mask, blk_causal), dim=-1)
        elif ctx_valid_mask is not None:
            blk_valid = torch.ones(
                bsz, 1, 1, l_blk, dtype=torch.bool, device=h_blk.device
            )
            attn_mask = torch.cat((ctx_valid_mask, blk_valid), dim=-1)

        out = _gqa_sdpa(q, k_all, v_all, attn_mask, self.n_kv, self.n_rep)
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
    """Eq. 11 aligned with AngelSpec AttentiveCorrection.

    - SwiGLU refinement from [norm(h_k); norm(e_{y_{k-1}})].
    - Context cross-attention over shared target GQA K/V with q_in initialized from
      the paired layer's q_proj on the hidden half (zeros on embed half).
    - Block prefix attention with block_kv_in="hidden" (fixed once backbone finishes)
      and zero-initialized tanh per-head gate: tanh(a[slot] + w . z_k).
    - Supports both parallel teacher-forced training (forward_parallel) and
      slot-by-slot serving (forward_slot).
    """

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
            self.q_norm = ZeroCenteredRMSNorm(self.head_dim, cfg.rms_norm_eps)
            self.k_blk_proj = nn.Linear(h, self.n_kv * self.head_dim, bias=False)
            self.v_blk_proj = nn.Linear(h, self.n_kv * self.head_dim, bias=False)
            self.k_blk_norm = ZeroCenteredRMSNorm(self.head_dim, cfg.rms_norm_eps)
            self.block_gate = nn.Linear(2 * h, self.n_q, bias=False)
            self.block_gate_bias = nn.Parameter(
                torch.full((self.n_q, MAX_BLOCK_SLOTS), float(cfg.block_gate_bias_init))
            )
            self.o_proj = nn.Linear(self.n_q * self.head_dim, h, bias=False)
            nn.init.zeros_(self.o_proj.weight)
            nn.init.zeros_(self.block_gate.weight)

    @torch.no_grad()
    def init_from_paired_attention(self, attn: DFly2GQAAttention) -> None:
        """Initialize q_proj (hidden half), k/v_blk_proj, and norms from paired attention."""
        if not self.cfg.use_intra_block_context_attn:
            return
        h = self.cfg.hidden_size
        self.q_proj.weight.zero_()
        if attn.cfg.attn_output_gate:
            w_q = attn.q_proj.weight.view(self.n_q, 2, self.head_dim, h)[:, 0]
            self.q_proj.weight[:, :h].copy_(w_q.reshape(self.n_q * self.head_dim, h))
        else:
            self.q_proj.weight[:, :h].copy_(attn.q_proj.weight)
        self.q_norm.weight.copy_(attn.q_norm.weight)
        self.k_blk_proj.weight.copy_(attn.k_proj.weight)
        self.v_blk_proj.weight.copy_(attn.v_proj.weight)
        self.k_blk_norm.weight.copy_(attn.k_norm.weight)

    def precompute_block_kv(
        self, h_blk: torch.Tensor, cos_blk: torch.Tensor, sin_blk: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute block K/V once from backbone hidden states (block_kv_in='hidden')."""
        bsz, l_blk, _ = h_blk.shape
        k_pre = self.k_blk_proj(h_blk).view(bsz, l_blk, self.n_kv, self.head_dim)
        v_pre = self.v_blk_proj(h_blk).view(bsz, l_blk, self.n_kv, self.head_dim)
        k_pre = self.k_blk_norm(k_pre).transpose(1, 2)
        v_pre = v_pre.transpose(1, 2)
        k_pre = apply_partial_rope(k_pre, cos_blk, sin_blk, self.cfg.rope_dim)
        return _repeat_kv(k_pre, self.n_rep), _repeat_kv(v_pre, self.n_rep)

    def forward_parallel(
        self,
        h_blk: torch.Tensor,
        prev_embs: torch.Tensor,
        cos_blk: torch.Tensor,
        sin_blk: torch.Tensor,
        ctx_k: torch.Tensor | None = None,
        ctx_v: torch.Tensor | None = None,
        ctx_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Teacher-forced parallel correction for draft slots 1..gamma during training."""
        bsz, l_blk, _ = h_blk.shape
        gamma = l_blk - 1
        h_slots = h_blk[:, 1:]
        z = torch.cat((self.norm_h(h_slots), self.norm_e(prev_embs)), dim=-1)
        out = h_slots + self.swiglu_down(F.silu(self.swiglu_gate(z)) * self.swiglu_up(z))

        if self.cfg.use_intra_block_context_attn and ctx_k is not None and ctx_v is not None:
            q = self.q_proj(z).view(bsz, gamma, self.n_q, self.head_dim)
            q = self.q_norm(q).transpose(1, 2)
            q = apply_partial_rope(
                q, cos_blk[:, :, 1:], sin_blk[:, :, 1:], self.cfg.rope_dim
            )

            ctx_attn = _gqa_sdpa(q, ctx_k, ctx_v, ctx_valid_mask, self.n_kv, self.n_rep)

            k_pre, v_pre = self.precompute_block_kv(h_blk, cos_blk, sin_blk)
            q_idx = torch.arange(1, l_blk, device=h_blk.device).unsqueeze(1)
            k_idx = torch.arange(0, l_blk, device=h_blk.device).unsqueeze(0)
            pre_mask = k_idx <= q_idx
            pre_attn = F.scaled_dot_product_attention(
                q, k_pre, v_pre, attn_mask=pre_mask, is_causal=False
            )

            gate_lin = self.block_gate(z).transpose(1, 2)
            gate_bias = self.block_gate_bias[:, 1 : 1 + gamma].unsqueeze(0)
            g = torch.tanh(gate_lin + gate_bias).unsqueeze(-1)

            combined = (ctx_attn + g * pre_attn).transpose(1, 2).reshape(
                bsz, gamma, self.n_q * self.head_dim
            )
            out = out + self.o_proj(combined)
        return out

    def forward_slot(
        self,
        slot_idx: int,
        h_k: torch.Tensor,
        prev_emb: torch.Tensor,
        cos_k: torch.Tensor,
        sin_k: torch.Tensor,
        k_pre_rep: torch.Tensor | None = None,
        v_pre_rep: torch.Tensor | None = None,
        ctx_k: torch.Tensor | None = None,
        ctx_v: torch.Tensor | None = None,
        ctx_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Refine single draft slot k (1 <= slot_idx <= gamma) at serving time."""
        z = torch.cat((self.norm_h(h_k), self.norm_e(prev_emb)), dim=-1)
        out = h_k + self.swiglu_down(F.silu(self.swiglu_gate(z)) * self.swiglu_up(z))

        if (
            self.cfg.use_intra_block_context_attn
            and ctx_k is not None
            and ctx_v is not None
            and k_pre_rep is not None
            and v_pre_rep is not None
        ):
            bsz = h_k.shape[0]
            q = self.q_proj(z).view(bsz, 1, self.n_q, self.head_dim)
            q = self.q_norm(q).transpose(1, 2)
            q = apply_partial_rope(q, cos_k, sin_k, self.cfg.rope_dim)

            ctx_attn = _gqa_sdpa(q, ctx_k, ctx_v, ctx_valid_mask, self.n_kv, self.n_rep)
            pre_attn = F.scaled_dot_product_attention(
                q,
                k_pre_rep[:, :, : slot_idx + 1],
                v_pre_rep[:, :, : slot_idx + 1],
                is_causal=False,
            )
            g = torch.tanh(
                self.block_gate(z) + self.block_gate_bias[:, slot_idx].unsqueeze(0)
            ).view(bsz, self.n_q, 1, 1)
            combined = (ctx_attn + g * pre_attn).reshape(bsz, self.n_q * self.head_dim)
            out = out + self.o_proj(combined)
        return out


class AcceptRatePredictor(nn.Module):
    """Per-position acceptance-probability head (L2-normalized hidden input, zero-initialized projection)."""

    def __init__(self, hidden_size: int, rms_norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.rms_norm_eps = float(rms_norm_eps)
        self.proj = nn.Linear(int(hidden_size), 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = F.normalize(features.float(), p=2, dim=-1, eps=self.rms_norm_eps)
        return self.proj(x.to(self.proj.weight.dtype)).squeeze(-1)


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
            self.inj_gate = nn.Parameter(
                torch.full((cfg.hidden_size,), float(cfg.inj_gate_init))
            )
            self.inj_mask_gate = (
                nn.Parameter(torch.full((cfg.hidden_size,), float(cfg.inj_gate_init)))
                if cfg.mtp_fusion_mode == "broadcast"
                else None
            )
        else:
            self.inj_mask_gate = None

        self.layers = nn.ModuleList([DFly2Layer(cfg) for _ in range(cfg.num_layers)])
        self.correction = (
            IntraBlockCorrection(cfg) if cfg.use_intra_block_correction else None
        )
        self.confidence_head = (
            AcceptRatePredictor(cfg.hidden_size, rms_norm_eps=cfg.rms_norm_eps)
            if cfg.enable_confidence_head
            else None
        )

    @torch.no_grad()
    def init_mtp_fusion_from_target(
        self,
        pre_fc_norm_emb_weight: torch.Tensor,
        pre_fc_norm_hid_weight: torch.Tensor,
        fc_weight: torch.Tensor,
    ) -> None:
        """Copy Qwen3.8-27B's trained MTP fusion weights into slot-0 hidden injection."""
        if not self.cfg.use_last_hidden_injection:
            return
        self.inj_norm_emb.weight.copy_(pre_fc_norm_emb_weight)
        self.inj_norm_hid.weight.copy_(pre_fc_norm_hid_weight)
        self.inj_proj.weight.copy_(fc_weight)

    @torch.no_grad()
    def wakeup_dead_gates(
        self,
        inj_gate_init: float = 0.25,
        block_gate_bias_init: float = 0.25,
        threshold: float = 0.05,
    ) -> dict[str, bool]:
        """Revive collapsed near-zero gates on warm-start checkpoints while preserving learned channel signs."""

        def _wakeup_tensor(t: torch.Tensor, target: float) -> bool:
            rms = float(t.detach().float().pow(2).mean().sqrt().item())
            if rms >= threshold:
                return False
            if rms > 1e-4:
                t.mul_(float(target) / rms)
            else:
                t.fill_(float(target))
            return True

        woken: dict[str, bool] = {}
        if self.cfg.use_last_hidden_injection and inj_gate_init != 0.0:
            woken["inj_gate"] = _wakeup_tensor(self.inj_gate.data, inj_gate_init)
            if self.inj_mask_gate is not None:
                woken["inj_mask_gate"] = _wakeup_tensor(self.inj_mask_gate.data, inj_gate_init)
        if (
            self.correction is not None
            and self.cfg.use_intra_block_context_attn
            and block_gate_bias_init != 0.0
        ):
            active_bias = self.correction.block_gate_bias.data[:, 1 : 1 + self.cfg.gamma]
            woken["block_gate_bias"] = _wakeup_tensor(active_bias, block_gate_bias_init)
        return woken

    @torch.no_grad()
    def weight_health_stats(self) -> dict[str, float]:
        """Return RMS diagnostics for gating and correction weights (active block slots only)."""

        def _rms(t: torch.Tensor) -> float:
            return round(float(t.detach().float().pow(2).mean().sqrt().item()), 6)

        stats: dict[str, float] = {"mask_emb_rms": _rms(self.mask_emb)}
        if self.cfg.use_last_hidden_injection:
            stats["inj_gate_rms"] = _rms(self.inj_gate)
            stats["inj_gate_mean"] = round(float(self.inj_gate.detach().float().mean().item()), 6)
            if self.inj_mask_gate is not None:
                stats["inj_mask_gate_rms"] = _rms(self.inj_mask_gate)
        if self.correction is not None:
            stats["corr_swiglu_down_rms"] = _rms(self.correction.swiglu_down.weight)
            if self.cfg.use_intra_block_context_attn:
                active_bias = self.correction.block_gate_bias[:, 1 : 1 + self.cfg.gamma]
                stats["block_gate_tanh_rms"] = _rms(torch.tanh(active_bias))
                stats["corr_o_proj_rms"] = _rms(self.correction.o_proj.weight)
        return stats

    def predict_confidence(self, draft_h: torch.Tensor) -> torch.Tensor | None:
        """Predict per-slot acceptance logits from draft hidden states."""
        if self.confidence_head is None:
            return None
        feat = draft_h.detach() if self.cfg.confidence_detach else draft_h
        return self.confidence_head(feat.to(self.confidence_head.proj.weight.dtype))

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
        masks = self.mask_emb.unsqueeze(0).expand(bsz, -1, -1).to(anchor_emb.dtype)
        anchor = anchor_emb
        if self.cfg.use_last_hidden_injection and last_hidden is not None:
            fused = self.inj_proj(
                torch.cat((self.inj_norm_emb(anchor_emb), self.inj_norm_hid(last_hidden)), dim=-1)
            )
            mode = self.cfg.mtp_fusion_mode
            if mode == "slot0":
                anchor = anchor_emb + self.inj_gate.to(anchor_emb.dtype) * fused
            elif mode == "slot1":
                delta_s1 = (self.inj_gate.to(anchor_emb.dtype) * fused).unsqueeze(1)
                masks = torch.cat((masks[:, :1] + delta_s1, masks[:, 1:]), dim=1)
            elif mode == "broadcast":
                anchor = anchor_emb + self.inj_gate.to(anchor_emb.dtype) * fused
                assert self.inj_mask_gate is not None
                masks = masks + (self.inj_mask_gate.to(anchor_emb.dtype) * fused).unsqueeze(1)

        h = torch.cat((anchor.unsqueeze(1), masks), dim=1)

        for i, layer in enumerate(self.layers):
            vmask = None if ctx_valid_masks is None else ctx_valid_masks[i]
            h = layer(h, ctx_ks[i], ctx_vs[i], cos_blk, sin_blk, vmask)
        return h

    def forward(
        self,
        anchor_emb: torch.Tensor,
        last_hidden: torch.Tensor | None,
        ctx_ks: Sequence[torch.Tensor],
        ctx_vs: Sequence[torch.Tensor],
        cos_blk: torch.Tensor,
        sin_blk: torch.Tensor,
        ctx_valid_masks: Sequence[torch.Tensor | None] | None = None,
        prev_embs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Full compiled entry point: forward_block + parallel hidden correction."""
        h_blk = self.forward_block(anchor_emb, last_hidden, ctx_ks, ctx_vs, cos_blk, sin_blk, ctx_valid_masks)
        if prev_embs is not None and self.correction is not None:
            ci = min(self.cfg.context_corr_layer_idx, len(ctx_ks) - 1)
            corr_vmask = None if ctx_valid_masks is None else ctx_valid_masks[ci]
            return self.correction.forward_parallel(
                h_blk, prev_embs, cos_blk, sin_blk,
                ctx_k=ctx_ks[ci], ctx_v=ctx_vs[ci], ctx_valid_mask=corr_vmask,
            )
        return h_blk[:, 1:]

    @torch.no_grad()
    def rollout_autoregressive(
        self,
        anchor_emb: torch.Tensor,
        last_hidden: torch.Tensor | None,
        ctx_ks: Sequence[torch.Tensor],
        ctx_vs: Sequence[torch.Tensor],
        cos_blk: torch.Tensor,
        sin_blk: torch.Tensor,
        emb_w: torch.Tensor,
        lm_head_weight: torch.Tensor,
        target_norm: nn.Module | None = None,
        ctx_valid_masks: Sequence[torch.Tensor | None] | None = None,
        draft_vocab_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """True serving-time autoregressive rollout over slots 1..gamma using drafter's own tokens."""
        h_blk = self.forward_block(
            anchor_emb, last_hidden, ctx_ks, ctx_vs, cos_blk, sin_blk, ctx_valid_masks
        )
        dmask = None if draft_vocab_mask is None else draft_vocab_mask.to(lm_head_weight.device)

        def _greedy_tok(h_states: torch.Tensor) -> torch.Tensor:
            hn = target_norm(h_states) if target_norm is not None else h_states
            logits = F.linear(hn.to(lm_head_weight.dtype), lm_head_weight).float()
            if dmask is not None:
                logits = logits.masked_fill(~dmask, float("-inf"))
            return logits.argmax(dim=-1)

        if self.correction is None:
            draft_h_ar = h_blk[:, 1:]
            pred_ids = _greedy_tok(draft_h_ar)
        else:
            if self.cfg.use_intra_block_context_attn:
                ci = min(self.cfg.context_corr_layer_idx, len(ctx_ks) - 1)
                corr_k = ctx_ks[ci]
                corr_v = ctx_vs[ci]
                corr_vmask = None if ctx_valid_masks is None else ctx_valid_masks[ci]
                k_pre_rep, v_pre_rep = self.correction.precompute_block_kv(h_blk, cos_blk, sin_blk)
            else:
                corr_k = corr_v = corr_vmask = k_pre_rep = v_pre_rep = None

            h_list: list[torch.Tensor] = []
            tok_list: list[torch.Tensor] = []
            prev_tok: torch.Tensor | None = None
            for slot_idx in range(1, 1 + self.cfg.gamma):
                prev_emb = anchor_emb if slot_idx == 1 else F.embedding(prev_tok, emb_w)
                h_s = self.correction.forward_slot(
                    slot_idx=slot_idx,
                    h_k=h_blk[:, slot_idx],
                    prev_emb=prev_emb,
                    cos_k=cos_blk[:, :, slot_idx : slot_idx + 1],
                    sin_k=sin_blk[:, :, slot_idx : slot_idx + 1],
                    k_pre_rep=k_pre_rep,
                    v_pre_rep=v_pre_rep,
                    ctx_k=corr_k,
                    ctx_v=corr_v,
                    ctx_valid_mask=corr_vmask,
                )
                prev_tok = _greedy_tok(h_s)
                h_list.append(h_s)
                tok_list.append(prev_tok)
            draft_h_ar = torch.stack(h_list, dim=1)
            pred_ids = torch.stack(tok_list, dim=1)

        conf_logits = self.predict_confidence(draft_h_ar)
        conf_probs = None if conf_logits is None else torch.sigmoid(conf_logits.float())
        return draft_h_ar, pred_ids, conf_probs


def dpace_position_weights(
    slot_probs: torch.Tensor, alpha: float = 0.5
) -> torch.Tensor:
    """D-PACE adaptive per-position weights (arXiv:2605.18810 §3.3): q_tilde = alpha + (1 - alpha) * q."""
    with torch.no_grad():
        q_tilde = alpha + (1.0 - alpha) * slot_probs.float().clamp(0.0, 1.0)
        cum = torch.cumprod(q_tilde, dim=-1)
        rev_sum = torch.cumsum(cum.flip(dims=[-1]), dim=-1).flip(dims=[-1])
        w = rev_sum / rev_sum.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return w


def lk_dpace_loss(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    target_ids: torch.Tensor | None = None,
    dpace_alpha: float = 0.5,
) -> torch.Tensor:
    """LK distillation loss + D-PACE slot weighting (DFly2 Eq. 12)."""
    p = F.softmax(target_logits.float(), dim=-1)
    log_p = F.log_softmax(target_logits.float(), dim=-1)
    q = F.softmax(draft_logits.float(), dim=-1)
    log_q = F.log_softmax(draft_logits.float(), dim=-1)

    overlap = torch.minimum(p, q).sum(dim=-1)
    tv = 1.0 - overlap
    kl = (p * (log_p - log_q)).sum(dim=-1)

    # DFly2 Eq. (12) / LK §4.2 / AngelSpec: heavy KL at low overlap, smooth shift to TV at high overlap
    accept = overlap.detach().float().clamp(0.0, 1.0)
    kl_w = torch.exp(-3.0 * accept)
    slot_loss = kl_w * kl + (1.0 - kl_w) * tv

    if target_ids is not None:
        ce = F.cross_entropy(
            draft_logits.float().reshape(-1, draft_logits.shape[-1]),
            target_ids.reshape(-1),
            reduction="none",
        ).reshape_as(overlap)
        dpace_p = torch.exp(-ce.detach())
    else:
        dpace_p = overlap.detach()

    w = dpace_position_weights(dpace_p, alpha=dpace_alpha)
    return (w * slot_loss).sum(dim=-1).mean()


def chunked_lk_dpace_loss(
    draft_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_norm: nn.Module | None = None,
    target_ids: torch.Tensor | None = None,
    chunk_blocks: int = 16,
    dpace_alpha: float = 0.5,
) -> torch.Tensor:
    """Memory-efficient chunked LK + D-PACE loss for large vocab (V=248,320)."""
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
        chunk_loss = lk_dpace_loss(d_logits, t_logits, target_ids=t_ids, dpace_alpha=dpace_alpha)
        total_loss = total_loss + chunk_loss * ((end - start) / n_blocks)
    return total_loss
