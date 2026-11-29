"""CPU smoke tests for GQA-adapted DFly2Drafter and LK+D-PACE loss."""

import torch

from qsa_dfly2.model import DFly2Config, DFly2Drafter, lk_dpace_loss


def test_forward_block_and_correction_shapes():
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
    model = DFly2Drafter(cfg)
    bsz, l_blk, m_ctx = 2, 1 + cfg.gamma, 32

    anchor_emb = torch.randn(bsz, cfg.hidden_size)
    last_hidden = torch.randn(bsz, cfg.hidden_size)
    ctx_ks = [torch.randn(bsz, cfg.num_key_value_heads, m_ctx, cfg.head_dim) for _ in range(cfg.num_layers)]
    ctx_vs = [torch.randn(bsz, cfg.num_key_value_heads, m_ctx, cfg.head_dim) for _ in range(cfg.num_layers)]
    cos_blk = torch.ones(bsz, 1, l_blk, cfg.rope_dim)
    sin_blk = torch.zeros(bsz, 1, l_blk, cfg.rope_dim)

    h = model.forward_block(anchor_emb, last_hidden, ctx_ks, ctx_vs, cos_blk, sin_blk)
    assert h.shape == (bsz, l_blk, cfg.hidden_size)

    # Test slot-1 intra-block correction
    h1_corr = model.correction.forward_slot(
        h[:, 1],
        prev_emb=anchor_emb,
        h_prefix=h[:, :2],
        ctx_k=ctx_ks[-1],
        ctx_v=ctx_vs[-1],
    )
    assert h1_corr.shape == (bsz, cfg.hidden_size)


def test_lk_dpace_loss_backprop():
    draft_logits = torch.randn(2, 5, 128, requires_grad=True)
    target_logits = torch.randn(2, 5, 128)
    loss = lk_dpace_loss(draft_logits, target_logits)
    assert torch.isfinite(loss)
    loss.backward()
    assert draft_logits.grad is not None
    assert torch.isfinite(draft_logits.grad).all()
