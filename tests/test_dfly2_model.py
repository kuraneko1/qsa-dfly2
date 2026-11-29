"""CPU smoke tests for GQA-adapted DFly2Drafter and Chunked LK+D-PACE loss."""

import torch

from qsa_dfly2.model import (
    DFly2Config,
    DFly2Drafter,
    ZeroCenteredRMSNorm,
    chunked_lk_dpace_loss,
    lk_dpace_loss,
)


def test_forward_block_and_correction_parity():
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
    model.correction.init_from_paired_attention(model.layers[-1].self_attn)
    bsz, l_blk, m_ctx = 2, 1 + cfg.gamma, 32

    anchor_emb = torch.randn(bsz, cfg.hidden_size)
    last_hidden = torch.randn(bsz, cfg.hidden_size)
    ctx_ks = [torch.randn(bsz, cfg.num_key_value_heads, m_ctx, cfg.head_dim) for _ in range(cfg.num_layers)]
    ctx_vs = [torch.randn(bsz, cfg.num_key_value_heads, m_ctx, cfg.head_dim) for _ in range(cfg.num_layers)]
    cos_blk = torch.ones(bsz, 1, l_blk, cfg.rope_dim)
    sin_blk = torch.zeros(bsz, 1, l_blk, cfg.rope_dim)

    h = model.forward_block(anchor_emb, last_hidden, ctx_ks, ctx_vs, cos_blk, sin_blk)
    assert h.shape == (bsz, l_blk, cfg.hidden_size)

    # Verify parallel teacher-forced correction matches slot-by-slot serving correction
    prev_embs = torch.randn(bsz, cfg.gamma, cfg.hidden_size)
    h_par = model.correction.forward_parallel(
        h, prev_embs, cos_blk, sin_blk, ctx_k=ctx_ks[-1], ctx_v=ctx_vs[-1]
    )
    assert h_par.shape == (bsz, cfg.gamma, cfg.hidden_size)

    k_pre_rep, v_pre_rep = model.correction.precompute_block_kv(h, cos_blk, sin_blk)
    for slot_idx in range(1, l_blk):
        h_slot = model.correction.forward_slot(
            slot_idx=slot_idx,
            h_k=h[:, slot_idx],
            prev_emb=prev_embs[:, slot_idx - 1],
            cos_k=cos_blk[:, :, slot_idx : slot_idx + 1],
            sin_k=sin_blk[:, :, slot_idx : slot_idx + 1],
            k_pre_rep=k_pre_rep,
            v_pre_rep=v_pre_rep,
            ctx_k=ctx_ks[-1],
            ctx_v=ctx_vs[-1],
        )
        assert torch.allclose(h_slot, h_par[:, slot_idx - 1], atol=1e-5)


def test_chunked_lk_dpace_loss_backprop():
    n_blocks, gamma, hidden, vocab = 6, 5, 64, 128
    draft_h = torch.randn(n_blocks, gamma, hidden, requires_grad=True)
    teacher_h = torch.randn(n_blocks, gamma, hidden)
    lm_head = torch.randn(vocab, hidden)
    norm = ZeroCenteredRMSNorm(hidden)
    target_ids = torch.randint(0, vocab, (n_blocks, gamma))

    loss = chunked_lk_dpace_loss(
        draft_h, teacher_h, lm_head, target_norm=norm, target_ids=target_ids, chunk_blocks=2
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert draft_h.grad is not None
    assert torch.isfinite(draft_h.grad).all()
