"""CPU unit tests for Phase 6 AngelSpec-parity DFly2 upgrades."""

from __future__ import annotations

import argparse
import importlib
import math
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import gen_domain_think_vllm as gdt  # noqa: E402
from qsa_dfly2 import data_v2 as dv  # noqa: E402
from qsa_dfly2.fast_ops import (  # noqa: E402
    ar_greedy_chain_metrics,
    fast_chunked_lk_dpace_loss,
)
from qsa_dfly2.model import (  # noqa: E402
    DFly2Config,
    DFly2Drafter,
    ZeroCenteredRMSNorm,
    _gqa_sdpa,
)
from qsa_dfly2.optim import (  # noqa: E402
    MasterWeightMuonAdamW,
    adjust_lr_for_muon,
    build_new_module_lr_scales,
    is_muon_matrix,
    zeropower_via_newtonschulz5,
)
from train_dfly2 import save_weights  # noqa: E402
from train_dfly2_online import (  # noqa: E402
    MasterWeightAdamW,
    build_dfly2_config_from_args,
    build_optimizer_param_groups,
    build_resume_fingerprint,
    clip_and_step_optimizer,
    compute_ar_confidence_loss,
    load_drafter_warmstart,
    normalize_resume_fingerprint,
)


def _tiny_cfg(**overrides) -> DFly2Config:
    base = dict(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rope_dim=4,
        paired_layers=(0, 1, 2),
        gamma=4,
    )
    base.update(overrides)
    return DFly2Config(**base)


def test_newton_schulz5_orthogonalizes_tall_and_wide_matrices() -> None:
    torch.manual_seed(0)
    tall = torch.randn(16, 8)
    u_tall = zeropower_via_newtonschulz5(tall, steps=5, dtype=torch.float32)
    gram_tall = u_tall.T @ u_tall
    assert gram_tall.shape == (8, 8)
    assert torch.allclose(gram_tall, torch.eye(8), atol=0.35)

    wide = torch.randn(8, 16)
    u_wide = zeropower_via_newtonschulz5(wide, steps=5, dtype=torch.float32)
    gram_wide = u_wide @ u_wide.T
    assert gram_wide.shape == (8, 8)
    assert torch.allclose(gram_wide, torch.eye(8), atol=0.35)

    assert math.isclose(adjust_lr_for_muon(5e-4, (100, 400)), 5e-4 * 20.0 * 0.2, rel_tol=1e-6)
    with pytest.raises(ValueError):
        zeropower_via_newtonschulz5(torch.randn(8))


def test_muon_adamw_routing_lr_scales_bf16_underflow_and_state_roundtrip() -> None:
    torch.manual_seed(7)
    cfg = _tiny_cfg(enable_confidence_head=True, mtp_fusion_mode="broadcast")
    model = DFly2Drafter(cfg).to(dtype=torch.bfloat16)

    assert is_muon_matrix("layers.0.self_attn.q_proj.weight", model.layers[0].self_attn.q_proj.weight)
    assert not is_muon_matrix("mask_emb", model.mask_emb)
    assert not is_muon_matrix("confidence_head.proj.weight", model.confidence_head.proj.weight)
    assert not is_muon_matrix("correction.block_gate_bias", model.correction.block_gate_bias)
    assert not is_muon_matrix("inj_gate", model.inj_gate)

    lr_scales = build_new_module_lr_scales(model, new_module_lr_scale=3.0)
    assert lr_scales["inj_proj.weight"] == 3.0
    assert lr_scales["correction.o_proj.weight"] == 3.0
    assert lr_scales["confidence_head.proj.bias"] == 3.0
    assert lr_scales["layers.0.mlp.up_proj.weight"] == 1.0

    opt = MasterWeightMuonAdamW(model, lr=5e-4, lr_scales=lr_scales, weight_decay=0.01, muon_weight_decay=0.1)
    idx_by_name = {n: i for i, n in enumerate(opt._param_names)}
    backbone_before = model.layers[0].self_attn.q_proj.weight.detach().float().clone()
    new_proj_before = model.correction.swiglu_down.weight.detach().float().clone()
    conf_before = model.confidence_head.proj.weight.detach().float().clone()

    for name, p in model.named_parameters():
        if p.requires_grad:
            p.grad = torch.full_like(p, 0.05)

    opt.set_lr(2e-4)
    assert opt.base_lr == pytest.approx(2e-4)
    for grp in opt.param_groups:
        assert grp["lr"] == pytest.approx(2e-4 * grp["lr_scale"])

    gn, stepped = clip_and_step_optimizer(opt, model, torch.tensor(1.0), max_norm=100.0)
    assert stepped is True and gn > 0.0

    backbone_delta = (model.layers[0].self_attn.q_proj.weight.detach().float() - backbone_before).abs().max().item()
    new_proj_delta = (model.correction.swiglu_down.weight.detach().float() - new_proj_before).abs().max().item()
    conf_delta = (model.confidence_head.proj.weight.detach().float() - conf_before).abs().max().item()
    assert backbone_delta > 0.0 and conf_delta > 0.0
    assert new_proj_delta > backbone_delta * 1.5

    sd = opt.state_dict()
    assert sd["format"] == "fp32_master_muon_adamw_v1"
    for buf in sd["muon_bufs"].values():
        assert buf.device.type == "cpu"

    model2 = DFly2Drafter(cfg).to(dtype=torch.bfloat16)
    opt2 = MasterWeightMuonAdamW(model2, lr=1e-4, lr_scales=lr_scales)
    opt2.load_state_dict(sd)
    assert opt2.base_lr == pytest.approx(2e-4)
    assert torch.equal(model2.inj_gate, model.inj_gate)
    assert torch.equal(
        opt2._muon_bufs[idx_by_name["layers.0.self_attn.q_proj.weight"]],
        opt._muon_bufs[idx_by_name["layers.0.self_attn.q_proj.weight"]],
    )

    # Non-finite loss aborts step cleanly
    snap_m = opt2._master_params[0].detach().clone()
    for p in model2.parameters():
        p.grad = torch.ones_like(p)
    _, ok_nan = clip_and_step_optimizer(opt2, model2, torch.tensor(float("nan")), max_norm=1.0)
    assert ok_nan is False
    assert torch.equal(opt2._master_params[0], snap_m)


def test_gqa_causal_sdpa_and_model_features() -> None:
    torch.manual_seed(1)
    # Verify query-head folding for full-query 4D causal mask matches enable_gqa=True reference forward + backward
    b, n_kv, n_rep, l_q, kv_len, d = 2, 2, 3, 6, 14, 8
    q = torch.randn(b, n_kv * n_rep, l_q, d, requires_grad=True)
    k = torch.randn(b, n_kv, kv_len, d, requires_grad=True)
    v = torch.randn(b, n_kv, kv_len, d, requires_grad=True)
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)

    ctx_len = kv_len - l_q
    ctx_mask = torch.ones(b, 1, l_q, ctx_len, dtype=torch.bool)
    ctx_mask[0, :, :, :2] = False
    blk_causal = (torch.arange(l_q)[None, :] <= torch.arange(l_q)[:, None]).view(1, 1, l_q, l_q).expand(b, 1, l_q, l_q)
    mask = torch.cat((ctx_mask, blk_causal), dim=-1)

    out_fold = _gqa_sdpa(q, k, v, mask, n_kv=n_kv, n_rep=n_rep)
    out_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, attn_mask=mask, is_causal=False, enable_gqa=True)
    assert torch.allclose(out_fold, out_ref, atol=1e-6)
    out_fold.pow(2).sum().backward()
    out_ref.pow(2).sum().backward()
    assert torch.allclose(q.grad, q_ref.grad, atol=1e-5)
    assert torch.allclose(k.grad, k_ref.grad, atol=1e-5)
    assert torch.allclose(v.grad, v_ref.grad, atol=1e-5)

    # Check backward compatibility of default config vs new modes (5L, broadcast, causal, confidence)
    legacy_cfg = _tiny_cfg()
    legacy_m = DFly2Drafter(legacy_cfg)
    assert legacy_m.inj_mask_gate is None and legacy_m.confidence_head is None

    for mode in ("slot0", "slot1", "broadcast"):
        cfg = _tiny_cfg(
            paired_layers=(0, 1, 2, 3, 4),
            context_corr_layer_idx=4,
            gamma=6,
            mtp_fusion_mode=mode,
            causal_attn=True,
            inj_gate_init=0.25,
            block_gate_bias_init=0.25,
            enable_confidence_head=True,
        )
        m = DFly2Drafter(cfg)
        assert float(m.inj_gate.mean().item()) == pytest.approx(0.25)
        assert float(m.correction.block_gate_bias.mean().item()) == pytest.approx(0.25)
        ks = [torch.randn(2, cfg.num_key_value_heads, 12, cfg.head_dim) for _ in range(cfg.num_layers)]
        vs = [torch.randn(2, cfg.num_key_value_heads, 12, cfg.head_dim) for _ in range(cfg.num_layers)]
        cos = torch.ones(2, 1, 1 + cfg.gamma, cfg.rope_dim)
        sin = torch.zeros(2, 1, 1 + cfg.gamma, cfg.rope_dim)
        out = m(torch.randn(2, cfg.hidden_size), torch.randn(2, cfg.hidden_size), ks, vs, cos, sin, prev_embs=torch.randn(2, cfg.gamma, cfg.hidden_size))
        assert out.shape == (2, cfg.gamma, cfg.hidden_size)
        conf = m.predict_confidence(out)
        assert conf is not None and conf.shape == (2, cfg.gamma)


def test_wakeup_dead_gates_health_and_autoregressive_rollout() -> None:
    torch.manual_seed(3)
    cfg = _tiny_cfg(paired_layers=(0, 1, 2), gamma=4, enable_confidence_head=True)
    m = DFly2Drafter(cfg)
    assert m.weight_health_stats()["inj_gate_rms"] == 0.0

    woken = m.wakeup_dead_gates(inj_gate_init=0.25, block_gate_bias_init=0.30, threshold=0.05)
    assert woken["inj_gate"] is True and woken["block_gate_bias"] is True
    health = m.weight_health_stats()
    assert health["inj_gate_rms"] == pytest.approx(0.25, abs=1e-4)
    assert health["block_gate_tanh_rms"] == pytest.approx(math.tanh(0.30), abs=1e-4)

    # Calling wakeup again when gates are active must leave custom weights untouched
    with torch.no_grad():
        m.inj_gate.fill_(0.42)
    woken2 = m.wakeup_dead_gates(inj_gate_init=0.10, block_gate_bias_init=0.10, threshold=0.05)
    assert woken2["inj_gate"] is False
    assert float(m.inj_gate[0].item()) == pytest.approx(0.42)

    # Verify AR rollout parity with parallel forward when feeding the model's own drafted chain
    vocab = 48
    emb_w = torch.randn(vocab, cfg.hidden_size)
    head_w = torch.randn(vocab, cfg.hidden_size)
    norm = ZeroCenteredRMSNorm(cfg.hidden_size)
    anchor_ids = torch.randint(0, vocab, (3,))
    anchor_emb = F.embedding(anchor_ids, emb_w)
    last_h = torch.randn(3, cfg.hidden_size)
    ks = [torch.randn(3, cfg.num_key_value_heads, 10, cfg.head_dim) for _ in range(cfg.num_layers)]
    vs = [torch.randn(3, cfg.num_key_value_heads, 10, cfg.head_dim) for _ in range(cfg.num_layers)]
    cos = torch.ones(3, 1, 1 + cfg.gamma, cfg.rope_dim)
    sin = torch.zeros(3, 1, 1 + cfg.gamma, cfg.rope_dim)

    dh_ar, pred_ids, conf_probs = m.rollout_autoregressive(
        anchor_emb, last_h, ks, vs, cos, sin, emb_w, head_w, target_norm=norm
    )
    assert dh_ar.shape == (3, cfg.gamma, cfg.hidden_size)
    assert pred_ids.shape == (3, cfg.gamma)
    assert conf_probs is not None and torch.all((conf_probs >= 0.0) & (conf_probs <= 1.0))

    chain_prev = torch.cat((anchor_ids.unsqueeze(1), pred_ids[:, :-1]), dim=1)
    dh_par = m(anchor_emb, last_h, ks, vs, cos, sin, prev_embs=F.embedding(chain_prev, emb_w))
    assert torch.allclose(dh_ar, dh_par, atol=1e-5)


def test_e2e_tv_loss_confidence_and_ar_metrics() -> None:
    torch.manual_seed(9)
    n_blk, gamma, h, v = 6, 4, 16, 40
    t_h = torch.randn(n_blk, gamma, h)
    head_w = torch.randn(v, h)
    norm = ZeroCenteredRMSNorm(h)
    target_ids = torch.randint(0, v, (n_blk, gamma))

    for mode in ("exact", "topk"):
        z = fast_chunked_lk_dpace_loss(
            t_h, t_h, head_w, target_norm=norm, target_ids=target_ids,
            loss_mode=mode, topk=16, e2e_tv_weight=1.0, chunk_blocks=2,
        )
        assert abs(float(z.item())) < 1e-4

        d_h = (t_h + 0.5 * torch.randn_like(t_h)).requires_grad_(True)
        conf_logits = torch.zeros(n_blk, gamma, requires_grad=True)
        loss = fast_chunked_lk_dpace_loss(
            d_h, t_h, head_w, target_norm=norm, target_ids=target_ids,
            loss_mode=mode, topk=16, e2e_tv_weight=1.0,
            confidence_logits=conf_logits, confidence_head_weight=1.0, confidence_target="overlap",
            chunk_blocks=2,
        )
        assert float(loss.item()) > 0.0
        loss.backward()
        assert torch.isfinite(d_h.grad).all() and d_h.grad.abs().sum().item() > 0.0
        assert torch.isfinite(conf_logits.grad).all() and conf_logits.grad.abs().sum().item() > 0.0

    # AR metric check: teacher argmax equals data_ids; pred matches first 2 slots only => tau = 3.0
    th_arg = (norm(t_h) @ head_w.T).argmax(dim=-1)
    pred = th_arg.clone()
    pred[:, 2] = (pred[:, 2] + 1) % v
    conf_p = torch.tensor([[0.9, 0.9, 0.1, 0.1]] * n_blk)
    res = ar_greedy_chain_metrics(pred, t_h, head_w, th_arg, target_norm=norm, chunk_blocks=3, conf_probs=conf_p)
    assert res["tau"] == pytest.approx(3.0)
    assert res["slot_acc"] == [1.0, 1.0, 0.0, 0.0]
    assert res["reached_acc"] == [1.0, 1.0, 0.0, 0.0]
    assert res["conf_mae"] == pytest.approx(0.1, abs=1e-4)
    assert res["conf_brier"] == pytest.approx(0.01, abs=1e-4)


def test_data_v2_multi_domain_early_boost_and_datagen_effort() -> None:
    pool = torch.arange(100, 1100, dtype=torch.long)
    g = torch.Generator().manual_seed(123)
    sampled = dv.sample_anchors(pool, anchors_per_seq=256, anchor_batch=64, generator=g, early_boost=0.5, early_window=100)
    assert sampled.numel() == 256
    assert torch.unique(sampled).numel() == 256
    early_frac = float(((sampled - 100) < 100).float().mean().item())
    assert early_frac == pytest.approx(0.390625, abs=0.15) and early_frac > 0.25

    srcs = dv.make_sources(en_think_hf_id="user/en-t10", en_own_weight=0.7, code_think_hf_id="user/code-t10", code_own_weight=1.0)
    assert srcs["en"][0][0].name == "en_think" and srcs["en"][0][1] == pytest.approx(0.7)
    assert sum(w for _, w in srcs["en"]) == pytest.approx(1.0, abs=1e-4)
    assert len(srcs["code"]) == 1 and srcs["code"][0][0].hf_id == "user/code-t10"

    assert dv.conv_own_think("en_think")({"id": "e1", "finish_reason": "stop", "has_think_close": True,
                                         "input_ids": [1, 2, 3], "loss_mask": [0, 1, 1], "n_answer_tokens": 50}).source == "en_think"

    weights = gdt.parse_effort_mix("xhigh:0.6,low:0.4")
    picks = [gdt.pick_reasoning_effort(f"p_{i}", weights) for i in range(400)]
    xhigh_share = sum(1 for x in picks if x == "xhigh") / len(picks)
    assert 0.5 < xhigh_share < 0.7


def test_trainer_phase6_wiring_warmstart_and_modal_presets(tmp_path: Path, monkeypatch) -> None:
    ns = argparse.Namespace(
        paired_layers="47,51,55,59,63",
        gamma=6,
        mtp_fusion_mode="broadcast",
        causal_attn=True,
        enable_confidence_head=True,
        no_confidence_detach=False,
        inj_gate_init=0.25,
        block_gate_bias_init=0.25,
    )
    cfg = build_dfly2_config_from_args(ns)
    assert cfg.num_layers == 5 and cfg.context_corr_layer_idx == 4 and cfg.mtp_fusion_mode == "broadcast"

    # Legacy 3L Phase 5 checkpoint warm-starts cleanly even when enable_confidence_head + broadcast are enabled
    legacy_m = DFly2Drafter(_tiny_cfg())
    ckpt_p = save_weights(legacy_m.state_dict(), tmp_path / "p5_legacy.safetensors")
    target_m = DFly2Drafter(_tiny_cfg(mtp_fusion_mode="broadcast", enable_confidence_head=True))
    missing = load_drafter_warmstart(target_m, ckpt_p, torch.device("cpu"))
    assert "inj_mask_gate" in missing and "confidence_head.proj.weight" in missing

    # Optimizer group lr_scale preservation in MasterWeightAdamW
    groups = build_optimizer_param_groups(target_m, weight_decay=0.01, new_module_lr_scale=3.0)
    opt = MasterWeightAdamW(groups, lr=1e-4, betas=(0.9, 0.95))
    opt.set_lr(2e-4)
    scales = {round(g["lr_scale"], 3): g["lr"] for g in opt.param_groups}
    assert scales[1.0] == pytest.approx(2e-4) and scales[3.0] == pytest.approx(6e-4)

    # AR confidence loss updates ONLY confidence_head
    draft_h_ar = torch.randn(4, 4, 32)
    pred_ar = torch.randint(0, 20, (4, 4))
    teacher_h = torch.randn(4, 4, 32)
    head_w = torch.randn(20, 32)
    conf_loss = compute_ar_confidence_loss(target_m, draft_h_ar, pred_ar, teacher_h, head_w, None, 1.0)
    conf_loss.backward()
    assert target_m.confidence_head.proj.weight.grad is not None
    assert target_m.layers[0].self_attn.q_proj.weight.grad is None

    # Legacy resume fingerprint backward compat
    legacy_fp = build_resume_fingerprint(argparse.Namespace(
        data_mix="v2", loss_mode="topk", dpace_target="overlap", teacher_top_k=0, teacher_top_p=1.0,
        ja_nothink_weight=0.0, select_metric="sampling_tau", reinit_mtp_fusion=False, seq_len=8192, weight_decay=0.01,
    ))
    assert normalize_resume_fingerprint({"data_mix": "v2", "loss_mode": "topk", "dpace_target": "overlap",
                                         "teacher_top_k": 0, "teacher_top_p": 1.0, "ja_nothink_weight": 0.0,
                                         "select_metric": "sampling_tau", "reinit_mtp_fusion": False,
                                         "seq_len": 8192, "weight_decay": 0.01}, legacy_fp) == legacy_fp

    # Modal preset resolver check (mocking modal module)
    fake_modal = types.ModuleType("modal")
    fake_modal.App = lambda *a, **k: types.SimpleNamespace(function=lambda **_: (lambda fn: fn), local_entrypoint=lambda: (lambda fn: fn))
    fake_modal.Volume = types.SimpleNamespace(from_name=lambda *a, **k: None)
    fake_modal.Secret = types.SimpleNamespace(from_dict=lambda *a, **k: None)
    fake_img = types.SimpleNamespace(**{k: (lambda *a, **k: fake_img) for k in ("apt_install", "run_commands", "pip_install", "add_local_dir")})
    fake_modal.Image = types.SimpleNamespace(from_registry=lambda *a, **k: fake_img)
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    monkeypatch.delitem(sys.modules, "modal_train_phase5", raising=False)
    try:
        mtp = importlib.import_module("modal_train_phase5")
        c_compat = mtp.resolve_modal_config({"preset": "phase6-compat", "lr": 4e-4}, smoke=True)
        assert c_compat["run_id"] == "dfly2-p6-compat-smoke"
        assert c_compat["optimizer"] == "muon" and c_compat["e2e_tv_weight"] == 1.0
        assert c_compat["wakeup_dead_gates"] is True and c_compat["lr"] == pytest.approx(4e-4)
        assert c_compat["steps"] == 20 and c_compat["argmax_ce_weight"] == pytest.approx(0.1)

        c_full = mtp.resolve_modal_config({"preset": "phase6-angelspec"}, smoke=False)
        assert c_full["paired_layers"] == "47,51,55,59,63" and c_full["gamma"] == 6
        assert c_full["mtp_fusion_mode"] == "broadcast" and c_full["enable_confidence_head"] is True
        assert c_full["no_warm_start"] is True and c_full["steps"] == 1500
    finally:
        sys.modules.pop("modal_train_phase5", None)
