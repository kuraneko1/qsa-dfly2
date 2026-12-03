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
        assert c_compat["steps"] == 20 and c_compat["argmax_ce_weight"] == pytest.approx(0.0)
        assert c_compat["ja_nothink_weight"] == pytest.approx(0.25)
        assert c_compat["early_anchor_boost"] == pytest.approx(0.10)

        c_full = mtp.resolve_modal_config({"preset": "phase6-angelspec"}, smoke=False)
        assert c_full["paired_layers"] == "47,51,55,59,63" and c_full["gamma"] == 6
        assert c_full["mtp_fusion_mode"] == "broadcast" and c_full["enable_confidence_head"] is True
        assert c_full["no_warm_start"] is True and c_full["steps"] == 1500
        assert c_full["causal_attn"] is True
        assert c_full["ja_nothink_weight"] == pytest.approx(0.25)
        assert c_full["early_anchor_boost"] == pytest.approx(0.10)

        c_l63 = mtp.resolve_modal_config({"preset": "phase6-l63-ablation"}, smoke=False)
        assert c_l63["paired_layers"] == "51,55,59,63"
    finally:
        sys.modules.pop("modal_train_phase5", None)


def test_observable_confidence_targets_eval_and_loss(monkeypatch) -> None:
    import torch
    from qsa_dfly2.fast_ops import ar_greedy_chain_metrics, compute_observable_confidence_targets
    from qsa_dfly2.model import DFly2Config, DFly2Drafter

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    monkeypatch.syspath_prepend(scripts_dir)
    import train_dfly2_online as tdo

    pred = torch.tensor(
        [
            [1, 2, 3, 4],  # row 0: matches teacher at slot 0, teacher != data at slot 0
            [8, 2, 3, 4],  # row 1: rejected by teacher at slot 0 (on oracle path)
            [1, 2, 3, 4],  # row 2: slot 0 on oracle path; slot 1 accepted but teacher != data
        ],
        dtype=torch.long,
    )
    t_arg = torch.tensor(
        [
            [1, 5, 6, 7],
            [1, 5, 6, 7],
            [1, 2, 8, 9],
        ],
        dtype=torch.long,
    )
    data = torch.tensor(
        [
            [9, 5, 6, 7],
            [1, 9, 9, 9],
            [1, 7, 8, 9],
        ],
        dtype=torch.long,
    )

    tgt_c, val_c = compute_observable_confidence_targets(pred, t_arg, data, semantics="conditional")
    assert val_c.tolist() == [
        [True, False, False, False],
        [True, False, False, False],
        [True, True, False, False],
    ]
    assert tgt_c[0, 0].item() == pytest.approx(1.0)
    assert tgt_c[1, 0].item() == pytest.approx(0.0)
    assert tgt_c[2, :2].tolist() == pytest.approx([1.0, 1.0])

    tgt_u, val_u = compute_observable_confidence_targets(pred, t_arg, data, semantics="cumulative")
    assert val_u.tolist() == [
        [True, False, False, False],
        [True, True, True, True],
        [True, True, False, False],
    ]
    assert tgt_u[0, 0].item() == pytest.approx(1.0)
    assert tgt_u[1].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0])
    assert tgt_u[2, :2].tolist() == pytest.approx([1.0, 1.0])

    with pytest.raises(ValueError, match="semantics"):
        compute_observable_confidence_targets(pred, t_arg, data, semantics="unknown")

    vocab = 16
    lm_head_w = torch.eye(vocab, dtype=torch.float32)
    teacher_h = torch.nn.functional.one_hot(t_arg, num_classes=vocab).float() * 10.0
    conf_probs = torch.full((3, 4), 0.5)
    metrics = ar_greedy_chain_metrics(
        pred,
        teacher_h,
        lm_head_w,
        data,
        conf_probs=conf_probs,
        confidence_semantics="conditional",
    )
    assert metrics["reached_counts"] == [3.0, 1.0, 0.0, 0.0]
    assert metrics["reached_acc_counts"] == [2.0, 1.0, 0.0, 0.0]
    assert metrics["conf_valid_cnt"] == 4
    assert metrics["conf_abs_sum"] == pytest.approx(2.0)
    assert metrics["conf_sq_sum"] == pytest.approx(1.0)
    assert metrics["conf_target_sum"] == pytest.approx(3.0)
    assert metrics["conf_brier_base"] == pytest.approx(0.75 * 0.25, abs=1e-4)

    cfg = DFly2Config(
        hidden_size=vocab,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        rope_dim=4,
        paired_layers=(3,),
        gamma=4,
        enable_confidence_head=True,
    )
    drafter = DFly2Drafter(cfg)
    draft_h_ar = torch.randn(3, 4, vocab, requires_grad=True)
    for sem in ("conditional", "cumulative"):
        loss = tdo.compute_ar_confidence_loss(
            drafter,
            draft_h_ar,
            pred,
            teacher_h,
            lm_head_w,
            None,
            confidence_head_weight=0.2,
            data_ids=data,
            confidence_semantics=sem,
        )
        assert torch.isfinite(loss) and loss.item() > 0.0


def test_block_gate_bias_active_slice_and_sign_preserving_wakeup() -> None:
    import torch
    from qsa_dfly2.model import DFly2Config, DFly2Drafter

    cfg = DFly2Config(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        rope_dim=4,
        paired_layers=(3, 7),
        gamma=4,
        use_intra_block_context_attn=True,
        use_last_hidden_injection=True,
    )
    m = DFly2Drafter(cfg)
    assert m.correction is not None
    with torch.no_grad():
        m.correction.block_gate_bias.zero_()
        m.correction.block_gate_bias[:, 0] = 0.90  # inactive slot 0
        signed_active = torch.tensor(
            [[-0.01, 0.02, -0.02, 0.01], [0.01, -0.01, 0.02, -0.02]],
            dtype=m.correction.block_gate_bias.dtype,
        )
        m.correction.block_gate_bias[:, 1 : 1 + cfg.gamma].copy_(signed_active)
        m.inj_gate.fill_(1e-6)

    pre_stats = m.weight_health_stats()
    assert pre_stats["block_gate_tanh_rms"] < 0.05

    woken = m.wakeup_dead_gates(inj_gate_init=0.25, block_gate_bias_init=0.30, threshold=0.05)
    assert woken["inj_gate"] is True
    assert woken["block_gate_bias"] is True

    active_after = m.correction.block_gate_bias[:, 1 : 1 + cfg.gamma]
    rms_after = float(active_after.detach().float().pow(2).mean().sqrt().item())
    assert rms_after == pytest.approx(0.30, abs=1e-4)
    assert torch.allclose(m.correction.block_gate_bias[:, 0], torch.full((2,), 0.90))
    assert torch.equal(active_after > 0, signed_active > 0)
    assert torch.allclose(m.inj_gate, torch.full_like(m.inj_gate, 0.25))


def test_checkpoint_metadata_paired_layers_optim_validation_and_fingerprint(tmp_path: Path, monkeypatch) -> None:
    import argparse
    import torch
    from safetensors import safe_open
    from qsa_dfly2.model import DFly2Config
    from qsa_dfly2.optim import MasterWeightMuonAdamW

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    monkeypatch.syspath_prepend(scripts_dir)
    from train_dfly2 import save_weights
    import train_dfly2_online as tdo

    assert tdo.parse_paired_layers("47,51,55,59,63") == (47, 51, 55, 59, 63)
    for bad in ("", "48", "64", "55,51", "51,51"):
        with pytest.raises(ValueError):
            tdo.parse_paired_layers(bad)

    cfg = DFly2Config(
        paired_layers=(47, 51, 55, 59, 63),
        gamma=6,
        context_corr_layer_idx=-1,
        mtp_fusion_mode="broadcast",
        causal_attn=True,
        enable_confidence_head=True,
        confidence_semantics="conditional",
    )
    meta = tdo.build_checkpoint_metadata(cfg)
    assert meta["context_corr_layer_idx"] == "4"
    assert meta["confidence_semantics"] == "conditional"
    ckpt = tmp_path / "test_meta.safetensors"
    save_weights({"w": torch.ones(2, 2)}, ckpt, metadata=meta)
    with safe_open(ckpt, framework="pt", device="cpu") as f:
        loaded_meta = f.metadata()
    assert loaded_meta["paired_layers"] == "47,51,55,59,63"
    assert loaded_meta["gamma"] == "6"
    assert loaded_meta["causal_attn"] == "true"

    lin = torch.nn.Linear(4, 4, bias=True)
    opt = MasterWeightMuonAdamW(lin, lr=1e-3)
    state = opt.state_dict()
    assert "param_names" in state and "param_shapes" in state
    opt.load_state_dict(state)

    bad_names = {**state, "param_names": ["wrong", *state["param_names"][1:]]}
    with pytest.raises(ValueError):
        opt.load_state_dict(bad_names)
    bad_inner = {k: v for k, v in state.items() if k != "inner_optimizer"}
    with pytest.raises(ValueError):
        opt.load_state_dict(bad_inner)

    def _ns(**over):
        base = dict(
            data_mix="weighted",
            loss_mode="e2e_kl_ce",
            dpace_target="both",
            teacher_top_k=0,
            teacher_top_p=1.0,
            ja_nothink_weight=0.25,
            ja_think_hf_id="higa2515/ja-think-qwen38-27b",
            ja_think_revision="",
            en_think_hf_id="",
            en_own_weight=0.0,
            code_think_hf_id="",
            code_own_weight=0.0,
            math_think_hf_id="",
            math_own_weight=0.0,
            optimizer_precision="bf16",
            seed=2026,
            select_metric="ar_tau",
            reinit_mtp_fusion=True,
            seq_len=8192,
            weight_decay=0.05,
            lr=1.5e-4,
            warmup_steps=50,
            paired_layers="51,55,59,63",
            gamma=6,
            mtp_fusion_mode="slot0",
            causal_attn=True,
            enable_confidence_head=True,
            confidence_semantics="conditional",
            confidence_head_weight=0.1,
            confidence_target="overlap",
            ar_conf_rollout=True,
            ar_conf_max_chunks=1,
            early_anchor_boost=0.10,
            early_anchor_window=256,
            argmax_ce_weight=0.0,
            adam_beta2=0.999,
            muon_momentum=0.95,
            muon_ns_steps=5,
            new_module_lr_scale=2.0,
            optimizer="muon",
        )
        base.update(over)
        return argparse.Namespace(**base)

    base_fp = tdo.build_resume_fingerprint(_ns())
    for key, val in [
        ("en_think_hf_id", "user/en-t"),
        ("en_own_weight", 0.5),
        ("code_think_hf_id", "user/code-t"),
        ("code_own_weight", 0.5),
        ("math_think_hf_id", "user/math-t"),
        ("math_own_weight", 0.5),
        ("early_anchor_window", 128),
        ("lr", 2e-4),
        ("adam_beta2", 0.95),
        ("argmax_ce_weight", 0.1),
        ("confidence_semantics", "cumulative"),
        ("ar_conf_max_chunks", 2),
    ]:
        assert tdo.build_resume_fingerprint(_ns(**{key: val})) != base_fp, f"fingerprint missed {key}"


def test_data_v2_nothink_blend_zero_and_multiturn_anchors() -> None:
    import torch
    import qsa_dfly2.data_v2 as dv

    conv = dv.conv_own_think("ja_nothink")
    nt_row = {
        "id": "nt-1",
        "mode": "nothink",
        "finish_reason": "stop",
        "has_think_close": False,
        "n_answer_tokens": 2,
        "input_ids": [1, 2, 3],
        "loss_mask": [False, True, True],
    }
    doc = conv(nt_row, None)
    assert doc is not None and doc.source == "ja_nothink" and len(doc.ids) == 3

    think_no_close = {**nt_row, "mode": "think"}
    assert conv(think_no_close, None) is None

    srcs_zero = dv.make_sources(en_think_hf_id="user/en-think", en_own_weight=0.0)
    en_names_zero = [s.name for s, _ in srcs_zero["en"]]
    assert "en_think" not in en_names_zero
    assert "ukisai" in en_names_zero and "whittle_en" in en_names_zero

    srcs_half = dv.make_sources(en_think_hf_id="user/en-think", en_own_weight=0.5)
    en_names_half = [s.name for s, _ in srcs_half["en"]]
    assert "en_think" in en_names_half and "ukisai" in en_names_half
    assert sum(w for _, w in srcs_half["en"]) == pytest.approx(1.0, abs=1e-5)

    pool = torch.cat([torch.arange(10, 610), torch.arange(1000, 1600)])
    gen = torch.Generator().manual_seed(42)
    picked = dv.sample_anchors(pool, anchors_per_seq=64, anchor_batch=8, generator=gen, early_boost=1.0, early_window=100)
    assert picked.numel() == 64
    in_turn1_early = (picked >= 10) & (picked < 110)
    in_turn2_early = (picked >= 1000) & (picked < 1100)
    assert bool(torch.all(in_turn1_early | in_turn2_early))
    assert int(in_turn1_early.sum()) > 0 and int(in_turn2_early.sum()) > 0


def test_gen_domain_think_helpers_and_gates(monkeypatch) -> None:
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    monkeypatch.syspath_prepend(scripts_dir)
    import gen_domain_think_vllm as gv

    assert gv.pick_is_greedy("p1", 0.5, "high") is False
    assert gv.pick_is_greedy("p1", 0.5, "xhigh") is False
    assert gv.pick_is_greedy("p1", 1.0, "low") is True
    assert gv.pick_is_greedy("p1", 0.0, "low") is False
    assert gv.pick_is_greedy("p1", 0.5, "low") == gv.pick_is_greedy("p1", 0.5, "low")

    kept, dropped = gv.decontaminate_prompts(
        [{"id": "a", "prompt": "  Hello   World! "}, {"id": "b", "prompt": "Unique prompt"}],
        ["hello world!"],
    )
    assert dropped == 1 and [x["id"] for x in kept] == ["b"]

    assert gv.clamp_max_tokens(32000, 16384, 32768, safety_margin=16) == 752
    assert gv.clamp_max_tokens(32760, 100, 32768, safety_margin=16) == 0

    weights = [("low", 0.2), ("medium", 0.3), ("high", 0.3), ("xhigh", 0.2)]
    clean_manifest = {
        "mode": "think",
        "total_stop_this_run": 90,
        "total_trunc_this_run": 10,
        "total_exact_loop_this_run": 0,
        "total_soft_loop_this_run": 0,
        "n_over_8192_this_run": 10,
        "effort_counts": {"low": 20, "medium": 30, "high": 30, "xhigh": 20},
    }
    assert gv.validate_manifest_gates(clean_manifest, weights) == []

    bad_manifest = {
        "mode": "think",
        "total_stop_this_run": 50,
        "total_trunc_this_run": 40,
        "total_exact_loop_this_run": 5,
        "total_soft_loop_this_run": 5,
        "n_over_8192_this_run": 35,
        "effort_counts": {"low": 60, "medium": 20, "high": 10, "xhigh": 10},
    }
    warns = gv.validate_manifest_gates(bad_manifest, weights)
    assert len(warns) >= 4

    skewed_filtered_manifest = {
        "mode": "think",
        "total_stop_this_run": 80,
        "total_trunc_this_run": 20,
        "total_exact_loop_this_run": 0,
        "total_soft_loop_this_run": 0,
        "n_over_8192_this_run": 10,
        "effort_counts": {"low": 20, "medium": 30, "high": 30, "xhigh": 20},
        "effort_stop_counts": {"low": 25, "medium": 25, "high": 25, "xhigh": 5},
    }
    stop_warns = gv.validate_manifest_gates(skewed_filtered_manifest, weights)
    assert any("xhigh" in w for w in stop_warns)

    with pytest.raises(FileNotFoundError, match="Decontamination"):
        gv.load_decontam_texts(Path("/tmp/definitely_missing_decontam_file_phase6.jsonl"))


def test_modal_explicit_zero_override_and_strict_smoke_summary(tmp_path: Path, monkeypatch) -> None:
    import json
    import sys
    import types

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    monkeypatch.syspath_prepend(scripts_dir)

    fake_modal = types.ModuleType("modal")

    class _FakeApp:
        def __init__(self, *a, **kw):
            pass

        def function(self, *a, **kw):
            return lambda fn: fn

        def local_entrypoint(self, *a, **kw):
            return lambda fn: fn

    class _FakeImage:
        def __getattr__(self, _name):
            return lambda *a, **kw: self

    fake_modal.App = _FakeApp
    fake_modal.Image = _FakeImage()
    fake_modal.Volume = types.SimpleNamespace(from_name=lambda *a, **kw: None)
    fake_modal.Secret = types.SimpleNamespace(from_name=lambda *a, **kw: None, from_dict=lambda *a, **kw: None)
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    sys.modules.pop("modal_train_phase5", None)

    try:
        mtp = importlib.import_module("modal_train_phase5")
        ov = mtp.resolve_modal_config(
            {"preset": "phase6-compat", "lr": 8e-5, "early_anchor_boost": 0.0, "causal_attn": False, "warmup_steps": 80},
            smoke=True,
            explicit_keys={"lr", "early_anchor_boost", "causal_attn", "warmup_steps"},
        )
        assert ov["lr"] == pytest.approx(8e-5)
        assert ov["early_anchor_boost"] == pytest.approx(0.0)
        assert ov["causal_attn"] is False
        assert ov["warmup_steps"] == 80

        ov_angel = mtp.resolve_modal_config(
            {"preset": "phase6-angelspec", "causal_attn": False},
            smoke=True,
            explicit_keys={"causal_attn"},
        )
        assert ov_angel["causal_attn"] is False

        run_dir = tmp_path / "smoke_ok"
        (run_dir / "checkpoints").mkdir(parents=True)
        (run_dir / "best.safetensors").write_bytes(b"ok")
        (run_dir / "checkpoints" / "resume_state.pt").write_bytes(b"ok")
        eval_rows = [
            {
                "phase": "eval",
                "step": 0,
                "mean_tau": 2.0,
                "ar_greedy_tau": 1.9,
                "val_anchors": 64,
                "ar_conf_mae": 0.15,
                "ar_conf_brier": 0.04,
                "ar_conf_valid_cnt": 100,
            },
            {
                "phase": "eval",
                "step": 20,
                "mean_tau": 2.5,
                "ar_greedy_tau": 2.4,
                "val_anchors": 64,
                "ar_conf_mae": 0.10,
                "ar_conf_brier": 0.02,
                "ar_conf_valid_cnt": 100,
            },
        ]
        (run_dir / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")
        manifest = {
            "summary": {
                "status": "done",
                "completed_step": 20,
                "successful_steps": 20,
                "skipped_steps": 0,
                "best_step": 20,
                "best_tau": 2.5,
            }
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        res = mtp._summarize_run_result(run_dir, "r-ok", 20, 20, is_smoke=True, require_conf_metrics=True)
        assert res["skipped_steps"] == 0 and res["successful_steps"] == 20

        (run_dir / "manifest.json").write_text(
            json.dumps({"summary": {**manifest["summary"], "skipped_steps": 1}}),
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="skipped"):
            mtp._summarize_run_result(run_dir, "r-skip", 20, 20, is_smoke=True)

        (run_dir / "manifest.json").write_text(
            json.dumps({"summary": {**manifest["summary"], "successful_steps": 19}}),
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="successful"):
            mtp._summarize_run_result(run_dir, "r-short", 20, 20, is_smoke=True)

        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (run_dir / "checkpoints" / "resume_state.pt").unlink()
        with pytest.raises(RuntimeError, match="resume_state.pt"):
            mtp._summarize_run_result(run_dir, "r-noresume", 20, 20, is_smoke=True)

        incomplete_dir = tmp_path / "smoke_missing_counters"
        incomplete_dir.mkdir(parents=True)
        (incomplete_dir / "manifest.json").write_text(
            json.dumps({"summary": {"status": "done", "completed_step": 2, "best_step": 2, "best_tau": 2.0}}),
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="skipped_steps"):
            mtp._summarize_run_result(incomplete_dir, "r-missing", 2, 2, is_smoke=True)
    finally:
        sys.modules.pop("modal_train_phase5", None)


def test_data_v2_n1_floor_n2_snapshot_lock_and_b3_revisions(monkeypatch) -> None:
    import threading
    import torch
    import qsa_dfly2.data_v2 as dv

    # N1: short trace (1,400 tokens) should NOT downsample early window below uniform ~0.183
    short_pool = torch.arange(0, 1400, dtype=torch.long)
    early_fracs = []
    for seed in range(20):
        gen = torch.Generator().manual_seed(1000 + seed)
        picked = dv.sample_anchors(short_pool, anchors_per_seq=1024, anchor_batch=128, generator=gen, early_boost=0.10, early_window=256)
        assert picked.numel() == 1024
        early_fracs.append(float((picked < 256).float().mean().item()))
    assert sum(early_fracs) / len(early_fracs) > 0.15

    # Long trace (6,000 tokens): boosts from ~0.043 uniform up to ~0.10 floor
    long_pool = torch.arange(0, 6000, dtype=torch.long)
    gen_l = torch.Generator().manual_seed(42)
    picked_l = dv.sample_anchors(long_pool, anchors_per_seq=1024, anchor_batch=128, generator=gen_l, early_boost=0.10, early_window=256)
    assert float((picked_l < 256).float().mean().item()) == pytest.approx(0.10, abs=0.01)

    # B3: revision propagation for own en/code/math corpora
    srcs = dv.make_sources(
        en_think_hf_id="user/en", en_own_weight=0.5, en_think_revision="rev_en",
        code_think_hf_id="user/code", code_own_weight=0.5, code_think_revision="rev_code",
        math_think_hf_id="user/math", math_own_weight=0.5, math_think_revision="rev_math",
    )
    assert srcs["en"][0][0].revision == "rev_en"
    assert srcs["code"][0][0].revision == "rev_code"
    assert srcs["math"][0][0].revision == "rev_math"

    # N2: thread-safe stats snapshot under concurrent mutation
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    monkeypatch.syspath_prepend(scripts_dir)
    import train_dfly2_online as tdo

    dummy = tdo.StratifiedTokenStream.__new__(tdo.StratifiedTokenStream)
    dummy.stats = {}
    dummy.stats_lock = threading.Lock()
    stop_ev = threading.Event()
    errors: list[Exception] = []

    def _mutator():
        try:
            for i in range(400):
                with dummy.stats_lock:
                    st = dummy.stats.setdefault(f"src_{i % 50}", {"docs": 0, "rows": 0, "truncated": 0})
                    st["docs"] += 1
        except Exception as exc:
            errors.append(exc)
        finally:
            stop_ev.set()

    th = threading.Thread(target=_mutator)
    th.start()
    while not stop_ev.is_set():
        snap = dummy.snapshot_stats()
        assert isinstance(snap, dict)
    th.join()
    assert not errors


def test_optim_populated_adam_rejection_and_fresh_subprocess_restore_parity(tmp_path: Path, monkeypatch) -> None:
    import subprocess
    import sys
    import torch
    from qsa_dfly2.model import DFly2Config, DFly2Drafter
    from qsa_dfly2.optim import MasterWeightMuonAdamW

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    monkeypatch.syspath_prepend(scripts_dir)
    import train_dfly2_online as tdo

    cfg = DFly2Config(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        rope_dim=4,
        paired_layers=(3,),
        gamma=4,
        enable_confidence_head=True,
    )
    torch.manual_seed(77)
    m_ref = DFly2Drafter(cfg).to(dtype=torch.bfloat16)
    opt_ref = MasterWeightMuonAdamW(m_ref, lr=1e-3, betas=(0.9, 0.95), muon_weight_decay=0.1, weight_decay=0.01)

    def _assign_det_grads(model: torch.nn.Module) -> None:
        for p in model.parameters():
            if p.requires_grad:
                p.grad = torch.full_like(p.data, 1e-3)

    # Step 1 (populate Muon buffers + AdamW exp_avg / exp_avg_sq)
    lr1 = tdo.compute_step_lr(1e-3, 1, warmup_steps=2, total_steps=4)
    opt_ref.set_lr(lr1)
    _assign_det_grads(m_ref)
    _, stepped1 = tdo.clip_and_step_optimizer(opt_ref, m_ref, torch.tensor(1.0), max_norm=1.0)
    assert stepped1 is True

    fp_dict = {
        "data_mix": "v2", "loss_mode": "exact", "dpace_target": "overlap", "teacher_top_k": 0, "teacher_top_p": 1.0,
        "ja_nothink_weight": 0.25, "ja_think_hf_id": "higa2515/ja-think-qwen38-27b", "ja_think_revision": "",
        "en_think_hf_id": "", "en_own_weight": 0.0, "en_think_revision": "",
        "code_think_hf_id": "", "code_own_weight": 0.0, "code_think_revision": "",
        "math_think_hf_id": "", "math_own_weight": 0.0, "math_think_revision": "",
        "optimizer_precision": "fp32_master", "seed": 2026, "select_metric": "ar_greedy_tau",
        "reinit_mtp_fusion": False, "seq_len": 8192, "val_pct": 1.0, "steps": 4, "weight_decay": 0.01,
        "lr": 1e-3, "warmup_steps": 2, "paired_layers": "3", "gamma": 4, "mtp_fusion_mode": "slot0",
        "causal_attn": False, "enable_confidence_head": True, "confidence_input_norm": "l2", "no_confidence_detach": False,
        "confidence_semantics": "conditional", "confidence_head_weight": 1.0, "confidence_target": "overlap",
        "ar_conf_rollout": True, "ar_conf_max_chunks": 1, "optimizer": "muon",
        "muon_weight_decay": 0.1, "muon_momentum": 0.95, "muon_ns_steps": 5, "adam_beta2": 0.95,
        "new_module_lr_scale": 1.0, "argmax_ce_weight": 0.0, "e2e_tv_weight": 0.0,
        "early_anchor_boost": 0.0, "early_anchor_window": 256,
    }
    ckpt_path = tmp_path / "resume_step1.pt"
    opt_sd = opt_ref.state_dict()
    torch.save(
        {
            "model": {k: v.detach().cpu() for k, v in m_ref.state_dict().items()},
            "optimizer": opt_sd,
            "step": 1,
            "config_fingerprint": fp_dict,
        },
        ckpt_path,
    )

    # Clearing only inner_optimizer["state"] on a trained checkpoint MUST fail by default
    bad_opt = MasterWeightMuonAdamW(DFly2Drafter(cfg).to(dtype=torch.bfloat16), lr=1e-3, betas=(0.9, 0.95))
    corrupted_sd = {**opt_sd, "inner_optimizer": {**opt_sd["inner_optimizer"], "state": {}}}
    with pytest.raises(ValueError, match="missing populated AdamW moment state"):
        bad_opt.load_state_dict(corrupted_sd)

    # Uninterrupted step 2 reference
    lr2 = tdo.compute_step_lr(1e-3, 2, warmup_steps=2, total_steps=4)
    opt_ref.set_lr(lr2)
    _assign_det_grads(m_ref)
    _, stepped2 = tdo.clip_and_step_optimizer(opt_ref, m_ref, torch.tensor(1.0), max_norm=1.0)
    assert stepped2 is True
    ref_step2_path = tmp_path / "ref_step2.pt"
    torch.save({"model": m_ref.state_dict(), "optimizer": opt_ref.state_dict(), "lr": lr2}, ref_step2_path)

    # Fresh subprocess CLI --verify-resume-parity + step-2 tensor parity check
    repo_root = Path(__file__).resolve().parents[1]
    res_cli = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "train_dfly2_online.py"),
            "--verify-resume-parity", str(ckpt_path),
            "--loss-mode", "exact",
            "--paired-layers", "3",
            "--gamma", "4",
            "--enable-confidence-head",
            "--confidence-head-weight", "1.0",
            "--ar-conf-rollout",
            "--optimizer", "muon",
            "--lr", "0.001",
            "--warmup-steps", "2",
            "--steps", "4",
            "--weight-decay", "0.01",
            "--muon-weight-decay", "0.1",
            "--adam-beta2", "0.95",
            "--select-metric", "ar_greedy_tau",
            "--ja-nothink-weight", "0.25",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    import argparse
    import json

    parity_line = next(
        ln for ln in res_cli.stdout.splitlines() if ln.startswith("[verify-resume-parity] ")
    )
    cli_payload = json.loads(parity_line.split(" ", 1)[1])
    assert cli_payload["status"] == "ok"
    assert cli_payload["next_step"] == 2
    assert cli_payload["device"] in ("cuda", "cpu")

    step0_ckpt_path = tmp_path / "resume_step0.pt"
    step0_state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    step0_state["step"] = 0
    torch.save(step0_state, step0_ckpt_path)
    with pytest.raises(ValueError, match="non-positive step"):
        tdo.verify_resume_checkpoint_parity(step0_ckpt_path, argparse.Namespace())

    # Also verify restored model, FP32 masters, Muon bufs, and Adam moments match uninterrupted step 2 identically
    out_step2_path = tmp_path / "restored_step2.pt"
    code = f"""
import sys, torch
sys.path.insert(0, {str(repo_root / "src")!r})
sys.path.insert(0, {str(repo_root / "scripts")!r})
from qsa_dfly2.model import DFly2Config, DFly2Drafter
from qsa_dfly2.optim import MasterWeightMuonAdamW
import train_dfly2_online as tdo
state = torch.load({str(ckpt_path)!r}, map_location="cpu", weights_only=False)
cfg = DFly2Config(hidden_size=16, intermediate_size=32, num_attention_heads=2, num_key_value_heads=1,
                  head_dim=8, rope_dim=4, paired_layers=(3,), gamma=4, enable_confidence_head=True)
m = DFly2Drafter(cfg).to(dtype=torch.bfloat16)
m.load_state_dict(state["model"])
opt = MasterWeightMuonAdamW(m, lr=1e-3, betas=(0.9, 0.95), muon_weight_decay=0.1, weight_decay=0.01)
opt.load_state_dict(state["optimizer"])
lr2 = tdo.compute_step_lr(1e-3, int(state["step"]) + 1, warmup_steps=2, total_steps=4)
opt.set_lr(lr2)
for p in m.parameters():
    if p.requires_grad:
        p.grad = torch.full_like(p.data, 1e-3)
tdo.clip_and_step_optimizer(opt, m, torch.tensor(1.0), max_norm=1.0)
torch.save({{"model": m.state_dict(), "optimizer": opt.state_dict(), "lr": lr2}}, {str(out_step2_path)!r})
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    ref = torch.load(ref_step2_path, map_location="cpu", weights_only=False)
    got = torch.load(out_step2_path, map_location="cpu", weights_only=False)
    assert got["lr"] == pytest.approx(ref["lr"])
    for k in ref["model"]:
        assert torch.equal(got["model"][k], ref["model"][k]), f"model mismatch on {k}"
    for a, b in zip(got["optimizer"]["master_weights"], ref["optimizer"]["master_weights"]):
        assert torch.equal(a, b)
    for k in ref["optimizer"]["muon_bufs"]:
        assert torch.equal(got["optimizer"]["muon_bufs"][k], ref["optimizer"]["muon_bufs"][k])
    for pid, r_ent in ref["optimizer"]["inner_optimizer"]["state"].items():
        g_ent = got["optimizer"]["inner_optimizer"]["state"][pid]
        assert torch.equal(g_ent["exp_avg"], r_ent["exp_avg"])
        assert torch.equal(g_ent["exp_avg_sq"], r_ent["exp_avg_sq"])


def test_loss_stats_breakdown_and_corr_layer_upper_clamp() -> None:
    import torch
    from qsa_dfly2.fast_ops import fast_chunked_lk_dpace_loss
    from qsa_dfly2.model import DFly2Config

    cfg = DFly2Config(paired_layers=(51, 55, 59), context_corr_layer_idx=99)
    assert cfg.context_corr_layer_idx == 2
    assert cfg.checkpoint_metadata()["context_corr_layer_idx"] == "2"

    dh = torch.randn(8, 4, 16, requires_grad=True)
    th = torch.randn(8, 4, 16)
    hw = torch.randn(32, 16)
    tids = torch.randint(0, 32, (8, 4))
    conf_logits = torch.randn(8, 4, requires_grad=True)
    stats: dict[str, float] = {}
    loss = fast_chunked_lk_dpace_loss(
        dh,
        th,
        hw,
        target_ids=tids,
        chunk_blocks=4,
        loss_mode="exact",
        argmax_ce_weight=0.1,
        e2e_tv_weight=0.5,
        confidence_logits=conf_logits,
        confidence_head_weight=0.2,
        loss_stats=stats,
    )
    total_parts = stats["lk_tv"] + stats["argmax_ce"] + stats["e2e_tv"] + stats["conf_bce"]
    assert stats["lk_tv"] > 0.0 and stats["argmax_ce"] > 0.0 and stats["e2e_tv"] > 0.0 and stats["conf_bce"] > 0.0
    assert total_parts == pytest.approx(float(loss.detach().item()), abs=1e-5)


def test_lr_schedules_wsd_extension_and_resume_fingerprint() -> None:
    import train_dfly2_online as tdo

    # 1. Constant + WSD plateau/decay + pre-decay checkpoint step
    assert tdo.compute_step_lr(8e-5, 500, 80, 1500, schedule="constant") == pytest.approx(8e-5)
    assert tdo._wsd_pre_decay_step(1500, 80, 250) == 1250
    assert tdo.compute_step_lr(8e-5, 40, 80, 1500, schedule="wsd", decay_steps=250) == pytest.approx(4e-5)
    assert tdo.compute_step_lr(8e-5, 80, 80, 1500, schedule="wsd", decay_steps=250) == pytest.approx(8e-5)
    assert tdo.compute_step_lr(8e-5, 1250, 80, 1500, schedule="wsd", decay_steps=250) == pytest.approx(8e-5)
    assert tdo.compute_step_lr(8e-5, 1500, 80, 1500, schedule="wsd", decay_steps=250) == pytest.approx(8e-6)

    # 2. Cosine & WSD extensions from decayed step 1500 -> 3000
    assert tdo.compute_step_lr(
        8e-5, 1525, 80, 3000, schedule="cosine", extend_from_step=1500, extend_from_lr=8e-6, extend_lr_scale=0.5, extend_warmup_steps=50
    ) == pytest.approx(2.4e-5)
    assert tdo.compute_step_lr(
        8e-5, 1550, 80, 3000, schedule="cosine", extend_from_step=1500, extend_from_lr=8e-6, extend_lr_scale=0.5, extend_warmup_steps=50
    ) == pytest.approx(4e-5)
    assert tdo.compute_step_lr(
        8e-5, 3000, 80, 3000, schedule="cosine", extend_from_step=1500, extend_from_lr=8e-6, extend_lr_scale=0.5, extend_warmup_steps=50
    ) == pytest.approx(8e-6)

    assert tdo._wsd_pre_decay_step(3000, 80, 250, extend_from_step=1500, extend_warmup_steps=50) == 2750
    assert tdo.compute_step_lr(
        8e-5, 1550, 80, 3000, schedule="wsd", decay_steps=250, extend_from_step=1500, extend_from_lr=8e-6, extend_lr_scale=0.5, extend_warmup_steps=50
    ) == pytest.approx(4e-5)
    assert tdo.compute_step_lr(
        8e-5, 2750, 80, 3000, schedule="wsd", decay_steps=250, extend_from_step=1500, extend_from_lr=8e-6, extend_lr_scale=0.5, extend_warmup_steps=50
    ) == pytest.approx(4e-5)
    assert tdo.compute_step_lr(
        8e-5, 3000, 80, 3000, schedule="wsd", decay_steps=250, extend_from_step=1500, extend_from_lr=8e-6, extend_lr_scale=0.5, extend_warmup_steps=50
    ) == pytest.approx(8e-6)

    # 3. _lr_kwargs_from_args for pre-decay resume vs decayed resume vs preemption retry
    ext_args = argparse.Namespace(
        lr=8e-5, steps=3000, lr_schedule="wsd", lr_min_ratio=0.1, lr_decay_steps=250,
        allow_step_extension=True, extend_lr_scale=0.5, extend_warmup_steps=50,
    )
    kw_pre = tdo._lr_kwargs_from_args(
        ext_args, saved_step=1250, saved_fp={"steps": 1500, "warmup_steps": 80}, saved_last_lr=8e-5
    )
    assert kw_pre["extend_from_step"] == 0
    assert tdo.compute_step_lr(8e-5, 1251, 80, 3000, **kw_pre) == pytest.approx(8e-5)

    kw_dec = tdo._lr_kwargs_from_args(
        ext_args, saved_step=1500, saved_fp={"steps": 1500, "warmup_steps": 80}, saved_last_lr=8e-6
    )
    assert kw_dec["extend_from_step"] == 1500 and kw_dec["extend_from_lr"] == pytest.approx(8e-6)

    kw_preempt = tdo._lr_kwargs_from_args(
        ext_args, saved_step=2000, saved_fp={"steps": 3000, "warmup_steps": 80}, saved_last_lr=4e-5,
        saved_extend_from_step=1500, saved_extend_from_lr=8e-6,
    )
    assert kw_preempt["extend_from_step"] == 1500 and kw_preempt["extend_from_lr"] == pytest.approx(8e-6)

    # Resuming a 150-step no-decay WSD pilot at full plateau LR continues seamlessly to 1,500 steps
    pilot_args = argparse.Namespace(
        lr=5e-4, steps=1500, lr_schedule="wsd", lr_min_ratio=0.1, lr_decay_steps=250,
        allow_step_extension=True, extend_lr_scale=0.5, extend_warmup_steps=50,
    )
    kw_pilot = tdo._lr_kwargs_from_args(
        pilot_args,
        saved_step=150,
        saved_fp={"steps": 150, "warmup_steps": 80, "lr_schedule": "wsd", "lr_decay_steps": 0},
        saved_last_lr=5e-4,
    )
    assert kw_pilot["extend_from_step"] == 0
    assert tdo.compute_step_lr(5e-4, 151, 80, 1500, **kw_pilot) == pytest.approx(5e-4)
    assert tdo.compute_step_lr(5e-4, 1250, 80, 1500, **kw_pilot) == pytest.approx(5e-4)
    assert tdo.compute_step_lr(5e-4, 1500, 80, 1500, **kw_pilot) == pytest.approx(5e-5)

    # 4. verify_resume_fingerprint rules
    fp150 = tdo.build_resume_fingerprint(
        argparse.Namespace(
            data_mix="v2",
            loss_mode="e2e_kl_ce",
            dpace_target="both",
            teacher_top_k=0,
            teacher_top_p=1.0,
            ja_nothink_weight=0.0,
            select_metric="ar_greedy_tau",
            reinit_mtp_fusion=False,
            seq_len=16384,
            weight_decay=0.01,
            seed=5001,
            steps=150,
            lr=5e-4,
            lr_schedule="wsd",
            lr_min_ratio=0.1,
            lr_decay_steps=0,
            warmup_steps=80,
            val_pct=1.0,
        )
    )
    fp1500_from_pilot = {**fp150, "steps": 1500, "lr_decay_steps": 250}
    tdo.verify_resume_fingerprint(fp150, fp1500_from_pilot, allow_step_extension=True)
    fp1500 = tdo.build_resume_fingerprint(
        argparse.Namespace(
            data_mix="v2",
            loss_mode="e2e_kl_ce",
            dpace_target="both",
            teacher_top_k=0,
            teacher_top_p=1.0,
            ja_nothink_weight=0.0,
            select_metric="ar_greedy_tau",
            reinit_mtp_fusion=False,
            seq_len=16384,
            weight_decay=0.01,
            seed=5001,
            steps=1500,
            lr=8e-5,
            lr_schedule="wsd",
            lr_min_ratio=0.1,
            lr_decay_steps=250,
            warmup_steps=80,
            val_pct=1.0,
        )
    )
    fp3000 = {**fp1500, "steps": 3000, "lr_schedule": "cosine", "lr_decay_steps": 0, "lr": 4e-5}
    with pytest.raises(ValueError, match="mismatch"):
        tdo.verify_resume_fingerprint(fp1500, fp3000, allow_step_extension=False)
    tdo.verify_resume_fingerprint(fp1500, fp3000, allow_step_extension=True)
    tdo.verify_resume_fingerprint(fp3000, fp3000, allow_step_extension=True)  # preemption retry exact match
    with pytest.raises(ValueError, match="> saved steps"):
        tdo.verify_resume_fingerprint(fp3000, {**fp3000, "steps": 2000}, allow_step_extension=True)
    with pytest.raises(ValueError, match="immutable"):
        tdo.verify_resume_fingerprint(fp1500, {**fp3000, "seed": 9999}, allow_step_extension=True)


def test_collect_stratified_val_domain_rows_and_phase6c_modal_presets(monkeypatch) -> None:
    import train_dfly2_online as tdo

    class _CharTok:
        SPECIAL = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]

        def encode(self, text, add_special_tokens=False):
            out, i = [], 0
            while i < len(text):
                for j, sp in enumerate(self.SPECIAL):
                    if text.startswith(sp, i):
                        out.append(100000 + j)
                        i += len(sp)
                        break
                else:
                    out.append(ord(text[i]))
                    i += 1
            return out

    tok = _CharTok()
    samples = []
    for idx in range(20):
        eff, think = (("none", False), ("low", True), ("medium", True), ("xhigh", True))[idx % 4]
        doc = dv.encode_chat(tok, f"k{idx}", "src", f"Q {idx}", "s" if think else "", f"A {idx}", think=think, reasoning_effort=eff)
        assert doc is not None
        samples.append((torch.tensor(doc.ids), torch.tensor(doc.mask), torch.zeros(len(doc.ids), dtype=torch.long)))

    it_mixed = iter([samples[0], *samples])  # include duplicate at start
    sel, counts, hashes = tdo.collect_stratified_val_domain_rows(lambda: next(it_mixed), 8, tok, stratify_efforts=True, domain="en")
    assert len(sel) == 8 and len(set(hashes)) == 8
    assert set(counts.keys()) == {"none", "low", "medium", "xhigh"}

    only_med = []
    for idx in range(64):
        doc = dv.encode_chat(tok, f"m{idx}", "src", f"QM {idx}", "s", "A", think=True, reasoning_effort="medium")
        assert doc is not None
        only_med.append((torch.tensor(doc.ids), torch.tensor(doc.mask), torch.zeros(len(doc.ids), dtype=torch.long)))
    it_med = iter(only_med)
    sel_fb, counts_fb, _ = tdo.collect_stratified_val_domain_rows(lambda: next(it_med), 8, tok, stratify_efforts=True, domain="math")
    assert len(sel_fb) == 8 and counts_fb == {"medium": 8}

    # Phase 6C Modal preset tests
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
        base_ids = dict(
            ja_think_hf_id="higa2515/p6-ja-qwen38-27b",
            ja_think_revision="rev0",
            en_think_hf_id="higa2515/p6-en-qwen38-27b",
            en_think_revision="rev1",
            code_think_hf_id="higa2515/p6-code-qwen38-27b",
            code_think_revision="rev2",
            math_think_hf_id="higa2515/p6-math-qwen38-27b",
            math_think_revision="rev3",
        )
        # Non-smoke requires explicit ja_think_hf_id as well as en/code/math IDs & revisions
        no_ja = {k: v for k, v in base_ids.items() if k != "ja_think_hf_id"}
        with pytest.raises(ValueError, match="ja_think_hf_id"):
            mtp.resolve_modal_config({"preset": "phase6-c-angelspec", **no_ja}, smoke=False)

        c6a = mtp.resolve_modal_config({"preset": "phase6-c-angelspec", **base_ids}, smoke=False)
        assert c6a["seq_len"] == 16384 and c6a["val_samples"] == 64
        assert c6a["ja_nothink_weight"] == pytest.approx(0.0)
        assert c6a["en_own_weight"] == pytest.approx(0.60)
        assert c6a["code_own_weight"] == pytest.approx(0.70)
        assert c6a["math_own_weight"] == pytest.approx(0.70)
        assert c6a["lr_schedule"] == "wsd" and c6a["lr_decay_steps"] == 250

        c6c = mtp.resolve_modal_config({"preset": "phase6-c-compat", **base_ids}, smoke=False)
        assert c6c["run_id"] == "dfly2-p6c-compat" and c6c["seq_len"] == 16384 and c6c["lr_schedule"] == "wsd"

        c_smoke = mtp.resolve_modal_config({"preset": "phase6-c-angelspec"}, smoke=True)
        assert c_smoke["run_id"] == "dfly2-p6c-angelspec-smoke"
        assert c_smoke["steps"] == 20 and c_smoke["val_samples"] == 16

        c_ext = mtp.resolve_modal_config(
            {
                "preset": "phase6-c-angelspec",
                **base_ids,
                "steps": 3000,
                "allow_step_extension": True,
                "resume_from_pre_decay": True,
            },
            smoke=False,
        )
        assert c_ext["steps"] == 3000
        assert c_ext["allow_step_extension"] is True
        assert c_ext["resume_from_pre_decay"] is True
    finally:
        sys.modules.pop("modal_train_phase5", None)


def test_confidence_head_l2_norm_and_decoupled_grad_clip() -> None:
    import train_dfly2_online as tdo
    from qsa_dfly2.model import AcceptRatePredictor

    # 1. AcceptRatePredictor zero-init, scale invariance, bounded gradient, and metadata contract
    head = AcceptRatePredictor(16)
    h_big = torch.randn(4, 6, 16) * 1000.0
    logits_0 = head(h_big)
    assert torch.equal(logits_0, torch.zeros(4, 6))
    assert torch.allclose(torch.sigmoid(logits_0), torch.full((4, 6), 0.5))

    with torch.no_grad():
        head.proj.weight.normal_(std=0.2)
        head.proj.bias.fill_(0.15)
    h_unit = torch.randn(4, 6, 16)
    assert torch.allclose(head(h_unit * 100.0), head(h_unit), atol=1e-5)

    head.zero_grad(set_to_none=True)
    loss_h = F.binary_cross_entropy_with_logits(head(h_big), torch.ones(4, 6))
    loss_h.backward()
    assert head.proj.weight.grad is not None
    # Normalized single-example gradient has norm <= 1.0 (mean over 24 samples <= 1.0)
    assert float(head.proj.weight.grad.float().norm().item()) <= 1.0 + 1e-5

    cfg = _tiny_cfg(enable_confidence_head=True, mtp_fusion_mode="broadcast")
    assert cfg.checkpoint_metadata()["confidence_input_norm"] == "l2"
    assert _tiny_cfg(enable_confidence_head=False, mtp_fusion_mode="broadcast").checkpoint_metadata()["confidence_input_norm"] == "none"

    fp_base = argparse.Namespace(
        data_mix="v2", loss_mode="exact", dpace_target="overlap", teacher_top_k=0, teacher_top_p=1.0,
        ja_nothink_weight=0.0, select_metric="ar_greedy_tau", reinit_mtp_fusion=False, seq_len=8192,
        weight_decay=0.01, steps=1500, enable_confidence_head=True,
    )
    fp_l2 = tdo.build_resume_fingerprint(fp_base)
    assert fp_l2["confidence_input_norm"] == "l2"
    fp_off = tdo.build_resume_fingerprint(argparse.Namespace(**(vars(fp_base) | {"enable_confidence_head": False})))
    assert fp_off["confidence_input_norm"] == "none"
    pre_l2_saved = {k: v for k, v in fp_l2.items() if k != "confidence_input_norm"}
    with pytest.raises(ValueError, match="confidence_input_norm"):
        tdo.verify_resume_fingerprint(pre_l2_saved, fp_l2, allow_step_extension=False)
    fp_l2_ext = tdo.build_resume_fingerprint(argparse.Namespace(**(vars(fp_base) | {"steps": 3000})))
    with pytest.raises(ValueError, match="confidence_input_norm"):
        tdo.verify_resume_fingerprint(pre_l2_saved, fp_l2_ext, allow_step_extension=True)

    # 2. MasterWeightMuonAdamW decouples confidence_head.* clipping & preserves NaN safety
    def _clone_model(m: DFly2Drafter) -> DFly2Drafter:
        m2 = DFly2Drafter(cfg).to(dtype=torch.bfloat16)
        m2.load_state_dict(m.state_dict())
        return m2

    torch.manual_seed(11)
    m_ref = DFly2Drafter(cfg).to(dtype=torch.bfloat16)
    m_huge = _clone_model(m_ref)
    opt_ref = MasterWeightMuonAdamW(m_ref, lr=1e-3, betas=(0.9, 0.95))
    opt_huge = MasterWeightMuonAdamW(m_huge, lr=1e-3, betas=(0.9, 0.95))

    def _set_small_backbone_grads(m: DFly2Drafter, conf_norm_target: float) -> float:
        for n, p in m.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith("confidence_head."):
                if n == "confidence_head.proj.weight":
                    g = torch.zeros_like(p)
                    g[0, 0] = conf_norm_target
                    p.grad = g
                else:
                    p.grad = torch.zeros_like(p)
            else:
                p.grad = torch.full_like(p, 1e-4)
        bb = [p.grad.float() for n, p in m.named_parameters() if p.grad is not None and not n.startswith("confidence_head.")]
        return float(torch.linalg.vector_norm(torch.stack([g.norm(2) for g in bb])).item())

    expected_bb_gn = _set_small_backbone_grads(m_ref, 0.0)
    assert expected_bb_gn < 1.0
    _set_small_backbone_grads(m_huge, 500.0)

    gn_ref, ok_ref = tdo.clip_and_step_optimizer(opt_ref, m_ref, torch.tensor(1.0), max_norm=1.0)
    assert opt_ref.last_conf_grad_norm == pytest.approx(0.0)
    gn_huge, ok_huge = tdo.clip_and_step_optimizer(opt_huge, m_huge, torch.tensor(1.0), max_norm=1.0)
    assert opt_huge.last_conf_grad_norm == pytest.approx(500.0)
    assert ok_ref and ok_huge
    assert gn_ref == pytest.approx(expected_bb_gn, rel=1e-4)
    assert gn_huge == pytest.approx(gn_ref, rel=1e-4)
    for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_huge.named_parameters()):
        if not n1.startswith("confidence_head."):
            assert torch.equal(p1, p2), f"backbone weight {n1} was altered by huge confidence_head grad"

    # Inject NaN in confidence_head.proj.weight -> must reject step without mutating weights
    snap_bb = m_huge.layers[0].self_attn.q_proj.weight.detach().clone()
    snap_conf = m_huge.confidence_head.proj.weight.detach().clone()
    _set_small_backbone_grads(m_huge, 0.0)
    m_huge.confidence_head.proj.weight.grad.fill_(float("nan"))
    gn_nan, ok_nan = tdo.clip_and_step_optimizer(opt_huge, m_huge, torch.tensor(1.0), max_norm=1.0)
    assert ok_nan is False and math.isnan(gn_nan)
    assert opt_huge.last_conf_grad_norm is not None and math.isnan(opt_huge.last_conf_grad_norm)
    assert torch.equal(m_huge.layers[0].self_attn.q_proj.weight, snap_bb)
    assert torch.equal(m_huge.confidence_head.proj.weight, snap_conf)

    # Inject NaN in backbone weight -> must reject step without mutating confidence_head or backbone
    _set_small_backbone_grads(m_huge, 0.25)
    m_huge.layers[0].self_attn.q_proj.weight.grad.fill_(float("nan"))
    gn_bb_nan, ok_bb_nan = tdo.clip_and_step_optimizer(opt_huge, m_huge, torch.tensor(1.0), max_norm=1.0)
    assert ok_bb_nan is False and math.isnan(gn_bb_nan)
    assert torch.equal(m_huge.layers[0].self_attn.q_proj.weight, snap_bb)
    assert torch.equal(m_huge.confidence_head.proj.weight, snap_conf)

    # 3. MasterWeightAdamW decouples confidence_head.* via clip_and_step_optimizer
    m_aw_ref = _clone_model(m_ref)
    m_aw_huge = _clone_model(m_ref)
    opt_aw_ref = tdo.MasterWeightAdamW(tdo.build_optimizer_param_groups(m_aw_ref, 0.01), lr=1e-3)
    opt_aw_huge = tdo.MasterWeightAdamW(tdo.build_optimizer_param_groups(m_aw_huge, 0.01), lr=1e-3)
    _set_small_backbone_grads(m_aw_ref, 0.0)
    _set_small_backbone_grads(m_aw_huge, 500.0)
    gn_aw_ref, ok_aw_ref = tdo.clip_and_step_optimizer(opt_aw_ref, m_aw_ref, torch.tensor(1.0), max_norm=1.0)
    assert opt_aw_ref.last_conf_grad_norm == pytest.approx(0.0)
    gn_aw_huge, ok_aw_huge = tdo.clip_and_step_optimizer(opt_aw_huge, m_aw_huge, torch.tensor(1.0), max_norm=1.0)
    assert opt_aw_huge.last_conf_grad_norm == pytest.approx(500.0)
    assert ok_aw_ref and ok_aw_huge and gn_aw_huge == pytest.approx(gn_aw_ref, rel=1e-4)
    for (n1, p1), (_, p2) in zip(m_aw_ref.named_parameters(), m_aw_huge.named_parameters()):
        if not n1.startswith("confidence_head."):
            assert torch.equal(p1, p2)

    # 4. Plain torch.optim.AdamW fallback decouples confidence_head.* and records last_conf_grad_norm
    m_plain_ref = DFly2Drafter(cfg).to(dtype=torch.float32)
    m_plain_ref.load_state_dict(m_ref.state_dict())
    m_plain_huge = DFly2Drafter(cfg).to(dtype=torch.float32)
    m_plain_huge.load_state_dict(m_ref.state_dict())
    opt_plain_ref = torch.optim.AdamW(tdo.build_optimizer_param_groups(m_plain_ref, 0.01), lr=1e-3)
    opt_plain_huge = torch.optim.AdamW(tdo.build_optimizer_param_groups(m_plain_huge, 0.01), lr=1e-3)
    _set_small_backbone_grads(m_plain_ref, 0.0)
    _set_small_backbone_grads(m_plain_huge, 500.0)
    gn_pl_ref, ok_pl_ref = tdo.clip_and_step_optimizer(opt_plain_ref, m_plain_ref, torch.tensor(1.0), max_norm=1.0)
    gn_pl_huge, ok_pl_huge = tdo.clip_and_step_optimizer(opt_plain_huge, m_plain_huge, torch.tensor(1.0), max_norm=1.0)
    assert ok_pl_ref and ok_pl_huge and gn_pl_huge == pytest.approx(gn_pl_ref, rel=1e-4)
    assert getattr(opt_plain_ref, "last_conf_grad_norm", None) == pytest.approx(0.0)
    assert getattr(opt_plain_huge, "last_conf_grad_norm", None) == pytest.approx(500.0)
    for (n1, p1), (_, p2) in zip(m_plain_ref.named_parameters(), m_plain_huge.named_parameters()):
        if not n1.startswith("confidence_head."):
            assert torch.equal(p1, p2)


def test_warmstart_rejects_pre_l2_confidence_head(tmp_path: Path) -> None:
    cfg = _tiny_cfg(enable_confidence_head=True, mtp_fusion_mode="broadcast")
    m = DFly2Drafter(cfg).to(dtype=torch.bfloat16)

    pre_l2_meta = cfg.checkpoint_metadata()
    pre_l2_meta.pop("confidence_input_norm", None)
    pre_l2_ckpt = tmp_path / "pre_l2.safetensors"
    save_weights(m.state_dict(), pre_l2_ckpt, metadata=pre_l2_meta)
    with pytest.raises(RuntimeError, match="confidence_input_norm"):
        load_drafter_warmstart(DFly2Drafter(cfg), pre_l2_ckpt, torch.device("cpu"))

    l2_ckpt = tmp_path / "l2_ok.safetensors"
    save_weights(m.state_dict(), l2_ckpt, metadata=cfg.checkpoint_metadata())
    missing = load_drafter_warmstart(DFly2Drafter(cfg), l2_ckpt, torch.device("cpu"))
    assert missing == []


def test_fast_kernel_guard_and_modal_image_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    import train_dfly2_online as tdo

    fake_fla = types.ModuleType("fla")
    fake_cc = types.ModuleType("causal_conv1d")
    fake_cc.causal_conv1d_fn = lambda x, w, activation=None: x
    fake_cc.causal_conv1d_update = lambda *a, **kw: None

    # 1. Missing causal_conv1d fails fast on CUDA unless explicitly opted out
    monkeypatch.setitem(sys.modules, "fla", fake_fla)
    monkeypatch.setitem(sys.modules, "causal_conv1d", None)
    with pytest.raises(RuntimeError, match="causal_conv1d"):
        tdo.verify_fast_kernels(torch.device("cuda"), allow_slow_pytorch_fallback=False)
    res_cc_allow = tdo.verify_fast_kernels(torch.device("cuda"), allow_slow_pytorch_fallback=True)
    assert res_cc_allow == {"fla": True, "causal_conv1d": False}

    # 2. Missing fla fails fast on CUDA unless explicitly opted out
    monkeypatch.setitem(sys.modules, "fla", None)
    monkeypatch.setitem(sys.modules, "causal_conv1d", fake_cc)
    with pytest.raises(RuntimeError, match="fla"):
        tdo.verify_fast_kernels(torch.device("cuda"), allow_slow_pytorch_fallback=False)
    res_fla_allow = tdo.verify_fast_kernels(torch.device("cuda"), allow_slow_pytorch_fallback=True)
    assert res_fla_allow == {"fla": False, "causal_conv1d": True}

    # 3. CPU device never fails even when both fast kernels are absent
    monkeypatch.setitem(sys.modules, "fla", None)
    monkeypatch.setitem(sys.modules, "causal_conv1d", None)
    assert tdo.verify_fast_kernels(torch.device("cpu")) == {"fla": False, "causal_conv1d": False}

    # 4. Modal image must enforce causal-conv1d + sm_120 without silent '|| true' bypass
    modal_src = (REPO_ROOT / "scripts" / "modal_train_phase5.py").read_text(encoding="utf-8")
    assert "causal-conv1d || true" not in modal_src
    assert "wheels.astral.sh/simple/cu128/causal-conv1d/" in modal_src
    assert "causal_conv1d_fn" in modal_src
    assert "sm_120" in modal_src



