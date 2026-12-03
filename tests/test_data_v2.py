"""CPU unit tests for the Phase 5 data pipeline (src/qsa_dfly2/data_v2.py) and the greedy-aware loss options."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from qsa_dfly2 import data_v2 as dv  # noqa: E402
from qsa_dfly2.fast_ops import (  # noqa: E402
    _build_quant_config,
    _lk_dpace_from_logits_lean,
    _topk_dpace_from_logits,
    fast_chunked_lk_dpace_loss,
    gather_block_kv_fixed,
    greedy_chain_metrics,
    sampling_acceptance_metrics,
)
from qsa_dfly2.model import DFly2Config, DFly2Drafter, _gqa_sdpa  # noqa: E402
from train_dfly2 import save_weights, write_manifest  # noqa: E402
from train_dfly2_online import (  # noqa: E402
    AsyncGDriveUploader,
    MasterWeightAdamW,
    StratifiedTokenStream,
    _atomic_torch_save,
    _finite_or_none,
    build_optimizer_param_groups,
    build_resume_fingerprint,
    clip_and_step_optimizer,
    domain_chunk_divisor,
    normalize_resume_fingerprint,
    rclone_upload_file,
    sort_domains_by_length,
    verify_resume_best_manifest,
)


class CharTok:
    """Stand-in tokenizer: one id per character, special tokens as single ids."""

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


def test_render_prompt_matches_official_template_shapes():
    think = dv.render_prompt("質問", think=True)
    assert think.startswith("<|im_start|>system\nReasoning effort is set to xhigh.")
    assert think.endswith("<|im_start|>user\n質問<|im_end|>\n<|im_start|>assistant\n<think>\n")
    nothink = dv.render_prompt("質問", think=False)
    assert nothink == "<|im_start|>user\n質問<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    medium = dv.render_prompt("q", think=True, reasoning_effort="medium")
    assert not medium.startswith("<|im_start|>system")
    with_sys = dv.render_prompt("q", think=True, system="Be terse.")
    assert with_sys.startswith("<|im_start|>system\nReasoning effort is set to xhigh.")
    assert "\n\nBe terse.<|im_end|>\n" in with_sys


def test_split_think_variants():
    assert dv.split_think("<think>\nplan\n</think>\n\nanswer") == ("plan", "answer")
    assert dv.split_think("<think>plan</think>answer") == ("plan", "answer")  # ukisai style, no newlines
    assert dv.split_think("just an answer") == (None, "just an answer")


def test_encode_chat_masks_only_the_completion():
    tok = CharTok()
    doc = dv.encode_chat(tok, "k", "src", "hi", "r", "ok", think=True)
    p = tok.encode(dv.render_prompt("hi", True))
    assert doc.mask == [False] * len(p) + [True] * (len(doc.ids) - len(p))
    assert doc.ids[len(p):] == tok.encode("r\n</think>\n\nok<|im_end|>")
    nt = dv.encode_chat(tok, "k", "src", "hi", None, "ok", think=False)
    assert nt.ids[-3:] == [ord("o"), ord("k"), 100001]


def test_takenoko_is_rendered_nothink():
    tok = CharTok()
    d = dv.conv_takenoko({"id": "x", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}, tok)
    prompt_len = d.mask.index(True)
    assert d.ids[:prompt_len] == tok.encode("<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_own_ja_filters():
    good = {"id": "a", "finish_reason": "stop", "has_think_close": True, "input_ids": [1, 2, 3], "loss_mask": [0, 1, 1],
            "n_answer_tokens": 100}
    assert dv.conv_own_ja(good).mask == [False, True, True]
    assert dv.conv_own_ja({**good, "finish_reason": "exact_loop_abort"}) is None
    assert dv.conv_own_ja({**good, "has_think_close": False}) is None
    assert dv.conv_own_ja({**good, "n_answer_tokens": 2}) is None
    assert dv.conv_own_ja({**good, "n_answer_tokens": 4}) is not None


def test_pretok_and_jonas_masks():
    d = dv.conv_pretok()({"id": "w", "input_ids": [5, 6, 7, 8], "n_prompt_tokens": 2})
    assert d.mask == [False, False, True, True]
    j = dv.conv_jonas({"id": "j", "finish": "stop", "prompt_ids": [1, 2], "completion_ids": [3]})
    assert j.ids == [1, 2, 3] and j.mask == [False, False, True]
    assert dv.conv_jonas({"id": "j", "finish": "length", "prompt_ids": [1], "completion_ids": [3]}) is None


def test_doc_to_row_one_doc_per_row_bucketed():
    doc = dv.Doc(list(range(10, 1310)), [False] * 300 + [True] * 1000, "s", "k")
    ids, msk, did = dv.doc_to_row(doc, seq_len=8192, buckets=(1024, 2048, 4096, 8192))
    assert len(ids) == 2048 and ids[:1300] == doc.ids  # starts at the document's first token
    assert ids[1300:] == [dv.PAD_ID] * 748 and not any(msk[1300:]) and did[1300:] == [-1] * 748
    # truncation keeps the head, never a tail without its prompt
    long = dv.Doc(list(range(9000)), [False] * 100 + [True] * 8900, "s", "k")
    ids2, msk2, _ = dv.doc_to_row(long, seq_len=8192)
    assert len(ids2) == 8192 and ids2[0] == 0 and sum(msk2) == 8092
    # prompt longer than seq_len -> no generated token left -> dropped
    assert dv.doc_to_row(dv.Doc(list(range(9000)), [False] * 8500 + [True] * 500, "s", "k"), seq_len=8192) is None


def test_anchor_pool_starts_at_first_generated_token():
    mask = torch.tensor([False] * 4 + [True] * 10 + [False] * 6)
    doc = torch.tensor([0] * 14 + [-1] * 6)
    pool = dv.anchor_pool_v2(mask, doc, gamma=5)
    assert pool.tolist() == [4, 5, 6, 7, 8]  # anchor + 5 labels must all be generated tokens


def test_sample_anchors_without_replacement():
    pool = torch.arange(1000)
    a = dv.sample_anchors(pool, anchors_per_seq=512, anchor_batch=128)
    assert a.numel() == 512 and a.unique().numel() == 512
    b = dv.sample_anchors(torch.arange(300), anchors_per_seq=512, anchor_batch=128)
    assert b.numel() == 256 and b.unique().numel() == 256
    c = dv.sample_anchors(torch.arange(50), anchors_per_seq=512, anchor_batch=128)
    assert c.numel() == 128  # one chunk with replacement
    assert dv.sample_anchors(torch.empty(0, dtype=torch.long), 512, 128).numel() == 0


def test_heldout_is_stable_and_about_one_percent():
    keys = [f"doc-{i}" for i in range(20000)]
    held = [k for k in keys if dv.is_heldout(k, 1.0)]
    assert 120 < len(held) < 280
    assert held == [k for k in keys if dv.is_heldout(k, 1.0)]
    assert not any(dv.is_heldout(k, 0.0) for k in keys[:100])


def test_greedy_chain_metrics_counts_until_first_miss():
    torch.manual_seed(0)
    V, H, G = 8, 8, 3
    head = torch.eye(V, H)
    # teacher argmax per slot = data token -> chain may continue; drafter matches slots 1,2 then misses 3
    t_h = torch.zeros(1, G, H); d_h = torch.zeros(1, G, H)
    for k, tid in enumerate([1, 2, 3]):
        t_h[0, k, tid] = 5.0
    d_h[0, 0, 1] = 5.0; d_h[0, 1, 2] = 5.0; d_h[0, 2, 7] = 5.0
    data = torch.tensor([[1, 2, 3]])
    tau, slots, n = greedy_chain_metrics(d_h, t_h, head, data)
    assert n == 1 and tau == 3.0 and slots == [1.0, 1.0, 0.0]
    # dataset token differs from teacher argmax at slot 1 -> slot 1 counts, chain stops
    tau2, slots2, _ = greedy_chain_metrics(d_h, t_h, head, torch.tensor([[4, 2, 3]]))
    assert tau2 == 2.0 and slots2 == [1.0, 0.0, 0.0]
    # shortlist without token 1 -> slot 1 cannot be drafted
    mask = torch.ones(V, dtype=torch.bool); mask[1] = False
    tau3, _, _ = greedy_chain_metrics(d_h, t_h, head, data, draft_vocab_mask=mask)
    assert tau3 == 1.0


def test_dpace_target_changes_weights_and_ce_is_optional():
    torch.manual_seed(1)
    d = torch.randn(4, 5, 32)
    t = torch.randn(4, 5, 32) * 3
    data = torch.randint(0, 32, (4, 5))
    base = _lk_dpace_from_logits_lean(d, t, data, dpace_target="data")
    arg = _lk_dpace_from_logits_lean(d, t, data, dpace_target="teacher_argmax")
    assert not torch.allclose(base, arg)
    ce = _lk_dpace_from_logits_lean(d, t, data, dpace_target="teacher_argmax", argmax_ce_weight=0.2)
    assert ce > arg
    tk = _topk_dpace_from_logits(d, t, data, topk=8, dpace_target="teacher_argmax")
    tk_ce = _topk_dpace_from_logits(d, t, data, topk=8, dpace_target="teacher_argmax", argmax_ce_weight=0.2)
    assert torch.isfinite(tk) and tk_ce > tk
    # identical logits -> zero divergence loss whatever the D-PACE reference
    assert _lk_dpace_from_logits_lean(t, t, data, dpace_target="teacher_argmax").abs() < 1e-6


def test_doc_to_row_rejects_fragmented_or_unanchored_masks():
    # Fragmented mask: 8 True tokens total, but max contiguous run is 4 < gamma+1 (6)
    frag_mask = [False, True, True, True, True, False, True, True, True, True, False]
    assert not dv.has_valid_anchor(frag_mask, gamma=5)
    assert dv.doc_to_row(dv.Doc(list(range(len(frag_mask))), frag_mask, "s", "k"), seq_len=64, gamma=5) is None

    # Length 6 with msk[0]==True: sum==6, yet anchor_pool_v2 requires index >= 1 so no valid anchor exists
    len6 = [True] * 6
    assert not dv.has_valid_anchor(len6, gamma=5)
    assert dv.doc_to_row(dv.Doc(list(range(6)), len6, "s", "k"), seq_len=64, gamma=5) is None

    # Contiguous run of 6 starting at index 1 -> accepted and anchor_pool_v2 is non-empty
    ok_mask = [False] + [True] * 6
    row = dv.doc_to_row(dv.Doc(list(range(7)), ok_mask, "s", "k"), seq_len=64, gamma=5)
    assert row is not None
    pool = dv.anchor_pool_v2(torch.tensor(row[1]), torch.tensor(row[2]), gamma=5)
    assert pool.tolist() == [1]


def test_key_fn_matches_converters_and_skips_pre_conv_tokenization(monkeypatch):
    tok = CharTok()
    srcs = {s.name: s for lst in dv.make_sources().values() for s, _ in lst}
    samples = {
        "ja_think": {"id": "ja1", "finish_reason": "stop", "has_think_close": True, "input_ids": [1, 2, 3],
                     "loss_mask": [0, 1, 1], "n_answer_tokens": 30},
        "takenoko": {"id": "tk1", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]},
        "whittle_code": {"id": "wh1", "kind": "code", "input_ids": [1, 2, 3], "n_prompt_tokens": 1},
        "dao_code": {"primary_id": "da1", "row_id": "r1", "source": "opencodeinstruct",
                     "input_ids": [1, 2], "loss_mask": [0, 1]},
        "mero_code": {"domain": "code", "messages": [{"role": "user", "content": "u"},
                                                     {"role": "assistant", "content": "<think>t</think>a"}]},
        "jonas_code": {"id": "jn1", "domain": "code", "finish": "stop", "prompt_ids": [1], "completion_ids": [2]},
        "ukisai": {"trial_name": "uk1", "conversations": [{"role": "user", "content": "u"},
                                                          {"role": "assistant", "content": "<think>t</think>a"}]},
    }
    for name, row in samples.items():
        s = srcs[name]
        doc = s.conv(row, tok)
        assert doc is not None
        assert doc.source == name
        assert s.key_fn(row) == doc.key

    # iter_docs must check key_fn before calling conv so excluded split docs are never tokenized
    conv_calls: list[str] = []
    val_key = next(f"k-{i}" for i in range(1000) if dv.is_heldout(f"k-{i}", 1.0))
    train_key = next(f"k-{i}" for i in range(1000) if not dv.is_heldout(f"k-{i}", 1.0))
    fake_rows = [
        {"id": train_key, "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]},
        {"id": val_key, "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]},
    ]
    monkeypatch.setattr(dv, "_rows_once", lambda *a, **kw: iter(fake_rows))

    def _counting_conv(row, tok):
        conv_calls.append(row["id"])
        return dv.conv_takenoko(row, tok)

    test_src = dv.Source("takenoko", "unused", "takenoko", "*.jsonl", _counting_conv, (),
                         key_fn=lambda r: str(r["id"]))
    val_docs = list(dv.iter_docs(test_src, tok, seed=0, split="val", val_pct=1.0, max_epochs=1))
    assert [d.key for d in val_docs] == [val_key]
    assert conv_calls == [val_key]


def test_stratified_stream_propagates_stop_iteration(monkeypatch):
    monkeypatch.setattr(
        dv,
        "build_domain_streams",
        lambda *a, **kw: {
            "math": iter([]),
            "code": iter([([1] * 16, [True] * 16, [0] * 16)]),
            "en": iter([]),
            "ja": iter([]),
        },
    )
    stream = StratifiedTokenStream(CharTok(), seq_len=16, queue_size=2, data_mix="v2")
    try:
        ids, _, _ = stream.next_seq("code")
        assert ids.shape == (16,)
        with pytest.raises(RuntimeError, match="exhausted"):
            stream.next_seq("math")
    finally:
        stream.close()


def test_greedy_chain_metrics_oracle_and_teacher_temp():
    torch.manual_seed(2)
    V, H, G = 8, 8, 3
    head = torch.eye(V, H)
    t_h = torch.zeros(2, G, H)
    d_h = torch.zeros(2, G, H)
    for b in range(2):
        for k, tid in enumerate([1, 2, 3]):
            t_h[b, k, tid] = 5.0
    # Row 0: drafter matches slots 1,2,3 and data matches t_arg -> tau=4, oracle=4
    d_h[0, 0, 1] = d_h[0, 1, 2] = d_h[0, 2, 3] = 5.0
    # Row 1: drafter misses slot 1, data differs at slot 1 -> tau=1, oracle=2 (slot 1 reachable, stops after slot 1)
    d_h[1, 0, 7] = d_h[1, 1, 2] = d_h[1, 2, 3] = 5.0
    data = torch.tensor([[1, 2, 3], [4, 2, 3]])

    tau3, slots3, n3 = greedy_chain_metrics(d_h, t_h, head, data)
    tau5, slots5, n5, oracle_tau, agree = greedy_chain_metrics(d_h, t_h, head, data, return_oracle=True)
    assert (tau3, slots3, n3) == (tau5, slots5, n5)
    assert n5 == 2 and tau5 == 2.5 and oracle_tau == 3.0
    assert abs(agree - (5.0 / 6.0)) < 1e-6

    # teacher_temp scaling yields finite grads and exact 0 at d==t when temp=1.0
    d_req = torch.randn(4, 5, 16, requires_grad=True)
    t_log = torch.randn(4, 5, 16) * 2.0
    loss_sharp = _lk_dpace_from_logits_lean(d_req, t_log, dpace_target="teacher_argmax", teacher_temp=0.85)
    loss_sharp.backward()
    assert torch.isfinite(loss_sharp) and torch.isfinite(d_req.grad).all()
    loss_tk = _topk_dpace_from_logits(d_req.detach(), t_log, topk=8, dpace_target="teacher_argmax", teacher_temp=0.85)
    assert torch.isfinite(loss_tk)
    assert _lk_dpace_from_logits_lean(t_log, t_log, dpace_target="teacher_argmax", teacher_temp=1.0).abs() < 1e-6


def test_sort_domains_by_length_and_equal_balance():
    rows = {
        "math": (torch.zeros(4096, dtype=torch.long),),
        "code": (torch.zeros(8192, dtype=torch.long),),
        "en": (torch.zeros(8192, dtype=torch.long),),
        "ja": (torch.zeros(1024, dtype=torch.long),),
    }
    ordered = sort_domains_by_length(rows)
    assert ordered == ["ja", "math", "code", "en"]

    chunks = {"math": 8, "code": 8, "en": 8, "ja": 2}
    # Under equal balancing, sum_{chunks in dom} 1 / denom == 1 / n_active for every active domain
    for d, c in chunks.items():
        denom = domain_chunk_divisor(chunks, d, "equal")
        assert abs(c / denom - 0.25) < 1e-9
    assert domain_chunk_divisor(chunks, "ja", "chunk") == 26.0


def test_sampling_acceptance_metrics_matches_naive_dense_reference():
    torch.manual_seed(7)
    A, G, H, V = 4, 3, 12, 32
    d_h = torch.randn(A, G, H)
    t_h = torch.randn(A, G, H)
    head = torch.randn(V, H) * 0.6
    mask = torch.arange(V) < 24

    def _naive_filter(logits: torch.Tensor, temp: float, k: int, p: float, vmask=None) -> torch.Tensor:
        x = logits.float() / temp
        if vmask is not None:
            x = x.masked_fill(~vmask, float("-inf"))
        s_x, s_idx = torch.sort(x, dim=-1, descending=True)
        ranks = torch.arange(x.shape[-1])
        s_x = s_x.masked_fill(ranks >= k, float("-inf"))
        s_probs = torch.softmax(s_x, dim=-1)
        keep = (torch.cumsum(s_probs, dim=-1) - s_probs) < p
        s_probs = torch.where(keep, s_probs, torch.zeros_like(s_probs))
        s_probs = s_probs / s_probs.sum(dim=-1, keepdim=True)
        return torch.zeros_like(s_probs).scatter(-1, s_idx, s_probs)

    tau, slots, n = sampling_acceptance_metrics(
        d_h, t_h, head, draft_vocab_mask=mask, temperature=1.0, top_k=20, top_p=0.95,
    )
    p_ref = _naive_filter(t_h @ head.t(), 1.0, 20, 0.95, None)
    q_ref = _naive_filter(d_h @ head.t(), 1.0, 20, 0.95, mask)
    acc_ref = torch.minimum(p_ref, q_ref).sum(dim=-1)
    tau_ref = float((1.0 + torch.cumprod(acc_ref.double(), dim=-1).sum(dim=-1)).mean())
    assert n == A
    assert abs(tau - tau_ref) < 1e-4
    for s_got, s_exp in zip(slots, acc_ref.mean(dim=0).tolist()):
        assert abs(s_got - s_exp) < 2e-4

    tau_id, slots_id, _ = sampling_acceptance_metrics(t_h, t_h, head, temperature=1.0, top_k=20, top_p=0.95)
    assert abs(tau_id - (1.0 + G)) < 1e-4
    assert slots_id == [1.0, 1.0, 1.0]


def test_fast_chunked_lk_dpace_loss_nucleus_mode():
    torch.manual_seed(11)
    A, G, H, V = 4, 3, 8, 32
    head = torch.randn(V, H) * 0.5
    t_h = torch.randn(A, G, H)
    d_bad = torch.randn(A, G, H, requires_grad=True)
    d_good = (t_h.detach() + 0.05 * torch.randn_like(t_h)).requires_grad_(True)

    for mode in ("topk", "exact"):
        loss_bad = fast_chunked_lk_dpace_loss(
            d_bad, t_h, head, chunk_blocks=2, loss_mode=mode, topk=16,
            dpace_target="overlap", teacher_top_k=5, teacher_top_p=0.95,
        )
        loss_good = fast_chunked_lk_dpace_loss(
            d_good, t_h, head, chunk_blocks=2, loss_mode=mode, topk=16,
            dpace_target="overlap", teacher_top_k=5, teacher_top_p=0.95,
        )
        assert torch.isfinite(loss_bad) and torch.isfinite(loss_good)
        assert float(loss_good.detach()) < float(loss_bad.detach())
        loss_bad.backward()
        assert d_bad.grad is not None and torch.isfinite(d_bad.grad).all()
        d_bad.grad = None


def test_build_optimizer_param_groups_no_decay():
    cfg = DFly2Config(
        hidden_size=32, intermediate_size=64, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, rope_dim=4, paired_layers=(0,), gamma=2,
    )
    drafter = DFly2Drafter(cfg)
    groups = build_optimizer_param_groups(drafter, weight_decay=0.01)
    wd_by_id = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    assert wd_by_id[id(drafter.mask_emb)] == 0.0
    assert wd_by_id[id(drafter.inj_gate)] == 0.0
    assert wd_by_id[id(drafter.inj_norm_emb.weight)] == 0.0
    assert wd_by_id[id(drafter.correction.block_gate_bias)] == 0.0
    assert wd_by_id[id(drafter.layers[0].self_attn.q_norm.weight)] == 0.0
    assert wd_by_id[id(drafter.layers[0].self_attn.q_proj.weight)] == 0.01
    assert wd_by_id[id(drafter.layers[0].mlp.up_proj.weight)] == 0.01
    assert wd_by_id[id(drafter.inj_proj.weight)] == 0.01


def test_make_sources_ja_nothink_weight():
    ja_think_only = dv.make_sources(ja_nothink_weight=0.0)["ja"]
    assert len(ja_think_only) == 1
    assert ja_think_only[0][0].name == "ja_think" and ja_think_only[0][1] == 1.0

    ja_default = dv.make_sources()["ja"]
    assert [(s.name, w) for s, w in ja_default] == [("ja_think", 0.6), ("takenoko", 0.4)]


def test_conv_think_messages_rejects_empty_and_preserves_system():
    tok = CharTok()
    conv = dv.conv_think_messages("ukisai", msg_key="conversations")
    # Empty <think>\n\n</think> must be rejected instead of mislabeled Think-ON
    empty_row = {
        "trial_name": "t_empty",
        "conversations": [
            {"role": "system", "content": "Use tool foo."},
            {"role": "user", "content": "Run foo"},
            {"role": "assistant", "content": "<think>\n\n</think>\n\nDone"},
        ],
    }
    assert conv(empty_row, tok) is None

    valid_row = {
        "trial_name": "t_ok",
        "conversations": [
            {"role": "system", "content": "Use tool foo."},
            {"role": "user", "content": "Run foo"},
            {"role": "assistant", "content": "<think>Step 1</think>Done"},
        ],
    }
    doc = conv(valid_row, tok)
    assert doc is not None
    expected_prompt = tok.encode(dv.render_prompt("Run foo", think=True, system="Use tool foo."))
    assert doc.ids[: len(expected_prompt)] == expected_prompt
    assert doc.mask == [False] * len(expected_prompt) + [True] * (len(doc.ids) - len(expected_prompt))


def test_write_manifest_excludes_staging_checkpoints_and_tmp(tmp_path: Path):
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    (out_dir / "best.safetensors").write_bytes(b"weights")
    (out_dir / ".gdrive_stage").mkdir()
    (out_dir / ".gdrive_stage" / "best.safetensors").write_bytes(b"staging")
    (out_dir / "checkpoints").mkdir()
    (out_dir / "checkpoints" / "resume_state.pt").write_bytes(b"ckpt")
    (out_dir / "checkpoints" / "resume_state.pt.tmp").write_bytes(b"tmp")
    (out_dir / "extra.tmp").write_bytes(b"tmp")

    cfg = DFly2Config(
        hidden_size=32, intermediate_size=64, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, rope_dim=4, paired_layers=(0,), gamma=2,
    )
    write_manifest(out_dir, cfg, {"run_id": "r1"}, None)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    paths = {entry["path"] for entry in manifest["files"]}
    assert paths == {"best.safetensors", "config.json"}


def test_sampling_acceptance_metrics_shortlist_mass():
    torch.manual_seed(13)
    A, G, H, V = 3, 2, 8, 32
    d_h = torch.randn(A, G, H)
    t_h = torch.randn(A, G, H)
    head = torch.randn(V, H) * 0.6
    mask = torch.arange(V) < 18

    tau3, slots3, n3 = sampling_acceptance_metrics(
        d_h, t_h, head, draft_vocab_mask=mask, temperature=1.0, top_k=20, top_p=0.95,
    )
    tau4, slots4, n4, mass = sampling_acceptance_metrics(
        d_h, t_h, head, draft_vocab_mask=mask, temperature=1.0, top_k=20, top_p=0.95,
        return_shortlist_mass=True,
    )
    assert (tau3, slots3, n3) == (tau4, slots4, n4)

    # Naive shortlist mass check under top_k=20 -> top_p=0.95
    s_x, s_idx = torch.sort((t_h @ head.t()).float(), dim=-1, descending=True)
    ranks = torch.arange(V)
    s_x = s_x.masked_fill(ranks >= 20, float("-inf"))
    s_probs = torch.softmax(s_x, dim=-1)
    keep = (torch.cumsum(s_probs, dim=-1) - s_probs) < 0.95
    s_probs = torch.where(keep, s_probs, torch.zeros_like(s_probs))
    s_probs = s_probs / s_probs.sum(dim=-1, keepdim=True)
    p_full = torch.zeros_like(s_probs).scatter(-1, s_idx, s_probs)
    mass_ref = float((p_full * mask.float()).sum(dim=-1).mean())
    assert abs(mass - mass_ref) < 1e-5


def test_stratified_stream_timeout_and_resume_fingerprint(monkeypatch):
    import time

    def _slow_stream(*a, **kw):
        def _gen():
            time.sleep(1.0)
            yield ([1] * 8, [True] * 8, [0] * 8)

        return {d: _gen() for d in ("math", "code", "en", "ja")}

    monkeypatch.setattr(dv, "build_domain_streams", _slow_stream)
    stream = StratifiedTokenStream(CharTok(), seq_len=8, queue_size=2, data_mix="v2")
    try:
        with pytest.raises(TimeoutError, match="timed out"):
            stream.next_seq("math", timeout=0.05)
    finally:
        stream.close()

    base = argparse.Namespace(
        data_mix="v2", loss_mode="topk", dpace_target="overlap",
        teacher_top_k=0, teacher_top_p=1.0, ja_nothink_weight=0.0,
        select_metric="sampling_tau", reinit_mtp_fusion=False, seq_len=8192, weight_decay=0.01,
    )
    changed = argparse.Namespace(**(vars(base) | {"loss_mode": "exact", "reinit_mtp_fusion": True}))
    assert build_resume_fingerprint(base) != build_resume_fingerprint(changed)


def test_gather_block_kv_fixed_matches_naive_bshd():
    torch.manual_seed(17)
    h_kv, seq_len, head_dim = 4, 32, 16
    n_anchors, max_top_k, block_size = 6, 4, 4
    k_seq = torch.randn(h_kv, seq_len, head_dim)
    v_seq = torch.randn(h_kv, seq_len, head_dim)
    anchors = torch.tensor([5, 6, 11, 15, 20, 29], dtype=torch.long)
    top_blocks = torch.tensor(
        [
            [0, 1, -1, -1],
            [1, 0, -1, -1],
            [2, 0, 1, -1],
            [3, 1, 0, -1],
            [2, 4, 5, 1],
            [6, 7, 3, 2],
        ],
        dtype=torch.int32,
    )

    ctx_k, ctx_v, ctx_mask = gather_block_kv_fixed(
        k_seq, v_seq, top_blocks, anchors, max_top_k_blocks=max_top_k, block_size=block_size,
    )
    assert ctx_k.shape == (n_anchors, h_kv, (max_top_k + 1) * block_size, head_dim)
    assert ctx_v.shape == ctx_k.shape
    assert ctx_mask.shape == (n_anchors, 1, 1, (max_top_k + 1) * block_size)
    assert ctx_k.transpose(1, 2).is_contiguous()
    assert ctx_v.transpose(1, 2).is_contiguous()

    # Exact parity against original H_kv-first gather formulation
    row = anchors - 1
    current = row // block_size
    ranked = top_blocks.long().masked_fill(top_blocks.long() == current.unsqueeze(1), -1)
    blocks = torch.cat((ranked, current.unsqueeze(1)), dim=1)
    tok_idx = (blocks.unsqueeze(-1) * block_size + torch.arange(block_size)).reshape(n_anchors, -1)
    ref_valid = (tok_idx >= 0) & (tok_idx <= row.unsqueeze(1)) & (tok_idx < seq_len)
    safe = tok_idx.clamp(0, seq_len - 1).reshape(-1)
    ref_k = k_seq.index_select(1, safe).view(h_kv, n_anchors, -1, head_dim).transpose(0, 1).contiguous()
    ref_v = v_seq.index_select(1, safe).view(h_kv, n_anchors, -1, head_dim).transpose(0, 1).contiguous()
    assert torch.equal(ctx_k, ref_k)
    assert torch.equal(ctx_v, ref_v)
    assert torch.equal(ctx_mask, ref_valid.unsqueeze(1).unsqueeze(2))

    # Parity under SDPA attention with non-contiguous BHSD (BSHD) stride
    q = torch.randn(n_anchors, h_kv, 3, head_dim)
    out_bshd = torch.nn.functional.scaled_dot_product_attention(q, ctx_k, ctx_v, attn_mask=ctx_mask)
    out_ref = torch.nn.functional.scaled_dot_product_attention(q, ref_k, ref_v, attn_mask=ctx_mask)
    assert torch.allclose(out_bshd, out_ref, atol=1e-6, rtol=1e-5)


def test_save_weights_atomic_and_cleans_tmp(tmp_path, monkeypatch):
    from safetensors import torch as st_torch

    out_path = tmp_path / "best.safetensors"
    sd_init = {"w": torch.tensor([1.0, 2.0], dtype=torch.float32)}
    saved = save_weights(sd_init, out_path)
    assert saved == out_path
    assert not (tmp_path / "best.safetensors.tmp").exists()
    assert torch.equal(st_torch.load_file(str(out_path))["w"], sd_init["w"])

    def _boom_save_file(_tensors, path_str):
        Path(path_str).write_bytes(b"partial-corrupt")
        raise RuntimeError("simulated disk error")

    monkeypatch.setattr(st_torch, "save_file", _boom_save_file)
    with pytest.raises(RuntimeError, match="simulated disk error"):
        save_weights({"w": torch.tensor([9.0, 9.0], dtype=torch.float32)}, out_path)

    assert not (tmp_path / "best.safetensors.tmp").exists()
    assert torch.equal(st_torch.load_file(str(out_path))["w"], sd_init["w"])


def test_gqa_sdpa_folded_matches_reference_forward_and_backward():
    torch.manual_seed(123)
    bsz, n_kv, n_rep, l_q, l_k, head_dim = 2, 4, 6, 6, 32, 16
    n_q = n_kv * n_rep
    grad_out = torch.randn(bsz, n_q, l_q, head_dim, dtype=torch.float32)

    q_base = torch.randn(bsz, n_q, l_q, head_dim, dtype=torch.float32)
    k_base = torch.randn(bsz, n_kv, l_k, head_dim, dtype=torch.float32)
    v_base = torch.randn(bsz, n_kv, l_k, head_dim, dtype=torch.float32)

    mask_4d = torch.ones(bsz, 1, 1, l_k, dtype=torch.bool)
    mask_4d[0, :, :, 17:] = False
    mask_4d[1, :, :, 25:] = False

    for bshd in (False, True):
        q_ref = q_base.clone().requires_grad_(True)
        k_ref = k_base.clone().requires_grad_(True)
        v_ref = v_base.clone().requires_grad_(True)
        out_ref = torch.nn.functional.scaled_dot_product_attention(
            q_ref, k_ref, v_ref, attn_mask=mask_4d, is_causal=False, enable_gqa=True,
        )
        out_ref.backward(grad_out)

        q_fold = q_base.clone().requires_grad_(True)
        if bshd:
            k_fold = k_base.transpose(1, 2).contiguous().transpose(1, 2).detach().requires_grad_(True)
            v_fold = v_base.transpose(1, 2).contiguous().transpose(1, 2).detach().requires_grad_(True)
        else:
            k_fold = k_base.clone().requires_grad_(True)
            v_fold = v_base.clone().requires_grad_(True)
        out_fold = _gqa_sdpa(q_fold, k_fold, v_fold, mask_4d, n_kv=n_kv, n_rep=n_rep)
        out_fold.backward(grad_out)

        assert torch.allclose(out_fold, out_ref, atol=1e-6, rtol=1e-5)
        assert torch.allclose(q_fold.grad, q_ref.grad, atol=1e-5, rtol=1e-4)
        assert torch.allclose(k_fold.grad, k_ref.grad, atol=1e-5, rtol=1e-4)
        assert torch.allclose(v_fold.grad, v_ref.grad, atol=1e-5, rtol=1e-4)

    # Fallback path when attn_mask has non-singleton query dim (B, 1, L_q, L_k)
    mask_q = torch.ones(bsz, 1, l_q, l_k, dtype=torch.bool)
    mask_q[:, :, 3:, 20:] = False
    out_ref_q = torch.nn.functional.scaled_dot_product_attention(
        q_base, k_base, v_base, attn_mask=mask_q, is_causal=False, enable_gqa=True,
    )
    out_fb_q = _gqa_sdpa(q_base, k_base, v_base, mask_q, n_kv=n_kv, n_rep=n_rep)
    assert torch.allclose(out_fb_q, out_ref_q, atol=1e-6, rtol=1e-5)


def test_build_quant_config_disables_inductor_mutation():
    class _WithInductorFlag:
        def __init__(self, granularity=None, set_inductor_config=True):
            self.granularity = granularity
            self.set_inductor_config = set_inductor_config

    class _WithoutInductorFlag:
        def __init__(self, granularity=None):
            self.granularity = granularity

    cfg_default = _build_quant_config(_WithInductorFlag, granularity="per_row")
    assert cfg_default.set_inductor_config is False
    assert cfg_default.granularity == "per_row"

    cfg_explicit = _build_quant_config(_WithInductorFlag, set_inductor_config=True)
    assert cfg_explicit.set_inductor_config is True

    cfg_legacy = _build_quant_config(_WithoutInductorFlag, granularity="per_tensor")
    assert cfg_legacy.granularity == "per_tensor"


def test_rclone_upload_timeout_and_uploader_tracks_best_step(tmp_path, monkeypatch):
    import subprocess
    import train_dfly2_online as tdo

    src = tmp_path / "best.safetensors"
    src.write_bytes(b"ok")

    def _timeout_run(*args, **kwargs):
        assert kwargs.get("timeout") == 12.0
        raise subprocess.TimeoutExpired(cmd="rclone", timeout=12.0)

    monkeypatch.setattr(subprocess, "run", _timeout_run)
    assert rclone_upload_file(src, "gdrive:dummy", timeout_sec=12.0) is False

    seen = []

    def _fake_upload(local_path, gdrive_dest, remote_name=None, timeout_sec=300.0):
        seen.append((Path(local_path).name, gdrive_dest, remote_name))
        return True

    monkeypatch.setattr(tdo, "rclone_upload_file", _fake_upload)
    uploader = AsyncGDriveUploader("gdrive:dummy", tmp_path / ".gdrive_stage")
    man = tmp_path / "manifest.json"
    man.write_text("{}", encoding="utf-8")
    uploader.submit([(src, "best.safetensors"), (man, "manifest.json")], best_step_tag=250)
    uploader.wait_idle()
    assert uploader.last_uploaded_best_step == 250
    assert [x[2] for x in seen] == ["best.safetensors", "manifest.json"]


def test_ja_think_hf_id_override_and_resume_fingerprint():
    default_ja = dv.make_sources(ja_nothink_weight=0.0)["ja"]
    assert default_ja[0][0].hf_id == dv.DEFAULT_JA_THINK_HF_ID

    custom_id = "higa2515/ja-think-qwen38-27b-t10"
    custom_ja = dv.make_sources(ja_nothink_weight=0.0, ja_think_hf_id=custom_id)["ja"]
    assert custom_ja[0][0].hf_id == custom_id

    base = argparse.Namespace(
        data_mix="v2", loss_mode="exact", dpace_target="overlap",
        teacher_top_k=0, teacher_top_p=1.0, ja_nothink_weight=0.0,
        select_metric="sampling_tau", reinit_mtp_fusion=False, seq_len=8192, weight_decay=0.01,
    )
    fp_omitted = build_resume_fingerprint(base)
    assert fp_omitted["ja_think_hf_id"] == dv.DEFAULT_JA_THINK_HF_ID

    fp_default = build_resume_fingerprint(argparse.Namespace(**(vars(base) | {"ja_think_hf_id": dv.DEFAULT_JA_THINK_HF_ID})))
    fp_custom = build_resume_fingerprint(argparse.Namespace(**(vars(base) | {"ja_think_hf_id": custom_id})))
    assert fp_omitted == fp_default
    assert fp_custom != fp_default


def test_master_weight_adamw_prevents_bf16_underflow_and_skips_nonfinite():
    # Plain BF16 AdamW stalls at lr=5e-6 when |w| ~ 0.01 (half-ULP ~ 3.9e-5 > lr), while MasterWeightAdamW moves cleanly
    w_init = torch.full((4, 4), 0.01, dtype=torch.bfloat16)
    lin_bf16 = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    lin_master = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        lin_bf16.weight.copy_(w_init)
        lin_master.weight.copy_(w_init)

    opt_plain = torch.optim.AdamW(build_optimizer_param_groups(lin_bf16), lr=5e-6)
    opt_master = MasterWeightAdamW(build_optimizer_param_groups(lin_master), lr=5e-6)

    for _ in range(20):
        opt_plain.zero_grad(set_to_none=True)
        lin_bf16.weight.grad = torch.ones_like(lin_bf16.weight)
        opt_plain.step()

        opt_master.zero_grad(set_to_none=True)
        lin_master.weight.grad = torch.ones_like(lin_master.weight)
        gnorm, stepped = clip_and_step_optimizer(opt_master, lin_master, torch.tensor(1.0), max_norm=100.0)
        assert stepped is True and gnorm > 0.0

    # Plain BF16 weight barely/never clears half-ULP at lr=5e-6 over 20 steps
    assert torch.equal(lin_bf16.weight, w_init)
    # MasterWeightAdamW accumulates in FP32 across steps and updates the BF16 model weights accurately
    master_diff = float((opt_master._pairs[0][1].detach() - 0.01).abs().max().item())
    assert master_diff > 8e-5
    assert not torch.equal(lin_master.weight, w_init)

    # State dict round-trip preserves exact FP32 master weights
    saved_sd = opt_master.state_dict()
    lin_reload = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    opt_reload = MasterWeightAdamW(build_optimizer_param_groups(lin_reload), lr=5e-6)
    opt_reload.load_state_dict(saved_sd)
    assert torch.equal(opt_reload._pairs[0][1], opt_master._pairs[0][1])
    assert torch.equal(lin_reload.weight, lin_master.weight)

    # Non-finite gradient or loss skips step without corrupting weights
    snap_bf16 = lin_master.weight.detach().clone()
    snap_fp32 = opt_master._pairs[0][1].detach().clone()
    lin_master.weight.grad = torch.full_like(lin_master.weight, float("nan"))
    gn_nan, stepped_nan = clip_and_step_optimizer(opt_master, lin_master, torch.tensor(1.0), max_norm=1.0)
    assert stepped_nan is False and not math.isfinite(gn_nan)
    assert torch.equal(lin_master.weight, snap_bf16)
    assert torch.equal(opt_master._pairs[0][1], snap_fp32)

    lin_master.weight.grad = torch.ones_like(lin_master.weight)
    gn_loss_inf, stepped_inf = clip_and_step_optimizer(opt_master, lin_master, torch.tensor(float("inf")), max_norm=1.0)
    assert stepped_inf is False and math.isfinite(gn_loss_inf)
    assert torch.equal(lin_master.weight, snap_bf16)


def test_async_gdrive_uploader_aborts_manifest_and_cleans_pending(tmp_path, monkeypatch):
    import train_dfly2_online as tdo

    stage_dir = tmp_path / "tmp_stage"
    src_b = tmp_path / "best.safetensors"
    src_m = tmp_path / "manifest.json"
    src_b.write_bytes(b"weights")
    src_m.write_text('{"ok": true}', encoding="utf-8")

    # 1. When best.safetensors fails, manifest.json in the same batch must NOT upload and stage files must clean up
    calls = []

    def _fail_best(local_path, gdrive_dest, remote_name=None, timeout_sec=None):
        calls.append(remote_name)
        return remote_name != "best.safetensors"

    monkeypatch.setattr(tdo, "rclone_upload_file", _fail_best)
    uploader = AsyncGDriveUploader("gdrive:dummy", stage_dir)
    uploader.submit([(src_b, "best.safetensors"), (src_m, "manifest.json")], best_step_tag=50)
    uploader.wait_idle()
    assert calls == ["best.safetensors"]
    assert uploader.last_uploaded_best_step is None
    assert list(stage_dir.glob("*")) == []

    # 2. Overwriting _pending unlinks superseded staged files
    import threading
    gate = threading.Event()
    seen2 = []

    def _blocking_upload(local_path, gdrive_dest, remote_name=None, timeout_sec=None):
        seen2.append(remote_name)
        if len(seen2) == 1:
            gate.wait(timeout=2.0)
        return True

    monkeypatch.setattr(tdo, "rclone_upload_file", _blocking_upload)
    uploader.submit([(src_b, "best.safetensors")], best_step_tag=100)
    uploader.submit([(src_b, "best.safetensors")], best_step_tag=150)  # sets _pending (staged 150)
    assert len(list(stage_dir.glob("*"))) <= 2  # active(100) + pending(150)
    uploader.submit([(src_b, "best.safetensors")], best_step_tag=200)  # replaces pending(150) -> unlinks 150
    gate.set()
    uploader.wait_idle()
    assert uploader.last_uploaded_best_step == 200
    assert list(stage_dir.glob("*")) == []


def test_resume_fingerprint_legacy_compat_and_atomic_save_cleanup(tmp_path, monkeypatch):
    base = argparse.Namespace(
        data_mix="v2", loss_mode="exact", dpace_target="overlap",
        teacher_top_k=0, teacher_top_p=1.0, ja_nothink_weight=0.0,
        ja_think_hf_id=dv.DEFAULT_JA_THINK_HF_ID, ja_think_revision="",
        optimizer_precision="bf16", seed=5001,
        select_metric="sampling_tau", reinit_mtp_fusion=False, seq_len=8192, weight_decay=0.01,
    )
    legacy_saved = {
        "data_mix": "v2", "loss_mode": "exact", "dpace_target": "overlap",
        "teacher_top_k": 0, "teacher_top_p": 1.0, "ja_nothink_weight": 0.0,
        "select_metric": "sampling_tau", "reinit_mtp_fusion": False, "seq_len": 8192, "weight_decay": 0.01,
    }
    cur_legacy = build_resume_fingerprint(base)
    assert normalize_resume_fingerprint(legacy_saved, cur_legacy) == cur_legacy

    cur_fp32_t10 = build_resume_fingerprint(argparse.Namespace(**(vars(base) | {
        "ja_think_hf_id": "higa2515/ja-think-qwen38-27b-t10",
        "optimizer_precision": "fp32_master",
        "seed": 5002,
    })))
    assert normalize_resume_fingerprint(legacy_saved, cur_fp32_t10) != cur_fp32_t10

    explicit_saved = build_resume_fingerprint(base)
    cur_diff_seed = build_resume_fingerprint(argparse.Namespace(**(vars(base) | {"seed": 5002})))
    assert normalize_resume_fingerprint(explicit_saved, cur_diff_seed) != cur_diff_seed

    target_pt = tmp_path / "resume_state.pt"

    def _boom(*args, **kwargs):
        Path(args[1]).write_bytes(b"partial")
        raise RuntimeError("disk full")

    monkeypatch.setattr(torch, "save", _boom)
    with pytest.raises(RuntimeError, match="disk full"):
        _atomic_torch_save({"x": 1}, target_pt)
    assert not target_pt.exists()
    assert not target_pt.with_suffix(".pt.tmp").exists()


def test_verify_resume_best_manifest_and_finite_or_none(tmp_path):
    assert _finite_or_none(float("nan")) is None
    assert _finite_or_none(float("inf")) is None
    assert _finite_or_none(float("-inf")) is None
    assert _finite_or_none(1.25) == 1.25

    assert verify_resume_best_manifest(tmp_path, 2.0, 50) == (2.0, 50)

    best_p = tmp_path / "best.safetensors"
    save_weights({"w": torch.ones(2, 2)}, best_p)
    with pytest.raises(RuntimeError, match="without"):
        verify_resume_best_manifest(tmp_path, 2.0, 50)

    write_manifest(tmp_path, DFly2Config(), {"best_tau": 2.9, "best_step": 300}, None)
    assert verify_resume_best_manifest(tmp_path, 2.5, 250) == (2.9, 300)

    best_p.write_bytes(b"corrupted-generation")
    with pytest.raises(RuntimeError, match="sha256"):
        verify_resume_best_manifest(tmp_path, 2.5, 250)


def test_async_gdrive_uploader_same_ms_batches_do_not_collide(tmp_path, monkeypatch):
    import threading
    import train_dfly2_online as tdo

    stage_dir = tmp_path / "tmp_stage"
    src_b = tmp_path / "best.safetensors"
    src_m = tmp_path / "manifest.json"
    src_b.write_bytes(b"weights")
    src_m.write_text('{"ok": true}', encoding="utf-8")

    started = threading.Event()
    gate = threading.Event()
    seen: list[tuple[bool, str | None]] = []

    def _blocking_upload(local_path, gdrive_dest, remote_name=None, timeout_sec=None):
        seen.append((Path(local_path).exists(), remote_name))
        if len(seen) == 1:
            started.set()
            gate.wait(timeout=2.0)
        return True

    monkeypatch.setattr(tdo.time, "time", lambda: 1000.0)
    monkeypatch.setattr(tdo, "rclone_upload_file", _blocking_upload)

    uploader = AsyncGDriveUploader("gdrive:dummy", stage_dir)
    uploader.submit([(src_b, "best.safetensors")], best_step_tag=100)
    assert started.wait(timeout=2.0)
    uploader.submit([(src_b, "best.safetensors")], best_step_tag=200)
    uploader.submit([(src_b, "best.safetensors"), (src_m, "manifest.json")], best_step_tag=300)
    gate.set()
    uploader.wait_idle()

    assert len(seen) == 3
    assert all(existed for existed, _ in seen)
    assert uploader.last_uploaded_best_step == 300
    assert list(stage_dir.glob("*")) == []


def test_master_weight_state_dict_cpu_isolated_and_modal_final_commit_retries(tmp_path, monkeypatch):
    import importlib
    import types

    lin = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    opt = MasterWeightAdamW(build_optimizer_param_groups(lin), lr=1e-3)
    sd = opt.state_dict()
    mw_saved = sd["master_weights"][0]
    assert mw_saved.device.type == "cpu"
    mw_snap = mw_saved.clone()

    lin.weight.grad = torch.ones_like(lin.weight)
    clip_and_step_optimizer(opt, lin, torch.tensor(1.0), max_norm=100.0)
    assert torch.equal(mw_saved, mw_snap)
    assert not torch.equal(opt._pairs[0][1].cpu(), mw_snap)

    class _FakeImage:
        @classmethod
        def from_registry(cls, *a, **kw):
            return cls()

        def apt_install(self, *a, **kw):
            return self

        def run_commands(self, *a, **kw):
            return self

        def pip_install(self, *a, **kw):
            return self

        def add_local_dir(self, *a, **kw):
            return self

    class _FakeApp:
        def __init__(self, *a, **kw):
            pass

        def function(self, *a, **kw):
            return lambda fn: fn

        def local_entrypoint(self, *a, **kw):
            return lambda fn: fn

    class _FakeVol:
        def commit(self):
            pass

    class _FakeVolume:
        @staticmethod
        def from_name(*a, **kw):
            return _FakeVol()

    class _FakeSecret:
        @staticmethod
        def from_dict(d):
            return d

    fake_modal = types.ModuleType("modal")
    fake_modal.Image = _FakeImage
    fake_modal.App = _FakeApp
    fake_modal.Volume = _FakeVolume
    fake_modal.Secret = _FakeSecret

    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    monkeypatch.delitem(sys.modules, "modal_train_phase5", raising=False)
    for k in (
        "HF_HOME", "TORCHINDUCTOR_CACHE_DIR", "TORCHINDUCTOR_FX_GRAPH_CACHE",
        "TORCHINDUCTOR_AUTOGRAD_CACHE", "TRITON_CACHE_DIR", "PYTHONPATH",
        "PYTHONUNBUFFERED", "HF_XET_HIGH_PERFORMANCE", "PYTORCH_CUDA_ALLOC_CONF",
    ):
        monkeypatch.setenv(k, "")

    try:
        mtp = importlib.import_module("modal_train_phase5")
        monkeypatch.setattr(mtp, "_VOL_ROOT", tmp_path / "vol")
        monkeypatch.setattr(mtp.time, "sleep", lambda *_: None)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (12, 0))
        monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_120"])
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "Fake RTX PRO 6000")
        monkeypatch.setattr(mtp, "_verify_modal_fast_kernels", lambda *_: None)

        calls = 0

        def _always_fail_commit():
            nonlocal calls
            calls += 1
            raise RuntimeError("commit down")

        monkeypatch.setattr(mtp.vol, "commit", _always_fail_commit)

        def _make_popen(rc: int):
            class _FakeProc:
                def __init__(self, *a, **kw):
                    self.stdout = iter(["[step 00001/1] loss=1.0\n"])

                def poll(self):
                    return 0

                def wait(self, timeout=None):
                    return rc

                def terminate(self):
                    pass

                def kill(self):
                    pass

            return _FakeProc

        # Case A: rc=0, _summarize_run_result + restore parity succeed -> final commit failure retries 3x and raises
        run_ok_dir = tmp_path / "vol" / "runs" / "smoke-commit-ok"
        (run_ok_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (run_ok_dir / "best.safetensors").write_bytes(b"ok")
        (run_ok_dir / "checkpoints" / "resume_state.pt").write_bytes(b"ok")
        (run_ok_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "summary": {
                        "status": "done",
                        "completed_step": 1,
                        "successful_steps": 1,
                        "skipped_steps": 0,
                        "best_step": 1,
                        "best_tau": 2.5,
                    }
                }
            ),
            encoding="utf-8",
        )
        (run_ok_dir / "metrics.jsonl").write_text(
            "\n".join(
                [
                    json.dumps({"phase": "eval", "step": 0, "mean_tau": 2.1, "ar_greedy_tau": 2.0, "val_anchors": 8}),
                    json.dumps({"phase": "eval", "step": 1, "mean_tau": 2.5, "ar_greedy_tau": 2.4, "val_anchors": 8}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(mtp, "_verify_smoke_restore_subprocess", lambda *a, **kw: None)
        monkeypatch.setattr(mtp.subprocess, "Popen", _make_popen(0))
        with pytest.raises(RuntimeError, match="Final Modal Volume commit failed"):
            mtp._execute_train(run_id="smoke-commit-ok", steps=1, no_warm_start=True, is_smoke=True)
        assert calls == 4

        # Case B: rc=1 -> commit still retried 3x best-effort, original child error preserved
        calls = 0
        monkeypatch.setattr(mtp.subprocess, "Popen", _make_popen(1))
        with pytest.raises(RuntimeError, match="exited with code 1"):
            mtp._execute_train(run_id="smoke-commit-fail", steps=1, no_warm_start=True, is_smoke=True)
        assert calls == 4
    finally:
        sys.modules.pop("modal_train_phase5", None)


def test_mero_medium_vs_ukisai_xhigh_effort():
    tok = CharTok()
    srcs_en = {s.name: s for s, _ in dv.make_sources()["en"]}
    mero_conv = srcs_en["mero_en"].conv
    ukisai_conv = srcs_en["ukisai"].conv

    doc_mero = mero_conv(
        {"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "<think>t</think>hi"}]},
        tok,
    )
    doc_ukisai = ukisai_conv(
        {
            "trial_name": "t1",
            "conversations": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "<think>t</think>hi"}],
        },
        tok,
    )
    assert doc_mero is not None and doc_ukisai is not None

    pref_med = tok.encode(dv.render_prompt("Hello", think=True, reasoning_effort="medium"))
    pref_xh = tok.encode(dv.render_prompt("Hello", think=True, reasoning_effort="xhigh"))
    xh_marker = tok.encode(dv.REASONING_INSTRUCTIONS["xhigh"])
    assert doc_mero.ids[: len(pref_med)] == pref_med
    assert dv._find_subseq(doc_mero.ids, xh_marker) == -1
    assert doc_ukisai.ids[: len(pref_xh)] == pref_xh
    assert dv._find_subseq(doc_ukisai.ids, xh_marker) >= 0


def test_user_prompt_hash_effort_inference_and_stream_exclusion(monkeypatch):
    class _DecTok(CharTok):
        def decode(self, ids, skip_special_tokens=False):
            inv = {100000 + i: sp for i, sp in enumerate(self.SPECIAL)}
            return "".join(inv[x] if x in inv else chr(x) for x in ids)

    char_tok = CharTok()
    dec_tok = _DecTok()
    user_prefix = char_tok.encode("<|im_start|>user\n", add_special_tokens=False)
    im_end_id = char_tok.encode("<|im_end|>", add_special_tokens=False)[0]

    for tok in (char_tok, dec_tok):
        for eff, think in (("none", False), ("low", True), ("medium", True), ("xhigh", True)):
            doc = dv.encode_chat(
                tok,
                f"k_{eff}",
                "src",
                f"Solve   Task {eff}",
                "step" if think else "",
                "done",
                think=think,
                reasoning_effort=eff,
            )
            assert doc is not None
            assert dv.infer_effort_bucket_from_ids(doc.ids, doc.mask, tok) == eff

    d1 = dv.encode_chat(dec_tok, "k1", "s", "  Hello   WORLD ", "step", "ans", think=True, reasoning_effort="low")
    d2 = dv.encode_chat(dec_tok, "k2", "s", "hello world", "other", "ans2", think=True, reasoning_effort="xhigh")
    assert d1 is not None and d2 is not None
    turn_ids = dv.extract_user_turn_ids(d1.ids, user_prefix, im_end_id)
    assert turn_ids == dec_tok.encode("Hello   WORLD", add_special_tokens=False)
    h1 = dv.user_prompt_hash_from_ids(d1.ids, user_prefix, im_end_id, dec_tok)
    h2 = dv.user_prompt_hash_from_ids(d2.ids, user_prefix, im_end_id, dec_tok)
    assert h1 is not None and h1 == h2
    assert dv.user_prompt_hash_from_ids(d1.ids, user_prefix, im_end_id, char_tok) is not None

    fresh = dv.encode_chat(dec_tok, "k_ok", "s", "Completely fresh prompt", "step", "ans", think=True, reasoning_effort="medium")
    assert fresh is not None
    rows_by_dom = {
        "math": [
            (d2.ids, d2.mask, [0] * len(d2.ids)),  # collides with d1 prompt hash -> skipped
            (fresh.ids, fresh.mask, [0] * len(fresh.ids)),
        ],
        "code": [(fresh.ids, fresh.mask, [0] * len(fresh.ids))],
        "en": [(fresh.ids, fresh.mask, [0] * len(fresh.ids))],
        "ja": [(fresh.ids, fresh.mask, [0] * len(fresh.ids))],
    }
    monkeypatch.setattr(dv, "build_domain_streams", lambda *a, **kw: {k: iter(v) for k, v in rows_by_dom.items()})
    stream = StratifiedTokenStream(
        dec_tok,
        seq_len=2048,
        queue_size=4,
        data_mix="v2",
        exclude_user_prompt_hashes={h1},
    )
    try:
        seq, _, _ = stream.next_seq("math")
        assert seq.tolist() == fresh.ids
        assert stream.stats.get("_val_leak_skipped", 0) == 1
    finally:
        stream.close()


def test_iter_docs_retries_transient_errors_without_disabling(monkeypatch):
    tok = CharTok()
    sleeps: list[float] = []
    monkeypatch.setattr(dv.time, "sleep", lambda s: sleeps.append(float(s)))

    good_row = {
        "id": next(f"row-{i}" for i in range(1000) if not dv.is_heldout(f"row-{i}", 1.0)),
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
    }

    def _flaky_rows(src, seed, epoch, local_dir):
        if epoch < 3:
            raise ConnectionError(f"hf hiccup {epoch}")
        return iter([good_row])

    monkeypatch.setattr(dv, "_rows_once", _flaky_rows)
    src = dv.Source("takenoko", "unused", "takenoko", "*.jsonl", dv.conv_takenoko, (),
                    key_fn=lambda r: str(r["id"]))
    docs = list(dv.iter_docs(src, tok, seed=0, split="train", val_pct=1.0, max_epochs=4))
    assert len(docs) == 1
    assert sleeps == [2.0, 4.0, 8.0]

    # Empty split without exceptions still disables after epoch 1
    epochs_seen: list[int] = []

    def _empty_rows(src, seed, epoch, local_dir):
        epochs_seen.append(epoch)
        return iter([])

    monkeypatch.setattr(dv, "_rows_once", _empty_rows)
    empty_docs = list(dv.iter_docs(src, tok, seed=0, split="train", val_pct=1.0, max_epochs=5))
    assert empty_docs == []
    assert epochs_seen == [0, 1]
