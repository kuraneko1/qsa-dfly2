"""CPU unit tests for the Phase 5 data pipeline (src/qsa_dfly2/data_v2.py) and the greedy-aware loss options."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from qsa_dfly2 import data_v2 as dv  # noqa: E402
from qsa_dfly2.fast_ops import _lk_dpace_from_logits_lean, _topk_dpace_from_logits, greedy_chain_metrics  # noqa: E402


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
    assert dv.conv_own_ja({**good, "n_answer_tokens": 5}) is None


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
