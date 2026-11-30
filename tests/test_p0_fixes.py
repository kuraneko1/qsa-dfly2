"""CPU unit tests for all P0 fixes from Phase 4 G4 external code review."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from qsa_dfly2.fast_ops import fast_chunked_lk_dpace_loss, gather_block_kv_fixed
from qsa_dfly2.model import ZeroCenteredRMSNorm, dpace_position_weights, lk_dpace_loss
from qsa_dfly2.model import DFly2Config
from train_dfly2 import write_manifest
from train_dfly2_online import _blend_streams, _pack_text_to_seq_stream, build_anchor_pools


def test_p0_1_gather_block_kv_fixed_union_and_dedup() -> None:
    torch.manual_seed(0)
    H, L, D = 4, 40, 8
    block_size = 4
    max_k = 6  # smaller than L//4 = 10 to test both <max_k and ==max_k
    k_seq = torch.arange(H * L * D, dtype=torch.float32).view(H, L, D)
    v_seq = -k_seq

    # Anchors covering A % 4 in {0, 1, 2, 3}, including near start and near end
    anchors = torch.tensor([4, 5, 6, 7, 16, 21, 30, 35], dtype=torch.long)
    # Mix valid blocks, duplicate current block, future blocks, and -1 invalid slots
    top_blocks = torch.tensor([
        [0, -1, -1, -1, -1, -1],   # A=4 (cur_blk=1, <A tokens in cur_blk = none)
        [0, 1, -1, -1, -1, -1],    # A=5 (cur_blk=1 already in top_blocks -> must dedup!)
        [0, 2, -1, -1, -1, -1],    # A=6 (cur_blk=1 missing from top_blocks -> must union! blk 2 is future)
        [0, 1, 3, -1, -1, -1],     # A=7 (cur_blk=1 present, blk 3 future)
        [0, 2, 3, 4, 5, 6],        # A=16 (cur_blk=4, 5/6 future)
        [0, 1, 3, 4, 8, -1],       # A=21 (cur_blk=5 missing -> must union! tok 20 must be included!)
        [1, 2, 4, 6, 7, 9],        # A=30 (cur_blk=7 present -> must dedup! tok 28,29 included, 30,31 excluded)
        [0, 1, 2, 3, 4, 5],        # A=35 (cur_blk=8 missing -> must union! tok 32,33,34 included, 35 excluded)
    ], dtype=torch.int32)

    ck, cv, cm = gather_block_kv_fixed(
        k_seq, v_seq, top_blocks, anchors=anchors, max_top_k_blocks=max_k, block_size=block_size
    )
    expected_ctx_len = (max_k + 1) * block_size
    assert ck.shape == (len(anchors), H, expected_ctx_len, D)
    assert cv.shape == (len(anchors), H, expected_ctx_len, D)
    assert cm.shape == (len(anchors), 1, 1, expected_ctx_len)

    for idx, a_val in enumerate(anchors.tolist()):
        cur_blk = (a_val - 1) // block_size
        # Ground-truth QSA teacher token set: union of valid selected blocks <= cur_blk and cur_blk, strictly < a_val
        gt_blocks = {cur_blk}
        for b in top_blocks[idx].tolist():
            if 0 <= b <= cur_blk:
                gt_blocks.add(b)
        gt_tokens = sorted(
            t for b in gt_blocks for t in range(b * block_size, (b + 1) * block_size) if t < a_val
        )

        # Recover actual gathered token positions from k_seq[0, t, 0] == t * D
        valid_slots = cm[idx, 0, 0].nonzero(as_tuple=False).squeeze(-1).tolist()
        got_tokens = [int(round(ck[idx, 0, s, 0].item() / D)) for s in valid_slots]

        # 1) Zero future tokens
        assert all(t < a_val for t in got_tokens), f"A={a_val}: future token leaked: {got_tokens}"
        # 2) Zero duplicates
        assert len(got_tokens) == len(set(got_tokens)), f"A={a_val}: duplicate tokens: {got_tokens}"
        # 3) Exact set equality with QSA teacher
        assert sorted(got_tokens) == gt_tokens, f"A={a_val}: got={sorted(got_tokens)} != gt={gt_tokens}"
        # 4) V matches -K at all valid positions
        assert torch.allclose(cv[idx, :, valid_slots, :], -ck[idx, :, valid_slots, :])
    print("[PASS] test_p0_1_gather_block_kv_fixed_union_and_dedup")


def test_p0_2_dpace_and_lk_loss_exact_and_topk() -> None:
    # Check D-PACE §3.3 formula: q_tilde = alpha + (1-alpha)*q, cum = cumprod(q_tilde), w_i = sum_{j>=i} cum_j / Z
    q = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5]], dtype=torch.float32)
    w = dpace_position_weights(q, alpha=0.5)[0]
    qt = [0.5 + 0.5 * x for x in [0.1, 0.2, 0.3, 0.4, 0.5]]
    cum = []
    acc = 1.0
    for x in qt:
        acc *= x
        cum.append(acc)
    rev = [sum(cum[i:]) for i in range(len(cum))]
    z = sum(rev)
    expected = [r / z for r in rev]
    assert math.isclose(w[-1].item(), 0.0373239, abs_tol=1e-5), f"final slot weight={w[-1].item()}"
    for got, exp in zip(w.tolist(), expected):
        assert math.isclose(got, exp, rel_tol=1e-5, abs_tol=1e-6), f"dpace mismatch: {got} vs {exp}"

    # Check identical distributions -> 0.0 loss in BOTH exact and topk modes
    torch.manual_seed(42)
    A, G, H_dim, V = 8, 5, 16, 256
    h = torch.randn(A, G, H_dim, dtype=torch.float32)
    head_w = torch.randn(V, H_dim, dtype=torch.float32)
    norm = ZeroCenteredRMSNorm(H_dim)
    target_ids = torch.randint(0, V, (A, G))

    loss_exact_zero = fast_chunked_lk_dpace_loss(
        h, h, head_w, target_norm=norm, target_ids=target_ids, loss_mode="exact"
    )
    loss_topk_zero = fast_chunked_lk_dpace_loss(
        h, h, head_w, target_norm=norm, target_ids=target_ids, loss_mode="topk", topk=32
    )
    assert abs(loss_exact_zero.item()) < 1e-5, f"exact zero loss={loss_exact_zero.item()}"
    assert abs(loss_topk_zero.item()) < 1e-5, f"topk zero loss={loss_topk_zero.item()}"

    # Check model.py lk_dpace_loss agrees with fast_ops exact loss
    d_h = (h + 0.3 * torch.randn_like(h)).requires_grad_(True)
    l_fast = fast_chunked_lk_dpace_loss(
        d_h, h, head_w, target_norm=norm, target_ids=target_ids, loss_mode="exact"
    )
    l_ref = lk_dpace_loss(
        norm(d_h) @ head_w.T, norm(h) @ head_w.T, target_ids=target_ids, dpace_alpha=0.5
    )
    assert math.isclose(l_fast.item(), l_ref.item(), rel_tol=1e-4, abs_tol=1e-5), (
        f"fast exact ({l_fast.item()}) != model.py lk_dpace_loss ({l_ref.item()})"
    )

    # Check LK weight direction: hard token (low accept) has LARGER KL weight than easy token (high accept)
    # Construct 2 logits: one where student matches teacher peak (high accept), one where it mismatches (low accept)
    t_logits = torch.zeros(1, 5, 10)
    t_logits[:, :, 0] = 6.0  # teacher strongly prefers token 0
    s_easy = t_logits.clone() + 0.1 * torch.randn_like(t_logits)
    s_hard = torch.zeros(1, 5, 10)
    s_hard[:, :, 1] = 6.0  # student strongly prefers wrong token 1
    tid = torch.zeros(1, 5, dtype=torch.long)
    loss_easy = lk_dpace_loss(s_easy, t_logits, target_ids=tid, dpace_alpha=0.5)
    loss_hard = lk_dpace_loss(s_hard, t_logits, target_ids=tid, dpace_alpha=0.5)
    assert loss_hard.item() > loss_easy.item() * 5.0, f"expected hard >> easy: {loss_hard} vs {loss_easy}"

    # Check topk mode backward produces finite non-zero gradients
    d_h2 = (h + 0.3 * torch.randn_like(h)).requires_grad_(True)
    l_topk = fast_chunked_lk_dpace_loss(
        d_h2, h, head_w, target_norm=norm, target_ids=target_ids, loss_mode="topk", topk=32
    )
    l_topk.backward()
    assert torch.isfinite(d_h2.grad).all() and d_h2.grad.abs().sum().item() > 0
    print("[PASS] test_p0_2_dpace_and_lk_loss_exact_and_topk")


def test_p0_3_build_anchor_pools_doc_and_horizon_masking() -> None:
    # Sequence of length 40 with 2 docs: [0..19]=doc1, [20..39]=doc2
    # Assistant mask: doc1 has [5..18]=True, doc2 has [25..34]=True
    L = 40
    gamma = 5
    doc_id = torch.tensor([1] * 20 + [2] * 20, dtype=torch.long)
    msk = torch.zeros(L, dtype=torch.bool)
    msk[5:19] = True
    msk[25:35] = True

    valid_asst, valid_any = build_anchor_pools(msk, doc_id, lo=2, hi=L - gamma - 1, gamma=gamma)

    # Verify every anchor in valid_any has identical doc_id across [A-1 .. A+5]
    for a in valid_any.tolist():
        win = doc_id[a - 1 : a + gamma + 1].tolist()
        assert len(set(win)) == 1, f"valid_any crossed doc boundary at A={a}: {win}"

    # Specifically: A=15..20 must NOT be in valid_any (15+5=20 is doc2; 20-1=19 is doc1)
    for forbidden in range(15, 21):
        assert forbidden not in valid_any.tolist(), f"boundary anchor {forbidden} leaked into valid_any"
    assert 14 in valid_any.tolist()
    assert 21 in valid_any.tolist()

    # Verify every anchor in valid_asst has same doc_id AND msk[A+1..A+5] all True
    for a in valid_asst.tolist():
        assert len(set(doc_id[a - 1 : a + gamma + 1].tolist())) == 1
        assert msk[a + 1 : a + gamma + 1].all().item(), f"non-asst label leaked at A={a}"

    # In doc1: msk is True on 5..18 -> A+1 >= 5 => A >= 4, A+5 <= 18 => A <= 13
    # In doc2: msk is True on 25..34 -> A+1 >= 25 => A >= 24, A+5 <= 34 => A <= 29
    expected_asst = list(range(4, 14)) + list(range(24, 30))
    assert valid_asst.tolist() == expected_asst, f"got={valid_asst.tolist()} != exp={expected_asst}"
    print("[PASS] test_p0_3_build_anchor_pools_doc_and_horizon_masking")


def test_p0_r2_pack_and_blend_80_20_ratio() -> None:
    class _DummyTok:
        def encode(self, s: str, add_special_tokens: bool = True) -> list[int]:
            return [int(x) for x in s.split()]

    seq_len = 128
    # Primary: already-packed pretokenized 3-tuples (doc_ids in 1..1000)
    def _primary():
        d = 0
        while True:
            d += 1
            yield ([10] * seq_len, [True] * seq_len, [d] * seq_len)

    # Secondary: short per-document strings (~40 tokens each, needs >3 docs to form 1 seq_len)
    def _sec_texts():
        i = 0
        while True:
            i += 1
            yield " ".join(["20"] * 40)

    sec_packed = _pack_text_to_seq_stream(_sec_texts(), _DummyTok(), seq_len, [], -1, doc_id_start=10_000_000)
    blended = _blend_streams(_primary(), sec_packed, secondary_every=5)

    sec_count = 0
    for _ in range(20):
        ids, msk, doc = next(blended)
        assert len(ids) == seq_len and len(msk) == seq_len and len(doc) == seq_len
        if doc[0] >= 10_000_000:
            sec_count += 1
            # Packed from 40-token docs -> multiple distinct doc_ids inside one 128-token seq
            assert len(set(doc)) >= 3
    assert sec_count == 4, f"expected exact 20% (4/20) secondary seqs, got {sec_count}/20"
    print("[PASS] test_p0_r2_pack_and_blend_80_20_ratio")


def test_p0_r2_manifest_summary_schema_and_sha256() -> None:
    import hashlib, json, tempfile

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        best_p = out_dir / "best.safetensors"
        payload = b"phase4-dummy-weights-payload"
        best_p.write_bytes(payload)
        run_id = "dfly2-p4-20261130-220000"
        write_manifest(out_dir, DFly2Config(), {"run_id": run_id, "completed_step": 1500}, None)

        m = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        s = m.get("summary", {})
        assert s.get("run_id") == run_id
        assert int(s.get("completed_step", -1)) >= 1500
        exp = [f["sha256"] for f in m.get("files", []) if f.get("path") == "best.safetensors"]
        assert exp and len(exp[0]) == 64
        assert exp[0] == hashlib.sha256(payload).hexdigest()
    print("[PASS] test_p0_r2_manifest_summary_schema_and_sha256")


if __name__ == "__main__":
    test_p0_1_gather_block_kv_fixed_union_and_dedup()
    test_p0_2_dpace_and_lk_loss_exact_and_topk()
    test_p0_3_build_anchor_pools_doc_and_horizon_masking()
    test_p0_r2_pack_and_blend_80_20_ratio()
    test_p0_r2_manifest_summary_schema_and_sha256()
    print("ALL P0 UNIT TESTS PASSED!")
