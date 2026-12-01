"""CPU unit tests for scripts/build_draft_vocab.py (selection rules and the tau-ceiling metric)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_draft_vocab as bdv  # noqa: E402


def _naive_tau_cap(inl: list[bool], g: int) -> tuple[float, int]:
    n = len(inl)
    tot = 0
    for a in range(n - g):
        run = 0
        while a + run < n and inl[a + run]:
            run += 1
        tot += 1 + min(g, run)
    return float(tot), max(0, n - g)


def test_tau_cap_matches_naive():
    rng = np.random.default_rng(0)
    for g in (3, 5):
        for p in (0.0, 0.5, 0.9, 1.0):
            inl = rng.random(200) < p
            got = bdv.tau_cap_stats(inl, g)
            want = _naive_tau_cap(inl.tolist(), g)
            assert got[1] == want[1]
            assert abs(got[0] - want[0]) < 1e-9


def test_tau_cap_short_sequence_is_empty():
    assert bdv.tau_cap_stats(np.ones(3, dtype=bool), 5) == (0.0, 0)


def test_select_keeps_forced_and_skips_padding():
    score = np.zeros(bdv.VOCAB_SIZE)
    score[248100] = 10.0  # GGUF padding row: must never be chosen
    score[1000:1010] = np.arange(10, 0, -1)
    forced = np.array([0, 1, 248044], dtype=np.int64)
    out = bdv.select(score, forced, size=8, max_id=248076)
    assert out.size == 8
    assert {0, 1, 248044}.issubset(set(out.tolist()))
    assert 248100 not in set(out.tolist())
    assert set(range(1000, 1005)).issubset(set(out.tolist()))  # highest-scoring ids fill the rest


def test_scores_are_normalised_per_stream():
    big = bdv.Doc("big", "code", [5] * 1000)
    small = bdv.Doc("small", "code", [7] * 10)
    s = bdv.build_scores([big, small])
    # both streams count equally inside the domain despite the 100x size gap
    assert abs(s[5] - s[7]) < 1e-12
