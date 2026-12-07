"""Phase 0: Measure QSA v2 Indexer intra-block Top-K mass coverage (DFly2 Sec 3.3).

Evaluates how well the Top-K block selection S_{A-1} made one step before the anchor
covers the index-score mass of subsequent tokens A, A+1, ..., A+gamma-1:

    Cov(t) = sum_{b in S_{A-1}} p_t(b) / sum_{b in S_t} p_t(b)

Usage (synthetic sanity check on CPU/GPU):
    python scripts/measure_index_coverage.py --synthetic

Usage (real QSA indexer score dump .pt):
    python scripts/measure_index_coverage.py --scores-pt path/to/scores.pt --top-k 512 --max-gamma 7
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def compute_mass_coverage(
    scores: torch.Tensor,
    top_k: int = 512,
    max_gamma: int = 7,
    stride: int = 16,
    min_pos: int | None = None,
) -> dict[str, float]:
    """Compute mean Top-K mass coverage across block slots 1..max_gamma.

    Args:
        scores: [T, N_blocks] raw non-negative QSA indexer scores (masked positions = -inf).
        top_k: number of selected blocks (512 for K=2048 at block_size=4).
        max_gamma: maximum draft slot offset to measure.
        stride: anchor sampling stride along sequence.
        min_pos: minimum token position to start measuring (defaults to top_k * 4).
    """
    t_len, n_blocks = scores.shape
    if min_pos is None:
        min_pos = min(t_len - max_gamma - 2, max(top_k * 4, 64))

    anchors = list(range(max(1, min_pos), t_len - max_gamma - 1, stride))
    if not anchors:
        raise ValueError(f"Sequence too short (T={t_len}) for min_pos={min_pos}, max_gamma={max_gamma}")

    # Convert valid scores to normalized mass distribution per row
    valid = torch.isfinite(scores)
    safe_scores = torch.where(valid, scores.clamp_min(0.0), torch.zeros_like(scores))
    denom = safe_scores.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    probs = safe_scores / denom

    k_eff = min(top_k, n_blocks)
    _, top_idx = torch.topk(scores, k=k_eff, dim=-1)  # [T, k_eff]

    slot_covs: dict[int, list[float]] = {g: [] for g in range(1, max_gamma + 1)}
    win_covs: dict[int, list[float]] = {g: [] for g in range(1, max_gamma + 1)}

    for a in anchors:
        ref_idx = top_idx[a - 1]  # S_{A-1}
        # Recent window of same size k_eff ending at block (a-1)//4
        cur_blk = min(n_blocks - 1, max(0, (a - 1) // 4))
        win_start = max(0, cur_blk - k_eff + 1)
        win_idx = torch.arange(win_start, cur_blk + 1, device=scores.device)

        for g in range(1, max_gamma + 1):
            row = a + g - 1
            p_row = probs[row]
            own_mass = p_row[top_idx[row]].sum().clamp_min(1e-12)
            shared_mass = p_row[ref_idx].sum()
            win_mass = p_row[win_idx].sum()
            slot_covs[g].append((shared_mass / own_mass).item())
            win_covs[g].append((win_mass / own_mass).item())

    out: dict[str, float] = {}
    for g in range(1, max_gamma + 1):
        out[f"slot_{g}_index_share_cov"] = sum(slot_covs[g]) / len(slot_covs[g])
        out[f"slot_{g}_recent_window_cov"] = sum(win_covs[g]) / len(win_covs[g])
    out["mean_index_share_cov"] = sum(out[f"slot_{g}_index_share_cov"] for g in range(1, max_gamma + 1)) / max_gamma
    out["mean_recent_window_cov"] = sum(out[f"slot_{g}_recent_window_cov"] for g in range(1, max_gamma + 1)) / max_gamma
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores-pt", type=Path, default=None, help="Saved [T, N_blocks] or {layer: [T, N_blocks]} tensor")
    parser.add_argument("--top-k", type=int, default=512)
    parser.add_argument("--max-gamma", type=int, default=7)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--synthetic", action="store_true", help="Run smoke test with synthetic slowly-drifting scores")
    args = parser.parse_args()

    if args.synthetic:
        torch.manual_seed(0)
        t_len, n_blocks = 512, 128
        base = torch.randn(1, n_blocks)
        drift = torch.cumsum(torch.randn(t_len, n_blocks) * 0.15, dim=0)
        scores = torch.relu(base + drift)
        res = compute_mass_coverage(scores, top_k=32, max_gamma=args.max_gamma, stride=8, min_pos=128)
        print(json.dumps({"synthetic_smoke": res}, indent=2))
        return

    if args.scores_pt is None:
        parser.error("Provide --scores-pt or --synthetic")

    payload = torch.load(args.scores_pt, map_location="cpu", weights_only=True)
    if isinstance(payload, torch.Tensor):
        payload = {"layer": payload}

    results = {}
    for layer_key, sc in payload.items():
        if sc.ndim == 3:
            sc = sc[0]
        results[str(layer_key)] = compute_mass_coverage(
            sc.float(), top_k=args.top_k, max_gamma=args.max_gamma, stride=args.stride
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
