#!/usr/bin/env python3
"""Validate parallel worker shards (including optional legacy JA merge) and optionally publish to HF."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qsa_dfly2.data_v2 import conv_own_think, has_valid_anchor, is_heldout  # noqa: E402
from gen_domain_think_vllm import RCLONE_NET_FLAGS, parse_effort_mix, validate_manifest_gates  # noqa: E402


def _norm_prompt_hash(text: str) -> str:
    return hashlib.sha1(" ".join((text or "").split()).lower().encode("utf-8", "ignore")).hexdigest()


def normalize_legacy_ja_record(row: dict, *, default_effort: str = "xhigh") -> dict:
    """Upgrade legacy 16-key ``ja-think-qwen38-27b`` rows into the canonical Phase 6 schema."""
    out = dict(row)
    temp = float(out.get("temperature") or 0.0)
    effort = str(out.get("reasoning_effort") or default_effort)
    mode = str(out.get("mode") or "think")
    out.setdefault("domain", "ja")
    out.setdefault("source", "legacy_ja_think")
    out.setdefault("subsource", out["source"])
    out["mode"] = mode
    out["reasoning_effort"] = effort
    out["is_greedy"] = bool(out.get("is_greedy", temp == 0.0))
    out.setdefault("top_p", 1.0 if out["is_greedy"] else 0.95)
    out.setdefault("top_k", 0 if out["is_greedy"] else 20)
    out.setdefault("finish_reason", "stop")
    out.setdefault("has_think_close", True)
    return out


def validate_and_dedup_shards(
    shard_paths: list[Path],
    *,
    domain: str = "code",
    legacy_paths: list[Path] | None = None,
    effort_mix_spec: str = "low:0.50,medium:0.35,xhigh:0.15",
    val_pct: float = 1.0,
    gamma: int = 6,
    merge_out_dir: Path | None = None,
    shard_size: int = 1000,
) -> dict:
    """Validate worker shards + optional legacy shards, deduplicating by ID and prompt hash."""
    ordered = sorted(Path(p) for p in shard_paths)
    legacy = sorted(Path(p) for p in (legacy_paths or []))
    errors: list[str] = []
    if not ordered and not legacy:
        errors.append("no shard files found")

    seen_ids: set[str] = set()
    seen_prompt_hashes: set[str] = set()
    duplicate_ids = 0
    duplicate_prompts = 0
    total_rows = 0
    clean_rows = 0
    valid_anchor_rows = 0
    val_docs = 0
    total_gen_tokens = 0
    finish_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    effort_counts: Counter[str] = Counter()
    effort_stop_counts: Counter[str] = Counter()
    n_over_8192 = 0
    lengths: list[int] = []
    kept_clean_records: list[dict] = []

    def _scan_file(path: Path, *, is_legacy: bool) -> None:
        nonlocal total_rows, clean_rows, valid_anchor_rows, val_docs, total_gen_tokens
        nonlocal duplicate_ids, duplicate_prompts, n_over_8192
        if not path.is_file():
            errors.append(f"missing shard: {path}")
            return
        for ln_no, raw_ln in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            s = raw_ln.strip()
            if not s:
                continue
            total_rows += 1
            loc = f"{path.name}:{ln_no}"
            try:
                row = json.loads(s)
            except json.JSONDecodeError as e:
                errors.append(f"{loc}: invalid JSON ({e})")
                continue
            if not isinstance(row, dict):
                errors.append(f"{loc}: row must be JSON object")
                continue
            if is_legacy:
                row = normalize_legacy_ja_record(row)

            rid = str(row.get("id") or "").strip()
            if not rid:
                errors.append(f"{loc}: missing id")
                continue
            if rid in seen_ids:
                duplicate_ids += 1
                continue
            p_txt = row.get("prompt")
            p_hash = _norm_prompt_hash(p_txt) if isinstance(p_txt, str) and p_txt.strip() else ""
            if p_hash and p_hash in seen_prompt_hashes:
                duplicate_prompts += 1
                continue

            ids = row.get("input_ids")
            msk = row.get("loss_mask")
            if not isinstance(ids, list) or not isinstance(msk, list) or len(ids) != len(msk):
                errors.append(f"{loc}: invalid input_ids/loss_mask")
                continue
            seen_ids.add(rid)
            if p_hash:
                seen_prompt_hashes.add(p_hash)

            lengths.append(len(ids))
            if len(ids) > 8192:
                n_over_8192 += 1
            total_gen_tokens += max(0, int(row.get("n_comp_tokens") or 0))
            fin = str(row.get("finish_reason") or "unknown")
            finish_counts[fin] += 1
            mode = str(row.get("mode") or "think")
            mode_counts[mode] += 1
            eff = str(row.get("reasoning_effort") or "xhigh")
            effort_counts[eff] += 1
            if fin == "stop":
                effort_stop_counts[eff] += 1

            doc = conv_own_think(f"{domain}_think")(row)
            if doc is not None:
                clean_rows += 1
                if has_valid_anchor(doc.mask, gamma=gamma):
                    valid_anchor_rows += 1
                    if is_heldout(doc.key, val_pct):
                        val_docs += 1
                if merge_out_dir is not None:
                    kept_clean_records.append(row)

    for p in ordered:
        _scan_file(p, is_legacy=False)
    for p in legacy:
        _scan_file(p, is_legacy=True)

    merged_paths: list[str] = []
    if merge_out_dir is not None and kept_clean_records:
        merge_out_dir.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(kept_clean_records), max(1, shard_size)):
            chunk = kept_clean_records[i : i + shard_size]
            sp = merge_out_dir / f"shard_{i // max(1, shard_size):04d}.jsonl"
            sp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chunk), encoding="utf-8")
            merged_paths.append(str(sp))

    manifest_like = {
        "mode": "mixed",
        "total_stop_this_run": finish_counts.get("stop", 0),
        "total_trunc_this_run": finish_counts.get("length", 0),
        "total_exact_loop_this_run": finish_counts.get("exact_loop_abort", 0),
        "total_soft_loop_this_run": finish_counts.get("soft_loop_abort", 0),
        "n_over_8192_this_run": n_over_8192,
        "effort_counts": dict(effort_counts),
        "effort_stop_counts": dict(effort_stop_counts),
    }
    eff_weights = parse_effort_mix(effort_mix_spec)
    gate_warnings = validate_manifest_gates(manifest_like, eff_weights) if total_rows > 0 else []

    lengths_sorted = sorted(lengths)

    def _pct(pct: float) -> int:
        if not lengths_sorted:
            return 0
        return lengths_sorted[min(len(lengths_sorted) - 1, int(round((pct / 100.0) * (len(lengths_sorted) - 1))))]

    return {
        "ok": len(errors) == 0 and total_rows > 0 and duplicate_ids == 0,
        "domain": domain,
        "shard_count": len(ordered),
        "legacy_shard_count": len(legacy),
        "total_rows": total_rows,
        "unique_rows": len(seen_ids),
        "duplicate_ids": duplicate_ids,
        "duplicate_prompts_skipped": duplicate_prompts,
        "clean_rows": clean_rows,
        "valid_anchor_rows": valid_anchor_rows,
        "val_docs": val_docs,
        "total_gen_tokens": total_gen_tokens,
        "finish_reason_counts": dict(sorted(finish_counts.items())),
        "mode_counts": dict(sorted(mode_counts.items())),
        "effort_counts": dict(sorted(effort_counts.items())),
        "effort_stop_counts": dict(sorted(effort_stop_counts.items())),
        "lengths": {
            "p50": _pct(50),
            "p90": _pct(90),
            "p99": _pct(99),
            "gt_8192": n_over_8192,
        },
        "gate_warnings": gate_warnings,
        "merged_paths": merged_paths,
        "error_count": len(errors),
        "errors": errors[:50],
    }


def download_all_shards_from_gdrive(gdrive_src: str, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["rclone", "copy", *RCLONE_NET_FLAGS, "--include", "shard_*.jsonl", gdrive_src, str(local_dir)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"rclone copy failed ({r.returncode}): {r.stderr.strip()[:400]}")


def push_to_hf(hf_repo: str, shard_paths: list[Path], summary_md: str) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=hf_repo, repo_type="dataset", private=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hf_p6_domain_") as tmp:
        stage = Path(tmp)
        ddir = stage / "data"
        ddir.mkdir(parents=True, exist_ok=True)
        (stage / "README.md").write_text(summary_md, encoding="utf-8")
        for idx, src in enumerate(sorted(shard_paths)):
            dst = ddir / f"shard_{idx:04d}.jsonl"
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        info = api.upload_folder(
            repo_id=hf_repo,
            repo_type="dataset",
            folder_path=str(stage),
            commit_message=f"Upload {len(shard_paths)} validated shards",
        )
        repo_info = api.repo_info(repo_id=hf_repo, repo_type="dataset")
        return json.dumps({"commit_url": str(info), "sha": getattr(repo_info, "sha", "")})


def main() -> None:
    p = argparse.ArgumentParser(description="Validate multi-worker Phase 6 shards and optionally publish to HF")
    p.add_argument("--domain", type=str, required=True, choices=["code", "math", "en", "ja", "ja-supp"])
    p.add_argument("--local-dir", type=Path, default=None)
    p.add_argument("--legacy-ja-dir", type=Path, action="append", default=[])
    p.add_argument("--gdrive-src", type=str, default="")
    p.add_argument("--hf-repo", type=str, default="")
    p.add_argument("--effort-mix", type=str, default="low:0.50,medium:0.35,xhigh:0.15")
    p.add_argument("--gamma", type=int, default=6)
    p.add_argument("--val-pct", type=float, default=1.0)
    p.add_argument("--allow-gate-warnings", action="store_true")
    p.add_argument("--push", action="store_true", help="Actually publish normalized clean shards to private --hf-repo")
    args = p.parse_args()

    if args.local_dir is None and not args.gdrive_src:
        p.error("--local-dir or --gdrive-src is required")

    with tempfile.TemporaryDirectory(prefix="p6_pub_") as tmp:
        tmp_root = Path(tmp)
        scan_dir = args.local_dir if args.local_dir is not None else (tmp_root / "dl")
        if args.gdrive_src:
            download_all_shards_from_gdrive(args.gdrive_src, scan_dir)
        worker_shards = sorted(p for p in scan_dir.rglob("shard_*.jsonl") if "_resume_scan" not in p.parts)
        legacy_shards: list[Path] = []
        for ldir in args.legacy_ja_dir:
            legacy_shards.extend(sorted(ldir.rglob("*.jsonl")))
        merge_dir = (tmp_root / "merged") if args.push else None
        report = validate_and_dedup_shards(
            worker_shards,
            domain=args.domain,
            legacy_paths=legacy_shards,
            effort_mix_spec=args.effort_mix,
            val_pct=args.val_pct,
            gamma=args.gamma,
            merge_out_dir=merge_dir,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        if not report["ok"]:
            sys.exit(1)
        if report["gate_warnings"] and not args.allow_gate_warnings:
            sys.exit(2)
        if args.push:
            if not args.hf_repo:
                p.error("--hf-repo is required with --push")
            readme = (
                f"---\nconfigs:\n  - config_name: default\n    data_files:\n"
                f"      - split: train\n        path: data/shard_*.jsonl\n---\n\n"
                f"# {args.hf_repo.split('/')[-1]} (Private)\n\n"
                f"Clean rows: {report['clean_rows']}, valid anchors (gamma={args.gamma}): {report['valid_anchor_rows']}\n"
            )
            pub_res = push_to_hf(args.hf_repo, [Path(x) for x in report["merged_paths"]], readme)
            print(f"[hf-published] {args.hf_repo}: {pub_res}", flush=True)


if __name__ == "__main__":
    main()
