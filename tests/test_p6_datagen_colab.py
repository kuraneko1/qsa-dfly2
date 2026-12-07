"""CPU unit tests for Phase 6 3-parallel Colab DFly-SFT datagen pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_p6_prompt_pools as bp  # noqa: E402
import datagen_monitor_webui as dmw  # noqa: E402
import gen_domain_think_vllm as gdt  # noqa: E402
import gen_ja_think_vllm as gj  # noqa: E402
import publish_domain_think_hf as pub  # noqa: E402


class _WordTok:
    """Minimal mock tokenizer supporting encode + Qwen-like apply_chat_template."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [abs(hash(tok)) % 50000 for tok in text.split()] or [1]

    def apply_chat_template(
        self,
        msgs,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        reasoning_effort: str = "xhigh",
        tools=None,
    ):
        parts = [f"<{m['role']}>{m['content']}" for m in msgs]
        if tools:
            parts.append(f"<tools>{json.dumps(tools)}")
        parts.append(f"<think={enable_thinking}:{reasoning_effort}>")
        return "\n".join(parts)


def test_ja_weights_sum_and_schema_extractors() -> None:
    total_w = sum(item[3] for item in bp.JA_PROMPT_SOURCES_NORMALIZED)
    assert total_w == pytest.approx(1.0, abs=1e-9)

    swe_spec = bp.SourceSpec("SWE-bench/SWE-smith-trajectories", "default", "xml", 0.15, 0.55, kind="swe_smith")
    bad_swe = {"resolved": False, "messages": json.dumps([{"role": "user", "content": "fix bug in repo"}])}
    assert bp.extract_prompt_item(bad_swe, swe_spec) is None
    good_swe = {
        "resolved": True,
        "messages": json.dumps([
            {"role": "system", "content": "<xml>Fix the bug cleanly.</xml>"},
            {"role": "user", "content": "Failing test in tests/test_foo.py needs resolution."},
        ]),
    }
    parsed_swe = bp.extract_prompt_item(good_swe, swe_spec)
    assert parsed_swe is not None
    assert parsed_swe["system"] == "<xml>Fix the bug cleanly.</xml>"
    assert "tests/test_foo.py" in parsed_swe["prompt"]
    assert parsed_swe["tools"] is None

    nt_spec = bp.SourceSpec("nvidia/Nemotron-Post-Training-Dataset-v1", "default", "tool_calling", 0.15, 0.75, kind="nemotron_tools")
    tools_payload = [{"type": "function", "function": {"name": "lookup_stock", "parameters": {}}}]
    nt_row = {
        "messages": [{"role": "user", "content": "Please check stock ticker NVDA right now."}],
        "metadata": json.dumps({"tools": tools_payload}),
    }
    parsed_nt = bp.extract_prompt_item(nt_row, nt_spec)
    assert parsed_nt is not None
    assert parsed_nt["tools"] == tools_payload

    empty_row = {"messages": [{"role": "user", "content": "-"}]}
    assert bp.extract_prompt_item(empty_row, bp.SourceSpec("x", None, "train", 1.0, 0.5)) is None


def test_subsource_cap_stratification_decontam_and_low_first_chunks(tmp_path: Path) -> None:
    tok = _WordTok()
    decontam_file = tmp_path / "dec.jsonl"
    decontam_file.write_text(
        json.dumps({"prompt": "exact heldout prompt to block completely right here"}) + "\n"
        + json.dumps({"prompt": "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron"}) + "\n"
        + json.dumps({"prompt": "日本語のベンチマーク評価用プロンプトをここに置いておきます確認用です"}) + "\n",
        encoding="utf-8",
    )
    dec, n_eval = bp.load_decontam_index(decontam_file)
    assert n_eval == 3
    assert dec.match_reason("Exact heldout prompt to block completely right here") == "sha1"
    assert dec.match_reason("prefix words alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu extra") == "word13"
    assert dec.match_reason("テスト用 日本語のベンチマーク評価用プロンプトをここに置いておきます確認用です 終了") == "cjk24"

    # Build a synthetic heavily sorted stream: 200 "dominant" rows followed by "alt_a" / "alt_b" / "alt_c"
    rows = []
    for i in range(200):
        pad = " word" * ((i % 20) + 1)
        rows.append({"source": "dominant", "prompt": f"Dominant coding task number {i} implement solver{pad}"})
    for tag in ("alt_a", "alt_b", "alt_c"):
        for i in range(40):
            pad = " extra" * ((i % 25) + 5)
            rows.append({"source": tag, "prompt": f"Alternative coding challenge {tag} case {i} write parser{pad}"})

    spec = bp.SourceSpec(
        "synthetic/code", None, "train", weight=1.0, think_prob=0.60,
        subsource_col="source", max_subsource_share=0.25,
    )
    pool, report = bp.build_domain_pool(
        "code",
        60,
        (spec,),
        (("low", 0.50), ("medium", 0.35), ("xhigh", 0.15)),
        tokenizer=tok,
        decontam=dec,
        global_seen_hashes=set(),
        seed=123,
        chunk_size=25,
        greedy_ratio=0.10,
        max_tokens_by_effort=bp.EFFORT_MAX_TOKENS_OPTION_B,
        stream_fn=lambda s, seed: iter(rows),
    )
    assert len(pool) == 60
    # Strict cap keeps dominant below ~25% of target instead of 100%
    assert report["top_subsources"]["dominant"] <= 20
    # Exact 60% think -> 36 think, 24 nothink; efforts 50/35/15 -> 18 low, 13/12 med, 5/6 xhigh
    assert report["mode_counts"] == {"think": 36, "nothink": 24}
    assert report["effort_counts"]["low"] == 18
    assert report["effort_counts"]["none"] == 24
    # Greedy never applied to xhigh
    assert all(not (r["is_greedy"] and r["reasoning_effort"] == "xhigh") for r in pool)
    # Chunk IDs fixed 0..2
    assert [r["chunk_id"] for r in pool[:25]] == [0] * 25
    assert pool[25]["chunk_id"] == 1 and pool[50]["chunk_id"] == 2
    # Option B cap enforced
    assert all(r["max_tokens_cap"] == 3072 for r in pool if r["reasoning_effort"] == "low")
    assert all(r["max_tokens_cap"] == 12288 for r in pool if r["reasoning_effort"] == "xhigh")


def test_gen_domain_think_chunks_mixed_gates_and_resume_scan(tmp_path: Path) -> None:
    assert gdt.parse_chunk_range("") is None
    assert gdt.parse_chunk_range("0-0") == (0, 0)
    assert gdt.parse_chunk_range("1-29") == (1, 29)
    assert gdt.parse_chunk_range("7") == (7, 7)
    with pytest.raises(ValueError):
        gdt.parse_chunk_range("5-2")

    pool = [{"id": f"id_{i}", "chunk_id": i // 5} for i in range(15)]
    c0 = gdt.filter_pool_by_chunks(pool, (0, 0))
    c12 = gdt.filter_pool_by_chunks(pool, (1, 2))
    assert [x["id"] for x in c0] == [f"id_{i}" for i in range(5)]
    assert [x["id"] for x in c12] == [f"id_{i}" for i in range(5, 15)]

    tok = _WordTok()
    rendered = gdt.render_prompt_for_effort(
        tok, "Find NVDA price", "nothink", "none",
        system="Be concise", tools=[{"type": "function", "function": {"name": "quote"}}],
    )
    assert "<system>Be concise" in rendered and "<tools>" in rendered and "<think=False:" in rendered
    rendered_think = gdt.render_prompt_for_effort(tok, "Solve x^2=4", "think", "low")
    assert "<think=True:low>" in rendered_think

    # validate_manifest_gates under mixed mode evaluates effort shares only across think rows
    mixed_ok = {
        "mode": "mixed",
        "total_stop_this_run": 100,
        "total_trunc_this_run": 0,
        "total_exact_loop_this_run": 0,
        "total_soft_loop_this_run": 0,
        "n_over_8192_this_run": 5,
        "effort_stop_counts": {"low": 30, "medium": 21, "xhigh": 9, "none": 40},
    }
    assert gdt.validate_manifest_gates(mixed_ok, [("low", 0.50), ("medium", 0.35), ("xhigh", 0.15)]) == []

    # scan_completed_ids scans across worker subdirs cleanly
    (tmp_path / "w0").mkdir()
    (tmp_path / "w1").mkdir()
    (tmp_path / "w0" / "shard_w0_0000.jsonl").write_text('{"id":"p0"}\n{"id":"p1"}\n', encoding="utf-8")
    (tmp_path / "w1" / "shard_w1_0003.jsonl").write_text('{"id":"p99"}\n', encoding="utf-8")
    done, max_idx = gdt.scan_completed_ids("", tmp_path)
    assert done == {"p0", "p1", "p99"}
    assert max_idx == {"w0": 0, "w1": 3}


def test_publish_legacy_ja_normalization_dedup_and_launcher_dry_run(tmp_path: Path) -> None:
    s1 = tmp_path / "w0" / "shard_w0_0000.jsonl"
    s2 = tmp_path / "w1" / "shard_w1_0000.jsonl"
    leg = tmp_path / "legacy.jsonl"
    s1.parent.mkdir()
    s2.parent.mkdir()

    rec_low = {
        "id": "r1", "domain": "ja", "source": "s", "mode": "think", "reasoning_effort": "low",
        "finish_reason": "stop", "has_think_close": True, "n_answer_tokens": 8, "n_comp_tokens": 30,
        "prompt": "Q1", "input_ids": list(range(40)), "loss_mask": [False] * 10 + [True] * 30,
    }
    rec_dup_prompt = {**rec_low, "id": "r2", "prompt": " q1 "}
    rec_legacy = {
        "id": "leg1", "temperature": 0.6, "n_answer_tokens": 25, "n_comp_tokens": 40,
        "prompt": "Q_leg", "input_ids": list(range(50)), "loss_mask": [False] * 10 + [True] * 40,
    }
    s1.write_text(json.dumps(rec_low) + "\n", encoding="utf-8")
    s2.write_text(json.dumps(rec_dup_prompt) + "\n", encoding="utf-8")
    leg.write_text(json.dumps(rec_legacy) + "\n", encoding="utf-8")

    rep = pub.validate_and_dedup_shards(
        [s1, s2], domain="ja", legacy_paths=[leg],
        merge_out_dir=tmp_path / "merged", gamma=6,
    )
    assert rep["ok"] is True
    assert rep["unique_rows"] == 2
    assert rep["duplicate_prompts_skipped"] == 1
    assert rep["clean_rows"] == 2
    assert rep["valid_anchor_rows"] == 2
    assert rep["effort_counts"] == {"low": 1, "xhigh": 1}

    # Verify launcher --parallel-3 --pilot --dry-run keeps KEEP_ALIVE=1 and isolates BASE_SESSION
    res = subprocess.run(
        [str(REPO_ROOT / "colab" / "launch_gen_domain_parallel.sh"), "--parallel-3", "--pilot", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    out = res.stdout
    assert "BASE_SESSION  : p6gen-code-w0" in out
    assert "BASE_SESSION  : p6gen-math-w0" in out
    assert "BASE_SESSION  : p6gen-en-w0" in out
    assert out.count("chunks=0-0 keep_alive=1") == 3


def test_ja_extract_user_prompt_schemas() -> None:
    so = {"title": "Pythonリスト結合", "question_body": "2つのリストを効率よく結合する方法を教えてください。"}
    assert gj._extract_user_prompt(so) == "Pythonリスト結合\n\n2つのリストを効率よく結合する方法を教えてください。"

    so_no_title = {"question_body": "FastAPIの非同期処理でコネクションプールを管理したいです。"}
    assert gj._extract_user_prompt(so_no_title) == "FastAPIの非同期処理でコネクションプールを管理したいです。"

    ac = {"problem_ja": "整数 $n \\ge 1$ に対して、次の和を簡単に表しなさい。"}
    assert gj._extract_user_prompt(ac) == "整数 $n \\ge 1$ に対して、次の和を簡単に表しなさい。"

    llmjp = {"text": "日本の四季の特徴について初心者向けに3つ挙げてください。", "output": "春は桜..."}
    assert gj._extract_user_prompt(llmjp) == "日本の四季の特徴について初心者向けに3つ挙げてください。"

    short_chat_with_text = {
        "messages": [{"role": "user", "content": "ok"}],
        "text": "フォールバックしてはいけないテキストですが念のため長めに書きます。",
        "output": "yes",
    }
    assert gj._extract_user_prompt(short_chat_with_text) is None


def test_split_collision_prevention_and_shortfall_backfill() -> None:
    tok = _WordTok()
    dec = bp.DecontamIndex()

    stem_spec = bp.SourceSpec("nvidia/Nemotron-Post-Training-Dataset-v1", "default", "stem", 0.50, think_prob=0.55)
    tool_spec = bp.SourceSpec(
        "nvidia/Nemotron-Post-Training-Dataset-v1", "default", "tool_calling", 0.50,
        think_prob=0.75, kind="nemotron_tools",
    )
    stem_rows = [
        {"messages": [{"role": "user", "content": f"Explain thermodynamics law case {i} with clarity and units."}]}
        for i in range(40)
    ]
    tool_rows = [
        {
            "messages": [{"role": "user", "content": f"Call weather tool for Tokyo date {i} and summarize forecast."}],
            "metadata": json.dumps({"tools": [{"type": "function", "function": {"name": "get_weather"}}]}),
        }
        for i in range(40)
    ]

    def _stream(spec: bp.SourceSpec, seed: int):
        return iter(stem_rows if spec.split == "stem" else tool_rows)

    pool, report = bp.build_domain_pool(
        "en",
        40,
        (stem_spec, tool_spec),
        (("low", 0.55), ("medium", 0.35), ("xhigh", 0.10)),
        tokenizer=tok,
        decontam=dec,
        global_seen_hashes=set(),
        seed=42,
        chunk_size=20,
        stream_fn=_stream,
    )
    assert len(pool) == 40
    stem_items = [r for r in pool if r["source"].endswith("/stem")]
    tool_items = [r for r in pool if r["source"].endswith("/tool_calling")]
    assert len(stem_items) == 20 and len(tool_items) == 20
    # 20 * 0.55 = 11 think, 20 * 0.75 = 15 think -> 26 think total (0.65 share, NOT clobbered)
    assert sum(1 for r in stem_items if r["mode"] == "think") == 11
    assert sum(1 for r in tool_items if r["mode"] == "think") == 15
    assert report["top_subsources"]["nvidia/Nemotron-Post-Training-Dataset-v1/stem"] == 20
    assert report["top_subsources"]["nvidia/Nemotron-Post-Training-Dataset-v1/tool_calling"] == 20

    # Shortfall backfill: tiny source exhausts at 4/15; big source backfills remaining 11 to hit exact target 30
    tiny_spec = bp.SourceSpec("tiny/ds", None, "train", 0.50, think_prob=0.50)
    big_spec = bp.SourceSpec("big/ds", None, "train", 0.50, think_prob=0.50)
    tiny_rows = [{"prompt": f"Tiny unique task number {i} write concise hello world program."} for i in range(4)]
    big_rows = [{"prompt": f"Big diverse task number {i} implement binary search algorithm cleanly."} for i in range(80)]

    pool2, report2 = bp.build_domain_pool(
        "code",
        30,
        (tiny_spec, big_spec),
        (("low", 0.50), ("medium", 0.35), ("xhigh", 0.15)),
        tokenizer=tok,
        decontam=dec,
        global_seen_hashes=set(),
        seed=7,
        chunk_size=500,
        stream_fn=lambda s, seed: iter(tiny_rows if s.dataset == "tiny/ds" else big_rows),
    )
    assert len(pool2) == 30
    assert report2["total_prompts"] == 30
    assert report2["source_stats"]["tiny/ds[-/train]"]["selected"] == 4
    assert report2["source_stats"]["big/ds[-/train]"]["selected"] == 26
    assert report2["source_stats"]["big/ds[-/train]"]["backfill"] == 11


def test_datagen_monitor_webui_log_parser() -> None:
    log_gen = "\n".join([
        "[2026-12-03T01:52:48+09:00] === Starting generator (domain=code, worker=w0, chunks=0-0, keep_alive=1) ===",
        "[2026-12-03T01:52:52+09:00] GPU check (p6gen-code-w0-g4a, existing_warm): GPU=NVIDIA RTX PRO 6000 Blackwell VRAM=95.0GB OK=1",
        "[2026-12-03T01:53:24+09:00] Launching detached setup on p6gen-code-w0-g4a...",
        "[2026-12-03T01:55:21+09:00] [setup 7/30] STATUS=OK:POOL=1",
        "[2026-12-03T01:55:21+09:00] Launching gen_domain_think_vllm.py (code/w0, chunks=0-0)...",
        "[2026-12-03T02:02:16+09:00] ALIVE=1 DONE=0 STATUS=running LAST=(MainProcess pid=3858) INFO Engine 000: Avg prompt throughput: 633.7 tokens/s, Avg generation throughput: 2201.4 tokens/s, Running: 128 reqs, Waiting: 128 reqs, GPU KV cache usage: 47.8%, Prefix cache hit rate: 12.5%",
        "[2026-12-03T02:03:04+09:00] ALIVE=1 DONE=0 STATUS=running LAST=[progress:code:w0] done=250/500 active=128 gen_tok=0.84M (2150 tok/s)",
    ])
    st_gen = dmw.parse_worker_log(log_gen)
    assert st_gen["phase"] == "generating"
    assert st_gen["session"] == "p6gen-code-w0-g4a"
    assert st_gen["chunks"] == "0-0"
    assert st_gen["target_count"] == 500
    assert st_gen["done_count"] == 250
    assert st_gen["gen_tok_s"] == pytest.approx(2150.0)
    assert st_gen["prompt_tok_s"] == pytest.approx(633.7)
    assert st_gen["kv_cache_pct"] == pytest.approx(47.8)
    assert st_gen["prefix_hit_pct"] == pytest.approx(12.5)
    assert len(st_gen["history"]) == 2

    log_412 = "\n".join([
        "[2026-12-03T01:53:03+09:00] === Starting generator (domain=math, worker=w0, chunks=0-0, keep_alive=1) ===",
        "[2026-12-03T02:03:40+09:00] [Round 30] Requesting Colab GPU: G4 (p6gen-math-w0-g4a)...",
        "[colab] Allocation refused (precondition failed). This can mean too many active sessions...",
    ])
    st_412 = dmw.parse_worker_log(log_412)
    assert st_412["phase"] == "acquiring"
    assert st_412["round"] == 30
    assert st_412["wait_reason"] == "412_limit"

    log_503 = "\n".join([
        "[2026-12-03T01:55:00+09:00] === Starting generator (domain=math, worker=w0, chunks=0-0, keep_alive=1) ===",
        "[2026-12-03T01:55:01+09:00] [Round 4] Requesting Colab GPU: G4 (p6gen-math-w0-g4a)...",
        "ColabRequestError: Service Unavailable",
    ])
    assert dmw.parse_worker_log(log_503)["wait_reason"] == "503_unavailable"

    log_setup = "\n".join([
        "[2026-12-03T02:00:00+09:00] === Starting generator (domain=en, worker=w0, chunks=0-0, keep_alive=1) ===",
        "[2026-12-03T02:01:00+09:00] GPU check (p6gen-en-w0-g4b, G4): GPU=RTX PRO 6000 VRAM=95.0GB OK=1",
        "[2026-12-03T02:02:06+09:00] [setup 5/30] WAIT alive=1",
    ])
    st_setup = dmw.parse_worker_log(log_setup)
    assert st_setup["phase"] == "setup"
    assert st_setup["setup_progress"] == "5/30 WAIT alive=1"

    log_done = log_gen + "\n[2026-12-03T02:10:00+09:00] ALIVE=0 DONE=1 STATUS=done LAST=ok\n[2026-12-03T02:10:00+09:00] Batch COMPLETE & uploaded to gdrive:x/w0! Keeping warm VM p6gen-code-w0-g4a ALIVE (KEEP_ALIVE=1)."
    st_done = dmw.parse_worker_log(log_done)
    assert st_done["phase"] == "done"
    assert st_done["done_count"] == 250  # preserves exact reported done count once seen

    # Verify HTML renders without formatting errors
    html = dmw.render_html("tok123")
    assert "Phase 6 DFly-SFT" in html and "tok123" in html


def test_effort_max_tokens_override_and_session_pin_dry_run() -> None:
    caps = gdt.parse_effort_max_tokens("low:6144,medium:8192,xhigh:12288,none:4096")
    assert caps == {"low": 6144, "medium": 8192, "xhigh": 12288, "none": 4096}
    assert gdt.parse_effort_max_tokens("") == {}
    with pytest.raises(ValueError):
        gdt.parse_effort_max_tokens("bogus:1000")
    with pytest.raises(ValueError):
        gdt.parse_effort_max_tokens("low:16")

    res = subprocess.run(
        [
            str(REPO_ROOT / "colab" / "launch_gen_domain_parallel.sh"),
            "--domain", "math",
            "--session", "p6gen-en-w0-g4b",
            "--effort-max-tokens", "low:6144,medium:8192,xhigh:12288,none:4096",
            "--chunks", "0-23",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = res.stdout
    assert "pinned=p6gen-en-w0-g4b" in out
    assert "effort_max_tokens=low:6144,medium:8192,xhigh:12288,none:4096" in out
    assert "chunks=0-23 keep_alive=1" in out


def test_publish_legacy_dedup_split_decontam_and_merge_out_dir(tmp_path: Path) -> None:
    def _rec(rid: str, prompt: str, *, domain: str = "ja-supp") -> dict:
        return {
            "id": rid,
            "domain": domain,
            "source": "s",
            "mode": "think",
            "reasoning_effort": "medium",
            "finish_reason": "stop",
            "has_think_close": True,
            "n_answer_tokens": 8,
            "n_comp_tokens": 30,
            "prompt": prompt,
            "input_ids": list(range(40)),
            "loss_mask": [False] * 10 + [True] * 30,
        }

    # 1. Duplicate ID across non-legacy worker shards must fail (ok=False, worker_duplicate_ids==1)
    w0 = tmp_path / "worker" / "shard_w0_0000.jsonl"
    w1 = tmp_path / "worker" / "shard_w1_0000.jsonl"
    w0.parent.mkdir(parents=True)
    w0.write_text(json.dumps(_rec("dup_w", "Prompt A")) + "\n", encoding="utf-8")
    w1.write_text(json.dumps(_rec("dup_w", "Prompt B")) + "\n", encoding="utf-8")
    rep_wdup = pub.validate_and_dedup_shards([w0, w1], domain="ja")
    assert rep_wdup["ok"] is False
    assert rep_wdup["worker_duplicate_ids"] == 1
    assert rep_wdup["legacy_duplicate_ids"] == 0
    assert rep_wdup["duplicate_ids"] == 1

    # 2. Duplicate ID across legacy JA shards succeeds (ok=True, legacy_duplicate_ids==1)
    leg1 = tmp_path / "leg_v1" / "shard_0000.jsonl"
    leg2 = tmp_path / "leg_t10" / "shard_0000.jsonl"
    leg1.parent.mkdir()
    leg2.parent.mkdir()
    leg_row = {
        "id": "leg_dup",
        "domain": None,
        "temperature": 0.6,
        "n_answer_tokens": 12,
        "n_comp_tokens": 20,
        "prompt": "Legacy prompt one",
        "input_ids": list(range(30)),
        "loss_mask": [False] * 10 + [True] * 20,
    }
    leg_eval = {
        "id": "leg_eval",
        "domain": None,
        "temperature": 1.0,
        "n_answer_tokens": 12,
        "n_comp_tokens": 20,
        "prompt": "Eval benchmark prompt",
        "input_ids": list(range(30)),
        "loss_mask": [False] * 10 + [True] * 20,
    }
    leg1.write_text(json.dumps(leg_row) + "\n" + json.dumps(leg_eval) + "\n", encoding="utf-8")
    leg2.write_text(json.dumps({**leg_row, "prompt": "Legacy prompt duplicate copy"}) + "\n", encoding="utf-8")

    # Worker dir with one ja-supp row and one stale shard in merge-out-dir
    wk_clean = tmp_path / "wk_clean" / "shard_w0_0000.jsonl"
    wk_clean.parent.mkdir()
    wk_clean.write_text(json.dumps(_rec("supp_1", "Fresh Japanese prompt")) + "\n", encoding="utf-8")

    decontam = tmp_path / "decontam.jsonl"
    decontam.write_text(json.dumps({"problem": "  eval BENCHMARK prompt "}) + "\n", encoding="utf-8")

    merge_out = tmp_path / "merged_out"
    merge_out.mkdir()
    stale = merge_out / "shard_9999.jsonl"
    stale.write_text("{\"stale\": true}\n", encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "publish_domain_think_hf.py"),
            "--domain", "ja",
            "--local-dir", str(wk_clean.parent),
            "--legacy-ja-dir", str(leg1.parent),
            "--legacy-ja-dir", str(leg2.parent),
            "--merge-out-dir", str(merge_out),
            "--decontam-file", str(decontam),
            "--allow-gate-warnings",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert not stale.exists()
    rep_file = merge_out / "validation_report.json"
    assert rep_file.is_file()
    rep = json.loads(rep_file.read_text(encoding="utf-8"))
    assert rep["ok"] is True
    assert rep["worker_duplicate_ids"] == 0
    assert rep["legacy_duplicate_ids"] == 1
    assert rep["duplicate_ids"] == 1
    assert rep["decontam_skipped"] == 1
    assert rep["clean_rows"] == 2
    assert rep["clean_total_tokens"] == 70
    assert rep["clean_gen_tokens"] == 50
    assert "gt_16384" in rep["lengths"]

    merged_rows = [json.loads(ln) for ln in (merge_out / "shard_0000.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(merged_rows) == 2
    assert all(r["domain"] == "ja" for r in merged_rows)


def test_ja_26key_schema_parity_and_reversed_datasets_load(tmp_path: Path) -> None:
    datasets = pytest.importorskip("datasets")

    supp_row = {
        "id": "supp_1",
        "domain": "ja-supp",
        "source": "ja-supp",
        "subsource": "s_sub",
        "chunk_id": 3,
        "mode": "think",
        "reasoning_effort": "medium",
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "is_greedy": False,
        "finish_reason": "stop",
        "has_think_close": True,
        "has_system": False,
        "has_tools": False,
        "n_prompt_tokens": 10,
        "n_think_tokens": 12,
        "n_answer_tokens": 8,
        "n_comp_tokens": 20,
        "tail_compress_ratio": 1.0,
        "model": "Qwen/Qwen3.8-27B",
        "prompt": "Supp prompt 1",
        "thinking": "step",
        "answer": "ans",
        "input_ids": list(range(30)),
        "loss_mask": [False] * 10 + [True] * 20,
    }
    legacy_row_1 = {
        "id": "leg_1",
        "temperature": 0.6,
        "n_answer_tokens": 8,
        "n_comp_tokens": 20,
        "n_prompt_tokens": 10,
        "n_think_tokens": 12,
        "tail_compress_ratio": 1.0,
        "model": "Qwen/Qwen3.8-27B",
        "prompt": "Legacy prompt 1",
        "thinking": "t1",
        "answer": "a1",
        "input_ids": list(range(30)),
        "loss_mask": [False] * 10 + [True] * 20,
    }
    legacy_row_2 = {**legacy_row_1, "id": "leg_2", "prompt": "Legacy prompt 2", "chunk_id": None}

    norm = pub.normalize_legacy_ja_record(legacy_row_1)
    assert set(norm.keys()) == set(supp_row.keys())
    assert len(norm) == 26
    assert norm["chunk_id"] == -1
    assert norm["has_system"] is False
    assert norm["has_tools"] is False

    wk_dir = tmp_path / "wk"
    leg_dir = tmp_path / "leg"
    merge_dir = tmp_path / "merged"
    wk_dir.mkdir()
    leg_dir.mkdir()
    (wk_dir / "shard_w0_0000.jsonl").write_text(json.dumps(supp_row) + "\n", encoding="utf-8")
    (leg_dir / "shard_0000.jsonl").write_text(
        json.dumps(legacy_row_1) + "\n" + json.dumps(legacy_row_2) + "\n",
        encoding="utf-8",
    )

    rep = pub.validate_and_dedup_shards(
        [wk_dir / "shard_w0_0000.jsonl"],
        domain="ja",
        legacy_paths=[leg_dir / "shard_0000.jsonl"],
        merge_out_dir=merge_dir,
        shard_size=1,
    )
    assert rep["ok"] is True
    assert rep["clean_rows"] == 3
    shards = sorted(str(p) for p in merge_dir.glob("shard_*.jsonl"))
    assert len(shards) == 3
    rev_shards = list(reversed(shards))  # legacy-first order used to fail with int64 -> null CastError

    ds_arrow = datasets.load_dataset("json", data_files=rev_shards, split="train")
    assert len(ds_arrow) == 3
    assert len(ds_arrow.column_names) == 26
    assert set(ds_arrow["chunk_id"]) == {-1, 3}

    ds_stream = datasets.load_dataset("json", data_files=rev_shards, split="train", streaming=True)
    stream_rows = list(ds_stream)
    assert len(stream_rows) == 3
    assert [r["chunk_id"] for r in stream_rows] == [-1, -1, 3]


def test_drop_malformed_tags_subsource_cap_and_clean_gt8192_gate(tmp_path: Path) -> None:
    def _mk(
        rid: str,
        prompt: str,
        *,
        source: str = "s1",
        subsource: str = "sub1",
        effort: str = "low",
        finish: str = "stop",
        answer: str = "ok",
        total_len: int = 30,
    ) -> dict:
        prompt_len = min(10, total_len // 3)
        comp_len = total_len - prompt_len
        return {
            "id": rid,
            "domain": "code",
            "source": source,
            "subsource": subsource,
            "mode": "think",
            "reasoning_effort": effort,
            "finish_reason": finish,
            "has_think_close": True,
            "n_answer_tokens": 8,
            "n_comp_tokens": comp_len,
            "prompt": prompt,
            "answer": answer,
            "input_ids": list(range(total_len)),
            "loss_mask": [False] * prompt_len + [True] * comp_len,
        }

    s_filter = tmp_path / "filter.jsonl"
    filter_rows = [
        _mk("bad_tc", "P bad tc", answer="oops </tool_call>"),
        _mk("bad_th", "P bad th", answer="leak </think> ok"),
        _mk("good_tc", "P good tc", answer="<tool_call>{\"a\":1}</tool_call>"),
        _mk("swe_1", "P swe 1", source="swe-smith", subsource="swe-smith"),
        _mk("swe_2", "P swe 2", source="swe-smith", subsource="swe-smith"),
        _mk("swe_3", "P swe 3", source="swe-smith", subsource="swe-smith"),
        _mk("swe_4", "P swe 4", source="swe-smith", subsource="swe-smith"),
    ]
    s_filter.write_text("".join(json.dumps(r) + "\n" for r in filter_rows), encoding="utf-8")

    rep_f = pub.validate_and_dedup_shards(
        [s_filter],
        domain="code",
        effort_mix_spec="low:1.0,medium:0.0,xhigh:0.0",
        max_subsource_rows=pub.parse_subsource_caps(["swe-smith:2"]),
        drop_malformed_tags=True,
    )
    assert rep_f["ok"] is True
    assert rep_f["malformed_tag_skipped"] == 2
    assert rep_f["subsource_cap_skipped"] == 2
    assert rep_f["clean_rows"] == 3

    # Verify gate_warnings uses clean_gt_8192 instead of raw length-truncated >8192 rows
    s_gate = tmp_path / "gate.jsonl"
    gate_rows: list[dict] = []
    for i in range(10):
        gate_rows.append(_mk(f"cl_l_{i}", f"PL {i}", effort="low", total_len=200))
    for i in range(8):
        gate_rows.append(_mk(f"cl_m_{i}", f"PM {i}", effort="medium", total_len=200))
    for i in range(3):
        gate_rows.append(_mk(f"cl_x_{i}", f"PX {i}", effort="xhigh", total_len=200))
    for i in range(2):
        gate_rows.append(_mk(f"cl_long_{i}", f"PLong {i}", effort="low", total_len=8300))
    for i in range(5):
        gate_rows.append(_mk(f"tr_{i}", f"PT {i}", effort="xhigh", finish="length", total_len=8300))
    s_gate.write_text("".join(json.dumps(r) + "\n" for r in gate_rows), encoding="utf-8")

    rep_g = pub.validate_and_dedup_shards(
        [s_gate],
        domain="code",
        effort_mix_spec="low:0.50,medium:0.35,xhigh:0.15",
    )
    assert rep_g["lengths"]["gt_8192"] == 7  # 7/28 = 25.0% raw > 20%
    assert rep_g["lengths"]["clean_gt_8192"] == 2  # 2/28 = 7.1% clean < 20%
    assert rep_g["gate_warnings"] == []


def test_datagen_monitor_rclone_remote_default_and_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QSA_DFLY2_RCLONE_REMOTE", raising=False)
    st_default = dmw.DatagenMonitorState(tmp_path, ["code"])
    assert st_default.rclone_remote == "gdrive:your-archive"

    monkeypatch.setenv("QSA_DFLY2_RCLONE_REMOTE", "myremote:bucket/sub/")
    st_env = dmw.DatagenMonitorState(tmp_path, ["code"])
    assert st_env.rclone_remote == "myremote:bucket/sub"

    st_arg = dmw.DatagenMonitorState(tmp_path, ["code"], rclone_remote="custom:archive/")
    assert st_arg.rclone_remote == "custom:archive"
