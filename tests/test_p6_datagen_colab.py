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
