from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import gen_ja_think_vllm as gj  # noqa: E402


def test_output_accumulator_delta_vs_cumulative_parity() -> None:
    steps = [
        ([10, 11], "こん"),
        ([12], "にちは"),
        ([], ""),
        ([13, 14, 15], "！</think>\n回答です。"),
    ]
    acc_delta = gj.OutputAccumulator(delta_mode=True)
    acc_cum = gj.OutputAccumulator(delta_mode=False)

    cum_ids: list[int] = []
    cum_text = ""
    delta_count = 0
    cum_count = 0
    for ids, txt in steps:
        delta_count += acc_delta.update(ids, txt)
        cum_ids = cum_ids + list(ids)
        cum_text = cum_text + txt
        cum_count += acc_cum.update(cum_ids, cum_text)

    assert delta_count == cum_count == 6
    assert acc_delta.token_ids == acc_cum.token_ids == [10, 11, 12, 13, 14, 15]
    assert acc_delta.text == acc_cum.text == "こんにちは！</think>\n回答です。"
    assert acc_delta.tail_text(6) == acc_cum.tail_text(6) == "\n回答です。"
    assert acc_delta.tail_text(100) == acc_cum.tail_text(100) == acc_delta.text


def test_split_think_and_count_modes() -> None:
    comp_ids = [1, 2, 99, 3, 4, 5]
    has_close, think, ans, nt, na = gj.split_think_and_count(
        "<think>推論です</think>\n答え",
        comp_ids,
        mode="think",
        think_close_tid=99,
    )
    assert has_close is True
    assert think == "推論です"
    assert ans == "答え"
    assert (nt, na) == (3, 3)

    # Multi-token </think> fallback uses encode_fn
    has_close2, think2, ans2, nt2, na2 = gj.split_think_and_count(
        "考え方</think>最終解",
        [10, 20, 30, 40, 50],
        mode="think",
        think_close_tid=None,
        encode_fn=lambda s: [1, 2],
    )
    assert has_close2 is True
    assert (think2, ans2) == ("考え方", "最終解")
    assert (nt2, na2) == (2, 3)

    # NoThink ignores any accidental </think> substring and assigns all tokens to answer
    has_close3, think3, ans3, nt3, na3 = gj.split_think_and_count(
        "直接回答です </think> テスト ",
        [1, 2, 99, 3],
        mode="nothink",
        think_close_tid=99,
    )
    assert has_close3 is False
    assert think3 == ""
    assert ans3 == "直接回答です </think> テスト"
    assert (nt3, na3) == (0, 4)


def test_loop_detectors() -> None:
    # Clean sequence must not trigger exact or soft loop
    clean_ids = list(range(1, 2600))
    clean_text = "".join(f"段落{i}: 今日は天気{i % 97}度、計算結果={(i * 37) % 997}です。\n" for i in range(180))
    assert gj.detect_exact_loop(clean_ids) is False
    assert gj.detect_soft_loop(clean_text, clean_ids)[0] is False

    # Periodic exact loop (period 8 repeated > 4x at tail)
    exact_ids = list(range(1200)) + ([101, 102, 103, 104, 105, 106, 107, 108] * 8)
    assert gj.detect_exact_loop(exact_ids) is True

    # Soft repetitive counting/phrase loop with low unique 4-grams + low zlib ratio
    soft_text = ("同じ検証を繰り返します。step=1。念のため再確認します。\n") * 200
    soft_ids = ([50, 51, 52, 53] * 600)[:2400]
    is_soft, ratio = gj.detect_soft_loop(soft_text, soft_ids)
    assert is_soft is True
    assert ratio < 0.20


def test_try_restore_remote_file(tmp_path: Path, monkeypatch) -> None:
    dst = tmp_path / "prompts_pool.json"
    assert gj.try_restore_remote_file("", "prompts_pool.json", dst) is False

    # Simulated failure leaves no stale partial file
    def _fail_run(*args, **kwargs):
        dst.write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(args[0], returncode=1, stdout="", stderr="not found")

    monkeypatch.setattr(gj.subprocess, "run", _fail_run)
    assert gj.try_restore_remote_file("gdrive:test", "prompts_pool.json", dst) is False
    assert not dst.exists()

    # Simulated success populates non-empty file
    def _ok_run(*args, **kwargs):
        dst.write_text('[{"id":"a1"}]', encoding="utf-8")
        return subprocess.CompletedProcess(args[0], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(gj.subprocess, "run", _ok_run)
    assert gj.try_restore_remote_file("gdrive:test", "prompts_pool.json", dst) is True
    assert dst.read_text(encoding="utf-8") == '[{"id":"a1"}]'
