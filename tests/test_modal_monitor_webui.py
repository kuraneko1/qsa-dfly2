"""Zero-network unit tests for scripts/modal_monitor_webui.py."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import modal_monitor_webui as mmw  # noqa: E402


def test_id_validation_and_stop_path() -> None:
    assert mmw.is_valid_run_id("dfly2-p5")
    assert mmw.is_valid_run_id("stage1_a1.v2")
    for bad in ("", ".", "..", "../etc", "a/b", "run;rm", "run id"):
        assert not mmw.is_valid_run_id(bad), f"Expected invalid run_id: {bad!r}"

    assert mmw.is_valid_container_id("ta-TESTCTR123456")
    for bad in ("", "ta-", "ap-123", "ta-123;id", "../ta-1"):
        assert not mmw.is_valid_container_id(bad), f"Expected invalid container_id: {bad!r}"

    assert mmw.is_valid_app_id("ap-TESTAPP123456")
    for bad in ("", "ap-", "ta-123", "ap-123 && ls"):
        assert not mmw.is_valid_app_id(bad), f"Expected invalid app_id: {bad!r}"

    assert mmw.build_vol_stop_path("runs", "dfly2-p5") == "/vol/runs/dfly2-p5/STOP"
    assert mmw.build_vol_stop_path("/runs/", "dfly2-p5") == "/vol/runs/dfly2-p5/STOP"
    with pytest.raises(ValueError):
        mmw.build_vol_stop_path("runs", "../escape")

    # Warm-start --init-weights path must not hijack active run_id detection
    assert mmw.extract_run_id_from_log("init_weights=/vol/runs/dfly2-p5-pilot/best.safetensors") is None
    assert mmw.extract_run_id_from_log("cmd --out-dir /vol/runs/dfly2-p5 --run-id dfly2-p5") == "dfly2-p5"
    assert mmw.extract_run_id_from_log("[train] run_id=dfly2-p5 step=1") == "dfly2-p5"


def test_parse_modal_apps_and_containers() -> None:
    apps_json = json.dumps(
        [
            {
                "app_id": "ap-OLD000",
                "description": "qsa-dfly2-phase5",
                "state": "stopped",
                "tasks": "0",
                "created_at": "2026-12-01 10:00:00+09:00",
                "stopped_at": "2026-12-01 11:00:00+09:00",
            },
            {
                "app_id": "ap-TESTAPP123456",
                "description": "qsa-dfly2-phase5",
                "state": "ephemeral (detached)",
                "tasks": "1",
                "created_at": "2026-12-02 08:14:59+09:00",
                "stopped_at": None,
            },
            {
                "app_id": "ap-OTHER",
                "description": "unrelated-app",
                "state": "deployed",
                "tasks": "1",
                "created_at": "2026-12-02 09:00:00+09:00",
                "stopped_at": None,
            },
        ]
    )
    containers_json = json.dumps(
        [
            {
                "container_id": "ta-TESTCTR123456",
                "app_id": "ap-TESTAPP123456",
                "app_name": "qsa-dfly2-phase5",
                "start_time": "2026-12-02 08:23:09+09:00",
            }
        ]
    )

    parsed = mmw.parse_modal_apps_and_containers(apps_json, containers_json, "qsa-dfly2-phase5")
    assert parsed["active_app_id"] == "ap-TESTAPP123456"
    assert parsed["active_app_state"] == "ephemeral (detached)"
    assert parsed["active_app_url"] == "https://modal.com/id/ap-TESTAPP123456"
    assert parsed["active_container_id"] == "ta-TESTCTR123456"

    # When stopped, both active IDs remain empty
    stopped_apps = json.dumps(
        [
            {
                "app_id": "ap-OLD000",
                "description": "qsa-dfly2-phase5",
                "state": "stopped",
                "tasks": "0",
                "created_at": "2026-12-01 10:00:00+09:00",
                "stopped_at": "2026-12-01 11:00:00+09:00",
            }
        ]
    )
    idle = mmw.parse_modal_apps_and_containers(stopped_apps, "[]", "qsa-dfly2-phase5")
    assert idle["active_app_id"] == ""
    assert idle["active_app_url"] == ""
    assert idle["active_container_id"] == ""


def test_load_run_state_and_log_precedence(tmp_path: Path) -> None:
    rdir = tmp_path / "dfly2-p5"
    rdir.mkdir()
    (rdir / "run_meta.json").write_text(
        json.dumps({"run_id": "dfly2-p5", "total_steps": 1500, "lr": 5e-5, "select_metric": "sampling_tau"}),
        encoding="utf-8",
    )
    (rdir / "manifest.json").write_text(
        json.dumps({"summary": {"best_step": 50, "best_tau": 2.9917}}),
        encoding="utf-8",
    )
    rows = [
        {
            "phase": "eval",
            "step": 0,
            "total_steps": 1500,
            "mean_tau": 2.9053,
            "sampling_tau": 2.9917,
            "greedy_tau": 3.1155,
            "select_metric": "sampling_tau",
            "domain_sampling_tau": {"math": 3.65, "code": 2.82, "en": 2.70, "ja": 2.77},
        },
        {
            "phase": "train",
            "step": 1,
            "total_steps": 1500,
            "loss": 1.12,
            "grad_norm": 1.34,
            "mean_tau": 2.61,
            "tok_per_sec": 2345.0,
            "vram_gb": 49.5,
        },
    ]
    (rdir / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (rdir / "train.log").write_text("volume line 1\nvolume line 2\n", encoding="utf-8")

    modal_info_active = {
        "active_app_id": "ap-TESTAPP123456",
        "active_run_id": "dfly2-p5",
    }
    st_live = mmw.load_run_state(
        run_id="dfly2-p5",
        rdir=rdir,
        modal_info=modal_info_active,
        live_tail="live stream line 99",
        live_app_id="ap-TESTAPP123456",
        live_run_id="dfly2-p5",
        remote_stop_flag=False,
    )
    assert st_live["meta"]["total_steps"] == 1500
    assert st_live["meta"]["steps"] == 1500
    assert len(st_live["rows"]) == 2
    assert st_live["rows"][0]["sampling_tau"] == pytest.approx(2.9917)
    assert st_live["rows"][1]["grad_norm"] == pytest.approx(1.34)
    assert st_live["log_source"] == "modal_live"
    assert st_live["log_tail"] == "live stream line 99"
    assert st_live["stop_requested"] is False

    # Inactive or other historical run falls back to volume train.log
    st_hist = mmw.load_run_state(
        run_id="dfly2-p5-pilot",
        rdir=rdir,
        modal_info=modal_info_active,
        live_tail="live stream line 99",
        live_app_id="ap-TESTAPP123456",
        live_run_id="dfly2-p5",
        remote_stop_flag=True,
    )
    assert st_hist["log_source"] == "volume"
    assert "volume line 2" in st_hist["log_tail"]
    assert st_hist["stop_requested"] is True


def test_execute_control_action(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    modal_info = {
        "active_app_id": "ap-TESTAPP123456",
        "active_container_id": "ta-TESTCTR123456",
    }
    rdir = tmp_path / "dfly2-p5"

    code, res = mmw.execute_control_action(
        action="graceful_stop",
        run_id="dfly2-p5",
        runs_prefix="runs",
        modal_info=modal_info,
        modal_bin="/usr/bin/modal",
        local_run_dir=rdir,
        subprocess_run=fake_run,
    )
    assert code == 200 and res["ok"] is True
    assert calls[-1] == [
        "/usr/bin/modal",
        "container",
        "exec",
        "--no-pty",
        "ta-TESTCTR123456",
        "touch",
        "/vol/runs/dfly2-p5/STOP",
    ]
    assert (rdir / "STOP").exists()

    code, res = mmw.execute_control_action(
        action="clear_stop",
        run_id="dfly2-p5",
        runs_prefix="runs",
        modal_info=modal_info,
        modal_bin="/usr/bin/modal",
        local_run_dir=rdir,
        subprocess_run=fake_run,
    )
    assert code == 200 and res["ok"] is True
    assert calls[-1] == [
        "/usr/bin/modal",
        "container",
        "exec",
        "--no-pty",
        "ta-TESTCTR123456",
        "rm",
        "-f",
        "/vol/runs/dfly2-p5/STOP",
    ]
    assert not (rdir / "STOP").exists()

    code, res = mmw.execute_control_action(
        action="force_stop",
        run_id="dfly2-p5",
        runs_prefix="runs",
        modal_info=modal_info,
        modal_bin="/usr/bin/modal",
        local_run_dir=rdir,
        subprocess_run=fake_run,
    )
    assert code == 200 and res["ok"] is True
    assert calls[-1] == ["/usr/bin/modal", "app", "stop", "-y", "ap-TESTAPP123456"]

    # Missing container/app returns 409 cleanly
    code_no_ctr, res_no_ctr = mmw.execute_control_action(
        action="graceful_stop",
        run_id="dfly2-p5",
        runs_prefix="runs",
        modal_info={"active_app_id": "", "active_container_id": ""},
        modal_bin="/usr/bin/modal",
        local_run_dir=rdir,
        subprocess_run=fake_run,
    )
    assert code_no_ctr == 409 and res_no_ctr["ok"] is False

    code_no_app, res_no_app = mmw.execute_control_action(
        action="force_stop",
        run_id="dfly2-p5",
        runs_prefix="runs",
        modal_info={"active_app_id": "", "active_container_id": ""},
        modal_bin="/usr/bin/modal",
        local_run_dir=rdir,
        subprocess_run=fake_run,
    )
    assert code_no_app == 409 and res_no_app["ok"] is False


def test_render_html_and_js_syntax(tmp_path: Path) -> None:
    html = mmw.render_html("test-tok-123")
    assert "Modal WebUI" in html
    assert "Colab WebUI" not in html
    assert "colab_info" not in html
    assert "__TOKEN_" not in html
    assert '"test-tok-123"' in html

    m = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
    assert m is not None
    node_bin = shutil.which("node")
    if node_bin:
        js_file = tmp_path / "modal_webui.js"
        js_file.write_text(m.group(1), encoding="utf-8")
        res = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True)
        assert res.returncode == 0, f"JS syntax error: {res.stderr}"


def test_webpush_no_crypto_fallback_and_monitor_saveprefs_sync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import monitor_webui as mw
    import webpush as wp

    monkeypatch.setattr(wp, "_HAS_CRYPTO", False)
    vapid = wp.load_or_create_vapid(tmp_path / "vapid.json")
    assert vapid == {"private_pem": "", "public_b64u": "", "subject": ""}
    ok, code, msg = wp.send_web_push({"endpoint": "https://example.com", "keys": {}}, {"title": "t"})
    assert ok is False and code == 0 and "cryptography" in msg
    bcast = wp.broadcast_push("title", "body", force=True)
    assert bcast["sent"] == 0 and "cryptography" in bcast["message"]

    html = mw.render_html("tok-sync-check")
    m_prefs = re.search(r"async function savePrefs\(\)\s*\{(.*?)\};", html, flags=re.DOTALL)
    assert m_prefs is not None
    prefs_block = m_prefs.group(1)
    assert "compile_start:" in prefs_block
    assert "first_step:" in prefs_block

    m_js = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
    assert m_js is not None
    node_bin = shutil.which("node")
    if node_bin:
        js_file = tmp_path / "colab_webui.js"
        js_file.write_text(m_js.group(1), encoding="utf-8")
        res = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True)
        assert res.returncode == 0, f"JS syntax error in scripts/monitor_webui.py: {res.stderr}"
