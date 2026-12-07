#!/usr/bin/env python3
"""Real-time 3-Pane Obsidian Dark WebUI for Phase 6 Multi-Worker Colab Datagen.

Monitors ``code``, ``math``, ``en`` (and optional ``ja-supp``) Colab G4 workers
simultaneously side-by-side using strictly passive local log/report reads plus periodic
``colab sessions`` / ``colab usage`` and ``rclone lsjson`` snapshots (never running
automated ``colab exec`` polls that could contend with active launchers). An explicit
user-triggered ``POST /api/peek`` button performs a single bounded remote inspection
(``gen.log`` tail, ``manifest_w0.json``, and ``nvidia-smi``) on demand.
"""

from __future__ import annotations

import argparse
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect width="64" height="64" rx="14" fill="#09090b"/>
  <rect x="6" y="6" width="52" height="52" rx="10" fill="none" stroke="#27272a" stroke-width="2"/>
  <rect x="15" y="18" width="9" height="28" rx="3" fill="#34d399"/>
  <rect x="27.5" y="18" width="9" height="28" rx="3" fill="#fbbf24"/>
  <rect x="40" y="18" width="9" height="28" rx="3" fill="#38bdf8"/>
</svg>"""

VALID_DOMAIN_RE = re.compile(r"^[a-z0-9-]+$")
VALID_SESSION_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

_TS_PREFIX_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[^\]]*)\]\s*(.*)$")
_START_RE = re.compile(
    r"=== Starting generator \(domain=([^,]+),\s*worker=([^,]+),\s*chunks=([^,]+),\s*keep_alive=([01])\) ==="
)
_ROUND_RE = re.compile(r"\[Round\s+(\d+)\]\s+Requesting Colab GPU:\s+(\S+)\s+\(([^)]+)\)")
_GPU_CHECK_RE = re.compile(r"GPU check \(([^,]+),\s*([^)]+)\):\s*(.*)")
_SETUP_LAUNCH_RE = re.compile(r"Launching detached setup on\s+([^\.\s]+)")
_SETUP_POLL_RE = re.compile(r"\[setup\s+(\d+/\d+)\]\s+(.*)")
_LAUNCH_GEN_RE = re.compile(r"Launching gen_domain_think_vllm\.py\s+\(([^,]+),\s*chunks=([^)]+)\)")
_ENGINE_RE = re.compile(
    r"Avg prompt throughput:\s*([\d.]+)\s*tokens/s,\s*Avg generation throughput:\s*([\d.]+)\s*tokens/s,\s*"
    r"Running:\s*(\d+)\s*reqs,\s*Waiting:\s*(\d+)\s*reqs,\s*GPU KV cache usage:\s*([\d.]+)%(?:,\s*Prefix cache hit rate:\s*([\d.]+)%)?"
)
_PROGRESS_RE = re.compile(
    r"\[progress:[^\]]+\]\s+done=(\d+)/(\d+)\s+active=(\d+)\s+gen_tok=([\d.]+)M\s+\(([\d.]+)\s*tok/s\)"
)
_SHARD_RE = re.compile(
    r"\[shard:[^\]]+\]\s+saved=(\d+)\s+stop=(\d+)/(\d+)\s+tok/s=([\d.]+)\s+vram=([\d.]+)GB\s+total=(\d+)/(\d+)"
)
_COMPLETE_RE = re.compile(r"Batch COMPLETE & uploaded to\s+(\S+)!\s*(.*)")
_SESSION_LINE_RE = re.compile(
    r"^\[([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:\s*([^|]+)\|\s+Shape:\s*([^|]+)\|\s+Variant:\s*(\S+)"
)
_COLAB_BIN = shutil.which("colab") or str(Path.home() / ".local" / "bin" / "colab")
_RCLONE_BIN = shutil.which("rclone") or str(Path.home() / ".local" / "bin" / "rclone")


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    local_bin = str(Path.home() / ".local" / "bin")
    path = env.get("PATH", "")
    if local_bin not in path.split(":"):
        env["PATH"] = f"{local_bin}:{path}" if path else local_bin
    return env


def parse_chunks_target(chunks_str: str, chunk_size: int = 500, pool_total: int | None = None) -> int:
    s = (chunks_str or "").strip()
    if not s or s.upper() == "ALL":
        return int(pool_total) if pool_total and pool_total > 0 else chunk_size
    if "-" in s:
        a_s, b_s = s.split("-", 1)
        try:
            lo, hi = int(a_s.strip()), int(b_s.strip())
            if hi >= lo >= 0:
                return (hi - lo + 1) * max(1, int(chunk_size))
        except ValueError:
            pass
    try:
        int(s)
        return max(1, int(chunk_size))
    except ValueError:
        return int(pool_total) if pool_total and pool_total > 0 else chunk_size


def parse_worker_log(text: str, *, chunk_size: int = 500, pool_total: int | None = None) -> dict[str, Any]:
    """Parse a worker's ``launch.log`` into structured live telemetry & sparkline history."""
    state: dict[str, Any] = {
        "phase": "idle",
        "session": "",
        "acquired_mode": "",
        "gpu_info": "",
        "chunks": "",
        "keep_alive": 1,
        "round": 0,
        "wait_reason": "",
        "wait_detail": "",
        "setup_progress": "",
        "done_count": 0,
        "target_count": pool_total if pool_total else 0,
        "running_reqs": None,
        "waiting_reqs": None,
        "gen_tok_s": None,
        "prompt_tok_s": None,
        "kv_cache_pct": None,
        "prefix_hit_pct": None,
        "gen_tokens_m": None,
        "vram_gb": None,
        "last_ts": "",
        "last_line": "",
        "error_message": "",
        "history": [],
        "log_tail": "",
    }
    clean_text = ANSI_RE.sub("", text or "")
    lines = clean_text.splitlines()
    state["log_tail"] = "\n".join(lines[-35:])
    if not lines:
        return state

    last_history_key: tuple[str, Any, Any, Any] | None = None

    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        state["last_line"] = s
        ts = ""
        body = s
        m_ts = _TS_PREFIX_RE.match(s)
        if m_ts:
            ts, body = m_ts.group(1), m_ts.group(2).strip()
            state["last_ts"] = ts

        m_start = _START_RE.search(body)
        if m_start:
            chunks = m_start.group(3).strip()
            state["chunks"] = chunks
            state["keep_alive"] = int(m_start.group(4))
            state["target_count"] = parse_chunks_target(chunks, chunk_size=chunk_size, pool_total=pool_total)
            state["phase"] = "acquiring"
            state["wait_reason"] = ""
            state["wait_detail"] = ""
            state["error_message"] = ""
            continue

        m_round = _ROUND_RE.search(body)
        if m_round:
            state["round"] = int(m_round.group(1))
            if state["phase"] in ("idle", "acquiring", "error"):
                state["phase"] = "acquiring"
            continue

        if "Allocation refused (precondition failed)" in body or "too many active sessions" in body:
            state["wait_reason"] = "412_limit"
            state["wait_detail"] = "Colab 412: 同時稼働上限または一時的な枠制限"
            continue
        if "Service Unavailable" in body:
            state["wait_reason"] = "503_unavailable"
            state["wait_detail"] = "Colab 503: G4 空き在庫待ち"
            continue
        if "Connection was lost" in body or "[retry " in body:
            state["wait_reason"] = "websocket_retry"
            state["wait_detail"] = "Colab WebSocket 再接続中"
            continue

        m_gpu = _GPU_CHECK_RE.search(body)
        if m_gpu:
            sess, acq_mode, info = m_gpu.group(1).strip(), m_gpu.group(2).strip(), m_gpu.group(3).strip()
            if "OK=1" in info:
                state["session"] = sess
                state["acquired_mode"] = acq_mode
                state["gpu_info"] = info.replace("OK=1", "").strip()
                state["wait_reason"] = ""
                state["wait_detail"] = ""
                if state["phase"] == "acquiring":
                    state["phase"] = "setup"
            continue

        m_sl = _SETUP_LAUNCH_RE.search(body)
        if m_sl:
            state["session"] = m_sl.group(1).strip()
            state["phase"] = "setup"
            continue

        m_sp = _SETUP_POLL_RE.search(body)
        if m_sp:
            step_lbl, st_txt = m_sp.group(1), m_sp.group(2).strip()
            state["setup_progress"] = f"{step_lbl} {st_txt}".strip()
            if state["phase"] in ("acquiring", "setup"):
                state["phase"] = "setup"
            continue

        m_lg = _LAUNCH_GEN_RE.search(body)
        if m_lg:
            state["phase"] = "loading"
            state["wait_reason"] = ""
            state["wait_detail"] = ""
            continue

        if "ALIVE=1 DONE=0 STATUS=running" in body:
            if state["phase"] in ("idle", "acquiring", "setup"):
                state["phase"] = "loading"

        m_eng = _ENGINE_RE.search(body)
        if m_eng:
            state["prompt_tok_s"] = float(m_eng.group(1))
            state["gen_tok_s"] = float(m_eng.group(2))
            state["running_reqs"] = int(m_eng.group(3))
            state["waiting_reqs"] = int(m_eng.group(4))
            state["kv_cache_pct"] = float(m_eng.group(5))
            if m_eng.group(6) is not None:
                state["prefix_hit_pct"] = float(m_eng.group(6))
            if state["phase"] != "done":
                state["phase"] = "generating"
            hk = (ts, state["gen_tok_s"], state["kv_cache_pct"], state["done_count"])
            if hk != last_history_key:
                state["history"].append(
                    {
                        "ts": ts,
                        "gen_tok_s": state["gen_tok_s"],
                        "kv_cache_pct": state["kv_cache_pct"],
                        "done_count": state["done_count"],
                    }
                )
                last_history_key = hk
            continue

        m_prog = _PROGRESS_RE.search(body)
        if m_prog:
            state["done_count"] = int(m_prog.group(1))
            state["target_count"] = int(m_prog.group(2))
            state["running_reqs"] = int(m_prog.group(3))
            state["gen_tokens_m"] = float(m_prog.group(4))
            state["gen_tok_s"] = float(m_prog.group(5))
            if state["phase"] != "done":
                state["phase"] = "generating"
            hk = (ts, state["gen_tok_s"], state["kv_cache_pct"], state["done_count"])
            if hk != last_history_key:
                state["history"].append(
                    {
                        "ts": ts,
                        "gen_tok_s": state["gen_tok_s"],
                        "kv_cache_pct": state["kv_cache_pct"],
                        "done_count": state["done_count"],
                    }
                )
                last_history_key = hk
            continue

        m_sh = _SHARD_RE.search(body)
        if m_sh:
            state["gen_tok_s"] = float(m_sh.group(4))
            state["vram_gb"] = float(m_sh.group(5))
            state["done_count"] = int(m_sh.group(6))
            state["target_count"] = int(m_sh.group(7))
            if state["phase"] != "done":
                state["phase"] = "generating"
            continue

        if "DONE=1" in body or _COMPLETE_RE.search(body):
            state["phase"] = "done"
            if state["target_count"] > 0 and state["done_count"] == 0:
                state["done_count"] = state["target_count"]
            continue

        if body.startswith("ERROR:") or "RuntimeError:" in body:
            state["phase"] = "error"
            state["error_message"] = body[:240]

    state["history"] = state["history"][-60:]
    if not state["target_count"]:
        state["target_count"] = parse_chunks_target(state["chunks"], chunk_size=chunk_size, pool_total=pool_total)
    return state


def parse_colab_sessions_output(raw: str) -> list[dict[str, str]]:
    sessions: list[dict[str, str]] = []
    for line in ANSI_RE.sub("", raw or "").splitlines():
        m = _SESSION_LINE_RE.match(line.strip())
        if m:
            sessions.append(
                {
                    "name": m.group(1).strip(),
                    "endpoint": m.group(2).strip(),
                    "hardware": m.group(3).strip(),
                    "shape": m.group(4).strip(),
                    "variant": m.group(5).strip(),
                }
            )
    return sessions


def parse_colab_usage_output(raw: str) -> dict[str, Any]:
    out: dict[str, Any] = {"balance_cu": None, "usage_rate_hr": None, "active_assignments": None}
    for line in ANSI_RE.sub("", raw or "").splitlines():
        s = line.strip()
        m_bal = re.search(r"Current balance:\s*([\d.]+)", s)
        if m_bal:
            out["balance_cu"] = float(m_bal.group(1))
        m_rate = re.search(r"Usage rate:\s*([\d.]+)", s)
        if m_rate:
            out["usage_rate_hr"] = float(m_rate.group(1))
        m_act = re.search(r"Active assignments:\s*(\d+)", s)
        if m_act:
            out["active_assignments"] = int(m_act.group(1))
    return out


class DatagenMonitorState:
    """Thread-safe passive state aggregator for multi-domain Colab datagen."""

    def __init__(
        self,
        runs_root: Path,
        domains: list[str],
        poll_sec: float = 4.0,
        rclone_remote: str | None = None,
    ) -> None:
        self.runs_root = runs_root
        self.base_domains = [d for d in domains if d]
        self.poll_sec = max(1.5, float(poll_sec))
        raw_remote = (
            os.environ.get("QSA_DFLY2_RCLONE_REMOTE", "gdrive:your-archive")
            if rclone_remote is None
            else rclone_remote
        )
        self.rclone_remote = raw_remote.strip().rstrip("/")
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._sessions: list[dict[str, str]] = []
        self._usage: dict[str, Any] = {"balance_cu": None, "usage_rate_hr": None, "active_assignments": None}
        self._colab_checked_at: float = 0.0
        self._gdrive_files: dict[str, list[dict[str, Any]]] = {}
        self._gdrive_checked_at: dict[str, float] = {}
        self._peeks: dict[str, dict[str, Any]] = {}
        self._last_snapshot: dict[str, Any] = {}

    def start(self) -> None:
        self.refresh_once(force_colab=True, force_gdrive=False)
        t_local = threading.Thread(target=self._local_loop, name="datagen-local-poll", daemon=True)
        t_remote = threading.Thread(target=self._remote_loop, name="datagen-colab-poll", daemon=True)
        t_local.start()
        t_remote.start()

    def stop(self) -> None:
        self._stop_evt.set()

    def _effective_domains(self) -> list[str]:
        doms = list(self.base_domains)
        if "ja-supp" not in doms and (self.runs_root / "p6_datagen" / "ja-supp_w0").is_dir():
            doms.append("ja-supp")
        return doms

    def _local_loop(self) -> None:
        while not self._stop_evt.wait(self.poll_sec):
            try:
                self.refresh_once(force_colab=False, force_gdrive=False)
            except Exception:
                pass

    def _remote_loop(self) -> None:
        # Stagger remote checks on separate daemon thread so local log UI stays zero-latency
        while not self._stop_evt.wait(15.0):
            try:
                self._refresh_colab_cli()
                self._refresh_gdrive_lists()
                self.refresh_once(force_colab=False, force_gdrive=False)
            except Exception:
                pass

    def _refresh_colab_cli(self) -> None:
        env = _subproc_env()
        try:
            r1 = subprocess.run([_COLAB_BIN, "sessions"], capture_output=True, text=True, timeout=12, env=env)
            sessions = parse_colab_sessions_output(r1.stdout + "\n" + r1.stderr) if r1.returncode == 0 else None
        except Exception:
            sessions = None
        try:
            r2 = subprocess.run([_COLAB_BIN, "usage"], capture_output=True, text=True, timeout=12, env=env)
            usage = parse_colab_usage_output(r2.stdout + "\n" + r2.stderr) if r2.returncode == 0 else None
        except Exception:
            usage = None
        with self._lock:
            if sessions is not None:
                self._sessions = sessions
            if usage is not None and (usage.get("balance_cu") is not None or usage.get("active_assignments") is not None):
                self._usage = usage
            self._colab_checked_at = time.time()

    def _refresh_gdrive_lists(self) -> None:
        if not self.rclone_remote:
            return
        env = _subproc_env()
        now = time.time()
        for dom in self._effective_domains():
            if not VALID_DOMAIN_RE.match(dom):
                continue
            with self._lock:
                last_t = self._gdrive_checked_at.get(dom, 0.0)
            if now - last_t < 42.0:
                continue
            dest = f"{self.rclone_remote}/p6-{dom}-qwen38-27b/w0"
            try:
                r = subprocess.run(
                    [_RCLONE_BIN, "lsjson", "--timeout=10s", "--contimeout=10s", "--retries=1", "--files-only", dest],
                    capture_output=True,
                    text=True,
                    timeout=14,
                    env=env,
                )
                if r.returncode == 0:
                    rows = json.loads(r.stdout or "[]")
                    files = [
                        {"name": str(x.get("Name", "")), "size": int(x.get("Size", 0))}
                        for x in rows
                        if isinstance(x, dict) and x.get("Name")
                    ]
                else:
                    files = None
            except Exception:
                files = None
            with self._lock:
                if files is not None:
                    self._gdrive_files[dom] = sorted(files, key=lambda item: item["name"])
                self._gdrive_checked_at[dom] = time.time()

    def refresh_once(self, *, force_colab: bool = False, force_gdrive: bool = False) -> dict[str, Any]:
        if force_colab:
            self._refresh_colab_cli()
        if force_gdrive:
            self._refresh_gdrive_lists()

        doms = self._effective_domains()
        with self._lock:
            sessions = list(self._sessions)
            usage = dict(self._usage)
            colab_ts = self._colab_checked_at
            gdrive_map = {k: list(v) for k, v in self._gdrive_files.items()}
            peeks = {k: dict(v) for k, v in self._peeks.items()}

        session_by_name = {s.get("name", ""): s for s in sessions if s.get("name")}
        parsed_by_dom: dict[str, tuple[dict[str, Any], dict[str, Any], float, Path]] = {}
        for dom in doms:
            pool_rep_path = self.runs_root / "p6_prompt_pools" / dom / "pool_report.json"
            pool_report: dict[str, Any] = {}
            if pool_rep_path.is_file():
                try:
                    pool_report = json.loads(pool_rep_path.read_text(encoding="utf-8", errors="ignore"))
                except Exception:
                    pool_report = {}
            chunk_size = int(pool_report.get("chunk_size") or 500)
            pool_total = int(pool_report.get("total_prompts") or 0) or None

            launch_log_path = self.runs_root / "p6_datagen" / f"{dom}_w0" / "launch.log"
            log_text = ""
            log_mtime = 0.0
            if launch_log_path.is_file():
                try:
                    log_mtime = launch_log_path.stat().st_mtime
                    log_text = launch_log_path.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    log_text = ""

            parsed = parse_worker_log(log_text, chunk_size=chunk_size, pool_total=pool_total)
            parsed_by_dom[dom] = (parsed, pool_report, log_mtime, launch_log_path)

        # Pass 1: let actively-running workers claim their exact log session (prevents stale completed domain stealing a reused VM)
        claimed_sessions: dict[str, str] = {}
        for dom in doms:
            parsed = parsed_by_dom[dom][0]
            sname = parsed.get("session", "")
            if parsed.get("phase") not in ("idle", "done") and sname in session_by_name and sname not in claimed_sessions:
                claimed_sessions[sname] = dom

        workers: list[dict[str, Any]] = []
        total_gen_tok_s = 0.0
        total_done = 0
        total_target = 0

        for dom in doms:
            parsed, pool_report, log_mtime, launch_log_path = parsed_by_dom[dom]
            matched_sess = None
            sname = parsed.get("session", "")
            if sname in session_by_name and claimed_sessions.get(sname) == dom:
                matched_sess = session_by_name[sname]
            else:
                for sess in sessions:
                    cand = sess.get("name", "")
                    if cand.startswith(f"p6gen-{dom}-") and cand not in claimed_sessions:
                        matched_sess = sess
                        claimed_sessions[cand] = dom
                        break
            if matched_sess:
                parsed["live_session"] = matched_sess
                parsed["session"] = matched_sess["name"]
            else:
                parsed["live_session"] = None

            # Check local pilot_audit manifest if fetched
            manifest_path = self.runs_root / "p6_datagen" / "pilot_audit" / dom / "manifest_w0.json"
            local_manifest = None
            if manifest_path.is_file():
                try:
                    local_manifest = json.loads(manifest_path.read_text(encoding="utf-8", errors="ignore"))
                except Exception:
                    local_manifest = None

            if parsed.get("gen_tok_s") and parsed["phase"] in ("generating", "loading"):
                total_gen_tok_s += float(parsed["gen_tok_s"])
            total_done += int(parsed.get("done_count") or 0)
            total_target += int(parsed.get("target_count") or 0)

            workers.append(
                {
                    "domain": dom,
                    "worker_id": "w0",
                    "log_path": str(launch_log_path),
                    "log_mtime": log_mtime,
                    "pool_summary": {
                        "total_prompts": pool_report.get("total_prompts"),
                        "n_chunks": pool_report.get("n_chunks"),
                        "think_share": pool_report.get("think_share"),
                        "effort_counts": pool_report.get("effort_counts"),
                    }
                    if pool_report
                    else {},
                    "gdrive_files": gdrive_map.get(dom, []),
                    "local_manifest": local_manifest,
                    "peek": peeks.get(dom),
                    **parsed,
                }
            )

        snap = {
            "server_now": time.time(),
            "runs_root": str(self.runs_root),
            "colab": {
                "sessions": sessions,
                "checked_at": colab_ts,
                **usage,
            },
            "summary": {
                "domains": doms,
                "active_vms": len(sessions) if sessions else (usage.get("active_assignments") or 0),
                "combined_gen_tok_s": round(total_gen_tok_s, 1),
                "total_done": total_done,
                "total_target": total_target,
                "keep_alive": 1,
            },
            "workers": workers,
        }
        with self._lock:
            self._last_snapshot = snap
        return snap

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            if self._last_snapshot:
                return self._last_snapshot
        return self.refresh_once()

    def peek_domain(self, domain: str) -> tuple[int, dict[str, Any]]:
        """Explicit user-clicked 1-shot remote inspect of gen.log, manifest_w0.json & nvidia-smi."""
        if not VALID_DOMAIN_RE.match(domain) or domain not in self._effective_domains():
            return 400, {"error": f"Unknown domain {domain!r}"}

        # Refresh session list cleanly first and match the worker's assigned (possibly pinned/reused) VM
        snap = self.refresh_once(force_colab=True, force_gdrive=False)
        worker_entry = next((w for w in snap.get("workers", []) if w.get("domain") == domain), None)
        matched = worker_entry.get("live_session") if worker_entry else None
        if not matched and worker_entry and worker_entry.get("session"):
            sname = worker_entry["session"]
            with self._lock:
                matched = next((s for s in self._sessions if s.get("name") == sname), None)
        if not matched:
            with self._lock:
                matched = next((s for s in self._sessions if s.get("name", "").startswith(f"p6gen-{domain}-")), None)
        if not matched:
            return 409, {"error": f"No live Colab session active for domain {domain!r}"}
        sess_name = matched["name"]
        if not VALID_SESSION_RE.match(sess_name):
            return 400, {"error": f"Invalid session identifier {sess_name!r}"}

        code = f"""
import json, os, pathlib, subprocess
out_dir = pathlib.Path("/content/p6_{domain}_out/w0")
gen_log = out_dir / "gen.log"
manifest_p = out_dir / "manifest_w0.json"
tail = []
if gen_log.exists():
    tail = gen_log.read_text(encoding="utf-8", errors="ignore").splitlines()[-25:]
manifest = None
if manifest_p.exists():
    try:
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    except Exception:
        pass
shards = sorted(p.name for p in out_dir.glob("shard_*.jsonl")) if out_dir.exists() else []
nv = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw", "--format=csv,noheader"],
    capture_output=True, text=True,
).stdout.strip()
print(json.dumps({{"gpu": nv, "shards": shards, "manifest": manifest, "gen_log_tail": tail}}, ensure_ascii=False))
"""
        try:
            r = subprocess.run(
                [_COLAB_BIN, "exec", "--session", sess_name, "--timeout", "14", "-f", "/dev/stdin"],
                input=code,
                capture_output=True,
                text=True,
                timeout=20,
                env=_subproc_env(),
            )
        except Exception as exc:
            return 504, {"error": f"colab exec failed: {exc}"}

        if r.returncode != 0:
            return 502, {"error": (r.stderr or r.stdout or "colab exec non-zero").strip()[-400:]}

        payload = None
        for line in reversed(ANSI_RE.sub("", r.stdout).splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    payload = json.loads(s)
                    break
                except json.JSONDecodeError:
                    pass
        if payload is None:
            payload = {"raw_stdout": ANSI_RE.sub("", r.stdout).strip()[-1000:], "gpu": "", "gen_log_tail": []}

        payload["peeked_at"] = time.time()
        payload["session"] = sess_name
        with self._lock:
            self._peeks[domain] = payload
        self.refresh_once()
        return 200, {"ok": True, "domain": domain, **payload}


def render_html(token: str) -> str:
    return f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover" />
<meta name="theme-color" content="#09090b" />
<link rel="icon" type="image/svg+xml" href="/favicon.svg" />
<title>Phase 6 Datagen — 3-Pane Monitor</title>
<style>
  :root {{
    --bg: #09090b;
    --surface: #111113;
    --surface-2: #18181b;
    --border: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(255, 255, 255, 0.16);
    --text: #f4f4f5;
    --text-2: #a1a1aa;
    --muted: #71717a;
    --ok: #34d399;
    --sky: #38bdf8;
    --warn: #fbbf24;
    --err: #f87171;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; min-height: 100%;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Hiragino Sans", sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  header {{
    position: sticky; top: 0; z-index: 20;
    background: rgba(9, 9, 11, 0.88);
    backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
    border-bottom: 1px solid var(--border);
    padding: 12px 18px;
  }}
  .top-row {{
    max-width: 1520px; margin: 0 auto;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  }}
  .brand {{ display: flex; align-items: center; gap: 10px; }}
  .brand-title {{ font-size: 16px; font-weight: 600; letter-spacing: -0.02em; }}
  .badge {{
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--surface-2); color: var(--text-2);
    letter-spacing: 0.02em;
  }}
  .badge.keep {{ color: var(--ok); border-color: rgba(52,211,153,0.3); background: rgba(52,211,153,0.08); }}
  .badge.live {{ color: var(--sky); border-color: rgba(56,189,248,0.3); background: rgba(56,189,248,0.08); }}
  .dot {{ width: 7px; height: 7px; border-radius: 50%; background: currentColor; animation: pulse 2s ease-in-out infinite; }}
  @keyframes pulse {{ 0%, 100% {{ opacity: 1; }} 50% {{ opacity: 0.3; }} }}

  .global-kpis {{
    max-width: 1520px; margin: 10px auto 0;
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px;
  }}
  .gkpi {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 8px 12px;
  }}
  .gkpi-lbl {{ font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
  .gkpi-val {{ font-size: 16px; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; }}

  main {{
    max-width: 1520px; margin: 0 auto; padding: 14px 18px 28px;
  }}
  .grid-3 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
    gap: 14px;
    align-items: start;
  }}
  @media (max-width: 1080px) {{
    .grid-3 {{ grid-template-columns: 1fr; }}
    header {{ padding: 10px 14px; }}
    main {{ padding: 12px 14px 24px; }}
  }}
  .worker-card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
    padding: 15px; display: flex; flex-direction: column; gap: 11px;
    transition: border-color .2s ease;
  }}
  .worker-card.generating {{ border-color: rgba(52, 211, 153, 0.30); }}
  .worker-card.loading, .worker-card.setup {{ border-color: rgba(56, 189, 248, 0.28); }}
  .worker-card.acquiring {{ border-color: rgba(251, 191, 36, 0.25); }}
  .worker-card.error {{ border-color: rgba(248, 113, 113, 0.35); }}

  .w-head {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; }}
  .w-title-wrap {{ display: flex; align-items: center; gap: 8px; min-width: 0; }}
  .w-domain {{
    font-size: 17px; font-weight: 700; letter-spacing: -0.02em; text-transform: uppercase;
  }}
  .w-chunks {{ font-size: 11.5px; color: var(--text-2); font-family: ui-monospace, SFMono-Regular, monospace; }}
  .pill {{
    font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--surface-2); color: var(--text-2);
    white-space: nowrap;
  }}
  .pill.generating, .pill.done {{ color: var(--ok); border-color: rgba(52,211,153,0.35); background: rgba(52,211,153,0.1); }}
  .pill.loading, .pill.setup {{ color: var(--sky); border-color: rgba(56,189,248,0.35); background: rgba(56,189,248,0.1); }}
  .pill.acquiring {{ color: var(--warn); border-color: rgba(251,191,36,0.35); background: rgba(251,191,36,0.1); }}
  .pill.error {{ color: var(--err); border-color: rgba(248,113,113,0.35); background: rgba(248,113,113,0.1); }}

  .meta-line {{
    font-size: 11.5px; color: var(--text-2);
    display: flex; flex-wrap: wrap; gap: 6px; align-items: center;
    font-family: ui-monospace, SFMono-Regular, monospace;
  }}
  .tag {{
    padding: 2px 7px; border-radius: 6px; background: var(--surface-2); border: 1px solid var(--border);
    font-size: 11px; color: var(--text-2);
  }}
  .alert-box {{
    font-size: 11.5px; padding: 8px 10px; border-radius: 9px; line-height: 1.45;
    border: 1px solid rgba(251, 191, 36, 0.35); background: rgba(251, 191, 36, 0.08); color: #fde68a;
  }}
  .alert-box.err {{
    border-color: rgba(248, 113, 113, 0.35); background: rgba(248, 113, 113, 0.08); color: #fecaca;
  }}

  .prog-row {{ display: flex; justify-content: space-between; font-size: 11.5px; color: var(--text-2); margin-bottom: 5px; font-variant-numeric: tabular-nums; }}
  .prog-track {{ height: 7px; border-radius: 999px; background: var(--surface-2); overflow: hidden; border: 1px solid var(--border); }}
  .prog-fill {{ height: 100%; border-radius: 999px; background: var(--ok); transition: width .35s ease; }}
  .prog-fill.wait {{ background: var(--warn); }}
  .prog-fill.load {{ background: var(--sky); }}

  .kpi-4 {{
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 7px;
  }}
  .kpi {{
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 9px; padding: 8px 10px;
  }}
  .kpi-k {{ font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-v {{ font-size: 14px; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; }}

  .spark-box {{
    background: #0c0c0e; border: 1px solid var(--border); border-radius: 9px; padding: 8px 10px;
  }}
  .spark-head {{
    display: flex; justify-content: space-between; font-size: 10.5px; color: var(--muted); margin-bottom: 4px;
  }}
  .spark-svg {{ width: 100%; height: 48px; display: block; }}

  .sub-sec-title {{ font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 4px; }}
  pre.log-box {{
    margin: 0; padding: 9px 10px; border-radius: 9px; background: #09090b; border: 1px solid var(--border);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10.5px; line-height: 1.45;
    color: #d4d4d8; max-height: 180px; overflow-y: auto; white-space: pre-wrap; word-break: break-all;
  }}
  .actions {{ display: flex; gap: 8px; align-items: center; justify-content: space-between; flex-wrap: wrap; }}
  button.btn {{
    appearance: none; cursor: pointer;
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border-strong);
    border-radius: 8px; padding: 6px 11px; font-size: 11.5px; font-weight: 500;
    display: inline-flex; align-items: center; gap: 6px;
  }}
  button.btn:hover {{ background: #27272a; }}
  button.btn:disabled {{ opacity: 0.5; cursor: wait; }}
  .peek-panel {{
    background: #0c0c0e; border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 9px; padding: 8px 10px;
    font-size: 11px;
  }}
</style>
</head>
<body>
<header>
  <div class="top-row">
    <div class="brand">
      <svg width="20" height="20" viewBox="0 0 64 64" fill="none">
        <rect x="6" y="6" width="52" height="52" rx="12" stroke="#3f3f46" stroke-width="4" fill="#111113"/>
        <rect x="17" y="18" width="8" height="28" rx="3" fill="#34d399"/>
        <rect x="28" y="18" width="8" height="28" rx="3" fill="#fbbf24"/>
        <rect x="39" y="18" width="8" height="28" rx="3" fill="#38bdf8"/>
      </svg>
      <span class="brand-title">Phase 6 DFly-SFT — 3-Parallel Colab Datagen</span>
      <span class="badge keep">KEEP_ALIVE=1</span>
      <span class="badge live"><span class="dot"></span><span id="pollLabel">LIVE 3s</span></span>
    </div>
    <div style="display:flex;align-items:center;gap:8px;">
      <span id="updatedAt" style="font-size:11.5px;color:var(--muted);font-variant-numeric:tabular-nums;">--:--:--</span>
      <button class="btn" onclick="fetchState(true)">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M23 4v6h-6"/><path d="M1 20v-6h6"/><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"/></svg>
        更新
      </button>
    </div>
  </div>
  <div class="global-kpis" id="globalKpis"></div>
</header>
<main>
  <div class="grid-3" id="workersGrid"></div>
</main>
<script>
const TOKEN = {json.dumps(token)};
const PHASE_LABELS = {{
  idle: "IDLE",
  acquiring: "GPU確保中",
  setup: "セットアップ中",
  loading: "vLLM起動中",
  generating: "生成中",
  done: "完了 (VM保持)",
  error: "停止 / 要確認"
}};
const esc = (s) => String(s ?? "").replace(/[&<>\"']/g, (c) => ({{ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\\"":"&quot;", "'": "&#39;" }}[c]));
const fmtNum = (n) => (n === null || n === undefined || Number.isNaN(Number(n))) ? "—" : Number(n).toLocaleString("en-US");
const fmtDec = (n, d=1) => (n === null || n === undefined || Number.isNaN(Number(n))) ? "—" : Number(n).toFixed(d);
const fmtBytes = (b) => b >= 1048576 ? (b / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(b / 1024)) + " KB";

function buildSparkline(history) {{
  if (!history || history.length < 2) {{
    return `<svg class="spark-svg" viewBox="0 0 300 48"><line x1="0" y1="42" x2="300" y2="42" stroke="#27272a" stroke-dasharray="3 3"/></svg>`;
  }}
  const toks = history.map((h) => Number(h.gen_tok_s || 0));
  const kvs = history.map((h) => Number(h.kv_cache_pct || 0));
  const maxTok = Math.max(100, ...toks);
  const w = 300, h = 48, pad = 4;
  const pts = (arr, maxV) => arr.map((v, i) => {{
    const x = pad + (i / Math.max(1, arr.length - 1)) * (w - pad * 2);
    const y = (h - pad) - Math.min(1, Math.max(0, v / maxV)) * (h - pad * 2);
    return `${{x.toFixed(1)}},${{y.toFixed(1)}}`;
  }}).join(" ");
  return `<svg class="spark-svg" viewBox="0 0 300 48">
    <polyline fill="none" stroke="rgba(56,189,248,0.45)" stroke-width="1.3" points="${{pts(kvs, 100)}}"/>
    <polyline fill="none" stroke="#34d399" stroke-width="2" points="${{pts(toks, maxTok)}}"/>
  </svg>`;
}}

function renderState(data) {{
  const dt = new Date((data.server_now || Date.now()/1000) * 1000);
  document.getElementById("updatedAt").textContent = dt.toLocaleTimeString("ja-JP", {{ hour12: false }});
  const s = data.summary || {{}};
  const c = data.colab || {{}};
  const sessList = (c.sessions || []).map((x) => `${{x.name}} (${{x.hardware}})`).join(", ") || "なし";
  document.getElementById("globalKpis").innerHTML = `
    <div class="gkpi"><div class="gkpi-lbl">稼働中 G4 VM</div><div class="gkpi-val" style="color:var(--ok)">${{fmtNum(s.active_vms)}} 台 <span style="font-size:11px;color:var(--text-2);font-weight:400">${{esc((c.sessions||[]).map(x=>x.name.replace('p6gen-','').replace('-w0','')).join(' / ') || '待機')}}</span></div></div>
    <div class="gkpi"><div class="gkpi-lbl">合計生成スループット</div><div class="gkpi-val" style="color:var(--sky)">${{fmtNum(Math.round(s.combined_gen_tok_s || 0))}} tok/s</div></div>
    <div class="gkpi"><div class="gkpi-lbl">Colab CU 残高 / レート</div><div class="gkpi-val">${{fmtDec(c.balance_cu, 2)}} CU <span style="font-size:11px;color:var(--muted);font-weight:400">${{c.usage_rate_hr !== null ? fmtDec(c.usage_rate_hr, 2) + "/hr" : ""}}</span></div></div>
    <div class="gkpi"><div class="gkpi-lbl">全体進捗 (Chunk合計)</div><div class="gkpi-val">${{fmtNum(s.total_done)}} / ${{fmtNum(s.total_target)}}</div></div>
  `;

  const grid = document.getElementById("workersGrid");
  const scrollMap = {{}};
  grid.querySelectorAll("pre.log-box").forEach((el) => {{
    if (el.dataset.dom) scrollMap[el.dataset.dom] = el.scrollTop;
  }});

  grid.innerHTML = (data.workers || []).map((w) => {{
    const pct = w.target_count > 0 ? Math.min(100, Math.round((w.done_count / w.target_count) * 100)) : 0;
    const progClass = w.phase === "acquiring" ? "wait" : (w.phase === "setup" || w.phase === "loading" ? "load" : "");
    const alertHtml = w.error_message
      ? `<div class="alert-box err">${{esc(w.error_message)}}</div>`
      : (w.wait_detail ? `<div class="alert-box">Round ${{w.round}}: ${{esc(w.wait_detail)}}</div>` : "");
    const eff = (w.pool_summary && w.pool_summary.effort_counts) ? w.pool_summary.effort_counts : null;
    const poolTags = eff
      ? `<span class="tag">Pool ${{fmtNum(w.pool_summary.total_prompts)}}</span>`
        + `<span class="tag">Think ${{Math.round((w.pool_summary.think_share||0)*100)}}%</span>`
        + `<span class="tag">L:${{eff.low||0}} M:${{eff.medium||0}} X:${{eff.xhigh||0}} NT:${{eff.none||0}}</span>`
      : "";
    const gfiles = (w.gdrive_files && w.gdrive_files.length)
      ? w.gdrive_files.map((f) => `<span class="tag" style="color:var(--ok);border-color:rgba(52,211,153,0.3)">GDrive: ${{esc(f.name)}} (${{fmtBytes(f.size)}})</span>`).join(" ")
      : `<span class="tag">GDrive w0/: 未アップロード</span>`;
    const peekHtml = w.peek ? `
      <div class="peek-panel">
        <div style="display:flex;justify-content:space-between;color:var(--sky);margin-bottom:4px;">
          <span>VM Direct Peek (${{esc(w.peek.session || w.session)}})</span>
          <span>${{esc(w.peek.gpu || "")}}</span>
        </div>
        <pre class="log-box" style="max-height:110px;">${{esc((w.peek.gen_log_tail || []).join("\\n") || w.peek.raw_stdout || "(gen.log 待機中)")}}</pre>
      </div>` : "";
    const hasLive = Boolean(w.live_session);

    return `<section class="worker-card ${{esc(w.phase)}}">
      <div class="w-head">
        <div class="w-title-wrap">
          <span class="w-domain">${{esc(w.domain)}}</span>
          <span class="w-chunks">w0 · chunks ${{esc(w.chunks || "0-0")}}</span>
        </div>
        <span class="pill ${{esc(w.phase)}}">${{esc(PHASE_LABELS[w.phase] || w.phase)}}</span>
      </div>

      <div class="meta-line">
        ${{hasLive ? `<span class="tag" style="color:var(--ok);border-color:rgba(52,211,153,0.35)">VM: ${{esc(w.session)}}</span>` : `<span class="tag">VM: 未割当 (Round ${{w.round}})</span>`}}
        ${{w.gpu_info ? `<span class="tag">${{esc(w.gpu_info)}}</span>` : ""}}
        ${{w.setup_progress && w.phase === "setup" ? `<span class="tag">${{esc(w.setup_progress)}}</span>` : ""}}
      </div>

      ${{alertHtml}}

      <div>
        <div class="prog-row">
          <span>生成進捗: <strong>${{fmtNum(w.done_count)}} / ${{fmtNum(w.target_count)}}</strong> (${{pct}}%)</span>
          <span>${{w.gen_tokens_m !== null ? w.gen_tokens_m.toFixed(2) + "M gen tok" : (w.last_ts ? "最終: " + esc(w.last_ts.slice(11,19)) : "—")}}</span>
        </div>
        <div class="prog-track"><div class="prog-fill ${{progClass}}" style="width:${{w.phase === "acquiring" ? 100 : (w.phase === "setup" || w.phase === "loading" ? Math.max(8, pct) : pct)}}%"></div></div>
      </div>

      <div class="kpi-4">
        <div class="kpi"><div class="kpi-k">Gen Throughput</div><div class="kpi-v" style="color:var(--ok)">${{w.gen_tok_s !== null ? fmtDec(w.gen_tok_s, 0) + " tok/s" : "—"}}</div></div>
        <div class="kpi"><div class="kpi-k">KV Cache / Prefix</div><div class="kpi-v" style="color:var(--sky)">${{w.kv_cache_pct !== null ? fmtDec(w.kv_cache_pct, 1) + "%" : "—"}} <span style="font-size:11px;color:var(--muted)">${{w.prefix_hit_pct !== null ? "hit " + fmtDec(w.prefix_hit_pct, 0) + "%" : ""}}</span></div></div>
        <div class="kpi"><div class="kpi-k">Reqs Run / Wait</div><div class="kpi-v">${{w.running_reqs !== null ? w.running_reqs : "—"}} / ${{w.waiting_reqs !== null ? w.waiting_reqs : "—"}}</div></div>
        <div class="kpi"><div class="kpi-k">Prompt tok/s / Round</div><div class="kpi-v">${{w.prompt_tok_s !== null ? fmtDec(w.prompt_tok_s, 0) + " t/s" : "Round " + fmtNum(w.round)}}</div></div>
      </div>

      <div class="spark-box">
        <div class="spark-head"><span>Gen tok/s (緑) &amp; KV Cache % (水色)</span><span>${{(w.history||[]).length}} pts</span></div>
        ${{buildSparkline(w.history)}}
      </div>

      <div class="meta-line">${{poolTags}}</div>
      <div class="meta-line">${{gfiles}}</div>
      ${{peekHtml}}

      <div>
        <div class="actions" style="margin-bottom:5px;">
          <span class="sub-sec-title" style="margin:0;">launch.log (末尾35行)</span>
          <button class="btn" id="peek-${{esc(w.domain)}}" onclick="peekWorker('${{esc(w.domain)}}')" ${{hasLive ? "" : "disabled"}}>
            VM gen.log &amp; GPU 取得
          </button>
        </div>
        <pre class="log-box" data-dom="${{esc(w.domain)}}">${{esc(w.log_tail || "(ログ未生成)")}}</pre>
      </div>
    </section>`;
  }}).join("");

  grid.querySelectorAll("pre.log-box").forEach((el) => {{
    if (el.dataset.dom) {{
      if (scrollMap[el.dataset.dom] !== undefined) el.scrollTop = scrollMap[el.dataset.dom];
      else el.scrollTop = el.scrollHeight;
    }}
  }});
}}

async function fetchState(force = false) {{
  try {{
    const url = `/api/state?token=${{encodeURIComponent(TOKEN)}}${{force ? "&refresh=1" : ""}}`;
    const r = await fetch(url, {{ headers: {{ "X-Token": TOKEN }} }});
    if (!r.ok) return;
    const data = await r.json();
    renderState(data);
  }} catch (e) {{}}
}}

async function peekWorker(domain) {{
  const btn = document.getElementById(`peek-${{domain}}`);
  if (btn) {{ btn.disabled = true; btn.textContent = "取得中..."; }}
  try {{
    const r = await fetch(`/api/peek?domain=${{encodeURIComponent(domain)}}&token=${{encodeURIComponent(TOKEN)}}`, {{
      method: "POST",
      headers: {{ "X-Token": TOKEN }}
    }});
    await fetchState(false);
  }} finally {{
    if (btn) {{ btn.disabled = false; btn.textContent = "VM gen.log & GPU 取得"; }}
  }}
}}

fetchState(true);
setInterval(() => fetchState(false), 3000);
</script>
</body>
</html>"""


def main() -> None:
    p = argparse.ArgumentParser(description="Real-time 3-pane Phase 6 Colab Datagen Monitor WebUI")
    p.add_argument("--runs-root", type=Path, default=Path("./runs"))
    p.add_argument("--domains", type=str, default="code,math,en")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8791)
    p.add_argument("--poll-sec", type=float, default=4.0)
    p.add_argument(
        "--rclone-remote",
        type=str,
        default=os.environ.get("QSA_DFLY2_RCLONE_REMOTE", "gdrive:your-archive"),
    )
    p.add_argument("--token", type=str, default="")
    args = p.parse_args()

    token = args.token.strip() or os.environ.get("WEBUI_TOKEN", "").strip() or secrets.token_urlsafe(12)
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    monitor = DatagenMonitorState(
        args.runs_root,
        domains,
        poll_sec=args.poll_sec,
        rclone_remote=args.rclone_remote,
    )
    monitor.start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *a) -> None:
            return

        def _extract_token(self, qs: dict[str, list[str]]) -> str:
            q_tok = (qs.get("token") or [""])[0]
            if q_tok:
                return q_tok
            h_tok = self.headers.get("X-Token", "")
            if h_tok:
                return h_tok
            raw_cookie = self.headers.get("Cookie", "")
            if raw_cookie:
                c = SimpleCookie()
                try:
                    c.load(raw_cookie)
                except CookieError:
                    return ""
                if "qsa_datagen_tok" in c:
                    return c["qsa_datagen_tok"].value
            return ""

        def _check_token(self, qs: dict[str, list[str]]) -> bool:
            got = self._extract_token(qs)
            return bool(got) and secrets.compare_digest(got, token)

        def _send_bytes(self, code: int, ctype: str, body: bytes, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: Any) -> None:
            self._send_bytes(code, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def do_HEAD(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ("/favicon.svg", "/favicon.ico"):
                self.send_response(200)
                self.end_headers()
                return
            if not self._check_token(qs):
                self.send_response(401)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ("/favicon.svg", "/favicon.ico"):
                self._send_bytes(200, "image/svg+xml; charset=utf-8", FAVICON_SVG.encode("utf-8"))
                return
            if not self._check_token(qs):
                self._send_json(401, {"error": "Unauthorized"})
                return
            if parsed.path == "/api/state":
                if (qs.get("refresh") or ["0"])[0] == "1":
                    snap = monitor.refresh_once(force_colab=True, force_gdrive=True)
                else:
                    snap = monitor.snapshot()
                self._send_json(200, snap)
                return
            if parsed.path in ("/", "/index.html"):
                extra = {
                    "Set-Cookie": f"qsa_datagen_tok={token}; Path=/; HttpOnly; SameSite=Lax; Max-Age=2592000"
                }
                self._send_bytes(200, "text/html; charset=utf-8", render_html(token).encode("utf-8"), extra)
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if not self._check_token(qs):
                self._send_json(401, {"error": "Unauthorized"})
                return
            if parsed.path == "/api/peek":
                dom = ((qs.get("domain") or [""])[0]).strip()
                code, res = monitor.peek_domain(dom)
                self._send_json(code, res)
                return
            self._send_json(404, {"error": "Not found"})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[datagen-webui] listening on http://{args.host}:{args.port}/?token={token}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        monitor.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
