#!/usr/bin/env python3
"""Modal-native Obsidian PWA Learning-Curve & Training Monitor WebUI.

Reuses the visual design, token auth, PWA assets, and RFC 8291/8292 Web Push
pipeline of ``scripts/monitor_webui.py``, adapted natively for Modal Volumes
and Modal Apps/Containers:
- Warm persistent ``--_volume-worker`` subprocess running under Modal's Python
  environment (zero dependency conflicts with system ``PIL`` / ``cryptography``)
- Live ``modal app logs`` tail streamer for real-time stdout alongside Volume sync
- Interactive SVG learning curves with EMA smoothing, Overlay mode (Train +
  Sampling Val + Greedy Val + Step 0 baseline), diagnostics, and hover tooltips
- Modal-native controls: graceful STOP via ``modal container exec --no-pty``
  and force stop via ``modal app stop -y``
"""

from __future__ import annotations

import argparse
import atexit
import collections
import io
import json
import os
import posixpath
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

SCRIPT_DIR = Path(__file__).resolve().parent
IS_VOLUME_WORKER = "--_volume-worker" in sys.argv

if not IS_VOLUME_WORKER:
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import webpush  # noqa: E402

VALID_RUN_RE = re.compile(r"^[A-Za-z0-9._-]+$")
VALID_CONTAINER_RE = re.compile(r"^ta-[A-Za-z0-9]+$")
VALID_APP_RE = re.compile(r"^ap-[A-Za-z0-9]+$")
RUN_ID_LOG_PATTERNS = (
    re.compile(r"--run-id(?:\s+|=)([A-Za-z0-9._-]+)"),
    re.compile(r"\brun_id=([A-Za-z0-9._-]+)"),
    re.compile(r"--out-dir(?:\s+|=)/vol/(?:[A-Za-z0-9._-]+/)?([A-Za-z0-9._-]+)"),
)

DEFAULT_MODAL_STATE_DIR = Path.home() / ".cache" / "qsa-dfly2-modal-webui"
DEFAULT_MIRROR_DIR = DEFAULT_MODAL_STATE_DIR / "mirror"
DEFAULT_NOTIFIED_FILE = DEFAULT_MODAL_STATE_DIR / "notified_runs.json"

SW_JS = """self.addEventListener('install', () => { self.skipWaiting(); });
self.addEventListener('activate', (e) => { e.waitUntil(self.clients.claim()); });
self.addEventListener('push', (event) => {
  let data = { title: 'Modal WebUI', body: 'New training update', url: '/', tag: 'qsa-dfly2-modal' };
  if (event.data) {
    try { data = Object.assign(data, event.data.json()); } catch (e) { data.body = event.data.text(); }
  }
  event.waitUntil(
    self.registration.showNotification(data.title, {
      body: data.body,
      icon: '/icon-192.png',
      badge: '/icon-192.png',
      tag: data.tag || 'qsa-dfly2-modal',
      renotify: true,
      data: { url: data.url || '/' }
    })
  );
});
self.addEventListener('notificationclick', (event) => {
  event.notification.close();
  const targetUrl = (event.notification.data && event.notification.data.url) || '/';
  event.waitUntil(
    self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then((list) => {
      for (const client of list) {
        if ('focus' in client) return client.focus();
      }
      if (self.clients.openWindow) return self.clients.openWindow(targetUrl);
    })
  );
});
"""

FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect width="64" height="64" rx="14" fill="#09090b"/>
  <rect x="6" y="6" width="52" height="52" rx="10" fill="none" stroke="#27272a" stroke-width="2"/>
  <path d="M16 42 L25 22 L33 34 L40 24 L48 42" fill="none" stroke="#34d399" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="48" cy="22" r="3" fill="#38bdf8"/>
</svg>"""

_ICON_CACHE: dict[int, bytes] = {}


def make_icon_png(size: int) -> bytes:
    """Generate a minimalist monochrome app icon (obsidian + emerald curve)."""
    if size in _ICON_CACHE:
        return _ICON_CACHE[size]
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (size, size), (9, 9, 11, 255))
    draw = ImageDraw.Draw(img)
    pad = int(size * 0.16)
    lw = max(2, size // 42)
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=int(size * 0.20),
        outline=(63, 63, 70, 255),
        width=lw,
    )
    sw = max(4, size // 20)
    pts = [
        (size * 0.25, size * 0.64),
        (size * 0.39, size * 0.36),
        (size * 0.51, size * 0.52),
        (size * 0.62, size * 0.38),
        (size * 0.75, size * 0.64),
    ]
    draw.line(pts, fill=(52, 211, 153, 255), width=sw, joint="curve")
    r = max(3, size // 24)
    cx, cy = int(size * 0.72), int(size * 0.31)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(56, 189, 248, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    _ICON_CACHE[size] = buf.getvalue()
    return _ICON_CACHE[size]


def is_valid_run_id(run_id: str) -> bool:
    """Validate run_id against safe path-segment characters."""
    return bool(run_id) and run_id not in (".", "..") and bool(VALID_RUN_RE.match(run_id))


def is_valid_container_id(container_id: str) -> bool:
    """Validate Modal container ID (ta-...)."""
    return bool(container_id) and bool(VALID_CONTAINER_RE.match(container_id))


def is_valid_app_id(app_id: str) -> bool:
    """Validate Modal app ID (ap-...)."""
    return bool(app_id) and bool(VALID_APP_RE.match(app_id))


def build_vol_stop_path(runs_prefix: str, run_id: str) -> str:
    """Return the container-side /vol/.../STOP path after validating run_id."""
    if not is_valid_run_id(run_id):
        raise ValueError(f"Invalid run_id: {run_id!r}")
    clean_prefix = "/".join(seg for seg in runs_prefix.strip("/").split("/") if seg and seg not in (".", ".."))
    if clean_prefix:
        return posixpath.join("/vol", clean_prefix, run_id, "STOP")
    return posixpath.join("/vol", run_id, "STOP")


def find_modal_bin(explicit: str = "") -> str | None:
    """Locate the modal CLI binary without guessing hardcoded paths blindly."""
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    which_bin = shutil.which("modal")
    if which_bin:
        candidates.append(which_bin)
    local_bin = Path.home() / ".local" / "bin" / "modal"
    if local_bin.exists():
        candidates.append(str(local_bin))
    for cand in candidates:
        p = Path(cand)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def find_modal_python(modal_bin: str | None) -> str:
    """Discover the Python interpreter that has `modal` installed."""
    if modal_bin:
        try:
            with Path(modal_bin).open("r", encoding="utf-8", errors="ignore") as f:
                first_line = f.readline().strip()
            if first_line.startswith("#!"):
                parts = first_line[2:].strip().split()
                if parts:
                    interp = parts[1] if (Path(parts[0]).name == "env" and len(parts) > 1) else parts[0]
                    ip = Path(interp)
                    if ip.is_file() and os.access(ip, os.X_OK):
                        return str(ip)
        except OSError:
            pass
    uv_py = Path.home() / ".local" / "share" / "uv" / "tools" / "modal" / "bin" / "python3"
    if uv_py.is_file() and os.access(uv_py, os.X_OK):
        return str(uv_py)
    return sys.executable


def parse_modal_apps_and_containers(
    apps_json_text: str,
    containers_json_text: str,
    app_name: str,
) -> dict[str, str]:
    """Parse `modal app list --json` and `modal container list --json` output."""
    info = {
        "app_name": app_name,
        "active_app_id": "",
        "active_app_state": "",
        "active_app_tasks": "",
        "active_app_created_at": "",
        "active_app_url": "",
        "active_container_id": "",
        "active_container_start_time": "",
    }
    try:
        apps = json.loads(apps_json_text or "[]")
        if not isinstance(apps, list):
            apps = []
    except json.JSONDecodeError:
        apps = []

    try:
        containers = json.loads(containers_json_text or "[]")
        if not isinstance(containers, list):
            containers = []
    except json.JSONDecodeError:
        containers = []

    active_apps = []
    for app in apps:
        if not isinstance(app, dict):
            continue
        desc = str(app.get("description") or app.get("name") or "")
        state = str(app.get("state") or "")
        stopped_at = app.get("stopped_at")
        if app_name and desc != app_name:
            continue
        if stopped_at is not None and str(stopped_at).strip() != "":
            continue
        if "stopped" in state.lower():
            continue
        active_apps.append(app)

    active_apps.sort(key=lambda a: str(a.get("created_at") or ""), reverse=True)
    if active_apps:
        chosen = active_apps[0]
        app_id = str(chosen.get("app_id") or "")
        info["active_app_id"] = app_id
        info["active_app_state"] = str(chosen.get("state") or "")
        info["active_app_tasks"] = str(chosen.get("tasks") or "")
        info["active_app_created_at"] = str(chosen.get("created_at") or "")
        if is_valid_app_id(app_id):
            info["active_app_url"] = f"https://modal.com/id/{app_id}"

    matched_containers = []
    for c in containers:
        if not isinstance(c, dict):
            continue
        c_app_id = str(c.get("app_id") or "")
        c_app_name = str(c.get("app_name") or "")
        if info["active_app_id"]:
            if c_app_id == info["active_app_id"]:
                matched_containers.append(c)
        elif app_name and c_app_name == app_name:
            matched_containers.append(c)

    matched_containers.sort(key=lambda c: str(c.get("start_time") or ""), reverse=True)
    if matched_containers:
        c0 = matched_containers[0]
        info["active_container_id"] = str(c0.get("container_id") or "")
        info["active_container_start_time"] = str(c0.get("start_time") or "")
        if not info["active_app_id"]:
            fallback_app_id = str(c0.get("app_id") or "")
            if is_valid_app_id(fallback_app_id):
                info["active_app_id"] = fallback_app_id
                info["active_app_url"] = f"https://modal.com/id/{fallback_app_id}"
    return info


def extract_run_id_from_log(line: str) -> str | None:
    """Extract a valid run_id from a Modal training log line if present."""
    for pat in RUN_ID_LOG_PATTERNS:
        m = pat.search(line)
        if m:
            cand = m.group(1).strip()
            if is_valid_run_id(cand):
                return cand
    return None


def run_volume_worker(volume_name: str, runs_prefix: str) -> None:
    """Long-lived JSON-lines worker running inside Modal's Python environment."""
    import modal

    vol = modal.Volume.from_name(volume_name)
    clean_prefix = runs_prefix.strip("/")

    def _is_dir(entry: Any) -> bool:
        etype = getattr(entry, "type", None)
        if etype == 2 or getattr(etype, "value", None) == 2:
            return True
        return "DIRECTORY" in str(etype).upper()

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req.get("op")
            if op == "info":
                vol.hydrate()
                resp = {
                    "ok": True,
                    "volume_id": str(vol.object_id),
                    "dashboard_url": str(vol.get_dashboard_url()),
                }
            elif op == "list_runs":
                target = clean_prefix or "/"
                try:
                    entries = vol.listdir(target, recursive=False)
                except Exception as e:
                    if "not found" in str(e).lower() or "no such" in str(e).lower():
                        entries = []
                    else:
                        raise
                runs = []
                for e in entries:
                    if not _is_dir(e):
                        continue
                    rid = posixpath.basename(str(e.path).rstrip("/"))
                    if not is_valid_run_id(rid):
                        continue
                    runs.append({"run_id": rid, "mtime": int(getattr(e, "mtime", 0) or 0)})
                runs.sort(key=lambda x: (x["mtime"], x["run_id"]), reverse=True)
                resp = {"ok": True, "runs": runs}
            elif op == "fetch_run":
                run_id = str(req.get("run_id") or "")
                if not is_valid_run_id(run_id):
                    raise ValueError(f"Invalid run_id: {run_id!r}")
                dest = Path(str(req["dest_dir"]))
                dest.mkdir(parents=True, exist_ok=True)
                files = [str(x) for x in (req.get("files") or [])]
                known_sig = dict(req.get("known_sig") or {})
                remote_dir = posixpath.join(clean_prefix, run_id) if clean_prefix else run_id
                try:
                    entries = vol.listdir(remote_dir, recursive=False)
                except Exception as e:
                    if "not found" in str(e).lower() or "no such" in str(e).lower():
                        entries = []
                    else:
                        raise
                by_name = {posixpath.basename(str(e.path).rstrip("/")): e for e in entries}
                has_stop = "STOP" in by_name
                new_sig: dict[str, list[int]] = {}
                updated_files: list[str] = []
                for fname in files:
                    entry = by_name.get(fname)
                    if entry is None or _is_dir(entry):
                        continue
                    sig = [int(getattr(entry, "size", 0) or 0), int(getattr(entry, "mtime", 0) or 0)]
                    local_file = dest / fname
                    if known_sig.get(fname) == sig and local_file.exists():
                        new_sig[fname] = sig
                        continue
                    data = b"".join(vol.read_file(entry.path))
                    tmp_file = dest / f".{fname}.tmp"
                    tmp_file.write_bytes(data)
                    os.replace(tmp_file, local_file)
                    new_sig[fname] = sig
                    updated_files.append(fname)
                resp = {
                    "ok": True,
                    "run_id": run_id,
                    "sig": new_sig,
                    "updated_files": updated_files,
                    "has_stop": has_stop,
                }
            else:
                resp = {"ok": False, "error": f"Unknown op: {op!r}"}
        except Exception as exc:
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


class ModalVolumeClient:
    """Thread-safe bridge to the persistent Modal Volume worker + CLI metadata."""

    DEFAULT_FILES = ["run_meta.json", "metrics.jsonl", "train.log", "manifest.json"]

    def __init__(
        self,
        volume_name: str,
        runs_prefix: str,
        app_name: str,
        cache_dir: Path,
        modal_bin: str | None,
        modal_python: str,
        gpu_usd_per_hr: float = 3.48,
    ) -> None:
        self.volume_name = volume_name
        self.runs_prefix = runs_prefix.strip("/")
        self.app_name = app_name
        self.cache_dir = cache_dir
        self.volume_cache_dir = cache_dir / volume_name
        self.volume_cache_dir.mkdir(parents=True, exist_ok=True)
        self.modal_bin = modal_bin
        self.modal_python = modal_python
        self.gpu_usd_per_hr = gpu_usd_per_hr

        self._rpc_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._worker: subprocess.Popen[str] | None = None
        self._worker_fail_until = 0.0

        self._volume_id = ""
        self._volume_dashboard_url = ""
        self._volume_runs: list[dict[str, Any]] = []
        self._run_sigs: dict[str, dict[str, list[int]]] = {}
        self._remote_stops: dict[str, bool] = {}
        self._last_sync_ts = 0.0
        self._sync_error = ""
        self._modal_meta: dict[str, str] = {
            "app_name": app_name,
            "active_app_id": "",
            "active_app_state": "",
            "active_app_tasks": "",
            "active_app_created_at": "",
            "active_app_url": "",
            "active_container_id": "",
            "active_container_start_time": "",
        }
        self._selected_hint = ""
        self._live_run_id = ""

    def run_dir(self, run_id: str) -> Path:
        if not is_valid_run_id(run_id):
            raise ValueError(f"Invalid run_id: {run_id!r}")
        return self.volume_cache_dir / run_id

    def set_selected_hint(self, run_id: str) -> None:
        if is_valid_run_id(run_id):
            with self._state_lock:
                self._selected_hint = run_id

    def set_live_run_id(self, run_id: str) -> None:
        if is_valid_run_id(run_id):
            with self._state_lock:
                self._live_run_id = run_id

    def _spawn_worker_locked(self) -> subprocess.Popen[str]:
        if self._worker is not None and self._worker.poll() is None:
            return self._worker
        cmd = [
            self.modal_python,
            str(Path(__file__).resolve()),
            "--_volume-worker",
            "--volume",
            self.volume_name,
            "--runs-prefix",
            self.runs_prefix,
        ]
        self._worker = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        return self._worker

    def close(self) -> None:
        with self._rpc_lock:
            proc = self._worker
            self._worker = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _call_worker(self, payload: dict[str, Any], timeout_sec: float = 25.0) -> dict[str, Any]:
        with self._rpc_lock:
            if time.time() < self._worker_fail_until:
                raise RuntimeError("Modal worker cooling down after previous failure")
            for attempt in range(2):
                proc = self._spawn_worker_locked()
                assert proc.stdin is not None and proc.stdout is not None
                result_box: dict[str, Any] = {}
                err_box: list[str] = []

                def _io() -> None:
                    try:
                        proc.stdin.write(json.dumps(payload) + "\n")
                        proc.stdin.flush()
                        line = proc.stdout.readline()
                        if not line:
                            err_box.append("EOF from Modal volume worker")
                            return
                        result_box.update(json.loads(line))
                    except Exception as e:
                        err_box.append(str(e))

                t = threading.Thread(target=_io, daemon=True)
                t.start()
                t.join(timeout=timeout_sec)
                if t.is_alive() or err_box:
                    if proc.poll() is None:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                    self._worker = None
                    if attempt == 0:
                        continue
                    self._worker_fail_until = time.time() + 3.0
                    reason = err_box[0] if err_box else f"Modal worker timeout ({timeout_sec:.0f}s)"
                    raise RuntimeError(reason)
                return result_box
            raise RuntimeError("Modal worker failed")

    def refresh_volume_info(self) -> None:
        with self._state_lock:
            if self._volume_id:
                return
        res = self._call_worker({"op": "info"}, timeout_sec=25.0)
        if res.get("ok"):
            with self._state_lock:
                self._volume_id = str(res.get("volume_id") or "")
                self._volume_dashboard_url = str(res.get("dashboard_url") or "")

    def refresh_runs(self) -> list[str]:
        res = self._call_worker({"op": "list_runs"}, timeout_sec=25.0)
        if not res.get("ok"):
            raise RuntimeError(str(res.get("error") or "list_runs failed"))
        runs = list(res.get("runs") or [])
        with self._state_lock:
            self._volume_runs = runs
            self._sync_error = ""
        return [r["run_id"] for r in runs]

    def fetch_run(self, run_id: str, files: list[str] | None = None) -> dict[str, Any]:
        if not is_valid_run_id(run_id):
            raise ValueError(f"Invalid run_id: {run_id!r}")
        dest_dir = self.run_dir(run_id)
        with self._state_lock:
            known_sig = dict(self._run_sigs.get(run_id) or {})
        res = self._call_worker(
            {
                "op": "fetch_run",
                "run_id": run_id,
                "dest_dir": str(dest_dir),
                "files": files or self.DEFAULT_FILES,
                "known_sig": known_sig,
            },
            timeout_sec=30.0,
        )
        if not res.get("ok"):
            raise RuntimeError(str(res.get("error") or f"fetch_run({run_id}) failed"))
        with self._state_lock:
            self._run_sigs[run_id] = dict(res.get("sig") or {})
            self._remote_stops[run_id] = bool(res.get("has_stop", False))
            self._last_sync_ts = time.time()
            self._sync_error = ""
        return res

    def ensure_run_synced(self, run_id: str) -> None:
        if not is_valid_run_id(run_id):
            return
        rdir = self.run_dir(run_id)
        if (rdir / "metrics.jsonl").exists() or (rdir / "run_meta.json").exists():
            return
        try:
            self.fetch_run(run_id)
        except Exception as e:
            with self._state_lock:
                self._sync_error = str(e)

    def refresh_modal_cli_metadata(self) -> None:
        if not self.modal_bin:
            return
        results = {"apps": "[]", "containers": "[]"}

        def _run_cli(key: str, subcmd: list[str]) -> None:
            try:
                results[key] = subprocess.check_output(
                    [self.modal_bin, *subcmd],  # type: ignore[list-item]
                    stderr=subprocess.STDOUT,
                    timeout=12,
                ).decode("utf-8", errors="ignore")
            except Exception:
                pass

        t1 = threading.Thread(target=_run_cli, args=("apps", ["app", "list", "--json"]), daemon=True)
        t2 = threading.Thread(target=_run_cli, args=("containers", ["container", "list", "--json"]), daemon=True)
        t1.start()
        t2.start()
        t1.join(timeout=13)
        t2.join(timeout=13)
        parsed = parse_modal_apps_and_containers(results["apps"], results["containers"], self.app_name)
        with self._state_lock:
            self._modal_meta = parsed

    def get_active_run_id(self) -> str:
        with self._state_lock:
            has_active_app = bool(self._modal_meta.get("active_app_id"))
            live_id = self._live_run_id
            vol_runs = [r["run_id"] for r in self._volume_runs]
        if has_active_app and live_id and live_id in vol_runs:
            return live_id
        if vol_runs:
            return vol_runs[0]
        return live_id

    def get_known_runs(self, extra_run: str = "") -> list[str]:
        with self._state_lock:
            vol_ids = [r["run_id"] for r in self._volume_runs]
            active_app = bool(self._modal_meta.get("active_app_id"))
            live_id = self._live_run_id
        ordered: list[str] = []
        seen: set[str] = set()

        def _add(rid: str) -> None:
            if rid and is_valid_run_id(rid) and rid not in seen:
                seen.add(rid)
                ordered.append(rid)

        if active_app and live_id:
            _add(live_id)
        if extra_run:
            _add(extra_run)
        for rid in vol_ids:
            _add(rid)
        if self.volume_cache_dir.exists():
            local_dirs = sorted(
                (d for d in self.volume_cache_dir.iterdir() if d.is_dir()),
                key=lambda d: d.stat().st_mtime,
                reverse=True,
            )
            for d in local_dirs:
                if (d / "metrics.jsonl").exists() or (d / "run_meta.json").exists() or (d / "train.log").exists():
                    _add(d.name)
        return ordered

    def get_modal_info(self) -> dict[str, Any]:
        with self._state_lock:
            info = dict(self._modal_meta)
            info.update(
                {
                    "volume_name": self.volume_name,
                    "volume_id": self._volume_id,
                    "volume_dashboard_url": self._volume_dashboard_url,
                    "active_run_id": self._live_run_id or (self._volume_runs[0]["run_id"] if self._volume_runs else ""),
                    "gpu_usd_per_hr": self.gpu_usd_per_hr,
                    "last_sync_ts": self._last_sync_ts,
                    "sync_error": self._sync_error,
                }
            )
            return info

    def is_remote_stop_set(self, run_id: str) -> bool:
        with self._state_lock:
            return bool(self._remote_stops.get(run_id, False))

    def set_remote_stop_flag(self, run_id: str, val: bool) -> None:
        with self._state_lock:
            self._remote_stops[run_id] = bool(val)

    def sync_once(self, target_run: str = "", include_meta: bool = True) -> None:
        cli_thread: threading.Thread | None = None
        try:
            if include_meta:
                cli_thread = threading.Thread(target=self.refresh_modal_cli_metadata, daemon=True)
                cli_thread.start()
                self.refresh_runs()
            runs_to_sync: list[str] = []
            active_run = self.get_active_run_id()
            if active_run:
                runs_to_sync.append(active_run)
            with self._state_lock:
                hint = self._selected_hint
            for cand in (target_run, hint):
                if cand and is_valid_run_id(cand) and cand not in runs_to_sync:
                    runs_to_sync.append(cand)
            for rid in runs_to_sync:
                self.fetch_run(rid)
            if include_meta:
                self.refresh_volume_info()
        except Exception as exc:
            with self._state_lock:
                self._sync_error = str(exc)
        finally:
            if cli_thread is not None:
                cli_thread.join(timeout=14)

    def start_poller(self, initial_run: str, poll_sec: float, meta_poll_sec: float) -> None:
        def _loop() -> None:
            last_meta = time.time()
            while True:
                time.sleep(max(1.0, poll_sec))
                now = time.time()
                do_meta = (now - last_meta) >= max(5.0, meta_poll_sec)
                if do_meta:
                    last_meta = now
                self.sync_once(target_run=initial_run, include_meta=do_meta)

        threading.Thread(target=_loop, daemon=True).start()


class ModalLogStreamer:
    """Streams live `modal app logs <app_id>` while a Modal app is active."""

    def __init__(self, modal_bin: str | None, client: ModalVolumeClient) -> None:
        self.modal_bin = modal_bin
        self.client = client
        self._lock = threading.Lock()
        self._lines: collections.deque[str] = collections.deque(maxlen=400)
        self._streaming_app_id = ""
        self._detected_run_id = ""
        self._proc: subprocess.Popen[str] | None = None
        self._stop_event = threading.Event()

    def start(self) -> None:
        if not self.modal_bin:
            return
        threading.Thread(target=self._watch_loop, daemon=True).start()

    def close(self) -> None:
        self._stop_event.set()
        self._kill_proc()

    def _kill_proc(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _spawn_reader(self, app_id: str) -> None:
        assert self.modal_bin is not None
        with self._lock:
            if app_id != self._streaming_app_id:
                self._lines.clear()
                self._detected_run_id = ""
            self._streaming_app_id = app_id
        try:
            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            proc = subprocess.Popen(
                [self.modal_bin, "app", "logs", "-f", app_id],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
        except Exception:
            return
        with self._lock:
            self._proc = proc

        def _read() -> None:
            assert proc.stdout is not None
            try:
                while True:
                    raw = proc.stdout.readline()
                    if not raw:
                        break
                    ln = raw.rstrip("\r\n")
                    rid = extract_run_id_from_log(ln)
                    with self._lock:
                        self._lines.append(ln)
                        if rid and not self._detected_run_id:
                            self._detected_run_id = rid
                    if rid:
                        self.client.set_live_run_id(rid)
            except Exception:
                pass

        threading.Thread(target=_read, daemon=True).start()

    def _watch_loop(self) -> None:
        while not self._stop_event.is_set():
            info = self.client.get_modal_info()
            target_app = str(info.get("active_app_id") or "")
            with self._lock:
                cur_app = self._streaming_app_id
                cur_proc = self._proc
            if not target_app:
                if cur_proc is not None:
                    self._kill_proc()
                    with self._lock:
                        self._streaming_app_id = ""
            elif target_app != cur_app or (cur_proc is None or cur_proc.poll() is not None):
                self._kill_proc()
                self._spawn_reader(target_app)
            self._stop_event.wait(1.5)

    def get_tail(self, max_lines: int = 160) -> tuple[str, str, str]:
        """Return (log_tail, app_id, detected_run_id)."""
        with self._lock:
            tail = "\n".join(list(self._lines)[-max_lines:])
            return tail, self._streaming_app_id, self._detected_run_id


def execute_control_action(
    action: str,
    run_id: str,
    runs_prefix: str,
    modal_info: dict[str, Any],
    modal_bin: str | None,
    local_run_dir: Path | None,
    subprocess_run: Any = subprocess.run,
) -> tuple[int, dict[str, Any]]:
    """Execute Modal-native stop/clear actions safely without shell interpolation."""
    if action not in ("graceful_stop", "clear_stop", "force_stop"):
        return 400, {"ok": False, "message": f"不明なアクション: {action}"}
    if not modal_bin:
        return 500, {"ok": False, "message": "modal CLI が見つかりません"}

    container_id = str(modal_info.get("active_container_id") or "")
    app_id = str(modal_info.get("active_app_id") or "")

    if action in ("graceful_stop", "clear_stop"):
        if not is_valid_run_id(run_id):
            return 400, {"ok": False, "message": f"不正な run_id です: {run_id!r}"}
        if not is_valid_container_id(container_id):
            return 409, {"ok": False, "message": "稼働中の Modal コンテナが見つかりません"}
        stop_path = build_vol_stop_path(runs_prefix, run_id)
        remote_cmd = (
            [modal_bin, "container", "exec", "--no-pty", container_id, "touch", stop_path]
            if action == "graceful_stop"
            else [modal_bin, "container", "exec", "--no-pty", container_id, "rm", "-f", stop_path]
        )
        try:
            proc = subprocess_run(remote_cmd, capture_output=True, text=True, timeout=20)
        except Exception as exc:
            return 502, {"ok": False, "message": f"Modal container exec 失敗: {exc}"}
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
            return 502, {"ok": False, "message": f"Modal container exec エラー: {err}"}
        if local_run_dir is not None:
            local_run_dir.mkdir(parents=True, exist_ok=True)
            sf = local_run_dir / "STOP"
            if action == "graceful_stop":
                sf.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), encoding="utf-8")
            elif sf.exists():
                sf.unlink()
        verb = "作成" if action == "graceful_stop" else "解除"
        return 200, {"ok": True, "message": f"Modal コンテナ ({container_id}) 上で STOP フラグを{verb}しました ({stop_path})"}

    if not is_valid_app_id(app_id):
        return 409, {"ok": False, "message": "稼働中の Modal App が見つかりません"}
    try:
        proc = subprocess_run([modal_bin, "app", "stop", "-y", app_id], capture_output=True, text=True, timeout=20)
    except Exception as exc:
        return 502, {"ok": False, "message": f"Modal app stop 失敗: {exc}"}
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
        return 502, {"ok": False, "message": f"Modal app stop エラー: {err}"}
    return 200, {"ok": True, "message": f"Modal App {app_id} に停止コマンドを送信しました"}


def load_run_state(
    run_id: str,
    rdir: Path | None,
    modal_info: dict[str, Any],
    live_tail: str = "",
    live_app_id: str = "",
    live_run_id: str = "",
    remote_stop_flag: bool = False,
) -> dict[str, Any]:
    """Read local mirrored run files and assemble the `/api/state` run payload."""
    meta: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    log_tail = ""
    log_source = "volume"
    stop_req = bool(remote_stop_flag)

    if rdir is not None and rdir.exists():
        mp = rdir / "run_meta.json"
        if mp.exists():
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                pass
        if "total_steps" in meta and "steps" not in meta:
            meta["steps"] = meta["total_steps"]

        man_p = rdir / "manifest.json"
        if man_p.exists():
            try:
                manifest = json.loads(man_p.read_text(encoding="utf-8"))
            except Exception:
                pass

        jp = rdir / "metrics.jsonl"
        if jp.exists():
            for line in jp.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

        lp = rdir / "train.log"
        if lp.exists() and lp.stat().st_size > 0:
            lines = lp.read_text(encoding="utf-8", errors="ignore").splitlines()
            log_tail = "\n".join(lines[-160:])

        if (rdir / "STOP").exists():
            stop_req = True

    active_run = str(modal_info.get("active_run_id") or "")
    is_active_run = bool(modal_info.get("active_app_id")) and (
        run_id == active_run or (live_run_id and run_id == live_run_id)
    )
    if is_active_run and live_tail:
        log_tail = live_tail
        log_source = "modal_live"

    phase_override = ""
    if not rows and "Starting stratified online training" in log_tail:
        phase_override = "コンパイル中"
    elif not rows and is_active_run:
        phase_override = "起動準備中"

    return {
        "meta": meta,
        "manifest": manifest,
        "rows": rows,
        "log_tail": log_tail,
        "log_source": log_source,
        "stop_requested": stop_req,
        "phase_override": phase_override,
    }


def _load_notified(path: Path = DEFAULT_NOTIFIED_FILE) -> dict[str, Any]:
    if path.exists():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            return {
                "best_step": dict(d.get("best_step", {})),
                "err_sigs": set(d.get("err_sigs", [])),
                "compile_runs": set(d.get("compile_runs", [])),
                "first_step_runs": set(d.get("first_step_runs", [])),
                "done_runs": set(d.get("done_runs", [])),
                "seeded_runs": set(d.get("seeded_runs", [])),
            }
        except Exception:
            pass
    return {
        "best_step": {},
        "err_sigs": set(),
        "compile_runs": set(),
        "first_step_runs": set(),
        "done_runs": set(),
        "seeded_runs": set(),
    }


def _save_notified(st: dict[str, Any], path: Path = DEFAULT_NOTIFIED_FILE) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "best_step": st["best_step"],
                    "err_sigs": sorted(st["err_sigs"]),
                    "compile_runs": sorted(st["compile_runs"]),
                    "first_step_runs": sorted(st["first_step_runs"]),
                    "done_runs": sorted(st["done_runs"]),
                    "seeded_runs": sorted(st["seeded_runs"]),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        pass


_NOTIFIED_STATE: dict[str, Any] = _load_notified() if not IS_VOLUME_WORKER else {}


def check_and_notify_events(
    run_name: str,
    active_run_id: str,
    rows: list[dict[str, Any]],
    log_tail: str,
    token: str,
) -> None:
    """Emit Web Push notifications only for live transitions on the active run."""
    if not run_name or run_name != active_run_id:
        return
    try:
        changed = False
        first_seen = run_name not in _NOTIFIED_STATE["seeded_runs"]
        if first_seen:
            _NOTIFIED_STATE["seeded_runs"].add(run_name)
            changed = True

        if "Starting stratified online training" in log_tail and not rows:
            if run_name not in _NOTIFIED_STATE["compile_runs"]:
                _NOTIFIED_STATE["compile_runs"].add(run_name)
                changed = True
                webpush.broadcast_push(
                    title=f"{run_name}: コンパイル開始（初回）",
                    body="torch.compile(drafter) の初回カーネル生成を開始しました。",
                    event="compile_start",
                    url=f"/?token={token}",
                )

        trains = [r for r in rows if r.get("phase") == "train" and int(r.get("step", 0) or 0) >= 1]
        if trains and run_name not in _NOTIFIED_STATE["first_step_runs"]:
            _NOTIFIED_STATE["first_step_runs"].add(run_name)
            changed = True
            if int(trains[-1].get("step", 0) or 0) <= 5:
                r0 = trains[0]
                webpush.broadcast_push(
                    title=f"{run_name}: 学習開始（Step {r0.get('step')} 到達）",
                    body=f"初回コンパイル完了！loss={r0.get('loss', 0):.3f} tau={r0.get('mean_tau', 0):.3f}",
                    event="first_step",
                    url=f"/?token={token}",
                )

        evals = [r for r in rows if r.get("phase") == "eval" and int(r.get("step", 0) or 0) > 0]
        if evals:
            ev = evals[-1]
            st = int(ev.get("step", 0) or 0)
            prev_st = int(_NOTIFIED_STATE["best_step"].get(run_name, -1))
            if st > prev_st:
                _NOTIFIED_STATE["best_step"][run_name] = st
                changed = True
                if prev_st >= 0 and not first_seen:
                    is_sampling = ev.get("select_metric") == "sampling_tau" and ev.get("sampling_tau") is not None
                    is_greedy = (not is_sampling) and ev.get("select_metric") == "greedy_tau" and ev.get("greedy_tau") is not None
                    if is_sampling:
                        tau = ev.get("sampling_tau")
                        dt = ev.get("domain_sampling_tau") or ev.get("domain_tau") or {}
                        lbl = "sampling_tau"
                        orc_s = ""
                    elif is_greedy:
                        tau = ev.get("greedy_tau")
                        dt = ev.get("domain_greedy_tau") or ev.get("domain_tau") or {}
                        lbl = "greedy_tau"
                        orc_s = f" (oracle={ev['oracle_greedy_tau']:.2f})" if ev.get("oracle_greedy_tau") is not None else ""
                    else:
                        tau = ev.get("mean_tau", ev.get("val_tau", 0.0))
                        dt = ev.get("domain_tau") or {}
                        lbl = "val_tau"
                        orc_s = ""
                    dom_s = " ".join(f"{k}={v:.2f}" for k, v in dt.items()) if dt else ""
                    webpush.broadcast_push(
                        title=f"{run_name}: Eval Step {st} (チェックポイント更新)",
                        body=f"{lbl}={tau:.3f}{orc_s} {dom_s}".strip(),
                        event="checkpoint",
                        url=f"/?token={token}",
                    )

        done_rows = [r for r in rows if r.get("phase") in ("done", "stopped")]
        if done_rows and run_name not in _NOTIFIED_STATE["done_runs"]:
            _NOTIFIED_STATE["done_runs"].add(run_name)
            changed = True
            if not first_seen:
                d0 = done_rows[-1]
                webpush.broadcast_push(
                    title=f"{run_name}: 学習ステータス ({d0.get('phase')})",
                    body=f"step={d0.get('step', '-')} best_tau={d0.get('best_tau', '-')}",
                    event="train_done",
                    url=f"/?token={token}",
                )

        for pat in ("Traceback (most recent call last)", "CUDA out of memory", "FATAL:", "ERROR:"):
            if pat in log_tail:
                sig = f"{run_name}:{pat}"
                if sig not in _NOTIFIED_STATE["err_sigs"]:
                    _NOTIFIED_STATE["err_sigs"].add(sig)
                    changed = True
                    if not first_seen:
                        webpush.broadcast_push(
                            title=f"{run_name}: エラー/例外を検知",
                            body=f"ログに '{pat}' を検出しました。Modal WebUI で詳細を確認してください。",
                            event="train_error",
                            url=f"/?token={token}",
                        )
                break

        if changed:
            _save_notified(_NOTIFIED_STATE)
    except Exception:
        pass


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no,viewport-fit=cover" />
<meta name="theme-color" content="#09090b" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
<meta name="apple-mobile-web-app-title" content="Modal WebUI" />
<link rel="manifest" href="/manifest.webmanifest?token=__TOKEN_URL__&v=4" />
<link rel="apple-touch-icon" sizes="192x192" href="/icon-192.png?v=4" />
<link rel="icon" type="image/png" sizes="192x192" href="/icon-192.png?v=4" />
<link rel="icon" type="image/svg+xml" href="/favicon.svg?v=4" />
<link rel="alternate icon" type="image/png" href="/icon-192.png" />
<title>Modal WebUI</title>
<style>
  :root {
    --bg: #09090b;
    --surface: #111114;
    --surface-2: #18181b;
    --border: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(255, 255, 255, 0.14);
    --text: #f4f4f5;
    --text-2: #a1a1aa;
    --muted: #71717a;
    --accent: #e4e4e7;
    --ok: #34d399;
    --sky: #38bdf8;
    --warn: #fbbf24;
    --err: #ef4444;
    --safe-top: env(safe-area-inset-top, 0px);
    --safe-bot: env(safe-area-inset-bottom, 0px);
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    position: fixed; inset: 0;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Hiragino Sans", sans-serif;
    -webkit-font-smoothing: antialiased;
    overscroll-behavior: none;
  }
  a { color: var(--sky); text-decoration: none; }
  a:hover { text-decoration: underline; }
  svg.ico {
    width: 17px; height: 17px; stroke: currentColor; fill: none;
    stroke-width: 1.7; stroke-linecap: round; stroke-linejoin: round; flex-shrink: 0;
  }
  header {
    position: fixed; top: 0; left: 0; right: 0; z-index: 30;
    padding: calc(10px + var(--safe-top)) 16px 10px;
    background: rgba(9, 9, 11, 0.86);
    backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
    border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
  }
  .brand { display: flex; align-items: center; gap: 9px; min-width: 0; }
  .dot {
    width: 7px; height: 7px; border-radius: 50%; background: var(--ok); flex-shrink: 0;
    animation: pulse 2.4s ease-in-out infinite;
  }
  .dot.idle { background: var(--muted); animation: none; }
  .dot.warn { background: var(--warn); }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: .35; } }
  .brand-title { font-size: 15px; font-weight: 600; letter-spacing: -0.02em; white-space: nowrap; }
  .hdr-right { display: flex; align-items: center; gap: 8px; }
  .sync-age { font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; white-space: nowrap; }
  .sync-btn {
    background: var(--surface-2); color: var(--text-2); border: 1px solid var(--border);
    border-radius: 999px; padding: 3px 9px; font-size: 11px; font-weight: 600;
    cursor: pointer; display: inline-flex; align-items: center; gap: 4px;
  }
  .sync-btn:hover { color: var(--text); border-color: var(--border-strong); }
  .phase-pill {
    font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 999px;
    background: var(--surface-2); color: var(--text-2); border: 1px solid var(--border);
    letter-spacing: 0.02em; text-transform: uppercase; white-space: nowrap;
  }
  .phase-pill.train { color: var(--ok); border-color: rgba(52,211,153,0.28); background: rgba(52,211,153,0.08); }
  .phase-pill.stopping, .phase-pill.stop_requested { color: var(--warn); border-color: rgba(251,191,36,0.3); background: rgba(251,191,36,0.08); }

  main {
    position: fixed;
    top: calc(48px + var(--safe-top));
    bottom: calc(62px + var(--safe-bot));
    left: 0; right: 0;
    overflow-y: auto; overflow-x: hidden;
    -webkit-overflow-scrolling: touch;
    overscroll-behavior-y: contain;
    padding: 14px 14px 24px;
  }
  .main-inner { max-width: 880px; margin: 0 auto; }
  .table-wrap { width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }
  .panel { display: none; animation: fadeIn .16s ease; }
  .panel.active { display: block; }
  @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }

  .run-picker { margin-bottom: 12px; display: flex; gap: 8px; align-items: center; }
  .run-picker select { flex: 1; }
  select {
    width: 100%; appearance: none; -webkit-appearance: none;
    background: var(--surface) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='%2371717a' stroke-width='2'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E") no-repeat right 12px center;
    color: var(--text); border: 1px solid var(--border); border-radius: 12px;
    padding: 10px 36px 10px 13px; font-size: 13.5px; font-weight: 500;
  }
  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
    padding: 15px; margin-bottom: 10px;
  }
  .card-head {
    font-size: 11.5px; font-weight: 600; color: var(--muted); text-transform: uppercase;
    letter-spacing: 0.04em; margin-bottom: 10px;
    display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
  }
  .hero-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; flex-wrap: wrap; }
  .hero-title { font-size: 16px; font-weight: 600; letter-spacing: -0.015em; margin-bottom: 4px; }
  .hero-sub { font-size: 12px; color: var(--text-2); line-height: 1.55; }
  .badges { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
  .badge {
    font-size: 11px; color: var(--text-2); background: var(--surface-2);
    border: 1px solid var(--border); border-radius: 999px; padding: 2px 9px;
    font-variant-numeric: tabular-nums;
  }
  .badge.live { color: var(--ok); border-color: rgba(52,211,153,0.3); }

  .prog-meta {
    display: flex; justify-content: space-between; font-size: 11.5px; color: var(--text-2);
    margin: 14px 0 6px; font-variant-numeric: tabular-nums;
  }
  .prog-track { height: 6px; border-radius: 999px; background: var(--surface-2); overflow: hidden; }
  .prog-fill { height: 100%; width: 0%; border-radius: 999px; background: linear-gradient(90deg, var(--ok), var(--sky)); transition: width .35s ease; }

  .kpi-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-bottom: 10px; }
  @media (min-width: 580px) { .kpi-grid { grid-template-columns: repeat(3, 1fr); } }
  .kpi {
    background: var(--surface); border: 1px solid var(--border); border-radius: 13px; padding: 12px 13px;
  }
  .kpi-label { font-size: 11px; color: var(--muted); font-weight: 500; letter-spacing: 0.01em; }
  .kpi-val { font-size: 20px; font-weight: 600; margin-top: 4px; font-variant-numeric: tabular-nums; letter-spacing: -0.025em; }
  .kpi-val.ok { color: var(--ok); }
  .kpi-val.sky { color: var(--sky); }
  .kpi-sub { font-size: 11px; color: var(--text-2); margin-top: 3px; font-variant-numeric: tabular-nums; }

  .bars { display: flex; gap: 10px; align-items: flex-end; height: 104px; padding-top: 8px; }
  .bar-col { flex: 1; text-align: center; }
  .bar-val { font-size: 11.5px; font-weight: 600; color: var(--text-2); margin-bottom: 5px; font-variant-numeric: tabular-nums; }
  .bar-track { height: 66px; background: var(--surface-2); border-radius: 6px; display: flex; align-items: flex-end; overflow: hidden; }
  .bar { width: 100%; background: var(--ok); opacity: 0.85; border-radius: 6px 6px 0 0; min-height: 2px; transition: height .3s; }
  .bar-lbl { font-size: 10.5px; color: var(--muted); margin-top: 5px; font-weight: 500; }

  .dom-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
  @media (min-width: 580px) { .dom-grid { grid-template-columns: repeat(4, 1fr); } }
  .dom-box {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 11px;
  }
  .dom-k { font-size: 10.5px; font-weight: 600; color: var(--muted); text-transform: uppercase; }
  .dom-v { font-size: 17px; font-weight: 600; margin-top: 3px; font-variant-numeric: tabular-nums; }
  .dom-d { font-size: 11px; margin-top: 2px; font-variant-numeric: tabular-nums; color: var(--text-2); }
  .delta-pos { color: var(--ok); }
  .delta-neg { color: var(--warn); }

  .strip {
    display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: center; justify-content: space-between;
    background: var(--surface); border: 1px solid var(--border); border-radius: 13px;
    padding: 10px 14px; margin-bottom: 10px; font-size: 12px; font-variant-numeric: tabular-nums;
  }
  .strip-item { display: flex; flex-direction: column; gap: 2px; }
  .strip-lbl { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .strip-val { font-size: 13.5px; font-weight: 600; color: var(--text); }

  .chart-toolbar {
    display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 10px;
  }
  .chart-wrap { position: relative; width: 100%; }
  svg.chart { width: 100%; height: 215px; display: block; touch-action: pan-y; user-select: none; }
  .chart-tooltip {
    position: absolute; pointer-events: none; display: none; z-index: 20;
    background: rgba(9, 9, 11, 0.94); border: 1px solid var(--border-strong);
    border-radius: 9px; padding: 7px 10px; font-size: 11px; line-height: 1.45;
    color: var(--text); white-space: nowrap; box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    font-variant-numeric: tabular-nums;
  }
  .dom-pills { display: flex; gap: 6px; flex-wrap: wrap; margin: 6px 0 10px; }
  .dom-pill {
    background: transparent; color: var(--text-2); border: 1px solid #27272a;
    border-radius: 999px; padding: 3px 10px; font-size: 11px; cursor: pointer;
  }
  .dom-pill.active { background: #f4f4f5; color: #09090b; border-color: #f4f4f5; font-weight: 600; }
  .legend { display: flex; gap: 12px; flex-wrap: wrap; font-size: 11px; color: var(--text-2); margin-top: 6px; align-items: center; }
  .leg-item { display: inline-flex; align-items: center; gap: 5px; }
  .leg-sw { width: 12px; height: 2.5px; border-radius: 2px; display: inline-block; }
  .dom-summary { display: flex; gap: 10px; flex-wrap: wrap; font-size: 11px; color: var(--text-2); margin-top: 6px; font-variant-numeric: tabular-nums; }

  pre.logbox {
    margin: 0; background: #060608; border: 1px solid var(--border); border-radius: 10px;
    padding: 11px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px; line-height: 1.55; color: #d4d4d8;
    height: 60vh; min-height: 260px;
    overflow: auto; white-space: pre-wrap; word-break: break-word;
  }

  table { width: 100%; border-collapse: collapse; font-size: 11.5px; font-variant-numeric: tabular-nums; }
  th, td { text-align: right; padding: 8px 4px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 500; font-size: 10.5px; }
  th:first-child, td:first-child { text-align: left; }

  .btn {
    border: 1px solid var(--border-strong); border-radius: 11px; padding: 11px 14px;
    font-size: 13px; font-weight: 600; cursor: pointer; width: 100%;
    display: flex; align-items: center; justify-content: center; gap: 7px;
    transition: opacity .15s, transform .08s; background: var(--surface-2); color: var(--text);
  }
  .btn:active { transform: scale(0.985); opacity: .82; }
  .btn-primary { background: var(--text); color: #09090b; border-color: var(--text); }
  .btn-warn { background: rgba(251,191,36,0.10); color: var(--warn); border-color: rgba(251,191,36,0.32); }
  .btn-danger { background: rgba(239,68,68,0.10); color: var(--err); border-color: rgba(239,68,68,0.32); }
  .btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }

  .row-item {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 11px 0; border-bottom: 1px solid var(--border); font-size: 13px;
  }
  .row-item:last-child { border-bottom: none; padding-bottom: 2px; }
  .row-left { display: flex; align-items: center; gap: 9px; color: var(--text-2); }
  .row-left strong { color: var(--text); font-weight: 500; }
  .st-ok { color: var(--ok); font-weight: 600; font-size: 12px; }
  .st-ng { color: var(--warn); font-weight: 600; font-size: 12px; }

  .guide {
    background: var(--surface); border: 1px solid var(--border-strong);
    border-radius: 13px; padding: 13px; font-size: 12.5px; line-height: 1.6;
    color: var(--text-2); margin-bottom: 10px;
  }
  .guide-head { display: flex; align-items: center; gap: 8px; color: var(--text); font-weight: 600; margin-bottom: 6px; }

  .switch { position: relative; display: inline-block; width: 44px; height: 26px; flex-shrink: 0; }
  .switch input { opacity: 0; width: 0; height: 0; }
  .slider {
    position: absolute; cursor: pointer; inset: 0; background: #27272a;
    border-radius: 999px; transition: .2s;
  }
  .slider:before {
    content: ""; position: absolute; height: 20px; width: 20px; left: 3px; bottom: 3px;
    background: #f4f4f5; border-radius: 50%; transition: .2s;
  }
  input:checked + .slider { background: var(--ok); }
  input:checked + .slider:before { transform: translateX(18px); }

  .toast { font-size: 12px; color: var(--ok); margin-top: 10px; min-height: 16px; line-height: 1.45; }
  .toast.err { color: var(--warn); }

  nav.tabbar {
    position: fixed; bottom: 0; left: 0; right: 0; z-index: 30;
    padding: 8px 8px calc(8px + var(--safe-bot));
    background: rgba(9, 9, 11, 0.90);
    backdrop-filter: blur(22px); -webkit-backdrop-filter: blur(22px);
    border-top: 1px solid var(--border);
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px;
  }
  .nav-btn {
    background: none; border: none; color: var(--muted); cursor: pointer;
    display: flex; flex-direction: column; align-items: center; gap: 4px;
    padding: 4px 0; font-size: 10px; font-weight: 600; letter-spacing: 0.01em;
  }
  .nav-btn svg.ico { width: 20px; height: 20px; }
  .nav-btn.active { color: var(--text); }
</style>
</head>
<body>
  <header>
    <div class="brand">
      <span id="liveDot" class="dot"></span>
      <span class="brand-title">Modal WebUI</span>
    </div>
    <div class="hdr-right">
      <span id="syncAge" class="sync-age">Synced -</span>
      <button class="sync-btn" onclick="manualSync()" title="Modal Volume を即時同期">同期</button>
      <span id="phasePill" class="phase-pill">waiting</span>
    </div>
  </header>

  <main>
   <div class="main-inner">
    <div class="run-picker">
      <select id="runSelect" onchange="onRunChange()"></select>
    </div>

    <!-- OVERVIEW -->
    <section id="tab-home" class="panel active">
      <div class="card">
        <div class="hero-top">
          <div>
            <div class="hero-title" id="runTitle">読み込み中...</div>
            <div class="hero-sub" id="runSub">-</div>
          </div>
          <div id="heroLinks" style="font-size:11.5px;text-align:right"></div>
        </div>
        <div class="badges" id="cfgBadges"></div>
        <div class="prog-meta">
          <span id="stepText">Step 0 / 0</span>
          <span id="etaText">残り目安: -</span>
        </div>
        <div class="prog-track"><div class="prog-fill" id="progFill"></div></div>
      </div>

      <div class="kpi-grid">
        <div class="kpi"><div class="kpi-label">Loss (LK+D-PACE)</div><div class="kpi-val" id="loss">-</div><div class="kpi-sub" id="lossSub">-</div></div>
        <div class="kpi"><div class="kpi-label">Train τ</div><div class="kpi-val ok" id="tau">-</div><div class="kpi-sub" id="tauSub">-</div></div>
        <div class="kpi"><div class="kpi-label" id="lblBestTau">Best Sampling τ</div><div class="kpi-val sky" id="bestTau">-</div><div class="kpi-sub" id="bestTauSub">-</div></div>
        <div class="kpi"><div class="kpi-label">速度 (tok/s)</div><div class="kpi-val" id="tps">-</div><div class="kpi-sub" id="tpsSub">-</div></div>
        <div class="kpi"><div class="kpi-label">VRAM (GB)</div><div class="kpi-val" id="vram">-</div><div class="kpi-sub" id="vramSub">-</div></div>
        <div class="kpi"><div class="kpi-label">経過 / 推定コスト</div><div class="kpi-val" id="elapsed">-</div><div class="kpi-sub" id="costSub">-</div></div>
      </div>

      <div class="card">
        <div class="card-head">
          <span>Slot Acceptance</span>
          <span id="slotMeta" style="text-transform:none">-</span>
        </div>
        <div class="dom-pills" id="slotModePills">
          <button class="dom-pill active" onclick="setSlotMode('sampling', this)">Sampling Val</button>
          <button class="dom-pill" onclick="setSlotMode('greedy', this)">Greedy Val</button>
          <button class="dom-pill" onclick="setSlotMode('train', this)">Train</button>
        </div>
        <div class="bars" id="slotBars"></div>
      </div>

      <div class="card">
        <div class="card-head"><span>Domain τ Comparison (Sampling Val vs Step 0)</span><span id="lastUpd" style="text-transform:none">-</span></div>
        <div class="dom-grid" id="domGrid"></div>
      </div>
    </section>

    <!-- METRICS / LEARNING CURVES -->
    <section id="tab-charts" class="panel">
      <div class="strip">
        <div class="strip-item"><span class="strip-lbl">Step</span><span class="strip-val" id="stStep">-</span></div>
        <div class="strip-item"><span class="strip-lbl">Loss (Raw / EMA)</span><span class="strip-val" id="stLoss">-</span></div>
        <div class="strip-item"><span class="strip-lbl">Train τ</span><span class="strip-val" style="color:var(--ok)" id="stTrainTau">-</span></div>
        <div class="strip-item"><span class="strip-lbl">Sampling Val τ (Latest / Best)</span><span class="strip-val" style="color:var(--sky)" id="stValTau">-</span></div>
        <div class="strip-item"><span class="strip-lbl">ETA / Cost</span><span class="strip-val" id="stEtaCost">-</span></div>
      </div>

      <div class="chart-toolbar">
        <div class="dom-pills" style="margin:0" id="emaPills">
          <span style="font-size:11px;color:var(--muted);align-self:center;margin-right:4px">平滑化:</span>
          <button class="dom-pill" onclick="setEmaWindow(0, this)">Off</button>
          <button class="dom-pill active" onclick="setEmaWindow(10, this)">EMA 10</button>
          <button class="dom-pill" onclick="setEmaWindow(25, this)">EMA 25</button>
        </div>
        <span style="font-size:11px;color:var(--muted)" id="chartPtsInfo">-</span>
      </div>

      <div class="card">
        <div class="card-head"><span>LK + D-PACE Loss</span><span id="lossRange">-</span></div>
        <div class="chart-wrap">
          <svg id="lossChart" class="chart" viewBox="0 0 820 215"></svg>
          <div id="lossTip" class="chart-tooltip"></div>
        </div>
        <div class="dom-summary" id="lossStats"></div>
      </div>

      <div class="card">
        <div class="card-head"><span>Mean Accepted Length (τ) Learning Curve</span><span id="tauRange">-</span></div>
        <div class="dom-pills" id="domPills">
          <button class="dom-pill active" onclick="setTauView('overlay', this)">Overlay</button>
          <button class="dom-pill" onclick="setTauView('train', this)">Train</button>
          <button class="dom-pill" id="pillSampling" onclick="setTauView('sampling', this)">Sampling Val</button>
          <button class="dom-pill" id="pillGreedy" onclick="setTauView('greedy', this)">Greedy Val</button>
          <button class="dom-pill" onclick="setTauView('eval', this)">Val All</button>
          <button class="dom-pill" onclick="setTauView('math', this)">Math</button>
          <button class="dom-pill" onclick="setTauView('code', this)">Code</button>
          <button class="dom-pill" onclick="setTauView('en', this)">EN</button>
          <button class="dom-pill" onclick="setTauView('ja', this)">JA</button>
        </div>
        <div class="chart-wrap">
          <svg id="tauChart" class="chart" viewBox="0 0 820 215"></svg>
          <div id="tauTip" class="chart-tooltip"></div>
        </div>
        <div class="legend" id="tauLegend"></div>
        <div class="dom-summary" id="domSummary"></div>
      </div>

      <div class="card">
        <div class="card-head"><span>Training Diagnostics</span><span id="diagRange">-</span></div>
        <div class="dom-pills" id="diagPills">
          <button class="dom-pill active" onclick="setDiagView('grad_norm', this)">Grad Norm</button>
          <button class="dom-pill" onclick="setDiagView('lr', this)">LR</button>
          <button class="dom-pill" onclick="setDiagView('tok_per_sec', this)">Draft tok/s</button>
          <button class="dom-pill" onclick="setDiagView('teacher_tok_per_sec', this)">Teacher tok/s</button>
          <button class="dom-pill" onclick="setDiagView('vram_gb', this)">VRAM (GB)</button>
        </div>
        <div class="chart-wrap">
          <svg id="diagChart" class="chart" viewBox="0 0 820 215"></svg>
          <div id="diagTip" class="chart-tooltip"></div>
        </div>
        <div class="dom-summary" id="diagSummary"></div>
      </div>

      <div class="card">
        <div class="card-head">
          <span>Recent Steps &amp; Evals</span>
          <div class="dom-pills" style="margin:0" id="histFilterPills">
            <button class="dom-pill active" onclick="setHistFilter('all', this)">All</button>
            <button class="dom-pill" onclick="setHistFilter('eval', this)">Eval Only</button>
          </div>
        </div>
        <div class="table-wrap"><table>
          <thead><tr><th>Step</th><th>Phase</th><th>Loss</th><th>Grad</th><th>τ</th><th>Slots</th><th>tok/s</th><th>Seen</th></tr></thead>
          <tbody id="histBody"></tbody>
        </table></div>
      </div>
    </section>

    <!-- LOGS -->
    <section id="tab-logs" class="panel">
      <div class="card">
        <div class="card-head">
          <span>Live Output <span id="logSourceBadge" class="badge" style="text-transform:none;margin-left:6px">volume</span></span>
          <div style="display:flex;align-items:center;gap:10px;text-transform:none">
            <button class="sync-btn" onclick="manualSync()">今すぐ同期</button>
            <label style="font-size:11.5px;color:var(--text-2);display:flex;align-items:center;gap:6px">
              <input type="checkbox" id="autoScroll" checked /> 自動追従
            </label>
          </div>
        </div>
        <pre class="logbox" id="logText">ログ待機中...</pre>
      </div>
    </section>

    <!-- SETTINGS -->
    <section id="tab-settings" class="panel">
      <div id="iosInstallGuide" class="guide" style="display:none">
        <div class="guide-head">
          <svg class="ico" viewBox="0 0 24 24"><path d="M4 12v8a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-8"/><polyline points="16 6 12 2 8 6"/><line x1="12" y1="2" x2="12" y2="15"/></svg>
          <span>iOS でプッシュ通知を有効にする手順</span>
        </div>
        Safari 下部の共有ボタンから「ホーム画面に追加」を実行し、ホーム画面アイコンから開いて下のボタンで通知を許可してください。
      </div>

      <div class="card">
        <div class="card-head"><span>Modal Connection</span><button class="sync-btn" onclick="manualSync()">今すぐ同期</button></div>
        <div class="row-item"><span class="row-left"><strong>Modal Volume</strong></span><span id="setVol">-</span></div>
        <div class="row-item"><span class="row-left"><strong>Active App</strong></span><span id="setApp">-</span></div>
        <div class="row-item"><span class="row-left"><strong>Active Container</strong></span><span id="setCtr">-</span></div>
        <div class="row-item"><span class="row-left"><strong>Sync Status</strong></span><span id="setSync">-</span></div>
        <div class="toast" id="syncMsg"></div>
      </div>

      <div class="card">
        <div class="card-head"><span>Process Control (Modal)</span></div>
        <div class="hero-sub" style="margin-bottom:12px">
          安全停止は Modal コンテナ内の <code>STOP</code> ファイルを作成し、現ステップ完了後にチェックポイントを保存して終了します。
        </div>
        <div class="btn-row">
          <button class="btn btn-warn" onclick="sendControl('graceful_stop')">
            <svg class="ico" viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="1.5"/></svg>
            <span>安全に停止 (STOP)</span>
          </button>
          <button class="btn btn-danger" onclick="sendControl('force_stop')">
            <svg class="ico" viewBox="0 0 24 24"><path d="M18.36 6.64a9 9 0 1 1-12.73 0"/><line x1="12" y1="2" x2="12" y2="12"/></svg>
            <span>強制停止 (app stop)</span>
          </button>
        </div>
        <div style="margin-top:8px">
          <button class="btn" onclick="sendControl('clear_stop')">
            <svg class="ico" viewBox="0 0 24 24"><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/></svg>
            <span>STOP フラグを解除</span>
          </button>
        </div>
        <div class="toast" id="ctrlMsg"></div>
      </div>

      <div class="card">
        <div class="card-head"><span>PWA &amp; Push Diagnostics</span><span id="subCount" style="text-transform:none">登録端末: 0</span></div>
        <div class="row-item"><span class="row-left"><strong>HTTPS 接続</strong></span><span id="chkHttps">-</span></div>
        <div class="row-item"><span class="row-left"><strong>Standalone 起動</strong></span><span id="chkStandalone">-</span></div>
        <div class="row-item"><span class="row-left"><strong>Service Worker</strong></span><span id="chkSw">-</span></div>
        <div class="row-item"><span class="row-left"><strong>通知購読ステータス</strong></span><span id="chkPerm">-</span></div>
        <div class="btn-row" style="margin-top:12px">
          <button class="btn btn-primary" onclick="enablePush()">
            <svg class="ico" viewBox="0 0 24 24"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/></svg>
            <span>通知を有効化</span>
          </button>
          <button class="btn" onclick="sendTestPush()">
            <svg class="ico" viewBox="0 0 24 24"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>
            <span>テスト送信</span>
          </button>
          <button class="btn" onclick="clearAllPush()">
            <svg class="ico" viewBox="0 0 24 24"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><line x1="1" y1="1" x2="23" y2="23"/></svg>
            <span>全端末解除</span>
          </button>
        </div>
        <div class="toast" id="pushMsg"></div>
      </div>

      <div class="card">
        <div class="card-head"><span>Notification Triggers</span></div>
        <div class="row-item"><span class="row-left"><strong>コンパイル開始（初回）</strong></span><label class="switch"><input type="checkbox" id="pref_compile_start" onchange="savePrefs()"><span class="slider"></span></label></div>
        <div class="row-item"><span class="row-left"><strong>学習開始（初回 Step 1）</strong></span><label class="switch"><input type="checkbox" id="pref_first_step" onchange="savePrefs()"><span class="slider"></span></label></div>
        <div class="row-item"><span class="row-left"><strong>学習完了・停止</strong></span><label class="switch"><input type="checkbox" id="pref_train_done" onchange="savePrefs()"><span class="slider"></span></label></div>
        <div class="row-item"><span class="row-left"><strong>エラー・停止イベント</strong></span><label class="switch"><input type="checkbox" id="pref_train_error" onchange="savePrefs()"><span class="slider"></span></label></div>
        <div class="row-item"><span class="row-left"><strong>定期チェックポイント保存</strong></span><label class="switch"><input type="checkbox" id="pref_checkpoint" onchange="savePrefs()"><span class="slider"></span></label></div>
      </div>
    </section>
   </div>
  </main>

  <nav class="tabbar">
    <button class="nav-btn active" id="nav-home" onclick="switchTab('home', this)">
      <svg class="ico" viewBox="0 0 24 24"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/></svg>
      <span>概要</span>
    </button>
    <button class="nav-btn" id="nav-charts" onclick="switchTab('charts', this)">
      <svg class="ico" viewBox="0 0 24 24"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
      <span>グラフ</span>
    </button>
    <button class="nav-btn" id="nav-logs" onclick="switchTab('logs', this)">
      <svg class="ico" viewBox="0 0 24 24"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>
      <span>ログ</span>
    </button>
    <button class="nav-btn" id="nav-settings" onclick="switchTab('settings', this)">
      <svg class="ico" viewBox="0 0 24 24"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>
      <span>設定</span>
    </button>
  </nav>

<script>
const params = new URLSearchParams(location.search);
const urlToken = params.get('token');
if (urlToken) localStorage.setItem('dfly2_modal_token', urlToken);
const TOKEN = urlToken || localStorage.getItem('dfly2_modal_token') || __TOKEN_JSON__;
let selectedRun = params.get('run') || '';
let swReg = null;
let lastSyncTs = 0;

function apiUrl(path) {
  const sep = path.includes('?') ? '&' : '?';
  return `${path}${sep}token=${encodeURIComponent(TOKEN)}`;
}

function escHtml(s) {
  return String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function switchTab(name, btn) {
  const valid = ['home', 'charts', 'logs', 'settings'];
  const tabName = valid.includes(name) ? name : 'home';
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  const targetBtn = btn || document.getElementById('nav-' + tabName);
  if (targetBtn) targetBtn.classList.add('active');
  const panel = document.getElementById('tab-' + tabName);
  if (panel) panel.classList.add('active');
  if (tabName === 'settings') updatePwaDiagnostics();
}

function onRunChange() {
  selectedRun = document.getElementById('runSelect').value;
  refresh();
}

function fmtSec(s) {
  if (s === undefined || s === null || isNaN(s)) return '-';
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return h > 0 ? `${h}h${m}m` : (m > 0 ? `${m}m${sec}s` : `${sec}s`);
}

function computeEma(pts, span) {
  if (!pts.length || !span || span <= 1) return [];
  const alpha = 2 / (span + 1);
  let prev = pts[0][1];
  return pts.map((p, idx) => {
    prev = idx === 0 ? p[1] : alpha * p[1] + (1 - alpha) * prev;
    return [p[0], prev];
  });
}

setInterval(() => {
  const el = document.getElementById('syncAge');
  if (!el) return;
  if (!lastSyncTs) { el.textContent = 'Syncing...'; return; }
  const age = Math.max(0, Math.floor(Date.now() / 1000 - lastSyncTs));
  el.textContent = `Synced ${age}s ago`;
}, 1000);

window._emaWindow = 10;
window._tauView = 'overlay';
window._diagView = 'grad_norm';
window._slotMode = 'sampling';
window._histFilter = 'all';
window._lastState = null;

function setEmaWindow(w, btn) {
  window._emaWindow = w;
  document.querySelectorAll('#emaPills .dom-pill').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderAllCharts();
}
function setTauView(mode, btn) {
  window._tauView = mode;
  document.querySelectorAll('#domPills .dom-pill').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderTauChart();
}
function setDiagView(mode, btn) {
  window._diagView = mode;
  document.querySelectorAll('#diagPills .dom-pill').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderDiagChart();
}
function setSlotMode(mode, btn) {
  window._slotMode = mode;
  document.querySelectorAll('#slotModePills .dom-pill').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  if (window._lastState) renderSlotBars(window._lastState);
}
function setHistFilter(mode, btn) {
  window._histFilter = mode;
  document.querySelectorAll('#histFilterPills .dom-pill').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  if (window._lastState) renderHistoryTable(window._lastState.rows || []);
}

const _chartHoverMap = {};
function drawMultiChart(svgId, tipId, rangeId, seriesList, opts) {
  opts = opts || {};
  const svg = document.getElementById(svgId);
  const tip = document.getElementById(tipId);
  const validSeries = seriesList.filter(s => s.pts && s.pts.length > 0);
  if (!validSeries.length) {
    svg.innerHTML = '<text x="18" y="108" fill="#71717a" font-size="12">学習ステップ待機中...</text>';
    if (rangeId) document.getElementById(rangeId).textContent = '-';
    if (tip) tip.style.display = 'none';
    _chartHoverMap[svgId] = null;
    return;
  }

  const allXs = [];
  const allYs = [];
  for (const s of validSeries) {
    for (const p of s.pts) {
      if (p[0] !== undefined && p[1] !== undefined && isFinite(p[1])) {
        allXs.push(Number(p[0]));
        allYs.push(Number(p[1]));
      }
    }
  }
  if (opts.refLine !== undefined && opts.refLine !== null && isFinite(opts.refLine)) {
    allYs.push(Number(opts.refLine));
  }
  const minX = Math.min(...allXs), maxX = Math.max(...allXs);
  let minY = Math.min(...allYs), maxY = Math.max(...allYs);
  if (Math.abs(maxY - minY) < 1e-9) {
    const pad = Math.max(0.05, Math.abs(minY) * 0.05);
    minY -= pad;
    maxY += pad;
  } else {
    const pad = (maxY - minY) * 0.06;
    minY -= pad;
    maxY += pad;
  }
  const fmtY = opts.fmtY || (v => v.toFixed(3));
  if (rangeId) document.getElementById(rangeId).textContent = `${fmtY(Math.min(...allYs))} – ${fmtY(Math.max(...allYs))}`;

  const W = 820, H = 215, padL = 52, padR = 14, padT = 16, padB = 26;
  const spanX = Math.max(1e-9, maxX - minX);
  const spanY = Math.max(1e-9, maxY - minY);
  const toX = x => maxX === minX ? (padL + (W - padL - padR) / 2) : (padL + ((x - minX) / spanX) * (W - padL - padR));
  const toY = y => H - padB - ((y - minY) / spanY) * (H - padT - padB);

  const midY = (minY + maxY) / 2;
  const midX = Math.round((minX + maxX) / 2);
  let out = '<defs>';
  validSeries.forEach((s, i) => {
    if (s.area) {
      out += `<linearGradient id="gr_${svgId}_${i}" x1="0" y1="0" x2="0" y2="1">` +
        `<stop offset="0%" stop-color="${s.color}" stop-opacity="0.22"/>` +
        `<stop offset="100%" stop-color="${s.color}" stop-opacity="0.00"/></linearGradient>`;
    }
  });
  out += '</defs>';

  // Horizontal gridlines & Y ticks
  for (const [yv, dash] of [[maxY, ''], [midY, '3 4'], [minY, '']]) {
    const yy = toY(yv).toFixed(1);
    const stroke = yv === minY ? 'rgba(255,255,255,0.12)' : 'rgba(255,255,255,0.06)';
    out += `<line x1="${padL}" y1="${yy}" x2="${W - padR}" y2="${yy}" stroke="${stroke}" ${dash ? `stroke-dasharray="${dash}"` : ''}/>`;
    out += `<text x="4" y="${(Number(yy) + 3.5).toFixed(1)}" fill="#71717a" font-size="10">${escHtml(fmtY(yv))}</text>`;
  }
  // X-axis step labels
  out += `<text x="${padL}" y="${H - 6}" fill="#71717a" font-size="10">step ${minX}</text>`;
  if (maxX > minX + 1) {
    out += `<text x="${((padL + W - padR) / 2).toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="#71717a" font-size="10">${midX}</text>`;
    out += `<text x="${W - padR}" y="${H - 6}" text-anchor="end" fill="#71717a" font-size="10">${maxX}</text>`;
  }

  // Optional Step 0 / baseline reference line
  if (opts.refLine !== undefined && opts.refLine !== null && isFinite(opts.refLine)) {
    const ry = toY(opts.refLine).toFixed(1);
    out += `<line x1="${padL}" y1="${ry}" x2="${W - padR}" y2="${ry}" stroke="#71717a" stroke-width="1.2" stroke-dasharray="5 4" opacity="0.85"/>`;
    if (opts.refLabel) {
      out += `<text x="${W - padR - 4}" y="${(Number(ry) - 4).toFixed(1)}" text-anchor="end" fill="#a1a1aa" font-size="10">${escHtml(opts.refLabel)}</text>`;
    }
  }

  validSeries.forEach((s, idx) => {
    const pts = s.pts;
    const dLine = pts.map((p, i) => (i ? 'L' : 'M') + toX(p[0]).toFixed(1) + ',' + toY(p[1]).toFixed(1)).join(' ');
    if (s.area && pts.length >= 2) {
      const dArea = `${dLine} L${toX(pts[pts.length - 1][0]).toFixed(1)},${H - padB} L${toX(pts[0][0]).toFixed(1)},${H - padB} Z`;
      out += `<path d="${dArea}" fill="url(#gr_${svgId}_${idx})"/>`;
    }
    if (pts.length >= 2) {
      out += `<path d="${dLine}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" ` +
        `stroke-opacity="${s.opacity ?? 1}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''} stroke-linecap="round" stroke-linejoin="round"/>`;
    }
    if (s.markers || pts.length === 1) {
      for (const p of pts) {
        out += `<circle cx="${toX(p[0]).toFixed(1)}" cy="${toY(p[1]).toFixed(1)}" r="${s.markerR || 3.3}" fill="${s.color}" stroke="#09090b" stroke-width="1.2"/>`;
      }
    }
  });

  out += `<line id="xh_${svgId}" x1="0" y1="${padT}" x2="0" y2="${H - padB}" stroke="rgba(255,255,255,0.28)" stroke-dasharray="3 3" style="display:none"/>`;
  svg.innerHTML = out;

  _chartHoverMap[svgId] = { validSeries, minX, maxX, padL, padR, W, toX, fmtY, tipId };
  if (!svg.dataset.hoverBound) {
    svg.dataset.hoverBound = '1';
    const handleMove = (clientX) => {
      const st = _chartHoverMap[svgId];
      if (!st) return;
      const rect = svg.getBoundingClientRect();
      if (!rect.width) return;
      const vx = ((clientX - rect.left) / rect.width) * st.W;
      const frac = Math.max(0, Math.min(1, (vx - st.padL) / Math.max(1, st.W - st.padL - st.padR)));
      const targetX = st.minX + frac * (st.maxX - st.minX);
      let snapStep = targetX;
      let bestDist = Infinity;
      for (const s of st.validSeries) {
        for (const p of s.pts) {
          const d = Math.abs(p[0] - targetX);
          if (d < bestDist) { bestDist = d; snapStep = p[0]; }
        }
      }
      const xPos = st.toX(snapStep);
      const xh = document.getElementById('xh_' + svgId);
      if (xh) {
        xh.setAttribute('x1', xPos.toFixed(1));
        xh.setAttribute('x2', xPos.toFixed(1));
        xh.style.display = '';
      }
      const tipEl = document.getElementById(st.tipId);
      if (tipEl) {
        const lines = [`<strong>step ${snapStep}</strong>`];
        for (const s of st.validSeries) {
          let nearest = null, nd = Infinity;
          for (const p of s.pts) {
            const d = Math.abs(p[0] - snapStep);
            if (d < nd) { nd = d; nearest = p; }
          }
          if (nearest && nd <= Math.max(1, (st.maxX - st.minX) * 0.04)) {
            lines.push(`<span style="color:${s.color}">●</span> ${escHtml(s.label)}: ${escHtml(st.fmtY(nearest[1]))}`);
          }
        }
        tipEl.innerHTML = lines.join('<br>');
        tipEl.style.display = 'block';
        const pxLeft = (xPos / st.W) * rect.width;
        tipEl.style.top = '8px';
        if (pxLeft > rect.width * 0.58) {
          tipEl.style.left = Math.max(6, pxLeft - tipEl.offsetWidth - 10) + 'px';
        } else {
          tipEl.style.left = Math.min(rect.width - tipEl.offsetWidth - 6, pxLeft + 10) + 'px';
        }
      }
    };
    const hide = () => {
      const xh = document.getElementById('xh_' + svgId);
      if (xh) xh.style.display = 'none';
      const tipEl = document.getElementById(tipId);
      if (tipEl) tipEl.style.display = 'none';
    };
    svg.addEventListener('mousemove', e => handleMove(e.clientX));
    svg.addEventListener('touchmove', e => { if (e.touches[0]) handleMove(e.touches[0].clientX); }, { passive: true });
    svg.addEventListener('mouseleave', hide);
    svg.addEventListener('touchend', hide);
  }
}

function renderLossChart() {
  const trains = window._lastTrains || [];
  const rawPts = trains.filter(r => r.loss !== undefined).map(r => [r.step, Number(r.loss)]);
  const w = window._emaWindow || 0;
  const emaPts = computeEma(rawPts, w);
  const series = [];
  if (w > 0 && rawPts.length >= 2) {
    series.push({ label: 'Loss (Raw)', pts: rawPts, color: '#e4e4e7', width: 1.3, opacity: 0.28, area: false });
    series.push({ label: `Loss (EMA ${w})`, pts: emaPts, color: '#f4f4f5', width: 2.3, opacity: 1.0, area: true });
  } else {
    series.push({ label: 'Loss', pts: rawPts, color: '#f4f4f5', width: 2.1, opacity: 1.0, area: true });
  }
  drawMultiChart('lossChart', 'lossTip', 'lossRange', series, { fmtY: v => v.toFixed(4) });
  const statsEl = document.getElementById('lossStats');
  if (statsEl) {
    if (!rawPts.length) {
      statsEl.textContent = '';
    } else {
      const ys = rawPts.map(p => p[1]);
      const latest = ys[ys.length - 1];
      const emaVal = emaPts.length ? emaPts[emaPts.length - 1][1] : latest;
      statsEl.textContent = `Latest: ${latest.toFixed(4)}  ·  EMA${w || 1}: ${emaVal.toFixed(4)}  ·  Min: ${Math.min(...ys).toFixed(4)}  ·  Max: ${Math.max(...ys).toFixed(4)}`;
    }
  }
}

function renderTauChart() {
  const trains = window._lastTrains || [];
  const evals = window._lastEvals || [];
  const mode = window._tauView || 'overlay';
  const w = window._emaWindow || 0;
  const hasSampling = evals.some(r => r.sampling_tau !== undefined);
  const hasGreedy = evals.some(r => r.greedy_tau !== undefined);
  document.getElementById('pillSampling').style.display = hasSampling ? '' : 'none';
  document.getElementById('pillGreedy').style.display = hasGreedy ? '' : 'none';

  const ev0 = evals.find(r => r.step === 0) || (evals.length ? evals[0] : null);
  const baseSampling = ev0 && ev0.sampling_tau !== undefined ? Number(ev0.sampling_tau) : null;

  const series = [];
  const legendItems = [];
  let refLine = null, refLabel = '';

  if (mode === 'overlay') {
    const trPts = trains.filter(r => r.mean_tau !== undefined).map(r => [r.step, Number(r.mean_tau)]);
    if (trPts.length) {
      if (w > 0 && trPts.length >= 2) {
        series.push({ label: 'Train τ (Raw)', pts: trPts, color: '#34d399', width: 1.2, opacity: 0.25 });
        series.push({ label: `Train τ (EMA ${w})`, pts: computeEma(trPts, w), color: '#34d399', width: 2.1, opacity: 0.95 });
      } else {
        series.push({ label: 'Train τ', pts: trPts, color: '#34d399', width: 2.0, opacity: 0.95 });
      }
      legendItems.push(['#34d399', w > 0 ? `Train τ (EMA ${w})` : 'Train τ']);
    }
    if (hasSampling) {
      const sPts = evals.filter(r => r.sampling_tau !== undefined).map(r => [r.step, Number(r.sampling_tau)]);
      series.push({ label: 'Sampling Val τ', pts: sPts, color: '#38bdf8', width: 2.3, markers: true, markerR: 3.8 });
      legendItems.push(['#38bdf8', 'Sampling Val τ']);
    }
    if (hasGreedy) {
      const gPts = evals.filter(r => r.greedy_tau !== undefined).map(r => [r.step, Number(r.greedy_tau)]);
      series.push({ label: 'Greedy Val τ', pts: gPts, color: '#fbbf24', width: 1.8, dash: '5 3', markers: true, markerR: 3.1 });
      legendItems.push(['#fbbf24', 'Greedy Val τ']);
    }
    if (baseSampling !== null) {
      refLine = baseSampling;
      refLabel = `Step 0 Base ${baseSampling.toFixed(3)}`;
    }
  } else if (mode === 'train') {
    const pts = trains.filter(r => r.mean_tau !== undefined).map(r => [r.step, Number(r.mean_tau)]);
    if (w > 0 && pts.length >= 2) {
      series.push({ label: 'Train τ (Raw)', pts, color: '#34d399', width: 1.2, opacity: 0.25 });
      series.push({ label: `Train τ (EMA ${w})`, pts: computeEma(pts, w), color: '#34d399', width: 2.2, area: true });
    } else {
      series.push({ label: 'Train τ', pts, color: '#34d399', width: 2.2, area: true });
    }
    legendItems.push(['#34d399', 'Train τ']);
  } else if (mode === 'sampling') {
    const pts = evals.filter(r => r.sampling_tau !== undefined).map(r => [r.step, Number(r.sampling_tau)]);
    series.push({ label: 'Sampling Val τ', pts, color: '#38bdf8', width: 2.4, area: true, markers: true, markerR: 4 });
    legendItems.push(['#38bdf8', 'Sampling Val τ']);
    if (baseSampling !== null) { refLine = baseSampling; refLabel = `Base ${baseSampling.toFixed(3)}`; }
  } else if (mode === 'greedy') {
    const pts = evals.filter(r => r.greedy_tau !== undefined).map(r => [r.step, Number(r.greedy_tau)]);
    series.push({ label: 'Greedy Val τ', pts, color: '#fbbf24', width: 2.3, area: true, markers: true, markerR: 4 });
    legendItems.push(['#fbbf24', 'Greedy Val τ']);
  } else if (mode === 'eval') {
    const pts = evals.map(r => [r.step, Number(r.sampling_tau ?? r.greedy_tau ?? r.mean_tau)]);
    series.push({ label: 'Val τ', pts, color: '#f4f4f5', width: 2.3, area: true, markers: true, markerR: 4 });
    legendItems.push(['#f4f4f5', 'Val τ']);
  } else {
    const evalDom = evals.filter(r => r.domain_sampling_tau && r.domain_sampling_tau[mode] !== undefined)
      .map(r => [r.step, Number(r.domain_sampling_tau[mode])]);
    const trDom = trains.filter(r => r.domain_tau && r.domain_tau[mode] !== undefined)
      .map(r => [r.step, Number(r.domain_tau[mode])]);
    if (trDom.length) {
      series.push({ label: `${mode.toUpperCase()} Train`, pts: w > 0 && trDom.length >= 2 ? computeEma(trDom, w) : trDom, color: '#34d399', width: 1.8, opacity: 0.75 });
      legendItems.push(['#34d399', `${mode.toUpperCase()} Train`]);
    }
    if (evalDom.length) {
      series.push({ label: `${mode.toUpperCase()} Sampling Val`, pts: evalDom, color: '#38bdf8', width: 2.3, markers: true, markerR: 3.8 });
      legendItems.push(['#38bdf8', `${mode.toUpperCase()} Sampling Val`]);
      refLine = evalDom[0][1];
      refLabel = `Base ${evalDom[0][1].toFixed(3)}`;
    }
  }

  drawMultiChart('tauChart', 'tauTip', 'tauRange', series, { fmtY: v => v.toFixed(3), refLine, refLabel });

  const legEl = document.getElementById('tauLegend');
  if (legEl) {
    legEl.innerHTML = legendItems.map(([c, lbl]) => `<span class="leg-item"><span class="leg-sw" style="background:${c}"></span>${escHtml(lbl)}</span>`).join('');
  }

  const latestEv = evals.length ? evals[evals.length - 1] : null;
  const latestTr = trains.length ? trains[trains.length - 1] : null;
  const dt = (latestEv && latestEv.domain_sampling_tau) || (latestEv && latestEv.domain_tau) || (latestTr && latestTr.domain_tau) || null;
  const lbl = (latestEv && latestEv.domain_sampling_tau) ? 'Sampling Val' : ((latestEv && latestEv.domain_tau) ? 'Val' : 'Train');
  const sumEl = document.getElementById('domSummary');
  if (sumEl) {
    const parts = [];
    if (dt) {
      parts.push(`${lbl} τ — ` + Object.entries(dt).map(([k, v]) => `${k.toUpperCase()}: ${Number(v).toFixed(3)}`).join(' · '));
    }
    if (latestEv && latestEv.sampling_tau !== undefined && ev0 && ev0.sampling_tau !== undefined) {
      const d = Number(latestEv.sampling_tau) - Number(ev0.sampling_tau);
      parts.push(`vs Step 0: ${d >= 0 ? '+' : ''}${d.toFixed(4)}`);
    }
    if (latestEv && latestEv.oracle_greedy_tau !== undefined) {
      parts.push(`Greedy: ${Number(latestEv.greedy_tau).toFixed(3)} / Oracle: ${Number(latestEv.oracle_greedy_tau).toFixed(3)}`);
    }
    sumEl.textContent = parts.join('  |  ');
  }
}

function renderDiagChart() {
  const trains = window._lastTrains || [];
  const mode = window._diagView || 'grad_norm';
  const w = window._emaWindow || 0;
  const rawPts = trains.filter(r => r[mode] !== undefined && r[mode] !== null).map(r => [r.step, Number(r[mode])]);
  const colorMap = {
    grad_norm: '#f59e0b',
    lr: '#38bdf8',
    tok_per_sec: '#34d399',
    teacher_tok_per_sec: '#a78bfa',
    vram_gb: '#f472b6',
  };
  const labelMap = {
    grad_norm: 'Grad Norm',
    lr: 'Learning Rate',
    tok_per_sec: 'Draft tok/s',
    teacher_tok_per_sec: 'Teacher tok/s',
    vram_gb: 'VRAM (GB)',
  };
  const c = colorMap[mode] || '#e4e4e7';
  const fmtY = mode === 'lr' ? (v => v.toExponential(2)) : (mode.includes('tok_per_sec') ? (v => v.toFixed(0)) : (v => v.toFixed(2)));
  const series = [];
  if (w > 0 && rawPts.length >= 2 && mode !== 'lr' && mode !== 'vram_gb') {
    series.push({ label: `${labelMap[mode]} (Raw)`, pts: rawPts, color: c, width: 1.2, opacity: 0.25 });
    series.push({ label: `${labelMap[mode]} (EMA ${w})`, pts: computeEma(rawPts, w), color: c, width: 2.1, area: true });
  } else {
    series.push({ label: labelMap[mode] || mode, pts: rawPts, color: c, width: 2.1, area: true });
  }
  drawMultiChart('diagChart', 'diagTip', 'diagRange', series, { fmtY });

  const sumEl = document.getElementById('diagSummary');
  if (sumEl) {
    const skippedCount = trains.filter(r => r.skipped_step).length;
    if (!rawPts.length) {
      sumEl.textContent = '';
    } else {
      const ys = rawPts.map(p => p[1]);
      const latest = ys[ys.length - 1];
      sumEl.textContent = `Latest: ${fmtY(latest)}  ·  Min: ${fmtY(Math.min(...ys))}  ·  Max: ${fmtY(Math.max(...ys))}  ·  Skipped steps (NaN/Inf): ${skippedCount}`;
    }
  }
}

function renderAllCharts() {
  renderLossChart();
  renderTauChart();
  renderDiagChart();
}

function renderSlotBars(data) {
  const rows = data.rows || [];
  const trains = rows.filter(r => r.phase === 'train' && r.step > 0);
  const evals = rows.filter(r => r.phase === 'eval');
  const latestEv = evals.length ? evals[evals.length - 1] : null;
  const latestTr = trains.length ? trains[trains.length - 1] : null;
  const mode = window._slotMode || 'sampling';

  let slots = null;
  let metaTxt = '-';
  if (mode === 'sampling' && latestEv && latestEv.sampling_slot_acc) {
    slots = latestEv.sampling_slot_acc;
    metaTxt = `Step ${latestEv.step} · mass=${latestEv.shortlist_mass !== undefined ? (latestEv.shortlist_mass * 100).toFixed(2) + '%' : '-'}`;
  } else if (mode === 'greedy' && latestEv && latestEv.greedy_slot_acc) {
    slots = latestEv.greedy_slot_acc;
    metaTxt = `Step ${latestEv.step} · oracle=${latestEv.oracle_greedy_tau !== undefined ? latestEv.oracle_greedy_tau.toFixed(3) : '-'}`;
  } else if (latestTr && latestTr.slot_acc) {
    slots = latestTr.slot_acc;
    metaTxt = `Train Step ${latestTr.step}`;
  } else if (latestEv && latestEv.slot_acc) {
    slots = latestEv.slot_acc;
    metaTxt = `Eval Step ${latestEv.step}`;
  }

  document.getElementById('slotMeta').textContent = metaTxt;
  if (slots) {
    document.getElementById('slotBars').innerHTML = slots.map((v, i) =>
      `<div class="bar-col"><div class="bar-val">${(v * 100).toFixed(1)}%</div>` +
      `<div class="bar-track"><div class="bar" style="height:${Math.max(4, v * 100)}%"></div></div>` +
      `<div class="bar-lbl">S${i + 1}</div></div>`
    ).join('');
  } else {
    document.getElementById('slotBars').innerHTML = '<div class="hero-sub">学習開始後に表示されます</div>';
  }
}

function renderHistoryTable(rows) {
  const filtered = window._histFilter === 'eval' ? rows.filter(r => r.phase === 'eval') : rows;
  document.getElementById('histBody').innerHTML = filtered.slice(-30).reverse().map(r => {
    const sMode = (r.phase === 'eval' && r.sampling_tau !== undefined);
    const gMode = !sMode && (r.phase === 'eval' && r.greedy_tau !== undefined);
    const tauDisp = sMode
      ? `${Number(r.sampling_tau).toFixed(3)} (s)`
      : (gMode ? `${Number(r.greedy_tau).toFixed(3)} (g)` : (r.mean_tau?.toFixed?.(3) ?? '-'));
    const slotsArr = sMode && r.sampling_slot_acc ? r.sampling_slot_acc : (gMode && r.greedy_slot_acc ? r.greedy_slot_acc : r.slot_acc);
    const seenM = r.total_teacher_m_tok !== undefined ? Number(r.total_teacher_m_tok).toFixed(2) + 'M' : '-';
    return `<tr><td>${r.step ?? '-'}</td><td>${escHtml(r.phase ?? '-')}</td>` +
      `<td>${r.loss?.toFixed?.(4) ?? '-'}</td>` +
      `<td>${r.grad_norm?.toFixed?.(2) ?? '-'}</td>` +
      `<td>${tauDisp}</td>` +
      `<td>${slotsArr ? slotsArr.map(x => (x * 100).toFixed(0)).join('/') : '-'}</td>` +
      `<td>${r.tok_per_sec?.toFixed?.(0) ?? '-'}</td>` +
      `<td>${seenM}</td></tr>`;
  }).join('');
}

function urlBase64ToUint8Array(base64String) {
  const padding = '='.repeat((4 - base64String.length % 4) % 4);
  const base64 = (base64String + padding).replace(/-/g, '+').replace(/_/g, '/');
  const raw = atob(base64);
  const out = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; ++i) out[i] = raw.charCodeAt(i);
  return out;
}

async function initServiceWorker() {
  if ('serviceWorker' in navigator) {
    try { swReg = await navigator.serviceWorker.register('/sw.js'); } catch (e) {}
  }
  updatePwaDiagnostics();
}

async function updatePwaDiagnostics() {
  const isHttps = location.protocol === 'https:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1';
  const isStandalone = window.navigator.standalone === true || window.matchMedia('(display-mode: standalone)').matches;
  const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent);
  document.getElementById('iosInstallGuide').style.display = (isIOS && !isStandalone) ? 'block' : 'none';
  document.getElementById('chkHttps').innerHTML = isHttps ? '<span class="st-ok">OK</span>' : '<span class="st-ng">HTTP</span>';
  document.getElementById('chkStandalone').innerHTML = isStandalone ? '<span class="st-ok">OK</span>' : '<span class="st-ng">Browser Tab</span>';
  document.getElementById('chkSw').innerHTML = swReg ? '<span class="st-ok">Active</span>' : '<span class="st-ng">Inactive</span>';
  let permText = '非対応', ok = false;
  if ('Notification' in window && 'PushManager' in window && swReg) {
    const sub = await swReg.pushManager.getSubscription();
    if (Notification.permission === 'granted' && sub) { permText = '購読済み'; ok = true; }
    else if (Notification.permission === 'denied') { permText = 'ブロック中'; }
    else { permText = '未登録'; }
  }
  document.getElementById('chkPerm').innerHTML = ok ? `<span class="st-ok">${permText}</span>` : `<span class="st-ng">${permText}</span>`;
}

async function enablePush() {
  const msg = document.getElementById('pushMsg');
  msg.className = 'toast';
  msg.textContent = '通知を有効化しています...';
  try {
    if (!('Notification' in window) || !('PushManager' in window)) {
      msg.className = 'toast err';
      msg.textContent = 'iOS では共有メニューからホーム画面に追加し、追加したアイコンから開いて実行してください。';
      return;
    }
    if (!swReg) swReg = await navigator.serviceWorker.register('/sw.js');
    await navigator.serviceWorker.ready;
    const perm = await Notification.requestPermission();
    if (perm !== 'granted') {
      msg.className = 'toast err';
      msg.textContent = '通知が許可されませんでした (' + perm + ')';
      updatePwaDiagnostics();
      return;
    }
    const keyRes = await fetch(apiUrl('/api/push/vapid-key'));
    const { public_key } = await keyRes.json();
    let sub = await swReg.pushManager.getSubscription();
    if (!sub) {
      sub = await swReg.pushManager.subscribe({
        userVisibleOnly: true,
        applicationServerKey: urlBase64ToUint8Array(public_key),
      });
    }
    const saveRes = await fetch(apiUrl('/api/push/subscribe'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(sub.toJSON()),
    });
    const d = await saveRes.json();
    msg.textContent = `購読を登録しました（登録端末: ${d.count}）。テスト送信で動作を確認できます。`;
    updatePwaDiagnostics();
    refresh();
  } catch (e) {
    msg.className = 'toast err';
    msg.textContent = 'エラー: ' + e;
  }
}

async function clearAllPush() {
  if (!confirm('登録されている全端末のプッシュ通知を解除しますか？')) return;
  const msg = document.getElementById('pushMsg');
  msg.className = 'toast';
  msg.textContent = '全端末の通知登録を解除しています...';
  try {
    if (swReg && swReg.pushManager) {
      const sub = await swReg.pushManager.getSubscription();
      if (sub) await sub.unsubscribe().catch(() => {});
    }
    const res = await fetch(apiUrl('/api/push/clear-all'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
    });
    const j = await res.json();
    document.getElementById('subCount').textContent = '登録端末: 0';
    msg.textContent = `全端末（${j.cleared || 0} 件）の通知登録を解除しました`;
    updatePwaDiagnostics();
  } catch (e) {
    msg.className = 'toast err';
    msg.textContent = '解除エラー: ' + e;
  }
}

async function sendTestPush() {
  const msg = document.getElementById('pushMsg');
  msg.className = 'toast';
  msg.textContent = 'テスト通知を送信中...';
  try {
    const res = await fetch(apiUrl('/api/push/test'), { method: 'POST' });
    const d = await res.json();
    if (d.sent > 0) {
      msg.textContent = `送信完了（${d.sent} 台）。通知バナーを確認してください。`;
    } else {
      msg.className = 'toast err';
      msg.textContent = d.message || ('送信失敗: ' + JSON.stringify(d.errors || d));
    }
  } catch (e) {
    msg.className = 'toast err';
    msg.textContent = '通信エラー: ' + e;
  }
}

async function savePrefs() {
  const prefs = {
    compile_start: document.getElementById('pref_compile_start').checked,
    first_step: document.getElementById('pref_first_step').checked,
    train_done: document.getElementById('pref_train_done').checked,
    train_error: document.getElementById('pref_train_error').checked,
    checkpoint: document.getElementById('pref_checkpoint').checked,
  };
  await fetch(apiUrl('/api/push/prefs'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(prefs),
  });
}

async function manualSync() {
  const msg = document.getElementById('syncMsg');
  if (msg) { msg.className = 'toast'; msg.textContent = 'Modal Volume と同期中...'; }
  try {
    const res = await fetch(apiUrl('/api/sync'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ run: selectedRun }),
    });
    const d = await res.json();
    if (msg) {
      msg.className = d.ok ? 'toast' : 'toast err';
      msg.textContent = d.ok ? `同期完了 (${d.run || selectedRun})` : (d.error || '同期失敗');
    }
    await refresh();
  } catch (e) {
    if (msg) { msg.className = 'toast err'; msg.textContent = '同期エラー: ' + e; }
  }
}

async function sendControl(action) {
  if (action === 'graceful_stop' && !confirm('Modal コンテナ上に STOP ファイルを作成し、現在のステップ完了後に安全停止しますか？')) return;
  if (action === 'force_stop' && !confirm('Modal App を強制停止 (modal app stop) しますか？')) return;
  const msg = document.getElementById('ctrlMsg');
  msg.className = 'toast';
  msg.textContent = '送信中...';
  try {
    const res = await fetch(apiUrl('/api/control'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ run: selectedRun, action })
    });
    const d = await res.json();
    msg.className = d.ok ? 'toast' : 'toast err';
    msg.textContent = d.message || JSON.stringify(d);
    refresh();
  } catch (e) {
    msg.className = 'toast err';
    msg.textContent = '通信エラー: ' + e;
  }
}

let prefsLoaded = false;
async function refresh() {
  try {
    const res = await fetch(apiUrl(`/api/state?run=${encodeURIComponent(selectedRun)}`));
    if (res.status === 401) {
      document.getElementById('runTitle').textContent = '認証エラー（?token=... 付き URL で開いてください）';
      return;
    }
    const data = await res.json();
    window._lastState = data;

    const sel = document.getElementById('runSelect');
    const runs = data.runs || [];
    if (runs.length && (sel.options.length !== runs.length || ![...sel.options].every((o, i) => o.value === runs[i]))) {
      sel.innerHTML = runs.map(r => `<option value="${escHtml(r)}">${escHtml(r)}</option>`).join('');
    }
    if (data.run) { selectedRun = data.run; sel.value = data.run; }

    document.getElementById('subCount').textContent = `登録端末: ${data.push_subscribers ?? 0}`;
    if (!prefsLoaded && data.notify_prefs) {
      prefsLoaded = true;
      for (const [k, v] of Object.entries(data.notify_prefs)) {
        const el = document.getElementById('pref_' + k);
        if (el) el.checked = !!v;
      }
    }

    const mi = data.modal_info || {};
    if (mi.last_sync_ts) lastSyncTs = Number(mi.last_sync_ts);

    const meta = data.meta || {};
    const rows = data.rows || [];
    const trainMap = new Map();
    for (const r of rows) { if (r.phase === 'train' && r.step > 0) trainMap.set(r.step, r); }
    const trains = [...trainMap.values()].sort((a, b) => a.step - b.step);
    const evals = rows.filter(r => r.phase === 'eval').sort((a, b) => (a.step || 0) - (b.step || 0));
    const last = rows.length ? rows[rows.length - 1] : {};
    const cur = trains.length ? trains[trains.length - 1] : last;

    const ph = data.stop_requested ? 'stop_requested' : (last.phase || data.phase_override || 'waiting');
    const phEl = document.getElementById('phasePill');
    phEl.textContent = ph;
    phEl.className = 'phase-pill ' + (ph === 'コンパイル中' || ph === '起動準備中' ? 'stopping' : ph);
    const dot = document.getElementById('liveDot');
    dot.className = ph === 'done' || !mi.active_app_id ? 'dot idle' : (ph === 'stop_requested' || ph === 'stopping' || ph === 'コンパイル中' ? 'dot warn' : 'dot');

    document.getElementById('runTitle').textContent = `${data.run || meta.run_id || 'ランなし'}${meta.gpu_name ? ' · ' + meta.gpu_name : ''}`;
    const subParts = [];
    if (mi.active_app_id && (data.run === mi.active_run_id || !mi.active_run_id)) subParts.push(`App: ${mi.active_app_id}`);
    if (mi.active_container_id && (data.run === mi.active_run_id || !mi.active_run_id)) subParts.push(`Container: ${mi.active_container_id}`);
    subParts.push(`Vol: ${mi.volume_name || '-'}`);
    if (meta.lr !== undefined) subParts.push(`lr=${meta.lr}`);
    if (meta.seed !== undefined) subParts.push(`seed=${meta.seed}`);
    document.getElementById('runSub').textContent = subParts.join(' · ');

    const linkParts = [];
    if (mi.active_app_url) linkParts.push(`<a href="${escHtml(mi.active_app_url)}" target="_blank" rel="noopener">Modal App ↗</a>`);
    if (mi.volume_dashboard_url) linkParts.push(`<a href="${escHtml(mi.volume_dashboard_url)}" target="_blank" rel="noopener">Volume ↗</a>`);
    document.getElementById('heroLinks').innerHTML = linkParts.join('<br>');

    const badges = [];
    if (mi.active_app_id && data.run === mi.active_run_id) badges.push(`<span class="badge live">${escHtml(mi.active_app_state || 'active')}</span>`);
    if (meta.loss_mode) badges.push(`<span class="badge">loss=${escHtml(meta.loss_mode)}</span>`);
    if (meta.fp8_teacher) badges.push(`<span class="badge">FP8 Teacher (${escHtml(meta.fp8_teacher_granularity_used || meta.fp8_teacher_granularity || 'on')})</span>`);
    if (meta.fp8_drafter) badges.push(`<span class="badge">FP8 Drafter</span>`);
    if (meta.optimizer_precision) badges.push(`<span class="badge">${escHtml(meta.optimizer_precision)}</span>`);
    if (meta.select_metric) badges.push(`<span class="badge">select=${escHtml(meta.select_metric)}</span>`);
    if (meta.ja_think_hf_id) badges.push(`<span class="badge">${escHtml(meta.ja_think_hf_id)}</span>`);
    document.getElementById('cfgBadges').innerHTML = badges.join('');

    const step = cur.step ?? 0, total = cur.total_steps ?? meta.total_steps ?? meta.steps ?? 0;
    const pct = total > 0 ? Math.min(100, (step / total) * 100) : 0;
    document.getElementById('stepText').textContent = `Step ${step} / ${total || '?'} (${pct.toFixed(1)}%)`;
    document.getElementById('progFill').style.width = `${pct}%`;

    let eta = '-', remSec = null, medDt = null;
    if (step > 0 && total > step && trains.length >= 2) {
      const startIdx = Math.max(1, trains.length - 40);
      const stepDts = [];
      for (let i = startIdx; i < trains.length; i++) {
        const ds1 = (trains[i].step ?? 0) - (trains[i - 1].step ?? 0);
        const dt1 = (trains[i].elapsed_sec ?? 0) - (trains[i - 1].elapsed_sec ?? 0);
        if (ds1 > 0 && dt1 > 0) stepDts.push(dt1 / ds1);
      }
      if (stepDts.length > 0) {
        stepDts.sort((a, b) => a - b);
        medDt = stepDts[Math.floor(stepDts.length / 2)];
        remSec = medDt * (total - step);
        const fin = new Date(Date.now() + remSec * 1000);
        const hh = String(fin.getHours()).padStart(2, '0');
        const mm = String(fin.getMinutes()).padStart(2, '0');
        eta = `${fmtSec(remSec)} (${hh}:${mm}頃)`;
      }
    }
    document.getElementById('etaText').textContent = `残り目安: ${eta}`;

    const lossPts = trains.filter(r => r.loss !== undefined).map(r => [r.step, Number(r.loss)]);
    const emaLoss = computeEma(lossPts, window._emaWindow || 10);
    const latestLoss = cur.loss !== undefined ? Number(cur.loss) : null;
    const latestEmaLoss = emaLoss.length ? emaLoss[emaLoss.length - 1][1] : null;
    document.getElementById('loss').textContent = latestLoss !== null ? latestLoss.toFixed(4) : '-';
    document.getElementById('lossSub').textContent = latestEmaLoss !== null ? `EMA${window._emaWindow || 10}: ${latestEmaLoss.toFixed(4)}` : '-';

    const ev0 = evals.find(e => e.step === 0) || (evals.length ? evals[0] : null);
    const latestEv = evals.length ? evals[evals.length - 1] : null;
    document.getElementById('tau').textContent = cur.mean_tau !== undefined ? Number(cur.mean_tau).toFixed(3) : '-';
    document.getElementById('tauSub').textContent = latestEv && latestEv.sampling_tau !== undefined
      ? `Latest Val (step ${latestEv.step}): ${Number(latestEv.sampling_tau).toFixed(3)}`
      : '-';

    const hasSampling = evals.some(e => e.sampling_tau !== undefined);
    const hasGreedy = !hasSampling && evals.some(e => e.greedy_tau !== undefined);
    document.getElementById('lblBestTau').textContent = hasSampling ? 'Best Sampling τ' : (hasGreedy ? 'Best Greedy τ' : 'Best Val τ');
    const evalVals = evals.map(e => ({
      step: e.step,
      val: hasSampling ? (e.sampling_tau ?? e.mean_tau) : (hasGreedy ? (e.greedy_tau ?? e.mean_tau) : e.mean_tau)
    })).filter(x => x.val !== undefined && x.val !== null);
    let bestObj = null;
    for (const x of evalVals) { if (!bestObj || x.val > bestObj.val) bestObj = x; }
    document.getElementById('bestTau').textContent = bestObj ? Number(bestObj.val).toFixed(3) : (last.best_tau ? Number(last.best_tau).toFixed(3) : '-');
    if (bestObj && ev0 && ev0.sampling_tau !== undefined) {
      const diff = bestObj.val - Number(ev0.sampling_tau);
      document.getElementById('bestTauSub').textContent = `Step ${bestObj.step} (vs Base ${diff >= 0 ? '+' : ''}${diff.toFixed(4)})`;
    } else {
      document.getElementById('bestTauSub').textContent = bestObj ? `at Step ${bestObj.step}` : '-';
    }

    document.getElementById('tps').textContent = cur.tok_per_sec !== undefined ? Number(cur.tok_per_sec).toFixed(0) : '-';
    const seenTok = cur.total_teacher_m_tok ?? latestEv?.total_teacher_m_tok;
    document.getElementById('tpsSub').textContent = seenTok !== undefined ? `Seen: ${Number(seenTok).toFixed(2)}M tok` : '-';

    document.getElementById('vram').textContent = cur.vram_gb !== undefined ? Number(cur.vram_gb).toFixed(1) : '-';
    document.getElementById('vramSub').textContent = cur.peak_vram_gb !== undefined ? `Peak: ${Number(cur.peak_vram_gb).toFixed(1)} GB` : '-';

    const elapsedSec = last.elapsed_sec ?? cur.elapsed_sec ?? 0;
    const rate = Number(mi.gpu_usd_per_hr || 3.48);
    const curUsd = (elapsedSec / 3600) * rate;
    const projTotalUsd = remSec !== null ? ((elapsedSec + remSec) / 3600) * rate : null;
    document.getElementById('elapsed').textContent = fmtSec(elapsedSec);
    document.getElementById('costSub').textContent = `$${curUsd.toFixed(2)}${projTotalUsd !== null ? ` / est $${projTotalUsd.toFixed(2)}` : ''} ($${rate.toFixed(2)}/h)`;
    document.getElementById('lastUpd').textContent = new Date().toLocaleTimeString();

    // Charts top strip
    document.getElementById('stStep').textContent = `${step} / ${total || '?'}`;
    document.getElementById('stLoss').textContent = `${latestLoss !== null ? latestLoss.toFixed(4) : '-'} / ${latestEmaLoss !== null ? latestEmaLoss.toFixed(4) : '-'}`;
    document.getElementById('stTrainTau').textContent = cur.mean_tau !== undefined ? Number(cur.mean_tau).toFixed(3) : '-';
    document.getElementById('stValTau').textContent = `${latestEv?.sampling_tau !== undefined ? Number(latestEv.sampling_tau).toFixed(3) : '-'} / ${bestObj ? Number(bestObj.val).toFixed(3) : '-'}`;
    document.getElementById('stEtaCost').textContent = `${eta} · $${curUsd.toFixed(2)}`;
    document.getElementById('chartPtsInfo').textContent = `train ${trains.length} pts · eval ${evals.length} pts`;

    // Domain comparison cards
    const domEl = document.getElementById('domGrid');
    const domSrc = (latestEv && (latestEv.domain_sampling_tau || latestEv.domain_tau)) || (cur && cur.domain_tau) || null;
    const baseDom = (ev0 && (ev0.domain_sampling_tau || ev0.domain_tau)) || null;
    if (domSrc && domEl) {
      domEl.innerHTML = ['math', 'code', 'en', 'ja'].filter(k => domSrc[k] !== undefined).map(k => {
        const v = Number(domSrc[k]);
        const b = baseDom && baseDom[k] !== undefined ? Number(baseDom[k]) : null;
        const d = b !== null ? v - b : null;
        const cls = d === null ? '' : (d >= 0 ? 'delta-pos' : 'delta-neg');
        const dTxt = d !== null ? `${d >= 0 ? '+' : ''}${d.toFixed(4)} vs Step 0` : 'Train/Current';
        return `<div class="dom-box"><div class="dom-k">${k}</div><div class="dom-v">${v.toFixed(3)}</div><div class="dom-d ${cls}">${dTxt}</div></div>`;
      }).join('');
    } else if (domEl) {
      domEl.innerHTML = '<div class="hero-sub">評価データ待機中...</div>';
    }

    window._lastTrains = trains;
    window._lastEvals = evals;
    renderAllCharts();
    renderSlotBars(data);
    renderHistoryTable(rows);

    const logEl = document.getElementById('logText');
    logEl.textContent = data.log_tail || '(ログ待機中...)';
    const logBadge = document.getElementById('logSourceBadge');
    if (logBadge) {
      const isLive = data.log_source === 'modal_live';
      logBadge.textContent = isLive ? 'Modal Live Stream' : 'Volume train.log';
      logBadge.className = 'badge' + (isLive ? ' live' : '');
    }
    if (document.getElementById('autoScroll').checked) logEl.scrollTop = logEl.scrollHeight;

    // Settings Modal Connection
    document.getElementById('setVol').innerHTML = mi.volume_dashboard_url
      ? `<a href="${escHtml(mi.volume_dashboard_url)}" target="_blank" rel="noopener">${escHtml(mi.volume_name || '-')} ↗</a>`
      : escHtml(mi.volume_name || '-');
    document.getElementById('setApp').innerHTML = mi.active_app_id
      ? `<a href="${escHtml(mi.active_app_url || '#')}" target="_blank" rel="noopener">${escHtml(mi.active_app_id)} (${escHtml(mi.active_app_state || 'active')}) ↗</a>`
      : '<span class="st-ng">停止中</span>';
    document.getElementById('setCtr').textContent = mi.active_container_id || '-';
    document.getElementById('setSync').innerHTML = mi.sync_error
      ? `<span class="st-ng">${escHtml(mi.sync_error)}</span>`
      : `<span class="st-ok">OK</span> (${mi.last_sync_ts ? new Date(mi.last_sync_ts * 1000).toLocaleTimeString() : '-'})`;
  } catch (e) {}
}

switchTab(params.get('tab') || 'home');
initServiceWorker();
refresh();
setInterval(refresh, 2500);
</script>
</body>
</html>
"""


def render_html(token: str) -> str:
    """Render the Modal WebUI HTML page safely without f-string brace conflicts."""
    return (
        _HTML_TEMPLATE.replace("__TOKEN_URL__", token)
        .replace("__TOKEN_JSON__", json.dumps(token))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Modal-native Learning-Curve & Training Monitor WebUI")
    parser.add_argument("--volume", type=str, default="dfly2-phase5")
    parser.add_argument("--runs-prefix", type=str, default="runs")
    parser.add_argument("--app-name", type=str, default="qsa-dfly2-phase5")
    parser.add_argument("--run-id", type=str, default="")
    parser.add_argument("--poll-sec", type=float, default=5.0)
    parser.add_argument("--meta-poll-sec", type=float, default=15.0)
    parser.add_argument("--modal-bin", type=str, default="")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_MIRROR_DIR)
    parser.add_argument("--gpu-usd-per-hr", type=float, default=3.48)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8792)
    parser.add_argument("--token", type=str, default="")
    parser.add_argument("--_volume-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._volume_worker:
        run_volume_worker(args.volume, args.runs_prefix)
        return

    token = args.token or os.environ.get("WEBUI_TOKEN", "") or secrets.token_urlsafe(12)
    vapid = webpush.load_or_create_vapid()
    modal_bin = find_modal_bin(args.modal_bin)
    modal_python = find_modal_python(modal_bin)

    client = ModalVolumeClient(
        volume_name=args.volume,
        runs_prefix=args.runs_prefix,
        app_name=args.app_name,
        cache_dir=args.cache_dir,
        modal_bin=modal_bin,
        modal_python=modal_python,
        gpu_usd_per_hr=args.gpu_usd_per_hr,
    )
    if args.run_id:
        client.set_selected_hint(args.run_id)

    client.sync_once(target_run=args.run_id, include_meta=True)
    streamer = ModalLogStreamer(modal_bin=modal_bin, client=client)
    streamer.start()
    client.start_poller(initial_run=args.run_id, poll_sec=args.poll_sec, meta_poll_sec=args.meta_poll_sec)

    def _cleanup() -> None:
        streamer.close()
        client.close()

    atexit.register(_cleanup)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *a: Any) -> None:
            return

        def _check_token(self, qs: dict[str, list[str]]) -> bool:
            got = (qs.get("token") or [""])[0] or self.headers.get("X-Token", "")
            return secrets.compare_digest(got, token)

        def _send_bytes(
            self,
            code: int,
            ctype: str,
            body: bytes,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            self._send_bytes(code, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)

            if parsed.path == "/sw.js":
                self._send_bytes(200, "application/javascript; charset=utf-8", SW_JS.encode("utf-8"), {"Cache-Control": "no-cache"})
                return
            if parsed.path in ("/favicon.svg", "/favicon.ico"):
                self._send_bytes(200, "image/svg+xml; charset=utf-8", FAVICON_SVG.encode("utf-8"), {"Cache-Control": "no-cache, no-store, must-revalidate"})
                return
            if parsed.path == "/icon-192.png":
                self._send_bytes(200, "image/png", make_icon_png(192), {"Cache-Control": "no-cache, no-store, must-revalidate"})
                return
            if parsed.path == "/icon-512.png":
                self._send_bytes(200, "image/png", make_icon_png(512), {"Cache-Control": "no-cache, no-store, must-revalidate"})
                return

            if not self._check_token(qs):
                self._send_json(401, {"error": "Unauthorized"})
                return

            if parsed.path == "/manifest.webmanifest":
                manifest = {
                    "name": "Modal WebUI",
                    "short_name": "Modal WebUI",
                    "start_url": f"/?token={token}",
                    "scope": "/",
                    "display": "standalone",
                    "background_color": "#09090b",
                    "theme_color": "#09090b",
                    "icons": [
                        {"src": "/icon-192.png?v=4", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
                        {"src": "/icon-512.png?v=4", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
                    ],
                }
                self._send_bytes(200, "application/manifest+json; charset=utf-8", json.dumps(manifest).encode("utf-8"), {"Cache-Control": "no-cache, no-store, must-revalidate"})
                return

            if parsed.path in ("/", "/index.html"):
                self._send_bytes(200, "text/html; charset=utf-8", render_html(token).encode("utf-8"), {"Cache-Control": "no-cache"})
                return

            if parsed.path == "/api/push/vapid-key":
                self._send_json(200, {"public_key": vapid["public_b64u"]})
                return

            if parsed.path == "/api/state":
                runs = client.get_known_runs(extra_run=args.run_id)
                req_run = (qs.get("run") or [""])[0]
                run_name = req_run if req_run in runs else (runs[0] if runs else "")
                if run_name:
                    client.set_selected_hint(run_name)
                    client.ensure_run_synced(run_name)
                modal_info = client.get_modal_info()
                live_tail, live_app_id, live_run_id = streamer.get_tail()
                rdir = client.run_dir(run_name) if (run_name and is_valid_run_id(run_name)) else None
                state = load_run_state(
                    run_id=run_name,
                    rdir=rdir,
                    modal_info=modal_info,
                    live_tail=live_tail,
                    live_app_id=live_app_id,
                    live_run_id=live_run_id,
                    remote_stop_flag=client.is_remote_stop_set(run_name),
                )
                active_run_id = str(modal_info.get("active_run_id") or "")
                if run_name:
                    check_and_notify_events(run_name, active_run_id, state["rows"], state["log_tail"], token)

                self._send_json(
                    200,
                    {
                        "server_now": time.time(),
                        "runs": runs,
                        "run": run_name,
                        "modal_info": modal_info,
                        "meta": state["meta"],
                        "manifest": state["manifest"],
                        "rows": state["rows"],
                        "log_tail": state["log_tail"],
                        "log_source": state["log_source"],
                        "stop_requested": state["stop_requested"],
                        "phase_override": state["phase_override"],
                        "push_subscribers": len(webpush.load_subscriptions()),
                        "notify_prefs": webpush.load_prefs(),
                    },
                )
                return

            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if not self._check_token(qs):
                self._send_json(401, {"error": "Unauthorized"})
                return

            try:
                raw_len = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length"})
                return
            if raw_len < 0 or raw_len > 65536:
                self._send_json(
                    400,
                    {"error": "Payload exceeds 64 KiB limit" if raw_len > 65536 else "Invalid Content-Length"},
                )
                return
            try:
                raw = self.rfile.read(raw_len).decode("utf-8") if raw_len > 0 else "{}"
                body = json.loads(raw or "{}")
            except (ValueError, json.JSONDecodeError):
                self._send_json(400, {"error": "Invalid JSON body"})
                return
            if not isinstance(body, dict):
                self._send_json(400, {"error": "JSON body must be an object"})
                return

            if parsed.path == "/api/sync":
                req_run = str(body.get("run") or "")
                client.sync_once(target_run=req_run, include_meta=True)
                mi = client.get_modal_info()
                self._send_json(200, {"ok": not bool(mi.get("sync_error")), "run": req_run, "error": mi.get("sync_error", ""), "modal_info": mi})
                return

            if parsed.path == "/api/push/subscribe":
                try:
                    count = webpush.save_subscription(body)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, {"ok": True, "count": count})
                return

            if parsed.path == "/api/push/prefs":
                saved = webpush.save_prefs(body)
                self._send_json(200, {"ok": True, "prefs": saved})
                return

            if parsed.path == "/api/push/clear-all":
                cleared = webpush.clear_all_subscriptions()
                self._send_json(200, {"ok": True, "cleared": cleared, "count": 0})
                return

            if parsed.path == "/api/push/test":
                res = webpush.broadcast_push(
                    title="Modal WebUI",
                    body="iOS PWA プッシュ通知のテスト送信に成功しました。",
                    event="test",
                    url=f"/?token={token}",
                    force=True,
                )
                self._send_json(200, res)
                return

            if parsed.path == "/api/control":
                action = str(body.get("action") or "")
                runs = client.get_known_runs(extra_run=args.run_id)
                run_name = str(body.get("run") or (runs[0] if runs else ""))
                modal_info = client.get_modal_info()
                local_dir = client.run_dir(run_name) if is_valid_run_id(run_name) else None
                code, res = execute_control_action(
                    action=action,
                    run_id=run_name,
                    runs_prefix=args.runs_prefix,
                    modal_info=modal_info,
                    modal_bin=modal_bin,
                    local_run_dir=local_dir,
                )
                if code == 200 and action == "graceful_stop":
                    client.set_remote_stop_flag(run_name, True)
                elif code == 200 and action == "clear_stop":
                    client.set_remote_stop_flag(run_name, False)
                self._send_json(code, res)
                return

            self._send_json(404, {"error": "Not found"})

    server = ThreadingHTTPServer((args.host, args.port), Handler)

    def _on_sig(signum: int, frame: Any) -> None:
        _cleanup()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    print(f"TOKEN={token}", flush=True)
    print(f"VAPID_PUBLIC={vapid['public_b64u']}", flush=True)
    print(f"LOCAL_URL=http://127.0.0.1:{args.port}/?token={token}", flush=True)
    print(f"CHARTS_URL=http://127.0.0.1:{args.port}/?token={token}&tab=charts", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
