"""Reusable mobile-friendly real-time training monitor & control WebUI.

Features:
- Mobile-first responsive dashboard (iPhone / Android / Desktop)
- Shows run metadata (model, paired layers, progress bar, ETA), Loss & tau charts,
  per-slot acceptance bars, and live trailing log output (train.log)
- Multi-run switcher (--runs-root) so the same WebUI can be reused across runs/projects
- Token-protected control actions:
    * Graceful Stop: creates STOP flag so trainer saves final.safetensors + resume_state.pt
    * Force Stop: terminates local PID or stops Colab session (double-confirmed)
- Optional live polling from a running Colab session (--colab-session)

Usage:
  python3 scripts/monitor_webui.py --runs-root ~/projects/qsa-dfly2/runs --host 0.0.0.0 --port 8765
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HTML_PAGE = """<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no" />
<title>Training Monitor</title>
<style>
  :root {
    --bg:#0b0e14; --card:#141923; --card2:#1a2130; --border:#273043;
    --text:#edf1f8; --muted:#8c96ad; --blue:#4da3ff; --green:#34d399;
    --amber:#fbbf24; --red:#f87171;
  }
  * { box-sizing:border-box; }
  body {
    margin:0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background:var(--bg); color:var(--text); padding:12px 12px 28px; max-width:920px; margin-inline:auto;
  }
  .top { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:10px; }
  h1 { margin:0; font-size:17px; font-weight:700; display:flex; align-items:center; gap:8px; }
  .pill { font-size:11px; padding:3px 9px; border-radius:999px; font-weight:600; background:#1e2c45; color:var(--blue); }
  .pill.train { background:#12352c; color:var(--green); }
  .pill.stopping, .pill.stop_requested { background:#3b2d12; color:var(--amber); }
  .pill.done { background:#232838; color:var(--muted); }
  .run-bar { display:flex; gap:8px; margin-bottom:10px; }
  select {
    flex:1; background:var(--card); color:var(--text); border:1px solid var(--border);
    border-radius:10px; padding:10px 12px; font-size:14px;
  }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:12px; margin-bottom:10px; }
  .meta-title { font-size:14px; font-weight:700; margin-bottom:4px; }
  .meta-sub { font-size:12px; color:var(--muted); line-height:1.45; }
  .prog-wrap { margin-top:10px; }
  .prog-row { display:flex; justify-content:space-between; font-size:12px; color:var(--muted); margin-bottom:5px; }
  .prog-bg { height:8px; background:#0d1119; border-radius:999px; overflow:hidden; border:1px solid var(--border); }
  .prog-fill { height:100%; background:linear-gradient(90deg, var(--blue), var(--green)); width:0%; transition:width .3s; }
  .kpis { display:grid; grid-template-columns:repeat(3, 1fr); gap:8px; margin-bottom:10px; }
  .kpi { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:10px; }
  .kpi .k { font-size:11px; color:var(--muted); }
  .kpi .v { font-size:20px; font-weight:700; margin-top:3px; }
  .tabs { display:flex; gap:6px; margin-bottom:10px; }
  .tab {
    flex:1; padding:10px; border-radius:10px; border:1px solid var(--border);
    background:var(--card); color:var(--muted); font-size:13px; font-weight:600; text-align:center; cursor:pointer;
  }
  .tab.active { background:var(--card2); color:var(--text); border-color:var(--blue); }
  .panel { display:none; }
  .panel.active { display:block; }
  svg { width:100%; height:170px; display:block; }
  .bars { display:flex; gap:8px; align-items:flex-end; height:104px; padding-top:8px; }
  .bar-col { flex:1; text-align:center; }
  .bar { background:var(--green); border-radius:5px 5px 0 0; min-height:3px; transition:height .25s; }
  .bar-val { font-size:11px; margin-bottom:3px; font-weight:600; }
  .bar-lbl { font-size:11px; color:var(--muted); margin-top:4px; }
  pre.logbox {
    margin:0; background:#090c11; border:1px solid var(--border); border-radius:10px;
    padding:10px; font-size:11.5px; line-height:1.45; color:#cdd6e6;
    max-height:340px; overflow:auto; white-space:pre-wrap; word-break:break-all;
  }
  table { width:100%; border-collapse:collapse; font-size:11.5px; }
  th, td { text-align:right; padding:6px 5px; border-bottom:1px solid var(--border); }
  th:first-child, td:first-child { text-align:left; }
  .ctrl-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
  button.btn {
    border:none; border-radius:10px; padding:12px 10px; font-size:13px; font-weight:700; cursor:pointer;
    color:#fff; width:100%;
  }
  .btn-warn { background:#b45309; }
  .btn-red { background:#b91c1c; }
  .btn-sub { background:#273043; color:var(--text); padding:8px 10px; font-size:12px; }
  .toast { font-size:12px; color:var(--amber); margin-top:8px; min-height:16px; }
  .foot { text-align:center; font-size:11px; color:var(--muted); margin-top:12px; }
</style>
</head>
<body>
  <div class="top">
    <h1>📊 学習モニター <span id="phase" class="pill">waiting</span></h1>
    <button class="btn btn-sub" style="width:auto" onclick="refresh()">更新</button>
  </div>

  <div class="run-bar">
    <select id="runSelect" onchange="onRunChange()"></select>
  </div>

  <div class="card">
    <div class="meta-title" id="runTitle">読み込み中...</div>
    <div class="meta-sub" id="runSub">-</div>
    <div class="prog-wrap">
      <div class="prog-row"><span id="stepText">Step 0 / 0</span><span id="etaText">ETA -</span></div>
      <div class="prog-bg"><div class="prog-fill" id="progFill"></div></div>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="k">Loss</div><div class="v" id="loss" style="color:var(--blue)">-</div></div>
    <div class="kpi"><div class="k">平均受理長 τ</div><div class="v" id="tau" style="color:var(--green)">-</div></div>
    <div class="kpi"><div class="k">Best τ</div><div class="v" id="bestTau">-</div></div>
    <div class="kpi"><div class="k">速度 (tok/s)</div><div class="v" id="tps">-</div></div>
    <div class="kpi"><div class="k">VRAM (GB)</div><div class="v" id="vram">-</div></div>
    <div class="kpi"><div class="k">経過時間</div><div class="v" id="elapsed">-</div></div>
  </div>

  <div class="tabs">
    <div class="tab active" onclick="showTab('charts', this)">グラフ</div>
    <div class="tab" onclick="showTab('logs', this)">生ログ</div>
    <div class="tab" onclick="showTab('history', this)">履歴</div>
    <div class="tab" onclick="showTab('control', this)">操作・停止</div>
  </div>

  <div id="panel-charts" class="panel active">
    <div class="card"><div class="meta-sub" style="margin-bottom:4px">Loss 推移</div><svg id="lossChart" viewBox="0 0 500 170"></svg></div>
    <div class="card"><div class="meta-sub" style="margin-bottom:4px">平均受理長 τ 推移（高いほど高速）</div><svg id="tauChart" viewBox="0 0 500 170"></svg></div>
    <div class="card">
      <div class="meta-sub">スロット別受理率（Slot 1〜5）</div>
      <div class="bars" id="slotBars"></div>
    </div>
  </div>

  <div id="panel-logs" class="panel">
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
        <span class="meta-sub">リアルタイム出力ログ（末尾 120 行）</span>
        <label style="font-size:12px;color:var(--muted)"><input type="checkbox" id="autoScroll" checked /> 自動追従</label>
      </div>
      <pre class="logbox" id="logText">ログ待機中...</pre>
    </div>
  </div>

  <div id="panel-history" class="panel">
    <div class="card">
      <table><thead><tr><th>Step</th><th>Phase</th><th>Loss</th><th>τ</th><th>Slots</th><th>tok/s</th></tr></thead><tbody id="histBody"></tbody></table>
    </div>
  </div>

  <div id="panel-control" class="panel">
    <div class="card">
      <div class="meta-title">学習の停止・コントロール</div>
      <div class="meta-sub" style="margin-bottom:12px">
        <b>安全に停止</b>：現在のステップ完了後にチェックポイント（final.safetensors / resume_state.pt / manifest.json）を保存して綺麗に終了します。<br/>
        <b>強制停止</b>：ローカルプロセス（または Colab セッション）を即座に終了します。
      </div>
      <div class="ctrl-grid">
        <button class="btn btn-warn" onclick="sendControl('graceful_stop')">⏹ 安全に停止</button>
        <button class="btn btn-red" onclick="sendControl('force_stop')">⛔ 強制停止</button>
      </div>
      <div style="margin-top:8px">
        <button class="btn btn-sub" onclick="sendControl('clear_stop')">STOP フラグを解除</button>
      </div>
      <div class="toast" id="ctrlMsg"></div>
    </div>
  </div>

  <div class="foot" id="footTime">2秒ごとに自動更新中</div>

<script>
const TOKEN = new URLSearchParams(location.search).get('token') || '';
let selectedRun = new URLSearchParams(location.search).get('run') || '';

function apiUrl(path) {
  const sep = path.includes('?') ? '&' : '?';
  return `${path}${sep}token=${encodeURIComponent(TOKEN)}`;
}
function showTab(name, el) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  el.classList.add('active');
  document.getElementById('panel-' + name).classList.add('active');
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
function drawLine(svgId, pts, color) {
  const svg = document.getElementById(svgId);
  if (!pts.length) { svg.innerHTML = '<text x="20" y="90" fill="#8c96ad" font-size="13">データ待ち...</text>'; return; }
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const minX = Math.min(...xs), maxX = Math.max(...xs) || minX + 1;
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const spanY = (maxY - minY) || 1;
  const W = 500, H = 170, pad = 28;
  const toX = x => pad + (x - minX) / Math.max(1e-9, maxX - minX) * (W - 2*pad);
  const toY = y => H - pad - (y - minY) / spanY * (H - 2*pad);
  const d = pts.map((p, i) => (i ? 'L' : 'M') + toX(p[0]).toFixed(1) + ',' + toY(p[1]).toFixed(1)).join(' ');
  svg.innerHTML =
    `<line x1="${pad}" y1="${H-pad}" x2="${W-pad}" y2="${H-pad}" stroke="#273043"/>` +
    `<text x="4" y="${pad+4}" fill="#8c96ad" font-size="11">${maxY.toFixed(3)}</text>` +
    `<text x="4" y="${H-pad}" fill="#8c96ad" font-size="11">${minY.toFixed(3)}</text>` +
    `<path d="${d}" fill="none" stroke="${color}" stroke-width="2.6" stroke-linecap="round"/>`;
}
async function sendControl(action) {
  if (action === 'graceful_stop' && !confirm('現在のステップ終了後にチェックポイントを保存して安全停止しますか？')) return;
  if (action === 'force_stop' && !confirm('本当に強制停止しますか？（進行中ステップは破棄される場合があります）')) return;
  const msg = document.getElementById('ctrlMsg');
  msg.textContent = '送信中...';
  try {
    const res = await fetch(apiUrl('/api/control'), {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({run: selectedRun, action})
    });
    const d = await res.json();
    msg.textContent = d.message || JSON.stringify(d);
    refresh();
  } catch (e) {
    msg.textContent = '通信エラー: ' + e;
  }
}
async function refresh() {
  try {
    const res = await fetch(apiUrl(`/api/state?run=${encodeURIComponent(selectedRun)}`));
    if (res.status === 401) { document.getElementById('runTitle').textContent = '認証エラー（URLの ?token=... を確認してください）'; return; }
    const data = await res.json();
    const sel = document.getElementById('runSelect');
    const runs = data.runs || [];
    if (runs.length && (sel.options.length !== runs.length || ![...sel.options].every((o, i) => o.value === runs[i]))) {
      sel.innerHTML = runs.map(r => `<option value="${r}">${r}</option>`).join('');
    }
    if (data.run) { selectedRun = data.run; sel.value = data.run; }

    const meta = data.meta || {};
    const rows = data.rows || [];
    const trains = rows.filter(r => r.phase === 'train');
    const evals = rows.filter(r => r.phase === 'eval');
    const last = rows.length ? rows[rows.length - 1] : {};
    const cur = trains.length ? trains[trains.length - 1] : last;

    const phEl = document.getElementById('phase');
    const ph = data.stop_requested ? 'stop_requested' : (last.phase || 'waiting');
    phEl.textContent = ph;
    phEl.className = 'pill ' + ph;

    document.getElementById('runTitle').textContent = meta.title || data.run || 'ランなし';
    const layerStr = meta.paired_layers ? `layers=[${meta.paired_layers.join(',')}] γ=${meta.gamma ?? 5}` : '';
    const colabStr = data.colab_session ? `Colab:${data.colab_session}` : (meta.pid ? `PID:${meta.pid}` : 'local');
    document.getElementById('runSub').textContent = `${layerStr} | ${colabStr} | lr=${meta.lr ?? cur.lr ?? '-'}`;

    const step = cur.step ?? 0, total = cur.total_steps ?? meta.steps ?? 0;
    const pct = total > 0 ? Math.min(100, (step / total) * 100) : 0;
    document.getElementById('stepText').textContent = `Step ${step} / ${total || '?'} (${pct.toFixed(1)}%)`;
    document.getElementById('progFill').style.width = `${pct}%`;
    let eta = '-';
    if (step > 0 && total > step && cur.elapsed_sec > 0) {
      eta = fmtSec((cur.elapsed_sec / step) * (total - step));
    }
    document.getElementById('etaText').textContent = `残り目安: ${eta}`;

    document.getElementById('loss').textContent = cur.loss !== undefined ? cur.loss.toFixed(4) : '-';
    document.getElementById('tau').textContent = cur.mean_tau !== undefined ? cur.mean_tau.toFixed(3) : '-';
    const bestEval = evals.length ? Math.max(...evals.map(e => e.mean_tau || 0)) : (last.best_tau ?? null);
    document.getElementById('bestTau').textContent = bestEval ? bestEval.toFixed(3) : '-';
    document.getElementById('tps').textContent = cur.tok_per_sec !== undefined ? cur.tok_per_sec.toFixed(0) : '-';
    document.getElementById('vram').textContent = cur.vram_gb !== undefined ? cur.vram_gb.toFixed(1) : '-';
    document.getElementById('elapsed').textContent = fmtSec(last.elapsed_sec ?? cur.elapsed_sec);

    drawLine('lossChart', trains.map(r => [r.step, r.loss]), '#4da3ff');
    drawLine('tauChart', trains.map(r => [r.step, r.mean_tau]), '#34d399');

    if (cur.slot_acc) {
      document.getElementById('slotBars').innerHTML = cur.slot_acc.map((v, i) =>
        `<div class="bar-col"><div class="bar-val">${(v*100).toFixed(0)}%</div>` +
        `<div class="bar" style="height:${Math.max(4, v*74)}px"></div><div class="bar-lbl">S${i+1}</div></div>`
      ).join('');
    }
    const logEl = document.getElementById('logText');
    logEl.textContent = data.log_tail || '(train.log なし — metrics.jsonl のみ記録中)';
    if (document.getElementById('autoScroll').checked) logEl.scrollTop = logEl.scrollHeight;

    document.getElementById('histBody').innerHTML = rows.slice(-20).reverse().map(r =>
      `<tr><td>${r.step ?? '-'}</td><td>${r.phase ?? '-'}</td><td>${r.loss?.toFixed?.(4) ?? '-'}</td>` +
      `<td>${r.mean_tau?.toFixed?.(3) ?? '-'}</td><td>${r.slot_acc ? r.slot_acc.map(x => (x*100).toFixed(0)).join('/') : '-'}</td>` +
      `<td>${r.tok_per_sec?.toFixed?.(0) ?? '-'}</td></tr>`
    ).join('');
    document.getElementById('footTime').textContent = `最終更新: ${new Date().toLocaleTimeString()} (2秒間隔)`;
  } catch (e) {}
}
refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""


def discover_runs(runs_root: Path, extra_run: Path | None) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if extra_run is not None:
        found[extra_run.name] = extra_run
    if runs_root.exists():
        for d in sorted(runs_root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if d.is_dir() and ((d / "metrics.jsonl").exists() or (d / "run_meta.json").exists() or (d / "train.log").exists()):
                found[d.name] = d
    return found


def start_colab_poller(session: str, remote_dir: str, local_dir: Path, poll_sec: float) -> None:
    def _loop() -> None:
        local_dir.mkdir(parents=True, exist_ok=True)
        while True:
            for fname in ("run_meta.json", "metrics.jsonl", "train.log"):
                try:
                    subprocess.run(
                        ["colab", "download", "-s", session, f"{remote_dir.rstrip('/')}/{fname}", str(local_dir / fname)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=15,
                    )
                except Exception:
                    pass
            time.sleep(poll_sec)

    threading.Thread(target=_loop, daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(description="Reusable Mobile Real-time Training Monitor & Control WebUI")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"), help="Directory containing run folders")
    parser.add_argument("--run-dir", type=Path, default=None, help="Specific single run directory to include")
    parser.add_argument("--colab-session", type=str, default="", help="Optional Colab session to sync & control")
    parser.add_argument("--remote-dir", type=str, default="/content/runs/smoke", help="Remote run dir on Colab")
    parser.add_argument("--poll-sec", type=float, default=5.0)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--token", type=str, default="", help="Access token (auto-generated if empty)")
    args = parser.parse_args()

    token = args.token or secrets.token_urlsafe(12)
    extra_run = args.run_dir
    if args.colab_session:
        extra_run = extra_run or (args.runs_root / args.colab_session)
        start_colab_poller(args.colab_session, args.remote_dir, extra_run, args.poll_sec)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *a) -> None:
            return

        def _check_token(self, qs: dict[str, list[str]]) -> bool:
            got = (qs.get("token") or [""])[0] or self.headers.get("X-Token", "")
            return secrets.compare_digest(got, token)

        def _send_json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if not self._check_token(qs):
                self._send_json(401, {"error": "Unauthorized: append ?token=<token> to URL"})
                return

            if parsed.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/state":
                runs = discover_runs(args.runs_root, extra_run)
                req_run = (qs.get("run") or [""])[0]
                run_name = req_run if req_run in runs else (next(iter(runs)) if runs else "")
                rdir = runs.get(run_name)

                meta, rows, log_tail, stop_req = {}, [], "", False
                if rdir is not None and rdir.exists():
                    mp = rdir / "run_meta.json"
                    if mp.exists():
                        try:
                            meta = json.loads(mp.read_text(encoding="utf-8"))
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
                    if lp.exists():
                        lines = lp.read_text(encoding="utf-8", errors="ignore").splitlines()
                        log_tail = "\n".join(lines[-120:])
                    stop_req = (rdir / "STOP").exists()

                self._send_json(
                    200,
                    {
                        "runs": list(runs.keys()),
                        "run": run_name,
                        "meta": meta,
                        "rows": rows,
                        "log_tail": log_tail,
                        "stop_requested": stop_req,
                        "colab_session": args.colab_session,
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
            if parsed.path != "/api/control":
                self._send_json(404, {"error": "Not found"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            action = body.get("action", "")
            runs = discover_runs(args.runs_root, extra_run)
            run_name = body.get("run") or (next(iter(runs)) if runs else "")
            rdir = runs.get(run_name)

            if rdir is None:
                self._send_json(404, {"message": "対象ランが見つかりません"})
                return

            if action == "graceful_stop":
                (rdir / "STOP").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), encoding="utf-8")
                msg = f"安全停止フラグを作成しました ({rdir / 'STOP'})"
                if args.colab_session:
                    subprocess.Popen(
                        ["colab", "exec", "-s", args.colab_session, "-f", "/dev/stdin"],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    ).communicate(f"open('{args.remote_dir.rstrip('/')}/STOP','w').write('stop')\n".encode())
                    msg += f" + Colab({args.colab_session}) へ送信"
                self._send_json(200, {"ok": True, "message": msg})
                return

            if action == "clear_stop":
                sf = rdir / "STOP"
                if sf.exists():
                    sf.unlink()
                self._send_json(200, {"ok": True, "message": "STOP フラグを解除しました"})
                return

            if action == "force_stop":
                if args.colab_session:
                    subprocess.Popen(["colab", "stop", "-s", args.colab_session])
                    self._send_json(200, {"ok": True, "message": f"Colab セッション {args.colab_session} の停止コマンドを送信しました"})
                    return
                mp = rdir / "run_meta.json"
                if mp.exists():
                    pid = json.loads(mp.read_text(encoding="utf-8")).get("pid")
                    if pid:
                        try:
                            os.kill(int(pid), signal.SIGTERM)
                            self._send_json(200, {"ok": True, "message": f"PID {pid} に SIGTERM を送信しました"})
                            return
                        except ProcessLookupError:
                            self._send_json(200, {"ok": True, "message": f"PID {pid} はすでに終了しています"})
                            return
                self._send_json(200, {"ok": False, "message": "停止対象の PID または Colab セッションが見つかりません"})
                return

            self._send_json(400, {"message": f"不明なアクション: {action}"})

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"TOKEN={token}", flush=True)
    print(f"LOCAL_URL=http://127.0.0.1:{args.port}/?token={token}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
