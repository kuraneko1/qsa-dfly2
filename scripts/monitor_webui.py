"""Zero-dependency real-time training monitor WebUI for qsa-dfly2.

Reads metrics.jsonl locally (or polls a running Colab session via `colab download`
every N seconds) and serves a live auto-refreshing dashboard at http://127.0.0.1:8765.

Examples:
  # Watch local run:
  python scripts/monitor_webui.py --metrics /tmp/dfly2-e2e/metrics.jsonl --port 8765

  # Watch live Colab session:
  python scripts/monitor_webui.py --colab-session dfly2-smoke \
      --remote-metrics /content/runs/smoke/metrics.jsonl --poll-sec 5 --port 8765
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HTML_PAGE = """<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>qsa-dfly2 リアルタイム学習モニター</title>
<style>
  :root { --bg:#0f1117; --card:#181b24; --border:#2a2f3d; --text:#e6e9f2; --muted:#8f97ad; --accent:#4da3ff; --ok:#38d39f; --warn:#ffb84d; }
  body { margin:0; font-family: system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--text); padding:20px; }
  h1 { margin:0 0 6px; font-size:20px; }
  .sub { color:var(--muted); font-size:13px; margin-bottom:18px; }
  .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap:12px; margin-bottom:18px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }
  .k { font-size:12px; color:var(--muted); }
  .v { font-size:24px; font-weight:700; margin-top:4px; }
  .charts { display:grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap:14px; margin-bottom:18px; }
  svg { width:100%; height:200px; display:block; }
  .bars { display:flex; gap:10px; align-items:flex-end; height:120px; padding-top:10px; }
  .bar-col { flex:1; text-align:center; }
  .bar { background:var(--ok); border-radius:4px 4px 0 0; min-height:2px; transition:height .25s; }
  .bar-lbl { font-size:11px; color:var(--muted); margin-top:4px; }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th, td { text-align:right; padding:6px 8px; border-bottom:1px solid var(--border); }
  th:first-child, td:first-child { text-align:left; }
  .badge { display:inline-block; padding:2px 8px; border-radius:99px; font-size:11px; background:#23314d; color:var(--accent); }
</style>
</head>
<body>
  <h1>qsa-dfly2 リアルタイム学習モニター <span id="phase" class="badge">waiting</span></h1>
  <div class="sub" id="subtitle">読み込み中...</div>
  <div class="grid">
    <div class="card"><div class="k">Step</div><div class="v" id="step">-</div></div>
    <div class="card"><div class="k">Loss (LK+D-PACE)</div><div class="v" id="loss">-</div></div>
    <div class="card"><div class="k">平均受理長 τ</div><div class="v" id="tau" style="color:var(--ok)">-</div></div>
    <div class="card"><div class="k">速度 (tok/s)</div><div class="v" id="tps">-</div></div>
    <div class="card"><div class="k">VRAM (GB)</div><div class="v" id="vram">-</div></div>
    <div class="card"><div class="k">経過時間</div><div class="v" id="elapsed">-</div></div>
  </div>
  <div class="charts">
    <div class="card"><div class="k">Loss 推移</div><svg id="lossChart" viewBox="0 0 500 200"></svg></div>
    <div class="card"><div class="k">平均受理長 τ 推移（高いほど高速）</div><svg id="tauChart" viewBox="0 0 500 200"></svg></div>
  </div>
  <div class="card" style="margin-bottom:18px">
    <div class="k">最新ステップのスロット別受理率（Slot 1〜5）</div>
    <div class="bars" id="slotBars"></div>
  </div>
  <div class="card">
    <div class="k" style="margin-bottom:8px">最新ログ（直近 15 ステップ）</div>
    <table><thead><tr><th>Step</th><th>Phase</th><th>Loss</th><th>τ</th><th>Slots</th><th>tok/s</th><th>VRAM</th></tr></thead><tbody id="logBody"></tbody></table>
  </div>
<script>
function drawLine(svgId, pts, color) {
  const svg = document.getElementById(svgId);
  if (!pts.length) { svg.innerHTML = ''; return; }
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const minX = Math.min(...xs), maxX = Math.max(...xs) || minX + 1;
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const spanY = (maxY - minY) || 1;
  const W = 500, H = 200, pad = 26;
  const toX = x => pad + (x - minX) / Math.max(1e-9, maxX - minX) * (W - 2*pad);
  const toY = y => H - pad - (y - minY) / spanY * (H - 2*pad);
  const d = pts.map((p, i) => (i ? 'L' : 'M') + toX(p[0]).toFixed(1) + ',' + toY(p[1]).toFixed(1)).join(' ');
  svg.innerHTML =
    `<line x1="${pad}" y1="${H-pad}" x2="${W-pad}" y2="${H-pad}" stroke="#2a2f3d"/>` +
    `<text x="4" y="${pad+4}" fill="#8f97ad" font-size="11">${maxY.toFixed(3)}</text>` +
    `<text x="4" y="${H-pad}" fill="#8f97ad" font-size="11">${minY.toFixed(3)}</text>` +
    `<path d="${d}" fill="none" stroke="${color}" stroke-width="2.5"/>`;
}
async function refresh() {
  try {
    const res = await fetch('/api/metrics');
    const data = await res.json();
    const rows = data.rows || [];
    document.getElementById('subtitle').textContent = `ソース: ${data.source} / 最終更新: ${new Date().toLocaleTimeString()}`;
    if (!rows.length) return;
    const last = rows[rows.length - 1];
    document.getElementById('phase').textContent = last.phase || 'running';
    const trains = rows.filter(r => r.phase === 'train');
    const cur = trains.length ? trains[trains.length - 1] : last;
    document.getElementById('step').textContent = `${cur.step ?? 0} / ${cur.total_steps ?? '?'}`;
    document.getElementById('loss').textContent = cur.loss !== undefined ? cur.loss.toFixed(4) : '-';
    document.getElementById('tau').textContent = cur.mean_tau !== undefined ? cur.mean_tau.toFixed(3) : '-';
    document.getElementById('tps').textContent = cur.tok_per_sec !== undefined ? cur.tok_per_sec.toFixed(1) : '-';
    document.getElementById('vram').textContent = cur.vram_gb !== undefined ? cur.vram_gb.toFixed(2) : '-';
    document.getElementById('elapsed').textContent = cur.elapsed_sec !== undefined ? `${cur.elapsed_sec.toFixed(0)}s` : '-';
    drawLine('lossChart', trains.map(r => [r.step, r.loss]), '#4da3ff');
    drawLine('tauChart', trains.map(r => [r.step, r.mean_tau]), '#38d39f');
    const bars = document.getElementById('slotBars');
    if (cur.slot_acc) {
      bars.innerHTML = cur.slot_acc.map((v, i) =>
        `<div class="bar-col"><div style="font-size:12px;margin-bottom:4px">${(v*100).toFixed(1)}%</div>` +
        `<div class="bar" style="height:${Math.max(4, v*90)}px"></div><div class="bar-lbl">Slot ${i+1}</div></div>`
      ).join('');
    }
    const recent = rows.slice(-15).reverse();
    document.getElementById('logBody').innerHTML = recent.map(r =>
      `<tr><td>${r.step ?? '-'}</td><td>${r.phase ?? '-'}</td><td>${r.loss?.toFixed?.(4) ?? '-'}</td>` +
      `<td>${r.mean_tau?.toFixed?.(3) ?? '-'}</td><td>${r.slot_acc ? r.slot_acc.map(x => (x*100).toFixed(0)+'%').join(' / ') : '-'}</td>` +
      `<td>${r.tok_per_sec ?? '-'}</td><td>${r.vram_gb ?? '-'}</td></tr>`
    ).join('');
  } catch (e) {}
}
refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""


def start_colab_poller(session: str, remote_path: str, local_path: Path, poll_sec: float) -> None:
    def _loop() -> None:
        while True:
            try:
                subprocess.run(
                    ["colab", "download", "-s", session, remote_path, str(local_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=20,
                )
            except Exception:
                pass
            time.sleep(poll_sec)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time WebUI for qsa-dfly2 training metrics")
    parser.add_argument("--metrics", type=Path, default=Path("runs/smoke/metrics.jsonl"))
    parser.add_argument("--colab-session", type=str, default="", help="Optional Colab session name to poll")
    parser.add_argument("--remote-metrics", type=str, default="/content/runs/smoke/metrics.jsonl")
    parser.add_argument("--poll-sec", type=float, default=5.0)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    metrics_path = args.metrics
    source_label = str(metrics_path)
    if args.colab_session:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        start_colab_poller(args.colab_session, args.remote_metrics, metrics_path, args.poll_sec)
        source_label = f"colab:{args.colab_session}:{args.remote_metrics} -> {metrics_path}"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *a) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/metrics":
                rows = []
                if metrics_path.exists():
                    for line in metrics_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rows.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
                payload = json.dumps({"source": source_label, "rows": rows}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(404)
            self.end_headers()

    server = HTTPServer((args.host, args.port), Handler)
    print(f"qsa-dfly2 Monitor WebUI running at http://{args.host}:{args.port} (source: {source_label})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
