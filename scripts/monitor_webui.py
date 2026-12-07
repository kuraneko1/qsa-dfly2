"""Minimalist, chic iOS-compliant PWA Real-time Training Monitor & Control WebUI.

Features:
- Monochrome dark aesthetic (Zinc/Obsidian palette) with zero emojis — 100% crisp inline SVG icons
- Full iOS 16.4+ PWA support: dynamic manifest.webmanifest, monochrome PNG icons,
  Service Worker (/sw.js), and RFC 8291/8292 Web Push (VAPID ES256 + aes128gcm)
- Settings tab with iOS PWA diagnostics, Push subscription, Test Notification,
  per-event toggles (GPU acquired / Training done / Error / Checkpoint), and Graceful/Force Stop
"""

from __future__ import annotations

import argparse
import io
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import webpush  # noqa: E402

SW_JS = """self.addEventListener('install', () => { self.skipWaiting(); });
self.addEventListener('activate', (e) => { e.waitUntil(self.clients.claim()); });
self.addEventListener('push', (event) => {
  let data = { title: 'Colab WebUI', body: 'New training update', url: '/', tag: 'qsa-dfly2' };
  if (event.data) {
    try { data = Object.assign(data, event.data.json()); } catch (e) { data.body = event.data.text(); }
  }
  event.waitUntil(
    self.registration.showNotification(data.title, {
      body: data.body,
      icon: '/icon-192.png',
      badge: '/icon-192.png',
      tag: data.tag || 'qsa-dfly2',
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
  <path d="M18 24 L28 32 L18 40" fill="none" stroke="#f4f4f5" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"/>
  <line x1="33" y1="40" x2="46" y2="40" stroke="#34d399" stroke-width="3.4" stroke-linecap="round"/>
</svg>"""

_ICON_CACHE: dict[int, bytes] = {}


def make_icon_png(size: int) -> bytes:
    """Generate a minimalist monochrome app icon (obsidian background + hairline geometry)."""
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
    sw = max(4, size // 18)
    # Minimalist terminal chevron ">" in crisp white + status underscore "_" in muted emerald
    draw.line([(size * 0.28, size * 0.37), (size * 0.44, size * 0.50), (size * 0.28, size * 0.63)],
              fill=(244, 244, 245, 255), width=sw, joint="curve")
    draw.line([(size * 0.52, size * 0.63), (size * 0.72, size * 0.63)],
              fill=(52, 211, 153, 255), width=sw)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    _ICON_CACHE[size] = buf.getvalue()
    return _ICON_CACHE[size]


def render_html(token: str) -> str:
    return f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no,viewport-fit=cover" />
<meta name="theme-color" content="#09090b" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
<meta name="apple-mobile-web-app-title" content="Colab WebUI" />
<link rel="manifest" href="/manifest.webmanifest?token={token}&v=3" />
<link rel="apple-touch-icon" sizes="192x192" href="/icon-192.png?v=3" />
<link rel="icon" type="image/png" sizes="192x192" href="/icon-192.png?v=3" />
<link rel="icon" type="image/svg+xml" href="/favicon.svg?v=3" />
<link rel="alternate icon" type="image/png" href="/icon-192.png" />
<title>Colab WebUI</title>
<style>
  :root {{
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
    --warn: #f59e0b;
    --err: #ef4444;
    --safe-top: env(safe-area-inset-top, 0px);
    --safe-bot: env(safe-area-inset-bottom, 0px);
  }}
  * {{ box-sizing: border-box; -webkit-tap-highlight-color: transparent; }}
  html, body {{
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    position: fixed; inset: 0;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Hiragino Sans", sans-serif;
    -webkit-font-smoothing: antialiased;
    overscroll-behavior: none;
  }}
  svg.ico {{
    width: 17px; height: 17px; stroke: currentColor; fill: none;
    stroke-width: 1.7; stroke-linecap: round; stroke-linejoin: round; flex-shrink: 0;
  }}
  header {{
    position: fixed; top: 0; left: 0; right: 0; z-index: 30;
    padding: calc(10px + var(--safe-top)) 16px 10px;
    background: rgba(9, 9, 11, 0.84);
    backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
    border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
  }}
  .brand {{ display: flex; align-items: center; gap: 9px; }}
  .dot {{
    width: 7px; height: 7px; border-radius: 50%; background: var(--ok);
    animation: pulse 2.4s ease-in-out infinite;
  }}
  .dot.idle {{ background: var(--muted); animation: none; }}
  .dot.warn {{ background: var(--warn); }}
  @keyframes pulse {{ 0%,100% {{ opacity: 1; }} 50% {{ opacity: .35; }} }}
  .brand-title {{ font-size: 15px; font-weight: 600; letter-spacing: -0.02em; }}
  .phase-pill {{
    font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 999px;
    background: var(--surface-2); color: var(--text-2); border: 1px solid var(--border);
    letter-spacing: 0.02em; text-transform: uppercase;
  }}
  .phase-pill.train {{ color: var(--ok); border-color: rgba(52,211,153,0.28); background: rgba(52,211,153,0.08); }}
  .queue-bar {{
    display: none; align-items: center; justify-content: space-between; gap: 12px;
    margin-top: 10px; padding: 10px 12px; border-radius: 10px;
    background: var(--surface-2); border: 1px solid var(--border);
  }}
  .queue-bar.show {{ display: flex; }}
  .queue-left {{ display: flex; flex-direction: column; gap: 2px; font-size: 12px; color: var(--text-2); }}
  .queue-left strong {{ color: var(--text-1); font-size: 13px; font-variant-numeric: tabular-nums; }}
  .ring-wrap {{ position: relative; width: 38px; height: 38px; flex: 0 0 38px; }}
  .ring-wrap svg {{ width: 38px; height: 38px; transform: rotate(-90deg); }}
  .ring-bg {{ fill: none; stroke: rgba(255,255,255,0.12); stroke-width: 3; }}
  .ring-fg {{ fill: none; stroke: var(--text-1); stroke-width: 3; stroke-linecap: round; transition: stroke-dashoffset 0.15s linear; }}
  .ring-txt {{
    position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
    font-size: 10px; font-weight: 600; color: var(--text-1); font-variant-numeric: tabular-nums;
  }}
  .phase-pill.stopping, .phase-pill.stop_requested {{ color: var(--warn); border-color: rgba(245,158,11,0.3); background: rgba(245,158,11,0.08); }}

  main {{
    position: fixed;
    top: calc(48px + var(--safe-top));
    bottom: calc(62px + var(--safe-bot));
    left: 0; right: 0;
    overflow-y: auto; overflow-x: hidden;
    -webkit-overflow-scrolling: touch;
    overscroll-behavior-y: contain;
    padding: 14px 14px 20px;
  }}
  .main-inner {{ max-width: 720px; margin: 0 auto; }}
  .table-wrap {{ width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }}
  .panel {{ display: none; animation: fadeIn .16s ease; }}
  .panel.active {{ display: block; }}
  @keyframes fadeIn {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}

  .run-picker {{ margin-bottom: 12px; }}
  select {{
    width: 100%; appearance: none; -webkit-appearance: none;
    background: var(--surface) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='%2371717a' stroke-width='2'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E") no-repeat right 12px center;
    color: var(--text); border: 1px solid var(--border); border-radius: 12px;
    padding: 10px 36px 10px 13px; font-size: 13.5px; font-weight: 500;
  }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
    padding: 15px; margin-bottom: 10px;
  }}
  .card-head {{
    font-size: 11.5px; font-weight: 600; color: var(--muted); text-transform: uppercase;
    letter-spacing: 0.04em; margin-bottom: 10px;
    display: flex; justify-content: space-between; align-items: center;
  }}
  .hero-title {{ font-size: 15.5px; font-weight: 600; letter-spacing: -0.015em; margin-bottom: 4px; }}
  .hero-sub {{ font-size: 12px; color: var(--muted); line-height: 1.5; }}

  .prog-meta {{
    display: flex; justify-content: space-between; font-size: 11.5px; color: var(--text-2);
    margin: 14px 0 6px; font-variant-numeric: tabular-nums;
  }}
  .prog-track {{ height: 6px; border-radius: 999px; background: var(--surface-2); overflow: hidden; }}
  .prog-fill {{ height: 100%; width: 0%; border-radius: 999px; background: var(--text); transition: width .35s ease; }}

  .kpi-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-bottom: 10px; }}
  @media (min-width: 560px) {{ .kpi-grid {{ grid-template-columns: repeat(3, 1fr); }} }}
  .kpi {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 13px; padding: 12px 13px;
  }}
  .kpi-label {{ font-size: 11px; color: var(--muted); font-weight: 500; letter-spacing: 0.01em; }}
  .kpi-val {{ font-size: 21px; font-weight: 600; margin-top: 4px; font-variant-numeric: tabular-nums; letter-spacing: -0.025em; }}
  .kpi-val.ok {{ color: var(--ok); }}

  .bars {{ display: flex; gap: 10px; align-items: flex-end; height: 104px; padding-top: 8px; }}
  .bar-col {{ flex: 1; text-align: center; }}
  .bar-val {{ font-size: 11.5px; font-weight: 600; color: var(--text-2); margin-bottom: 5px; font-variant-numeric: tabular-nums; }}
  .bar-track {{ height: 66px; background: var(--surface-2); border-radius: 6px; display: flex; align-items: flex-end; overflow: hidden; }}
  .bar {{ width: 100%; background: var(--ok); opacity: 0.85; border-radius: 6px 6px 0 0; min-height: 2px; transition: height .3s; }}
  .bar-lbl {{ font-size: 10.5px; color: var(--muted); margin-top: 5px; font-weight: 500; }}

  svg.chart {{ width: 100%; height: 180px; display: block; }}
  .dom-pills {{ display: flex; gap: 6px; flex-wrap: wrap; margin: 6px 0 10px; }}
  .dom-pill {{ background: transparent; color: #a1a1aa; border: 1px solid #27272a; border-radius: 999px; padding: 3px 10px; font-size: 11px; cursor: pointer; }}
  .dom-pill.active {{ background: #f4f4f5; color: #09090b; border-color: #f4f4f5; font-weight: 600; }}
  .dom-summary {{ display: flex; gap: 10px; flex-wrap: wrap; font-size: 11px; color: #a1a1aa; margin-top: 6px; }}

  pre.logbox {{
    margin: 0; background: #060608; border: 1px solid var(--border); border-radius: 10px;
    padding: 11px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px; line-height: 1.55; color: #d4d4d8;
    height: 58vh; min-height: 260px;
    overflow: auto; white-space: pre-wrap; word-break: break-word;
  }}

  table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; font-variant-numeric: tabular-nums; }}
  th, td {{ text-align: right; padding: 8px 4px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 500; font-size: 10.5px; }}
  th:first-child, td:first-child {{ text-align: left; }}

  .btn {{
    border: 1px solid var(--border-strong); border-radius: 11px; padding: 11px 14px;
    font-size: 13px; font-weight: 600; cursor: pointer; width: 100%;
    display: flex; align-items: center; justify-content: center; gap: 7px;
    transition: opacity .15s, transform .08s; background: var(--surface-2); color: var(--text);
  }}
  .btn:active {{ transform: scale(0.985); opacity: .82; }}
  .btn-primary {{ background: var(--text); color: #09090b; border-color: var(--text); }}
  .btn-warn {{ background: rgba(245,158,11,0.10); color: var(--warn); border-color: rgba(245,158,11,0.32); }}
  .btn-danger {{ background: rgba(239,68,68,0.10); color: var(--err); border-color: rgba(239,68,68,0.32); }}
  .btn-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}

  .row-item {{
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 11px 0; border-bottom: 1px solid var(--border); font-size: 13px;
  }}
  .row-item:last-child {{ border-bottom: none; padding-bottom: 2px; }}
  .row-left {{ display: flex; align-items: center; gap: 9px; color: var(--text-2); }}
  .row-left strong {{ color: var(--text); font-weight: 500; }}
  .st-ok {{ color: var(--ok); font-weight: 600; font-size: 12px; }}
  .st-ng {{ color: var(--warn); font-weight: 600; font-size: 12px; }}

  .guide {{
    background: var(--surface); border: 1px solid var(--border-strong);
    border-radius: 13px; padding: 13px; font-size: 12.5px; line-height: 1.6;
    color: var(--text-2); margin-bottom: 10px;
  }}
  .guide-head {{ display: flex; align-items: center; gap: 8px; color: var(--text); font-weight: 600; margin-bottom: 6px; }}

  .switch {{ position: relative; display: inline-block; width: 44px; height: 26px; flex-shrink: 0; }}
  .switch input {{ opacity: 0; width: 0; height: 0; }}
  .slider {{
    position: absolute; cursor: pointer; inset: 0; background: #27272a;
    border-radius: 999px; transition: .2s;
  }}
  .slider:before {{
    content: ""; position: absolute; height: 20px; width: 20px; left: 3px; bottom: 3px;
    background: #f4f4f5; border-radius: 50%; transition: .2s;
  }}
  input:checked + .slider {{ background: var(--ok); }}
  input:checked + .slider:before {{ transform: translateX(18px); }}

  .toast {{ font-size: 12px; color: var(--ok); margin-top: 10px; min-height: 16px; line-height: 1.45; }}
  .toast.err {{ color: var(--warn); }}

  nav.tabbar {{
    position: fixed; bottom: 0; left: 0; right: 0; z-index: 30;
    padding: 8px 8px calc(8px + var(--safe-bot));
    background: rgba(9, 9, 11, 0.88);
    backdrop-filter: blur(22px); -webkit-backdrop-filter: blur(22px);
    border-top: 1px solid var(--border);
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px;
  }}
  .nav-btn {{
    background: none; border: none; color: var(--muted); cursor: pointer;
    display: flex; flex-direction: column; align-items: center; gap: 4px;
    padding: 4px 0; font-size: 10px; font-weight: 600; letter-spacing: 0.01em;
  }}
  .nav-btn svg.ico {{ width: 20px; height: 20px; }}
  .nav-btn.active {{ color: var(--text); }}
</style>
</head>
<body>
  <header>
    <div class="brand">
      <span id="liveDot" class="dot"></span>
      <span class="brand-title">Colab WebUI</span>
    </div>
    <span id="phasePill" class="phase-pill">waiting</span>
  </header>

  <main>
   <div class="main-inner">
    <div class="run-picker">
      <select id="runSelect" onchange="onRunChange()"></select>
    </div>

    <!-- OVERVIEW -->
    <section id="tab-home" class="panel active">
      <div class="card">
        <div class="hero-title" id="runTitle">読み込み中...</div>
        <div class="hero-sub" id="runSub">-</div>
        <div class="prog-meta">
          <span id="stepText">Step 0 / 0</span>
          <span id="etaText">残り目安: -</span>
        </div>
        <div class="prog-track"><div class="prog-fill" id="progFill"></div></div>
        <div class="queue-bar" id="queueBar">
          <div class="queue-left">
            <strong id="queueElapsed">キュー経過: 00:00:00</strong>
            <span id="queueDetail">GPU問い合わせ待機中...</span>
          </div>
          <div class="ring-wrap" title="3秒スタッガード並列GPUアタック周期">
            <svg viewBox="0 0 36 36">
              <circle class="ring-bg" cx="18" cy="18" r="15"></circle>
              <circle class="ring-fg" id="pollRing" cx="18" cy="18" r="15" stroke-dasharray="94.25" stroke-dashoffset="0"></circle>
            </svg>
            <div class="ring-txt" id="pollRingTxt">3.0s</div>
          </div>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="kpi"><div class="kpi-label" id="lblLoss">Loss (LK+D-PACE)</div><div class="kpi-val" id="loss">-</div></div>
        <div class="kpi"><div class="kpi-label" id="lblTau">平均受理長 τ</div><div class="kpi-val ok" id="tau">-</div></div>
        <div class="kpi"><div class="kpi-label" id="lblBestTau">Best Val τ</div><div class="kpi-val" id="bestTau">-</div></div>
        <div class="kpi"><div class="kpi-label" id="lblTps">速度 (tok/s)</div><div class="kpi-val" id="tps">-</div></div>
        <div class="kpi"><div class="kpi-label" id="lblVram">VRAM (GB)</div><div class="kpi-val" id="vram">-</div></div>
        <div class="kpi"><div class="kpi-label" id="lblElapsed">経過時間</div><div class="kpi-val" id="elapsed">-</div></div>
      </div>

      <div class="card">
        <div class="card-head"><span>Slot Acceptance</span><span id="lastUpd" style="text-transform:none">-</span></div>
        <div class="bars" id="slotBars"></div>
      </div>
    </section>

    <!-- METRICS -->
    <section id="tab-charts" class="panel">
      <div class="card">
        <div class="card-head"><span>Loss</span><span id="lossRange">-</span></div>
        <svg id="lossChart" class="chart" viewBox="0 0 500 180"></svg>
      </div>
      <div class="card">
        <div class="card-head"><span>Mean Accepted Length (τ)</span><span id="tauRange">-</span></div>
        <div class="dom-pills" id="domPills">
          <button class="dom-pill active" onclick="setTauView('train', this)">Train</button>
          <button class="dom-pill" onclick="setTauView('eval', this)">Val All</button>
          <button class="dom-pill" id="pillSampling" onclick="setTauView('sampling', this)" style="display:none">Sampling Val</button>
          <button class="dom-pill" id="pillGreedy" onclick="setTauView('greedy', this)" style="display:none">Greedy Val</button>
          <button class="dom-pill" onclick="setTauView('math', this)">Math</button>
          <button class="dom-pill" onclick="setTauView('code', this)">Code</button>
          <button class="dom-pill" onclick="setTauView('en', this)">EN</button>
          <button class="dom-pill" onclick="setTauView('ja', this)">JA</button>
        </div>
        <svg id="tauChart" class="chart" viewBox="0 0 500 180"></svg>
        <div class="dom-summary" id="domSummary"></div>
      </div>
      <div class="card">
        <div class="card-head"><span>Recent Steps</span></div>
        <div class="table-wrap"><table>
          <thead><tr><th>Step</th><th>Phase</th><th>Loss</th><th>τ</th><th>Slots</th><th>tok/s</th></tr></thead>
          <tbody id="histBody"></tbody>
        </table></div>
      </div>
    </section>

    <!-- LOGS -->
    <section id="tab-logs" class="panel">
      <div class="card">
        <div class="card-head">
          <span>Live Output</span>
          <label style="font-size:11.5px;color:var(--text-2);text-transform:none;display:flex;align-items:center;gap:6px">
            <input type="checkbox" id="autoScroll" checked /> 自動追従
          </label>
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
        <div class="card-head"><span>PWA & Push Diagnostics</span><span id="subCount" style="text-transform:none">登録端末: 0</span></div>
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
        <div class="row-item">
          <span class="row-left">
            <svg class="ico" viewBox="0 0 24 24"><line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><line x1="3" y1="6" x2="3.01" y2="6"/><line x1="3" y1="12" x2="3.01" y2="12"/><line x1="3" y1="18" x2="3.01" y2="18"/></svg>
            <strong>タスクキュー投入時</strong>
          </span>
          <label class="switch"><input type="checkbox" id="pref_task_queued" onchange="savePrefs()"><span class="slider"></span></label>
        </div>
        <div class="row-item">
          <span class="row-left">
            <svg class="ico" viewBox="0 0 24 24"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>
            <strong>GPU 確保完了</strong>
          </span>
          <label class="switch"><input type="checkbox" id="pref_gpu_ready" onchange="savePrefs()"><span class="slider"></span></label>
        </div>
        <div class="row-item">
          <span class="row-left">
            <svg class="ico" viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
            <strong>コンパイル開始（初回）</strong>
          </span>
          <label class="switch"><input type="checkbox" id="pref_compile_start" onchange="savePrefs()"><span class="slider"></span></label>
        </div>
        <div class="row-item">
          <span class="row-left">
            <svg class="ico" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><polygon points="10 8 16 12 10 16 10 8"/></svg>
            <strong>学習開始（初回 Step 1）</strong>
          </span>
          <label class="switch"><input type="checkbox" id="pref_first_step" onchange="savePrefs()"><span class="slider"></span></label>
        </div>
        <div class="row-item">
          <span class="row-left">
            <svg class="ico" viewBox="0 0 24 24"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>
            <strong>学習完了・モデル回収</strong>
          </span>
          <label class="switch"><input type="checkbox" id="pref_train_done" onchange="savePrefs()"><span class="slider"></span></label>
        </div>
        <div class="row-item">
          <span class="row-left">
            <svg class="ico" viewBox="0 0 24 24"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
            <strong>エラー・停止イベント</strong>
          </span>
          <label class="switch"><input type="checkbox" id="pref_train_error" onchange="savePrefs()"><span class="slider"></span></label>
        </div>
        <div class="row-item">
          <span class="row-left">
            <svg class="ico" viewBox="0 0 24 24"><path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z"/><polyline points="17 21 17 13 7 13 7 21"/><polyline points="7 3 7 8 15 8"/></svg>
            <strong>定期チェックポイント保存</strong>
          </span>
          <label class="switch"><input type="checkbox" id="pref_checkpoint" onchange="savePrefs()"><span class="slider"></span></label>
        </div>
      </div>

      <div class="card">
        <div class="card-head"><span>Process Control</span></div>
        <div class="hero-sub" style="margin-bottom:12px">
          安全停止は現ステップ完了後にチェックポイント（final / resume_state / manifest）を保存して終了します。
        </div>
        <div class="btn-row">
          <button class="btn btn-warn" onclick="sendControl('graceful_stop')">
            <svg class="ico" viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="1.5"/></svg>
            <span>安全に停止</span>
          </button>
          <button class="btn btn-danger" onclick="sendControl('force_stop')">
            <svg class="ico" viewBox="0 0 24 24"><path d="M18.36 6.64a9 9 0 1 1-12.73 0"/><line x1="12" y1="2" x2="12" y2="12"/></svg>
            <span>強制停止</span>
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
    </section>
   </div>
  </main>

  <nav class="tabbar">
    <button class="nav-btn active" onclick="switchTab('home', this)">
      <svg class="ico" viewBox="0 0 24 24"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/></svg>
      <span>概要</span>
    </button>
    <button class="nav-btn" onclick="switchTab('charts', this)">
      <svg class="ico" viewBox="0 0 24 24"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
      <span>グラフ</span>
    </button>
    <button class="nav-btn" onclick="switchTab('logs', this)">
      <svg class="ico" viewBox="0 0 24 24"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>
      <span>ログ</span>
    </button>
    <button class="nav-btn" onclick="switchTab('settings', this)">
      <svg class="ico" viewBox="0 0 24 24"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>
      <span>設定</span>
    </button>
  </nav>

<script>
const urlToken = new URLSearchParams(location.search).get('token');
if (urlToken) localStorage.setItem('dfly2_token', urlToken);
const TOKEN = urlToken || localStorage.getItem('dfly2_token') || '{token}';
let selectedRun = new URLSearchParams(location.search).get('run') || '';
let swReg = null;
let qStartTs = 0, qLastReqTs = 0, qRound = 0, qLastGpu = '', qActive = false;
const REQ_CYCLE_SEC = 3; // 3s staggered GPU attack cycle
function fmtHMS(sec) {{
  sec = Math.max(0, Math.floor(sec));
  const h = String(Math.floor(sec / 3600)).padStart(2, '0');
  const m = String(Math.floor((sec % 3600) / 60)).padStart(2, '0');
  const s = String(sec % 60).padStart(2, '0');
  return `${{h}}:${{m}}:${{s}}`;
}}
setInterval(() => {{
  const nowS = Date.now() / 1000;
  if (qActive && qStartTs > 0) {{
    const el = fmtHMS(nowS - qStartTs);
    const qEl = document.getElementById('queueElapsed');
    if (qEl) qEl.textContent = `キュー経過: ${{el}}`;
    const elKpi = document.getElementById('elapsed');
    if (elKpi && (elKpi.textContent === '-' || elKpi.dataset.mode === 'queue')) {{
      elKpi.textContent = el;
      elKpi.dataset.mode = 'queue';
    }}
    const ring = document.getElementById('pollRing');
    const rtxt = document.getElementById('pollRingTxt');
    const det = document.getElementById('queueDetail');
    if (qLastReqTs > 0) {{
      const ago = Math.max(0, nowS - qLastReqTs);
      const rem = Math.max(0, REQ_CYCLE_SEC - ago);
      const fracRem = Math.max(0, Math.min(1, rem / REQ_CYCLE_SEC));
      // Circle smoothly shrinks from 100% -> 0% over real request cycle
      if (ring) ring.style.strokeDashoffset = (94.25 * (1 - fracRem)).toFixed(2);
      if (rtxt) rtxt.textContent = rem > 0 ? `${{Math.ceil(rem)}}s` : '切替';
      if (det) det.textContent = `Round ${{qRound}} · ${{qLastGpu}} 問い合わせ中 (${{Math.floor(ago)}}s / ${{REQ_CYCLE_SEC}}s)`;
    }}
  }}
}}, 200);

function apiUrl(path) {{
  const sep = path.includes('?') ? '&' : '?';
  return `${{path}}${{sep}}token=${{encodeURIComponent(TOKEN)}}`;
}}

function switchTab(name, btn) {{
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('tab-' + name).classList.add('active');
  if (name === 'settings') updatePwaDiagnostics();
}}

function onRunChange() {{
  selectedRun = document.getElementById('runSelect').value;
  refresh();
}}

function fmtSec(s) {{
  if (s === undefined || s === null || isNaN(s)) return '-';
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return h > 0 ? `${{h}}h${{m}}m` : (m > 0 ? `${{m}}m${{sec}}s` : `${{sec}}s`);
}}

window._tauView = 'train';
function setTauView(mode, btn) {{
  window._tauView = mode;
  document.querySelectorAll('#domPills .dom-pill').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderTauChart();
}}
function renderTauChart() {{
  const trains = window._lastTrains || [];
  const evals = window._lastEvals || [];
  const mode = window._tauView || 'train';
  const hasSampling = evals.some(r => r.sampling_tau !== undefined);
  const sPill = document.getElementById('pillSampling');
  if (sPill) sPill.style.display = hasSampling ? '' : 'none';
  const hasGreedy = evals.some(r => r.greedy_tau !== undefined);
  const gPill = document.getElementById('pillGreedy');
  if (gPill) gPill.style.display = hasGreedy ? '' : 'none';
  const preferSampling = evals.some(r => r.select_metric === 'sampling_tau' && r.sampling_tau !== undefined);
  const preferGreedy = !preferSampling && evals.some(r => r.select_metric === 'greedy_tau' && r.greedy_tau !== undefined);
  let pts = [];
  let color = '#34d399';
  if (mode === 'train') {{
    pts = trains.map(r => [r.step, r.mean_tau]);
  }} else if (mode === 'sampling') {{
    pts = evals.filter(r => r.sampling_tau !== undefined).map(r => [r.step, r.sampling_tau]);
    color = '#38bdf8';
  }} else if (mode === 'greedy') {{
    pts = evals.filter(r => r.greedy_tau !== undefined).map(r => [r.step, r.greedy_tau]);
    color = '#fbbf24';
  }} else if (mode === 'eval') {{
    pts = evals.map(r => [r.step, preferSampling ? (r.sampling_tau ?? r.mean_tau) : (preferGreedy ? (r.greedy_tau ?? r.mean_tau) : r.mean_tau)]);
    color = '#f4f4f5';
  }} else {{
    const useSamplingDom = preferSampling && evals.some(r => r.domain_sampling_tau && r.domain_sampling_tau[mode] !== undefined);
    const useGreedyDom = !useSamplingDom && preferGreedy && evals.some(r => r.domain_greedy_tau && r.domain_greedy_tau[mode] !== undefined);
    if (useSamplingDom) {{
      pts = evals.filter(r => r.domain_sampling_tau && r.domain_sampling_tau[mode] !== undefined).map(r => [r.step, r.domain_sampling_tau[mode]]);
    }} else if (useGreedyDom) {{
      pts = evals.filter(r => r.domain_greedy_tau && r.domain_greedy_tau[mode] !== undefined).map(r => [r.step, r.domain_greedy_tau[mode]]);
    }} else {{
      const src = evals.some(r => r.domain_tau && r.domain_tau[mode] !== undefined) ? evals : trains;
      pts = src.filter(r => r.domain_tau && r.domain_tau[mode] !== undefined).map(r => [r.step, r.domain_tau[mode]]);
    }}
    color = '#d4d4d8';
  }}
  drawAreaChart('tauChart', 'tauRange', pts, color);
  const latestEv = evals.length ? evals[evals.length - 1] : null;
  const latestTr = trains.length ? trains[trains.length - 1] : null;
  const useSamplingSummary = Boolean(latestEv && latestEv.select_metric === 'sampling_tau' && latestEv.domain_sampling_tau);
  const useGreedySummary = !useSamplingSummary && Boolean(latestEv && latestEv.select_metric === 'greedy_tau' && latestEv.domain_greedy_tau);
  const dt = useSamplingSummary
    ? latestEv.domain_sampling_tau
    : (useGreedySummary
        ? latestEv.domain_greedy_tau
        : ((latestEv && latestEv.domain_tau) ? latestEv.domain_tau : (latestTr && latestTr.domain_tau ? latestTr.domain_tau : null)));
  const lbl = useSamplingSummary ? 'Sampling Val' : (useGreedySummary ? 'Greedy Val' : ((latestEv && latestEv.domain_tau) ? 'Val' : 'Train'));
  const sumEl = document.getElementById('domSummary');
  if (sumEl) {{
    const baseTxt = dt ? `${{lbl}} τ — ` + Object.entries(dt).map(([k,v]) => `${{k.toUpperCase()}}: ${{Number(v).toFixed(3)}}`).join('  ·  ') : '';
    const extraParts = [];
    if (latestEv && latestEv.sampling_tau !== undefined) extraParts.push(`Sampling: ${{Number(latestEv.sampling_tau).toFixed(3)}}`);
    if (latestEv && latestEv.greedy_tau !== undefined) {{
      extraParts.push(`Greedy: ${{Number(latestEv.greedy_tau).toFixed(3)}}${{latestEv.oracle_greedy_tau !== undefined ? ' / Oracle: ' + Number(latestEv.oracle_greedy_tau).toFixed(3) : ''}}`);
    }}
    if (latestEv && latestEv.mean_tau !== undefined && (latestEv.sampling_tau !== undefined || latestEv.greedy_tau !== undefined)) {{
      extraParts.push(`Prob: ${{Number(latestEv.mean_tau).toFixed(3)}}`);
    }}
    const extraTxt = extraParts.length ? `  [${{extraParts.join(', ')}}]` : '';
    sumEl.textContent = (baseTxt + extraTxt).trim();
  }}
}}

function drawAreaChart(svgId, rangeId, pts, color) {{
  const svg = document.getElementById(svgId);
  if (!pts.length) {{
    svg.innerHTML = '<text x="16" y="92" fill="#71717a" font-size="12">学習ステップ待機中...</text>';
    document.getElementById(rangeId).textContent = '-';
    return;
  }}
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const minX = Math.min(...xs), maxX = Math.max(...xs) || minX + 1;
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const spanY = (maxY - minY) || 1;
  document.getElementById(rangeId).textContent = `${{minY.toFixed(3)}} – ${{maxY.toFixed(3)}}`;
  const W = 500, H = 180, padL = 42, padR = 12, padT = 16, padB = 22;
  const toX = x => padL + (x - minX) / Math.max(1e-9, maxX - minX) * (W - padL - padR);
  const toY = y => H - padB - (y - minY) / spanY * (H - padT - padB);
  const line = pts.map((p, i) => (i ? 'L' : 'M') + toX(p[0]).toFixed(1) + ',' + toY(p[1]).toFixed(1)).join(' ');
  const area = `${{line}} L${{toX(xs[xs.length-1]).toFixed(1)}},${{H-padB}} L${{toX(xs[0]).toFixed(1)}},${{H-padB}} Z`;
  const gradId = 'g_' + svgId;
  svg.innerHTML =
    `<defs><linearGradient id="${{gradId}}" x1="0" y1="0" x2="0" y2="1">` +
    `<stop offset="0%" stop-color="${{color}}" stop-opacity="0.22"/>` +
    `<stop offset="100%" stop-color="${{color}}" stop-opacity="0.00"/></linearGradient></defs>` +
    `<line x1="${{padL}}" y1="${{padT}}" x2="${{W-padR}}" y2="${{padT}}" stroke="rgba(255,255,255,0.05)"/>` +
    `<line x1="${{padL}}" y1="${{H-padB}}" x2="${{W-padR}}" y2="${{H-padB}}" stroke="rgba(255,255,255,0.09)"/>` +
    `<text x="4" y="${{padT+4}}" fill="#71717a" font-size="10.5">${{maxY.toFixed(3)}}</text>` +
    `<text x="4" y="${{H-padB}}" fill="#71717a" font-size="10.5">${{minY.toFixed(3)}}</text>` +
    `<path d="${{area}}" fill="url(#${{gradId}})"/>` +
    `<path d="${{line}}" fill="none" stroke="${{color}}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>`;
}}

function urlBase64ToUint8Array(base64String) {{
  const padding = '='.repeat((4 - base64String.length % 4) % 4);
  const base64 = (base64String + padding).replace(/-/g, '+').replace(/_/g, '/');
  const raw = atob(base64);
  const out = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; ++i) out[i] = raw.charCodeAt(i);
  return out;
}}

async function initServiceWorker() {{
  if ('serviceWorker' in navigator) {{
    try {{ swReg = await navigator.serviceWorker.register('/sw.js'); }} catch (e) {{}}
  }}
  updatePwaDiagnostics();
}}

async function updatePwaDiagnostics() {{
  const isHttps = location.protocol === 'https:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1';
  const isStandalone = window.navigator.standalone === true || window.matchMedia('(display-mode: standalone)').matches;
  const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent);
  document.getElementById('iosInstallGuide').style.display = (isIOS && !isStandalone) ? 'block' : 'none';

  document.getElementById('chkHttps').innerHTML = isHttps ? '<span class="st-ok">OK</span>' : '<span class="st-ng">HTTP</span>';
  document.getElementById('chkStandalone').innerHTML = isStandalone ? '<span class="st-ok">OK</span>' : '<span class="st-ng">Browser Tab</span>';
  document.getElementById('chkSw').innerHTML = swReg ? '<span class="st-ok">Active</span>' : '<span class="st-ng">Inactive</span>';

  let permText = '非対応';
  let ok = false;
  if ('Notification' in window && 'PushManager' in window && swReg) {{
    const sub = await swReg.pushManager.getSubscription();
    if (Notification.permission === 'granted' && sub) {{ permText = '購読済み'; ok = true; }}
    else if (Notification.permission === 'denied') {{ permText = 'ブロック中'; }}
    else {{ permText = '未登録'; }}
  }}
  document.getElementById('chkPerm').innerHTML = ok ? `<span class="st-ok">${{permText}}</span>` : `<span class="st-ng">${{permText}}</span>`;
}}

async function enablePush() {{
  const msg = document.getElementById('pushMsg');
  msg.className = 'toast';
  msg.textContent = '通知を有効化しています...';
  try {{
    if (!('Notification' in window) || !('PushManager' in window)) {{
      msg.className = 'toast err';
      msg.textContent = 'iOS では共有メニューからホーム画面に追加し、追加したアイコンから開いて実行してください。';
      return;
    }}
    if (!swReg) swReg = await navigator.serviceWorker.register('/sw.js');
    await navigator.serviceWorker.ready;
    const perm = await Notification.requestPermission();
    if (perm !== 'granted') {{
      msg.className = 'toast err';
      msg.textContent = '通知が許可されませんでした (' + perm + ')';
      updatePwaDiagnostics();
      return;
    }}
    const keyRes = await fetch(apiUrl('/api/push/vapid-key'));
    const {{ public_key }} = await keyRes.json();
    let sub = await swReg.pushManager.getSubscription();
    if (!sub) {{
      sub = await swReg.pushManager.subscribe({{
        userVisibleOnly: true,
        applicationServerKey: urlBase64ToUint8Array(public_key),
      }});
    }}
    const saveRes = await fetch(apiUrl('/api/push/subscribe'), {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify(sub.toJSON()),
    }});
    const d = await saveRes.json();
    msg.textContent = `購読を登録しました（登録端末: ${{d.count}}）。テスト送信で確認してください。`;
    updatePwaDiagnostics();
    refresh();
  }} catch (e) {{
    msg.className = 'toast err';
    msg.textContent = 'エラー: ' + e;
  }}
}}

async function clearAllPush() {{
  if (!confirm('登録されている全端末のプッシュ通知を解除しますか？')) return;
  const msg = document.getElementById('pushMsg');
  msg.className = 'toast';
  msg.textContent = '全端末の通知登録を解除しています...';
  try {{
    if (swReg && swReg.pushManager) {{
      const sub = await swReg.pushManager.getSubscription();
      if (sub) await sub.unsubscribe().catch(() => {{}});
    }}
    const res = await fetch(apiUrl('/api/push/clear-all'), {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: '{{}}',
    }});
    const j = await res.json();
    document.getElementById('subCount').textContent = '登録端末: 0';
    msg.className = 'toast ok';
    msg.textContent = `全端末（${{j.cleared || 0}} 件）の通知登録を解除しました`;
    updatePwaDiagnostics();
  }} catch (e) {{
    msg.className = 'toast err';
    msg.textContent = '解除エラー: ' + e;
  }}
}}

async function sendTestPush() {{
  const msg = document.getElementById('pushMsg');
  msg.className = 'toast';
  msg.textContent = 'テスト通知を送信中...';
  try {{
    const res = await fetch(apiUrl('/api/push/test'), {{ method: 'POST' }});
    const d = await res.json();
    if (d.sent > 0) {{
      msg.textContent = `送信完了（${{d.sent}} 台）。通知バナーを確認してください。`;
    }} else {{
      msg.className = 'toast err';
      msg.textContent = d.message || ('送信失敗: ' + JSON.stringify(d.errors || d));
    }}
  }} catch (e) {{
    msg.className = 'toast err';
    msg.textContent = '通信エラー: ' + e;
  }}
}}

async function savePrefs() {{
  const prefs = {{
    task_queued: document.getElementById('pref_task_queued').checked,
    gpu_ready: document.getElementById('pref_gpu_ready').checked,
    compile_start: document.getElementById('pref_compile_start').checked,
    first_step: document.getElementById('pref_first_step').checked,
    train_done: document.getElementById('pref_train_done').checked,
    train_error: document.getElementById('pref_train_error').checked,
    checkpoint: document.getElementById('pref_checkpoint').checked,
  }};
  await fetch(apiUrl('/api/push/prefs'), {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify(prefs),
  }});
}}

async function sendControl(action) {{
  if (action === 'graceful_stop' && !confirm('現在のステップ完了後にチェックポイントを保存して安全停止しますか？')) return;
  if (action === 'force_stop' && !confirm('本当に強制停止しますか？')) return;
  const msg = document.getElementById('ctrlMsg');
  msg.className = 'toast';
  msg.textContent = '送信中...';
  try {{
    const res = await fetch(apiUrl('/api/control'), {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ run: selectedRun, action }})
    }});
    const d = await res.json();
    msg.textContent = d.message || JSON.stringify(d);
    refresh();
  }} catch (e) {{
    msg.className = 'toast err';
    msg.textContent = '通信エラー: ' + e;
  }}
}}

let prefsLoaded = false;
async function refresh() {{
  try {{
    const res = await fetch(apiUrl(`/api/state?run=${{encodeURIComponent(selectedRun)}}`));
    if (res.status === 401) {{
      document.getElementById('runTitle').textContent = '認証エラー（?token=... 付き URL で開いてください）';
      return;
    }}
    const data = await res.json();
    const sel = document.getElementById('runSelect');
    const runs = data.runs || [];
    if (runs.length && (sel.options.length !== runs.length || ![...sel.options].every((o, i) => o.value === runs[i]))) {{
      sel.innerHTML = runs.map(r => `<option value="${{r}}">${{r}}</option>`).join('');
    }}
    if (data.run) {{ selectedRun = data.run; sel.value = data.run; }}

    document.getElementById('subCount').textContent = `登録端末: ${{data.push_subscribers ?? 0}}`;
    if (!prefsLoaded && data.notify_prefs) {{
      prefsLoaded = true;
      for (const [k, v] of Object.entries(data.notify_prefs)) {{
        const el = document.getElementById('pref_' + k);
        if (el) el.checked = !!v;
      }}
    }}

    const meta = data.meta || {{}};
    const rows = data.rows || [];
    const trainMap = new Map();
    for (const r of rows) {{ if (r.phase === 'train' && r.step > 0) trainMap.set(r.step, r); }}
    const trains = [...trainMap.values()].sort((a, b) => a.step - b.step);
    const evals = rows.filter(r => r.phase === 'eval');
    const last = rows.length ? rows[rows.length - 1] : {{}};
    const cur = trains.length ? trains[trains.length - 1] : last;

    const ph = data.stop_requested ? 'stop_requested' : (last.phase || data.phase_override || 'waiting');
    const phEl = document.getElementById('phasePill');
    phEl.textContent = ph;
    phEl.className = 'phase-pill ' + (ph === 'GPU確保中' || ph === '起動準備中' || ph === 'コンパイル中' ? 'stopping' : ph);
    const dot = document.getElementById('liveDot');
    dot.className = ph === 'done' ? 'dot idle' : (ph === 'stop_requested' || ph === 'stopping' || ph === 'GPU確保中' || ph === '起動準備中' || ph === 'コンパイル中' ? 'dot warn' : 'dot');

    document.getElementById('runTitle').textContent = meta.title || data.run || 'ランなし';
    const ci = data.colab_info || {{}};
    const gpuStr = ci.gpu_hw ? `GPU: ${{ci.gpu_hw}}` : '';
    const ccuStr = ci.ccu_balance ? `CCU: ${{ci.ccu_balance}} (${{ci.ccu_rate || '0/hr'}})` : '';
    const actStr = (ci.active_sessions !== undefined && ci.active_sessions !== '') ? `Active: ${{ci.active_sessions}}` : '';
    const hostStr = data.colab_session ? `Colab: ${{data.colab_session}}` : (meta.pid ? `PID: ${{meta.pid}}` : 'local');
    const qi = data.queue_info || {{}};
    qActive = (ph === 'GPU確保中' || ph === '起動準備中' || ph === 'コンパイル中');
    qStartTs = qi.start_ts || 0;
    qLastReqTs = qi.last_req_ts || 0;
    qRound = qi.round || 0;
    qLastGpu = qi.last_gpu || '';
    const qb = document.getElementById('queueBar');
    if (qb) qb.className = 'queue-bar' + (qActive ? ' show' : '');
    if (!qActive) {{
      const elKpi = document.getElementById('elapsed');
      if (elKpi) elKpi.dataset.mode = 'train';
    }}
    document.getElementById('runSub').textContent = [hostStr, gpuStr, actStr, ccuStr, `lr=${{meta.lr ?? cur.lr ?? '-'}}`].filter(Boolean).join(' · ');

    const step = cur.step ?? 0, total = cur.total_steps ?? meta.steps ?? 0;
    const pct = total > 0 ? Math.min(100, (step / total) * 100) : 0;
    document.getElementById('stepText').textContent = `Step ${{step}} / ${{total || '?'}} (${{pct.toFixed(1)}}%)`;
    document.getElementById('progFill').style.width = `${{pct}}%`;
    let eta = '-';
    if (step > 0 && total > step && trains.length >= 2) {{
      const startIdx = Math.max(1, trains.length - 40);
      const stepDts = [];
      for (let i = startIdx; i < trains.length; i++) {{
        const ds1 = (trains[i].step ?? 0) - (trains[i - 1].step ?? 0);
        const dt1 = (trains[i].elapsed_sec ?? 0) - (trains[i - 1].elapsed_sec ?? 0);
        if (ds1 > 0 && dt1 > 0) stepDts.push(dt1 / ds1);
      }}
      if (stepDts.length > 0) {{
        stepDts.sort((a, b) => a - b);
        const medDt = stepDts[Math.floor(stepDts.length / 2)];
        const remSec = medDt * (total - step);
        const fin = new Date(Date.now() + remSec * 1000);
        const hh = String(fin.getHours()).padStart(2, '0');
        const mm = String(fin.getMinutes()).padStart(2, '0');
        eta = `${{fmtSec(remSec)}} (${{hh}}:${{mm}}頃)`;
      }}
    }}
    document.getElementById('etaText').textContent = `残り目安: ${{eta}}`;

    const isGenMode = (data.meta && data.meta.mode === 'ja_think_vllm_gen');
    const hasSamplingBest = !isGenMode && evals.some(e => e.select_metric === 'sampling_tau' && e.sampling_tau !== undefined);
    const hasGreedyBest = !isGenMode && !hasSamplingBest && evals.some(e => e.select_metric === 'greedy_tau' && e.greedy_tau !== undefined);
    document.getElementById('lblLoss').textContent = isGenMode ? '上限到達率 (%)' : 'Loss (LK+D-PACE)';
    document.getElementById('lblTau').textContent = isGenMode ? '自然終了率 (%)' : '平均受理長 τ';
    document.getElementById('lblBestTau').textContent = isGenMode ? '累計生成 (M tok)' : (hasSamplingBest ? 'Best Sampling τ' : (hasGreedyBest ? 'Best Greedy τ' : 'Best Val τ'));
    document.getElementById('lblTps').textContent = isGenMode ? '生成速度 (tok/s)' : '速度 (tok/s)';
    if (isGenMode) {{
      document.getElementById('loss').textContent = cur.loss !== undefined ? (cur.loss * 100).toFixed(1) + '%' : '-';
      document.getElementById('tau').textContent = cur.mean_tau !== undefined ? (cur.mean_tau * 100).toFixed(1) + '%' : '-';
      document.getElementById('bestTau').textContent = cur.total_teacher_m_tok !== undefined ? cur.total_teacher_m_tok.toFixed(2) + 'M' : '-';
    }} else {{
      document.getElementById('loss').textContent = cur.loss !== undefined ? cur.loss.toFixed(4) : '-';
      document.getElementById('tau').textContent = cur.mean_tau !== undefined ? cur.mean_tau.toFixed(3) : '-';
      const bestEval = evals.length
        ? Math.max(...evals.map(e => (hasSamplingBest ? (e.sampling_tau ?? e.mean_tau ?? 0) : (hasGreedyBest ? (e.greedy_tau ?? e.mean_tau ?? 0) : (e.mean_tau || 0)))))
        : (last.best_tau ?? null);
      document.getElementById('bestTau').textContent = bestEval ? bestEval.toFixed(3) : '-';
    }}
    document.getElementById('tps').textContent = cur.tok_per_sec !== undefined ? cur.tok_per_sec.toFixed(0) : '-';
    document.getElementById('vram').textContent = cur.vram_gb !== undefined ? cur.vram_gb.toFixed(1) : '-';
    document.getElementById('elapsed').textContent = fmtSec(last.elapsed_sec ?? cur.elapsed_sec);
    document.getElementById('lastUpd').textContent = new Date().toLocaleTimeString();

    drawAreaChart('lossChart', 'lossRange', trains.map(r => [r.step, r.loss]), '#e4e4e7');
    window._lastTrains = trains;
    window._lastEvals = evals;
    renderTauChart();

    if (cur.slot_acc) {{
      document.getElementById('slotBars').innerHTML = cur.slot_acc.map((v, i) =>
        `<div class="bar-col"><div class="bar-val">${{(v*100).toFixed(0)}}%</div>` +
        `<div class="bar-track"><div class="bar" style="height:${{Math.max(4, v*100)}}%"></div></div>` +
        `<div class="bar-lbl">S${{i+1}}</div></div>`
      ).join('');
    }} else {{
      document.getElementById('slotBars').innerHTML = '<div class="hero-sub">学習開始後に表示されます</div>';
    }}

    const logEl = document.getElementById('logText');
    logEl.textContent = data.log_tail || '(ログ待機中...)';
    if (document.getElementById('autoScroll').checked) logEl.scrollTop = logEl.scrollHeight;

    document.getElementById('histBody').innerHTML = rows.slice(-20).reverse().map(r => {{
      const sMode = (r.phase === 'eval' && r.select_metric === 'sampling_tau' && r.sampling_tau !== undefined);
      const gMode = !sMode && (r.phase === 'eval' && r.select_metric === 'greedy_tau' && r.greedy_tau !== undefined);
      const tauDisp = sMode ? `${{r.sampling_tau.toFixed(3)}} (s)` : (gMode ? `${{r.greedy_tau.toFixed(3)}} (g)` : (r.mean_tau?.toFixed?.(3) ?? '-'));
      const slotsArr = sMode && r.sampling_slot_acc ? r.sampling_slot_acc : (gMode && r.greedy_slot_acc ? r.greedy_slot_acc : r.slot_acc);
      return `<tr><td>${{r.step ?? '-'}}</td><td>${{r.phase ?? '-'}}</td><td>${{r.loss?.toFixed?.(4) ?? '-'}}</td>` +
        `<td>${{tauDisp}}</td><td>${{slotsArr ? slotsArr.map(x => (x*100).toFixed(0)).join('/') : '-'}}</td>` +
        `<td>${{r.tok_per_sec?.toFixed?.(0) ?? '-'}}</td></tr>`;
    }}).join('');
  }} catch (e) {{}}
}}

initServiceWorker();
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
    def _run_mtime(d: Path) -> float:
        mt = d.stat().st_mtime
        for fn in ("train.log", "metrics.jsonl", "launch.log", "run_meta.json"):
            fp = d / fn
            if fp.exists():
                mt = max(mt, fp.stat().st_mtime)
        return mt

    if runs_root.exists():
        for d in sorted(runs_root.iterdir(), key=_run_mtime, reverse=True):
            if d.is_dir() and ((d / "metrics.jsonl").exists() or (d / "run_meta.json").exists() or (d / "train.log").exists()):
                found[d.name] = d
    return found


def start_colab_poller(session: str, remote_dir: str, local_dir: Path, poll_sec: float) -> None:
    def _loop() -> None:
        local_dir.mkdir(parents=True, exist_ok=True)
        while True:
            cur_sess = session
            as_file = local_dir / "active_session.txt"
            if as_file.exists():
                s_txt = as_file.read_text(encoding="utf-8", errors="ignore").strip()
                if s_txt:
                    cur_sess = s_txt
            for fname in ("run_meta.json", "metrics.jsonl", "train.log"):
                try:
                    subprocess.run(
                        ["colab", "download", "-s", cur_sess, f"{remote_dir.rstrip('/')}/{fname}", str(local_dir / fname)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=15,
                    )
                except Exception:
                    pass
            time.sleep(poll_sec)

    threading.Thread(target=_loop, daemon=True).start()


_COLAB_INFO_CACHE: dict = {"ts": 0.0, "ccu_balance": "", "ccu_rate": "", "active_sessions": "0", "gpu_hw": "確保待ち"}


from datetime import datetime
import re

_NOTIFIED_FILE = Path.home() / ".cache" / "qsa-dfly2-webui" / "notified_runs.json"


def _load_notified() -> dict:
    if _NOTIFIED_FILE.exists():
        try:
            d = json.loads(_NOTIFIED_FILE.read_text(encoding="utf-8"))
            return {
                "best_step": dict(d.get("best_step", {})),
                "err_sigs": set(d.get("err_sigs", [])),
                "compile_runs": set(d.get("compile_runs", [])),
                "first_step_runs": set(d.get("first_step_runs", [])),
            }
        except Exception:
            pass
    return {"best_step": {}, "err_sigs": set(), "compile_runs": set(), "first_step_runs": set()}


def _save_notified(st: dict) -> None:
    try:
        _NOTIFIED_FILE.parent.mkdir(parents=True, exist_ok=True)
        _NOTIFIED_FILE.write_text(json.dumps({
            "best_step": st["best_step"],
            "err_sigs": sorted(st["err_sigs"]),
            "compile_runs": sorted(st["compile_runs"]),
            "first_step_runs": sorted(st["first_step_runs"]),
        }, indent=2), encoding="utf-8")
    except Exception:
        pass


_NOTIFIED_STATE: dict = _load_notified()


def parse_launch_log_queue(lines: list[str]) -> dict:
    start_ts = 0.0
    last_req_ts = 0.0
    rnd = 0
    last_gpu = ""
    ts_re = re.compile(r"^\[(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2})\]")
    req_re = re.compile(r"\[Round (\d+)\] Requesting Colab GPU: ([^.]+)")
    for ln in lines:
        m_ts = ts_re.search(ln)
        t_val = 0.0
        if m_ts:
            try:
                t_val = datetime.fromisoformat(m_ts.group(1)).timestamp()
            except Exception:
                t_val = 0.0
        if t_val > 0 and start_ts == 0.0:
            start_ts = t_val
        m_req = req_re.search(ln)
        if m_req:
            rnd = int(m_req.group(1))
            last_gpu = m_req.group(2).strip()
            if t_val > 0:
                last_req_ts = t_val
    return {"start_ts": start_ts, "last_req_ts": last_req_ts, "round": rnd, "last_gpu": last_gpu}


def check_and_notify_events(run_name: str, rows: list[dict], log_tail: str, token: str) -> None:
    try:
        changed = False
        # Only notify for the active run currently being monitored (avoid firing on historical runs!)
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
        trains = [r for r in rows if r.get("phase") == "train" and r.get("step", 0) >= 1]
        if trains and run_name not in _NOTIFIED_STATE["first_step_runs"]:
            _NOTIFIED_STATE["first_step_runs"].add(run_name)
            changed = True
            # Only push if this run is fresh (step <= 5), never for old completed runs!
            if int(trains[-1].get("step", 0)) <= 5:
                r0 = trains[0]
                webpush.broadcast_push(
                    title=f"{run_name}: 学習開始（Step {r0.get('step')} 到達）",
                    body=f"初回コンパイル完了！loss={r0.get('loss', 0):.3f} tau={r0.get('mean_tau', 0):.3f}",
                    event="first_step",
                    url=f"/?token={token}",
                )
        evals = [r for r in rows if r.get("phase") == "eval" and r.get("step", 0) > 0]
        if evals:
            ev = evals[-1]
            st = int(ev.get("step", 0))
            prev_st = int(_NOTIFIED_STATE["best_step"].get(run_name, -1))
            if st > prev_st:
                _NOTIFIED_STATE["best_step"][run_name] = st
                changed = True
                if prev_st >= 0:
                    is_sampling = ev.get("select_metric") == "sampling_tau" and ev.get("sampling_tau") is not None
                    is_greedy = (not is_sampling) and ev.get("select_metric") == "greedy_tau" and ev.get("greedy_tau") is not None
                    if is_sampling:
                        tau = ev.get("sampling_tau")
                        dt = ev.get("domain_sampling_tau") or ev.get("domain_tau") or ev.get("domain_val_tau") or {}
                        lbl = "sampling_tau"
                        orc_s = ""
                    elif is_greedy:
                        tau = ev.get("greedy_tau")
                        dt = ev.get("domain_greedy_tau") or ev.get("domain_tau") or ev.get("domain_val_tau") or {}
                        lbl = "greedy_tau"
                        orc_s = f" (oracle={ev['oracle_greedy_tau']:.2f})" if ev.get("oracle_greedy_tau") is not None else ""
                    else:
                        tau = ev.get("mean_tau", ev.get("val_tau", 0.0))
                        dt = ev.get("domain_tau") or ev.get("domain_val_tau") or {}
                        lbl = "val_tau"
                        orc_s = ""
                    dom_s = " ".join(f"{k}={v:.2f}" for k, v in dt.items()) if dt else ""
                    webpush.broadcast_push(
                        title=f"{run_name}: Eval Step {st} (チェックポイント更新)",
                        body=f"{lbl}={tau:.3f}{orc_s} {dom_s}".strip(),
                        event="checkpoint",
                        url=f"/?token={token}",
                    )
        for pat in ("Traceback (most recent call last)", "CUDA out of memory", "FATAL:", "ERROR:"):
            if pat in log_tail:
                sig = f"{run_name}:{pat}"
                if sig not in _NOTIFIED_STATE["err_sigs"]:
                    _NOTIFIED_STATE["err_sigs"].add(sig)
                    changed = True
                    webpush.broadcast_push(
                        title=f"{run_name}: エラー/例外を検知",
                        body=f"ログに '{pat}' を検出しました。WebUIで詳細を確認してください。",
                        event="train_error",
                        url=f"/?token={token}",
                    )
                break
        if changed:
            _save_notified(_NOTIFIED_STATE)
    except Exception:
        pass


def get_colab_info(session: str) -> dict:
    now = time.time()
    if now - _COLAB_INFO_CACHE["ts"] < 30.0:
        return dict(_COLAB_INFO_CACHE)
    info = dict(_COLAB_INFO_CACHE)
    info["ts"] = now
    try:
        out = subprocess.check_output(["colab", "usage"], stderr=subprocess.STDOUT, timeout=10).decode("utf-8", errors="ignore")
        for line in out.splitlines():
            if "Current balance:" in line:
                info["ccu_balance"] = line.split("Current balance:", 1)[1].strip()
            elif "Usage rate:" in line:
                info["ccu_rate"] = line.split("Usage rate:", 1)[1].strip()
            elif "Active assignments:" in line:
                info["active_sessions"] = line.split("Active assignments:", 1)[1].strip()
    except Exception:
        pass
    try:
        sout = subprocess.check_output(["colab", "sessions"], stderr=subprocess.STDOUT, timeout=10).decode("utf-8", errors="ignore")
        gpu_hw = "確保待ち"
        for line in sout.splitlines():
            if (f"[{session}" in line) or (not session and "Hardware:" in line):
                if "Hardware:" in line:
                    hw = line.split("Hardware:", 1)[1].split("|")[0].strip()
                    gpu_hw = hw
                    break
        info["gpu_hw"] = gpu_hw
    except Exception:
        pass
    _COLAB_INFO_CACHE.update(info)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Chic iOS PWA Training Monitor & Control WebUI")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--colab-session", type=str, default="")
    parser.add_argument("--remote-dir", type=str, default="/content/runs/smoke")
    parser.add_argument("--poll-sec", type=float, default=5.0)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--token", type=str, default="")
    args = parser.parse_args()

    token = args.token or secrets.token_urlsafe(12)
    vapid = webpush.load_or_create_vapid()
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

        def _send_bytes(self, code: int, ctype: str, body: bytes, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: dict) -> None:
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
                    "name": "Colab WebUI",
                    "short_name": "Colab WebUI",
                    "start_url": f"/?token={token}",
                    "scope": "/",
                    "display": "standalone",
                    "background_color": "#09090b",
                    "theme_color": "#09090b",
                    "icons": [
                        {"src": "/icon-192.png?v=3", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
                        {"src": "/icon-512.png?v=3", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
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
                    llp = rdir / "launch.log"
                    phase_override = ""
                    queue_info = {}
                    if llp.exists():
                        ll_lines = llp.read_text(encoding="utf-8", errors="ignore").splitlines()
                        queue_info = parse_launch_log_queue(ll_lines)
                    else:
                        ll_lines = []
                    if lp.exists() and lp.stat().st_size > 0:
                        lines = lp.read_text(encoding="utf-8", errors="ignore").splitlines()
                        log_tail = "\n".join(lines[-120:])
                        if not rows:
                            full_txt = "\n".join(lines)
                            if "[prompts]" in full_txt or "[vllm]" in full_txt or "[shard " in full_txt or "[progress]" in full_txt:
                                import re as _re
                                _m_gen = _re.search(r"\[gen\] model=(\S+) quant=(\S+)(?: kv=(\S+))? prompts=(\d+)", full_txt)
                                _total_prompts = int(_m_gen.group(4)) if _m_gen else 30000
                                _m_vload = _re.search(r"\[vllm\] loaded .+ vram=([0-9.]+)GB", full_txt)
                                _last_vram = float(_m_vload.group(1)) if _m_vload else None
                                _cum_sec = 0.0
                                for _ln in lines:
                                    _mp = _re.search(
                                        r"\[progress\] done=(\d+)/(\d+) active=(\d+) gen_tok=([0-9.]+)M \([^,]+, ([0-9.]+) tok/s, avg=([0-9.]+) tok/s\) vram=([0-9.]+)GB stop=([0-9.]+)% \(\d+/\d+\) elapsed=([0-9.]+)s",
                                        _ln,
                                    )
                                    if _mp:
                                        _done, _totp = int(_mp.group(1)), int(_mp.group(2))
                                        _tot_m = float(_mp.group(4))
                                        _tps = float(_mp.group(5))
                                        _vram = float(_mp.group(7))
                                        _stop_r = float(_mp.group(8)) / 100.0
                                        _el = float(_mp.group(9))
                                        _last_vram = _vram
                                        rows.append({
                                            "phase": "train",
                                            "step": _done,
                                            "total_steps": _totp,
                                            "tok_per_sec": round(_tps, 1),
                                            "teacher_tok_per_sec": round(_tps, 1),
                                            "total_teacher_m_tok": _tot_m,
                                            "mean_tau": round(_stop_r, 4),
                                            "loss": round(1.0 - _stop_r, 4),
                                            "vram_gb": round(_vram, 1),
                                            "elapsed_sec": round(_el, 1),
                                        })
                                        continue
                                    _ms_new = _re.search(
                                        r"\[shard (\d+)/(\d+)\] saved=(\d+)/(\d+) stop=(\d+)/(\d+) gen_tok=([0-9.]+)K in ([0-9.]+)s \(([0-9.]+) tok/s\) vram=([0-9.]+)GB \| total=(\d+)/(\d+) rows, ([0-9.]+)M gen tok",
                                        _ln,
                                    )
                                    if _ms_new:
                                        _stop_c, _bsz = int(_ms_new.group(5)), int(_ms_new.group(6))
                                        _dt, _tps = float(_ms_new.group(8)), float(_ms_new.group(9))
                                        _vram = float(_ms_new.group(10))
                                        _done, _totp = int(_ms_new.group(11)), int(_ms_new.group(12))
                                        _tot_m = float(_ms_new.group(13))
                                        _last_vram = _vram
                                        _cum_sec += _dt
                                        rows.append({
                                            "phase": "train",
                                            "step": _done,
                                            "total_steps": _totp,
                                            "tok_per_sec": round(_tps, 1),
                                            "teacher_tok_per_sec": round(_tps, 1),
                                            "total_teacher_m_tok": _tot_m,
                                            "mean_tau": round(_stop_c / max(1, _bsz), 4),
                                            "loss": round(1.0 - _stop_c / max(1, _bsz), 4),
                                            "vram_gb": round(_vram, 1),
                                            "elapsed_sec": round(_cum_sec, 1),
                                        })
                                        continue
                                    _ms = _re.search(
                                        r"\[shard (\d+)/(\d+)\] kept=(\d+)/(\d+) gen_tok=([0-9.]+)K in ([0-9.]+)s \(([0-9.]+) tok/s\) \| total=(\d+) rows, ([0-9.]+)M gen tok",
                                        _ln,
                                    )
                                    if _ms:
                                        _si, _ns = int(_ms.group(1)), int(_ms.group(2))
                                        _kept, _bsz = int(_ms.group(3)), int(_ms.group(4))
                                        _dt, _tps = float(_ms.group(6)), float(_ms.group(7))
                                        _tot_m = float(_ms.group(9))
                                        _cum_sec += _dt
                                        rows.append({
                                            "phase": "train",
                                            "step": _si + 1,
                                            "total_steps": _ns,
                                            "tok_per_sec": round(_tps, 1),
                                            "teacher_tok_per_sec": round(_tps, 1),
                                            "total_teacher_m_tok": _tot_m,
                                            "mean_tau": round(_kept / max(1, _bsz), 3),
                                            "loss": round(1.0 - _kept / max(1, _bsz), 4),
                                            "elapsed_sec": round(_cum_sec, 1),
                                        })
                                if not rows and _last_vram is not None:
                                    rows.append({
                                        "phase": "train",
                                        "step": 0,
                                        "total_steps": _total_prompts,
                                        "vram_gb": round(_last_vram, 1),
                                        "elapsed_sec": 0.0,
                                    })
                                if not meta:
                                    _qtag = f"{_m_gen.group(2).upper()}" + (f"/{_m_gen.group(3).upper()}-KV" if (_m_gen and _m_gen.group(3)) else "") if _m_gen else "FP8/FP8-KV"
                                    meta = {
                                        "mode": "ja_think_vllm_gen",
                                        "model_id": f"{_m_gen.group(1)} ({_qtag})" if _m_gen else "Qwen/Qwen3.8-27B (FP8/FP8-KV)",
                                        "total_steps": _total_prompts,
                                    }
                                if "[gen] ALL DONE" in full_txt:
                                    phase_override = "生成完了"
                                elif rows or "[vllm] loaded " in full_txt:
                                    phase_override = "データ生成中"
                                else:
                                    phase_override = "vLLM起動中"
                            elif "Starting stratified online training" in log_tail:
                                phase_override = "コンパイル中"
                    elif ll_lines:
                        log_tail = "\n".join(ll_lines[-80:])
                        if not rows:
                            recent = "\n".join(ll_lines[-10:])
                            if "Requesting Colab GPU" in recent or "Creating session" in recent or "retrying" in recent:
                                phase_override = "GPU確保中"
                            elif "Starting Phase" in recent or "Downloading" in recent or "Setting up" in recent:
                                phase_override = "起動準備中"
                    stop_req = (rdir / "STOP").exists()
                    if run_name:
                        check_and_notify_events(run_name, rows, log_tail, token)
                else:
                    phase_override = ""
                    queue_info = {}

                colab_info = get_colab_info(args.colab_session) if args.colab_session else {}
                self._send_json(
                    200,
                    {
                        "phase_override": phase_override,
                        "queue_info": queue_info,
                        "server_now": time.time(),
                        "colab_info": colab_info,
                        "runs": list(runs.keys()),
                        "run": run_name,
                        "meta": meta,
                        "rows": rows,
                        "log_tail": log_tail,
                        "stop_requested": stop_req,
                        "colab_session": args.colab_session,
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
                    title="Colab WebUI",
                    body="iOS PWA プッシュ通知のテスト送信に成功しました。",
                    event="test",
                    url=f"/?token={token}",
                    force=True,
                )
                self._send_json(200, res)
                return

            if parsed.path == "/api/notify":
                res = webpush.broadcast_push(
                    title=body.get("title", "Colab WebUI"),
                    body=body.get("body", ""),
                    event=body.get("event", "gpu_ready"),
                    url=f"/?token={token}",
                    force=bool(body.get("force", False)),
                )
                self._send_json(200, res)
                return

            if parsed.path == "/api/control":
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
                        remote_stop = f"{args.remote_dir.rstrip('/')}/STOP"
                        proc = None
                        try:
                            proc = subprocess.Popen(
                                ["colab", "exec", "-s", args.colab_session, "-f", "/dev/stdin"],
                                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            )
                            proc.communicate(
                                f"open({remote_stop!r}, 'w').write('stop')\n".encode("utf-8"),
                                timeout=15,
                            )
                            msg += f" + Colab({args.colab_session}) へ送信"
                        except subprocess.TimeoutExpired:
                            if proc is not None:
                                proc.kill()
                                proc.communicate()
                        except Exception:
                            if proc is not None and proc.poll() is None:
                                proc.kill()
                                proc.communicate()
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
                return

            self._send_json(404, {"error": "Not found"})

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"TOKEN={token}", flush=True)
    print(f"VAPID_PUBLIC={vapid['public_b64u']}", flush=True)
    print(f"LOCAL_URL=http://127.0.0.1:{args.port}/?token={token}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
