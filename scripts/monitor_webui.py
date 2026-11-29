"""Modern iOS-compliant PWA Real-time Training Monitor & Control WebUI.

Features:
- Apple HIG-inspired dark glassmorphism mobile UI with bottom tab bar and safe-area support
- Full iOS 16.4+ PWA support: dynamic manifest.webmanifest (preserves auth token),
  apple-touch-icon PNGs, Service Worker (/sw.js), and RFC 8291/8292 Web Push (VAPID + aes128gcm)
- Settings screen with iOS PWA diagnostics, one-tap Push Enable, Test Notification button,
  per-event toggles (GPU acquired / Training done / Error / Checkpoint), and Graceful/Force Stop
- Multi-run switcher (--runs-root) and external notification endpoint (POST /api/notify)

Usage:
  python3 scripts/monitor_webui.py --runs-root ~/projects/qsa-dfly2/runs --host 0.0.0.0 --port 8765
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

SW_JS = """self.addEventListener('install', (event) => {
  self.skipWaiting();
});
self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});
self.addEventListener('push', (event) => {
  let data = { title: 'Training Monitor', body: '新しい更新があります', url: '/', tag: 'qsa-dfly2' };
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

_ICON_CACHE: dict[int, bytes] = {}


def make_icon_png(size: int) -> bytes:
    if size in _ICON_CACHE:
        return _ICON_CACHE[size]
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (size, size), (10, 14, 24, 255))
    draw = ImageDraw.Draw(img)
    # Subtle gradient background
    for y in range(size):
        t = y / max(1, size - 1)
        r = int(12 + 16 * t)
        g = int(20 + 28 * t)
        b = int(42 + 46 * t)
        draw.line([(0, y), (size, y)], fill=(r, g, b, 255))
    # Rounded accent ring & stylized pulse curve
    pad = int(size * 0.14)
    lw = max(3, size // 28)
    draw.rounded_rectangle([pad, pad, size - pad, size - pad], radius=int(size * 0.22), outline=(77, 163, 255, 220), width=lw)
    pts = [
        (size * 0.22, size * 0.62),
        (size * 0.36, size * 0.56),
        (size * 0.48, size * 0.66),
        (size * 0.62, size * 0.36),
        (size * 0.78, size * 0.30),
    ]
    draw.line(pts, fill=(52, 211, 153, 255), width=max(4, size // 20), joint="curve")
    cx, cy = pts[-1]
    cr = max(5, size // 22)
    draw.ellipse([cx - cr, cy - cr, cx + cr, cy + cr], fill=(52, 211, 153, 255))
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
<meta name="theme-color" content="#07090f" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
<meta name="apple-mobile-web-app-title" content="DFly2 Monitor" />
<link rel="manifest" href="/manifest.webmanifest?token={token}" />
<link rel="apple-touch-icon" sizes="192x192" href="/icon-192.png" />
<link rel="icon" type="image/png" href="/icon-192.png" />
<title>DFly2 Monitor</title>
<style>
  :root {{
    --bg: #07090f;
    --surface: rgba(20, 25, 38, 0.82);
    --surface-solid: #141926;
    --surface-hi: rgba(31, 40, 61, 0.72);
    --border: rgba(255, 255, 255, 0.08);
    --text: #f3f6fc;
    --muted: #8b95ab;
    --blue: #5aa9ff;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --purple: #a78bfa;
    --safe-top: env(safe-area-inset-top, 0px);
    --safe-bot: env(safe-area-inset-bottom, 0px);
  }}
  * {{ box-sizing: border-box; -webkit-tap-highlight-color: transparent; }}
  html, body {{
    margin: 0; padding: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Hiragino Sans", sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  body {{
    padding-top: calc(58px + var(--safe-top));
    padding-bottom: calc(82px + var(--safe-bot));
    background-image:
      radial-gradient(circle at 15% -10%, rgba(90,169,255,0.16), transparent 42%),
      radial-gradient(circle at 90% 5%, rgba(52,211,153,0.10), transparent 36%);
    min-height: 100vh;
  }}
  header {{
    position: fixed; top: 0; left: 0; right: 0; z-index: 30;
    padding: calc(10px + var(--safe-top)) 16px 10px;
    background: rgba(7, 9, 15, 0.78);
    backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
    border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
  }}
  .brand {{ display: flex; align-items: center; gap: 10px; }}
  .dot {{
    width: 9px; height: 9px; border-radius: 50%; background: var(--green);
    box-shadow: 0 0 10px var(--green); animation: pulse 2s infinite;
  }}
  .dot.idle {{ background: var(--muted); box-shadow: none; animation: none; }}
  .dot.warn {{ background: var(--amber); box-shadow: 0 0 10px var(--amber); }}
  @keyframes pulse {{ 0%,100% {{ opacity: 1; transform: scale(1); }} 50% {{ opacity: .45; transform: scale(.85); }} }}
  .brand-title {{ font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }}
  .phase-pill {{
    font-size: 11px; font-weight: 700; padding: 4px 10px; border-radius: 999px;
    background: rgba(90,169,255,0.16); color: var(--blue); border: 1px solid rgba(90,169,255,0.28);
  }}
  .phase-pill.train {{ background: rgba(52,211,153,0.15); color: var(--green); border-color: rgba(52,211,153,0.3); }}
  .phase-pill.provisioning, .phase-pill.extract {{ background: rgba(167,139,250,0.16); color: var(--purple); border-color: rgba(167,139,250,0.3); }}
  .phase-pill.stopping, .phase-pill.stop_requested {{ background: rgba(251,191,36,0.16); color: var(--amber); border-color: rgba(251,191,36,0.3); }}
  .phase-pill.done {{ background: rgba(139,149,171,0.15); color: var(--muted); border-color: var(--border); }}

  main {{ max-width: 760px; margin: 0 auto; padding: 12px 14px; }}
  .panel {{ display: none; animation: fadeIn .18s ease; }}
  .panel.active {{ display: block; }}
  @keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(4px); }} to {{ opacity: 1; transform: none; }} }}

  .run-picker {{
    display: flex; gap: 8px; margin-bottom: 12px;
  }}
  select {{
    flex: 1; appearance: none; -webkit-appearance: none;
    background: var(--surface-solid) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%238b95ab' stroke-width='2.5'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E") no-repeat right 12px center;
    color: var(--text); border: 1px solid var(--border); border-radius: 14px;
    padding: 11px 34px 11px 14px; font-size: 14px; font-weight: 600;
  }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 18px;
    padding: 15px; margin-bottom: 12px; backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
  }}
  .card-title {{ font-size: 13px; font-weight: 600; color: var(--muted); margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; }}
  .hero-title {{ font-size: 16px; font-weight: 700; margin-bottom: 4px; letter-spacing: -0.01em; }}
  .hero-sub {{ font-size: 12.5px; color: var(--muted); line-height: 1.45; }}

  .prog-meta {{ display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); margin: 12px 0 6px; font-variant-numeric: tabular-nums; }}
  .prog-track {{ height: 9px; border-radius: 999px; background: rgba(255,255,255,0.06); overflow: hidden; }}
  .prog-fill {{ height: 100%; width: 0%; border-radius: 999px; background: linear-gradient(90deg, var(--blue), var(--green)); transition: width .35s cubic-bezier(.4,0,.2,1); }}

  .kpi-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-bottom: 12px; }}
  @media (min-width: 560px) {{ .kpi-grid {{ grid-template-columns: repeat(3, 1fr); }} }}
  .kpi {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 16px; padding: 13px 14px;
  }}
  .kpi-label {{ font-size: 11.5px; color: var(--muted); font-weight: 500; }}
  .kpi-val {{ font-size: 23px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }}

  .bars {{ display: flex; gap: 10px; align-items: flex-end; height: 112px; padding-top: 10px; }}
  .bar-col {{ flex: 1; text-align: center; }}
  .bar-val {{ font-size: 12px; font-weight: 700; margin-bottom: 5px; font-variant-numeric: tabular-nums; }}
  .bar-track {{ height: 74px; background: rgba(255,255,255,0.05); border-radius: 8px; display: flex; align-items: flex-end; overflow: hidden; }}
  .bar {{ width: 100%; background: linear-gradient(180deg, var(--green), rgba(52,211,153,0.45)); border-radius: 8px 8px 0 0; min-height: 3px; transition: height .3s; }}
  .bar-lbl {{ font-size: 11px; color: var(--muted); margin-top: 5px; font-weight: 600; }}

  svg.chart {{ width: 100%; height: 185px; display: block; }}

  pre.logbox {{
    margin: 0; background: #05070c; border: 1px solid var(--border); border-radius: 14px;
    padding: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.5px; line-height: 1.5; color: #cbd5e1;
    height: calc(100vh - 255px - var(--safe-top) - var(--safe-bot)); min-height: 280px;
    overflow: auto; white-space: pre-wrap; word-break: break-word;
  }}

  table {{ width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }}
  th, td {{ text-align: right; padding: 8px 5px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 11px; }}
  th:first-child, td:first-child {{ text-align: left; }}

  .btn {{
    border: none; border-radius: 14px; padding: 13px 16px; font-size: 14px; font-weight: 700;
    cursor: pointer; width: 100%; color: #fff; display: flex; align-items: center; justify-content: center; gap: 8px;
    transition: transform .1s, opacity .15s;
  }}
  .btn:active {{ transform: scale(0.98); opacity: .88; }}
  .btn-primary {{ background: linear-gradient(135deg, #3b82f6, #2563eb); }}
  .btn-green {{ background: linear-gradient(135deg, #10b981, #059669); }}
  .btn-warn {{ background: linear-gradient(135deg, #d97706, #b45309); }}
  .btn-red {{ background: linear-gradient(135deg, #ef4444, #b91c1c); }}
  .btn-ghost {{ background: rgba(255,255,255,0.07); color: var(--text); border: 1px solid var(--border); }}
  .btn-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}

  .check-item {{
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 0; border-bottom: 1px solid var(--border); font-size: 13.5px;
  }}
  .check-item:last-child {{ border-bottom: none; }}
  .badge-ok {{ color: var(--green); font-weight: 700; font-size: 12px; }}
  .badge-ng {{ color: var(--amber); font-weight: 700; font-size: 12px; }}
  .ios-guide {{
    background: rgba(90,169,255,0.10); border: 1px solid rgba(90,169,255,0.28);
    border-radius: 14px; padding: 12px; font-size: 12.5px; line-height: 1.55; margin-bottom: 12px;
  }}

  /* iOS Switch */
  .switch {{ position: relative; display: inline-block; width: 46px; height: 27px; flex-shrink: 0; }}
  .switch input {{ opacity: 0; width: 0; height: 0; }}
  .slider {{
    position: absolute; cursor: pointer; inset: 0; background: rgba(255,255,255,0.16);
    border-radius: 999px; transition: .2s;
  }}
  .slider:before {{
    content: ""; position: absolute; height: 21px; width: 21px; left: 3px; bottom: 3px;
    background: #fff; border-radius: 50%; transition: .2s; box-shadow: 0 1px 4px rgba(0,0,0,0.35);
  }}
  input:checked + .slider {{ background: var(--green); }}
  input:checked + .slider:before {{ transform: translateX(19px); }}

  .toast {{
    font-size: 12.5px; color: var(--green); margin-top: 10px; min-height: 18px; line-height: 1.45;
  }}
  .toast.err {{ color: var(--amber); }}

  nav.tabbar {{
    position: fixed; bottom: 0; left: 0; right: 0; z-index: 30;
    padding: 8px 8px calc(8px + var(--safe-bot));
    background: rgba(11, 14, 22, 0.86);
    backdrop-filter: blur(22px); -webkit-backdrop-filter: blur(22px);
    border-top: 1px solid var(--border);
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px;
  }}
  .nav-btn {{
    background: none; border: none; color: var(--muted); cursor: pointer;
    display: flex; flex-direction: column; align-items: center; gap: 3px;
    padding: 4px 0; font-size: 10.5px; font-weight: 600;
  }}
  .nav-btn.active {{ color: var(--blue); }}
  .nav-ico {{ font-size: 20px; line-height: 1; }}
</style>
</head>
<body>
  <header>
    <div class="brand">
      <span id="liveDot" class="dot"></span>
      <span class="brand-title">DFly2 Monitor</span>
    </div>
    <span id="phasePill" class="phase-pill">waiting</span>
  </header>

  <main>
    <div class="run-picker">
      <select id="runSelect" onchange="onRunChange()"></select>
    </div>

    <!-- HOME TAB -->
    <section id="tab-home" class="panel active">
      <div class="card">
        <div class="hero-title" id="runTitle">読み込み中...</div>
        <div class="hero-sub" id="runSub">-</div>
        <div class="prog-meta">
          <span id="stepText">Step 0 / 0</span>
          <span id="etaText">残り目安: -</span>
        </div>
        <div class="prog-track"><div class="prog-fill" id="progFill"></div></div>
      </div>

      <div class="kpi-grid">
        <div class="kpi"><div class="kpi-label">Loss (LK+D-PACE)</div><div class="kpi-val" id="loss" style="color:var(--blue)">-</div></div>
        <div class="kpi"><div class="kpi-label">平均受理長 τ</div><div class="kpi-val" id="tau" style="color:var(--green)">-</div></div>
        <div class="kpi"><div class="kpi-label">Best Val τ</div><div class="kpi-val" id="bestTau" style="color:var(--purple)">-</div></div>
        <div class="kpi"><div class="kpi-label">速度 (tok/s)</div><div class="kpi-val" id="tps">-</div></div>
        <div class="kpi"><div class="kpi-label">VRAM (GB)</div><div class="kpi-val" id="vram">-</div></div>
        <div class="kpi"><div class="kpi-label">経過時間</div><div class="kpi-val" id="elapsed">-</div></div>
      </div>

      <div class="card">
        <div class="card-title"><span>スロット別受理率（Slot 1〜5）</span><span id="lastUpd">-</span></div>
        <div class="bars" id="slotBars"></div>
      </div>
    </section>

    <!-- CHARTS TAB -->
    <section id="tab-charts" class="panel">
      <div class="card">
        <div class="card-title"><span>Loss 推移</span><span id="lossRange">-</span></div>
        <svg id="lossChart" class="chart" viewBox="0 0 500 185"></svg>
      </div>
      <div class="card">
        <div class="card-title"><span>平均受理長 τ 推移（高いほど高速）</span><span id="tauRange">-</span></div>
        <svg id="tauChart" class="chart" viewBox="0 0 500 185"></svg>
      </div>
      <div class="card">
        <div class="card-title"><span>ステップ履歴（直近 20 件）</span></div>
        <table>
          <thead><tr><th>Step</th><th>Phase</th><th>Loss</th><th>τ</th><th>Slots</th><th>tok/s</th></tr></thead>
          <tbody id="histBody"></tbody>
        </table>
      </div>
    </section>

    <!-- LOGS TAB -->
    <section id="tab-logs" class="panel">
      <div class="card">
        <div class="card-title">
          <span>リアルタイム出力ログ</span>
          <label style="font-size:12px;color:var(--muted);display:flex;align-items:center;gap:6px">
            <input type="checkbox" id="autoScroll" checked /> 自動追従
          </label>
        </div>
        <pre class="logbox" id="logText">ログ待機中...</pre>
      </div>
    </section>

    <!-- SETTINGS & CONTROL TAB -->
    <section id="tab-settings" class="panel">
      <div id="iosInstallGuide" class="ios-guide" style="display:none">
        <b>📱 iPhone でプッシュ通知を受け取る手順</b><br/>
        1. Safari 下部の <b>共有ボタン（□↑）</b> をタップ<br/>
        2. <b>「ホーム画面に追加」</b> を選んで追加<br/>
        3. ホーム画面の <b>DFly2 Monitor</b> アイコンから開いて下の「通知を有効にする」をタップ
      </div>

      <div class="card">
        <div class="card-title"><span>iOS PWA & 通知ステータス診断</span><span id="subCount">登録端末: 0</span></div>
        <div class="check-item"><span>HTTPS 接続（Push 必須）</span><span id="chkHttps">-</span></div>
        <div class="check-item"><span>PWA ホーム画面起動（Standalone）</span><span id="chkStandalone">-</span></div>
        <div class="check-item"><span>Service Worker</span><span id="chkSw">-</span></div>
        <div class="check-item"><span>通知許可 / Push 購読</span><span id="chkPerm">-</span></div>
        <div class="btn-row" style="margin-top:12px">
          <button class="btn btn-primary" onclick="enablePush()">🔔 通知を有効にする</button>
          <button class="btn btn-green" onclick="sendTestPush()">📨 テスト通知を送る</button>
        </div>
        <div class="toast" id="pushMsg"></div>
      </div>

      <div class="card">
        <div class="card-title"><span>自動通知を送るタイミング</span></div>
        <div class="check-item"><span>🚀 GPU 確保完了・学習開始</span><label class="switch"><input type="checkbox" id="pref_gpu_ready" onchange="savePrefs()"><span class="slider"></span></label></div>
        <div class="check-item"><span>✅ 学習完了・モデル回収完了</span><label class="switch"><input type="checkbox" id="pref_train_done" onchange="savePrefs()"><span class="slider"></span></label></div>
        <div class="check-item"><span>⚠️ エラー / 停止イベント</span><label class="switch"><input type="checkbox" id="pref_train_error" onchange="savePrefs()"><span class="slider"></span></label></div>
        <div class="check-item"><span>💾 定期チェックポイント保存</span><label class="switch"><input type="checkbox" id="pref_checkpoint" onchange="savePrefs()"><span class="slider"></span></label></div>
      </div>

      <div class="card">
        <div class="card-title"><span>学習の停止コントロール</span></div>
        <div class="hero-sub" style="margin-bottom:12px">
          <b>安全に停止</b>：現ステップ終了後にチェックポイント（final / resume_state / manifest）を保存して安全終了します。
        </div>
        <div class="btn-row">
          <button class="btn btn-warn" onclick="sendControl('graceful_stop')">⏹ 安全に停止</button>
          <button class="btn btn-red" onclick="sendControl('force_stop')">⛔ 強制停止</button>
        </div>
        <div style="margin-top:10px">
          <button class="btn btn-ghost" onclick="sendControl('clear_stop')">STOP フラグを解除</button>
        </div>
        <div class="toast" id="ctrlMsg"></div>
      </div>
    </section>
  </main>

  <nav class="tabbar">
    <button class="nav-btn active" onclick="switchTab('home', this)"><span class="nav-ico">◉</span><span>概要</span></button>
    <button class="nav-btn" onclick="switchTab('charts', this)"><span class="nav-ico">📈</span><span>グラフ</span></button>
    <button class="nav-btn" onclick="switchTab('logs', this)"><span class="nav-ico">≡</span><span>ログ</span></button>
    <button class="nav-btn" onclick="switchTab('settings', this)"><span class="nav-ico">⚙</span><span>設定・通知</span></button>
  </nav>

<script>
const urlToken = new URLSearchParams(location.search).get('token');
if (urlToken) localStorage.setItem('dfly2_token', urlToken);
const TOKEN = urlToken || localStorage.getItem('dfly2_token') || '{token}';
let selectedRun = new URLSearchParams(location.search).get('run') || '';
let swReg = null;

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

function drawAreaChart(svgId, rangeId, pts, color) {{
  const svg = document.getElementById(svgId);
  if (!pts.length) {{
    svg.innerHTML = '<text x="20" y="95" fill="#8b95ab" font-size="13">学習ステップ待機中...</text>';
    document.getElementById(rangeId).textContent = '-';
    return;
  }}
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const minX = Math.min(...xs), maxX = Math.max(...xs) || minX + 1;
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const spanY = (maxY - minY) || 1;
  document.getElementById(rangeId).textContent = `${{minY.toFixed(3)}} – ${{maxY.toFixed(3)}}`;
  const W = 500, H = 185, padL = 42, padR = 12, padT = 16, padB = 22;
  const toX = x => padL + (x - minX) / Math.max(1e-9, maxX - minX) * (W - padL - padR);
  const toY = y => H - padB - (y - minY) / spanY * (H - padT - padB);
  const line = pts.map((p, i) => (i ? 'L' : 'M') + toX(p[0]).toFixed(1) + ',' + toY(p[1]).toFixed(1)).join(' ');
  const area = `${{line}} L${{toX(xs[xs.length-1]).toFixed(1)}},${{H-padB}} L${{toX(xs[0]).toFixed(1)}},${{H-padB}} Z`;
  const gradId = 'g_' + svgId;
  svg.innerHTML =
    `<defs><linearGradient id="${{gradId}}" x1="0" y1="0" x2="0" y2="1">` +
    `<stop offset="0%" stop-color="${{color}}" stop-opacity="0.32"/>` +
    `<stop offset="100%" stop-color="${{color}}" stop-opacity="0.01"/></linearGradient></defs>` +
    `<line x1="${{padL}}" y1="${{padT}}" x2="${{W-padR}}" y2="${{padT}}" stroke="rgba(255,255,255,0.06)"/>` +
    `<line x1="${{padL}}" y1="${{H-padB}}" x2="${{W-padR}}" y2="${{H-padB}}" stroke="rgba(255,255,255,0.09)"/>` +
    `<text x="4" y="${{padT+4}}" fill="#8b95ab" font-size="11">${{maxY.toFixed(3)}}</text>` +
    `<text x="4" y="${{H-padB}}" fill="#8b95ab" font-size="11">${{minY.toFixed(3)}}</text>` +
    `<path d="${{area}}" fill="url(#${{gradId}})"/>` +
    `<path d="${{line}}" fill="none" stroke="${{color}}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>`;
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
    try {{
      swReg = await navigator.serviceWorker.register('/sw.js');
    }} catch (e) {{}}
  }}
  updatePwaDiagnostics();
}}

async function updatePwaDiagnostics() {{
  const isHttps = location.protocol === 'https:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1';
  const isStandalone = window.navigator.standalone === true || window.matchMedia('(display-mode: standalone)').matches;
  const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent);
  document.getElementById('iosInstallGuide').style.display = (isIOS && !isStandalone) ? 'block' : 'none';

  document.getElementById('chkHttps').innerHTML = isHttps ? '<span class="badge-ok">OK (HTTPS)</span>' : '<span class="badge-ng">HTTP（HTTPS URLを使用）</span>';
  document.getElementById('chkStandalone').innerHTML = isStandalone ? '<span class="badge-ok">OK (ホーム画面起動)</span>' : '<span class="badge-ng">ブラウザタブ起動</span>';
  document.getElementById('chkSw').innerHTML = swReg ? '<span class="badge-ok">登録済み</span>' : '<span class="badge-ng">未登録</span>';

  let permText = '非対応（iOSはホーム画面追加が必要）';
  let ok = false;
  if ('Notification' in window && 'PushManager' in window && swReg) {{
    const sub = await swReg.pushManager.getSubscription();
    if (Notification.permission === 'granted' && sub) {{ permText = '購読済み (受信可)'; ok = true; }}
    else if (Notification.permission === 'denied') {{ permText = 'ブロック中（iOS設定から許可）'; }}
    else {{ permText = '未許可（下のボタンで有効化）'; }}
  }}
  document.getElementById('chkPerm').innerHTML = ok ? `<span class="badge-ok">${{permText}}</span>` : `<span class="badge-ng">${{permText}}</span>`;
}}

async function enablePush() {{
  const msg = document.getElementById('pushMsg');
  msg.className = 'toast';
  msg.textContent = '通知を有効化しています...';
  try {{
    if (!('Notification' in window) || !('PushManager' in window)) {{
      msg.className = 'toast err';
      msg.textContent = 'iOS では Safari の共有ボタン →「ホーム画面に追加」し、追加したアイコンから HTTPS URL で開いてから押してください。';
      return;
    }}
    if (!swReg) swReg = await navigator.serviceWorker.register('/sw.js');
    await navigator.serviceWorker.ready;
    const perm = await Notification.requestPermission();
    if (perm !== 'granted') {{
      msg.className = 'toast err';
      msg.textContent = '通知が許可されませんでした（許可状態: ' + perm + '）';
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
    msg.textContent = `通知を有効化しました（登録端末数: ${{d.count}}）。右の「テスト通知」で確認してください！`;
    updatePwaDiagnostics();
    refresh();
  }} catch (e) {{
    msg.className = 'toast err';
    msg.textContent = '有効化エラー: ' + e;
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
      msg.textContent = `✅ テスト通知を ${{d.sent}} 台へ送信しました！iPhone の通知バナーを確認してください。`;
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
    gpu_ready: document.getElementById('pref_gpu_ready').checked,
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
  msg.textContent = 'コマンド送信中...';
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
    const trains = rows.filter(r => r.phase === 'train');
    const evals = rows.filter(r => r.phase === 'eval');
    const last = rows.length ? rows[rows.length - 1] : {{}};
    const cur = trains.length ? trains[trains.length - 1] : last;

    const ph = data.stop_requested ? 'stop_requested' : (last.phase || 'waiting');
    const phEl = document.getElementById('phasePill');
    phEl.textContent = ph;
    phEl.className = 'phase-pill ' + ph;
    const dot = document.getElementById('liveDot');
    dot.className = ph === 'done' ? 'dot idle' : (ph === 'stop_requested' || ph === 'stopping' ? 'dot warn' : 'dot');

    document.getElementById('runTitle').textContent = meta.title || data.run || 'ランなし';
    const layerStr = meta.paired_layers ? `layers=[${{meta.paired_layers.join(',')}}] γ=${{meta.gamma ?? 5}}` : '';
    const hostStr = data.colab_session ? `Colab: ${{data.colab_session}}` : (meta.pid ? `PID: ${{meta.pid}}` : 'local');
    document.getElementById('runSub').textContent = `${{layerStr}} · ${{hostStr}} · lr=${{meta.lr ?? cur.lr ?? '-'}}`;

    const step = cur.step ?? 0, total = cur.total_steps ?? meta.steps ?? 0;
    const pct = total > 0 ? Math.min(100, (step / total) * 100) : 0;
    document.getElementById('stepText').textContent = `Step ${{step}} / ${{total || '?'}} (${{pct.toFixed(1)}}%)`;
    document.getElementById('progFill').style.width = `${{pct}}%`;
    let eta = '-';
    if (step > 0 && total > step && cur.elapsed_sec > 0) {{
      eta = fmtSec((cur.elapsed_sec / step) * (total - step));
    }}
    document.getElementById('etaText').textContent = `残り目安: ${{eta}}`;

    document.getElementById('loss').textContent = cur.loss !== undefined ? cur.loss.toFixed(4) : '-';
    document.getElementById('tau').textContent = cur.mean_tau !== undefined ? cur.mean_tau.toFixed(3) : '-';
    const bestEval = evals.length ? Math.max(...evals.map(e => e.mean_tau || 0)) : (last.best_tau ?? null);
    document.getElementById('bestTau').textContent = bestEval ? bestEval.toFixed(3) : '-';
    document.getElementById('tps').textContent = cur.tok_per_sec !== undefined ? cur.tok_per_sec.toFixed(0) : '-';
    document.getElementById('vram').textContent = cur.vram_gb !== undefined ? cur.vram_gb.toFixed(1) : '-';
    document.getElementById('elapsed').textContent = fmtSec(last.elapsed_sec ?? cur.elapsed_sec);
    document.getElementById('lastUpd').textContent = new Date().toLocaleTimeString();

    drawAreaChart('lossChart', 'lossRange', trains.map(r => [r.step, r.loss]), '#5aa9ff');
    drawAreaChart('tauChart', 'tauRange', trains.map(r => [r.step, r.mean_tau]), '#34d399');

    if (cur.slot_acc) {{
      document.getElementById('slotBars').innerHTML = cur.slot_acc.map((v, i) =>
        `<div class="bar-col"><div class="bar-val">${{(v*100).toFixed(0)}}%</div>` +
        `<div class="bar-track"><div class="bar" style="height:${{Math.max(4, v*100)}}%"></div></div>` +
        `<div class="bar-lbl">Slot ${{i+1}}</div></div>`
      ).join('');
    }} else {{
      document.getElementById('slotBars').innerHTML = '<div class="hero-sub">学習開始後に表示されます</div>';
    }}

    const logEl = document.getElementById('logText');
    logEl.textContent = data.log_tail || '(ログ待機中...)';
    if (document.getElementById('autoScroll').checked) logEl.scrollTop = logEl.scrollHeight;

    document.getElementById('histBody').innerHTML = rows.slice(-20).reverse().map(r =>
      `<tr><td>${{r.step ?? '-'}}</td><td>${{r.phase ?? '-'}}</td><td>${{r.loss?.toFixed?.(4) ?? '-'}}</td>` +
      `<td>${{r.mean_tau?.toFixed?.(3) ?? '-'}}</td><td>${{r.slot_acc ? r.slot_acc.map(x => (x*100).toFixed(0)).join('/') : '-'}}</td>` +
      `<td>${{r.tok_per_sec?.toFixed?.(0) ?? '-'}}</td></tr>`
    ).join('');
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
    parser = argparse.ArgumentParser(description="Modern iOS PWA Training Monitor & Control WebUI")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--colab-session", type=str, default="")
    parser.add_argument("--remote-dir", type=str, default="/content/runs/smoke")
    parser.add_argument("--poll-sec", type=float, default=5.0)
    parser.add_argument("--host", type=str, default="0.0.0.0")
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

            # Public PWA static assets (iOS requires unauthenticated icon/sw fetch)
            if parsed.path == "/sw.js":
                self._send_bytes(200, "application/javascript; charset=utf-8", SW_JS.encode("utf-8"), {"Cache-Control": "no-cache"})
                return
            if parsed.path == "/icon-192.png":
                self._send_bytes(200, "image/png", make_icon_png(192), {"Cache-Control": "public, max-age=86400"})
                return
            if parsed.path == "/icon-512.png":
                self._send_bytes(200, "image/png", make_icon_png(512), {"Cache-Control": "public, max-age=86400"})
                return

            if not self._check_token(qs):
                self._send_json(401, {"error": "Unauthorized: append ?token=<token> to URL"})
                return

            if parsed.path == "/manifest.webmanifest":
                manifest = {
                    "name": "DFly2 Training Monitor",
                    "short_name": "DFly2",
                    "start_url": f"/?token={token}",
                    "scope": "/",
                    "display": "standalone",
                    "background_color": "#07090f",
                    "theme_color": "#07090f",
                    "icons": [
                        {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
                        {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
                    ],
                }
                self._send_bytes(200, "application/manifest+json; charset=utf-8", json.dumps(manifest).encode("utf-8"))
                return

            if parsed.path in ("/", "/index.html"):
                self._send_bytes(200, "text/html; charset=utf-8", render_html(token).encode("utf-8"))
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

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            body = json.loads(raw or "{}")

            if parsed.path == "/api/push/subscribe":
                count = webpush.save_subscription(body)
                self._send_json(200, {"ok": True, "count": count})
                return

            if parsed.path == "/api/push/prefs":
                saved = webpush.save_prefs(body)
                self._send_json(200, {"ok": True, "prefs": saved})
                return

            if parsed.path == "/api/push/test":
                res = webpush.broadcast_push(
                    title="DFly2 Monitor テスト通知",
                    body="iOS PWA プッシュ通知が正常に動作しています 🎉",
                    event="test",
                    url=f"/?token={token}",
                    force=True,
                )
                self._send_json(200, res)
                return

            if parsed.path == "/api/notify":
                res = webpush.broadcast_push(
                    title=body.get("title", "DFly2 Monitor"),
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
                        try:
                            subprocess.Popen(
                                ["colab", "exec", "-s", args.colab_session, "-f", "/dev/stdin"],
                                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            ).communicate(f"open('{args.remote_dir.rstrip('/')}/STOP','w').write('stop')\n".encode(), timeout=15)
                            msg += f" + Colab({args.colab_session}) へ送信"
                        except Exception:
                            pass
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
