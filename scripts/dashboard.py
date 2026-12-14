#!/usr/bin/env python3
"""Local training & roadmap dashboard for cart-pole-autoresearch (zero extra deps).

Reads:
  - policies/mppi/experiments.jsonl  (one JSON row per benchmark/sweep run)
  - policies/mppi/roadmap.json       (live plan, current focus, curves, decisions)

Usage:
  python scripts/dashboard.py              # serves on http://127.0.0.1:8787
  python scripts/dashboard.py --port 8787
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP_PATH = ROOT / "policies" / "mppi" / "experiments.jsonl"
ROADMAP_PATH = ROOT / "policies" / "mppi" / "roadmap.json"


def load_state() -> dict:
    experiments = []
    if EXP_PATH.exists():
        for line in EXP_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                experiments.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    roadmap = {}
    if ROADMAP_PATH.exists():
        try:
            roadmap = json.loads(ROADMAP_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {"experiments": experiments, "roadmap": roadmap}


HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cart-Pole Autoresearch — Training Dashboard</title>
<style>
  :root {
    --bg: #0b1020; --panel: #121931; --panel2: #182140; --border: #253059;
    --text: #e6ecff; --muted: #93a3cf; --accent: #6aa9ff;
    --green: #3ddc97; --amber: #ffb84d; --red: #ff6b6b; --purple: #b388ff;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.45;
  }
  .wrap { max-width: 1280px; margin: 0 auto; padding: 20px 24px 48px; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 20px;
  }
  h1 { margin: 0; font-size: 20px; font-weight: 650; letter-spacing: -0.01em; }
  .pills { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .pill {
    font-size: 12px; padding: 4px 10px; border-radius: 999px;
    background: var(--panel2); border: 1px solid var(--border); color: var(--muted);
  }
  .pill.live { border-color: rgba(61,220,151,.45); color: var(--green); }
  .pill.live::before { content: "● "; }
  .kpis {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px; margin-bottom: 20px;
  }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
  }
  .kpi-label { font-size: 11px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }
  .kpi-val { font-size: 26px; font-weight: 700; margin-top: 4px; }
  .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .grid2 { display: grid; grid-template-columns: 1.35fr 1fr; gap: 16px; margin-bottom: 18px; }
  @media (max-width: 960px) { .grid2 { grid-template-columns: 1fr; } }
  h2 { margin: 0 0 12px; font-size: 14px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }
  .focus {
    background: linear-gradient(135deg, rgba(106,169,255,.14), rgba(179,136,255,.10));
    border: 1px solid rgba(106,169,255,.4); border-radius: 12px; padding: 14px 16px; margin-bottom: 16px;
  }
  .focus-title { font-weight: 650; font-size: 15px; color: var(--accent); margin-bottom: 4px; }
  .focus-detail { font-size: 13px; color: var(--text); }
  .step {
    display: flex; gap: 10px; padding: 10px 0; border-bottom: 1px solid rgba(37,48,89,.6);
  }
  .step:last-child { border-bottom: none; }
  .badge {
    flex: 0 0 auto; font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 6px;
    height: fit-content; text-transform: uppercase;
  }
  .st-done { background: rgba(61,220,151,.15); color: var(--green); }
  .st-in_progress { background: rgba(255,184,77,.18); color: var(--amber); }
  .st-queued { background: rgba(147,163,207,.14); color: var(--muted); }
  .step-title { font-size: 13px; font-weight: 600; }
  .step-desc { font-size: 12px; color: var(--muted); margin-top: 2px; }
  ul.dec { margin: 0; padding-left: 18px; font-size: 13px; color: var(--muted); }
  ul.dec li { margin-bottom: 6px; }
  .filters { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
  .filters button {
    background: var(--panel2); color: var(--muted); border: 1px solid var(--border);
    border-radius: 8px; padding: 5px 10px; font-size: 12px; cursor: pointer;
  }
  .filters button.active { color: var(--text); border-color: var(--accent); background: rgba(106,169,255,.15); }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid rgba(37,48,89,.55); }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: .04em; }
  tr:hover td { background: rgba(255,255,255,.02); }
  .bar-bg { width: 90px; height: 8px; background: var(--panel2); border-radius: 4px; overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 6px; }
  .bar-fill { height: 100%; background: var(--green); }
  .bar-enter { background: var(--amber); }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .chart-wrap { width: 100%; overflow-x: auto; }
  .muted { color: var(--muted); }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Cart-Pole Autoresearch — Training &amp; Roadmap</h1>
      <div class="muted" style="font-size:12px" id="updated">Loading…</div>
    </div>
    <div class="pills" id="header-pills"></div>
  </header>

  <div class="focus" id="focus-box"></div>
  <div class="kpis" id="kpis"></div>

  <div class="grid2">
    <div class="card">
      <h2>Swing-Up &amp; Entry Rate by Experiment</h2>
      <div class="chart-wrap" id="bar-chart"></div>
      <div id="curves-wrap" style="margin-top:16px"></div>
    </div>
    <div class="card">
      <h2>Plan &amp; Next Steps</h2>
      <div id="roadmap"></div>
      <h2 style="margin-top:16px">Key Engineering Decisions</h2>
      <ul class="dec" id="decisions"></ul>
    </div>
  </div>

  <div class="card">
    <h2>Experiment Log</h2>
    <div class="filters" id="filters"></div>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th>Links</th><th>Goal</th><th>Method</th><th>Samples</th>
            <th>Swing-Up</th><th>Enter</th><th>Median</th><th>Throughput</th><th>Host</th><th>Notes</th>
          </tr>
        </thead>
        <tbody id="exp-rows"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
let filterN = "all";
let lastData = null;

const pct = (v) => (v == null ? "—" : Math.round(v * 100) + "%");
const fmtS = (v) => (v == null || Number.isNaN(v) ? "—" : v.toFixed(1) + "s");

function render(data) {
  lastData = data;
  const exps = data.experiments || [];
  const rm = data.roadmap || {};
  const pod = rm.pod || {};

  document.getElementById("updated").textContent =
    `Branch: ${rm.branch || "?"} · Updated: ${rm.updated_at || "?"} · Auto-refreshes every 5s`;

  const pills = [];
  if (pod.gpu) {
    const live = pod.status === "RUNNING";
    pills.push(`<span class="pill ${live ? "live" : ""}">${pod.gpu} ($${pod.cost_per_hr}/hr · ${pod.status})</span>`);
  }
  pills.push(`<span class="pill">${exps.length} runs logged</span>`);
  document.getElementById("header-pills").innerHTML = pills.join("");

  const cf = rm.current_focus || {};
  document.getElementById("focus-box").innerHTML =
    `<div class="focus-title">Active Focus: ${cf.title || "—"}</div><div class="focus-detail">${cf.detail || ""}</div>`;

  const bestOf = (fn) => {
    const m = exps.filter(fn);
    if (!m.length) return null;
    return m.reduce((a, b) => ((b.swing_success || 0) > (a.swing_success || 0) ||
      ((b.swing_success || 0) === (a.swing_success || 0) && (b.swing_enter || 0) > (a.swing_enter || 0))) ? b : a);
  };
  const b4k = bestOf(e => e.n === 4 && e.goal === "UUUU" && e.samples <= 4096);
  const b32k = bestOf(e => e.n === 4 && e.goal === "UUUU" && e.samples >= 16384);
  const b5 = bestOf(e => e.n === 5);
  const maxTp = exps.reduce((m, e) => Math.max(m, e.msteps_s || 0), 0);

  document.getElementById("kpis").innerHTML = [
    ["4-Link UUUU (Mobile ≤4k)", b4k ? `${pct(b4k.swing_success)} / ${pct(b4k.swing_enter)}` : "—",
      b4k ? `hold / enter · ${b4k.method}` : "no runs yet"],
    ["4-Link UUUU (GPU ≥16k)", b32k ? `${pct(b32k.swing_success)} / ${pct(b32k.swing_enter)}` : "—",
      b32k ? `hold / enter · ${b32k.method} (${b32k.samples})` : "no runs yet"],
    ["5-Link Best", b5 ? `${pct(b5.swing_success)} / ${pct(b5.swing_enter)}` : "—",
      b5 ? `${b5.goal} · ${b5.method}` : "no runs yet"],
    ["Peak GPU Throughput", maxTp ? (maxTp >= 1000 ? (maxTp/1000).toFixed(2) + "B/s" : maxTp.toFixed(0) + "M/s") : "—",
      "exact n-link rollout steps/sec"],
  ].map(([l, v, s]) => `<div class="card"><div class="kpi-label">${l}</div><div class="kpi-val">${v}</div><div class="kpi-sub">${s}</div></div>`).join("");

  // Roadmap & decisions
  document.getElementById("roadmap").innerHTML = (rm.roadmap || []).map(s => `
    <div class="step">
      <span class="badge st-${s.status}">${s.phase}</span>
      <div>
        <div class="step-title">${s.title}</div>
        <div class="step-desc">${s.summary}</div>
      </div>
    </div>`).join("");
  document.getElementById("decisions").innerHTML = (rm.decisions || []).map(d => `<li>${d}</li>`).join("");

  // Bar chart (last 12 runs)
  const recent = exps.slice(-12);
  const rowH = 26, W = 560, labelW = 240, barW = W - labelW - 55;
  const H = Math.max(80, recent.length * rowH + 16);
  const svgRows = recent.map((e, i) => {
    const y = i * rowH + 8;
    const lbl = `n${e.n} ${e.goal} K=${e.samples} ${e.method}`.slice(0, 34);
    const wEnt = Math.round((e.swing_enter || 0) * barW);
    const wOk = Math.round((e.swing_success || 0) * barW);
    return `
      <text x="0" y="${y + 13}" fill="#93a3cf" font-size="11" font-family="ui-monospace,monospace">${lbl}</text>
      <rect x="${labelW}" y="${y + 3}" width="${barW}" height="12" rx="3" fill="#182140"/>
      <rect x="${labelW}" y="${y + 3}" width="${wEnt}" height="12" rx="3" fill="#ffb84d" opacity="0.55"/>
      <rect x="${labelW}" y="${y + 3}" width="${wOk}" height="12" rx="3" fill="#3ddc97"/>
      <text x="${labelW + barW + 6}" y="${y + 13}" fill="#e6ecff" font-size="11" font-family="ui-monospace,monospace">${pct(e.swing_success)}/${pct(e.swing_enter)}</text>`;
  }).join("");
  document.getElementById("bar-chart").innerHTML =
    `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${svgRows}</svg>
     <div class="muted" style="font-size:11px;margin-top:4px"><span style="color:var(--green)">■</span> Swing+Hold Success &nbsp; <span style="color:var(--amber)">■</span> Entered Quiet Box</div>`;

  // Neural training curves (if any)
  const curves = rm.training_curves || [];
  if (curves.length) {
    document.getElementById("curves-wrap").innerHTML =
      `<h2>Neural Training Metrics</h2>` + curves.map(c => {
        const pts = c.points || [];
        if (!pts.length) return "";
        const maxY = Math.max(...pts.map(p => Math.max(p.train || 0, p.val || 0)), 1);
        const cw = 520, ch = 120;
        const poly = (key) => pts.map((p, i) => {
          const x = 35 + (i / Math.max(1, pts.length - 1)) * (cw - 50);
          const y = ch - 20 - ((p[key] || 0) / maxY) * (ch - 32);
          return `${x.toFixed(1)},${y.toFixed(1)}`;
        }).join(" ");
        const last = pts[pts.length - 1];
        return `<div style="margin-bottom:10px">
          <div style="font-size:12px;margin-bottom:4px"><b>${c.name}</b> <span class="muted">(last train=${last.train?.toFixed?.(2)}, val=${last.val?.toFixed?.(2)} ${c.unit || ""})</span></div>
          <svg width="${cw}" height="${ch}" viewBox="0 0 ${cw} ${ch}" style="background:#0e1428;border-radius:8px">
            <polyline fill="none" stroke="#6aa9ff" stroke-width="2" points="${poly("train")}"/>
            <polyline fill="none" stroke="#3ddc97" stroke-width="2" points="${poly("val")}"/>
            <text x="6" y="16" fill="#93a3cf" font-size="10">${maxY.toFixed(1)}</text>
            <text x="6" y="${ch-18}" fill="#93a3cf" font-size="10">0</text>
          </svg>
        </div>`;
      }).join("");
  } else {
    document.getElementById("curves-wrap").innerHTML = "";
  }

  // Filters & table
  const ns = ["all", ...Array.from(new Set(exps.map(e => String(e.n)))).sort()];
  document.getElementById("filters").innerHTML = ns.map(n =>
    `<button class="${filterN === n ? "active" : ""}" onclick="setFilter('${n}')">${n === "all" ? "All Plants" : n + "-Link"}</button>`
  ).join("");

  const shown = exps.filter(e => filterN === "all" || String(e.n) === filterN).slice().reverse();
  document.getElementById("exp-rows").innerHTML = shown.map(e => `
    <tr>
      <td class="mono">${e.n}</td>
      <td class="mono">${e.goal}</td>
      <td class="mono">${e.method}</td>
      <td class="mono">${e.samples?.toLocaleString?.() || "—"}</td>
      <td><span class="bar-bg"><span class="bar-fill" style="width:${Math.round((e.swing_success||0)*100)}%"></span></span>${pct(e.swing_success)}</td>
      <td><span class="bar-bg"><span class="bar-fill bar-enter" style="width:${Math.round((e.swing_enter||0)*100)}%"></span></span>${pct(e.swing_enter)}</td>
      <td class="mono">${fmtS(e.median_enter_s)}</td>
      <td class="mono">${e.msteps_s ? e.msteps_s.toFixed(1) + "M/s" : "—"}</td>
      <td class="muted">${e.host || "—"}</td>
      <td class="muted">${e.notes || ""}</td>
    </tr>`).join("");
}

function setFilter(n) { filterN = n; if (lastData) render(lastData); }

async function tick() {
  try {
    const r = await fetch("/api/state", { cache: "no-store" });
    render(await r.json());
  } catch (err) { console.error(err); }
}
tick();
setInterval(tick, 5000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/state"):
            body = json.dumps(load_state()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Training dashboard running at http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
