#pragma once

namespace kv260::ui {

inline constexpr const char* kWebDashboardHtmlPart1 = R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>KV260 Real-Time Object Detection · K26C Silicon Command Center</title>
<style>
:root{
  --bg:#040710;--panel:rgba(11,18,34,0.88);--card:rgba(16,26,48,0.78);
  --sub:rgba(6,10,20,0.80);--border:rgba(148,163,184,0.16);
  --cyan:#38bdf8;--emerald:#34d399;--amber:#fbbf24;--rose:#f43f5e;
  --violet:#a78bfa;--indigo:#818cf8;--text:#f1f5f9;--muted:#94a3b8;
}
*{box-sizing:border-box;margin:0;padding:0}
body{
  background:radial-gradient(circle at 10% 8%,rgba(56,189,248,0.12),transparent 36%),
             radial-gradient(circle at 90% 92%,rgba(167,139,250,0.11),transparent 38%),
             radial-gradient(circle at 52% 48%,rgba(16,185,129,0.04),transparent 52%),var(--bg);
  color:var(--text);font-family:Inter,'Segoe UI',system-ui,-apple-system,sans-serif;
  min-height:100vh;padding:7px 9px;display:flex;flex-direction:column;gap:7px;overflow-x:hidden;
}
@media(min-width:1180px){body{height:100vh;overflow:hidden}}
.mono{font-family:'JetBrains Mono','Ubuntu Mono',ui-monospace,SFMono-Regular,monospace}
.topbar{
  display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:6px 10px;
  background:var(--panel);backdrop-filter:blur(14px);border:1px solid var(--border);
  border-radius:12px;padding:6px 12px;box-shadow:0 10px 28px rgba(0,0,0,0.45);
}
.brand{display:flex;align-items:center;gap:10px}
.pulse{width:10px;height:10px;border-radius:50%;background:var(--emerald);box-shadow:0 0 12px var(--emerald);animation:pulse 1.8s infinite}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.48;transform:scale(1.25)}}
.title{font-weight:700;font-size:14.5px;letter-spacing:.35px}
.subtitle{font-size:10px;color:var(--muted);letter-spacing:.65px;text-transform:uppercase}
.top-right{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.pills{display:flex;align-items:center;gap:5px;flex-wrap:wrap}
.pill{
  font-size:11px;padding:4px 8px;border-radius:999px;background:var(--card);
  border:1px solid var(--border);color:var(--muted);display:flex;align-items:center;gap:4px;white-space:nowrap;
}
.pill strong{color:var(--cyan);font-weight:700}
.tabs{display:flex;background:rgba(5,9,18,0.86);border:1px solid var(--border);border-radius:9px;padding:2.5px;gap:2.5px}
.tab{
  border:none;background:transparent;color:var(--muted);padding:4px 8px;border-radius:6.5px;
  font-size:10.5px;font-weight:700;cursor:pointer;transition:all .16s;white-space:nowrap;letter-spacing:.25px;
}
.tab:hover{color:#e2e8f0;background:rgba(148,163,184,0.1)}
.tab.active{background:linear-gradient(135deg,#0284c7,#2563eb);color:#fff;box-shadow:0 2px 10px rgba(37,99,235,0.45)}
.tab.b-fpga.active{background:linear-gradient(135deg,#059669,#10b981);color:#fff;box-shadow:0 2px 10px rgba(16,185,129,0.45)}
.tab.b-neon.active{background:linear-gradient(135deg,#d97706,#f59e0b);color:#090d16;box-shadow:0 2px 10px rgba(245,158,11,0.45)}
.tab.b-cpu.active{background:linear-gradient(135deg,#e11d48,#f43f5e);color:#fff;box-shadow:0 2px 10px rgba(244,63,94,0.45)}
.tab.res-btn.active{background:linear-gradient(135deg,#6366f1,#8b5cf6);color:#fff;box-shadow:0 2px 10px rgba(139,92,246,0.42)}

.grid{display:grid;grid-template-columns:1fr 1fr;grid-template-rows:minmax(0,1fr) minmax(0,1fr);gap:7px;flex:1;min-height:0}
@media(max-width:1179px){.grid{grid-template-columns:1fr;grid-template-rows:auto}}
.panel{
  background:var(--panel);backdrop-filter:blur(12px);border:1px solid var(--border);
  border-radius:13px;padding:8px 11px;display:flex;flex-direction:column;gap:6px;min-height:0;
  box-shadow:0 12px 30px rgba(0,0,0,0.38);position:relative;overflow:hidden;
}
.panel::before{content:'';position:absolute;inset:0 0 auto 0;height:2px;background:linear-gradient(90deg,var(--acc,var(--cyan)),transparent 75%);opacity:.88}
.phdr{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-shrink:0}
.ptitle{font-size:11.5px;font-weight:700;letter-spacing:1px;text-transform:uppercase;color:var(--acc,var(--cyan))}
.badge{font-size:10.5px;font-weight:700;padding:3px 9px;border-radius:999px;letter-spacing:.4px;white-space:nowrap}
.b-ok{background:rgba(52,211,153,0.16);color:var(--emerald);border:1px solid rgba(52,211,153,0.42)}
.b-warn{background:rgba(251,191,36,0.16);color:var(--amber);border:1px solid rgba(251,191,36,0.45)}
.b-crit{background:rgba(244,63,94,0.20);color:#fda4af;border:1px solid rgba(244,63,94,0.55)}
.b-info{background:rgba(56,189,248,0.15);color:var(--cyan);border:1px solid rgba(56,189,248,0.4)}
.b-vio{background:rgba(167,139,250,0.16);color:#c4b5fd;border:1px solid rgba(167,139,250,0.42)}

.subcard{background:var(--sub);border:1px solid var(--border);border-radius:9px;padding:6px 8px;display:flex;flex-direction:column;gap:4px;min-height:0}
.sublbl{font-size:9.5px;font-weight:700;letter-spacing:.75px;color:var(--muted);text-transform:uppercase;display:flex;justify-content:space-between;align-items:center;gap:6px}
canvas{width:100%;height:100%;display:block}

/* Q1 Live Detection + ByteTrack MOT */
.q1-body{display:grid;grid-template-columns:1.68fr 1fr;gap:8px;flex:1;min-height:0;align-items:stretch}
.vid-wrap{position:relative;background:#02040a;border-radius:9px;overflow:hidden;border:1px solid var(--border);aspect-ratio:16/9;max-height:100%;width:100%;margin:auto}
.vid-wrap img{width:100%;height:100%;object-fit:fill;display:block}
.vid-wrap svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.det-list{display:flex;flex-direction:column;gap:4px;overflow:auto;min-height:0;padding-right:2px}
.det-item{background:var(--card);border:1px solid var(--border);border-radius:7px;padding:4px 7px;display:flex;justify-content:space-between;align-items:center;font-size:10.5px;gap:6px}

/* Q2 Dual-Core FPGA & Speedup Monitor */
.core-grid{display:grid;grid-template-columns:1fr 1fr;gap:7px;flex-shrink:0}
.core-card{background:var(--sub);border:1px solid var(--border);border-radius:9px;padding:6px 8px;display:flex;flex-direction:column;gap:4px}
.bar-track{height:8px;background:rgba(148,163,184,0.14);border-radius:999px;overflow:hidden}
.bar-fill-c0{height:100%;border-radius:999px;background:linear-gradient(90deg,#059669,#34d399);transition:width .2s}
.bar-fill-c1{height:100%;border-radius:999px;background:linear-gradient(90deg,#0284c7,#38bdf8);transition:width .2s}
.util-row{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;flex-shrink:0}
.util-pill{background:var(--card);border:1px solid var(--border);border-radius:7px;padding:4px 7px;display:flex;justify-content:space-between;align-items:center;font-size:10.5px}
.cmp-list{display:flex;flex-direction:column;gap:4px;flex:1;min-height:0;justify-content:center}
.cmp-row{display:grid;grid-template-columns:138px 1fr 142px;align-items:center;gap:7px;font-size:10.5px}
.cmp-fill{height:100%;border-radius:999px;transition:width .25s}

/* Q3 Scene Analytics & Throughput Timeline */
.cls-grid{display:grid;grid-template-columns:repeat(5,1fr);gap:5px;flex-shrink:0}
.cls-card{background:var(--card);border:1px solid var(--border);border-radius:8px;padding:5px 6px;text-align:center}
.cls-n{font-size:15px;font-weight:700;line-height:1.15}
.cls-l{font-size:9px;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-top:2px}
.track-strip{display:flex;flex-wrap:wrap;gap:4px;align-items:center;min-height:22px;max-height:42px;overflow:hidden;flex-shrink:0}
.tid-chip{font-size:10px;padding:2px 6px;border-radius:6px;background:var(--card);border:1px solid var(--border)}

/* Q4 Real-Time Latency & Silicon Efficiency */
.kpi-row{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;flex-shrink:0}
.kpi{background:var(--card);border:1px solid var(--border);border-radius:9px;padding:5px 8px}
.kpi .kl{font-size:9px;color:var(--muted);text-transform:uppercase;letter-spacing:.65px}
.kpi .kvv{font-size:14.5px;font-weight:700;margin-top:1px}
.stage-bar{height:12px;border-radius:999px;background:rgba(148,163,184,0.14);overflow:hidden;display:flex}
.stage-seg{height:100%;transition:width .2s}
.stage-leg{display:flex;justify-content:space-between;flex-wrap:wrap;gap:4px 8px;font-size:10px;color:var(--muted)}
.q4-mid{display:grid;grid-template-columns:1.35fr 1fr;gap:7px;flex-shrink:0}
.cpu-row{display:grid;grid-template-columns:repeat(4,1fr);gap:5px}
.cbar-t{height:6px;background:rgba(148,163,184,0.16);border-radius:999px;overflow:hidden;margin-top:3px}
.cbar-f{height:100%;background:linear-gradient(90deg,var(--cyan),#6366f1);border-radius:999px;transition:width .22s}
.pwr-grid{display:grid;grid-template-columns:1fr 1fr;gap:4px;font-size:10px}
.pwr-kv{background:var(--card);border-radius:6px;padding:3px 6px;display:flex;justify-content:space-between;align-items:center}

.mirror-wrap{display:none;flex:1;align-items:center;justify-content:center;background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:10px;min-height:0}
.mirror-wrap img{max-width:100%;max-height:calc(100vh - 96px);border-radius:9px;border:1px solid var(--border)}
</style>
</head>
)HTML";

inline constexpr const char* kWebDashboardHtmlPart2 = R"HTML(<body>
<header class="topbar">
  <div class="brand">
    <div class="pulse"></div>
    <div>
      <div class="title">KV260 REAL-TIME OBJECT DETECTION &middot; K26C SILICON COMMAND CENTER</div>
      <div class="subtitle">Dual-Core HLS INT8 DPU (HP0-HP3) &middot; ARM Cortex-A53 NEON &middot; ByteTrack MOT &middot; Mali-400 MP2</div>
    </div>
  </div>
  <div class="top-right">
    <div class="pills mono">
      <div class="pill">BACKEND <strong id="p-be">--</strong></div>
      <div class="pill">RES <strong id="p-res">--</strong></div>
      <div class="pill">GPU <strong id="p-gpu">--</strong></div>
      <div class="pill">FPS <strong id="p-fps">--</strong></div>
      <div class="pill">E2E P50 <strong id="p-p50">--</strong></div>
      <div class="pill">SOM <strong id="p-pwr">--</strong></div>
      <div class="pill">FPS/W <strong id="p-fpw">--</strong></div>
      <div class="pill">PS/PL <strong id="p-tmp">--</strong></div>
    </div>
    <div class="tabs" id="be-tabs">
      <button class="tab b-fpga active" data-be="fpga_dual" onclick="setBackend('fpga_dual')">DUAL FPGA</button>
      <button class="tab b-fpga" data-be="fpga_single" onclick="setBackend('fpga_single')">1&times; FPGA</button>
      <button class="tab b-neon" data-be="cpu_neon_int8" onclick="setBackend('cpu_neon_int8')">NEON INT8</button>
      <button class="tab b-cpu" data-be="cpu_ssd_fp32" onclick="setBackend('cpu_ssd_fp32')">CPU SSD</button>
      <button class="tab b-cpu" data-be="cpu_yolox_fp32" onclick="setBackend('cpu_yolox_fp32')">CPU YOLOX</button>
    </div>
    <div class="tabs" id="res-tabs">
      <button class="tab res-btn" data-res="160" onclick="setResolution(160)">160</button>
      <button class="tab res-btn" data-res="224" onclick="setResolution(224)">224</button>
      <button class="tab res-btn active" data-res="300" onclick="setResolution(300)">300</button>
    </div>
    <div class="tabs">
      <button class="tab" id="btn-uncapped" onclick="toggleUncapped()">UNCAPPED</button>
    </div>
    <div class="tabs">
      <button class="tab active" id="btn-web" onclick="setView('web')">WEB HQ</button>
      <button class="tab" id="btn-mali" onclick="setView('mali')">HDMI MALI-400 MIRROR</button>
    </div>
  </div>
</header>

<main class="grid" id="view-web">
  <!-- Q1: Live Urban Object Detection & ByteTrack MOT -->
  <section class="panel" style="--acc:#38bdf8">
    <div class="phdr">
      <span class="ptitle">01 // Live Urban Object Detection &amp; ByteTrack MOT</span>
      <span class="badge b-info mono" id="q1-badge">TRACKS 0 &middot; CROSS 0</span>
    </div>
    <div class="q1-body">
      <div class="vid-wrap">
        <img id="vid-img" src="/video.mjpg" alt="Live Detection Stream"/>
        <svg id="vid-svg" viewBox="0 0 1000 562.5" preserveAspectRatio="none"></svg>
      </div>
      <div class="det-list" id="det-list"></div>
    </div>
  </section>

  <!-- Q2: Dual-Core K26C FPGA Silicon & Roofline Monitor -->
  <section class="panel" style="--acc:#34d399">
    <div class="phdr">
      <span class="ptitle">02 // Dual-Core K26C FPGA Silicon &amp; Roofline Monitor</span>
      <span class="badge b-ok mono" id="fpga-badge">PL 200 MHz</span>
    </div>
    <div class="core-grid mono">
      <div class="core-card">
        <div class="sublbl"><span>DPU CORE 0 (HP0/HP1)</span><span id="c0-stat" style="color:var(--emerald)">-- ms &middot; -- GOPS</span></div>
        <div class="bar-track"><div class="bar-fill-c0" id="c0-bar" style="width:0%"></div></div>
        <div style="font-size:9.5px;color:var(--muted)" id="c0-cyc">0 cycles</div>
      </div>
      <div class="core-card">
        <div class="sublbl"><span>DPU CORE 1 (HP2/HP3)</span><span id="c1-stat" style="color:var(--cyan)">-- ms &middot; -- GOPS</span></div>
        <div class="bar-track"><div class="bar-fill-c1" id="c1-bar" style="width:0%"></div></div>
        <div style="font-size:9.5px;color:var(--muted)" id="c1-cyc">0 cycles</div>
      </div>
    </div>
    <div class="util-row mono">
      <div class="util-pill"><span style="color:var(--muted)">LUT</span><b id="u-lut" style="color:var(--emerald)">--%</b></div>
      <div class="util-pill"><span style="color:var(--muted)">DSP</span><b id="u-dsp" style="color:var(--cyan)">--%</b></div>
      <div class="util-pill"><span style="color:var(--muted)">BRAM</span><b id="u-bram" style="color:var(--amber)">--%</b></div>
      <div class="util-pill"><span style="color:var(--muted)">URAM</span><b id="u-uram" style="color:var(--violet)">--%</b></div>
    </div>
    <div class="subcard" style="flex:1">
      <div class="sublbl"><span>Backend Speedup Comparison</span><span class="mono" id="cmp-speedup" style="color:var(--emerald)">--</span></div>
      <div class="cmp-list mono" id="cmp-list"></div>
    </div>
  </section>

  <!-- Q3: Scene Analytics, Tracking & Throughput Timeline -->
  <section class="panel" style="--acc:#fbbf24">
    <div class="phdr">
      <span class="ptitle">03 // Scene Analytics, Tracking &amp; Throughput Timeline</span>
      <span class="badge b-warn mono" id="q3-badge">LINE CROSSINGS: 0</span>
    </div>
    <div class="cls-grid mono">
      <div class="cls-card"><div class="cls-n" id="cnt-car" style="color:#38bdf8">0</div><div class="cls-l">Car</div></div>
      <div class="cls-card"><div class="cls-n" id="cnt-person" style="color:#fbbf24">0</div><div class="cls-l">Person</div></div>
      <div class="cls-card"><div class="cls-n" id="cnt-bus" style="color:#a78bfa">0</div><div class="cls-l">Bus</div></div>
      <div class="cls-card"><div class="cls-n" id="cnt-bicycle" style="color:#34d399">0</div><div class="cls-l">Bicycle</div></div>
      <div class="cls-card"><div class="cls-n" id="cnt-motorbike" style="color:#f43f5e">0</div><div class="cls-l">Motorbike</div></div>
    </div>
    <div class="subcard" style="padding:4px 8px;flex-shrink:0">
      <div class="sublbl" style="margin-bottom:2px"><span>Active ByteTrack IDs</span><span class="mono" id="trk-active-lbl" style="color:var(--cyan)">0 active</span></div>
      <div class="track-strip mono" id="track-strip"></div>
    </div>
    <div class="subcard" style="flex:1">
      <div class="sublbl"><span>Rolling Throughput &amp; Silicon GOPS</span><span class="mono"><span style="color:var(--emerald)">&#9644; FPS</span> &nbsp;<span style="color:var(--cyan)">&#9644; GOPS</span></span></div>
      <div style="flex:1;min-height:46px"><canvas id="c-spark"></canvas></div>
    </div>
  </section>

  <!-- Q4: Real-Time Latency Breakdown & Silicon Efficiency -->
  <section class="panel" style="--acc:#a78bfa">
    <div class="phdr">
      <span class="ptitle">04 // Real-Time Latency Breakdown &amp; Silicon Efficiency</span>
      <span class="badge b-vio mono" id="jit-badge">JITTER -- ms</span>
    </div>
    <div class="kpi-row mono">
      <div class="kpi"><div class="kl">Pipeline FPS</div><div class="kvv" id="k-fps" style="color:var(--emerald)">--</div></div>
      <div class="kpi"><div class="kl">E2E P50</div><div class="kvv" id="k-p50" style="color:var(--cyan)">--</div></div>
      <div class="kpi"><div class="kl">E2E P99</div><div class="kvv" id="k-p99" style="color:var(--amber)">--</div></div>
      <div class="kpi"><div class="kl">FPS / Watt</div><div class="kvv" id="k-fpw" style="color:var(--violet)">--</div></div>
    </div>
    <div class="subcard" style="flex-shrink:0">
      <div class="sublbl"><span>Stage Latency Pipeline Breakdown</span><span class="mono" id="stg-tot" style="color:var(--text)">-- ms</span></div>
      <div class="stage-bar">
        <div class="stage-seg" id="sg-pre" style="background:#38bdf8;width:25%"></div>
        <div class="stage-seg" id="sg-inf" style="background:#34d399;width:25%"></div>
        <div class="stage-seg" id="sg-dec" style="background:#fbbf24;width:25%"></div>
        <div class="stage-seg" id="sg-mot" style="background:#a78bfa;width:25%"></div>
      </div>
      <div class="stage-leg mono">
        <span style="color:#38bdf8">NEON Preproc: <b id="st-pre">--</b></span>
        <span style="color:#34d399">Infer/PL: <b id="st-inf">--</b></span>
        <span style="color:#fbbf24">SSD/NMS: <b id="st-dec">--</b></span>
        <span style="color:#a78bfa">ByteTrack: <b id="st-mot">--</b></span>
      </div>
    </div>
    <div class="q4-mid">
      <div class="subcard">
        <div class="sublbl"><span>ARM Cortex-A53 Cores</span><span class="mono" id="cpu-avg">--%</span></div>
        <div class="cpu-row mono">
          <div><div style="font-size:10px;display:flex;justify-content:space-between"><span>C0</span><b id="c0-t">0%</b></div><div class="cbar-t"><div class="cbar-f" id="c0-b"></div></div></div>
          <div><div style="font-size:10px;display:flex;justify-content:space-between"><span>C1</span><b id="c1-t">0%</b></div><div class="cbar-t"><div class="cbar-f" id="c1-b"></div></div></div>
          <div><div style="font-size:10px;display:flex;justify-content:space-between"><span>C2</span><b id="c2-t">0%</b></div><div class="cbar-t"><div class="cbar-f" id="c2-b"></div></div></div>
          <div><div style="font-size:10px;display:flex;justify-content:space-between"><span>C3</span><b id="c3-t">0%</b></div><div class="cbar-t"><div class="cbar-f" id="c3-b"></div></div></div>
        </div>
      </div>
      <div class="subcard">
        <div class="sublbl"><span>INA260 &amp; AMS Sensors</span><span class="mono" style="color:var(--emerald)">LIVE</span></div>
        <div class="pwr-grid mono">
          <div class="pwr-kv"><span style="color:var(--muted)">mJ/Frm</span><b id="p-mj" style="color:var(--amber)">--</b></div>
          <div class="pwr-kv"><span style="color:var(--muted)">SOM W</span><b id="p-w2" style="color:var(--emerald)">--</b></div>
          <div class="pwr-kv"><span style="color:var(--muted)">PS °C</span><b id="p-ps" style="color:var(--cyan)">--</b></div>
          <div class="pwr-kv"><span style="color:var(--muted)">PL °C</span><b id="p-pl" style="color:var(--rose)">--</b></div>
        </div>
      </div>
    </div>
    <div class="subcard" style="flex:1;min-height:54px">
      <div class="sublbl"><span>E2E Latency Histogram (Zero-GC Determinism)</span><span class="mono" id="hist-lbl">p50:-- p95:-- p99:--</span></div>
      <div style="flex:1;min-height:38px"><canvas id="c-hist"></canvas></div>
    </div>
  </section>
</main>

<div class="mirror-wrap" id="view-mali">
  <img id="mali-img" src="" alt="ARM Mali-400 MP2 Live HDMI Mirror"/>
</div>
)HTML";

inline constexpr const char* kWebDashboardHtmlPart3 = R"HTML(<script>
let curView='web',curBackend='fpga_dual',curRes=300,curUncapped=false;
function esc(s){
  return String(s==null?'':s).replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}
function clsColor(cls,label){
  const l=String(label||'').toLowerCase();
  if(l==='person'||cls===15)return '#fbbf24';
  if(l==='car'||cls===7)return '#38bdf8';
  if(l==='bus'||cls===6)return '#a78bfa';
  if(l==='bicycle'||cls===2)return '#34d399';
  if(l==='motorbike'||l==='motorcycle'||cls===14)return '#f43f5e';
  const pal=['#38bdf8','#34d399','#fbbf24','#a78bfa','#f43f5e','#22d3ee'];
  return pal[Math.abs(cls||0)%pal.length];
}
function syncButtons(){
  document.querySelectorAll('#be-tabs .tab').forEach(b=>{
    b.classList.toggle('active',b.dataset.be===curBackend||(b.dataset.be==='fpga_dual'&&curBackend==='fpga_dual_tracked'));
  });
  document.querySelectorAll('#res-tabs .tab').forEach(b=>{
    b.classList.toggle('active',Number(b.dataset.res)===curRes);
  });
  const ub=document.getElementById('btn-uncapped');
  if(ub)ub.classList.toggle('active',curUncapped);
}
async function toggleUncapped(){
  curUncapped=!curUncapped;syncButtons();
  try{await fetch('/api/uncapped?enable='+(curUncapped?'1':'0'),{method:'POST'});}catch(e){}
}
async function setBackend(mode){
  curBackend=mode;syncButtons();
  try{await fetch('/api/backend?mode='+encodeURIComponent(mode)+'&res='+curRes,{method:'POST'});}catch(e){}
}
async function setResolution(res){
  curRes=res;syncButtons();
  try{await fetch('/api/backend?mode='+encodeURIComponent(curBackend)+'&res='+res,{method:'POST'});}catch(e){}
}
function setView(v){
  curView=v;
  document.getElementById('btn-web').classList.toggle('active',v==='web');
  document.getElementById('btn-mali').classList.toggle('active',v==='mali');
  document.getElementById('view-web').style.display=v==='web'?'grid':'none';
  document.getElementById('view-mali').style.display=v==='mali'?'flex':'none';
  document.getElementById('vid-img').src=v==='web'?'/video.mjpg':'';
  document.getElementById('mali-img').src=v==='mali'?'/stream.mjpg':'';
}
function fitCanvas(id){
  const c=document.getElementById(id),r=c.getBoundingClientRect();
  const dpr=window.devicePixelRatio||1;
  const cw=Math.max(10,Math.round(r.width*dpr)),ch=Math.max(10,Math.round(r.height*dpr));
  if(c.width!==cw||c.height!==ch){c.width=cw;c.height=ch;}
  const ctx=c.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);
  return {ctx,w:Math.max(10,r.width),h:Math.max(10,r.height)};
}
function renderMotSvg(mot){
  const svg=document.getElementById('vid-svg');
  const W=1000,H=562.5;
  if(!mot){svg.innerHTML='';return;}
  let out='';
  const lyNorm=(mot.counting_line_y!=null)?mot.counting_line_y:0.55;
  const lineY=lyNorm*H;
  out+=`<line x1="0" y1="${lineY.toFixed(1)}" x2="${W}" y2="${lineY.toFixed(1)}" stroke="#fbbf24" stroke-width="2" stroke-dasharray="10 6" stroke-opacity="0.85"/>`;
  out+=`<rect x="10" y="${Math.max(6,lineY-22).toFixed(1)}" width="152" height="18" rx="4" fill="rgba(5,8,17,0.84)" stroke="#fbbf24" stroke-width="1"/>`;
  out+=`<text x="16" y="${Math.max(19,lineY-9).toFixed(1)}" fill="#fbbf24" font-size="11" font-weight="700" font-family="monospace">LINE COUNT: ${mot.total_crossings||0}</text>`;

  const tracks=mot.tracks||[];
  const list=document.getElementById('det-list');
  let cards='';
  tracks.forEach(t=>{
    const col=clsColor(t.cls,t.label);
    const x=t.x0*W,y=t.y0*H,bw=Math.max(8,(t.x1-t.x0)*W),bh=Math.max(8,(t.y1-t.y0)*H);
    const cLen=Math.min(16,bw*0.28,bh*0.28);
    if(Array.isArray(t.trail)&&t.trail.length>=2){
      const pts=t.trail.map(p=>`${(p[0]*W).toFixed(1)},${(p[1]*H).toFixed(1)}`).join(' ');
      out+=`<polyline points="${pts}" fill="none" stroke="${col}" stroke-width="2.4" stroke-opacity="0.78" stroke-linecap="round" stroke-linejoin="round"/>`;
      const lp=t.trail[t.trail.length-1];
      out+=`<circle cx="${(lp[0]*W).toFixed(1)}" cy="${(lp[1]*H).toFixed(1)}" r="3.2" fill="${col}"/>`;
    }
    out+=`<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" fill="${col}16" stroke="${col}" stroke-opacity="0.32" stroke-width="1"/>`;
    out+=`<path d="M${x} ${y+cLen}V${y}H${x+cLen} M${x+bw-cLen} ${y}H${x+bw}V${y+cLen} M${x} ${y+bh-cLen}V${y+bh}H${x+cLen} M${x+bw-cLen} ${y+bh}H${x+bw}V${y+bh-cLen}" fill="none" stroke="${col}" stroke-width="3.2" stroke-linecap="round"/>`;
    const lblY=Math.max(20,y-5);
    const lblTxt=`#${t.id} ${t.label} ${Math.round((t.conf||0)*100)}%`;
    const lblW=Math.max(92,lblTxt.length*7.4+12);
    out+=`<rect x="${x.toFixed(1)}" y="${(lblY-16).toFixed(1)}" width="${lblW.toFixed(1)}" height="18" rx="4" fill="rgba(4,7,16,0.88)" stroke="${col}" stroke-width="1"/>`;
    out+=`<text x="${(x+6).toFixed(1)}" y="${(lblY-3).toFixed(1)}" fill="${col}" font-size="11.5" font-weight="700" font-family="monospace">${esc(lblTxt)}</text>`;
    const spd=Math.hypot(t.vx||0,t.vy||0);
    cards+=`<div class="det-item mono"><span><b style="color:${col}">#${t.id}</b> ${esc(t.label)}</span><span style="color:var(--muted)">${Math.round((t.conf||0)*100)}% &middot; v=${(spd*100).toFixed(1)}</span></div>`;
  });
  svg.innerHTML=out;
  list.innerHTML=cards||'<div class="det-item mono" style="color:#64748b">Awaiting detections...</div>';
}
function drawSpark(fpsArr,gopsArr){
  const {ctx,w,h}=fitCanvas('c-spark');ctx.clearRect(0,0,w,h);
  ctx.strokeStyle='rgba(148,163,184,0.12)';ctx.lineWidth=1;
  [0.25,0.5,0.75].forEach(f=>{ctx.beginPath();ctx.moveTo(0,h*f);ctx.lineTo(w,h*f);ctx.stroke();});
  const plot=(arr,col,fillCol)=>{
    if(!arr||arr.length<2)return;
    const mx=Math.max(10,...arr)*1.12;
    const dx=w/(arr.length-1);
    ctx.beginPath();
    arr.forEach((v,i)=>{
      const x=i*dx,y=Math.max(3,Math.min(h-3,h-(v/mx)*(h-8)-4));
      i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);
    });
    ctx.strokeStyle=col;ctx.lineWidth=2;ctx.stroke();
    if(fillCol){
      ctx.lineTo(w,h);ctx.lineTo(0,h);ctx.closePath();
      const g=ctx.createLinearGradient(0,0,0,h);g.addColorStop(0,fillCol);g.addColorStop(1,'rgba(0,0,0,0)');
      ctx.fillStyle=g;ctx.fill();
    }
  };
  plot(gopsArr,'#38bdf8','rgba(56,189,248,0.16)');
  plot(fpsArr,'#34d399','rgba(52,211,153,0.18)');
}
function drawHist(t){
  const {ctx,w,h}=fitCanvas('c-hist');ctx.clearRect(0,0,w,h);
  const bins=t.hist||[];if(!bins.length)return;
  const mx=Math.max(1,...bins),bw=w/bins.length,maxMs=t.hist_max_ms||40;
  for(let i=0;i<bins.length;i++){
    const bh=Math.max(2,(bins[i]/mx)*(h-14));
    const ms=(i/bins.length)*maxMs;
    ctx.fillStyle=ms>t.p95?'#f43f5e':(ms>t.p50?'#fbbf24':'#38bdf8');
    ctx.beginPath();
    if(ctx.roundRect)ctx.roundRect(i*bw+1.5,h-bh,Math.max(2.5,bw-3),bh,[3,3,0,0]);
    else ctx.rect(i*bw+1.5,h-bh,Math.max(2.5,bw-3),bh);
    ctx.fill();
  }
  const mark=(val,col,lbl)=>{
    const x=Math.max(2,Math.min(w-2,(val/maxMs)*w));
    ctx.strokeStyle=col;ctx.setLineDash([3,3]);ctx.lineWidth=1.2;
    ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,h);ctx.stroke();ctx.setLineDash([]);
    ctx.fillStyle=col;ctx.font='10px monospace';ctx.fillText(lbl,Math.min(w-24,x+3),10);
  };
  mark(t.p50||0,'#38bdf8','p50');
  mark(t.p99||0,'#f43f5e','p99');
}
async function poll(){
  try{
    const r=await fetch('/api/telemetry');const d=await r.json();
    if(d.backend){curBackend=d.backend;}
    if(d.res){curRes=Number(d.res);}
    if(d.uncapped!=null){curUncapped=Boolean(d.uncapped);}
    syncButtons();
    document.getElementById('p-be').textContent=String(d.backend||'--').toUpperCase();
    document.getElementById('p-res').textContent=(d.res||'--')+'x'+(d.res||'--');
    document.getElementById('p-gpu').textContent=d.gl_renderer||'--';
    document.getElementById('p-fps').textContent=(d.fps||0).toFixed(1);
    document.getElementById('p-p50').textContent=(d.p50||0).toFixed(2)+'ms';
    document.getElementById('p-pwr').textContent=(d.som_power_w||0).toFixed(2)+'W';
    document.getElementById('p-fpw').textContent=(d.fps_per_w||0).toFixed(2);
    document.getElementById('p-tmp').textContent=(d.ps_temp_c||0).toFixed(0)+'/'+(d.pl_temp_c||0).toFixed(0)+'C';
    if(curView!=='web')return;

    const mot=d.mot||{};
    document.getElementById('q1-badge').textContent=`TRACKS ${mot.active_tracks||0} \u00B7 CROSS ${mot.total_crossings||0}`;
    renderMotSvg(mot);

    const fp=d.fpga||{};
    document.getElementById('fpga-badge').textContent=(fp.avail?'PL ':'SIM ')+Math.round(fp.clock_mhz||200)+' MHz';
    const c0ms=fp.core0_ms||0,c1ms=fp.core1_ms||0,maxC=Math.max(1,c0ms,c1ms,12);
    document.getElementById('c0-stat').textContent=c0ms.toFixed(2)+' ms \u00B7 '+(fp.core0_gops||0).toFixed(1)+' GOPS';
    document.getElementById('c1-stat').textContent=c1ms.toFixed(2)+' ms \u00B7 '+(fp.core1_gops||0).toFixed(1)+' GOPS';
    document.getElementById('c0-bar').style.width=Math.min(100,Math.max(4,(c0ms/maxC)*100)).toFixed(1)+'%';
    document.getElementById('c1-bar').style.width=Math.min(100,Math.max(4,(c1ms/maxC)*100)).toFixed(1)+'%';
    document.getElementById('c0-cyc').textContent=(fp.core0_cyc||0).toLocaleString()+' cycles';
    document.getElementById('c1-cyc').textContent=(fp.core1_cyc||0).toLocaleString()+' cycles';
    document.getElementById('u-lut').textContent=Math.round(fp.lut_pct||0)+'%';
    document.getElementById('u-dsp').textContent=Math.round(fp.dsp_pct||0)+'%';
    document.getElementById('u-bram').textContent=Math.round(fp.bram_pct||0)+'%';
    document.getElementById('u-uram').textContent=Math.round(fp.uram_pct||0)+'%';

    const cmp=d.cmp||[];
    if(cmp.length){
      const maxFps=Math.max(1,...cmp.map(c=>c.fps||0));
      const fpgaBest=cmp.find(c=>c.id==='fpga_dual')||cmp[0];
      const cpuRef=cmp.find(c=>c.id==='cpu_ssd_fp32')||cmp[cmp.length-1];
      const sp=(fpgaBest&&cpuRef&&fpgaBest.ms>0.01)?(cpuRef.ms/fpgaBest.ms):1.0;
      document.getElementById('cmp-speedup').textContent=(sp>1.05)?(sp.toFixed(1)+'\u00D7 FPGA SPEEDUP'):'LIVE BENCH';
      document.getElementById('cmp-list').innerHTML=cmp.map(c=>{
        const pct=Math.max(4,Math.min(100,((c.fps||0)/maxFps)*100));
        const isF=String(c.id).includes('fpga'),isN=String(c.id).includes('neon');
        const grad=isF?'linear-gradient(90deg,#059669,#34d399)':(isN?'linear-gradient(90deg,#d97706,#fbbf24)':'linear-gradient(90deg,#e11d48,#fb7185)');
        const col=isF?'#6ee7b7':(isN?'#fde68a':'#fda4af');
        const tag=c.active?`<span style="font-size:8.5px;padding:1px 4px;border-radius:3px;background:${col};color:#050811;font-weight:800;margin-left:4px">ACT</span>`:'';
        return `<div class="cmp-row"><span style="color:${c.active?col:'#cbd5e1'};font-weight:${c.active?700:500}">${esc(c.label)}${tag}</span><div class="bar-track"><div class="cmp-fill" style="width:${pct.toFixed(1)}%;background:${grad}"></div></div><span style="text-align:right;color:${col}">${(c.ms||0).toFixed(1)}ms | ${(c.fps||0).toFixed(1)}fps</span></div>`;
      }).join('');
    }

    const cc=mot.class_counts||{};
    document.getElementById('cnt-car').textContent=cc.car||0;
    document.getElementById('cnt-person').textContent=cc.person||0;
    document.getElementById('cnt-bus').textContent=cc.bus||0;
    document.getElementById('cnt-bicycle').textContent=cc.bicycle||0;
    document.getElementById('cnt-motorbike').textContent=cc.motorbike||0;
    document.getElementById('q3-badge').textContent='LINE CROSSINGS: '+(mot.total_crossings||0);
    const trks=mot.tracks||[];
    document.getElementById('trk-active-lbl').textContent=trks.length+' active';
    document.getElementById('track-strip').innerHTML=trks.slice(0,14).map(t=>{
      const col=clsColor(t.cls,t.label);
      return `<span class="tid-chip" style="border-color:${col}66;color:${col}">#${t.id} ${esc(t.label)}</span>`;
    }).join('')||'<span style="font-size:10px;color:#64748b">No active tracks</span>';
    drawSpark(d.fps_hist||[],d.gops_hist||[]);

    document.getElementById('k-fps').textContent=(d.fps||0).toFixed(1);
    document.getElementById('k-p50').textContent=(d.p50||0).toFixed(2)+'ms';
    document.getElementById('k-p99').textContent=(d.p99||0).toFixed(2)+'ms';
    document.getElementById('k-fpw').textContent=(d.fps_per_w||0).toFixed(2);
    document.getElementById('jit-badge').textContent='JITTER '+(d.max_jitter_ms||0).toFixed(2)+' ms';

    const st=d.stages||{};
    const sPre=st.preproc_ms||0,sInf=st.infer_ms||0,sDec=st.decode_ms||0,sMot=st.mot_ms||0;
    const sTot=Math.max(0.01,sPre+sInf+sDec+sMot);
    document.getElementById('stg-tot').textContent=sTot.toFixed(2)+' ms total';
    document.getElementById('sg-pre').style.width=((sPre/sTot)*100).toFixed(1)+'%';
    document.getElementById('sg-inf').style.width=((sInf/sTot)*100).toFixed(1)+'%';
    document.getElementById('sg-dec').style.width=((sDec/sTot)*100).toFixed(1)+'%';
    document.getElementById('sg-mot').style.width=((sMot/sTot)*100).toFixed(1)+'%';
    document.getElementById('st-pre').textContent=sPre.toFixed(2)+'ms';
    document.getElementById('st-inf').textContent=sInf.toFixed(2)+'ms';
    document.getElementById('st-dec').textContent=sDec.toFixed(2)+'ms';
    document.getElementById('st-mot').textContent=sMot.toFixed(2)+'ms';

    let csum=0;
    for(let i=0;i<4;i++){
      const pct=Math.round((d.cpu&&d.cpu[i])||0);
      csum+=pct;
      document.getElementById('c'+i+'-t').textContent=pct+'%';
      document.getElementById('c'+i+'-b').style.width=pct+'%';
    }
    document.getElementById('cpu-avg').textContent='AVG '+Math.round(csum/4)+'%';
    document.getElementById('p-mj').textContent=(d.mj_per_frame||0).toFixed(1);
    document.getElementById('p-w2').textContent=(d.som_power_w||0).toFixed(2)+'W';
    document.getElementById('p-ps').textContent=(d.ps_temp_c||0).toFixed(1)+'C';
    document.getElementById('p-pl').textContent=(d.pl_temp_c||0).toFixed(1)+'C';
    document.getElementById('hist-lbl').textContent=`p50:${(d.p50||0).toFixed(2)} p95:${(d.p95||0).toFixed(2)} p99:${(d.p99||0).toFixed(2)} ms`;
    drawHist(d);
  }catch(e){}
}
setInterval(poll,75);poll();
</script>
</body>
</html>)HTML";

} // namespace kv260::ui
