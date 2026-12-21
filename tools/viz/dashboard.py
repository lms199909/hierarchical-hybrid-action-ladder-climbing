# -*- coding: utf-8 -*-
"""训练实时仪表盘（本地网页）。

先启动训练（COMPLETE_TRACE=1），再运行：
    python tools/viz/dashboard.py --run results/main_hhppo/train/seed0
浏览器打开 http://127.0.0.1:8770

页面每 2 秒拉取一次 /api/trace，绘制：
  1) 梯度范数随更新步数（按智能体分色）
  2) 各层梯度范数的热力图（行=层，列=时间，颜色=log10 范数）
  3) 权重范数
"""
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parents[2]
STATE = {"file": None, "limit": 4000}

HTML = r"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>训练实时监控</title>
<style>
 body{margin:0;font-family:system-ui,"Microsoft YaHei",sans-serif;background:#0f1419;color:#d8dee9}
 header{padding:10px 16px;background:#1a2027;display:flex;gap:18px;align-items:center;flex-wrap:wrap}
 h1{font-size:15px;margin:0;font-weight:600}
 .badge{font-size:12px;padding:2px 8px;border-radius:10px;background:#2b3440}
 .wrap{padding:12px 16px;display:grid;grid-template-columns:1fr 1fr;gap:12px}
 .card{background:#161c23;border:1px solid #232c36;border-radius:8px;padding:8px 10px}
 .card h2{font-size:12.5px;margin:0 0 6px;font-weight:600;color:#9fb2c8}
 canvas{width:100%;display:block}
 .wide{grid-column:1 / -1}
 .legend{font-size:11px;color:#8b9cb0;margin-top:4px}
</style></head><body>
<header>
 <h1>训练实时监控</h1>
 <span class="badge" id="stat">等待数据…</span>
 <span class="badge" id="file"></span>
</header>
<div class="wrap">
 <div class="card"><h2>梯度范数（按智能体）</h2><canvas id="g" height="220"></canvas><div class="legend" id="lg"></div></div>
 <div class="card"><h2>权重范数</h2><canvas id="p" height="220"></canvas></div>
 <div class="card wide"><h2>各层梯度热力图（颜色越亮梯度越大）</h2><canvas id="h" height="260"></canvas><div class="legend" id="hl"></div></div>
</div>
<script>
const COLORS=["#4ea1ff","#ff7b72","#3fb950","#d2a8ff","#f2cc60","#79c0ff","#ffa657"];
let series={}, latestStep=0;

function fit(cv){
  const r=cv.getBoundingClientRect(), d=window.devicePixelRatio||1;
  cv.width=r.width*d; cv.height=cv.height*d||220*d;
  const ctx=cv.getContext("2d"); ctx.setTransform(d,0,0,d,0,0);
  return {ctx,w:r.width,h:cv.height/d};
}
function axes(ctx,w,h,pad){
  ctx.strokeStyle="#2b3440"; ctx.lineWidth=1; ctx.beginPath();
  ctx.moveTo(pad,pad); ctx.lineTo(pad,h-pad); ctx.lineTo(w-pad,h-pad); ctx.stroke();
}
function line(cv,map,key,color){
  const {ctx,w,h}=fit(cv); const pad=32;
  ctx.clearRect(0,0,w,h); axes(ctx,w,h,pad);
  const ts=Object.keys(map).map(Number).sort((a,b)=>a-b);
  if(ts.length<2) return;
  let vmin=1e9,vmax=-1e9;
  ts.forEach(t=>{const v=map[t][key]; if(v!=null){vmin=Math.min(vmin,v);vmax=Math.max(vmax,v);}});
  if(vmin===1e9) return;
  if(vmax===vmin){vmax=vmin+1e-6;}
  ctx.beginPath(); let first=true;
  ts.forEach(t=>{
    const v=map[t][key]; if(v==null) return;
    const x=pad+(t-ts[0])/(ts[ts.length-1]-ts[0]||1)*(w-2*pad);
    const y=h-pad-(v-vmin)/(vmax-vmin)*(h-2*pad);
    if(first){ctx.moveTo(x,y);first=false;}else{ctx.lineTo(x,y);}
  });
  ctx.strokeStyle=color; ctx.lineWidth=1.4; ctx.stroke();
  ctx.fillStyle="#6b7c90"; ctx.font="10px system-ui";
  ctx.fillText(vmax.toPrecision(3),2,pad-6);
  ctx.fillText(vmin.toPrecision(3),2,h-pad+12);
}
function heat(cv,rows,cols){
  const {ctx,w,h}=fit(cv); const pad=110, padT=18;
  ctx.clearRect(0,0,w,h);
  if(!rows.length){ctx.fillStyle="#6b7c90";ctx.fillText("等待数据…",10,20);return;}
  let vmax=0; rows.forEach(r=>cols.forEach(c=>{if(c[r])vmax=Math.max(vmax,c[r]);}));
  vmax=Math.log10(vmax+1e-12);
  const cw=(w-pad-10)/Math.max(1,cols.length), ch=(h-padT-10)/rows.length;
  rows.forEach((rn,i)=>{
    cols.forEach((c,j)=>{
      const v=c[rn]; if(!v) return;
      const x=pad+j*cw, y=padT+i*ch;
      const a=Math.max(0,Math.min(1,Math.log10(v+1e-12)/vmax));
      ctx.fillStyle=`rgba(78,161,255,${0.08+0.92*a})`;
      ctx.fillRect(x,y,Math.max(1,cw-0.6),Math.max(1,ch-0.6));
    });
    ctx.fillStyle="#9fb2c8"; ctx.font="10px ui-monospace,monospace";
    ctx.fillText(rn.length>20?rn.slice(-20):rn, 4, padT+i*ch+ch*0.7);
  });
  ctx.fillStyle="#6b7c90"; ctx.font="10px system-ui";
  ctx.fillText("log10 梯度最大 "+vmax.toFixed(2), pad, h-4);
}
async function tick(){
  try{
    const r=await fetch("/api/trace"); const d=await r.json();
    series=d.series||{};
    const tags=Object.keys(series);
    const stat=document.getElementById("stat");
    stat.textContent=`记录 ${d.count} 条 · 智能体 ${tags.length} · 最新步 ${d.last_step}`;
    document.getElementById("file").textContent=d.file;
    const leg=document.getElementById("lg");
    leg.innerHTML=tags.map((t,i)=>`<span style="color:${COLORS[i%COLORS.length]}">■ ${t}</span>`).join("　");

    // 合并所有点的步数轴
    const merged={};
    tags.forEach(t=>{for(const s in series[t]){merged[s]=merged[s]||{}; merged[s]["g_"+t]=series[t][s].gnorm; merged[s]["p_"+t]=series[t][s].pnorm;}});
    const cv=document.getElementById("g");
    {const {ctx,w,h}=fit(cv);ctx.clearRect(0,0,w,h);axes(ctx,w,h,32);}
    const cvp=document.getElementById("p");
    {const {ctx,w,h}=fit(cvp);ctx.clearRect(0,0,w,h);axes(ctx,w,h,32);}
    // 逐条曲线叠加绘制
    tags.forEach((t,i)=>{
      const m={}; for(const s in series[t]) m[s]={gnorm:series[t][s].gnorm};
      overlay(cv,m,"gnorm",COLORS[i%COLORS.length]);
      const m2={}; for(const s in series[t]) m2[s]={pnorm:series[t][s].pnorm};
      overlay(cvp,m2,"pnorm",COLORS[i%COLORS.length]);
    });
    // 热力图：取记录条数最多的那个智能体
    let best=tags[0],bn=-1;
    tags.forEach(t=>{const n=Object.keys(series[t]).length; if(n>bn){bn=n;best=t;}});
    if(best){
      const steps=Object.keys(series[best]).map(Number).sort((a,b)=>a-b);
      const rows=new Set(); steps.forEach(s=>Object.keys(series[best][s].layers||{}).forEach(k=>rows.add(k)));
      heat(document.getElementById("h"),Array.from(rows).slice(0,14),steps.map(s=>series[best][s].layers||{}));
      document.getElementById("hl").textContent="当前显示："+best;
    }
  }catch(e){document.getElementById("stat").textContent="无数据："+e;}
}
function overlay(cv,map,key,color){
  const {ctx,w,h}=fit(cv); const pad=32;
  const ts=Object.keys(map).map(Number).sort((a,b)=>a-b);
  if(ts.length<2) return;
  let vmin=1e9,vmax=-1e9;
  ts.forEach(t=>{const v=map[t][key]; if(v!=null){vmin=Math.min(vmin,v);vmax=Math.max(vmax,v);}});
  if(vmin===1e9) return;
  if(vmax===vmin) vmax=vmin+1e-9;
  ctx.beginPath(); let first=true;
  ts.forEach(t=>{
    const v=map[t][key]; if(v==null) return;
    const x=pad+(t-ts[0])/(ts[ts.length-1]-ts[0]||1)*(w-2*pad);
    const y=h-pad-(v-vmin)/(vmax-vmin)*(h-2*pad);
    if(first){ctx.moveTo(x,y);first=false;}else{ctx.lineTo(x,y);}
  });
  ctx.strokeStyle=color; ctx.lineWidth=1.4; ctx.stroke();
  ctx.fillStyle="#6b7c90"; ctx.font="10px system-ui";
  ctx.fillText(vmax.toPrecision(3),2,pad-6);
  ctx.fillText(vmin.toPrecision(3),2,h-pad+12);
}
setInterval(tick,2000); tick();
window.addEventListener("resize",tick);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, HTML, "text/html; charset=utf-8")
            return
        if path == "/api/trace":
            self._send(200, json.dumps(self._collect(), ensure_ascii=False))
            return
        self._send(404, json.dumps({"error": "not found"}))

    def _collect(self):
        f = Path(STATE["file"]) if STATE["file"] else None
        if not f or not f.exists():
            return {"count": 0, "series": {}, "last_step": 0, "file": "(无 trace.jsonl)"}
        lines = f.read_text(encoding="utf-8", errors="ignore").splitlines()[-STATE["limit"]:]
        series = {}
        last_step = 0
        n = 0
        for line in lines:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("event"):
                continue
            tag = r.get("tag") or "unknown"
            step = int(r.get("step", 0))
            series.setdefault(tag, {})[str(step)] = {
                "gnorm": r.get("gnorm", 0.0),
                "pnorm": r.get("pnorm", 0.0),
                "layers": r.get("layers", {}),
            }
            last_step = max(last_step, step)
            n += 1
        # 每个智能体最多保留 400 个点，避免页面过重
        for tag in series:
            keys = sorted((int(k) for k in series[tag]))
            if len(keys) > 400:
                keep = set(keys[:: max(1, len(keys) // 400)])
                series[tag] = {str(k): series[tag][str(k)] for k in keys if k in keep}
        return {"count": n, "series": series, "last_step": last_step, "file": f.name}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "results" / "main_hhppo" / "train" / "seed0"))
    ap.add_argument("--port", type=int, default=8770)
    args = ap.parse_args()
    trace = Path(args.run) / "trace" / "trace.jsonl"
    STATE["file"] = str(trace)
    print(f"监控文件: {trace}")
    print(f"打开浏览器: http://127.0.0.1:{args.port}")
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == "__main__":
    main()
