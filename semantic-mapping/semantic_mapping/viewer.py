"""Generate a standalone, offline HTML viewer from the exported semantic map."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _read_map(directory: Path) -> dict:
    events = json.loads((directory / "map.json").read_text(encoding="utf-8"))
    if not isinstance(events, list):
        raise ValueError("map.json must contain a list of observation events")
    frames = []
    grouped = defaultdict(list)
    for event in events:
        frame = event["kf"]
        if type(frame) is not int or not 0 <= frame <= 2**53 - 1:
            raise ValueError("kf must be a non-negative integer representable in JavaScript")
        frames.append(frame)
        oid = event["oid"]
        if oid is None or oid == "":
            continue  # A deferred observation did not write to the map.
        if not isinstance(oid, str) or not isinstance(event["name"], str):
            raise ValueError("Object IDs and names must be strings")
        grouped[oid].append((frame, event["name"]))

    objects = []
    with np.load(directory / "map-voxels.npz", allow_pickle=False) as archive:
        expected = {oid + suffix for oid in grouped for suffix in ("_xyz", "_time")}
        if set(archive.files) != expected or len(archive.files) != len(expected):
            raise ValueError("Object IDs in map.json and map-voxels.npz do not agree")
        for oid, observations in sorted(grouped.items()):
            observations.sort()
            seen = [item[0] for item in observations]
            if len(set(seen)) != len(seen):
                raise ValueError(f"{oid}: more than one write in the same frame")
            xyz = archive[oid + "_xyz"]
            times = archive[oid + "_time"]
            if (
                xyz.ndim != 2
                or xyz.shape[1] != 3
                or not len(xyz)
                or xyz.dtype.kind not in "fiu"
                or not np.isfinite(xyz).all()
                or times.shape != xyz.shape
                or times.dtype.kind not in "iu"
            ):
                raise ValueError(f"{oid}: expected finite N×3 coordinates and integer N×3 times")
            first, last, count = times.T
            if (
                first.min() != seen[0]
                or last.max() != seen[-1]
                or not np.isin(times[:, :2], seen).all()
                or (last < first).any()
                or (count < 1).any()
                or (count > len(seen)).any()
            ):
                raise ValueError(f"{oid}: invalid voxel times or inconsistent observation frames")
            # Sort by first sighting so the slider can draw a prefix of each array.
            order = np.argsort(first, kind="stable")
            objects.append(
                {
                    "id": oid,
                    "names": list(dict.fromkeys(name for _, name in observations)),
                    "frames": seen,
                    "first": first[order].tolist(),
                    "xyz": xyz[order].round(5).ravel().tolist(),
                }
            )
    return {"start": min(frames, default=0), "end": max(frames, default=0), "objects": objects}


def write_viewer(map_dir: Path, output: Path, *, notes=None) -> None:
    """Write a self-contained HTML file. The file includes geometry and object names."""
    output = Path(output)
    if output.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("Use an .html or .htm output path")
    payload = _read_map(Path(map_dir))
    if notes is not None:
        from .cache import digest, read
        review = read(Path(notes))
        if review.get("map_sha256") != digest(Path(map_dir) / "map.json"):
            raise ValueError("review belongs to a different map")
        comments = review["objects"]
        if (not isinstance(comments, dict)
                or set(comments) - {o["id"] for o in payload["objects"]}
                or any(not isinstance(value, str) for value in comments.values())):
            raise ValueError("expected notes keyed by existing object ID")
        for obj in payload["objects"]:
            if obj["id"] in comments:
                obj["note"] = comments[obj["id"]]
    data = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    # Keep untrusted labels inside the inert JSON script element, even for </script>.
    data = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(_HTML.replace("__MAP_DATA__", data))


_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>LPLI-SLAM · 三维语义地图</title>
<style>
* { box-sizing:border-box }
:root { color-scheme:dark; --bg:#10151c; --line:#2a3440; --muted:#a2b0bf; --mint:#8ce6c3 }
body { margin:0; color:#edf3f6; background:var(--bg); font:14px/1.5 system-ui,"Microsoft YaHei",sans-serif;
  display:grid; height:100vh; height:100dvh; grid-template-rows:auto 1fr; font-variant-numeric:tabular-nums }
header, .row, .toolbar, .actions { display:flex; align-items:center; gap:10px }
header { padding:16px 24px; border-bottom:1px solid var(--line); gap:14px }
h1, h2, p { margin:0 }
h1 { font-size:19px; letter-spacing:.08em }
h2 { font-size:16px }
header svg { color:var(--mint) }
header .stats { margin-left:auto; display:flex; gap:24px; color:var(--muted) }
.stats b { color:white; margin-right:6px; font-size:16px }
.subtle, small { color:var(--muted); font-size:12px }
main { display:grid; grid-template-columns:minmax(0,1fr) clamp(300px,26vw,390px); min-height:0 }
.left { display:grid; grid-template-rows:1fr auto; min-height:0 }
#stage { position:relative; overflow:hidden; background:radial-gradient(ellipse at 50% 50%,#1b2a38,#0a1017 85%) }
canvas { position:absolute; width:100%; height:100%; inset:0; cursor:grab; touch-action:none }
canvas:active { cursor:grabbing }
button, input, select { font:inherit; color:inherit; border:1px solid #374451; border-radius:7px;
  background:#19232f; padding:7px 10px; min-width:0 }
button, select { cursor:pointer; font-size:13px }
button:hover, button[aria-pressed=true] { background:#253c43; color:var(--mint); border-color:#527e77 }
:focus-visible { outline:2px solid var(--mint); outline-offset:1px }
.toolbar { position:absolute; top:16px; left:18px; right:18px; flex-wrap:wrap; gap:6px; pointer-events:none }
.toolbar button { pointer-events:auto; min-width:35px; background:#131e2bf2 }
.toolbar button:hover { background:#283949 }
#out { margin-left:auto }
#visible { position:absolute; left:18px; bottom:16px; color:#d9e5ef; pointer-events:none;
  background:#0b121bd9; border-radius:6px; padding:6px 10px; font-size:12px }
#tip { position:absolute; border:1px solid #405162; background:#0c131dee; padding:6px 10px;
  font-size:13px; border-radius:6px; max-width:85%; overflow-wrap:anywhere; pointer-events:none }
#empty { position:absolute; top:48%; width:100%; text-align:center; color:var(--muted); pointer-events:none }
footer { padding:15px 22px; border-top:1px solid var(--line) }
footer .row { gap:14px; margin-bottom:7px }
#kf { color:var(--mint); font:600 15px monospace }
#slider { flex:1; padding:0; accent-color:var(--mint); cursor:pointer }
aside { border-left:1px solid var(--line); padding:20px 16px 0; min-height:0; display:flex;
  flex-direction:column; gap:12px; background:#141b24 }
aside .row { justify-content:space-between }
#query { flex:1; width:0; font-size:13px; padding:9px 10px }
#query::placeholder { color:#9fadbc }
#list { min-height:0; overflow:auto; padding-bottom:14px; scrollbar-color:#475461 transparent }
.item { display:grid; grid-template-columns:auto 1fr auto; align-items:center; gap:0 9px;
  width:100%; background:none; border-color:transparent; text-align:left; padding:9px 8px }
.dot { display:block; width:9px; height:9px; border-radius:3px }
.name { overflow:hidden; white-space:nowrap; text-overflow:ellipsis; font-size:14px }
.item small { grid-column:2/4; padding-top:3px }
.mono { font:12px monospace; color:#b8c8d7 }
#detail { padding:12px; border:1px solid #36504f; border-radius:10px; background:#172a2e; overflow-wrap:anywhere }
#detail p { margin:6px 0; line-height:1.65 }
#aliases { max-height:48px; overflow:auto }
.actions { gap:6px; margin-top:8px }
.actions button { flex:1; white-space:nowrap; padding:6px }
#close { padding:2px 8px; font-size:16px }
@media(max-width:760px), (max-height:560px) {
  body { display:block; height:auto }
  header { padding:10px 12px; gap:7px }
  header .stats { font-size:11px; gap:8px }
  .stats b { font-size:13px; margin-right:3px }
  h1 { font-size:16px }
  main { display:block }
  #stage { height:max(320px,53vh) }
  aside { border:0; border-top:1px solid var(--line); padding:14px; gap:9px }
  #list { max-height:50vh }
  footer { padding:12px }
  footer .row { gap:7px }
  .toolbar { left:10px; top:10px; right:10px; gap:4px }
  .toolbar button { padding:6px 8px; min-width:29px }
  #visible { left:10px; bottom:10px }
}
</style>
</head>
<body>
<header>
  <svg width="26" height="28" viewBox="0 0 26 28" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true">
    <path d="M13 2 24 8v12l-11 6-11-6V8zM2 8l11 6 11-6M13 14v12M7.5 5l11 6v6l-11 6"/>
  </svg>
  <h1>LPLI-SLAM · 语义地图</h1>
  <div class="stats"><span><b id="objectTotal"></b>对象 ID</span><span><b id="pointTotal"></b>体素</span></div>
</header>
<main>
  <section class="left">
    <div id="stage">
      <canvas id="cloud" aria-label="三维点云。拖动 360° 旋转，按住 Shift 拖动平移，滚轮缩放，点击对象高亮。"></canvas>
      <div class="toolbar">
        <button id="reset">复位</button><button id="top">俯视</button><button id="front">正视</button>
        <button id="grid" aria-pressed="true">网格</button>
        <button id="out" aria-label="缩小">−</button><button id="in" aria-label="放大">＋</button>
      </div>
      <div id="visible"></div><div id="tip" hidden></div><p id="empty" hidden>筛选范围内没有体素</p>
    </div>
    <footer>
      <div class="row"><label for="slider">首次可见 ≤</label><output id="kf" for="slider"></output>
        <input id="slider" type="range" step="1"><button id="all">全部帧</button></div>
      <p class="subtle">按最终地图中每个体素的首次出现帧筛选。画面不还原历史地图。名称、写入次数和末帧取自全序列。</p>
      <p class="subtle">拖动 360° 旋转 · Shift 拖动平移 · 滚轮或双指缩放 · 点选高亮 · Esc 取消</p>
    </footer>
  </section>
  <aside>
    <div class="row"><h2>地图对象</h2><span class="subtle" id="matches"></span></div>
    <div class="row">
      <input type="search" id="query" placeholder="搜索 ID、名称或别名" aria-label="搜索 ID、名称或别名">
      <select id="sort" aria-label="排序"><option value="id">按 ID</option><option value="frames">写入多</option><option value="points">体素多</option></select>
    </div>
    <section id="detail" hidden>
      <div class="row"><strong id="selectedName"></strong><button id="close" aria-label="取消选中">×</button></div>
      <p id="selectedStats"></p><p id="review" style="color:#ffca87" hidden></p><p id="aliases" class="subtle"></p>
      <div class="actions"><button id="focus">定位对象</button><button id="isolate" aria-pressed="false">单独显示</button></div>
    </section>
    <small>每个 ID 显示首次名称，可能包含误融合或拆分。</small>
    <div id="list"></div>
  </aside>
</main>
<noscript>请在浏览器中启用 JavaScript 来查看地图。</noscript>
<script type="application/json" id="data">__MAP_DATA__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const {start, end, objects} = JSON.parse($("data").textContent);
const number = n => n.toLocaleString("zh-CN");
const kf = n => "KF" + String(n).padStart(3, "0");
const clamp = (n, a, b) => Math.max(a, Math.min(n, b));
const canvas = $("cloud"), ctx = canvas.getContext("2d");
const slider = $("slider"), list = $("list"), tip = $("tip");
const total = objects.reduce((n,o) => n + o.first.length, 0);
$("objectTotal").textContent = number(objects.length);
$("pointTotal").textContent = number(total);
Object.assign(slider, {min:start, max:end, value:end, disabled:start === end});

// Keep the original point coordinates immutable. Reproject only when the view changes.
let selected = null, isolated = false, grid = true, rows = [];
let width, height, yaw, pitch, origin, scale, panX, panY, scheduled = false;
let north, east, up, near, minZ = Infinity, radius = 1;
const label = o => o.id + " · " + o.names[0];
const visible = o => !isolated || o === selected;
const span = (text, cls) => {
  const el = document.createElement("span");
  el.className = cls; el.textContent = text;
  return el;
};
for (const [i, o] of objects.entries()) {
  o.xyz = Float64Array.from(o.xyz);
  o.xy = new Float32Array(o.first.length*2);
  o.depth = new Float32Array(o.first.length);
  o.shades = Array.from({length:32},(_,k)=>
    "hsl(" + ((163+i*137.508)%360) + ",73%," + (43+k) + "%)");
  o.color = o.shades[25];
  o.search = [o.id, ...o.names, o.note || ""].join(" ").toLowerCase();
  for (let j=0; j<o.xyz.length; j+=3) {
    minZ = Math.min(minZ,o.xyz[j+2]);
    radius = Math.max(radius,Math.hypot(o.xyz[j],o.xyz[j+1],o.xyz[j+2]));
  }
  const b = o.button = document.createElement("button");
  const dot = span("", "dot");
  dot.style.background = o.color;
  b.className = "item"; b.title = label(o);
  b.onclick = () => select(o === selected ? null : o);
  o.stats = document.createElement("small");
  b.append(dot,span((o.note ? "⚠ " : "")+o.names[0],"name"),span(o.id,"mono"),o.stats);
}
function upperBound(times,t) {
  let l=0, r=times.length;
  while (l<r) {
    const mid=Math.floor((l+r)/2);
    if (times[mid] <= t) l=mid+1; else r=mid;
  }
  return l;
}
function filter() {
  const hadRows=rows.length, wasIsolated=isolated;
  const term = $("query").value.trim().toLowerCase(), t=Number(slider.value);
  $("kf").textContent = kf(t);
  rows = objects.filter(o => {
    o.n = upperBound(o.first,t);
    return o.n && o.search.includes(term);
  });
  if ($("sort").value === "frames") rows.sort((a,b)=>b.frames.length-a.frames.length);
  if ($("sort").value === "points") rows.sort((a,b)=>b.n-a.n);
  list.replaceChildren(...rows.map(o=>o.button));
  if (!rows.includes(selected)) { selected = null; isolated = false; }
  update();
  if (width && rows.length && (!hadRows || (wasIsolated && !isolated))) fit(rows.filter(visible));
}
function update() {
  tip.hidden = true;
  const shown = rows.filter(visible);
  const count = shown.reduce((n,o)=>n+o.n,0);
  $("matches").textContent = rows.length+" / "+objects.length+" 个 ID";
  $("visible").textContent = "显示 "+shown.length+" 个 ID  ·  "+number(count)+" 个体素";
  $("empty").hidden = count>0;
  for (const o of rows) {
    o.button.setAttribute("aria-pressed",String(o===selected));
    o.stats.textContent = kf(o.frames[0])+" 首见 · "+o.frames.length+" 次写入 · "+number(o.n)+" 体素";
  }
  $("detail").hidden = !selected;
  if (selected) {
    const o = selected;
    $("selectedName").textContent = label(o);
    $("selectedStats").textContent = kf(o.frames[0])+" 至 "+kf(o.frames[o.frames.length-1])+
      " · "+o.frames.length+" 次写入 · 体素 "+number(o.n)+" / "+number(o.first.length);
    $("review").hidden = !o.note;
    $("review").textContent = o.note || "";
    $("aliases").textContent = o.names.length>1 ? "其他名称 · "+o.names.slice(1).join("、") : "";
    $("isolate").setAttribute("aria-pressed",String(isolated));
    $("isolate").textContent = isolated ? "显示其他" : "单独显示";
  }
  redraw();
}
function select(o) {
  if(isolated) fit(rows);
  selected = o; isolated = false;
  update();
}

// Orthographic projection. The same transform drives points, grid and picking.
function basis() {
  north=Math.sin(yaw); east=Math.cos(yaw); up=Math.sin(pitch); near=Math.cos(pitch);
}
function fit(targets) {
  basis();
  const lo=[Infinity,Infinity,Infinity], hi=[-Infinity,-Infinity,-Infinity];
  for (const o of targets) for(let j=0; j<3*o.n; j+=3) for(let k=0;k<3;k++) {
    lo[k]=Math.min(lo[k],o.xyz[j+k]); hi[k]=Math.max(hi[k],o.xyz[j+k]);
  }
  origin = targets.length ? lo.map((v,i)=>(v+hi[i])/2) : [0,0,0];
  let left=Infinity, right=-Infinity, bottom=Infinity, top=-Infinity;
  for (const o of targets) for(let j=0; j<3*o.n; j+=3) {
    const x=o.xyz[j]-origin[0], y=o.xyz[j+1]-origin[1], z=o.xyz[j+2]-origin[2];
    const u=east*x+north*y, v=(east*y-north*x)*up+z*near;
    left=Math.min(left,u); right=Math.max(right,u);
    bottom=Math.min(bottom,v); top=Math.max(top,v);
  }
  if(targets.length) {
    // The center of the projected points can differ from the projected 3D box center.
    const u=(left+right)/2, v=(top+bottom)/2;
    origin[0]+=east*u-north*up*v; origin[1]+=north*u+east*up*v; origin[2]+=near*v;
    const dx=Math.max(.2,right-left), dy=Math.max(.2,top-bottom);
    scale = clamp(.88*Math.min(width/dx,Math.max(100,height-92)/dy),.001,1e6);
  } else scale=1;
  panX=panY=0;
  redraw();
}
function view(a,b) {
  yaw=a; pitch=b;
  fit(rows.filter(visible));
}
function zoom(factor,x=width/2,y=height/2) {
  const next=clamp(scale*factor,.001,1e6);
  panX+=(x-width/2-panX)*(1-next/scale);
  panY+=(y-height/2-panY)*(1-next/scale);
  scale=next; redraw();
}
function redraw() {
  if (!scheduled) { scheduled=true; requestAnimationFrame(draw); }
}
function niceStep(pixels) {
  const target=pixels/scale, unit=10**Math.floor(Math.log10(target));
  return [1,2,5,10].find(n=>n*unit>=target)*unit;
}
function drawGrid(cx,cy) {
  const step=niceStep(56);
  const z=(minZ-origin[2])*near, ux=Math.round(origin[0]/step), uy=Math.round(origin[1]/step);
  const n=Math.min(96,Math.ceil(radius*2/step)+1);
  function gridPoint(i,j,start) {
    const x=(ux+i)*step-origin[0], y=(uy+j)*step-origin[1];
    const px=cx+(east*x+north*y)*scale, py=cy-((east*y-north*x)*up+z)*scale;
    if(start) ctx.moveTo(px,py); else ctx.lineTo(px,py);
  }
  ctx.strokeStyle="#839bb529"; ctx.lineWidth=1; ctx.beginPath();
  for(let k=-n;k<=n;k++) {
    gridPoint(k,-n,true); gridPoint(k,n,false);
    gridPoint(-n,k,true); gridPoint(n,k,false);
  }
  ctx.stroke();
}
function drawAxes() {
  const cx=width-54, cy=height-57;
  ctx.lineWidth=1.8; ctx.font="bold 11px monospace"; ctx.textAlign="center";
  for(const [name,color,x,y] of [["X","#ff9d82",east,north*up],["Y","#97e899",north,-east*up],["Z","#95c7ff",0,-near]]) {
    if(Math.hypot(x,y)<.2) continue;
    ctx.strokeStyle=ctx.fillStyle=color; ctx.beginPath();
    ctx.moveTo(cx,cy); ctx.lineTo(cx+28*x,cy+28*y); ctx.stroke();
    ctx.fillText(name,cx+39*x,cy+39*y+4);
  }
  const step=niceStep(40), len=step*scale;
  ctx.fillStyle="#c7d5df"; ctx.fillRect(22,height-61,len,1);
  ctx.fillRect(22,height-65,1,5); ctx.fillRect(22+len,height-65,1,5);
  ctx.fillText(Number(step.toPrecision(3))+" m",22+len/2,height-71);
}

// Depth buckets avoid a comparison sort on every pointer movement.
const buckets = Array.from({length:512},()=>[]);
function draw() {
  scheduled=false; basis();
  const cx=width/2+panX, cy=height/2+panY;
  ctx.clearRect(0,0,width,height);
  if(grid && total) drawGrid(cx,cy);
  const size=clamp(scale*.032,2,7);
  for(const b of buckets) b.length=0;
  for(const o of rows) if(visible(o)) {
    for(let i=0;i<o.n;i++) {
      const j=3*i, x=o.xyz[j]-origin[0], y=o.xyz[j+1]-origin[1], z=o.xyz[j+2]-origin[2];
      const side=east*y-north*x;
      const px=o.xy[2*i]=cx+(east*x+north*y)*scale;
      const py=o.xy[2*i+1]=cy-(side*up+z*near)*scale;
      const depth=o.depth[i]=z*up-side*near;
      if(px < -10 || px > width+10 || py < -10 || py > height+10) continue;
      const bin=clamp(Math.floor(256+depth*100/radius),0,buckets.length-1);
      buckets[bin].push(o,i);
    }
  }
  for(const [i,bucket] of buckets.entries()) {
    let previous=null;
    const shade=clamp(Math.round(17+(i-256)*.2),0,31);
    for(let k=0;k<bucket.length;k+=2) {
      const o=bucket[k], j=bucket[k+1]*2;
      if(selected===o) continue;
      if(o!==previous) {
        ctx.fillStyle=selected ? "#354453" : o.shades[shade];
        previous=o;
      }
      ctx.fillRect(Math.round(o.xy[j]-size/2),Math.round(o.xy[j+1]-size/2),size,size);
    }
  }
  // Selected points stay visible even behind other mapped surfaces.
  if(selected) {
    ctx.fillStyle=selected.color;
    const s=size+2;
    for(let i=0;i<selected.n*2;i+=2) ctx.fillRect(selected.xy[i]-s/2,selected.xy[i+1]-s/2,s,s);
  }
  drawAxes();
}
function pick(x,y) {
  let best=64, winner=null, depth=-Infinity;
  for(const o of rows) if(visible(o)) for(let i=0;i<o.n;i++) {
    const dist=(o.xy[i*2]-x)**2+(o.xy[i*2+1]-y)**2;
    if(dist<best || (dist===best && o.depth[i]>depth)) {
      winner=o; best=dist; depth=o.depth[i];
    }
  }
  return winner;
}

const touches = new Map();
let moved=false, pinch=0, downX, downY;
const distance=()=> {
  const [a,b]=touches.values();
  return Math.max(1,Math.hypot(a.x-b.x,a.y-b.y));
};
canvas.onpointerdown=e=>{
  if(e.button!==0) return;
  canvas.setPointerCapture(e.pointerId);
  downX=e.offsetX; downY=e.offsetY;
  touches.set(e.pointerId,{x:downX,y:downY});
  moved=touches.size>1; tip.hidden=true;
  if(moved) pinch=distance();
};
canvas.onpointermove=e=>{
  const x=e.offsetX, y=e.offsetY, prev=touches.get(e.pointerId);
  if(!prev) {
    if(touches.size || e.pointerType==="touch") return;
    const o=pick(x,y);
    tip.hidden=!o;
    if(o) {
      tip.textContent=label(o)+" · "+o.frames.length+" 次写入";
      tip.style.left=Math.max(5,Math.min(width-tip.offsetWidth-5,x+12))+"px";
      tip.style.top=Math.max(5,y-tip.offsetHeight-12)+"px";
    }
    return;
  }
  const dx=x-prev.x, dy=y-prev.y;
  touches.set(e.pointerId,{x,y});
  if(Math.hypot(x-downX,y-downY)>3) moved=true;
  if(touches.size>1) {
    const d=distance(); zoom(d/pinch); pinch=d;
  } else if(e.shiftKey) { panX+=dx; panY+=dy; }
  else {
    yaw=(yaw+dx*.008)%(2*Math.PI);
    pitch=(pitch+dy*.008)%(2*Math.PI);
  }
  redraw();
};
canvas.onpointerup=e=>{
  if(touches.delete(e.pointerId) && !moved) {
    const o=pick(e.offsetX,e.offsetY);
    select(o===selected ? null : o);
    if(selected) list.scrollTop=selected.button.offsetTop-list.firstElementChild.offsetTop;
  }
};
canvas.onpointercancel=e=>touches.delete(e.pointerId);
canvas.onpointerleave=()=>{tip.hidden=true;};
canvas.addEventListener("wheel",e=>{
  e.preventDefault(); tip.hidden=true;
  zoom(Math.exp(-clamp(e.deltaY*(e.deltaMode?16:1),-300,300)*.0015),e.offsetX,e.offsetY);
},{passive:false});
$("query").oninput=()=>{isolated=false; filter(); fit(rows);};
$("sort").onchange=filter; slider.oninput=filter;
$("all").onclick=()=>{slider.value=end; filter();};
$("close").onclick=()=>select(null);
$("focus").onclick=()=>fit([selected]);
$("isolate").onclick=()=>{isolated=!isolated; update(); fit(rows.filter(visible));};
$("out").onclick=()=>zoom(1/1.3);
$("in").onclick=()=>zoom(1.3);
$("grid").onclick=()=>{grid=!grid; $("grid").setAttribute("aria-pressed",String(grid)); redraw();};
$("reset").onclick=()=>view(-1.12,.68);
$("top").onclick=()=>view(0,Math.PI/2);
$("front").onclick=()=>view(0,0);
window.addEventListener("keydown",e=>{if(e.key==="Escape") select(null);});
function resize() {
  width=canvas.clientWidth; height=canvas.clientHeight;
  const ratio=Math.min(window.devicePixelRatio || 1,2);
  canvas.width=Math.round(width*ratio); canvas.height=Math.round(height*ratio);
  ctx.setTransform(ratio,0,0,ratio,0,0);
  fit(rows.filter(visible));
}
filter(); yaw=-1.12; pitch=.68; resize();
new ResizeObserver(resize).observe(canvas);
</script>
</body>
</html>
"""
