// Forge scheduler replay. Vanilla JS, no dependencies, relative paths only.
// Data: replays/index.js calls forgeReplayIndex([...]); replays/<name>.js calls forgeReplay({...}).
// Both are written by bench/replay_build.py. Loading them as scripts lets the page work from file:// too.
"use strict";

const C = {
  prefill: "#818CF8", decode: "#00a888", queued: "#4B5563", paused: "#F59E0B", free: "#1A2232",
  border: "#1F2937", text: "#E5E7EB", muted: "#9CA3AF", panel: "#131A26", grid: "#1F2937",
};
const TREE_RAMP = ["#2E3566", "#4F59A8", "#6B74D6", "#A5B4FC"]; // block shared by 1, 2, 3-4, 5+ requests
const BIN_S = 0.25; // GPU time split bins

const $ = (id) => document.getElementById(id);
let index = [];
let run = null;
let t = 0;
let playing = false;
let lastFrame = null;
let kv = null; // block-table state at time kv.t, advanced row by row

// ---- loading ----------------------------------------------------------------------------------
window.forgeReplayIndex = (list) => { index = list; buildPicker(); };
window.forgeReplay = (data) => { setRun(prepare(data)); };

function loadScript(src) {
  const s = document.createElement("script");
  s.src = src;
  s.onerror = () => { $("blurb").textContent = `Could not load ${src}.`; };
  document.body.appendChild(s);
}

function buildPicker() {
  const picker = $("picker");
  picker.innerHTML = "";
  for (const item of index) {
    const b = document.createElement("button");
    b.textContent = item.title;
    b.dataset.name = item.name;
    b.setAttribute("aria-pressed", "false");
    b.onclick = () => choose(item.name);
    picker.appendChild(b);
  }
  const wanted = new URLSearchParams(location.search).get("run");
  choose(index.some((i) => i.name === wanted) ? wanted : index[0].name);
}

function choose(name) {
  for (const b of $("picker").children) b.setAttribute("aria-pressed", String(b.dataset.name === name));
  pause();
  loadScript(`replays/${name}.js`);
}

// ---- derived data -----------------------------------------------------------------------------
function prepare(d) {
  const byId = new Map();
  for (const r of d.requests) {
    // the first token comes out at the end of the step that finishes the prompt: the prefill segment
    // just before the first decode segment (or the last segment, for a one-token answer)
    const k = r.segments.findIndex((s) => s[2] === "decode");
    const before = k > 0 ? r.segments[k - 1] : k === -1 ? r.segments[r.segments.length - 1] : null;
    r.firstToken = before ? before[1] : k === 0 ? r.segments[0][0] : null;
    byId.set(r.id, r);
  }
  // lanes: interactive rows first, then batch, each in arrival order
  const order = [...d.requests].sort((a, b) => (a.lane === b.lane ? a.arrive - b.arrive : a.lane === "batch" ? 1 : -1));
  order.forEach((r, i) => { r.row = i; });
  d.order = order;
  d.byId = byId;
  d.numBlocks = d.engine.num_blocks;
  d.bins = gpuBins(d);
  d.energyMax = Math.max(1e-9, ...d.requests.map((r) => (r.energy_j ? r.energy_j[0] + r.energy_j[1] : 0)));
  return d;
}

function gpuBins(d) {
  // per bin: seconds of prefill steps, decode-only steps; a step with any prompt work counts as prefill
  const n = Math.max(1, Math.ceil(d.duration_s / BIN_S));
  const bins = Array.from({ length: n }, () => [0, 0]);
  for (const [t0, t1, p] of d.steps) {
    let a = Math.max(0, t0);
    while (a < t1) {
      const i = Math.min(n - 1, Math.floor(a / BIN_S));
      const b = Math.min(t1, (i + 1) * BIN_S);
      bins[i][p > 0 ? 0 : 1] += Math.max(0, b - a);
      if (b <= a) break;
      a = b;
    }
  }
  return bins;
}

function phaseAt(r, time) {
  if (time < r.arrive) return null;
  if (r.end !== null && time >= r.end) return "done";
  for (const [p0, p1] of r.pauses) if (time >= p0 && (p1 === null || time < p1)) return "paused";
  let last = null;
  for (const s of r.segments) {
    if (s[0] > time) break;
    last = s;
  }
  if (!r.admit.length || time < r.admit[0] || last === null) return "queued";
  return last[2];
}

function kvAt(time) {
  // replay KV change rows up to `time`; rewind from the start when seeking backwards
  if (!kv || time < kv.t) kv = { i: 0, t: 0, tables: new Map(), free: run.numBlocks };
  const rows = run.kv;
  while (kv.i < rows.length && rows[kv.i][0] <= time) {
    const [, free, grow, drop] = rows[kv.i];
    for (const rid of drop) kv.tables.delete(rid);
    for (const [rid, blocks] of Object.entries(grow)) {
      const id = Number(rid);
      if (!kv.tables.has(id)) kv.tables.set(id, []);
      kv.tables.get(id).push(...blocks);
    }
    kv.free = free;
    kv.i += 1;
  }
  kv.t = time;
  return kv;
}

function powerAt(time) {
  const p = run.power;
  if (!p.length) return null;
  let lo = 0;
  let hi = p.length - 1;
  if (time <= p[0][0]) return p[0][1];
  if (time >= p[hi][0]) return p[hi][1];
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (p[mid][0] <= time) lo = mid; else hi = mid;
  }
  const f = (time - p[lo][0]) / (p[hi][0] - p[lo][0]);
  return p[lo][1] + f * (p[hi][1] - p[lo][1]);
}

// ---- canvas helpers ---------------------------------------------------------------------------
function ctxFor(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = Number(canvas.getAttribute("height"));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.height = `${h}px`;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = '11px "JetBrains Mono", ui-monospace, Consolas, monospace';
  return { ctx, w, h };
}

let hatch = null;
function pausedFill(ctx) {
  if (!hatch) {
    const c = document.createElement("canvas");
    c.width = 6; c.height = 6;
    const g = c.getContext("2d");
    g.strokeStyle = C.paused; g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(0, 6); g.lineTo(6, 0); g.stroke();
    hatch = c;
  }
  return ctx.createPattern(hatch, "repeat");
}

function timeAxis(ctx, x0, x1, y, dur) {
  ctx.fillStyle = C.muted;
  ctx.strokeStyle = C.grid;
  const step = niceStep(dur / 8);
  for (let s = 0; s <= dur + 1e-9; s += step) {
    const x = x0 + (s / dur) * (x1 - x0);
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, y); ctx.stroke();
    ctx.fillText(`${+s.toFixed(2)} s`, x + 3, y + 13);
  }
}

function niceStep(raw) {
  const p = 10 ** Math.floor(Math.log10(raw));
  for (const m of [1, 2, 5, 10]) if (m * p >= raw) return m * p;
  return 10 * p;
}

// ---- views ------------------------------------------------------------------------------------
const PAD = { l: 64, r: 10, t: 4, b: 20 };

function drawLanes() {
  const { ctx, w, h } = ctxFor($("lanes"));
  const dur = run.duration_s;
  const x0 = Math.max(PAD.l, ctx.measureText("interactive").width + 12); // the lane labels sit left of the bars
  const x1 = w - PAD.r;
  const plotH = h - PAD.t - PAD.b;
  const n = run.order.length;
  const rowH = plotH / n;
  const X = (s) => x0 + (s / dur) * (x1 - x0);
  timeAxis(ctx, x0, x1, h - PAD.b, dur);
  const pat = pausedFill(ctx);
  const gap = rowH > 3 ? 1 : 0;
  for (const r of run.order) {
    const y = PAD.t + r.row * rowH;
    const hh = Math.max(0.8, rowH - gap);
    const until = (a) => Math.min(a, t);
    const box = (a0, b, fill) => {
      const a = Math.max(0, a0); // the live window cuts off what began before it
      const e = until(b);
      if (e > a) { ctx.fillStyle = fill; ctx.fillRect(X(a), y, Math.max(0.6, X(e) - X(a)), hh); }
    };
    if (r.arrive > t) continue;
    const firstAdmit = r.admit.length ? r.admit[0] : (r.end ?? dur);
    box(r.arrive, firstAdmit, C.queued);
    for (const [p0, p1] of r.pauses) box(p0, p1 ?? r.end ?? dur, pat);
    for (const [a, b, phase] of r.segments) box(a, b, C[phase]);
  }
  // lane labels
  ctx.fillStyle = C.muted;
  const batch = run.order.find((r) => r.lane === "batch");
  ctx.fillText("interactive", 4, PAD.t + 12);
  if (batch) {
    const y = PAD.t + batch.row * rowH;
    ctx.strokeStyle = C.muted;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    ctx.fillText("batch", 4, y + 12);
  }
  // playhead
  ctx.strokeStyle = C.text;
  ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(X(t), 0); ctx.lineTo(X(t), h - PAD.b); ctx.stroke();
  ctx.lineWidth = 1;
  $("lanes").hit = (mx, my) => {
    const row = Math.floor((my - PAD.t) / rowH);
    const r = run.order[row];
    return r && mx >= x0 ? requestTip(r) : null;
  };
}

function kvOwners() {
  const owners = new Map();
  for (const [rid, blocks] of kvAt(t).tables) for (const b of blocks) {
    if (!owners.has(b)) owners.set(b, []);
    owners.get(b).push(rid);
  }
  return owners;
}

function drawKv() {
  const canvas = $("kv");
  const { ctx, w, h } = ctxFor(canvas);
  const nb = run.numBlocks;
  let cell = Math.floor(Math.sqrt((w * h) / nb));
  while (cell > 2 && Math.floor(w / cell) * Math.floor(h / cell) < nb) cell -= 1;
  const cols = Math.floor(w / cell);
  const owners = kvOwners();
  const inset = cell >= 6 ? 1 : 0;
  for (let b = 0; b < nb; b++) {
    const x = (b % cols) * cell;
    const y = Math.floor(b / cols) * cell;
    const o = owners.get(b);
    let fill = C.free;
    if (o) {
      const req = run.byId.get(o[0]);
      fill = req && phaseAt(req, t) === "decode" ? C.decode : C.prefill;
    }
    ctx.fillStyle = fill;
    ctx.fillRect(x + inset, y + inset, cell - 2 * inset, cell - 2 * inset);
    if (o && o.length > 1) {
      ctx.fillStyle = C.text;
      const s = Math.max(1.5, cell / 4);
      ctx.fillRect(x + cell / 2 - s / 2, y + cell / 2 - s / 2, s, s);
    }
  }
  canvas.hit = (mx, my) => {
    const b = Math.floor(my / cell) * cols + Math.floor(mx / cell);
    if (mx >= cols * cell || b >= nb) return null;
    const o = owners.get(b) || [];
    return `<b>Block ${b}</b>` + row("tokens", `${run.engine.block_size}`) +
      row("used by", o.length ? o.map((id) => `#${id}`).join(", ") : "nobody (free)");
  };
}

function drawTree() {
  const canvas = $("tree");
  const { ctx, w, h } = ctxFor(canvas);
  const tables = [...kvAt(t).tables.entries()].filter(([, b]) => b.length);
  tables.sort((a, b) => {
    const x = a[1];
    const y = b[1];
    for (let i = 0; i < Math.min(x.length, y.length); i++) if (x[i] !== y[i]) return x[i] - y[i];
    return x.length - y.length;
  });
  const depth = Math.max(1, ...tables.map(([, b]) => b.length));
  const rowH = Math.min(14, h / Math.max(1, tables.length));
  const colW = w / depth;
  const groups = []; // [depth, first row, last row, block]
  for (let d = 0; d < depth; d++) {
    let start = -1;
    for (let i = 0; i <= tables.length; i++) {
      const blk = i < tables.length ? tables[i][1][d] : undefined;
      const prev = start >= 0 ? tables[start][1][d] : undefined;
      if (start >= 0 && blk !== prev) { groups.push([d, start, i - 1, prev]); start = -1; }
      if (start < 0 && blk !== undefined) start = i;
    }
  }
  for (const [d, a, b] of groups) {
    const n = b - a + 1;
    ctx.fillStyle = TREE_RAMP[n >= 5 ? 3 : n >= 3 ? 2 : n - 1];
    ctx.fillRect(d * colW, a * rowH, Math.max(0.8, colW - (colW > 3 ? 1 : 0)), n * rowH - 1);
  }
  if (!tables.length) {
    ctx.fillStyle = C.muted;
    ctx.fillText("no running requests at this moment", 8, 18);
  }
  canvas.hit = (mx, my) => {
    const d = Math.floor(mx / colW);
    const i = Math.floor(my / rowH);
    const g = groups.find((x) => x[0] === d && i >= x[1] && i <= x[2]);
    if (!g) return null;
    const n = g[2] - g[1] + 1;
    return `<b>Block ${g[3]}</b>` + row("position in prompt", `tokens ${d * run.engine.block_size} to ${(d + 1) * run.engine.block_size - 1}`) +
      row("shared by", `${n} running request${n > 1 ? "s" : ""}`);
  };
}

function drawGpu() {
  const canvas = $("gpu");
  const { ctx, w, h } = ctxFor(canvas);
  const dur = run.duration_s;
  const x0 = PAD.l;
  const x1 = w - PAD.r;
  const yb = h - PAD.b;
  const plotH = yb - PAD.t;
  const X = (s) => x0 + (s / dur) * (x1 - x0);
  timeAxis(ctx, x0, x1, yb, dur);
  ctx.fillStyle = C.muted;
  ctx.fillText("100%", 8, PAD.t + 10);
  ctx.fillText("0%", 8, yb);
  const bw = X(BIN_S) - X(0);
  run.bins.forEach(([p, d], i) => {
    const a = i * BIN_S;
    if (a > t) return;
    const len = Math.min(BIN_S, dur - a);
    if (len <= 0) return;
    const fp = p / len;
    const fd = d / len;
    const x = X(a);
    const ww = Math.max(0.8, bw - (bw > 4 ? 1 : 0));
    ctx.fillStyle = C.prefill;
    ctx.fillRect(x, yb - fp * plotH, ww, fp * plotH);
    ctx.fillStyle = C.decode;
    ctx.fillRect(x, yb - (fp + fd) * plotH, ww, fd * plotH);
  });
  ctx.strokeStyle = C.text;
  ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(X(t), 0); ctx.lineTo(X(t), yb); ctx.stroke();
  ctx.lineWidth = 1;
  canvas.hit = (mx) => {
    const i = Math.floor(((mx - x0) / (x1 - x0)) * dur / BIN_S);
    const bin = run.bins[i];
    if (!bin) return null;
    const len = Math.min(BIN_S, dur - i * BIN_S);
    const pct = (v) => `${Math.round((100 * v) / len)}%`;
    return `<b>${(i * BIN_S).toFixed(2)} to ${((i + 1) * BIN_S).toFixed(2)} s</b>` + row("prefill", pct(bin[0])) +
      row("decode", pct(bin[1])) + row("idle", pct(Math.max(0, len - bin[0] - bin[1])));
  };
}

function drawEnergy() {
  const canvas = $("energy");
  const { ctx, w, h } = ctxFor(canvas);
  if (!run.energy) {
    ctx.fillStyle = C.muted;
    ctx.fillText("Energy was not recorded for this run (no power calibration yet).", 8, 18);
    canvas.hit = () => null;
    return;
  }
  const x0 = PAD.l;
  const x1 = w - PAD.r;
  const yb = h - PAD.b;
  const plotH = yb - PAD.t - 8;
  const reqs = run.requests.filter((r) => r.energy_j);
  const bw = (x1 - x0) / Math.max(1, reqs.length);
  const Y = (j) => (j / run.energyMax) * plotH;
  const step = niceStep(run.energyMax / 4);
  ctx.strokeStyle = C.grid;
  ctx.fillStyle = C.muted;
  for (let j = 0; j <= run.energyMax + 1e-9; j += step) {
    ctx.beginPath(); ctx.moveTo(x0, yb - Y(j)); ctx.lineTo(x1, yb - Y(j)); ctx.stroke();
    ctx.fillText(`${+j.toFixed(1)} J`, 4, yb - Y(j) + 4);
  }
  ctx.fillText("requests in arrival order; filled when they finish", x0, h - 4);
  reqs.forEach((r, i) => {
    if (r.end === null || r.end > t) return;
    const [p, d] = r.energy_j;
    const x = x0 + i * bw;
    const ww = Math.max(0.8, bw - (bw > 4 ? 2 : 0));
    ctx.fillStyle = C.prefill;
    ctx.fillRect(x, yb - Y(p), ww, Y(p));
    ctx.fillStyle = C.decode;
    ctx.fillRect(x, yb - Y(p) - Y(d), ww, Y(d));
  });
  canvas.hit = (mx) => {
    const r = reqs[Math.floor((mx - x0) / bw)];
    return r && mx >= x0 ? requestTip(r) : null;
  };
}

// ---- tiles, tooltips, table -------------------------------------------------------------------
function row(k, v) {
  return `<div class="row"><span>${k}</span><span class="num">${v}</span></div>`;
}

function requestTip(r) {
  const ms = (s) => `${Math.round(s * 1000)} ms`;
  let html = `<b>Request #${r.id}</b> (${r.lane})` + row("prompt tokens", `${r.prompt} (${r.cached} cached)`);
  if (r.out !== null) html += row("output tokens", r.out);
  if (r.admit.length) html += row("waited in queue", ms(r.admit[0] - r.arrive));
  if (r.firstToken !== null) html += row("first token after", ms(r.firstToken - r.arrive));
  if (r.pauses.length) html += row("paused", `${r.pauses.length}x (${r.pauses.map((p) => p[2]).join(", ")})`);
  if (r.end !== null) html += row("total time", ms(r.end - r.arrive));
  if (r.energy_j) html += row("energy", `${(r.energy_j[0] + r.energy_j[1]).toFixed(2)} J`);
  if (r.reason) html += row("ended by", r.reason);
  return html;
}

function drawTiles() {
  let running = 0;
  let waiting = 0;
  let done = 0;
  for (const r of run.requests) {
    const ph = phaseAt(r, t);
    if (ph === "prefill" || ph === "decode") running += 1;
    else if (ph === "queued" || ph === "paused") waiting += 1;
    else if (ph === "done") done += 1;
  }
  const state = kvAt(t);
  const used = run.numBlocks - state.free;
  const watts = powerAt(t);
  const tiles = [
    ["running", running],
    ["waiting", waiting],
    ["finished", `${done} / ${run.requests.length}`],
    ["KV blocks in use", `${Math.round((100 * used) / run.numBlocks)}%`],
    ["GPU power", watts === null ? "n/a" : `${Math.round(watts)} W`],
  ];
  $("tiles").innerHTML = tiles.map(([k, v]) =>
    `<div class="tile"><div class="label">${k}</div><div class="value">${v}</div></div>`).join("");
}

function buildTable() {
  const head = ["request", "lane", "arrived (s)", "queued (ms)", "first token (ms)", "prompt", "cached", "output",
    "pauses", "total (ms)", "energy (J)"];
  const ms = (v) => (v === null ? "" : Math.round(v * 1000));
  const body = run.requests.map((r) => [
    `#${r.id}`, r.lane, r.arrive.toFixed(2), r.admit.length ? ms(r.admit[0] - r.arrive) : "",
    r.firstToken !== null ? ms(r.firstToken - r.arrive) : "", r.prompt, r.cached, r.out ?? "", r.pauses.length,
    r.end !== null ? ms(r.end - r.arrive) : "", r.energy_j ? (r.energy_j[0] + r.energy_j[1]).toFixed(2) : "",
  ]);
  $("table").innerHTML = `<table><thead><tr>${head.map((x) => `<th>${x}</th>`).join("")}</tr></thead><tbody>` +
    body.map((cells) => `<tr>${cells.map((x) => `<td>${x}</td>`).join("")}</tr>`).join("") + "</tbody></table>";
}

function attachTips() {
  const tip = $("tip");
  for (const id of ["lanes", "kv", "tree", "gpu", "energy"]) {
    const canvas = $(id);
    canvas.addEventListener("mousemove", (e) => {
      const rect = canvas.getBoundingClientRect();
      const html = canvas.hit ? canvas.hit(e.clientX - rect.left, e.clientY - rect.top) : null;
      if (!html) { tip.style.display = "none"; return; }
      tip.innerHTML = html;
      tip.style.display = "block";
      const x = Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
      const y = Math.min(e.clientY + 14, window.innerHeight - tip.offsetHeight - 8);
      tip.style.left = `${x}px`;
      tip.style.top = `${y}px`;
    });
    canvas.addEventListener("mouseleave", () => { tip.style.display = "none"; });
  }
}

// ---- playback ---------------------------------------------------------------------------------
function setRun(d) {
  run = d;
  kv = null;
  $("blurb").textContent = d.blurb;
  const e = d.engine;
  const rate = d.requests.length / Math.max(1e-9, d.requests[d.requests.length - 1].arrive || 1);
  $("facts").textContent = `${d.requests.length} requests, ${e.num_blocks} KV blocks of ${e.block_size} tokens, ` +
    `recorded ${d.recorded_utc.replace("T", " ").replace("Z", " UTC")}`;
  $("facts").title = `about ${rate.toFixed(1)} requests per second`;
  writeNotes(d);
  buildTable();
  const q = new URLSearchParams(location.search).get("t");
  seek(q !== null ? Math.min(d.duration_s, Number(q)) : 0);
  if (new URLSearchParams(location.search).get("autoplay") === "1") play();
}

function median(xs) {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function writeNotes(d) {
  // each panel's note states what this run shows, computed from the run's own numbers
  const pct = (x) => `${Math.round(100 * x)}%`;
  const waits = d.requests.filter((r) => r.admit.length).map((r) => r.admit[0] - r.arrive);
  const paused = d.requests.filter((r) => r.pauses.length).length;
  $("lanes-note").textContent = `One row per request, in arrival order. Median wait in the queue ` +
    `${Math.round(1000 * median(waits))} ms; ${paused} of ${d.requests.length} requests were paused at least once.`;

  const minFree = d.kv.reduce((m, row) => Math.min(m, row[1]), d.numBlocks);
  $("kv-note").textContent = `Each cell is one block of ${d.engine.block_size} tokens, colored by what its ` +
    `request is doing. Peak use: ${pct((d.numBlocks - minFree) / d.numBlocks)} of ${d.numBlocks} blocks.`;

  const cached = d.requests.reduce((s, r) => s + r.cached, 0);
  const prompt = d.requests.reduce((s, r) => s + r.prompt, 0);
  $("tree-note").textContent = `One row per running request, one column per block; shared prefixes merge. ` +
    `${pct(cached / Math.max(1, prompt))} of all prompt tokens in this run came from the prefix cache.`;

  const pre = d.bins.reduce((s, b) => s + b[0], 0);
  const dec = d.bins.reduce((s, b) => s + b[1], 0);
  $("gpu-note").textContent = `Over the run: ${pct(pre / d.duration_s)} prefill steps, ${pct(dec / d.duration_s)} ` +
    `decode-only steps, ${pct(Math.max(0, 1 - (pre + dec) / d.duration_s))} idle (250 ms bins; a step with any ` +
    `prompt work counts as prefill).`;

  if (d.energy) {
    const per = d.requests.filter((r) => r.energy_j).map((r) => r.energy_j[0] + r.energy_j[1]);
    const out = d.requests.reduce((s, r) => s + (r.energy_j && r.out ? r.out : 0), 0);
    $("energy-note").textContent = `Median ${median(per).toFixed(1)} J per request, ` +
      `${(d.energy.requests_j / Math.max(1, out)).toFixed(3)} J per output token (GPU board energy above idle; ` +
      `conservation error ${(100 * d.energy.conservation_error).toFixed(1)}%).`;
  } else {
    $("energy-note").textContent = "GPU board energy charged to each finished request, split by phase.";
  }
}

function draw() {
  if (!run) return;
  drawLanes();
  drawKv();
  drawTree();
  drawGpu();
  drawEnergy();
  drawTiles();
  $("time").textContent = `${t.toFixed(2)} s / ${run.duration_s.toFixed(1)} s`;
  $("scrub").value = String(Math.round((1000 * t) / run.duration_s));
}

function seek(time) {
  t = Math.max(0, Math.min(run.duration_s, time));
  draw();
}

function frame(now) {
  if (!playing) return;
  if (lastFrame !== null) seek(t + ((now - lastFrame) / 1000) * Number($("speed").value));
  lastFrame = now;
  if (t >= run.duration_s) { pause(); return; }
  requestAnimationFrame(frame);
}

function play() {
  if (!run) return;
  if (t >= run.duration_s) seek(0);
  playing = true;
  lastFrame = null;
  $("play").textContent = "Pause";
  requestAnimationFrame(frame);
}

function pause() {
  playing = false;
  $("play").textContent = "Play";
}

// ---- live mode (/forge/viz/?live=1 on a running server) ----------------------------------------
// The server streams the glass box's raw record of the last LIVE_S seconds (GET /forge/live, server-sent
// events). It is converted to the replay format here, the way bench/replay_build.py does it, minus energy.
// Without the steps log, a step counts as prefill when it carries more tokens than requests.
const LIVE_S = 30;

function fromLive(rec) {
  const t0 = rec.now_us - LIVE_S * 1e6;
  const T = (us) => (us - t0) / 1e6;
  const spans = new Map(rec.spans.map((s) => [s[0], s]));
  const at = (step, end) => (spans.has(step) ? T(spans.get(step)[end ? 2 : 1]) : null);
  const requests = rec.requests.map((r) => {
    const admits = r.admissions;
    const pauses = r.preemptions.map(([step, tUs, reason]) => {
      const resumed = admits.find((a) => a[0] > step);
      return [T(tUs), resumed ? T(resumed[1]) : null, reason];
    });
    const segments = r.segments.map(([phase, a, b, n]) => [at(a, false), at(b, true), phase, n])
      .filter((s) => s[0] !== null && s[1] !== null);
    const f = r.finish;
    const end = f ? at(f[0], true) : r.cancelled_us !== null ? T(r.cancelled_us) : null;
    return {
      id: r.id, lane: r.lane, prompt: r.prompt_tokens, cached: admits.length ? admits[0][2] : 0,
      out: f ? f[1] : null, arrive: T(r.arrival_us), admit: admits.map((a) => T(a[1])), segments, pauses, end,
      reason: f ? f[2] : r.cancelled_us !== null ? "cancelled" : null,
    };
  }).sort((a, b) => a.arrive - b.arrive);
  return {
    name: "live", title: "Live", recorded_utc: new Date().toISOString().slice(0, 19) + "Z",
    blurb: `Live from this server: the last ${LIVE_S} s, updated twice a second. Energy is not measured live.`,
    engine: { num_blocks: rec.num_blocks, block_size: rec.block_size }, workload: "live", duration_s: LIVE_S,
    requests, power: [], energy: null,
    steps: rec.spans.map(([, a, b, tokens, items]) => [T(a), T(b), tokens > items ? tokens : 0, tokens > items ? 0 : tokens, items]),
    kv: [[LIVE_S, rec.free, rec.tables, []]],
  };
}

function startLive() {
  $("picker").style.display = "none";
  for (const id of ["play", "speed", "scrub"]) $(id).style.display = "none";
  $("blurb").textContent = "Connecting to /forge/live ...";
  const source = new EventSource("../live?window_s=" + LIVE_S);
  source.onmessage = (e) => {
    run = prepare(fromLive(JSON.parse(e.data)));
    kv = null;
    $("blurb").textContent = run.blurb;
    $("facts").textContent = `${run.requests.length} requests in the window, ${run.numBlocks} KV blocks`;
    writeNotes(run);
    buildTable();
    seek(LIVE_S);
  };
  source.onerror = () => { $("blurb").textContent = "Lost the connection to /forge/live; retrying."; };
}

$("play").onclick = () => (playing ? pause() : play());
$("scrub").oninput = (e) => { pause(); seek((Number(e.target.value) / 1000) * run.duration_s); };
window.addEventListener("resize", draw);
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.code === "Space") { e.preventDefault(); playing ? pause() : play(); }
});
attachTips();
if (new URLSearchParams(location.search).get("live") === "1") startLive();
else loadScript("replays/index.js");
