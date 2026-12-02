"use strict";
/* SAM 3 · Cultivos — interfaz con pestañas.
 * Workspace = una pestaña de análisis (subir imagen, parámetros, visor lado a lado, guardar).
 * Viewer    = dos canvas: original | original + capa de análisis (con opacidad).
 * La "capa" (layer) es un canvas transparente del tamaño de la imagen; es lo que se guarda como overlay.png.
 */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const loadImg = src => new Promise((ok, ko) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => ko(new Error("No se pudo cargar la imagen")); i.src = src; });
const today = () => new Date().toISOString().slice(0, 10);
const fmtNum = (v, d = 1) => (v === null || v === undefined) ? "—" : (+v).toLocaleString("es", { maximumFractionDigits: d });
let READY = false;

function toast(msg, err = false) {
  const t = $("#toast");
  t.textContent = msg; t.className = "toast" + (err ? " err" : ""); t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), 3500);
}

// ---------------------------------------------------------------- API
async function jsonOrThrow(r) {
  if (r.ok) return r.json();
  let msg = r.statusText;
  try { const d = (await r.json()).detail; msg = typeof d === "string" ? d : JSON.stringify(d); } catch { /* sin cuerpo */ }
  const e = new Error(msg || `Error ${r.status}`); e.status = r.status; throw e;
}
async function uploadImage(file, encode = true) {
  const fd = new FormData(); fd.append("file", file);
  return jsonOrThrow(await fetch(`/images?encode=${encode}`, { method: "POST", body: fd }));
}

// ---------------------------------------------------------------- parámetros (inputs con data-p)
const FMT = {
  deg: v => `${v}°`, "2": v => (+v).toFixed(2), pct: v => `${(+v).toFixed(2)}%`, frac: v => `${Math.round(v * 100)}%`,
};
function bindParams(root, onChange) {
  for (const el of $$("[data-p]", root)) {
    const out = $(`[data-out="${el.dataset.p}"]`, root);
    const show = () => { if (out) out.textContent = (FMT[el.dataset.fmt] || (v => v))(el.value); };
    show();
    el.addEventListener("input", show);
    el.addEventListener("change", () => onChange(el.dataset.p));
  }
}
function readParams(root) {
  const p = {};
  for (const el of $$("[data-p]", root)) {
    const k = el.dataset.p;
    if (k === "prompts") p[k] = el.value.split(",").map(s => s.trim()).filter(Boolean);
    else if (el.type === "number") p[k] = el.value === "" ? null : +el.value;
    else p[k] = +el.value;
  }
  return p;
}
function writeParams(root, params) {
  for (const el of $$("[data-p]", root)) {
    const v = params?.[el.dataset.p];
    if (v === undefined || v === null) continue;
    el.value = Array.isArray(v) ? v.join(", ") : v;
    el.dispatchEvent(new Event("input"));
  }
}

// ---------------------------------------------------------------- visor lado a lado
class Viewer {
  constructor(root) {
    this.bar = $(".viewer-bar", root);
    this.cmp = $(".compare", root);
    this.bar.innerHTML = `<span class="grow"></span>
      <label class="row" style="gap:8px">Opacidad del análisis <input type="range" min="0" max="1" step="0.05" value="0.85"></label>
      <button class="secondary" data-layout>Apilar</button>`;
    this.cmp.innerHTML = `<figure><figcaption>Original</figcaption><canvas></canvas></figure>
      <figure><figcaption>Análisis</figcaption><canvas></canvas></figure>`;
    [this.left, this.right] = $$("canvas", this.cmp);
    this.tip = document.createElement("div"); this.tip.className = "tooltip"; this.tip.hidden = true;
    this.tip.style.position = "fixed"; document.body.appendChild(this.tip);
    this.opacity = $("input", this.bar);
    this.opacity.oninput = () => this.redraw();
    const lb = $("[data-layout]", this.bar);
    lb.onclick = () => { const s = this.cmp.classList.toggle("stacked"); lb.textContent = s ? "Lado a lado" : "Apilar"; };
    this.img = null; this.layer = null;
    this.decorate = null; this.onMove = null; this.onClick = null; this.onLeave = null;
    for (const cv of [this.left, this.right]) {
      cv.addEventListener("mousemove", e => this.onMove?.(this.toImage(cv, e), e));
      cv.addEventListener("mouseleave", () => { this.hideTip(); this.onLeave?.(); });
      cv.addEventListener("click", e => this.onClick?.(this.toImage(cv, e)));
    }
    this._raf = 0;
  }
  toImage(cv, e) {
    const r = cv.getBoundingClientRect();
    return { x: Math.floor((e.clientX - r.left) * cv.width / r.width), y: Math.floor((e.clientY - r.top) * cv.height / r.height) };
  }
  setImage(img, w, h) { this.img = img; for (const cv of [this.left, this.right]) { cv.width = w; cv.height = h; } this.redraw(); }
  setLayer(layer) { this.layer = layer; this.redraw(); }
  redraw() {
    cancelAnimationFrame(this._raf);
    this._raf = requestAnimationFrame(() => this._draw());
  }
  _draw() {
    if (!this.img) return;
    const w = this.left.width, h = this.left.height;
    for (const [cv, analysed] of [[this.left, false], [this.right, true]]) {
      const ctx = cv.getContext("2d");
      ctx.clearRect(0, 0, w, h);
      ctx.drawImage(this.img, 0, 0, w, h);
      if (analysed && this.layer) { ctx.globalAlpha = +this.opacity.value; ctx.drawImage(this.layer, 0, 0, w, h); ctx.globalAlpha = 1; }
      this.decorate?.(ctx, analysed);
    }
  }
  showTip(html, e) {
    this.tip.innerHTML = html; this.tip.hidden = false;
    this.tip.style.left = e.clientX + "px"; this.tip.style.top = e.clientY + "px";
  }
  hideTip() { this.tip.hidden = true; }
  /** Imagen analizada (original + capa) como Blob PNG, para descargar. */
  analysedBlob() { this._draw(); return new Promise(ok => this.right.toBlob(ok, "image/png")); }
}

// ---------------------------------------------------------------- espacio de trabajo (pestaña)
class Workspace {
  constructor(kind, cfg) {
    this.kind = kind; this.cfg = cfg;
    this.root = $(`.ws[data-kind="${kind}"]`);
    this.viewer = new Viewer($(".content", this.root));
    this.layer = document.createElement("canvas");
    this.file = null; this.img = null; this.imageId = null; this.result = null;
    this.busy = false; this.queued = false;
    this.statusEl = $(".ws-status", this.root);

    const drop = $(".drop", this.root), input = $("input[type=file]", drop);
    drop.onclick = () => input.click();
    input.onchange = () => { if (input.files[0]) this.load(input.files[0]); input.value = ""; };
    drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
    drop.ondragleave = () => drop.classList.remove("over");
    drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); if (e.dataTransfer.files[0]) this.load(e.dataTransfer.files[0]); };

    $(".save-panel", this.root).innerHTML = `<h3>Guardar en historial</h3>
      <label class="f">Nombre</label><input type="text" class="save-name" maxlength="120">
      <label class="f">Fecha de la imagen</label><input type="date" class="save-date">
      <label class="f">Nota</label><textarea class="save-note" maxlength="2000" placeholder="Parcela norte, después del riego…"></textarea>
      <button class="primary save-btn" style="margin-top:10px" disabled>Guardar en historial</button>`;
    $(".save-date", this.root).value = today();
    $(".save-btn", this.root).onclick = () => this.save();

    bindParams(this.root, key => { if (this.imageId) this.run(key); });
    $(".run-btn", this.root)?.addEventListener("click", () => this.run());
    cfg.init?.(this);
    this.setBusy(false);
  }
  status(msg, cls = "") { this.statusEl.textContent = msg; this.statusEl.className = "ws-status " + cls; }
  setBusy(b) {
    for (const el of $$(".run-btn", this.root)) el.disabled = b || !READY || !this.imageId;
    $(".save-btn", this.root).disabled = b || !this.result;
  }
  async load(file, params) {
    try {
      if (params) writeParams(this.root, params);
      this.file = file; this.result = null; this.imageId = null;
      this.img = await loadImg(URL.createObjectURL(file));
      const s = Math.min(1, 2048 / Math.max(this.img.naturalWidth, this.img.naturalHeight));
      this.root.classList.add("has-image");
      $(".file-name", this.root).textContent = file.name;
      $(".save-name", this.root).value = file.name.replace(/\.[^.]+$/, "");
      this.setSize(Math.round(this.img.naturalWidth * s), Math.round(this.img.naturalHeight * s));
      this.clearLayer();
      this.cfg.reset?.(this);
      this.setBusy(true);
      await this.upload();
      this.busy = false;
      await this.run();
    } catch (e) { this.status(e.message, "err"); this.setBusy(false); }
  }
  setSize(w, h) { this.layer.width = w; this.layer.height = h; this.viewer.setImage(this.img, w, h); }
  clearLayer() { this.layer.getContext("2d").clearRect(0, 0, this.layer.width, this.layer.height); this.viewer.setLayer(this.layer); }
  async upload() {
    this.status(this.cfg.encode ? "Codificando imagen…" : "Subiendo imagen…", "busy");
    const info = await uploadImage(this.file, this.cfg.encode);
    this.imageId = info.image_id; this.info = info;
    if (info.width !== this.layer.width || info.height !== this.layer.height) this.setSize(info.width, info.height);
  }
  /** POST con reintento: si esta instancia del servidor no tiene la imagen (404), se vuelve a subir. */
  async post(path, body) {
    const send = () => fetch(path, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...body, image_id: this.imageId }) });
    let r = await send();
    if (r.status === 404 && this.file) { await this.upload(); r = await send(); }
    return jsonOrThrow(r);
  }
  async run(changedKey) {
    if (!this.imageId) return;
    if (this.busy) { this.queued = true; return; }
    this.busy = true; this.setBusy(true);
    this.status(this.cfg.runMsg || "Analizando…", "busy");
    try {
      this.result = await this.cfg.analyze(this, readParams(this.root), changedKey);
      await this.cfg.render(this);
      this.viewer.setLayer(this.layer);
      this.status(`Listo · ${this.result.seconds} s${this.cfg.cachedNote?.(this) || ""}`);
    } catch (e) { this.status(e.message, "err"); }
    this.busy = false; this.setBusy(false);
    if (this.queued) { this.queued = false; this.run(); }
  }
  async save() {
    if (!this.result) return;
    const btn = $(".save-btn", this.root); btn.disabled = true;
    try {
      const overlay = await new Promise(ok => this.layer.toBlob(ok, "image/png"));
      const s = this.cfg.serialize(this);
      const fd = new FormData();
      fd.append("kind", this.kind);
      fd.append("name", $(".save-name", this.root).value.trim());
      fd.append("captured_at", $(".save-date", this.root).value);
      fd.append("note", $(".save-note", this.root).value.trim());
      fd.append("params", JSON.stringify(s.params || {}));
      fd.append("summary", JSON.stringify(s.summary || {}));
      fd.append("results", JSON.stringify(s.results || {}));
      fd.append("original", this.file, this.file.name || "original.jpg");
      fd.append("overlay", overlay, "overlay.png");
      await jsonOrThrow(await fetch("/history", { method: "POST", body: fd }));
      toast("Guardado en el historial");
      History.dirty = true;
    } catch (e) { toast("No se pudo guardar: " + e.message, true); }
    btn.disabled = false;
  }
}

/** Pinta una máscara blanca/alfa (PNG) de un color en ctx. */
function tintMask(ctx, maskImg, color, alpha) {
  const off = tintMask.off || (tintMask.off = document.createElement("canvas"));
  off.width = ctx.canvas.width; off.height = ctx.canvas.height;
  const o = off.getContext("2d");
  o.globalCompositeOperation = "source-over"; o.clearRect(0, 0, off.width, off.height);
  o.drawImage(maskImg, 0, 0, off.width, off.height);
  o.globalCompositeOperation = "source-in"; o.fillStyle = color; o.fillRect(0, 0, off.width, off.height);
  ctx.globalAlpha = alpha; ctx.drawImage(off, 0, 0); ctx.globalAlpha = 1;
}
function labelText(ctx, text, x, y, color, size) {
  ctx.font = `600 ${size}px system-ui, sans-serif`;
  const w = ctx.measureText(text).width;
  const ty = Math.max(0, y - size - 6);
  ctx.fillStyle = color; ctx.fillRect(x, ty, w + 10, size + 6);
  ctx.fillStyle = "#fff"; ctx.fillText(text, x + 5, ty + size + 1);
}

// ================================================================ 🌱 SALUD
const SALUD_SEGMENTS = [
  ["sana_pct", "Vegetación sana", "rgb(46,160,67)"],
  ["estresada_pct", "Vegetación estresada", "rgb(230,160,20)"],
  ["suelo_pct", "Suelo", "rgb(170,90,40)"],
  ["otro_pct", "Otro", "var(--panel-2)"],
];
const VERDICT_COLOR = {
  "saludable": "rgb(46,160,67)", "saludable con baja cobertura": "rgb(120,160,40)", "estrés moderado": "rgb(220,150,20)",
  "estrés severo": "rgb(210,90,30)", "árido": "rgb(170,90,40)", "sin cultivo detectado": "var(--muted)",
};
const salud = new Workspace("salud", {
  encode: true,
  analyze: (ws, p) => ws.post("/analyze/crops", { threshold: p.threshold, hue_healthy: p.hue_healthy, soil_similarity: p.soil_similarity }),
  cachedNote: ws => ws.result.mascaras_en_cache ? " (solo color, sin volver a correr SAM 3)" : "",
  async render(ws) {
    const d = ws.result;
    const ov = await loadImg("data:image/png;base64," + d.overlay_png);
    const ctx = ws.layer.getContext("2d");
    ctx.clearRect(0, 0, ws.layer.width, ws.layer.height);
    ctx.drawImage(ov, 0, 0, ws.layer.width, ws.layer.height);
    const v = $("#s-verdict");
    v.textContent = d.verdict; v.style.color = VERDICT_COLOR[d.verdict] || "inherit";
    $("#s-explain").textContent = d.explanation;
    $("#s-bar").innerHTML = SALUD_SEGMENTS.map(([k, , c]) => `<span style="width:${Math.max(0, d.coverage[k])}%;background:${c}"></span>`).join("");
    $("#s-legend").innerHTML = SALUD_SEGMENTS.map(([k, n, c]) =>
      `<li><span class="sw" style="background:${c}"></span>${n}<span class="count">${d.coverage[k]}%</span></li>`).join("");
    const det = d.detalle;
    $("#s-detail").innerHTML = [
      ["Hojas amarillentas", det.amarillenta_pct + "%"], ["Hojas secas / marrones", det.seca_pct + "%"],
      ["Tierra entre plantas", det.tierra_entre_plantas_pct + "%"], ["Sombra o sin color", det.sombra_o_sin_color_pct + "%"],
      ["Vegetación sana / total", Math.round(d.vegetacion_sana_ratio * 100) + "%"],
      ["VARI medio (informativo)", d.vari_medio_vegetacion ?? "—"],
      ["Color del suelo aprendido", det.color_de_suelo_aprendido ? "sí" : "no (poco suelo visible)"],
    ].map(([k, v]) => `<div class="row"><span>${k}</span><b>${esc(v)}</b></div>`).join("");
  },
  serialize(ws) {
    const { overlay_png, ...r } = ws.result;
    return { params: r.params, results: r,
      summary: { verdict: r.verdict, explanation: r.explanation, coverage: r.coverage, vegetacion_sana_ratio: r.vegetacion_sana_ratio } };
  },
});

// ================================================================ 🔲 DETECCIÓN
const PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#469990", "#9a6324"];
const deteccion = new Workspace("deteccion", {
  encode: true,
  runMsg: "Detectando…",
  init(ws) {
    ws.dets = []; ws.sel = null;
    for (const cb of $$("[data-v]", ws.root)) cb.onchange = () => { if (ws.result) { drawDetections(ws); ws.viewer.setLayer(ws.layer); } };
    ws.viewer.decorate = (ctx) => {
      const d = ws.dets.find(x => x.i === ws.sel);
      if (!d) return;
      const [x0, y0, x1, y1] = d.box;
      ctx.save(); ctx.lineWidth = Math.max(3, ctx.canvas.width / 250); ctx.strokeStyle = "#fff"; ctx.setLineDash([10, 6]);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0); ctx.restore();
    };
    ws.viewer.onMove = (pt, e) => {
      const hits = ws.dets.filter(d => pt.x >= d.box[0] && pt.x <= d.box[2] && pt.y >= d.box[1] && pt.y <= d.box[3]);
      if (!hits.length) return ws.viewer.hideTip();
      hits.sort((a, b) => a.area - b.area);
      const d = hits[0];
      ws.viewer.showTip(`<b>#${d.i} ${esc(d.prompt)}</b> · ${(d.score * 100).toFixed(0)}%<br>${fmtNum(d.area, 0)} px`, e);
    };
    ws.viewer.onClick = pt => {
      const hits = ws.dets.filter(d => pt.x >= d.box[0] && pt.x <= d.box[2] && pt.y >= d.box[1] && pt.y <= d.box[3]).sort((a, b) => a.area - b.area);
      selectDetection(ws, hits[0]?.i ?? null, true);
    };
  },
  reset(ws) { ws.dets = []; ws.sel = null; $("#d-rows").innerHTML = ""; $("#d-cards").innerHTML = ""; },
  analyze: (ws, p) => ws.post("/segment", { prompts: p.prompts.length ? p.prompts : ["plant"], threshold: p.threshold }),
  async render(ws) {
    ws.dets = []; ws.sel = null;
    let i = 0;
    for (const [pi, res] of ws.result.results.entries()) {
      for (const d of res.detections) {
        ws.dets.push({ i: ++i, prompt: res.prompt, color: PALETTE[pi % PALETTE.length], score: d.score, box: d.box, area: d.area,
          maskImg: await loadImg("data:image/png;base64," + d.mask_png) });
      }
    }
    drawDetections(ws);
    $("#d-cards").innerHTML = ws.result.results.map((r, pi) => `<div class="card">
        <div class="k"><span class="sw" style="background:${PALETTE[pi % PALETTE.length]}"></span>${esc(r.prompt)}</div>
        <div class="v">${r.detections.length}</div><div class="s">detecciones</div></div>`).join("")
      || `<div class="card"><div class="v">0</div><div class="s">Sin detecciones</div></div>`;
    $("#d-rows").innerHTML = ws.dets.map(d => `<tr data-i="${d.i}"><td>${d.i}</td>
        <td><span class="sw" style="background:${d.color}"></span> ${esc(d.prompt)}</td>
        <td class="num">${(d.score * 100).toFixed(1)}%</td><td class="num">${fmtNum(d.area, 0)}</td>
        <td>${d.box.map(v => Math.round(v)).join(", ")}</td></tr>`).join("");
    for (const tr of $$("#d-rows tr")) tr.onclick = () => selectDetection(ws, +tr.dataset.i, false);
  },
  serialize(ws) {
    const conteo = Object.fromEntries(ws.result.results.map(r => [r.prompt, r.detections.length]));
    return {
      params: readParams(ws.root),
      summary: { conteo, total: ws.dets.length },
      results: { detections: ws.dets.map(({ i, prompt, score, box, area }) => ({ i, prompt, score, box, area })) },
    };
  },
});
function drawDetections(ws) {
  const show = Object.fromEntries($$("[data-v]", ws.root).map(cb => [cb.dataset.v, cb.checked]));
  const ctx = ws.layer.getContext("2d");
  ctx.clearRect(0, 0, ws.layer.width, ws.layer.height);
  const lw = Math.max(2, ws.layer.width / 400), fs = Math.max(12, Math.round(ws.layer.width / 70));
  if (show.masks) for (const d of ws.dets) tintMask(ctx, d.maskImg, d.color, 0.5);
  for (const d of ws.dets) {
    const [x0, y0, x1, y1] = d.box;
    if (show.boxes) { ctx.strokeStyle = d.color; ctx.lineWidth = lw; ctx.strokeRect(x0, y0, x1 - x0, y1 - y0); }
    if (show.labels) labelText(ctx, `${d.prompt} ${(d.score * 100).toFixed(0)}%`, x0, y0, d.color, fs);
  }
}
function selectDetection(ws, i, scroll) {
  ws.sel = ws.sel === i ? null : i;
  for (const tr of $$("#d-rows tr")) tr.classList.toggle("sel", +tr.dataset.i === ws.sel);
  if (scroll && ws.sel) $(`#d-rows tr[data-i="${ws.sel}"]`)?.scrollIntoView({ block: "nearest" });
  ws.viewer.redraw();
}

// ================================================================ 🛰️ SATELITAL
const satelital = new Workspace("satelital", {
  encode: false,  // se codifica por teselas en el servidor
  runMsg: "Delimitando parcelas… (la primera vez corre SAM 3 en cada tesela)",
  cachedNote: ws => ws.result.parcelas_en_cache ? " (solo clasificación, sin volver a correr SAM 3)" : "",
  init(ws) {
    ws.parcels = []; ws.byId = new Map(); ws.labels = null; ws.sel = null; ws.hover = null;
    ws.hidden = new Set(); ws.sort = { key: "id", dir: 1 };
    ws.hl = { id: null, canvas: document.createElement("canvas") };
    for (const th of $$("#tab-satelital th[data-sort]")) th.onclick = () => {
      const k = th.dataset.sort;
      ws.sort = { key: k, dir: ws.sort.key === k ? -ws.sort.dir : (k === "id" || k === "clase" ? 1 : -1) };
      renderParcelRows(ws);
    };
    ws.viewer.decorate = (ctx, analysed) => {
      for (const id of [ws.hover, ws.sel]) {
        const p = id && ws.byId.get(id);
        if (!p) continue;
        const [x0, y0, x1, y1] = p.bbox;
        ctx.save();
        if (analysed) { ctx.drawImage(parcelHighlight(ws, p), x0, y0); }
        ctx.lineWidth = Math.max(2, ctx.canvas.width / 400); ctx.strokeStyle = id === ws.sel ? "#fff" : "rgba(255,255,255,.7)";
        ctx.setLineDash(id === ws.sel ? [] : [6, 4]); ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
        ctx.restore();
      }
    };
    ws.viewer.onMove = (pt, e) => {
      const id = labelAt(ws, pt.x, pt.y);
      const p = id && ws.byId.get(id);
      if (!p) { ws.viewer.hideTip(); if (ws.hover) { ws.hover = null; ws.viewer.redraw(); } return; }
      ws.viewer.showTip(`<b>Parcela #${p.id}</b> · ${esc(ws.result.classes[p.clase].label)}<br>
        ${p.area_ha != null ? fmtNum(p.area_ha, 2) + " ha · " : ""}${fmtNum(p.area_pct, 2)}% de la imagen<br>
        Verde ${p.verde_pct}% · VARI ${p.vari}`, e);
      if (ws.hover !== id) { ws.hover = id; ws.viewer.redraw(); }
    };
    ws.viewer.onLeave = () => { if (ws.hover) { ws.hover = null; ws.viewer.redraw(); } };
    ws.viewer.onClick = pt => selectParcel(ws, labelAt(ws, pt.x, pt.y) || null, true);
  },
  reset(ws) { ws.parcels = []; ws.byId = new Map(); ws.labels = null; ws.sel = ws.hover = null; ws.hidden.clear();
    $("#t-rows").innerHTML = ""; $("#t-cards").innerHTML = ""; $("#t-chips").innerHTML = ""; },
  analyze(ws, p) {
    if (p.bare_max > p.vigor_min) p.bare_max = p.vigor_min;
    return ws.post("/analyze/satellite", { ...p, prompts: p.prompts.length ? p.prompts : undefined });
  },
  async render(ws) {
    const r = ws.result;
    ws.parcels = r.parcels; ws.byId = new Map(r.parcels.map(p => [p.id, p]));
    if (ws.sel && !ws.byId.has(ws.sel)) ws.sel = null;
    ws.hl.id = null;
    // mapa de etiquetas: id = R + 256*G
    const li = await loadImg("data:image/png;base64," + r.labels_png);
    const c = document.createElement("canvas"); c.width = li.width; c.height = li.height;
    const cx = c.getContext("2d", { willReadFrequently: true }); cx.drawImage(li, 0, 0);
    const px = cx.getImageData(0, 0, li.width, li.height).data;
    ws.labels = { w: li.width, h: li.height, ids: new Int32Array(li.width * li.height) };
    for (let i = 0, j = 0; i < ws.labels.ids.length; i++, j += 4) ws.labels.ids[i] = px[j] + 256 * px[j + 1];
    drawParcels(ws);
    renderSatSummary(ws);
    renderParcelRows(ws);
  },
  serialize(ws) {
    const r = ws.result;
    return { params: r.params, summary: r.summary, results: { parcels: r.parcels, classes: r.classes } };
  },
});
function labelAt(ws, x, y) {
  const L = ws.labels;
  if (!L || x < 0 || y < 0 || x >= L.w || y >= L.h) return 0;
  return L.ids[y * L.w + x];
}
/** Capa de parcelas dibujada en el navegador desde el mapa de etiquetas (permite ocultar clases al instante). */
function drawParcels(ws) {
  const L = ws.labels, r = ws.result;
  if (!L) return;
  const rgba = {};
  for (const [k, c] of Object.entries(r.classes)) rgba[k] = c.color.match(/\d+/g).map(Number);
  const lut = new Uint8ClampedArray((Math.max(0, ...ws.parcels.map(p => p.id)) + 1) * 4);
  for (const p of ws.parcels) {
    if (ws.hidden.has(p.clase)) continue;
    const [cr, cg, cb] = rgba[p.clase];
    lut.set([cr, cg, cb, 170], p.id * 4);
  }
  const out = new ImageData(L.w, L.h), d = out.data, ids = L.ids, W = L.w;
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    if (!id) continue;
    const o = i * 4, a = lut[id * 4 + 3];
    if (!a) continue;
    const edge = (i % W < W - 1 && ids[i + 1] !== id) || (i + W < ids.length && ids[i + W] !== id) ||
                 (i % W > 0 && ids[i - 1] !== id) || (i >= W && ids[i - W] !== id);
    if (edge) { d[o] = d[o + 1] = d[o + 2] = 255; d[o + 3] = 235; }
    else { d[o] = lut[id * 4]; d[o + 1] = lut[id * 4 + 1]; d[o + 2] = lut[id * 4 + 2]; d[o + 3] = a; }
  }
  if (ws.layer.width !== L.w || ws.layer.height !== L.h) { ws.layer.width = L.w; ws.layer.height = L.h; }
  const ctx = ws.layer.getContext("2d");
  ctx.putImageData(out, 0, 0);
  // números de parcela (solo donde caben)
  const fs = Math.max(10, Math.round(L.w / 120));
  ctx.font = `700 ${fs}px system-ui, sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.lineWidth = Math.max(2, fs / 4); ctx.strokeStyle = "rgba(0,0,0,.75)"; ctx.fillStyle = "#fff";
  for (const p of ws.parcels) {
    if (ws.hidden.has(p.clase)) continue;
    const [x0, y0, x1, y1] = p.bbox;
    if (x1 - x0 < fs * 2.2 || y1 - y0 < fs * 1.4) continue;
    ctx.strokeText(String(p.id), p.centro[0], p.centro[1]); ctx.fillText(String(p.id), p.centro[0], p.centro[1]);
  }
  ctx.textAlign = "start"; ctx.textBaseline = "alphabetic";
}
function parcelHighlight(ws, p) {
  const hl = ws.hl;
  if (hl.id === p.id) return hl.canvas;
  const [x0, y0, x1, y1] = p.bbox, w = x1 - x0, h = y1 - y0;
  hl.canvas.width = w; hl.canvas.height = h;
  const img = new ImageData(w, h), d = img.data, L = ws.labels;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (L.ids[(y + y0) * L.w + x + x0] === p.id) { const o = (y * w + x) * 4; d[o] = d[o + 1] = d[o + 2] = 255; d[o + 3] = 110; }
  }
  hl.canvas.getContext("2d").putImageData(img, 0, 0);
  hl.id = p.id;
  return hl.canvas;
}
function renderSatSummary(ws) {
  const r = ws.result, s = r.summary;
  const ha = v => v != null ? ` · ${fmtNum(v, 1)} ha` : "";
  $("#t-cards").innerHTML = `<div class="card"><div class="k">Parcelas delimitadas</div><div class="v">${s.parcelas}</div>
      <div class="s">${s.cobertura_pct}% de la imagen${ha(s.area_total_ha)}</div></div>` +
    Object.entries(r.classes).map(([k, c]) => {
      const q = s.por_clase[k];
      return `<div class="card"><div class="k"><span class="sw" style="background:${c.color}"></span>${esc(c.label)}</div>
        <div class="v">${q.area_pct}%</div><div class="s">${q.parcelas} parcelas${ha(q.area_ha)}</div></div>`;
    }).join("") +
    `<div class="card"><div class="k">VARI medio</div><div class="v">${s.vari_medio ?? "—"}</div><div class="s">índice de verdor (informativo)</div></div>`;
  $("#t-chips").innerHTML = Object.entries(r.classes).map(([k, c]) =>
    `<button class="chip" data-c="${k}" aria-pressed="${!ws.hidden.has(k)}"><span class="sw" style="background:${c.color}"></span>${esc(c.label)}</button>`).join("");
  for (const ch of $$("#t-chips .chip")) ch.onclick = () => {
    const k = ch.dataset.c;
    ws.hidden.has(k) ? ws.hidden.delete(k) : ws.hidden.add(k);
    ch.setAttribute("aria-pressed", String(!ws.hidden.has(k)));
    drawParcels(ws); renderParcelRows(ws); ws.viewer.setLayer(ws.layer);
  };
}
function renderParcelRows(ws) {
  const { key, dir } = ws.sort;
  const rows = ws.parcels.filter(p => !ws.hidden.has(p.clase))
    .sort((a, b) => (a[key] > b[key] ? 1 : a[key] < b[key] ? -1 : 0) * dir);
  const cls = ws.result.classes;
  $("#t-rows").innerHTML = rows.map(p => `<tr data-id="${p.id}" class="${p.id === ws.sel ? "sel" : ""}">
      <td class="num">${p.id}</td>
      <td><span class="sw" style="background:${cls[p.clase].color}"></span> ${esc(cls[p.clase].label)}</td>
      <td class="num">${p.area_ha != null ? fmtNum(p.area_ha, 2) + " ha" : fmtNum(p.area_pct, 2) + "%"}</td>
      <td class="num">${p.verde_pct}%</td><td class="num">${p.vari}</td>
      <td><span class="sw" style="background:${p.color}"></span></td>
      <td class="num">${(p.score * 100).toFixed(0)}%</td></tr>`).join("")
    || `<tr><td colspan="7" class="hint">No se delimitaron parcelas. Prueba bajar el umbral o usar mosaico 3×3.</td></tr>`;
  for (const tr of $$("#t-rows tr[data-id]")) tr.onclick = () => selectParcel(ws, +tr.dataset.id, false);
}
function selectParcel(ws, id, scroll) {
  ws.sel = ws.sel === id ? null : id;
  for (const tr of $$("#t-rows tr[data-id]")) tr.classList.toggle("sel", +tr.dataset.id === ws.sel);
  if (scroll && ws.sel) $(`#t-rows tr[data-id="${ws.sel}"]`)?.scrollIntoView({ block: "nearest" });
  ws.viewer.redraw();
}

const WORKSPACES = { salud, deteccion, satelital };

// ================================================================ 🕘 HISTORIAL
const KIND_LABEL = { salud: "🌱 Salud", deteccion: "🔲 Detección", satelital: "🛰️ Satelital" };
const History = {
  kind: "", dirty: true, current: null, viewer: null,
  init() {
    for (const ch of $$("#h-filter .chip")) ch.onclick = () => {
      this.kind = ch.dataset.k;
      for (const c of $$("#h-filter .chip")) c.setAttribute("aria-pressed", String(c === ch));
      this.refresh();
    };
    $("#h-refresh").onclick = () => this.refresh();
    $("#h-back").onclick = () => this.showList();
    $("#h-delete").onclick = () => this.remove();
    $("#h-reopen").onclick = () => this.reopen();
    $("#h-download").onclick = () => this.download();
    this.viewer = new Viewer($("#h-detail .content"));
  },
  summaryLine(m) {
    const s = m.summary || {};
    if (m.kind === "salud") return `${s.verdict ?? ""} · ${s.coverage?.sana_pct ?? "?"}% sana`;
    if (m.kind === "deteccion") return Object.entries(s.conteo || {}).map(([k, v]) => `${v} ${k}`).join(" · ") || "sin detecciones";
    if (m.kind === "satelital") return `${s.parcelas ?? 0} parcelas · ${s.por_clase?.vigorosa?.area_pct ?? 0}% vigorosa`;
    return "";
  },
  async refresh() {
    try {
      const d = await jsonOrThrow(await fetch("/history" + (this.kind ? `?kind=${this.kind}` : "")));
      $("#h-warn").hidden = d.persistent;
      $("#h-empty").hidden = d.items.length > 0;
      $("#h-grid").innerHTML = d.items.map(m => `<button class="hcard" data-id="${m.id}">
          <img loading="lazy" src="/history/${m.id}/thumb.jpg" alt="">
          <div class="body"><div class="t">${esc(m.name)}</div>
          <div class="m"><span class="badge">${KIND_LABEL[m.kind] || esc(m.kind)}</span> ${esc(m.captured_at || m.created_at.slice(0, 10))}</div>
          <div class="m">${esc(this.summaryLine(m))}</div></div></button>`).join("");
      for (const c of $$("#h-grid .hcard")) c.onclick = () => this.open(c.dataset.id);
      this.dirty = false;
    } catch (e) { toast("No se pudo cargar el historial: " + e.message, true); }
  },
  showList() { $("#h-detail").hidden = true; $("#h-list").hidden = false; this.viewer.hideTip(); },
  async open(id) {
    try {
      const m = await jsonOrThrow(await fetch(`/history/${id}`));
      this.current = m;
      $("#h-list").hidden = true; $("#h-detail").hidden = false;
      $("#h-title").textContent = m.name;
      $("#h-meta").innerHTML = [
        ["Tipo", KIND_LABEL[m.kind] || m.kind], ["Fecha imagen", m.captured_at || "—"],
        ["Guardado", new Date(m.created_at).toLocaleString("es")], ["Tamaño", `${m.width} × ${m.height}`],
        ["Nota", m.note || "—"],
      ].map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("");
      $("#h-summary").innerHTML = this.summaryHTML(m);
      $("#h-params").textContent = JSON.stringify(m.params, null, 2);
      const [orig, ov] = await Promise.all([loadImg(`/history/${id}/original.jpg`), loadImg(`/history/${id}/overlay.png`)]);
      this.viewer.setImage(orig, orig.naturalWidth, orig.naturalHeight);
      this.viewer.setLayer(ov);
    } catch (e) { toast("No se pudo abrir: " + e.message, true); }
  },
  summaryHTML(m) {
    const s = m.summary || {}, row = (k, v) => `<div class="row"><span>${esc(k)}</span><b>${esc(v)}</b></div>`;
    if (m.kind === "salud") {
      const c = s.coverage || {};
      return `<div class="verdict" style="font-size:18px;color:${VERDICT_COLOR[s.verdict] || "inherit"}">${esc(s.verdict)}</div>
        <div class="hint" style="margin-bottom:8px">${esc(s.explanation)}</div>` +
        row("Vegetación sana", c.sana_pct + "%") + row("Vegetación estresada", c.estresada_pct + "%") +
        row("Suelo", c.suelo_pct + "%") + row("Otro", c.otro_pct + "%");
    }
    if (m.kind === "deteccion")
      return Object.entries(s.conteo || {}).map(([k, v]) => row(k, v)).join("") + row("Total", s.total ?? 0);
    if (m.kind === "satelital") {
      const cls = m.results?.classes || {};
      return row("Parcelas", s.parcelas) + row("Cobertura", s.cobertura_pct + "%") +
        Object.entries(s.por_clase || {}).map(([k, q]) => row(cls[k]?.label || k, `${q.area_pct}% · ${q.parcelas} parcelas`)).join("") +
        (s.area_total_ha != null ? row("Área total", fmtNum(s.area_total_ha, 1) + " ha") : "") + row("VARI medio", s.vari_medio ?? "—");
    }
    return "";
  },
  async reopen() {
    const m = this.current; if (!m) return;
    try {
      const blob = await (await fetch(`/history/${m.id}/original.jpg`)).blob();
      const file = new File([blob], `${m.name}.jpg`, { type: "image/jpeg" });
      showTab(m.kind);
      const ws = WORKSPACES[m.kind];
      await ws.load(file, m.params);
      $(".save-name", ws.root).value = m.name;
      if (m.captured_at) $(".save-date", ws.root).value = m.captured_at;
      $(".save-note", ws.root).value = m.note || "";
    } catch (e) { toast("No se pudo reabrir: " + e.message, true); }
  },
  async download() {
    const m = this.current; if (!m) return;
    const blob = await this.viewer.analysedBlob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = `${m.name.replace(/[^\w\-]+/g, "_")}_analisis.png`; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  },
  async remove() {
    const m = this.current; if (!m) return;
    if (!confirm(`¿Eliminar "${m.name}" del historial?\nSe borran la imagen original, el análisis y sus datos. No se puede deshacer.`)) return;
    try {
      await jsonOrThrow(await fetch(`/history/${m.id}`, { method: "DELETE" }));
      toast("Eliminado del historial");
      this.showList(); this.refresh();
    } catch (e) { toast("No se pudo eliminar: " + e.message, true); }
  },
};
History.init();

// ================================================================ pestañas y estado
function showTab(name) {
  if (!$(`#tab-${name}`)) name = "salud";
  for (const b of $$("nav.tabs button")) b.setAttribute("aria-selected", String(b.dataset.tab === name));
  for (const s of $$("section.tab")) s.hidden = s.id !== `tab-${name}`;
  if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  if (name === "historial" && History.dirty) { History.showList(); History.refresh(); }
}
for (const b of $$("nav.tabs button")) b.onclick = () => showTab(b.dataset.tab);
window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));
showTab(location.hash.slice(1) || "salud");

async function poll() {
  try {
    const r = await (await fetch("/health")).json();
    READY = r.ready;
    const st = $("#status");
    st.textContent = r.ready ? `Modelo ${r.variant} · ${r.device === "cuda" ? "GPU" : "CPU"}` : "Cargando modelo…";
    st.classList.toggle("ok", r.ready);
    $("#h-warn").hidden = r.history_persistent !== false;
  } catch { $("#status").textContent = "Servidor no disponible"; }
  for (const ws of Object.values(WORKSPACES)) if (!ws.busy) ws.setBusy(false);
  if (!READY) setTimeout(poll, 2000);
}
poll();
