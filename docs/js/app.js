/* Inside Multi-Head Attention — interactive figures.
 * Vanilla JS + SVG/canvas. All numbers come from data/*.json, produced by
 * experiments/*.py. Nothing here is simulated.
 */
(() => {
  "use strict";
  const L = 12, H = 12, NH = 144;
  const SVGNS = "http://www.w3.org/2000/svg";
  const $ = (s, r = document) => r.querySelector(s);
  const fmt = (v, d = 3) => (v == null ? "–" : Number(v).toFixed(d));
  const pct = (v, d = 1) => (100 * v).toFixed(d) + "%";

  /* ---------- one colour scale for every attention heatmap ---------- */
  // Fixed domain [0, 1]; square-root transfer so small weights stay visible.
  const STOPS = [[255, 255, 255], [222, 235, 247], [158, 202, 225], [66, 146, 198], [33, 113, 181], [8, 48, 107]];
  function blue(v) {
    const t = Math.sqrt(Math.max(0, Math.min(1, v))) * (STOPS.length - 1);
    const i = Math.min(STOPS.length - 2, Math.floor(t)), f = t - i;
    const a = STOPS[i], b = STOPS[i + 1];
    return [0, 1, 2].map(k => Math.round(a[k] + (b[k] - a[k]) * f));
  }
  const blueCss = v => `rgb(${blue(v).join(",")})`;

  function el(tag, attrs = {}, parent) {
    const e = document.createElementNS(SVGNS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  /* ---------- tooltip ---------- */
  const tip = document.createElement("div");
  tip.className = "tooltip";
  document.body.appendChild(tip);
  function showTip(evt, html) {
    tip.innerHTML = html;
    tip.style.opacity = 1;
    const x = Math.min(evt.clientX + 14, window.innerWidth - 270);
    tip.style.left = x + "px";
    tip.style.top = evt.clientY + 14 + "px";
  }
  const hideTip = () => (tip.style.opacity = 0);

  function legend(container) {
    const wrap = document.createElement("div");
    wrap.className = "legend";
    const c = document.createElement("canvas");
    c.width = 160; c.height = 1;
    const ctx = c.getContext("2d");
    for (let x = 0; x < 160; x++) { ctx.fillStyle = blueCss(x / 159); ctx.fillRect(x, 0, 1, 1); }
    wrap.append("0", c, "1   attention weight (√-scaled, same scale in every heatmap)");
    container.appendChild(wrap);
  }

  /* ---------- heatmap renderers ---------- */
  function drawThumb(canvas, M) {
    const n = M.length;
    canvas.width = n; canvas.height = n;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(n, n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const [r, g, b] = blue(M[i][j]); const o = 4 * (i * n + j);
      img.data[o] = r; img.data[o + 1] = g; img.data[o + 2] = b; img.data[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  // Labelled SVG heatmap with hover tooltips; rows = queries, cols = keys.
  function bigHeatmap(container, M, tokens, opt = {}) {
    container.innerHTML = "";
    const n = tokens.length;
    const maxW = opt.width || 360;
    const lab = 78;
    const cs = Math.max(6, Math.min(22, Math.floor((maxW - lab) / n)));
    const W = lab + cs * n, Ht = lab + cs * n;
    const svg = el("svg", { viewBox: `0 0 ${W} ${Ht}`, width: "100%", style: `max-width:${W * 1.25}px` }, container);
    const g = el("g", { transform: `translate(${lab},${lab})` }, svg);
    const fs = Math.min(10, cs * 0.9);
    tokens.forEach((t, i) => {
      const special = t === "[CLS]" || t === "[SEP]";
      const rt = el("text", { x: -4, y: i * cs + cs / 2 + fs / 3, "text-anchor": "end", class: "tok-label" + (special ? " special" : "") + (i === opt.query ? " q" : ""), "font-size": fs }, g);
      rt.textContent = t;
      if (opt.onQuery) rt.addEventListener("click", () => opt.onQuery(i));
      const ct = el("text", { transform: `translate(${i * cs + cs / 2 + fs / 3},-4) rotate(-60)`, class: "tok-label" + (special ? " special" : ""), "font-size": fs }, g);
      ct.textContent = t;
    });
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const r = el("rect", { x: j * cs, y: i * cs, width: cs, height: cs, fill: blueCss(M[i][j]) }, g);
      r.addEventListener("mousemove", e => showTip(e, `<b>${opt.label || ""}</b><br>query <b>${tokens[i]}</b> → key <b>${tokens[j]}</b><br>weight = <b>${fmt(M[i][j])}</b>`));
      r.addEventListener("mouseleave", hideTip);
      if (opt.onQuery) r.addEventListener("click", () => opt.onQuery(i));
    }
    if (opt.query != null) el("rect", { x: 0, y: opt.query * cs, width: cs * n, height: cs, fill: "none", stroke: "#c2410c", "stroke-width": 1.5 }, g);
    el("rect", { x: 0, y: 0, width: cs * n, height: cs * n, fill: "none", stroke: "#cfcac0" }, g);
    el("text", { x: -lab + 2, y: -lab + 10, "font-size": 9, fill: "#5f6368" }, g).textContent = "rows: query · cols: key";
    return svg;
  }

  // Token-to-token connections for one query row.
  function connections(container, M, tokens, q, onQuery) {
    container.innerHTML = "";
    const n = tokens.length, rowH = Math.max(13, Math.min(18, 330 / n));
    const W = 340, Ht = rowH * n + 10, xl = 120, xr = 220;
    const svg = el("svg", { viewBox: `0 0 ${W} ${Ht}`, width: "100%", style: `max-width:${W}px` }, container);
    const y = i => 8 + i * rowH + rowH / 2;
    for (let j = 0; j < n; j++) {
      const w = M[q][j];
      const ln = el("line", { x1: xl + 4, y1: y(q), x2: xr - 4, y2: y(j), stroke: "#1f5fa8", "stroke-width": 0.5 + 7 * w, "stroke-opacity": Math.max(0.04, Math.sqrt(w)), "stroke-linecap": "round" }, svg);
      ln.addEventListener("mousemove", e => showTip(e, `<b>${tokens[q]}</b> → <b>${tokens[j]}</b><br>weight = <b>${fmt(w)}</b>`));
      ln.addEventListener("mouseleave", hideTip);
    }
    tokens.forEach((t, i) => {
      const sp = t === "[CLS]" || t === "[SEP]";
      const a = el("text", { x: xl, y: y(i) + 4, "text-anchor": "end", class: "tok-label" + (i === q ? " q" : "") + (sp ? " special" : ""), "font-size": 11 }, svg);
      a.textContent = t; a.addEventListener("click", () => onQuery(i));
      const b = el("text", { x: xr, y: y(i) + 4, class: "tok-label" + (sp ? " special" : ""), "font-size": 11, "fill-opacity": 0.35 + 0.65 * Math.sqrt(M[q][i]) }, svg);
      b.textContent = t;
    });
    el("text", { x: xl, y: Ht, "text-anchor": "end", "font-size": 9, fill: "#5f6368" }, svg).textContent = "query (click)";
    el("text", { x: xr, y: Ht, "font-size": 9, fill: "#5f6368" }, svg).textContent = "keys";
  }

  function statCards(container, s) {
    const items = [["prev", "previous tok"], ["next", "next tok"], ["self", "self"], ["special", "[CLS]/[SEP]"], ["entropy", "norm. entropy"]];
    container.innerHTML = items.map(([k, lab]) =>
      `<div class="stat"><div class="k">${lab}</div><div class="v">${fmt(s[k], 2)}</div><div class="bar"><i style="width:${100 * Math.min(1, s[k])}%"></i></div></div>`).join("");
  }

  function seg(container, values, cur, onChange, labelFn = v => v) {
    container.innerHTML = "";
    values.forEach(v => {
      const b = document.createElement("button");
      b.textContent = labelFn(v);
      if (v === cur) b.className = "on";
      b.addEventListener("click", () => { onChange(v); seg(container, values, v, onChange, labelFn); });
      container.appendChild(b);
    });
  }

  const meanHeads = layerAtt => {
    const n = layerAtt[0].length;
    return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => layerAtt.reduce((s, h) => s + h[i][j], 0) / layerAtt.length));
  };

  /* =================================================================
   * Figure 1 — Attention Head Explorer
   * ================================================================= */
  function initExplorer(EX) {
    const root = $("#explorer");
    const st = { ex: 0, layer: 2, k: 12, head: 0, q: 1, avg: false };

    const sel = $("#ex-sentence", root);
    EX.examples.forEach((e, i) => {
      const o = document.createElement("option");
      o.value = i; o.textContent = `${e.text.length > 52 ? e.text.slice(0, 50) + "…" : e.text}  (${e.source})`;
      sel.appendChild(o);
    });
    sel.addEventListener("change", () => { st.ex = +sel.value; st.q = 1; render(); });

    const lsel = $("#ex-layer", root);
    for (let l = 1; l <= L; l++) { const o = document.createElement("option"); o.value = l - 1; o.textContent = `Layer ${l}`; lsel.appendChild(o); }
    lsel.value = st.layer;
    lsel.addEventListener("change", () => { st.layer = +lsel.value; render(); });

    seg($("#ex-k", root), [1, 2, 4, 8, 12], st.k, v => { st.k = v; if (st.head >= v) st.head = 0; render(); });
    $("#ex-avg", root).addEventListener("change", e => { st.avg = e.target.checked; render(); });
    legend($("#ex-legend", root));

    function render() {
      const ex = EX.examples[st.ex];
      const A = ex.attn[st.layer];
      st.q = Math.min(st.q, ex.tokens.length - 1);

      const thumbs = $("#ex-thumbs", root);
      thumbs.innerHTML = "";
      thumbs.style.gridTemplateColumns = `repeat(${{ 1: 1, 2: 2, 4: 2, 8: 4, 12: 4 }[st.k]}, 1fr)`;
      for (let h = 0; h < st.k; h++) {
        const d = document.createElement("div");
        d.className = "thumb" + (h === st.head ? " sel" : "");
        const c = document.createElement("canvas");
        drawThumb(c, A[h]);
        d.append(c, `L${st.layer + 1} · H${h + 1}`);
        d.addEventListener("click", () => { st.head = h; render(); });
        thumbs.appendChild(d);
      }

      const big = $("#ex-big", root);
      big.className = "big-pair" + (st.avg ? " two" : "");
      big.innerHTML = "";
      const a = document.createElement("div");
      a.innerHTML = `<p class="panel-title">Layer ${st.layer + 1}, head ${st.head + 1}</p>`;
      const am = document.createElement("div"); a.appendChild(am); big.appendChild(a);
      bigHeatmap(am, A[st.head], ex.tokens, { query: st.q, onQuery: i => { st.q = i; render(); }, label: `L${st.layer + 1} H${st.head + 1}`, width: st.avg ? 300 : 400 });
      if (st.avg) {
        const b = document.createElement("div");
        b.innerHTML = `<p class="panel-title">Mean of all 12 heads in layer ${st.layer + 1}</p>`;
        const bm = document.createElement("div"); b.appendChild(bm); big.appendChild(b);
        bigHeatmap(bm, meanHeads(A), ex.tokens, { query: st.q, onQuery: i => { st.q = i; render(); }, label: `L${st.layer + 1} mean`, width: 300 });
      }
      connections($("#ex-conn", root), A[st.head], ex.tokens, st.q, i => { st.q = i; render(); });
      statCards($("#ex-stats", root), ex.stats[st.layer][st.head]);
      $("#ex-pred", root).textContent = `Model prediction for this sentence: ${ex.pred} (p = ${fmt(ex.prob, 3)}). Statistics are for this sentence only.`;
    }
    render();
  }

  /* =================================================================
   * Shared head selection for Figures 2 and 3
   * ================================================================= */
  const bus = { head: null, subs: [] };
  const selectHead = h => { bus.head = h; bus.subs.forEach(f => f(h)); };

  function inspector(container, PR, EX, exSelect) {
    const draw = () => {
      const h = bus.head;
      if (h == null) { container.innerHTML = `<p class="panel-sub">Click any head to inspect its attention map and scores.</p>`; return; }
      const d = PR.heads[h], ex = EX.examples[+exSelect.value];
      const rank = PR.orders.most.indexOf(h) + 1;
      container.innerHTML = `<p class="panel-title">Layer ${d.layer + 1}, head ${d.head + 1}</p>
        <div class="inspect-grid"><table class="kv">
          <tr><td>importance rank</td><td>${rank} / 144</td></tr>
          <tr><td>importance (gradient)</td><td>${fmt(d.grad, 4)}</td></tr>
          <tr><td>[CLS]/[SEP] attention</td><td>${fmt(d.special, 3)}</td></tr>
          <tr><td>normalised entropy</td><td>${fmt(d.entropy, 3)}</td></tr>
          <tr><td>previous-token</td><td>${fmt(d.prev, 3)}</td></tr>
        </table><div class="hm"></div></div>
        <p class="panel-sub">Scores: calibration split (436 sentences). Map: “${ex.text.slice(0, 60)}${ex.text.length > 60 ? "…" : ""}”</p>`;
      bigHeatmap($(".hm", container), ex.attn[d.layer][d.head], ex.tokens, { label: `L${d.layer + 1} H${d.head + 1}`, width: 300 });
    };
    exSelect.addEventListener("change", draw);
    bus.subs.push(draw);
    draw();
  }

  function fillExampleSelect(sel, EX) {
    EX.examples.forEach((e, i) => {
      const o = document.createElement("option");
      o.value = i; o.textContent = e.text.length > 42 ? e.text.slice(0, 40) + "…" : e.text;
      sel.appendChild(o);
    });
  }

  /* =================================================================
   * Figure 2 — Head Pruning Lab
   * ================================================================= */
  const STRATS = {
    random: { label: "Random", color: "var(--c-random)", hex: "#7a7f87" },
    least: { label: "Least important first", color: "var(--c-least)", hex: "#1f5fa8" },
    most: { label: "Most important first", color: "var(--c-most)", hex: "#c2410c" },
    special: { label: "Highest [CLS]/[SEP] attention first", color: "var(--c-special)", hex: "#0f766e" },
  };

  function initLab(PR, EX) {
    const root = $("#lab");
    const R = PR.meta.ratios;
    const st = { strat: "least", seed: 0, ri: 5, metric: "acc" };

    const ssel = $("#lab-strategy", root);
    Object.entries(STRATS).forEach(([k, v]) => { const o = document.createElement("option"); o.value = k; o.textContent = v.label; ssel.appendChild(o); });
    ssel.value = st.strat;
    ssel.addEventListener("change", () => { st.strat = ssel.value; $("#lab-seed-wrap", root).style.display = st.strat === "random" ? "" : "none"; render(); });
    const seedSel = $("#lab-seed", root);
    PR.meta.random_seeds.forEach(s => { const o = document.createElement("option"); o.value = s; o.textContent = `seed ${s}`; seedSel.appendChild(o); });
    seedSel.addEventListener("change", () => { st.seed = +seedSel.value; render(); });
    $("#lab-seed-wrap", root).style.display = "none";

    const slider = $("#lab-ratio", root);
    slider.max = R.length - 1; slider.value = st.ri;
    slider.addEventListener("input", () => { st.ri = +slider.value; render(); });
    seg($("#lab-metric", root), ["acc", "loss"], st.metric, v => { st.metric = v; render(); }, v => (v === "acc" ? "Accuracy" : "Cross-entropy"));

    fillExampleSelect($("#lab-ex", root), EX);
    inspector($("#lab-inspect", root), PR, EX, $("#lab-ex", root));
    bus.subs.push(() => render());

    const maxImp = Math.max(...PR.heads.map(h => h.grad));

    function orderKey() { return st.strat === "random" ? `random_${st.seed}` : st.strat; }

    function render() {
      const key = orderKey();
      const pt = PR.curves[key][st.ri];
      const removed = new Set(PR.orders[key].slice(0, pt.k));
      $("#lab-ratio-val", root).textContent = `${Math.round(R[st.ri] * 100)}% (${pt.k} of 144 heads)`;

      const b = PR.baseline;
      const rm = PR.curves.random_mean[st.ri];
      $("#lab-readout", root).innerHTML = `
        <div class="stat"><div class="k">Baseline accuracy</div><div class="v">${pct(b.eval_acc)}</div></div>
        <div class="stat"><div class="k">Masked accuracy</div><div class="v" style="color:${STRATS[st.strat].hex}">${pct(pt.acc)}</div></div>
        <div class="stat"><div class="k">Cross-entropy</div><div class="v">${fmt(pt.loss, 3)}</div><div class="k">baseline ${fmt(b.eval_loss, 3)}</div></div>
        <div class="stat"><div class="k">Active heads</div><div class="v">${144 - pt.k} / 144</div></div>`;
      $("#lab-random-note", root).textContent = `Random masking at this ratio, mean ± s.d. over ${PR.meta.random_seeds.length} seeds: ${pct(rm.acc)} ± ${pct(rm.acc_std)}.`;

      // ---- 12×12 matrix ----
      const box = $("#lab-matrix", root);
      box.innerHTML = "";
      const cs = 24, pad = 30;
      const svg = el("svg", { viewBox: `0 0 ${pad + cs * H + 4} ${pad + cs * L + 4}`, width: "100%", style: "max-width:380px" }, box);
      const g = el("g", { transform: `translate(${pad},${pad})` }, svg);
      for (let h = 0; h < H; h++) el("text", { x: h * cs + cs / 2, y: -8, "text-anchor": "middle", "font-size": 9, fill: "#5f6368" }, g).textContent = h + 1;
      for (let l = 0; l < L; l++) el("text", { x: -8, y: l * cs + cs / 2 + 3, "text-anchor": "end", "font-size": 9, fill: "#5f6368" }, g).textContent = l + 1;
      el("text", { x: (cs * H) / 2, y: -20, "text-anchor": "middle", "font-size": 9, fill: "#5f6368" }, g).textContent = "head →";
      el("text", { x: -22, y: -8, "font-size": 9, fill: "#5f6368" }, g).textContent = "layer";
      PR.heads.forEach((d, i) => {
        const x = d.head * cs, y = d.layer * cs, off = removed.has(i);
        const v = Math.max(0, d.grad) / maxImp;
        const r = el("rect", { class: "cell", x: x + 1, y: y + 1, width: cs - 2, height: cs - 2, rx: 2, fill: off ? "#f1efe9" : blueCss(0.08 + 0.92 * v), stroke: i === bus.head ? "#c2410c" : off ? "#d8d3c9" : "none", "stroke-width": i === bus.head ? 2 : 1 }, g);
        if (off) { el("line", { x1: x + 6, y1: y + 6, x2: x + cs - 6, y2: y + cs - 6, stroke: "#a39e94", "stroke-width": 1.2 }, g); el("line", { x1: x + cs - 6, y1: y + 6, x2: x + 6, y2: y + cs - 6, stroke: "#a39e94", "stroke-width": 1.2 }, g); }
        r.addEventListener("mousemove", e => showTip(e, `Layer ${d.layer + 1}, head ${d.head + 1} — ${off ? "<b>masked</b>" : "active"}<br>importance ${fmt(d.grad, 4)}`));
        r.addEventListener("mouseleave", hideTip);
        r.addEventListener("click", () => selectHead(i));
      });

      drawCurves($("#lab-curves", root), PR, st);
    }
    render();
  }

  function drawCurves(box, PR, st) {
    box.innerHTML = "";
    const R = PR.meta.ratios, m = st.metric;
    const W = 460, Ht = 270, ml = 46, mr = 12, mt = 10, mb = 36;
    const series = { random: PR.curves.random_mean, least: PR.curves.least, most: PR.curves.most, special: PR.curves.special };
    const vals = Object.values(series).flatMap(s => s.map(p => p[m] + (p[m + "_std"] || 0)));
    const lo = m === "acc" ? Math.min(0.45, Math.floor(Math.min(...vals) * 20) / 20) : 0;
    const hi = m === "acc" ? 1 : Math.ceil(Math.max(...vals) * 5) / 5;
    const X = r => ml + (r / 0.9) * (W - ml - mr);
    const Y = v => mt + (1 - (v - lo) / (hi - lo)) * (Ht - mt - mb);
    const svg = el("svg", { viewBox: `0 0 ${W} ${Ht}`, width: "100%" }, box);
    const ticks = 5;
    for (let i = 0; i <= ticks; i++) {
      const v = lo + ((hi - lo) * i) / ticks;
      el("line", { x1: ml, x2: W - mr, y1: Y(v), y2: Y(v), stroke: "#efebe4" }, svg);
      el("text", { x: ml - 6, y: Y(v) + 3, "text-anchor": "end", "font-size": 10, fill: "#5f6368" }, svg).textContent = m === "acc" ? Math.round(v * 100) + "%" : v.toFixed(1);
    }
    [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9].forEach(r =>
      (el("text", { x: X(r), y: Ht - mb + 14, "text-anchor": "middle", "font-size": 10, fill: "#5f6368" }, svg).textContent = Math.round(r * 100) + "%"));
    el("text", { x: (ml + W - mr) / 2, y: Ht - 4, "text-anchor": "middle", "font-size": 10, fill: "#5f6368" }, svg).textContent = "fraction of heads masked";
    el("text", { transform: `translate(11,${(mt + Ht - mb) / 2}) rotate(-90)`, "text-anchor": "middle", "font-size": 10, fill: "#5f6368" }, svg).textContent = m === "acc" ? "eval accuracy (436 sentences)" : "eval cross-entropy";
    if (m === "acc") {
      el("line", { x1: ml, x2: W - mr, y1: Y(0.5), y2: Y(0.5), stroke: "#bbb", "stroke-dasharray": "3 3" }, svg);
      el("text", { x: W - mr, y: Y(0.5) - 4, "text-anchor": "end", "font-size": 9, fill: "#9aa0a6" }, svg).textContent = "≈ chance";
    }
    // random band
    const rm = series.random;
    const band = rm.map((p, i) => `${X(R[i])},${Y(p[m] + p[m + "_std"])}`).concat(rm.slice().reverse().map((p, i) => `${X(R[R.length - 1 - i])},${Y(p[m] - p[m + "_std"])}`));
    el("polygon", { points: band.join(" "), fill: "#7a7f87", "fill-opacity": 0.15 }, svg);
    Object.entries(series).forEach(([k, s]) => {
      const active = k === st.strat;
      el("polyline", { points: s.map((p, i) => `${X(R[i])},${Y(p[m])}`).join(" "), fill: "none", stroke: STRATS[k].hex, "stroke-width": active ? 2.6 : 1.4, "stroke-opacity": active ? 1 : 0.55 }, svg);
      s.forEach((p, i) => {
        const c = el("circle", { cx: X(R[i]), cy: Y(p[m]), r: active ? 3 : 2, fill: STRATS[k].hex, "fill-opacity": active ? 1 : 0.5 }, svg);
        c.addEventListener("mousemove", e => showTip(e, `<b>${STRATS[k].label}</b>${k === "random" ? " (mean of seeds)" : ""}<br>${Math.round(R[i] * 100)}% masked (${p.k} heads)<br>accuracy ${pct(p.acc)} · loss ${fmt(p.loss, 3)}`));
        c.addEventListener("mouseleave", hideTip);
      });
    });
    el("line", { x1: X(R[st.ri]), x2: X(R[st.ri]), y1: mt, y2: Ht - mb, stroke: "#1d1d1f", "stroke-width": 1, "stroke-dasharray": "2 3" }, svg);
    const lg = document.createElement("div");
    lg.className = "chart-legend";
    lg.innerHTML = Object.entries(STRATS).map(([k, v]) => `<span style="--c:${v.hex}">${v.label}${k === "random" ? " (mean ± s.d.)" : ""}</span>`).join("");
    box.prepend(lg);
  }

  /* =================================================================
   * Figure 3 — attention pattern vs importance
   * ================================================================= */
  function initScatter(PR, EX) {
    const root = $("#scatter");
    fillExampleSelect($("#sc-ex", root), EX);
    inspector($("#sc-inspect", root), PR, EX, $("#sc-ex", root));
    $("#sc-rho", root).textContent = fmt(PR.correlations.spearman_special_vs_gradient, 2);
    const box = $("#sc-plot", root);
    const W = 460, Ht = 300, ml = 52, mr = 12, mt = 10, mb = 38;
    const xs = PR.heads.map(h => h.special), ys = PR.heads.map(h => h.grad);
    const ylo = 0, yhi = Math.max(...ys) * 1.05;
    const X = v => ml + v * (W - ml - mr);
    const Y = v => mt + (1 - (v - ylo) / (yhi - ylo)) * (Ht - mt - mb);
    function draw() {
      box.innerHTML = "";
      const svg = el("svg", { viewBox: `0 0 ${W} ${Ht}`, width: "100%" }, box);
      for (let i = 0; i <= 5; i++) {
        const v = i / 5;
        el("line", { x1: X(v), x2: X(v), y1: mt, y2: Ht - mb, stroke: "#efebe4" }, svg);
        el("text", { x: X(v), y: Ht - mb + 14, "text-anchor": "middle", "font-size": 10, fill: "#5f6368" }, svg).textContent = v.toFixed(1);
      }
      for (let i = 0; i <= 4; i++) {
        const v = ylo + ((yhi - ylo) * i) / 4;
        el("line", { x1: ml, x2: W - mr, y1: Y(v), y2: Y(v), stroke: "#efebe4" }, svg);
        el("text", { x: ml - 6, y: Y(v) + 3, "text-anchor": "end", "font-size": 10, fill: "#5f6368" }, svg).textContent = v.toFixed(3);
      }
      el("line", { x1: ml, x2: W - mr, y1: Y(0), y2: Y(0), stroke: "#bbb" }, svg);
      el("text", { x: (ml + W - mr) / 2, y: Ht - 4, "text-anchor": "middle", "font-size": 10, fill: "#5f6368" }, svg).textContent = "mean attention to [CLS] + [SEP]";
      el("text", { transform: `translate(12,${(mt + Ht - mb) / 2}) rotate(-90)`, "text-anchor": "middle", "font-size": 10, fill: "#5f6368" }, svg).textContent = "importance (gradient score)";
      PR.heads.forEach((d, i) => {
        const on = i === bus.head;
        const c = el("circle", { cx: X(d.special), cy: Y(d.grad), r: on ? 6 : 4, fill: on ? "#c2410c" : "#1f5fa8", "fill-opacity": on ? 1 : 0.55, stroke: "#fff", "stroke-width": 0.8, style: "cursor:pointer" }, svg);
        c.addEventListener("mousemove", e => showTip(e, `Layer ${d.layer + 1}, head ${d.head + 1}<br>[CLS]/[SEP] attention ${fmt(d.special, 3)}<br>importance ${fmt(d.grad, 4)}`));
        c.addEventListener("mouseleave", hideTip);
        c.addEventListener("click", () => selectHead(i));
      });
    }
    bus.subs.push(draw);
    draw();
  }

  /* ---------- live numbers in the prose ---------- */
  function fillNumbers(PR) {
    const c = PR.curves, at = (k, r) => c[k][PR.meta.ratios.indexOf(r)];
    const map = {
      "base-acc": pct(PR.baseline.eval_acc),
      "rho": fmt(PR.correlations.spearman_special_vs_gradient, 2),
    };
    document.querySelectorAll("[data-num]").forEach(e => {
      const k = e.dataset.num;
      if (map[k]) e.textContent = map[k];
      const m = k.match(/^(\w+)@(\d+)$/);
      if (m) e.textContent = pct(at(m[1], +m[2] / 100).acc);
    });
  }

  Promise.all([fetch("data/explorer.json").then(r => r.json()), fetch("data/pruning.json").then(r => r.json())])
    .then(([EX, PR]) => {
      initExplorer(EX);
      initLab(PR, EX);
      initScatter(PR, EX);
      fillNumbers(PR);
      selectHead(PR.orders.most[0]);
    })
    .catch(err => {
      document.querySelectorAll(".fig-box").forEach(b => (b.innerHTML = `<p class="note">Could not load experiment data (${err}). Serve the folder over HTTP, e.g. <code>python -m http.server</code> inside <code>docs/</code>.</p>`));
    });
})();
