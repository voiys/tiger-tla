// The graph view (WP-B): ties layout + canvas + renderer + overlays to the bus. Plan §2.7, §2.8, §4.11.
//
//   createGraphView(ctx, mount) -> { render, setSelection, setHighlight, setWalk, resetWhole, teardown, destroy }
//
// One pane: an open canvas (svg.viz-graph) with floating overlays, or a message view when there is no
// graph to draw. Geometry comes from graph/layout.js and is never changed here: selecting, stepping,
// highlighting and expanding move classes and append elements, nothing else.

import { h, svg as s, measureText } from "./dom.js";
import { diffEntries } from "./statetext.js";
import * as layoutApi from "./layout.js";
import { placeLabels } from "./labels.js";
import { frameInitial, frameFit, tierOf } from "./camera.js";
import { createCanvas } from "./canvas.js";
import { createRenderer } from "./render.js";
import { createOverlays } from "./overlays.js";
import { proofView, errorView, summaryView, WHOLE_MAX } from "./outcomes.js";

const ERROR_KINDS = { parse_error: "parse", config_error: "config", runtime_error: "runtime" };
const CORRIDOR_OVER = 150;
const PAN_STEP = 48;
const ZOOM_STEP = 1.3;
const PLACE_EVERY_MS = 150;      // label placement while the camera moves
const SHEET_BELOW = 640;
const NUMERAL_MIN_PITCH = 22;    // px on screen between two discs before step numbers are dropped

const { pickView, buildView, layout: runLayout, expand: expandLayout } = layoutApi;
const boxesHit = (a, b) => a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;

export function createGraphView(ctx, mount) {
  const bus = ctx.bus;
  const pane = h("div", { class: "viz viz-graphpane", "data-mode": "empty" });
  mount.replaceChildren(pane);
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  const coarse = window.matchMedia("(pointer: coarse)");

  let mode = "empty", whole = false;
  let A = null, L = null, saved = null, wholeL = null;
  let svgEl = null, canvas = null, renderer = null, overlays = null, ro = null;
  let vp = { w: 0, h: 0 }, rule = 0, pinned = false, tier = "", tiny = false;
  let stepKeys = [], outIdx = new Map(), inIdx = new Map(), layers = new Map();
  let selKey = null, focusKey = null, hoverKey = null, hlName = null;
  let userOpen = null, userPicked = false, readoutSig = "";
  let prevAnchors = new Map(), placedNow = [], lastPlace = 0, labelRaf = 0, numScale = 1;

  /** Event handlers and frame callbacks fail loud through the controller, like bus callbacks do. */
  const guard = (fn) => (...args) => { try { return fn(...args); } catch (err) { ctx.fail(err); return undefined; } };

  // ---------------------------------------------------------------- mode and build

  function pickMode() {
    const m = ctx.model;
    if (!m) return "empty";
    const r = m.result || {};
    if (m.error || ERROR_KINDS[r.status]) return "error";
    if (!m.trace && (m.symbolic || r.symbolic_active)) return "symbolic";
    if (!ctx.d.analysis) return "summary";
    const spec = pickView(ctx.d.analysis, { whole });
    return spec.mode === "full" ? "graph" : spec.mode;
  }

  function teardown() {
    if (ro) { ro.disconnect(); ro = null; }
    if (labelRaf) { cancelAnimationFrame(labelRaf); labelRaf = 0; }
    if (canvas) { canvas.destroy(); canvas = null; }
    if (renderer) { renderer.destroy(); renderer = null; }
    if (overlays) { overlays.destroy(); overlays = null; }
    svgEl = null; A = null; L = null; saved = null; wholeL = null;
    vp = { w: 0, h: 0 }; rule = 0; pinned = false; tier = ""; tiny = false;
    stepKeys = []; outIdx = new Map(); inIdx = new Map(); layers = new Map();
    selKey = focusKey = hoverKey = null; hlName = null; userOpen = null; userPicked = false; readoutSig = "";
    prevAnchors = new Map(); placedNow = []; lastPlace = 0; numScale = 1;
  }

  /** Rebuilds the whole pane for the current model. */
  function render() {
    teardown();
    if (pane.parentNode !== mount) mount.replaceChildren(pane);
    mode = pickMode();
    pane.setAttribute("data-mode", mode);
    pane.replaceChildren();
    const message = mode === "error" || mode === "symbolic" || mode === "summary";
    // A message view can be taller than the slot; the pane then scrolls and must be reachable by keyboard.
    if (message) { pane.setAttribute("tabindex", "0"); pane.setAttribute("role", "region"); pane.setAttribute("aria-label", "Result details"); }
    else { pane.removeAttribute("tabindex"); pane.removeAttribute("role"); pane.removeAttribute("aria-label"); }
    const m = ctx.model;
    if (mode === "empty") { pane.appendChild(h("div", { class: "viz-empty" }, h("p", null, "Run a check to see the state graph"))); return; }
    if (mode === "error") { pane.appendChild(errorView(m)); return; }
    if (mode === "symbolic") { pane.appendChild(proofView(m)); return; }
    if (mode === "summary") { pane.appendChild(summaryView(m)); return; }

    A = ctx.d.analysis;
    const world = s("g", { class: "viz-world" }), labels = s("g", { class: "viz-labels" });
    svgEl = s("svg", { class: "viz-graph", "data-tier": "inspect", tabindex: -1, role: "group", "aria-describedby": "viz-graph-keys" }, world, labels);
    pane.append(
      h("span", { class: "viz-sr", id: "viz-graph-keys" }, "Arrow keys move between states along transitions. Enter selects a state. Plus and minus zoom, 0 fits the graph, Escape returns to the canvas, where arrow keys pan."),
      svgEl);
    overlays = createOverlays({
      pane, bus, ctx,
      actions: {
        zoomIn: guard(() => canvas.zoomBy(ZOOM_STEP)), zoomOut: guard(() => canvas.zoomBy(1 / ZOOM_STEP)),
        fit: guard(() => { pinned = true; canvas.fit(); }),
        toggleWhole: guard(toggleWhole), back: guard(() => ctx.exploreBack()), restart: guard(() => ctx.exploreRestart()),
        expand: guard(() => { if (selKey !== null) expandNode(selKey); }),
        inspect: guard((open) => { userOpen = !!open; syncInspector(); afterOverlayChange(); }),
      },
    });
    renderer = createRenderer({ svg: svgEl, world, labels, measure: measureText });
    canvas = createCanvas({ svg: svgEl, world, labels, getLayout: () => L, getViewport: () => vp, onCamera: guard(onCamera), reducedMotion: () => reduced.matches });

    setLayout(runLayout(buildView(A, pickView(A, { whole })), { measure: measureText, pointerCoarse: coarse.matches }));
    syncChrome();

    svgEl.addEventListener("click", guard(onClick));
    svgEl.addEventListener("keydown", guard(onKey));
    svgEl.addEventListener("pointerover", guard(onOver));
    svgEl.addEventListener("pointerout", guard(onOut));
    svgEl.addEventListener("focusin", guard(onFocusIn));
    svgEl.addEventListener("focusout", guard(onFocusOut));
    pane.addEventListener("keydown", guard(onPaneKey));
    // Measure viewport and frame synchronously BEFORE first paint so .viz-world never flashes at (0,0,1).
    const rect = pane.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      vp = { w: rect.width, h: rect.height };
      svgEl.style.width = `${vp.w}px`;
      svgEl.style.height = `${vp.h}px`;
      syncAll("init");
      frame();
    } else {
      syncAll("init");
    }
    ro = new ResizeObserver(guard(onResize));
    ro.observe(pane);
  }

  /** Takes a fresh layout: indexes it and rebuilds the SVG. */
  function setLayout(next) {
    L = next;
    index();
    renderer.setLayout(L, A);
    prevAnchors = new Map(); placedNow = [];
    const shown = L.nodes.length, total = ctx.d.g ? ctx.d.n : shown;
    svgEl.setAttribute("aria-label", mode === "trace" ? `Failing path, ${shown} ${shown === 1 ? "state" : "states"}`
      : shown === total ? `State graph, ${shown} ${shown === 1 ? "state" : "states"}` : `State graph, ${shown} of ${total} states drawn`);
  }

  function index() {
    stepKeys = []; outIdx = new Map(); inIdx = new Map(); layers = new Map();
    for (const nd of L.nodes) {
      for (const st of nd.steps) stepKeys[st - 1] = nd.key;
      if (!layers.has(nd.rank)) layers.set(nd.rank, []);
      layers.get(nd.rank).push(nd);
    }
    for (const list of layers.values()) list.sort((a, b) => a.y - b.y || a.order - b.order);
    for (const e of L.edges) link(e);
  }
  function link(e) {
    if (e.from === e.to) return;
    if (!outIdx.has(e.from)) outIdx.set(e.from, []);
    if (!inIdx.has(e.to)) inIdx.set(e.to, []);
    outIdx.get(e.from).push(e); inIdx.get(e.to).push(e);
  }
  const node = (key) => (key === null || key === undefined || !L || !L.nodeAt.has(key) ? null : L.nodes[L.nodeAt.get(key)]);

  // ---------------------------------------------------------------- overlays content

  function syncChrome() {
    const d = ctx.d, m = ctx.model;
    const large = !!(d.g && d.n > CORRIDOR_OVER);
    overlays.setControls({
      whole: large && d.n <= WHOLE_MAX && (mode !== "trace") ? whole : null,
      walking: !!ctx.explore, canBack: !!(ctx.explore && ctx.explore.path.length >= 2),
    });
    const items = [];
    if (L.nodes.some((x) => x.init)) items.push("init");
    if (A.path) items.push("path");
    if (L.edges.some((e) => e.lasso || e.stutter)) items.push("loop");
    if (L.nodes.some((x) => x.stopBar === "accent")) items.push("deadlock");
    if (L.nodes.some((x) => x.stopBar === "neutral")) items.push("sink");
    if (ctx.explore) items.push("walk");
    if (L.nodes.some((x) => x.frontier > 0)) items.push("frontier");
    overlays.setKey(items);

    const cue = mode === "trace" ? "Failing path only"
      : ctx.explorable && !ctx.explore && !whole ? "Select a next state to walk from Init" : null;
    const spec = {};
    if (m.symmetry) spec.symmetry = m.symmetry;
    // A wave whose depths all hold one state is a flat bar and says nothing: no readout then.
    if (large && m.level_counts && m.level_counts.length > 1 && m.level_counts.some((c) => c > 1)) {
      const t = d.trace;
      let mark = null;
      if (t && d.traceOnGraph && t.kind !== "liveness") {
        const depth = d.g.level[t.steps[t.steps.length - 1].state] - d.levelMin + 1;
        if (depth <= m.level_counts.length) mark = { depth, word: t.kind === "deadlock" ? "Stuck" : "Rule broken" };
      }
      // A static picture: the bars are too small to be a control (the full wave in a summary is a slider).
      spec.wave = { counts: m.level_counts, mark, onPick: null };
    }
    if (cue) spec.cue = cue;
    // The readout is rebuilt only when what it shows changes (the cue goes once a walk starts).
    const sig = `${cue}|${spec.symmetry ? 1 : 0}|${spec.wave ? 1 : 0}`;
    if (sig !== readoutSig) { readoutSig = sig; overlays.setReadout(spec.symmetry || spec.wave || spec.cue ? spec : null); syncDepth(); }
  }

  function stateValues(nd) {
    if (nd.state !== null && nd.state !== undefined) return ctx.d.valuesOf(nd.state);
    const t = ctx.d.trace;
    return t && nd.steps.length ? t.steps[nd.steps[0] - 1].values : null;
  }
  /** The step of the running sequence (trace or walk) this node stands for, 0-based, or -1. */
  function seqStepOf(nd) {
    if (!ctx.seq) return -1;
    const cur = ctx.seqActive();
    if (ctx.explore) {
      const p = ctx.explore.path;
      if (p[cur] && String(p[cur].state) === nd.key) return cur;
      for (let i = p.length - 1; i >= 0; i--) if (String(p[i].state) === nd.key) return i;
      return -1;
    }
    if (!nd.steps.length) return -1;
    return nd.steps.includes(cur + 1) ? cur : nd.steps[0] - 1;
  }

  function inspectorInfo(nd) {
    const d = ctx.d, parts = [];
    const step = seqStepOf(nd);
    if (step >= 0) parts.push(ctx.explore ? `Walk step ${step + 1}` : `Step ${step + 1} of ${ctx.seq.steps.length}`);
    if (nd.state !== null && nd.state !== undefined) parts.push(`Depth ${nd.rank + 1}`);
    if (nd.init) parts.push("Initial state");
    if (nd.deadlock) parts.push("Stuck");
    else if (nd.stopBar) parts.push("No next state");
    // Folded transitions that leave this state, by class (the selected node shows exactly these on the graph).
    const hc = { back: 0, same: 0, cross: 0 };
    let selfPair = null;
    for (const id of L.hidden.get(nd.key) || []) {
      const p = A.pairs[A.pairAt.get(id)];
      if (!p || A.keyOf(p.u) !== nd.key) continue;
      if (p.cls === "self") { if (!p.virtual) selfPair = p; } else if (p.cls in hc) hc[p.cls]++;
    }
    const open = userOpen !== null ? userOpen : false;
    return {
      key: nd.key, strong: parts[0] || "State", rest: parts.length > 1 ? " · " + parts.slice(1).join(" · ") : "", open,
      body() {
        const vals = stateValues(nd);
        const changed = step > 0 && ctx.seq ? ctx.seq.rows[step].cells : null;
        const names = vals ? d.vars.filter((v) => v in vals) : [];
        const notes = [];
        if (nd.deadlock) notes.push({ text: "No next action can run from this state" });
        if (hc.back) notes.push({ text: `${hc.back} ${hc.back === 1 ? "transition returns" : "transitions return"} to earlier states (shown on graph)` });
        if (hc.same) notes.push({ text: `${hc.same} ${hc.same === 1 ? "transition goes" : "transitions go"} to the same depth (shown on graph)` });
        if (hc.cross) notes.push({ text: `${hc.cross} more ${hc.cross === 1 ? "transition goes" : "transitions go"} to the next depth (shown on graph)` });
        if (selfPair) notes.push({ text: "Stays in this state on", mono: selfPair.acts.length > 3 ? `${selfPair.acts.slice(0, 2).join(", ")} +${selfPair.acts.length - 2}` : selfPair.acts.join(", ") });
        const t = d.trace;
        if (t && nd.steps.includes(t.steps.length)) {
          if (t.loop_to !== null && t.loop_to !== undefined) notes.push({ text: `Returns to step ${t.loop_to + 1} on`, mono: t.loop_action || "an unnamed action", accent: true });
          else if (t.stuttering) notes.push({ text: "Can stay idle here forever" });
        }
        return {
          vals: names.map((v) => ({ k: v, v: vals[v], changed: !!(changed && changed.has(v)) })),
          notes, expand: nd.frontier > 0 ? { count: nd.frontier } : null,
        };
      },
    };
  }

  function nodeRectAt(nd, cam) {
    const hw = (nd.shape === "capsule" ? nd.w / 2 : nd.r) + (nd.init ? 4 : 0), hh = (nd.shape === "capsule" ? nd.h / 2 : nd.r) + (nd.init ? 4 : 0);
    const right = hw + (nd.stopBar ? 7.5 : 0);
    return { x0: (nd.x - hw) * cam.k + cam.x, y0: (nd.y - hh) * cam.k + cam.y, x1: (nd.x + right) * cam.k + cam.x, y1: (nd.y + hh) * cam.k + cam.y };
  }

  function syncInspector() {
    const nd = node(selKey);
    overlays.setInspector(nd ? inspectorInfo(nd) : null);
    dodge();
  }
  /** Marks the open panel should keep clear of besides the selected node: the counterexample and the walk,
   *  each grown by a caption's height. */
  function avoidRects(cam) {
    const walked = new Set(ctx.explore ? ctx.explore.path.slice(0, ctx.explore.cursor + 1).map((p) => String(p.state)) : []);
    const out = [];
    for (const nd of L.nodes) {
      if (!nd.onPath && !walked.has(nd.key)) continue;
      const r = nodeRectAt(nd, cam);
      out.push({ x0: r.x0 - 14, y0: r.y0 - 14, x1: r.x1 + 14, y1: r.y1 + 14 });
    }
    return out;
  }
  function dodge() {
    const nd = node(selKey);
    if (!nd || !vp.w) return;
    const before = overlays.inspectorDock();
    const cam = canvas.target();
    const after = overlays.dodge(nodeRectAt(nd, cam), vp, avoidRects(cam));
    if (after === "sheet" && before !== "sheet") canvas.ensureVisible([nd.key], { w: vp.w, h: Math.max(120, vp.h * 0.5) });
  }
  /** After an overlay opened, closed or moved: labels must clear its new box. */
  function afterOverlayChange() { overlays.invalidate(); placeSoon(); }

  // ---------------------------------------------------------------- camera, tiers, labels

  function onResize(entries) {
    const r = entries[entries.length - 1].contentRect;
    const first = !vp.w || !vp.h;
    if (!first && Math.abs(r.width - vp.w) < 0.5 && Math.abs(r.height - vp.h) < 0.5) return;
    const prevW = vp.w, prevH = vp.h;
    vp = { w: r.width, h: r.height };
    // Pixel size, not 100%: a percent-sized <svg> lays out all of its text again whenever anything
    // else in the results area changes size (measured: 2.7 ms against 1.0 ms per step on 200 steps).
    if (vp.w && vp.h) { svgEl.style.width = `${vp.w}px`; svgEl.style.height = `${vp.h}px`; }
    if (!L || !vp.w || !vp.h) return;
    overlays.invalidate();
    if (first) {
      frame();
    } else if (!pinned && !canvas.userMoved() && (Math.abs(vp.w - prevW) > 40 || Math.abs(vp.h - prevH) > 40)) {
      frame();
    } else {
      dodge();
      placeNow();
    }
  }

  /** First frame (plan §4.10): shows the failure, or opens the state space from Init. */
  function frame() {
    const activeKey = selKey !== null ? selKey : (L.nodes.length ? L.nodes[0].key : null);
    const f = whole && ctx.d.n > CORRIDOR_OVER ? { ...frameFit(L, vp), rule: 0 } : frameInitial(L, vp, { activeKey, hasTrace: !!A.path });
    rule = f.rule;
    canvas.set({ x: f.x, y: f.y, k: f.k });
    dodge();
    placeNow();
  }

  function onCamera(cam, phase) {
    const t = tierOf(cam.k);
    if (t !== tier) { tier = t; renderer.setTier(t); }
    let pitch = Infinity;
    for (let i = 1; i < L.layerX.length; i++) pitch = Math.min(pitch, L.layerX[i] - L.layerX[i - 1]);
    const nowTiny = pitch * cam.k < NUMERAL_MIN_PITCH;
    if (nowTiny !== tiny) { tiny = nowTiny; svgEl.classList.toggle("is-tiny", tiny); }
    renderer.scaleLabels(cam.k);
    // Step numerals are the path's non-colour cue: below zoom 1 they are scaled back up (to at most 1.4x of
    // their drawn size, 1.15x in a capsule) so they stay readable. Quantised so a zoom rarely restyles them.
    const ns = Math.round(Math.min(1.4, Math.max(1, 1 / cam.k)) * 20) / 20;
    if (ns !== numScale) { numScale = ns; svgEl.style.setProperty("--num-s", String(ns)); svgEl.style.setProperty("--num-s-cap", String(Math.min(ns, 1.15))); }
    if (phase === "settle") { dodge(); placeNow(); syncDepth(); }
    else if (performance.now() - lastPlace > PLACE_EVERY_MS) placeNow();
  }

  function labelState() {
    const neighbourKeys = new Set(), highlightEdgeIds = new Set();
    if (selKey !== null) {
      for (const e of outIdx.get(selKey) || []) neighbourKeys.add(e.to);
      for (const e of inIdx.get(selKey) || []) neighbourKeys.add(e.from);
    }
    if (hlName !== null) for (const id of L.byAction.get(hlName) || []) highlightEdgeIds.add(id);
    const walkedKeys = new Set(ctx.explore ? ctx.explore.path.slice(0, ctx.explore.cursor + 1).map((p) => String(p.state)) : []);
    // Label non-overlapping edges on small passing graphs so every transition reads at a glance.
    const tinyGraph = !A.path && L.nodes.length <= 12;
    return { selectedKey: selKey, neighbourKeys, walkedKeys, highlightEdgeIds, tinyGraph };
  }
  /** Captions of walked states say what changed from the walk's previous step, not from the BFS parent
   *  (the layout's caption): a walk can reach a state along a different transition than BFS did. */
  function walkCaptions() {
    const ex = ctx.explore, out = new Map();
    if (!ex) return out;
    const path = ex.path.slice(0, ex.cursor + 1);
    for (let i = 1; i < path.length; i++) {
      const before = ctx.d.valuesOf(path[i - 1].state), now = ctx.d.valuesOf(path[i].state);
      if (!before || !now) continue;
      const lines = [];
      for (const k of Object.keys(now)) {
        if (before[k] === now[k]) continue;
        for (const e of diffEntries(k, before[k] === undefined ? null : before[k], now[k])) {
          const line = `${e.label} = ${e.value}`;
          lines.push(line.length > layoutApi.CONST.CAPTION_CHARS ? line.slice(0, layoutApi.CONST.CAPTION_CHARS - 1) + "…" : line);
          if (lines.length === 2) break;
        }
        if (lines.length === 2) break;
      }
      const key = String(path[i].state);
      if (lines.length) out.set(key, { one: lines.slice(0, 1), two: lines });
      else out.delete(key);
    }
    return out;
  }
  function computeLabels() {
    if (L.view.dots && tier === "macro" && !A.path) return [];
    const cam = canvas.camera();
    const over = walkCaptions();
    const lay = over.size ? { ...L, nodes: L.nodes.map((nd) => (over.has(nd.key) && !nd.init ? { ...nd, caption: over.get(nd.key) } : nd)) } : L;
    return placeLabels({
      camera: cam, viewport: vp, tier: tierOf(cam.k), layout: lay, extraEdges: renderer.revealed(),
      state: labelState(), obstacles: { rects: overlays.rects() }, previous: prevAnchors, measure: measureText,
    });
  }
  /** Full placement: on a new layout, on camera settle, and at most every 150 ms while the camera moves. */
  function placeNow() {
    if (!L || !vp.w || !vp.h) return;
    lastPlace = performance.now();
    placedNow = computeLabels();
    prevAnchors = new Map(placedNow.map((p) => [p.id, p.anchor]));
    renderer.setLabels(placedNow, canvas.camera().k);
  }
  /** After a selection or highlight change: only the labels that belong to it change (plan §4.7). The rest
   *  stay exactly where they are; a new label that would sit on one of them waits for the next full pass. */
  function placeAffected() {
    labelRaf = 0;
    if (!L || !vp.w || !vp.h) return;
    const t0 = performance.now();
    if (canvas.isMoving()) { ctx.addStepMs(performance.now() - t0); return; }   // the settle pass places everything
    const fresh = computeLabels();
    const had = new Map(placedNow.map((p) => [p.id, p]));
    const freshIds = new Set(fresh.map((p) => p.id));
    const keep = placedNow.filter((p) => freshIds.has(p.id) || p.kind === "node");
    const out = keep.slice();
    for (const p of fresh) {
      if (had.has(p.id)) continue;
      if (keep.some((q) => boxesHit(p.bbox, q.bbox))) continue;
      out.push(p); keep.push(p);
    }
    placedNow = out;
    for (const p of out) prevAnchors.set(p.id, p.anchor);
    renderer.setLabels(out, canvas.camera().k);
    ctx.addStepMs(performance.now() - t0);
  }
  function placeSoon() { if (!labelRaf) labelRaf = requestAnimationFrame(guard(placeAffected)); }

  function syncDepth() {
    const nd = node(selKey);
    overlays.setDepth(nd && nd.state !== null && nd.state !== undefined ? nd.rank + 1 : 0);
  }

  // ---------------------------------------------------------------- selection, highlight, walk

  function keyForSelection() {
    if (!L) return null;
    if (mode === "trace") { const k = stepKeys[ctx.seq ? ctx.seqActive() : 0]; return k === undefined ? null : k; }
    const id = bus.get().selectedStateId;
    return id === null || id === undefined ? null : String(id);
  }

  function nextKeysOf(key) {
    const out = new Set();
    if (!ctx.explorable || key === null) return out;
    for (const e of outIdx.get(key) || []) out.add(e.to);
    return out;
  }

  /** Plan §4.11: classes and tabindex, revealed edges, pill text, ensureVisible, two labels. Nothing else. */
  function setSelection(source) {
    if (!L) return;
    let key = keyForSelection();
    if (key !== null && !L.nodeAt.has(key)) key = (mode === "focus" || mode === "corridor") && reveal(key) ? key : null;
    selKey = key;
    renderer.setState({ selectedKey: key, nextKeys: nextKeysOf(key) });
    const nd = node(key);
    overlays.setInspector(nd ? inspectorInfo(nd) : null);
    if (nd && source !== "graph" && source !== "init" && vp.w) {
      const keys = [key];
      if (ctx.seq && !ctx.explore) { const nk = stepKeys[ctx.seqActive() + 1]; if (nk !== undefined) keys.push(nk); }
      if (!canvas.ensureVisible(keys) && keys.length > 1) canvas.ensureVisible([key]);
    }
    if (nd && source === "graph" && ctx.explore && vp.w) keepWalkInView(key);
    if (nd && vp.w) {
      const before = overlays.inspectorDock();
      const cam = canvas.target();
      const after = overlays.dodge(nodeRectAt(nd, cam), vp, avoidRects(cam));
      if (after !== before) overlays.invalidate();
      if (after === "sheet") canvas.ensureVisible([key], { w: vp.w, h: Math.max(120, vp.h * 0.5) });
    }
    placeSoon();
  }

    // A walk needs somewhere to go. A click never moves the canvas, except when it leaves every next state
    // outside the stage: then the nearest one is brought in.
  function keepWalkInView(key) {
    const nd = node(key);
    if (!nd || !vp.w) return;
    const cam = canvas.target();
    // A next state under the controls or the inspector cannot be clicked, so it does not count as in view.
    const over = overlays.rects();
    const inView = (o) => {
      const r = nodeRectAt(o, cam);
      return r.x0 >= 0 && r.y0 >= 0 && r.x1 <= vp.w && r.y1 <= vp.h && !over.some((q) => boxesHit(r, q));
    };
    const next = [...nextKeysOf(key)].filter((k) => k !== key).map(node).filter(Boolean);
    if (next.length && !next.every(inView)) {
      next.sort((a, b) => Math.hypot(a.x - nd.x, a.y - nd.y) - Math.hypot(b.x - nd.x, b.y - nd.y));
      // Bring the state and all its next states above the bottom overlay row (control cluster, pill);
      // when they do not all fit, the state and its nearest next state.
      const bottom = over.reduce((m, q) => (q.y0 > vp.h / 2 ? Math.min(m, q.y0) : m), vp.h);
      const area = { w: vp.w, h: Math.max(120, bottom) };
      const all = [key, ...next.map((o) => o.key)];
      const fits = (() => {
        let y0 = Infinity, y1 = -Infinity, x0 = Infinity, x1 = -Infinity;
        for (const o of [nd, ...next]) { const r = nodeRectAt(o, cam); x0 = Math.min(x0, r.x0); x1 = Math.max(x1, r.x1); y0 = Math.min(y0, r.y0); y1 = Math.max(y1, r.y1); }
        return x1 - x0 <= area.w - 72 && y1 - y0 <= area.h - 72;
      })();
      canvas.ensureVisible(fits ? all : [key, next[0].key], area);
    }
  }

  function setHighlight(name) {
    if (!L) return;
    // The action of the step the user is on is the resting value of the bus highlight; drawing it would
    // put heavy strokes on the canvas at rest. Only a highlight that differs from it is shown.
    const rest = ctx.seq && ctx.seq.steps[ctx.seqActive()] ? ctx.seq.steps[ctx.seqActive()].action : null;
    const next = name !== null && name !== undefined && name !== rest ? name : null;
    if (next === hlName) return;
    hlName = next;
    renderer.setState({ highlightAction: hlName });
    placeSoon();
  }

  function setWalk() {
    if (!L) return;
    const ex = ctx.explore;
    const walk = ex ? ex.path.slice(0, ex.cursor + 1).map((p) => String(p.state)) : [];
    for (const key of walk) if (!L.nodeAt.has(key) && (mode === "focus" || mode === "corridor")) reveal(key);
    renderer.setState({ walk });
    syncChrome();
    syncInspector();
    afterOverlayChange();
  }

  function syncAll(source) {
    if (!L) return;
    setSelection(source);
    setHighlight(bus.get().highlightedAction);
    const ex = ctx.explore;
    renderer.setState({ walk: ex ? ex.path.slice(0, ex.cursor + 1).map((p) => String(p.state)) : [] });
  }

  // ---------------------------------------------------------------- corridor / focus growth, whole graph

  function applyExpanded(next) {
    if (!next.added || (!next.added.nodes.length && !next.added.edges.length)) return false;
    L = next;
    index();
    renderer.addExpanded(L);
    return true;
  }
  /** Draws the next batch of successors of a frontier node, in place (plan §4.8). */
  function expandNode(key) {
    const nd = node(key);
    if (!nd || !(nd.frontier > 0) || nd.state === null || nd.state === undefined) return false;
    const grew = applyExpanded(expandLayout(L, A, nd.state, { measure: measureText }));
    if (grew) { renderer.setState({ nextKeys: nextKeysOf(selKey) }); syncChrome(); syncInspector(); afterOverlayChange(); placeNow(); }
    return grew;
  }
  /** Brings a state that is not drawn onto the canvas: its BFS-parent chain from the first drawn ancestor. */
  function reveal(key) {
    const g = ctx.d.g, id = Number(key);
    if (!g || !Number.isInteger(id) || id < 0 || id >= ctx.d.n) return false;
    if (typeof layoutApi.revealState === "function") {
      // layout.js offers the chain insertion directly (one state per ancestor, nothing else added).
      for (let v = id; !L.nodeAt.has(String(v)); v = g.parent[v]) if (g.parent[v] < 0) return false;
      const grew = applyExpanded(layoutApi.revealState(L, A, id, { measure: measureText }));
      if (grew) syncChrome();
      return L.nodeAt.has(key);
    }
    const chain = [];
    for (let v = id, guardN = 0; !L.nodeAt.has(String(v)); v = g.parent[v]) {
      if (v < 0 || guardN++ > ctx.d.n) return false;
      chain.push(v);
      if (g.parent[v] < 0) return false;
    }
    for (let i = chain.length - 1; i >= 0; i--) {
      const want = String(chain[i]), from = g.parent[chain[i]];
      for (let round = 0; !L.nodeAt.has(want); round++) {
        if (round > 4096) throw new Error(`graph view: state ${want} did not appear while expanding its parent`);
        if (!applyExpanded(expandLayout(L, A, from, { measure: measureText }))) return false;
      }
    }
    syncChrome();
    return true;
  }

  function toggleWhole() {
    const cam = canvas.camera();
    if (!whole) {
      saved = { L, cam, pinned, moved: canvas.userMoved() };
      whole = true;
      mode = "graph";
      if (!wholeL) wholeL = runLayout(buildView(A, pickView(A, { whole: true })), { measure: measureText, pointerCoarse: coarse.matches });
      setLayout(wholeL);
      rule = 0;
      canvas.set(frameFit(L, vp));
    } else {
      whole = false;
      mode = pickMode();
      setLayout(saved.L);
      pinned = saved.pinned;
      canvas.set(saved.cam);
      saved = null;
    }
    pane.setAttribute("data-mode", mode);
    selKey = null;
    syncChrome();
    syncAll("init");
    placeNow();
  }

  // ---------------------------------------------------------------- pointer and keyboard

  function activate(key) {
    const nd = node(key);
    if (!nd) return;
    userPicked = true;
    if (nd.steps.length && ctx.seq && !ctx.explore) {
      const cur = ctx.seqActive() + 1;
      const next = nd.steps.find((x) => x > cur);
      ctx.goStep((next === undefined ? nd.steps[0] : next) - 1, "graph");
    } else if (nd.state === null || nd.state === undefined) return;
    else if (ctx.explorable) ctx.walkTo(nd.state, null, "graph");
    else bus.selectState(nd.state, "graph");
    if (selKey !== key) setSelection("graph");
    else syncInspector();
    // Expanding adds next states after the selection ran its check; check again once they exist.
    if (nd.frontier > 0 && expandNode(key) && ctx.explore) keepWalkInView(key);
  }

  const keyOf = (target) => { const g = target && target.closest ? target.closest(".viz-node") : null; return g ? g.getAttribute("data-node-id") : null; };

  function onClick(e) { const key = keyOf(e.target); if (key !== null) activate(key); }
  function onOver(e) {
    if (e.pointerType !== "mouse") return;
    const key = keyOf(e.target);
    if (key === null || key === hoverKey) return;
    hoverKey = key;
    renderer.setState({ hoverKey });
  }
  function onOut(e) {
    if (hoverKey === null || keyOf(e.relatedTarget) === hoverKey) return;
    hoverKey = null;
    renderer.setState({ hoverKey });
  }
  function onFocusIn(e) {
    const key = keyOf(e.target);
    if (key === focusKey) return;
    focusKey = key;
    renderer.setState({ focusKey });
    if (key !== null && svgEl.matches(":has(:focus-visible)")) canvas.ensureVisible([key]);
    placeSoon();
  }
  function onFocusOut(e) {
    if (e.relatedTarget && svgEl.contains(e.relatedTarget)) return;
    if (focusKey === null) return;
    focusKey = null;
    renderer.setState({ focusKey });
    placeSoon();
  }

  /** The node an arrow key leads to: along transitions (hidden ones too), or to the next mark in the layer. */
  function neighbour(key, dir) {
    const nd = node(key);
    if (!nd) return null;
    if (dir === "up" || dir === "down") {
      const list = layers.get(nd.rank) || [];
      const to = list[list.indexOf(nd) + (dir === "down" ? 1 : -1)];
      return to ? to.key : null;
    }
    const right = dir === "right";
    const cands = [];
    for (const e of (right ? outIdx : inIdx).get(key) || []) cands.push([e, right ? e.to : e.from]);
    for (const e of renderer.revealed()) {
      if (e.from === e.to) continue;
      if (right && e.from === key) cands.push([e, e.to]);
      if (!right && e.to === key) cands.push([e, e.from]);
    }
    let best = null, bestScore = Infinity;
    for (const [e, other] of cands) {
      const o = node(other);
      if (!o) continue;
      const forward = right ? o.rank > nd.rank : o.rank < nd.rank;
      const score = (e.onPath && !e.lasso ? 0 : 1e6) + (forward ? 0 : 1e5) + Math.abs(o.y - nd.y) + L.nodeAt.get(other) * 1e-6;
      if (score < bestScore) { bestScore = score; best = other; }
    }
    return best;
  }
  function focusNode(key) {
    const el = key === null ? null : renderer.nodeEl(key);
    if (el) el.focus({ preventScroll: true });
  }

  function onKey(e) {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const key = e.key, onNode = keyOf(e.target);
    let used = true;
    if (key === "+" || key === "=") canvas.zoomBy(ZOOM_STEP);
    else if (key === "-" || key === "_") canvas.zoomBy(1 / ZOOM_STEP);
    else if (key === "0") { pinned = true; canvas.fit(); }
    else if (key === "?") overlays.toggleKey();
    else if (onNode !== null) {
      const dir = { ArrowRight: "right", ArrowLeft: "left", ArrowUp: "up", ArrowDown: "down" }[key];
      if (dir) focusNode(neighbour(onNode, dir));
      else if (key === "Enter" || key === " ") activate(onNode);
      else if (key === "Escape") { if (!overlays.closeTransient()) svgEl.focus({ preventScroll: true }); }
      else used = false;
    } else if (key === "ArrowRight") canvas.panBy(-PAN_STEP, 0);
    else if (key === "ArrowLeft") canvas.panBy(PAN_STEP, 0);
    else if (key === "ArrowUp") canvas.panBy(0, PAN_STEP);
    else if (key === "ArrowDown") canvas.panBy(0, -PAN_STEP);
    else if (key === "Enter") focusNode(selKey !== null ? selKey : (L.nodes.length ? L.nodes[0].key : null));
    else if (key === "Escape") used = overlays.closeTransient();
    else used = false;
    if (used) { e.preventDefault(); e.stopPropagation(); }
  }
  /** "?" opens the key from anywhere in the pane that is not a text field. */
  function onPaneKey(e) {
    if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.key !== "?" || svgEl.contains(e.target)) return;
    overlays.toggleKey();
    e.preventDefault(); e.stopPropagation();
  }

  // ---------------------------------------------------------------- QA hook (plan §2.8)

  const need = (what) => { if (!canvas || !L) throw new Error(`__tigerGraph.${what}: no graph is drawn (mode "${mode}")`); };
  window.__tigerGraph = {
    camera() { need("camera"); return canvas.camera(); },
    /** Instant; label placement runs before this returns. */
    setCamera(c) {
      need("setCamera");
      pinned = true;
      canvas.set({ x: c.x, y: c.y, k: c.k });
      overlays.invalidate();
      dodge();
      placeNow();
    },
    mode: () => mode,
    tier: () => tier,
    stats() { need("stats"); return L.stats; },
    frameRule: () => rule,
    nodeRect(id) { need("nodeRect"); const nd = node(String(id)); return nd ? nodeRectAt(nd, canvas.camera()) : null; },
    /** Draws every transition of the drawn states. For the perf gate only. */
    revealAll(on) { need("revealAll"); renderer.setRevealAll(!!on); },
  };

  return {
    render, setSelection, setHighlight, setWalk,
    resetWhole() { whole = false; },
    teardown,
    destroy() { teardown(); mount.replaceChildren(); },
  };
}
