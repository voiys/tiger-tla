// Floating chrome of the graph canvas (WP-B). NEON §3.7, §3.10, §3.12.
//
//   div.viz-readout   top-left: symmetry collapse, depth wave of a large graph, one-line cue
//   div.viz-inspector bottom-left: one-line pill, or the open state panel (docks away from the selected node)
//   div.viz-controls  bottom-right: walk buttons, whole-graph toggle, zoom, fit, key
//   div.viz-key       the graph key, only while open
//
// The svg sits between the readout and the inspector in the pane, so Tab runs readout, node, inspector,
// controls. Nothing here reads layout while a step is applied: the dock is computed from the viewport size.

import { h, svg, icon, fmt, plural } from "./dom.js";
import { depthWave } from "./outcomes.js";

const EDGE = 12;             // inset of every overlay from the pane edge
const DODGE = 16;            // the open panel keeps this far from the selected node
const SHEET_BELOW = 640;     // pane narrower than this: the open inspector is a bottom sheet

const KEY_WORDS = {
  init: "Initial state", path: "Counterexample step", deadlock: "Deadlock (no next state)", sink: "No next state",
  loop: "Repeats forever", walk: "Your walk", frontier: "More next states, not drawn yet",
};
function keyGlyph(name) {
  const c = (cls, cx, r) => svg("circle", { class: cls, cx, cy: 10, r });
  const kids = {
    init: () => [c("viz-kg-ring", 12, 8.5), c("viz-kg-node", 12, 5)],
    path: () => [c("viz-kg-path", 12, 8), svg("text", { class: "viz-kg-num", x: 12, y: 13.4, "text-anchor": "middle" }, "2")],
    deadlock: () => [c("viz-kg-path", 10, 7.5), svg("rect", { class: "viz-kg-bar is-accent", x: 20, y: 2, width: 3, height: 16, rx: 1 })],
    sink: () => [c("viz-kg-node", 10, 5.5), svg("rect", { class: "viz-kg-bar", x: 18.5, y: 2, width: 3, height: 16, rx: 1 })],
    loop: () => [svg("path", { class: "viz-kg-loop", d: "M20 5c0 12-16 12-16 2m-3 3 3-3.5 3 3.5" })],
    walk: () => [c("viz-kg-walk", 12, 7.5), svg("text", { class: "viz-kg-num", x: 12, y: 13.4, "text-anchor": "middle" }, "2")],
    frontier: () => [c("viz-kg-node", 9, 5.5), svg("path", { class: "viz-kg-tick", d: "M14.5 6.8l8-5.6" })],
  }[name];
  if (!kids) throw new Error(`graph key: unknown item "${name}"`);
  return svg("svg", { class: "viz-kg", viewBox: "0 0 24 20", width: 24, height: 20, "aria-hidden": "true", focusable: "false" }, kids());
}

const touchNarrow = () => window.matchMedia("(pointer: coarse) and (max-width: 899.98px)").matches;

export function createOverlays({ pane, bus, ctx, actions }) {
  void bus;
  let keyItems = [], keyEl = null, readoutEl = null, wave = null, readoutKind = null;
  let info = null, state = "pill", dock = "bl", bodyKey = null, bodyRaf = 0, dead = false;
  let rectCache = null;

  // ---- controls

  const btn = (action, label, kids, extra = {}) => h("button", {
    type: "button", class: "viz-btn" + (extra.icon ? " viz-btn-icon" : ""), "data-action": action,
    "aria-label": extra.aria || null, title: extra.aria && extra.icon ? extra.aria : null,
  }, kids);
  const backBtn = btn("explore-back", "Back", ["Back"]);
  const restartBtn = btn("explore-restart", "Restart", ["Restart"]);
  const wholeBtn = btn("toggle-whole", "Whole graph", ["Whole graph"]);
  const keyBtn = btn("key", "Graph key", ["?"], { aria: "Graph key", icon: true });
  keyBtn.setAttribute("aria-expanded", "false");
  const modeGroup = h("div", { class: "viz-controls-mode" }, backBtn, restartBtn, wholeBtn);
  const controls = h("div", { class: "viz-controls", role: "group", "aria-label": "Graph view" },
    modeGroup,
    h("div", { class: "viz-controls-zoom" },
      btn("zoom-out", "Zoom out", [icon("minus")], { aria: "Zoom out", icon: true }),
      btn("zoom-in", "Zoom in", [icon("plus")], { aria: "Zoom in", icon: true }),
      btn("fit", "Fit", ["Fit"], { aria: "Fit graph" }),
      keyBtn));
  backBtn.hidden = restartBtn.hidden = wholeBtn.hidden = modeGroup.hidden = true;

  function setControls({ whole = null, walking = false, canBack = false }) {
    wholeBtn.hidden = whole === null;
    if (whole !== null) wholeBtn.setAttribute("aria-pressed", String(!!whole));
    backBtn.hidden = restartBtn.hidden = !walking;
    backBtn.setAttribute("aria-disabled", String(!canBack));
    modeGroup.hidden = whole === null && !walking;
    rectCache = null;
  }

  // ---- inspector

  const headStrong = document.createTextNode(""), headRest = document.createTextNode("");
  const head = h("p", { class: "viz-insp-head viz-num" }, h("strong", null, headStrong), h("span", null, headRest));
  const openBtn = h("button", { type: "button", class: "viz-insp-btn", "data-action": "inspect" }, "Inspect");
  const closeBtn = h("button", { type: "button", class: "viz-insp-btn viz-insp-x", "data-action": "inspect-close", "aria-label": "Close state details", title: "Close state details" }, icon("close"));
  const body = h("div", { class: "viz-insp-body", tabindex: 0, role: "group", "aria-label": "All values of this state" });
  const inspector = h("div", { class: "viz-inspector", "data-state": "pill", "data-dock": "bl", role: "region", "aria-label": "Selected state" },
    h("div", { class: "viz-insp-bar" }, head, openBtn, closeBtn), body);
  closeBtn.hidden = true; body.hidden = true; inspector.hidden = true;

  function fillBody() {
    bodyRaf = 0;
    if (dead || !info || state !== "open") return;
    const t0 = performance.now();
    const b = info.body();
    const rows = b.vals && b.vals.length
      ? b.vals.map((v) => h("div", { class: "viz-kv" + (v.changed ? " is-changed" : "") }, h("span", { class: "viz-k" }, v.k), h("span", { class: "viz-eq" }, " = "), h("span", { class: "viz-v" }, v.v)))
      : [h("p", { class: "viz-sub" }, "This state's values are not part of the result.")];
    const notes = (b.notes || []).map((n) => h("p", { class: "viz-insp-note viz-num" }, n.text, n.mono ? [" ", h("span", { class: "viz-insp-acts" + (n.accent ? " is-accent" : "") }, n.mono)] : null));
    const expand = b.expand ? h("p", { class: "viz-insp-note viz-num" }, `${plural(b.expand.count, "more next state", "more next states")} `,
      h("button", { type: "button", class: "viz-btn", "data-action": "expand" }, "Expand")) : null;
    const keep = bodyKey === info.key ? body.scrollTop : 0;
    body.replaceChildren(h("div", { class: "viz-insp-vals" }, rows));
    if (notes.length || expand) body.appendChild(h("div", { class: "viz-insp-notes" }, notes, expand));
    body.scrollTop = keep;
    bodyKey = info.key;
    ctx.addStepMs(performance.now() - t0);
  }
  function applyState(next) {
    if (state === next) return;
    state = next;
    inspector.setAttribute("data-state", state);
    const open = state === "open";
    openBtn.hidden = open; closeBtn.hidden = !open; body.hidden = !open;
    if (!open) { dock = "bl"; inspector.setAttribute("data-dock", dock); body.replaceChildren(); bodyKey = null; pane.classList.remove("is-sheet-open"); }
    rectCache = null;
  }
  /** info = { key, strong, rest, open, body() } or null. Text fields are written at once; the open panel's
   *  variable list is filled on the next frame (plan §4.11). */
  function setInspector(next) {
    info = next;
    if (!info) { inspector.hidden = true; rectCache = null; pane.classList.remove("is-sheet-open"); return; }
    if (inspector.hidden) { inspector.hidden = false; rectCache = null; }
    inspector.classList.toggle("is-walk", !!ctx.explore);
    if (headStrong.nodeValue !== info.strong) headStrong.nodeValue = info.strong;
    if (headRest.nodeValue !== info.rest) headRest.nodeValue = info.rest;
    applyState(info.open ? "open" : "pill");
    if (state === "open" && !bodyRaf) bodyRaf = requestAnimationFrame(fillBody);
  }

  const hit = (a, b, pad) => a.x0 - pad < b.x1 && a.x1 + pad > b.x0 && a.y0 - pad < b.y1 && a.y1 + pad > b.y0;
  /** Largest rect the open panel can take at a dock, from the viewport alone (matches the CSS sizes). */
  function panelRect(at, vp) {
    const w = Math.min(260, 0.38 * vp.w), ph = Math.min(220, 0.48 * vp.h);
    const x0 = at === "tr" ? vp.w - EDGE - w : EDGE, y0 = at === "bl" ? vp.h - EDGE - ph : EDGE;
    return { x0, y0, x1: x0 + w, y1: y0 + ph };
  }
  const area = (a, b) => Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0)) * Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));
  /** Docks the open panel away from the selected node (bottom-left, else top-left, else top-right), and
   *  among the docks that clear it, the one that covers the least of `avoid` (counterexample, walk). */
  function dodge(nodeRect, vp, avoid = []) {
    if (state !== "open" || !vp || !vp.w) return dock;
    let next = "bl";
    if (vp.w < SHEET_BELOW) next = "sheet";
    else if (nodeRect) {
      const order = readoutEl ? ["bl", "tr", "tl"] : ["bl", "tl", "tr"];
      let best = Infinity;
      for (const at of order) {
        const r = panelRect(at, vp);
        const cost = (hit(r, nodeRect, DODGE) ? 1e12 : 0) + avoid.reduce((sum, q) => sum + area(r, q), 0);
        if (cost < best) { best = cost; next = at; }
      }
    }
    if (next !== dock) { dock = next; inspector.setAttribute("data-dock", dock); rectCache = null; }
    pane.classList.toggle("is-sheet-open", state === "open" && dock === "sheet");
    return dock;
  }

  // ---- graph key

  function closeKey() {
    if (!keyEl) return false;
    keyEl.remove(); keyEl = null;
    keyBtn.setAttribute("aria-expanded", "false");
    document.removeEventListener("pointerdown", onOutside, true);
    rectCache = null;
    return true;
  }
  function onOutside(e) { if (keyEl && !keyEl.contains(e.target) && !keyBtn.contains(e.target)) closeKey(); }
  function openKey() {
    if (keyEl) return;
    keyEl = h("div", { class: "viz-key", role: "dialog", "aria-label": "Graph key" },
      h("p", { class: "viz-key-title" }, "Graph key"),
      h("ul", { class: "viz-key-list" }, keyItems.map((it) => h("li", null, keyGlyph(it), KEY_WORDS[it]))),
      // Below 900 px one finger scrolls the page, so on touch screens the graph moves with two.
      touchNarrow() ? h("p", { class: "viz-key-note" }, "Two fingers move and zoom the graph.") : null);
    pane.appendChild(keyEl);
    keyBtn.setAttribute("aria-expanded", "true");
    document.addEventListener("pointerdown", onOutside, true);
    rectCache = null;
  }
  function toggleKey() { if (keyEl) closeKey(); else openKey(); }
  function setKey(items) {
    keyItems = items.slice();
    if (keyEl) { closeKey(); openKey(); }
  }

  // ---- top-left readout

  function symmetryReadout(sym) {
    const canon = sym.canonical_distinct, raw = sym.raw_distinct;
    if (raw === null || raw === undefined || canon === null || canon === undefined) return null;
    const ratio = canon > 0 ? Math.round(raw / canon) : 0;
    return h("p", { class: "viz-sym viz-num" },
      h("span", null, `${plural(raw, "state", "states")} → ${plural(canon, "symmetry class", "symmetry classes")}${ratio > 1 ? ` (${fmt(ratio)}×)` : ""}`));
  }
  /** spec = { symmetry?, wave?: { counts, mark, onPick }, cue?: string } or null. */
  function setReadout(spec) {
    if (readoutEl) { readoutEl.remove(); readoutEl = null; wave = null; readoutKind = null; }
    rectCache = null;
    if (!spec) return;
    const parts = [];
    const sym = spec.symmetry ? symmetryReadout(spec.symmetry) : null;
    if (sym) { parts.push(sym); readoutKind = "symmetry"; }
    if (spec.wave) {
      wave = depthWave(spec.wave.counts, { compact: true, onPick: spec.wave.onPick, mark: spec.wave.mark || null });
      parts.push(wave.el);
      readoutKind = readoutKind || "wave";
    }
    if (spec.cue) { parts.push(h("p", { class: "viz-cue" }, spec.cue)); readoutKind = readoutKind || "cue"; }
    if (!parts.length) return;
    readoutEl = h("div", { class: "viz-readout", "data-kind": readoutKind }, parts);
    pane.prepend(readoutEl);
  }
  function setDepth(depth) { if (wave) wave.setCurrent(depth); }

  // ---- events

  function onClick(e) {
    const b = e.target.closest("[data-action]");
    if (!b || b.getAttribute("aria-disabled") === "true") return;
    const a = b.getAttribute("data-action");
    if (a === "zoom-in") actions.zoomIn();
    else if (a === "zoom-out") actions.zoomOut();
    else if (a === "fit") actions.fit();
    else if (a === "key") toggleKey();
    else if (a === "toggle-whole") actions.toggleWhole();
    else if (a === "explore-back") actions.back();
    else if (a === "explore-restart") actions.restart();
    else if (a === "inspect") { actions.inspect(true); closeBtn.focus({ preventScroll: true }); }
    else if (a === "inspect-close") { actions.inspect(false); openBtn.focus({ preventScroll: true }); }
    else if (a === "expand") actions.expand();
  }
  function onKey(e) {
    if (e.key !== "Escape") return;
    if (closeKey()) { e.preventDefault(); e.stopPropagation(); keyBtn.focus({ preventScroll: true }); return; }
    if (state === "open" && inspector.contains(e.target)) { e.preventDefault(); e.stopPropagation(); actions.inspect(false); openBtn.focus({ preventScroll: true }); }
  }
  controls.addEventListener("click", onClick);
  inspector.addEventListener("click", onClick);
  controls.addEventListener("keydown", onKey);
  inspector.addEventListener("keydown", onKey);

  pane.append(inspector, controls);

  /** Overlay boxes in px relative to the pane (= the svg). Reads layout; cached until an overlay changes. */
  function rects() {
    if (rectCache) return rectCache;
    const out = [];
    for (const el of [readoutEl, inspector, controls, keyEl]) {
      if (!el || el.hidden || !el.offsetWidth) continue;
      out.push({ x0: el.offsetLeft, y0: el.offsetTop, x1: el.offsetLeft + el.offsetWidth, y1: el.offsetTop + el.offsetHeight });
    }
    rectCache = out;
    return out;
  }

  return {
    setControls, setInspector, dodge, setReadout, setDepth, setKey, rects,
    invalidate() { rectCache = null; },
    inspectorState: () => state,
    inspectorDock: () => dock,
    toggleKey,
    closeTransient: closeKey,
    destroy() {
      dead = true;
      if (bodyRaf) cancelAnimationFrame(bodyRaf);
      closeKey();
      inspector.remove(); controls.remove();
      if (readoutEl) readoutEl.remove();
    },
  };
}
