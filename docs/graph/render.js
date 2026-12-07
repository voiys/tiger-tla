// SVG for the state graph (WP-B): nodes, edges, arrowheads, labels. Plan §2.7, §2.8; NEON §3.3, §3.4, §3.6.
// The layout result (graph/layout.js) is the complete geometry; this file only turns it into DOM and
// moves classes. Nothing here changes a node's x, y.

import { svg as s } from "./dom.js";
import { routeEdges } from "./layout.js";

const LINE = 14;                 // caption line pitch, px on screen
const HIT_R = 15, HIT_R_COARSE = 22;
const R_WALK = 10;
const ROUTE_CACHE = 240;
const HL_REVEAL_CAP = 80;        // hidden edges revealed for one highlighted action

const r2 = (n) => Math.round(n * 100) / 100;

/** head = { x, y, angle (degrees), len, wid } from graph/layout.js; the tip is at (x, y). */
function arrowD(head) {
  const a = head.angle * Math.PI / 180, c = Math.cos(a), sn = Math.sin(a);
  const bx = head.x - c * head.len, by = head.y - sn * head.len;       // base centre
  const px = -sn * head.wid / 2, py = c * head.wid / 2;
  const nx = bx + c * head.len * 0.26, ny = by + sn * head.len * 0.26; // notch: a dart, not a triangle
  return `M${r2(head.x)} ${r2(head.y)}L${r2(bx + px)} ${r2(by + py)}L${r2(nx)} ${r2(ny)}L${r2(bx - px)} ${r2(by - py)}Z`;
}

export function createRenderer({ svg, world, labels, measure }) {
  void measure;
  const gEdges = s("g", { class: "viz-edges" }), gNodes = s("g", { class: "viz-nodes" });
  world.replaceChildren(gEdges, gNodes);
  labels.replaceChildren();

  let L = null, A = null, pairById = new Map();
  let nodeEls = new Map(), edgeEls = new Map();        // key -> g ; id -> { path, arrow, edge }
  let labelEls = new Map();                            // id -> { el, sig, wx, wy, lines }
  let labelK = 1;
  let st = { selectedKey: null, focusKey: null, hoverKey: null, highlightAction: null, walk: [], nextKeys: new Set() };
  let tabKey = null, walkKeys = [], nextMarked = [], outMarked = [], hlMarked = [], walkEdgeMarked = [];
  let revealSig = "", revealEls = [], revealEdges = [], revealAll = false;
  const routeCache = new Map();
  const coarse = window.matchMedia("(pointer: coarse)").matches;

  // ---- nodes

  function describe(nd) {
    const total = A.path ? A.path.states.length : 0;
    const vals = nd.state !== null && nd.state !== undefined ? A.valuesOf(nd.state)
      : (A.model.trace && nd.steps.length ? A.model.trace.steps[nd.steps[0] - 1].values : null);
    const depth = nd.state !== null && nd.state !== undefined ? `depth ${nd.rank + 1}` : null;
    let label;
    // The name carries the numeral exactly as drawn ("2,5"), so speech input can address the node by what is seen.
    if (nd.steps.length) label = `${nd.steps.length > 1 ? "Steps" : "Step"} ${nd.steps.join(",")} of ${total}`;
    else if (nd.init) label = "Initial state";
    else if (nd.caption && nd.caption.one && nd.caption.one.length) label = `State at ${depth}: ${nd.caption.one[0]}`;
    else label = `State at ${depth || "this step"}`;
    const bits = [];
    if (nd.steps.length && depth) bits.push(depth);
    if (nd.init && nd.steps.length) bits.push("initial state");
    if (nd.deadlock) bits.push("deadlock, no action is enabled");
    else if (nd.stopBar) bits.push("no next state");
    if (vals && !L.view.dots) {
      const names = A.model.vars && A.model.vars.length ? A.model.vars : Object.keys(vals);
      bits.push(names.filter((v) => v in vals).map((v) => `${v} = ${String(vals[v]).replace(/\s+/g, " ")}`).join(", "));
    }
    const hc = nd.hiddenCounts || {};
    if (hc.back) bits.push(`${hc.back} ${hc.back === 1 ? "transition returns" : "transitions return"} to earlier states`);
    if (hc.same) bits.push(`${hc.same} ${hc.same === 1 ? "transition goes" : "transitions go"} to a state at the same depth`);
    if (hc.self) bits.push(`${hc.self} ${hc.self === 1 ? "transition stays" : "transitions stay"} in this state`);
    if (hc.cross) bits.push(`${hc.cross} more ${hc.cross === 1 ? "transition" : "transitions"} to the next depth`);
    if (nd.frontier) bits.push(`${nd.frontier} next ${nd.frontier === 1 ? "state is" : "states are"} not drawn yet`);
    return { label, description: bits.join(". ") };
  }

  function ring(nd, cls, grow) {
    if (nd.shape === "capsule") {
      return s("rect", { class: cls, x: r2(nd.x - nd.w / 2 - grow), y: r2(nd.y - nd.h / 2 - grow), width: r2(nd.w + 2 * grow), height: r2(nd.h + 2 * grow), rx: r2(nd.h / 2 + grow) });
    }
    return s("circle", { class: cls, cx: nd.x, cy: nd.y, r: nd.r + grow });
  }

  function tickD(nd) {
    // 12 px open ray leaving the mark at 35 degrees above the x axis: more states follow, not drawn yet.
    const a = -35 * Math.PI / 180, r0 = (nd.shape === "capsule" ? nd.w / 2 : nd.r) + 3;
    const x0 = nd.x + Math.cos(a) * r0, y0 = nd.y + Math.sin(a) * r0;
    return `M${r2(x0)} ${r2(y0)}l${r2(Math.cos(a) * 12)} ${r2(Math.sin(a) * 12)}`;
  }

  function buildNode(nd, fresh) {
    const d = describe(nd);
    const g = s("g", {
      class: "viz-node" + (nd.onPath ? " is-path" : "") + (nd.frontier > 0 ? " is-frontier" : "") + (fresh ? " is-new" : ""),
      "data-node-id": nd.key, "data-kind": nd.kind, "data-step": nd.steps.length ? nd.steps[0] : null,
      role: "button", tabindex: -1, "aria-label": d.label, "aria-description": d.description || null,
    });
    // The focus ring is the first child: it is the shape whose stroke changes on :focus-visible.
    g.appendChild(ring(nd, "viz-ring-focus", nd.init ? 10.5 : 7.5));
    g.appendChild(ring(nd, "viz-ring-sel", nd.init ? 8 : 4.5));
    if (nd.init) g.appendChild(ring(nd, "viz-ring-init", 4));
    g.appendChild(ring(nd, "viz-mark", 0));
    const hw = nd.shape === "capsule" ? nd.w / 2 : nd.r;
    if (nd.stopBar) g.appendChild(s("rect", { class: "viz-bar" + (nd.stopBar === "accent" ? " is-accent" : ""), x: r2(nd.x + hw + (nd.init ? 4 : 0) + 4.5), y: nd.y - 9, width: 3, height: 18, rx: 1 }));
    if (nd.frontier > 0) g.appendChild(s("path", { class: "viz-tick", d: tickD(nd) }));
    if (nd.numeral) g.appendChild(s("text", { class: "viz-numeral" + (nd.shape === "capsule" ? " is-cap" : ""), x: nd.x, y: r2(nd.y + 3.7) }, nd.numeral));
    else if (!L.view.dots) g.appendChild(s("text", { class: "viz-numeral viz-walknum", x: nd.x, y: r2(nd.y + 3.6) }));
    const hitR = nd.hitR > 0 ? nd.hitR : Math.min(coarse ? HIT_R_COARSE : HIT_R, (L.rowStep - 2) / 2);
    g.appendChild(s("circle", { class: "viz-hit", cx: nd.x, cy: nd.y, r: Math.max(hitR, hw) }));
    return g;
  }

  // ---- edges

  function buildEdge(e, extra) {
    const cls = (e.onPath ? " is-path" : "") + (e.lasso ? " is-lasso" : "") + (extra || "");
    const path = s("path", { class: "viz-edge" + cls, d: e.d, "data-edge-id": e.id, "data-from": e.from, "data-to": e.to, "data-cls": e.cls });
    const arrow = e.head ? s("path", { class: "viz-arrow" + cls, d: arrowD(e.head), "data-arrow-for": e.id }) : null;
    return { path, arrow, edge: e };
  }
  function mountEdge(rec) { gEdges.appendChild(rec.path); if (rec.arrow) gEdges.appendChild(rec.arrow); }
  function setEdgeClass(rec, cls, on) { rec.path.classList.toggle(cls, on); if (rec.arrow) rec.arrow.classList.toggle(cls, on); }

  function setLayout(layout, analysis) {
    L = layout; A = analysis;
    pairById = new Map();
    for (const p of A.pairs) pairById.set(p.id, p);
    routeCache.clear();
    nodeEls = new Map(); edgeEls = new Map();
    const fe = document.createDocumentFragment(), fn = document.createDocumentFragment();
    const ordered = L.edges.slice().sort((a, b) => (a.onPath ? 1 : 0) - (b.onPath ? 1 : 0));
    for (const e of ordered) { const rec = buildEdge(e, ""); edgeEls.set(e.id, rec); fe.appendChild(rec.path); if (rec.arrow) fe.appendChild(rec.arrow); }
    for (const nd of L.nodes) { const g = buildNode(nd, false); nodeEls.set(nd.key, g); fn.appendChild(g); }
    gEdges.replaceChildren(fe); gNodes.replaceChildren(fn);
    svg.classList.toggle("is-dots", !!L.view.dots);
    for (const rec of labelEls.values()) rec.el.remove();
    labelEls = new Map();
    tabKey = null; walkKeys = []; nextMarked = []; outMarked = []; hlMarked = []; walkEdgeMarked = [];
    revealSig = ""; revealEls = []; revealEdges = [];
    const keep = st;
    st = { selectedKey: null, focusKey: null, hoverKey: null, highlightAction: null, walk: [], nextKeys: new Set() };
    setState(keep);
  }

  /** Appends layout.added (plan §4.8); existing elements are not touched, apart from a frontier tick that is used up. */
  function addExpanded(layout) {
    const before = L;
    L = layout;
    routeCache.clear();
    if (!L.added) throw new Error("addExpanded: the layout has no `added` list");
    for (const id of L.added.edges) {
      const e = L.edges[L.edgeAt.get(id)];
      if (!e) throw new Error(`addExpanded: edge ${id} is not in the layout`);
      const rec = buildEdge(e, " is-new"); edgeEls.set(id, rec);
      mountEdge(rec);
    }
    for (const key of L.added.nodes) {
      const nd = L.nodes[L.nodeAt.get(key)];
      if (!nd) throw new Error(`addExpanded: node ${key} is not in the layout`);
      const g = buildNode(nd, true); nodeEls.set(key, g); gNodes.appendChild(g);
    }
    for (const old of before.nodes) {
      const nd = L.nodes[L.nodeAt.get(old.key)];
      if (!nd || nd.frontier === old.frontier) continue;
      const g = nodeEls.get(old.key), tick = g.querySelector(".viz-tick");
      if (nd.frontier > 0 && !tick) g.insertBefore(s("path", { class: "viz-tick", d: tickD(nd) }), g.querySelector(".viz-hit"));
      if (nd.frontier === 0 && tick) tick.remove();
      g.classList.toggle("is-frontier", nd.frontier > 0);
      const d = describe(nd);
      if (d.description) g.setAttribute("aria-description", d.description); else g.removeAttribute("aria-description");
    }
    revealSig = "\u0000";   // routes may differ now that more nodes are shown
    setState({});
  }

  function setTier(tier) { svg.setAttribute("data-tier", tier); }

  // ---- state: classes and revealed edges, no rebuild

  function routed(ids) {
    const sig = ids.join(" ");
    let out = routeCache.get(sig);
    if (out) return out;
    out = routeEdges(L, A, ids);
    if (routeCache.size >= ROUTE_CACHE) routeCache.delete(routeCache.keys().next().value);
    routeCache.set(sig, out);
    return out;
  }

  function wantedReveal() {
    const want = new Map();   // id -> class string
    const add = (id, cls) => { if (!edgeEls.has(id)) want.set(id, (want.get(id) || "") + cls); };
    if (revealAll) for (const ids of L.hidden.values()) for (const id of ids) add(id, "");
    // Selected: the folded transitions that leave it (where this state can go back to). Focused or hovered:
    // every folded transition at the node, so arrow keys can follow each one. Self-loops only on hover.
    const incident = (key, withSelf, outOnly) => {
      const ids = key === null ? null : L.hidden.get(key);
      if (!ids) return;
      for (const id of ids) {
        const p = pairById.get(id);
        if (!p) continue;
        if (p.cls === "self" ? !withSelf : outOnly && A.keyOf(p.u) !== key) continue;
        add(id, "");
      }
    };
    incident(st.selectedKey, false, true);
    incident(st.focusKey, false, false);
    incident(st.hoverKey, true, false);
    if (st.highlightAction !== null) {
      let n = 0;
      for (const id of L.byAction.get(st.highlightAction) || []) { if (edgeEls.has(id)) continue; if (n++ >= HL_REVEAL_CAP) break; add(id, " is-hl"); }
    }
    for (let i = 1; i < st.walk.length; i++) add(`${st.walk[i - 1]}-${st.walk[i]}`, " is-walk");
    return want;
  }

  function syncReveal() {
    const want = wantedReveal();
    const ids = [...want.keys()].filter((id) => pairById.has(id)).sort();
    const sig = ids.map((id) => id + want.get(id)).join(" ");
    if (sig === revealSig) return;
    revealSig = sig;
    for (const rec of revealEls) { rec.path.remove(); if (rec.arrow) rec.arrow.remove(); }
    revealEls = []; revealEdges = [];
    if (!ids.length) return;
    const edges = routed(ids);
    const frag = document.createDocumentFragment();
    for (const e of edges) {
      const rec = buildEdge(e, " is-revealed" + (want.get(e.id) || ""));
      revealEls.push(rec); revealEdges.push(e);
      frag.appendChild(rec.path); if (rec.arrow) frag.appendChild(rec.arrow);
    }
    gEdges.appendChild(frag);
  }

  function setState(next) {
    if (!L) { st = { ...st, ...next }; return; }
    const prev = st;
    st = { ...st, ...next };
    if (st.selectedKey !== prev.selectedKey || tabKey === null) {
      const was = prev.selectedKey !== null ? nodeEls.get(prev.selectedKey) : null;
      if (was) { was.classList.remove("is-selected"); was.removeAttribute("aria-current"); }
      const now = st.selectedKey !== null ? nodeEls.get(st.selectedKey) : null;
      if (now) { now.classList.add("is-selected"); now.setAttribute("aria-current", "true"); }
      const nextTab = now ? st.selectedKey : (L.nodes.length ? L.nodes[0].key : null);
      if (nextTab !== tabKey) {
        const t0 = tabKey !== null ? nodeEls.get(tabKey) : null;
        if (t0) t0.setAttribute("tabindex", "-1");
        const t1 = nextTab !== null ? nodeEls.get(nextTab) : null;
        if (t1) t1.setAttribute("tabindex", "0");
        tabKey = nextTab;
      }
    }
    if (st.nextKeys !== prev.nextKeys || st.selectedKey !== prev.selectedKey) {
      for (const g of nextMarked) g.classList.remove("is-next");
      nextMarked = [];
      for (const key of st.nextKeys) { const g = nodeEls.get(key); if (g) { g.classList.add("is-next"); nextMarked.push(g); } }
      for (const rec of outMarked) setEdgeClass(rec, "is-out", false);
      outMarked = [];
      if (st.nextKeys.size && st.selectedKey !== null) {
        for (const key of st.nextKeys) { const rec = edgeEls.get(`${st.selectedKey}-${key}`); if (rec) { setEdgeClass(rec, "is-out", true); outMarked.push(rec); } }
      }
    }
    if (st.walk !== prev.walk) {
      for (const key of walkKeys) {
        const g = nodeEls.get(key);
        if (!g) continue;
        g.classList.remove("is-walk");
        const nd = L.nodes[L.nodeAt.get(key)], mark = g.querySelector(".viz-mark"), num = g.querySelector(".viz-walknum");
        if (num) num.textContent = "";
        if (nd) g.setAttribute("aria-label", describe(nd).label);
        if (nd && nd.shape !== "capsule") mark.setAttribute("r", nd.r);
      }
      for (const rec of walkEdgeMarked) setEdgeClass(rec, "is-walk", false);
      walkEdgeMarked = [];
      walkKeys = [];
      const last = new Map();
      st.walk.forEach((key, i) => last.set(key, i + 1));
      for (const [key, step] of last) {
        const g = nodeEls.get(key);
        if (!g) continue;
        g.classList.add("is-walk"); walkKeys.push(key);
        const nd = L.nodes[L.nodeAt.get(key)], mark = g.querySelector(".viz-mark"), num = g.querySelector(".viz-walknum");
        if (nd.shape !== "capsule" && !nd.onPath) mark.setAttribute("r", R_WALK);
        if (num) num.textContent = String(step);
        // The walk reached this state along its own transition: its BFS caption may not say what changed.
        g.setAttribute("aria-label", `Walk step ${step}${nd.state !== null && nd.state !== undefined ? `, depth ${nd.rank + 1}` : ""}${nd.init ? ", initial state" : ""}`);
      }
      for (let i = 1; i < st.walk.length; i++) {
        const rec = edgeEls.get(`${st.walk[i - 1]}-${st.walk[i]}`);
        if (rec) { setEdgeClass(rec, "is-walk", true); walkEdgeMarked.push(rec); }
      }
    }
    if (st.highlightAction !== prev.highlightAction) {
      for (const rec of hlMarked) setEdgeClass(rec, "is-hl", false);
      hlMarked = [];
      if (st.highlightAction !== null) {
        for (const id of L.byAction.get(st.highlightAction) || []) { const rec = edgeEls.get(id); if (rec) { setEdgeClass(rec, "is-hl", true); hlMarked.push(rec); } }
      }
    }
    syncReveal();
  }

  // ---- labels

  function labelSig(p) { return `${p.kind}|${p.textAnchor}|${p.accent ? 1 : 0}${p.strong ? 1 : 0}|${p.lines.join("\n")}`; }
  function writeLabelPos(rec, k) {
    const x = r2(rec.wx * k), y = r2(rec.wy * k);
    rec.el.setAttribute("x", x); rec.el.setAttribute("y", y);
    for (const t of rec.tspans) t.setAttribute("x", x);
  }
  /** Diffs `placed` (graph/labels.js) against the label elements. k is the zoom the placement was made for. */
  function setLabels(placed, k = labelK) {
    labelK = k;
    const seen = new Set();
    for (const p of placed) {
      seen.add(p.id);
      const sig = labelSig(p);
      let rec = labelEls.get(p.id);
      if (!rec || rec.sig !== sig) {
        if (rec) rec.el.remove();
        const node = p.kind === "node";
        const el = s("text", {
          class: (node ? "viz-caption" : "viz-elabel") + (p.accent ? " is-accent" : "") + (p.strong ? " is-strong" : ""),
          [node ? "data-node-label" : "data-edge-label"]: p.key, "text-anchor": p.textAnchor,
        });
        const tspans = [];
        if (p.lines.length === 1) el.textContent = p.lines[0];
        else p.lines.forEach((ln, i) => { const t = s("tspan", { dy: i ? LINE : 0 }, ln); tspans.push(t); el.appendChild(t); });
        rec = { el, sig, tspans, wx: 0, wy: 0 };
        labelEls.set(p.id, rec);
        labels.appendChild(el);
      }
      // p.x, p.y: label-layer px (screen minus the camera translate); y is the first baseline.
      rec.wx = p.x / k; rec.wy = p.y / k;
      writeLabelPos(rec, k);
    }
    for (const [id, rec] of labelEls) if (!seen.has(id)) { rec.el.remove(); labelEls.delete(id); }
  }
  /** While the zoom changes between two placements: labels follow their anchors, text size stays. */
  function scaleLabels(k) {
    if (k === labelK) return;
    labelK = k;
    for (const rec of labelEls.values()) writeLabelPos(rec, k);
  }

  return {
    setLayout, addExpanded, setTier, setState, setLabels, scaleLabels,
    setRevealAll(on) { revealAll = !!on; if (L) syncReveal(); },
    revealed: () => revealEdges,
    nodeEl: (key) => nodeEls.get(key) || null,
    labelIds: () => new Set(labelEls.keys()),
    destroy() { gEdges.replaceChildren(); gNodes.replaceChildren(); labels.replaceChildren(); nodeEls = new Map(); edgeEls = new Map(); labelEls = new Map(); L = null; },
  };
}
