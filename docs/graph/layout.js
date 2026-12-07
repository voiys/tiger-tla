// State-graph layout: classification, views, layer order, coordinates, edge geometry, in-place expansion.
// Pure: no DOM, runs in Node and in the browser. Deterministic: the same input gives a deeply equal result.
// Units are CSS px at zoom 1. x = BFS depth (left to right), y = alternatives inside one depth (negative = up).

import { oneLine, parseStateText, diffEntries } from "./statetext.js";
import { samplePath, pathD, cubicAt, countInversions } from "./geom.js";
import { assignCoordinates } from "./bk.js";

export const CONST = {
  LAYER_STEP: 148, LAYER_STEP_MAX: 208, ROW_SMALL: 72, ROW_MEDIUM: 56, ROW_DENSE: 40,
  R_NODE: 7, R_PATH: 11, R_WALK: 10, INIT_RING: 4, HIT_R: 15, HIT_R_COARSE: 22,
  SMALL_MAX: 40, MEDIUM_MAX: 150, CORRIDOR_OVER: 150, WHOLE_MAX: 5000, DENSE_EDGES: 300,
  CORRIDOR_BRANCH: 4, CORRIDOR_BRANCH_LONG: 2, LONG_TRACE: 50, FOCUS_HOPS: 2, FOCUS_CAP: 36, EXPAND_BATCH: 8,
  CAPTION_FONT: 11, CAPTION_LINE: 14, CAPTION_CHARS: 22, INIT_CHARS: 18, EDGE_LABEL_FONT: 11,
};

const GAP = 2.5;                       // arrow tip to mark
const HEAD = { len: 6.8, wid: 6.0 }, HEAD_PATH = { len: 8.5, wid: 7.6 };
const MIN_GAP = 24;                    // clear distance between two marks in one layer
const STOP_BAR = 7.5;                  // 4.5 gap + 3 bar, right of the mark
const LANES = 9;                       // arch / under lanes wrap after this many
const ARCH_CLEAR = 40;                 // arches run this far outside the node band, clear of two caption lines
const MARK_CLEAR = 2;                  // an edge may not come closer than this to a mark it does not end at
const SWEEPS = 24, STALE_SWEEPS = 4, TRANSPOSE_MAX_EDGES = 2000;

export function defaultMeasure(text, { size = 11 } = {}) {
  return 0.6 * size * String(text).length;
}

const r2 = (v) => { const r = Math.round(v * 100) / 100; return Object.is(r, -0) ? 0 : r; };
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// ------------------------------------------------------------------ analyze (plan 4.1)

export function analyze(model) {
  if (!model || typeof model !== "object") throw new Error("analyze: model must be an object");
  const g = model.graph || null;
  const trace = model.trace && Array.isArray(model.trace.steps) && model.trace.steps.length ? model.trace : null;
  const result = model.result || {};
  const gn = g ? g.state_count : 0;
  if (g) {
    if (g.offsets.length !== gn + 1) throw new Error(`analyze: offsets has ${g.offsets.length} entries, expected ${gn + 1}`);
    if (g.edges.length !== g.offsets[gn]) throw new Error("analyze: edges does not match offsets");
  }
  const onGraph = !!(g && trace && trace.steps.every((st) => Number.isInteger(st.state) && st.state >= 0 && st.state < gn));
  const traceOnly = !!trace && !onGraph;
  const actName = (ai) => (ai >= 0 && model.actions && model.actions[ai] !== undefined ? model.actions[ai] : null);

  let n = 0, rank = new Int32Array(0), parent = new Int32Array(0), inits = new Set(), levelMin = 0;
  let valuesOf = () => null, keyOf = (id) => String(id), stepState = null;
  const pairs = [], pairAt = new Map();
  const counts = { tree: 0, cross: 0, long: 0, same: 0, back: 0, self: 0 };
  const classify = (u, v) => {
    if (u === v) return "self";
    const d = rank[v] - rank[u];
    if (d === 1) return parent[v] === u ? "tree" : "cross";
    if (d > 1) return "long";
    return d === 0 ? "same" : "back";
  };
  const labelOf = (acts) => (acts.length === 0 ? "" : acts.length === 1 ? acts[0] : `${acts[0]} +${acts.length - 1}`);
  const addPair = (u, v, virtual) => {
    const rec = { id: `${keyOf(u)}-${keyOf(v)}`, u, v, acts: [], label: "", cls: classify(u, v), path: null, virtual };
    pairAt.set(rec.id, pairs.length);
    pairs.push(rec);
    return rec;
  };

  if (traceOnly) {
    // Nodes are the distinct states of the trace in first-visit order; two steps are one state when all values are equal.
    const sig = (vals) => JSON.stringify(Object.keys(vals).sort().map((k) => [k, vals[k]]));
    const seen = new Map(), firstVals = [], par = [];
    stepState = [];
    trace.steps.forEach((st, i) => {
      if (!st.values || typeof st.values !== "object") throw new Error(`analyze: trace step ${i + 1} has no values`);
      const s = sig(st.values);
      let id = seen.get(s);
      if (id === undefined) { id = firstVals.length; seen.set(s, id); firstVals.push(st.values); par.push(i === 0 ? -1 : stepState[i - 1]); }
      stepState.push(id);
    });
    n = firstVals.length;
    rank = Int32Array.from({ length: n }, (_, i) => i);
    parent = Int32Array.from(par);
    inits = new Set([0]);
    valuesOf = (id) => (id !== null && id !== undefined && id >= 0 && id < n ? firstVals[id] : null);
    keyOf = (id) => `t${id}`;
  } else if (g) {
    n = gn;
    levelMin = n ? g.level.reduce((a, b) => Math.min(a, b), Infinity) : 0;
    rank = Int32Array.from({ length: n }, (_, i) => g.level[i] - levelMin);
    parent = Int32Array.from({ length: n }, (_, i) => (g.parent[i] >= 0 && g.parent[i] < n ? g.parent[i] : -1));
    inits = new Set(g.init_indices);
    const cache = new Map();
    const traceVals = new Map();
    if (onGraph) for (const st of trace.steps) if (st.values && !traceVals.has(st.state)) traceVals.set(st.state, st.values);
    valuesOf = (id) => {
      if (id === null || id === undefined || id < 0 || id >= n) return null;
      let v = cache.get(id);
      if (v === undefined) {
        const t = model.states_text ? model.states_text[id] : null;
        v = t === null || t === undefined ? (traceVals.get(id) || null) : parseStateText(t);
        cache.set(id, v);
      }
      return v;
    };
    for (let u = 0; u < n; u++) {
      for (let e = g.offsets[u]; e < g.offsets[u + 1]; e++) {
        const v = g.edges[e];
        if (!(v >= 0 && v < n)) throw new Error(`analyze: edge ${e} of state ${u} points at ${v}, outside 0..${n - 1}`);
        const id = `${u}-${v}`;
        let rec = pairs[pairAt.get(id)];
        if (!rec) { rec = addPair(u, v, false); counts[rec.cls]++; }
        const a = actName(g.edge_acts ? g.edge_acts[e] : -1);
        if (a !== null && !rec.acts.includes(a)) rec.acts.push(a);
      }
    }
    for (const rec of pairs) rec.label = labelOf(rec.acts);
    if (onGraph) stepState = trace.steps.map((st) => st.state);
  }

  // Path marking.
  let path = null;
  if (stepState) {
    const mark = (u, v, stepNo, closing, action) => {
      const id = `${keyOf(u)}-${keyOf(v)}`;
      let rec = pairs[pairAt.get(id)];
      if (!rec) rec = addPair(u, v, !traceOnly);
      if (traceOnly) {
        if (!rec.path) counts[rec.cls]++;
        if (action !== null && action !== undefined && !rec.acts.includes(action)) rec.acts.push(action);
      }
      if (!rec.path) {
        rec.path = { steps: [], closing: false };
        if (action !== null && action !== undefined) rec.label = action;
        else if (!rec.label) rec.label = labelOf(rec.acts);
      }
      if (stepNo !== null) rec.path.steps.push(stepNo);
      if (closing) rec.path.closing = true;
    };
    const m = stepState.length;
    for (let i = 0; i + 1 < m; i++) mark(stepState[i], stepState[i + 1], i + 2, false, trace.steps[i + 1].action);
    const loopTo = trace.loop_to === null || trace.loop_to === undefined ? null : trace.loop_to;
    if (loopTo !== null) {
      if (!(loopTo >= 0 && loopTo < m)) throw new Error(`analyze: loop_to ${loopTo} is outside the ${m} trace steps`);
      mark(stepState[m - 1], stepState[loopTo], null, true, trace.loop_action);
    }
    if (trace.stuttering) {
      const last = stepState[m - 1];
      const rec = { id: `${keyOf(last)}-stutter`, u: last, v: last, acts: [], label: "Stuttering", cls: "self", path: { steps: [], closing: false }, virtual: true };
      pairAt.set(rec.id, pairs.length);
      pairs.push(rec);
    }
    const stepsOf = new Map(), spine = new Map(), extras = [];
    stepState.forEach((s, i) => {
      if (!stepsOf.has(s)) {
        stepsOf.set(s, []);
        if (spine.has(rank[s])) extras.push(s); else spine.set(rank[s], s);
      }
      stepsOf.get(s).push(i + 1);
    });
    const kind = trace.kind === "deadlock" || trace.kind === "liveness" ? trace.kind : "safety";
    path = { kind, onGraph, states: stepState.slice(), stepsOf, spine, extras, loopTo, stuttering: !!trace.stuttering };
  }

  const out = Array.from({ length: n }, () => []), inn = Array.from({ length: n }, () => []);
  pairs.forEach((rec, i) => { out[rec.u].push(i); if (rec.v !== rec.u) inn[rec.v].push(i); });

  // Moderator decision 1: a liveness result counts as fully enumerated, like status "ok".
  const complete = result.status === "ok" || (result.status === "property" && !!trace && trace.kind === "liveness");
  const lastState = path ? path.states[path.states.length - 1] : -1;
  const loopStates = new Set();
  if (path && path.loopTo !== null) for (let i = path.loopTo; i < path.states.length; i++) loopStates.add(path.states[i]);
  const stopBarOf = (id) => {
    if (path && path.kind === "deadlock" && id === lastState) return "accent";
    if (complete && !traceOnly && g && g.offsets[id + 1] === g.offsets[id]) return "neutral";
    return null;
  };
  const kindOf = (id) => {
    if (inits.has(id)) return "init";
    if (stopBarOf(id) !== null) return "sink";
    if (loopStates.has(id)) return "loop";
    if (path && path.stepsOf.has(id)) return "path";
    return "normal";
  };

  return {
    model, n, levelMin, rank, inits, pairs, out, inn, counts, path, complete,
    denseGate: n > CONST.CORRIDOR_OVER && counts.tree + counts.cross > CONST.DENSE_EDGES,
    valuesOf, actName,
    // Extra fields (not in plan 2.4), used by layout and handy for the renderer.
    traceOnly, drawable: n > 0, parent, pairAt, keyOf, stopBarOf, kindOf,
  };
}

// ------------------------------------------------------------------ views (plan 4.2, 4.8, 4.9)

export function pickView(analysis, { whole = false } = {}) {
  const A = analysis;
  if (!A.drawable) throw new Error("pickView: the model has no graph and no trace to draw");
  if (A.traceOnly) return { mode: "trace", edgePolicy: "forward", dots: false };
  if (A.n <= CONST.CORRIDOR_OVER) return { mode: "full", edgePolicy: "forward", dots: false };
  if (whole && A.n <= CONST.WHOLE_MAX) return { mode: "full", edgePolicy: A.denseGate ? "tree" : "forward", dots: A.n > 600 };
  if (A.path) return { mode: "corridor", edgePolicy: "forward", dots: false };
  return { mode: "focus", edgePolicy: "forward", dots: false };
}

/** Distinct successors one rank further, ascending id. */
function forwardSuccessors(A, s) {
  const out = [];
  for (const i of A.out[s]) {
    const rec = A.pairs[i];
    if (rec.v !== s && A.rank[rec.v] === A.rank[s] + 1) out.push(rec.v);
  }
  return out.sort((a, b) => a - b);
}

function moreOf(A, shownSet) {
  const more = new Map();
  for (const s of shownSet) {
    let c = 0;
    for (const v of forwardSuccessors(A, s)) if (!shownSet.has(v)) c++;
    if (c) more.set(s, c);
  }
  return more;
}

export function buildView(analysis, viewSpec) {
  const A = analysis;
  if (!A.drawable) throw new Error("buildView: the model has no graph and no trace to draw");
  let shown;
  if (viewSpec.mode === "trace" || viewSpec.mode === "full") {
    shown = Array.from({ length: A.n }, (_, i) => i);
  } else if (viewSpec.mode === "corridor") {
    if (!A.path) throw new Error("buildView: corridor view needs a trace on the graph");
    const set = new Set(A.path.states);
    const B = A.path.states.length > CONST.LONG_TRACE ? CONST.CORRIDOR_BRANCH_LONG : CONST.CORRIDOR_BRANCH;
    for (const p of [...A.path.stepsOf.keys()]) {
      const succ = forwardSuccessors(A, p).filter((v) => !A.path.stepsOf.has(v));
      succ.sort((a, b) => (A.parent[a] === p ? 0 : 1) - (A.parent[b] === p ? 0 : 1) || a - b);
      for (const v of succ.slice(0, B)) set.add(v);
    }
    shown = [...set].sort((a, b) => a - b);
  } else if (viewSpec.mode === "focus") {
    const cand = [];
    for (let s = 0; s < A.n; s++) if (A.rank[s] <= CONST.FOCUS_HOPS) cand.push(s);
    cand.sort((a, b) => A.rank[a] - A.rank[b] || a - b);
    shown = cand.slice(0, CONST.FOCUS_CAP).sort((a, b) => a - b);
  } else {
    throw new Error(`buildView: unknown mode ${viewSpec.mode}`);
  }
  return { analysis: A, view: viewSpec, shown, more: moreOf(A, new Set(shown)) };
}

function isDefault(rec, view) {
  if (rec.path) return true;
  if (rec.cls === "tree") return true;
  if (rec.cls === "cross" || rec.cls === "long") return view.edgePolicy !== "tree";
  return false;
}

// ------------------------------------------------------------------ node marks

/** Half extents of a node mark from its centre: left, right, up, down (ring and stop bar included). */
function ext(nd) {
  const ring = nd.init ? CONST.INIT_RING : 0;
  const l = nd.w / 2 + ring, v = nd.h / 2 + ring;
  return { l, r: l + (nd.stopBar ? STOP_BAR : 0), u: nd.stopBar ? Math.max(v, 9) : v, d: nd.stopBar ? Math.max(v, 9) : v };
}

/** Distance from a point to a node mark (stadium, init ring, stop bar). 0 or less means inside. */
export function markDistance(nd, px, py) {
  const ring = nd.init ? CONST.INIT_RING : 0;
  const b = nd.h / 2 + ring, s = nd.w / 2 - nd.h / 2;
  const dx = Math.max(0, Math.abs(px - nd.x) - s), dy = py - nd.y;
  let d = Math.hypot(dx, dy) - b;
  if (nd.stopBar) {
    const bx0 = nd.x + nd.w / 2 + ring + 4.5, bx1 = bx0 + 3;
    const qx = Math.max(bx0 - px, 0, px - bx1), qy = Math.max(nd.y - 9 - py, 0, py - (nd.y + 9));
    d = Math.min(d, Math.hypot(qx, qy));
  }
  return d;
}

/** Distance from the centre to the edge of the mark along the unit direction (ux, uy). */
function extentAlong(nd, ux, uy) {
  const ring = nd.init ? CONST.INIT_RING : 0;
  const b = nd.h / 2 + ring, s = nd.w / 2 - nd.h / 2;
  let t;
  const t1 = Math.abs(uy) > 1e-9 ? b / Math.abs(uy) : Infinity;
  if (Math.abs(t1 * ux) <= s) t = t1;
  else {
    const sx = Math.sign(ux) * s, p = ux * sx;
    t = p + Math.sqrt(Math.max(0, p * p - s * s + b * b));
  }
  if (nd.stopBar && ux > 1e-9) {
    const a = nd.w / 2 + ring;
    if (Math.abs(((a + 4.5) / ux) * uy) <= 9) t = Math.max(t, (a + STOP_BAR) / ux);
  }
  return t;
}

/** Distance from the centre along (ux, uy) at which a point is GAP clear of the mark (arrow tips). */
function tipDistance(nd, ux, uy) {
  let t = extentAlong(nd, ux, uy) + GAP;
  for (let i = 0; i < 8; i++) {
    const d = markDistance(nd, nd.x + ux * t, nd.y + uy * t);
    if (d >= GAP) break;
    t += GAP - d + 1e-3;
  }
  return t;
}

const cut = (s, max) => (s.length > max ? s.slice(0, max - 1) + "…" : s);

function captionOf(A, id) {
  const vals = A.valuesOf(id);
  if (!vals) return null;
  if (A.inits.has(id)) {
    const lines = Object.keys(vals).map((k) => `${k} = ${oneLine(vals[k])}`);
    if (lines.length >= 1 && lines.length <= 2 && lines.every((l) => l.length <= CONST.INIT_CHARS)) return { one: lines, two: lines };
    return { one: ["Init"], two: ["Init"] };
  }
  const p = A.parent[id];
  const base = p >= 0 ? A.valuesOf(p) : null;
  if (!base) return null;
  const lines = [];
  for (const k of Object.keys(vals)) {
    if (base[k] === vals[k]) continue;
    for (const e of diffEntries(k, base[k] === undefined ? null : base[k], vals[k])) {
      lines.push(cut(`${e.label} = ${e.value}`, CONST.CAPTION_CHARS));
      if (lines.length === 2) break;
    }
    if (lines.length === 2) break;
  }
  return lines.length ? { one: lines.slice(0, 1), two: lines } : null;
}

function makeNode(A, view, id, measure, hitR) {
  const steps = A.path && A.path.stepsOf.has(id) ? A.path.stepsOf.get(id).slice() : [];
  const onPath = steps.length > 0;
  const numeral = onPath ? steps.join(",") : null;
  const r = onPath ? CONST.R_PATH : CONST.R_NODE;
  let shape = "circle", w = 2 * r, h = 2 * r;
  if (onPath && (numeral.length > 2 || steps.length > 1)) {
    shape = "capsule";
    h = 22;
    w = Math.max(22, Math.ceil(measure(numeral, { size: 10.5, weight: 700 }) + 10));
  }
  const rank = A.rank[id];
  const stopBar = A.stopBarOf(id);
  return {
    key: A.keyOf(id), state: A.traceOnly ? null : id, index: id, rank, order: 0, x: 0, y: 0,
    shape, r, w, h, hitR,
    kind: A.kindOf(id), init: A.inits.has(id), onPath, onSpine: !!A.path && A.path.spine.get(rank) === id,
    deadlock: stopBar === "accent", stopBar,
    steps, numeral, frontier: 0, hiddenCounts: { back: 0, same: 0, self: 0, cross: 0 },
    caption: view.dots ? null : captionOf(A, id), anchors: [], priority: 7,
  };
}

const vrOf = (nd) => ext(nd).u;
const sepOf = (rowStep, a, b) => Math.max(rowStep, vrOf(a) + vrOf(b) + MIN_GAP);

// ------------------------------------------------------------------ layer order (plan 4.3)

function orderLayers(layers, up, down, fixed, V) {
  const R = layers.length;
  const pos = new Int32Array(V);
  const setPos = (r) => { const L = layers[r]; for (let i = 0; i < L.length; i++) pos[L[i]] = i; };
  for (let r = 0; r < R; r++) setPos(r);
  let edgeCount = 0;
  for (let v = 0; v < V; v++) edgeCount += down[v].length;
  const crossGap = (r) => {
    const es = [];
    for (const u of layers[r]) for (const v of down[u]) es.push([pos[u], pos[v]]);
    return es.length < 2 ? 0 : countInversions(es, layers[r + 1].length);
  };
  const total = () => { let c = 0; for (let r = 0; r + 1 < R; r++) c += crossGap(r); return c; };
  const median = (v, adj) => {
    const m = adj[v].length;
    if (!m) return -1;
    const p = adj[v].map((x) => pos[x]).sort((a, b) => a - b);
    if (m % 2) return p[(m - 1) / 2];
    if (m === 2) return (p[0] + p[1]) / 2;
    const l = p[m / 2 - 1] - p[0], rr = p[m - 1] - p[m / 2];
    return l + rr === 0 ? (p[m / 2 - 1] + p[m / 2]) / 2 : (p[m / 2 - 1] * rr + p[m / 2] * l) / (l + rr);
  };
  const sweep = (r, adj) => {
    const free = [], tail = [];
    for (const v of layers[r]) (fixed[v] ? tail : free).push(v);
    const med = free.map((v) => median(v, adj));
    const idx = [];
    for (let i = 0; i < free.length; i++) if (med[i] >= 0) idx.push(i);
    idx.sort((a, b) => med[a] - med[b] || pos[free[a]] - pos[free[b]] || free[a] - free[b]);
    let k = 0;
    const out = free.map((v, i) => (med[i] < 0 ? v : free[idx[k++]]));
    layers[r] = out.concat(tail);
    setPos(r);
  };
  const pairCross = (a, b, adj) => {
    let c = 0;
    for (const p of adj[a]) { const pp = pos[p]; for (const q of adj[b]) if (pp > pos[q]) c++; }
    return c;
  };
  const transpose = () => {
    let improved = true, guard = 0;
    while (improved && guard++ < 50) {
      improved = false;
      for (let r = 0; r < R; r++) {
        const L = layers[r];
        for (let i = 0; i + 1 < L.length; i++) {
          const a = L[i], b = L[i + 1];
          if (fixed[a] || fixed[b]) continue;
          const cur = pairCross(a, b, up) + pairCross(a, b, down);
          if (cur === 0) continue;
          const swp = pairCross(b, a, up) + pairCross(b, a, down);
          if (swp < cur) { L[i] = b; L[i + 1] = a; pos[b] = i; pos[a] = i + 1; improved = true; }
        }
      }
    }
  };
  let best = total(), bestL = layers.map((L) => L.slice()), sweeps = 0, stale = 0;
  for (let it = 0; it < SWEEPS && best > 0 && stale < STALE_SWEEPS; it++) {
    sweeps++;
    if (it % 2 === 0) for (let r = 1; r < R; r++) sweep(r, up);
    else for (let r = R - 2; r >= 0; r--) sweep(r, down);
    if (edgeCount <= TRANSPOSE_MAX_EDGES) transpose();
    const c = total();
    if (c < best) { best = c; bestL = layers.map((L) => L.slice()); stale = 0; } else stale++;
  }
  return { layers: bestL, crossings: best, sweeps };
}

// ------------------------------------------------------------------ layout (plan 4.3 - 4.6)

export function layout(drawGraph, { measure = defaultMeasure, pointerCoarse = false } = {}) {
  const { analysis: A, view, shown } = drawGraph;
  if (!shown || !shown.length) throw new Error("layout: nothing to draw");
  const rowStep = shown.length <= CONST.SMALL_MAX ? CONST.ROW_SMALL : shown.length <= CONST.MEDIUM_MAX ? CONST.ROW_MEDIUM : CONST.ROW_DENSE;
  const hitR = Math.min(pointerCoarse ? CONST.HIT_R_COARSE : CONST.HIT_R, (rowStep - 2) / 2);
  const hasSpine = !!A.path;

  // Vertices: shown states first, then dummies.
  const vid = new Map();
  shown.forEach((s, i) => {
    if (!(s >= 0 && s < A.n)) throw new Error(`layout: state ${s} is outside the model`);
    if (vid.has(s)) throw new Error(`layout: state ${s} is listed twice`);
    vid.set(s, i);
  });
  const vState = shown.slice(), vRank = shown.map((s) => A.rank[s]), vKind = shown.map(() => 0);   // 0 real, 1 long-edge dummy, 2 spine placeholder
  const up = shown.map(() => []), down = shown.map(() => []);
  let R = 0;
  for (const r of vRank) if (r + 1 > R) R = r + 1;
  const newVertex = (rank, kind) => { vState.push(-1); vRank.push(rank); vKind.push(kind); up.push([]); down.push([]); return vState.length - 1; };
  const link = (a, b) => { down[a].push(b); up[b].push(a); };
  const chainV = new Map();
  A.pairs.forEach((rec) => {
    if (!vid.has(rec.u) || !vid.has(rec.v) || !isDefault(rec, view) || rec.u === rec.v) return;
    const d = A.rank[rec.v] - A.rank[rec.u];
    if (d === 1) link(vid.get(rec.u), vid.get(rec.v));
    else if (d > 1) {
      let prev = vid.get(rec.u);
      const chain = [];
      for (let r = A.rank[rec.u] + 1; r < A.rank[rec.v]; r++) { const dv = newVertex(r, 1); link(prev, dv); chain.push(dv); prev = dv; }
      link(prev, vid.get(rec.v));
      chainV.set(rec.id, chain);
    }
  });
  const nodeProto = shown.map((s) => makeNode(A, view, s, measure, hitR));

  // Fixed tail: extras in reverse first-visit order, then the spine (a placeholder where the path has no state).
  const fixed = [];
  const spineV = hasSpine ? new Array(R).fill(-1) : null;
  const tail = Array.from({ length: R }, () => []);
  if (hasSpine) {
    for (let i = A.path.extras.length - 1; i >= 0; i--) {
      const s = A.path.extras[i];
      if (!vid.has(s)) throw new Error(`layout: path state ${s} is not in the view`);
      tail[A.rank[s]].push(vid.get(s));
    }
    for (let r = 0; r < R; r++) {
      const s = A.path.spine.get(r);
      if (s !== undefined && !vid.has(s)) throw new Error(`layout: path state ${s} is not in the view`);
      const v = s !== undefined ? vid.get(s) : newVertex(r, 2);
      spineV[r] = v;
      tail[r].push(v);
    }
  }
  const V = vState.length;
  for (let v = 0; v < V; v++) fixed.push(0);
  for (const t of tail) for (const v of t) fixed[v] = 1;

  // Seed: depth-first preorder of the BFS tree, non-path children first, then ascending id.
  const onPathState = (s) => hasSpine && A.path.stepsOf.has(s);
  const kids = shown.map(() => []);
  const roots = [];
  shown.forEach((s, i) => {
    const p = A.parent[s];
    if (p >= 0 && vid.has(p)) kids[vid.get(p)].push(i);
    else if (up[i].length) kids[up[i].slice().sort((a, b) => a - b)[0]].push(i);
    else roots.push(i);
  });
  const seedSort = (a, b) => (onPathState(vState[a]) ? 1 : 0) - (onPathState(vState[b]) ? 1 : 0) || vState[a] - vState[b];
  roots.sort((a, b) => (A.inits.has(vState[a]) ? 0 : 1) - (A.inits.has(vState[b]) ? 0 : 1) || seedSort(a, b));
  const layers = Array.from({ length: R }, () => []);
  const seen = new Uint8Array(V);
  const stack = [];
  for (let i = roots.length - 1; i >= 0; i--) stack.push(roots[i]);
  while (stack.length) {
    const u = stack.pop();
    if (seen[u]) continue;
    seen[u] = 1;
    if (!fixed[u]) layers[vRank[u]].push(u);
    const ks = kids[u].slice().sort(seedSort);
    for (let i = ks.length - 1; i >= 0; i--) stack.push(ks[i]);
  }
  for (let v = 0; v < V; v++) if (!seen[v] && !fixed[v]) layers[vRank[v]].push(v);
  for (let r = 0; r < R; r++) {
    for (const v of tail[r]) layers[r].push(v);
    if (!layers[r].length) throw new Error(`layout: layer ${r} has no node`);
  }

  const ord = orderLayers(layers, up, down, fixed, V);

  // y coordinates.
  const vr = (v) => (vKind[v] === 0 ? vrOf(nodeProto[v]) : CONST.R_PATH);
  const delta = (a, b) => {
    const da = vKind[a] === 1, db = vKind[b] === 1;
    if (da && db) return 12;
    if (da || db) return rowStep / 2 + 6;
    return Math.max(rowStep, vr(a) + vr(b) + MIN_GAP);
  };
  const vname = (v) => (vKind[v] === 0 ? `node ${A.keyOf(vState[v])}` : vKind[v] === 1 ? `dummy ${v} (rank ${vRank[v]})` : `spine placeholder (rank ${vRank[v]})`);
  const y = assignCoordinates({ layers: ord.layers, prev: up, next: down, delta, spine: spineV, dummy: Uint8Array.from(vKind, (k) => (k === 1 ? 1 : 0)), name: vname });
  if (hasSpine) {
    for (let v = 0; v < V; v++) {
      if (fixed[v] && spineV[vRank[v]] === v) continue;
      if (y[v] > -1e-6) throw new Error(`layout: ${vname(v)} is at y ${y[v]}, on or below the spine row`);
    }
  } else {
    let lo = Infinity;
    for (let v = 0; v < V; v++) if (vKind[v] === 0 && y[v] < lo) lo = y[v];
    for (let v = 0; v < V; v++) y[v] -= lo;
  }

  // Nodes in (rank, order).
  const nodes = [];
  for (let r = 0; r < R; r++) {
    let o = 0;
    for (const v of ord.layers[r]) {
      if (vKind[v] !== 0) continue;
      const nd = nodeProto[v];
      nd.order = o++;
      nd.y = y[v];
      nodes.push(nd);
    }
  }

  const layerX = computeLayerX(A, view, nodes, R, measure);
  for (const nd of nodes) nd.x = layerX[nd.rank];
  const chains = new Map();
  for (const [id, chain] of chainV) chains.set(id, chain.map((v) => [layerX[vRank[v]], y[v]]));

  return finish(A, view, rowStep, hitR, nodes, layerX, chains, ord.sweeps, null);
}

function computeLayerX(A, view, nodes, R, measure) {
  const hasSpine = !!A.path;
  const at = new Map(nodes.map((nd) => [nd.index, nd]));
  const labelW = new Array(R).fill(0), capW = new Array(R).fill(0);
  let drawn = 0;
  for (const rec of A.pairs) if (at.has(rec.u) && at.has(rec.v) && isDefault(rec, view)) drawn++;
  for (const rec of A.pairs) {
    if (!at.has(rec.u) || !at.has(rec.v) || !isDefault(rec, view) || !rec.label) continue;
    const a = at.get(rec.u), b = at.get(rec.v);
    if (b.rank !== a.rank + 1) continue;
    if (hasSpine) {
      if (rec.path && a.onSpine && b.onSpine) labelW[a.rank] = Math.max(labelW[a.rank], measure(rec.label, { size: CONST.EDGE_LABEL_FONT, weight: 600 }));
    } else if (drawn <= 16) {
      labelW[a.rank] = Math.max(labelW[a.rank], measure(rec.label, { size: CONST.EDGE_LABEL_FONT, weight: 400 }));
    }
  }
  if (hasSpine) {
    for (const nd of nodes) {
      if (!nd.onSpine || !nd.caption) continue;
      for (const line of nd.caption.one) capW[nd.rank] = Math.max(capW[nd.rank], measure(line, { size: CONST.CAPTION_FONT, weight: 400 }));
    }
  }
  const xs = [0];
  for (let r = 0; r + 1 < R; r++) {
    const want = Math.max(labelW[r] ? labelW[r] + 56 : 0, hasSpine ? (capW[r] + capW[r + 1]) / 2 + 24 : 0);
    xs.push(xs[r] + Math.round(clamp(want, CONST.LAYER_STEP, CONST.LAYER_STEP_MAX)));
  }
  return xs;
}

// ------------------------------------------------------------------ edge geometry (plan 4.6)

/**
 * Forward shape between two points with horizontal tangents (dx may be negative: the mirrored shape).
 * lead0 / lead1 are straight horizontal runs at the two ends; they keep a tall edge out of the marks
 * next to its ends. Returns one cubic, or up to three segments when a lead is needed.
 */
function fwdSegs(x0, y0, x1, y1, rowStep, lead0 = 0, lead1 = 0) {
  const sx = x1 >= x0 ? 1 : -1, span = Math.abs(x1 - x0);
  const cap = span * 0.3;
  const l0 = Math.min(lead0, cap), l1 = Math.min(lead1, cap);
  const a = x0 + sx * l0, b = x1 - sx * l1;
  const dx = b - a, rows = Math.abs(y1 - y0) / rowStep;
  const f = rows <= 1.5 ? 0.45 : rows >= 2.5 ? 0.36 : 0.45 - 0.09 * (rows - 1.5);
  const c = f * dx;
  const segs = [];
  if (l0 > 0.5) segs.push([[x0, y0], [x0 + sx * l0 / 3, y0], [x0 + sx * 2 * l0 / 3, y0], [a, y0]]);
  segs.push([[l0 > 0.5 ? a : x0, y0], [a + c, y0], [b - c, y1], [l1 > 0.5 ? b : x1, y1]]);
  if (l1 > 0.5) segs.push([[b, y1], [b + sx * l1 / 3, y1], [b + sx * 2 * l1 / 3, y1], [x1, y1]]);
  return segs;
}

/**
 * Straight run an edge needs at node `nd` before it may turn towards the other end, so that it stays clear of
 * the marks next to `nd` in its layer. sx: +1 when the edge is east of nd, -1 when west; sy: sign of the turn;
 * edgeX: x where the curve part would start; dy: total rise; c: control offset of the curve.
 */
function leadFor(C, nd, sx, sy, edgeX, dy, c) {
  if (!sy || !(dy > 0) || !(c > 0)) return 0;
  const L = C.byRank[nd.rank];
  let i = nd.order;
  if (L[i] !== nd) i = L.indexOf(nd);
  let lead = 0;
  for (let j = 1; ; j++) {
    const o = L[i + sy * j];
    if (!o || Math.abs(o.y - nd.y) > dy + 20) break;
    const e = ext(o);
    const allowed = Math.abs(o.y - nd.y) - Math.max(e.u, e.d) - 4;
    const xa = Math.sqrt(Math.max(0, allowed) * 3 * c * c / dy);            // run after which a plain curve has risen `allowed`
    if (0.85 * xa > 64) break;                                               // no mark reaches that far; further nodes need less
    const Z = (sx > 0 ? o.x + e.r : -(o.x - e.l)) + 4 - sx * edgeX;    // how far the mark (plus clearance) reaches past the edge start
    if (Z <= 0) continue;
    lead = Math.max(lead, Math.min(Z, Z - 0.85 * xa));
  }
  return Math.max(0, lead);
}

const straight = (x0, y0, x1, y1) => [[x0, y0], [x0 + (x1 - x0) / 3, y0 + (y1 - y0) / 3], [x0 + 2 * (x1 - x0) / 3, y0 + 2 * (y1 - y0) / 3], [x1, y1]];

function unit(dx, dy) {
  const l = Math.hypot(dx, dy);
  if (!(l > 0)) throw new Error("layout: zero-length direction");
  return [dx / l, dy / l];
}

function pointOn(segs, g) {
  const S = segs.length, gg = g * S;
  let s = Math.floor(gg);
  if (s >= S) s = S - 1;
  return cubicAt(segs[s], gg - s);
}

function routeCtx(A, nodes, layerX, rowStep, chains) {
  const at = new Map();
  let top = Infinity, bottom = -Infinity;
  const byRank = layerX.map(() => []);
  for (const nd of nodes) {
    at.set(nd.index, nd);
    const e = ext(nd);
    if (nd.y - e.u < top) top = nd.y - e.u;
    if (nd.y + e.d > bottom) bottom = nd.y + e.d;
    byRank[nd.rank].push(nd);
  }
  for (const L of byRank) L.sort((a, b) => a.y - b.y);
  return { A, at, layerX, rowStep, hasSpine: !!A.path, top, bottom, chains, byRank };
}

/** The first node mark (other than the two ends) that the curve comes within MARK_CLEAR of, or null. */
function firstHit(C, segs, a, b) {
  const per = 48;
  for (const seg of segs) {
    for (let i = 0; i <= per; i++) {
      const [px, py] = cubicAt(seg, i / per);
      for (let r = 0; r < C.layerX.length; r++) {
        if (Math.abs(C.layerX[r] - px) > 48) continue;
        const L = C.byRank[r];
        let lo = 0, hi = L.length;
        while (lo < hi) { const m = (lo + hi) >> 1; if (L[m].y < py - 26) lo = m + 1; else hi = m; }
        for (let j = lo; j < L.length && L[j].y <= py + 26; j++) {
          const nd = L[j];
          if (nd === a || nd === b) continue;
          if (markDistance(nd, px, py) < MARK_CLEAR) return nd;
        }
      }
    }
  }
  return null;
}

function shapeOf(C, rec, nu, nv) {
  if (rec.u === rec.v) return "self";
  const d = nv.rank - nu.rank;
  if (d === 1) return "forward";
  if (d > 1) return "long";
  if (d === 0) return "same";
  if (nu.onSpine && nv.onSpine) return "under";
  return d === -1 ? "reverse" : "arch";
}

function routeRec(C, rec, lane) {
  const nu = C.at.get(rec.u), nv = C.at.get(rec.v);
  if (!nu || !nv) throw new Error(`layout: edge ${rec.id} has an end that is not in the view`);
  const onPath = !!rec.path, head = onPath ? HEAD_PATH : HEAD;
  const eu = ext(nu), ev = ext(nv), rowStep = C.rowStep;
  const shape = shapeOf(C, rec, nu, nv);
  let segs, tip, dir, labelAt = null;

  if (shape === "forward" || shape === "long") {
    tip = [nv.x - ev.l - GAP, nv.y]; dir = [1, 0];
    const pts = [[nu.x + eu.r, nu.y]];
    if (shape === "long") {
      const chain = C.chains.get(rec.id);
      if (chain) for (const p of chain) pts.push(p);
    }
    pts.push([tip[0] - head.len, nv.y]);
    segs = [];
    for (let i = 0; i + 1 < pts.length; i++) {
      const [ax, ay] = pts[i], [bx, by] = pts[i + 1];
      const dy = Math.abs(by - ay), c = 0.36 * (bx - ax);
      const l0 = i === 0 ? leadFor(C, nu, 1, Math.sign(by - ay), ax, dy, c) : 0;
      const l1 = i + 2 === pts.length ? leadFor(C, nv, -1, Math.sign(ay - by), bx, dy, c) : 0;
      for (const sg of fwdSegs(ax, ay, bx, by, rowStep, l0, l1)) segs.push(sg);
    }
    if (onPath && nu.onSpine && nv.onSpine && shape === "forward") labelAt = [{ x: r2((nu.x + nv.x) / 2), y: -18, place: "above" }];
  } else if (shape === "reverse") {
    const fwd = C.A.pairAt.get(`${C.A.keyOf(rec.v)}-${C.A.keyOf(rec.u)}`);
    const baseX = nv.x + ev.r + GAP + head.len, startX = nu.x - eu.l;
    const rdy = Math.abs(nv.y - nu.y), rc = 0.36 * (startX - baseX);
    const plain = fwdSegs(startX, nu.y, baseX, nv.y, rowStep,       // dx is negative: the forward shape mirrored
      leadFor(C, nu, -1, Math.sign(nv.y - nu.y), startX, rdy, rc), leadFor(C, nv, 1, Math.sign(nu.y - nv.y), baseX, rdy, rc));
    const seg = fwdSegs(startX, nu.y, baseX, nv.y, rowStep)[0];
    // An end on the spine row would lie on the counterexample line: bow there too.
    if (plain.length > 1 || (fwd === undefined && !(C.hasSpine && (nu.onSpine || nv.onSpine)))) {
      segs = plain; tip = [nv.x + ev.r + GAP, nv.y]; dir = [-1, 0];
    } else {
      // The opposite pair exists: bow away from it (apex 24 px above the chord).
      const c = Math.abs(seg[1][0] - seg[0][0]);
      const d0 = unit(-c, -32), d1 = unit(-c, 32);
      const p0 = [nu.x + d0[0] * extentAlong(nu, d0[0], d0[1]), nu.y + d0[1] * extentAlong(nu, d0[0], d0[1])];
      const back = tipDistance(nv, -d1[0], -d1[1]);
      tip = [nv.x - d1[0] * back, nv.y - d1[1] * back]; dir = d1;
      const p3 = [tip[0] - d1[0] * head.len, tip[1] - d1[1] * head.len];
      segs = [[p0, [p0[0] - c, p0[1] - 32], [p3[0] + c, p3[1] - 32], p3]];
    }
  } else if (shape === "under") {
    const span = nu.rank - nv.rank;
    const dep = Math.min(98, 72 + 8 * (span - 1)) + 14 * lane;
    const p0 = [nu.x, nu.y + eu.d];
    tip = [nv.x, nv.y + ev.d + GAP]; dir = [0, -1];
    const p3 = [nv.x, tip[1] + head.len];
    const cy = p0[1] + dep / 0.75;
    segs = [[p0, [nu.x, cy], [nv.x, cy], p3]];
    const apex = cubicAt(segs[0], 0.5);
    labelAt = [{ x: r2(apex[0]), y: r2(apex[1] + 14), place: "below" }];
  } else if (shape === "arch") {
    const mid = (C.top + C.bottom) / 2;
    // With a spine every arch runs above the drawing (both ends on the spine is the "under" shape).
    const side = C.hasSpine || (nu.y + nv.y) / 2 < mid ? -1 : 1;
    const stepU = C.layerX[nu.rank] - C.layerX[nu.rank - 1], stepV = C.layerX[nv.rank + 1] - C.layerX[nv.rank];
    const gxu = nu.x - stepU / 2 - 6 * lane, gxv = nv.x + stepV / 2 + 6 * lane;
    const yE = (side < 0 ? C.top : C.bottom) + side * ARCH_CLEAR;
    const H = (18 + 14 * lane) / 0.75;
    // An end on the spine is attached diagonally from above, so the arch never lies on the counterexample line.
    const D = Math.SQRT1_2;
    let seg1, seg3, lead0 = null, lead1 = null;
    if (C.hasSpine && nu.onSpine) {
      const e0 = extentAlong(nu, -D, -D), lc = Math.min(44, 0.6 * (nu.x - gxu));
      const p0 = [nu.x - D * e0, nu.y - D * e0];
      seg1 = [p0, [p0[0] - D * lc, p0[1] - D * lc], [gxu, (nu.y + yE) / 2], [gxu, yE]];
    } else {
      const sx0 = nu.x - eu.l;
      const l0 = Math.min(leadFor(C, nu, -1, Math.sign(yE - nu.y), sx0, Math.abs(yE - nu.y), 1.41 * (sx0 - gxu)), 0.4 * (sx0 - gxu));
      if (l0 > 0.5) lead0 = straight(sx0, nu.y, sx0 - l0, nu.y);
      seg1 = [[sx0 - (l0 > 0.5 ? l0 : 0), nu.y], [gxu, nu.y], [gxu, (nu.y + yE) / 2], [gxu, yE]];
    }
    if (C.hasSpine && nv.onSpine) {
      const back = tipDistance(nv, D, -D), lc = Math.min(44, 0.6 * (gxv - nv.x));
      tip = [nv.x + D * back, nv.y - D * back]; dir = [-D, D];
      const p3 = [tip[0] + D * head.len, tip[1] - D * head.len];
      seg3 = [[gxv, yE], [gxv, (nv.y + yE) / 2], [p3[0] + D * lc, p3[1] - D * lc], p3];
    } else {
      tip = [nv.x + ev.r + GAP, nv.y]; dir = [-1, 0];
      const ex = tip[0] + head.len;
      const l1 = Math.min(leadFor(C, nv, 1, Math.sign(yE - nv.y), ex, Math.abs(yE - nv.y), 1.41 * (gxv - ex)), 0.4 * (gxv - ex));
      if (l1 > 0.5) lead1 = straight(ex + l1, nv.y, ex, nv.y);
      seg3 = [[gxv, yE], [gxv, (nv.y + yE) / 2], [gxv, nv.y], [ex + (l1 > 0.5 ? l1 : 0), nv.y]];
    }
    segs = [seg1, [[gxu, yE], [gxu, yE + side * H], [gxv, yE + side * H], [gxv, yE]], seg3];
    if (lead0) segs.unshift(lead0);
    if (lead1) segs.push(lead1);
    const apex = cubicAt(segs[lead0 ? 2 : 1], 0.5);
    labelAt = [{ x: r2(apex[0]), y: r2(apex[1] + (side < 0 ? -18 : 14)), place: side < 0 ? "above" : "below" }];
  } else if (shape === "same") {
    const rows = Math.abs(nv.y - nu.y) / rowStep;
    const B = (28 + Math.min(16, 4 * Math.max(0, rows - 1))) / 0.75;
    tip = [nv.x + ev.r + GAP, nv.y]; dir = [-1, 0];
    const p0 = [nu.x + eu.r, nu.y], p3 = [tip[0] + head.len, nv.y];
    const sdy = Math.abs(nv.y - nu.y);
    const l0 = Math.min(24, leadFor(C, nu, 1, Math.sign(nv.y - nu.y), p0[0], sdy, B));
    const l1 = Math.min(24, leadFor(C, nv, 1, Math.sign(nu.y - nv.y), p3[0], sdy, B));
    const a = [p0[0] + (l0 > 0.5 ? l0 : 0), p0[1]], b = [p3[0] + (l1 > 0.5 ? l1 : 0), p3[1]];
    segs = [[a, [a[0] + B, a[1]], [b[0] + B, b[1]], b]];
    if (l0 > 0.5) segs.unshift(straight(p0[0], p0[1], a[0], a[1]));
    if (l1 > 0.5) segs.push(straight(b[0], b[1], p3[0], p3[1]));
  } else {
    // self: a teardrop on top of the mark.
    const Rv = eu.u;
    const stutter = rec.id.endsWith("-stutter");
    const H = onPath ? Math.max(12, Math.min(24, rowStep - Rv - 13)) : 18;
    const wide = nu.w > nu.h;
    const p0 = wide ? [nu.x + 6, nu.y - Rv] : [nu.x + 0.707 * Rv, nu.y - 0.707 * Rv];
    tip = wide ? [nu.x - 6, nu.y - Rv - GAP] : [nu.x - 0.707 * Rv - 1.8, nu.y - 0.707 * Rv - 1.8];
    const p1 = [nu.x + 14, nu.y - Rv - H / 0.75], p2 = [nu.x - 14, nu.y - Rv - H / 0.75];
    dir = unit(tip[0] - p2[0], tip[1] - p2[1]);
    const p3 = [tip[0] - dir[0] * head.len, tip[1] - dir[1] * head.len];
    segs = [[p0, p1, p2, p3]];
    const apex = cubicAt(segs[0], 0.5);
    labelAt = [{ x: r2(apex[0]), y: r2(apex[1] - 18), place: "above" }];
    if (stutter && !onPath) throw new Error(`layout: stuttering edge ${rec.id} is not on the path`);
  }
  if (!labelAt) labelAt = [0.5, 0.38, 0.62].map((t) => { const p = pointOn(segs, t); return { x: r2(p[0]), y: r2(p[1]), place: "mid" }; });

  return {
    id: rec.id, from: nu.key, to: nv.key, cls: rec.cls, acts: rec.acts.slice(), label: rec.label,
    onPath, lasso: onPath && (shape === "under" || shape === "arch" || shape === "reverse"), stutter: rec.id.endsWith("-stutter"), shape,
    d: pathD(segs), pts: samplePath(segs, 32),
    head: { x: r2(tip[0]), y: r2(tip[1]), angle: r2(Math.atan2(dir[1], dir[0]) * 180 / Math.PI), len: head.len, wid: head.wid },
    labelAt,
    segs,
  };
}

function strip(e) { delete e.segs; return e; }

/** Routes a set of records with lanes for arch and under shapes; checks every curve against the node marks. */
function routeSet(C, recs, lane0) {
  const out = [];
  let archLane = lane0.arch, underLane = lane0.under;
  for (const rec of recs) {
    const nu = C.at.get(rec.u), nv = C.at.get(rec.v);
    if (!nu || !nv) throw new Error(`layout: edge ${rec.id} has an end that is not in the view`);
    const shape = shapeOf(C, rec, nu, nv);
    let e;
    if (shape === "arch") {
      let hit = null;
      for (let t = 0; t < LANES; t++) {
        e = routeRec(C, rec, (archLane + t) % LANES);
        hit = firstHit(C, e.segs, nu, nv);
        if (!hit) { archLane = (archLane + t + 1) % LANES; break; }
      }
      if (hit) throw new Error(`layout: edge ${rec.id} runs through node ${hit.key} in every lane`);
    } else {
      e = routeRec(C, rec, shape === "under" ? underLane % LANES : 0);
      if (shape === "under") underLane++;
      const hit = firstHit(C, e.segs, nu, nv);
      if (hit) throw new Error(`layout: edge ${rec.id} (${shape}) runs through node ${hit.key}`);
    }
    out.push(strip(e));
  }
  return { edges: out, lanes: { arch: archLane, under: underLane } };
}

// ------------------------------------------------------------------ assembling the result

const ANCHORS = {
  spine: ["S", "S2", "SE", "SW"],
  lassoTarget: ["SW", "S", "S2", "SE"],
  lassoSource: ["SE", "S", "S2", "SW"],
  leaf: ["E", "NE", "SE", "N", "S", "W"],
  first: ["N", "NE", "NW", "E", "S", "W"],
  other: ["N", "S", "NE", "SE", "NW", "SW", "E", "W"],
};

function finish(A, view, rowStep, hitR, nodes, layerX, chains, sweeps, added) {
  const C = routeCtx(A, nodes, layerX, rowStep, chains);
  const hasSpine = C.hasSpine;
  const nodeAt = new Map();
  nodes.forEach((nd, i) => {
    if (nodeAt.has(nd.key)) throw new Error(`layout: node ${nd.key} appears twice`);
    nodeAt.set(nd.key, i);
    nd.hiddenCounts = { back: 0, same: 0, self: 0, cross: 0 };
  });

  // Default-visible and hidden edges among the shown nodes.
  const vis = [], hidden = new Map(), byAction = new Map();
  const addHidden = (key, id) => { if (!hidden.has(key)) hidden.set(key, []); hidden.get(key).push(id); };
  for (const rec of A.pairs) {
    const a = C.at.get(rec.u), b = C.at.get(rec.v);
    if (!a || !b) continue;
    for (const act of rec.acts) { if (!byAction.has(act)) byAction.set(act, []); byAction.get(act).push(rec.id); }
    if (rec.path && rec.label && !rec.acts.includes(rec.label) && rec.label !== "Stuttering") {
      if (!byAction.has(rec.label)) byAction.set(rec.label, []);
      byAction.get(rec.label).push(rec.id);
    }
    if (isDefault(rec, view)) { vis.push(rec); continue; }
    addHidden(a.key, rec.id);
    if (b !== a) addHidden(b.key, rec.id);
    const c = rec.cls === "long" ? "cross" : rec.cls === "tree" ? "cross" : rec.cls;
    a.hiddenCounts[c]++;
    if (b !== a) b.hiddenCounts[c]++;
  }

  // Lanes: path arcs under the spine by span ascending, then the rest in pair order.
  const underRecs = vis.filter((rec) => shapeOf(C, rec, C.at.get(rec.u), C.at.get(rec.v)) === "under");
  underRecs.sort((p, q) => (A.rank[p.u] - A.rank[p.v]) - (A.rank[q.u] - A.rank[q.v]) || A.pairAt.get(p.id) - A.pairAt.get(q.id));
  const underSet = new Set(underRecs);
  const routedUnder = routeSet(C, underRecs, { arch: 0, under: 0 });
  const routedRest = routeSet(C, vis.filter((rec) => !underSet.has(rec)), { arch: 0, under: 0 });
  const routed = new Map();
  for (const e of routedUnder.edges) routed.set(e.id, e);
  for (const e of routedRest.edges) routed.set(e.id, e);
  const edges = vis.map((rec) => routed.get(rec.id));
  const edgeAt = new Map(edges.map((e, i) => [e.id, i]));

  // Frontier, anchors, priority.
  const hasOut = new Set(), lassoSrc = new Set(), lassoDst = new Set();
  for (const e of edges) {
    if (e.from !== e.to) hasOut.add(e.from);
    if (e.onPath && (e.shape === "under" || e.shape === "arch")) { lassoSrc.add(e.from); lassoDst.add(e.to); }
  }
  const lastKey = A.path ? A.keyOf(A.path.states[A.path.states.length - 1]) : null;
  const firstKey = A.path ? A.keyOf(A.path.states[0]) : null;
  for (const nd of nodes) {
    let f = 0;
    if (!A.traceOnly) for (const v of forwardSuccessors(A, nd.index)) if (!C.at.has(v)) f++;
    nd.frontier = f;
    const leaf = !hasOut.has(nd.key);
    if (nd.onSpine) nd.anchors = (lassoDst.has(nd.key) ? ANCHORS.lassoTarget : lassoSrc.has(nd.key) ? ANCHORS.lassoSource : ANCHORS.spine).slice();
    else if (leaf) nd.anchors = ANCHORS.leaf.slice();
    else if (nd.order === 0) nd.anchors = ANCHORS.first.slice();
    else nd.anchors = ANCHORS.other.slice();
    nd.priority = nd.key === lastKey ? 0 : nd.key === firstKey ? 1 : nd.onPath ? 2 : nd.init ? 5 : leaf || nd.order === 0 ? 6 : 7;
  }

  // Bounds.
  const grow = (bx, x, y) => { if (x < bx.x0) bx.x0 = x; if (x > bx.x1) bx.x1 = x; if (y < bx.y0) bx.y0 = y; if (y > bx.y1) bx.y1 = y; };
  const bounds = { x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity };
  let pathBounds = A.path ? { x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity } : null;
  for (const nd of nodes) {
    const e = ext(nd);
    grow(bounds, nd.x - e.l, nd.y - e.u); grow(bounds, nd.x + e.r, nd.y + e.d);
    if (pathBounds && nd.onPath) { grow(pathBounds, nd.x - e.l, nd.y - e.u); grow(pathBounds, nd.x + e.r, nd.y + e.d); }
  }
  for (const e of edges) {
    const pb = pathBounds && e.onPath && e.shape !== "forward" && e.shape !== "long";
    for (let i = 0; i < e.pts.length; i += 2) { grow(bounds, e.pts[i], e.pts[i + 1]); if (pb) grow(pathBounds, e.pts[i], e.pts[i + 1]); }
    grow(bounds, e.head.x, e.head.y);
  }
  if (pathBounds && nodes.length > 1 && bounds.y0 < -rowStep / 2) grow(pathBounds, pathBounds.x0, -rowStep);
  for (const bx of pathBounds ? [bounds, pathBounds] : [bounds]) for (const k of ["x0", "y0", "x1", "y1"]) bx[k] = r2(bx[k]);

  // Statistics: crossings from the order of the ends in each layer gap.
  const gaps = layerX.map(() => []);
  const yKey = (v) => Math.round(v * 2);
  for (const rec of vis) {
    const a = C.at.get(rec.u), b = C.at.get(rec.v);
    if (b.rank <= a.rank) continue;
    const chain = chains.get(rec.id) || [];
    const ys = [a.y, ...chain.map((p) => p[1]), b.y];
    if (ys.length !== b.rank - a.rank + 1) {
      if (b.rank - a.rank === 1) throw new Error(`layout: edge ${rec.id} has a dummy chain it does not need`);
      continue;   // a long edge without dummies (added after the first layout): not part of the order statistics
    }
    for (let i = 0; i + 1 < ys.length; i++) gaps[a.rank + i].push({ y0: yKey(ys[i]) + (i > 0 ? 0.25 : 0), y1: yKey(ys[i + 1]) + (i + 2 < ys.length ? 0.25 : 0), path: !!rec.path });
  }
  let crossings = 0, pathCrossings = 0;
  for (const segs of gaps) {
    if (segs.length < 2) continue;
    const rankOf = (vals) => { const u = [...new Set(vals)].sort((p, q) => p - q); return new Map(u.map((v, i) => [v, i])); };
    const m0 = rankOf(segs.map((s) => s.y0)), m1 = rankOf(segs.map((s) => s.y1));
    crossings += countInversions(segs.map((s) => [m0.get(s.y0), m1.get(s.y1)]), m1.size);
    for (let i = 0; i < segs.length; i++) {
      if (!segs[i].path) continue;
      for (let j = 0; j < segs.length; j++) {
        if (j === i || (segs[j].path && j < i)) continue;
        if ((segs[i].y0 - segs[j].y0) * (segs[i].y1 - segs[j].y1) < 0) pathCrossings++;
      }
    }
  }
  let minGap = Infinity;
  for (let r = 0; r < C.byRank.length; r++) {
    const L = C.byRank[r];
    let right = 0;
    for (let i = 0; i < L.length; i++) {
      const e = ext(L[i]);
      if (e.r > right) right = e.r;
      if (i > 0) { const g = (L[i].y - e.u) - (L[i - 1].y + ext(L[i - 1]).d); if (g < minGap) minGap = g; }
    }
    if (r + 1 < C.byRank.length && L.length && C.byRank[r + 1].length) {
      let left = 0;
      for (const nd of C.byRank[r + 1]) left = Math.max(left, ext(nd).l);
      const g = layerX[r + 1] - layerX[r] - right - left;
      if (g < minGap) minGap = g;
    }
  }

  let captionRight = 0;
  const lastRank = layerX.length - 1;
  for (const nd of nodes) {
    if (nd.rank !== lastRank || hasOut.has(nd.key) || !nd.caption) continue;
    for (const line of nd.caption.one) captionRight = Math.max(captionRight, defaultMeasure(line, { size: CONST.CAPTION_FONT }));
  }

  return {
    version: 1, view, rowStep, layerX, spineY: hasSpine ? 0 : null,
    bounds, pathBounds, nodes, nodeAt, edges, edgeAt, hidden, byAction, added,
    stats: { crossings, pathCrossings, sweeps, minGap: r2(minGap), drawnEdges: edges.length, yMethod: "bk" },
    // Extra fields (not in plan 2.4).
    hitR, captionRight: r2(captionRight), chains,
  };
}

// ------------------------------------------------------------------ hidden edges on demand

export function routeEdges(layoutResult, analysis, edgeIds) {
  const L = layoutResult, A = analysis;
  const C = routeCtx(A, L.nodes, L.layerX, L.rowStep, L.chains);
  const ids = [...new Set(edgeIds)].sort();
  const recs = ids.map((id) => {
    const i = A.pairAt.get(id);
    if (i === undefined) throw new Error(`routeEdges: unknown edge ${id}`);
    return A.pairs[i];
  });
  let under = 0;
  for (const e of L.edges) if (e.shape === "under") under++;
  return routeSet(C, recs, { arch: 0, under }).edges;
}

// ------------------------------------------------------------------ in-place expansion (plan 4.8, 4.9)

function freeY(L, layerNodes, nd, want, hasSpine) {
  const half = L.rowStep / 2;
  const base = Math.round(want / half) * half;
  const wall = hasSpine ? -Math.max(L.rowStep, vrOf(nd) + CONST.R_PATH + MIN_GAP) : Infinity;
  const ok = (y) => {
    if (y > wall + 1e-9) return false;
    for (const o of layerNodes) if (Math.abs(y - o.y) < sepOf(L.rowStep, nd, o) - 1e-9) return false;
    return true;
  };
  for (let k = 0; k < 4 * (layerNodes.length + 4) + 4096; k++) {
    if (ok(base - k * half)) return base - k * half;     // ties go up
    if (k > 0 && ok(base + k * half)) return base + k * half;
  }
  throw new Error(`expand: no free row for node ${nd.key} in layer ${nd.rank}`);
}

/**
 * Adds the next batch of forward successors of stateId (or exactly the states in `only`) to the layout.
 * Existing nodes keep x and y. The input layout is not modified.
 */
export function expand(layoutResult, analysis, stateId, { measure = defaultMeasure, only = null } = {}) {
  const L = layoutResult, A = analysis;
  if (A.traceOnly) throw new Error("expand: a trace-only view has nothing to expand");
  const shown = new Set(L.nodes.map((nd) => nd.index));
  if (!shown.has(stateId)) throw new Error(`expand: state ${stateId} is not in the view`);
  const succ = forwardSuccessors(A, stateId).filter((v) => !shown.has(v));
  let batch;
  if (only) {
    for (const s of only) if (!succ.includes(s)) throw new Error(`expand: state ${s} is not a hidden forward successor of ${stateId}`);
    batch = [...new Set(only)].sort((a, b) => a - b);
  } else batch = succ.slice(0, CONST.EXPAND_BATCH);
  const nodes = L.nodes.map((nd) => ({ ...nd }));
  if (!batch.length) return finish(A, L.view, L.rowStep, L.hitR, nodes, L.layerX.slice(), L.chains, L.stats.sweeps, { nodes: [], edges: [] });
  const src = nodes.find((nd) => nd.index === stateId);
  const layerX = L.layerX.slice();
  const rank = src.rank + 1;
  if (rank >= layerX.length) layerX.push(layerX[layerX.length - 1] + CONST.LAYER_STEP);
  const layerNodes = nodes.filter((nd) => nd.rank === rank);
  for (const chain of L.chains.values()) for (const p of chain) if (p[0] === layerX[rank]) layerNodes.push({ y: p[1], w: 14, h: 14, init: false, stopBar: null, key: "dummy" });
  const addedKeys = [];
  for (const s of batch) {
    const nd = makeNode(A, L.view, s, measure, L.hitR);
    nd.x = layerX[rank];
    nd.y = freeY(L, layerNodes, nd, src.y, !!A.path);
    layerNodes.push(nd);
    nodes.push(nd);
    addedKeys.push(nd.key);
  }
  // Renumber the layer by y; no x or y of an existing node changes.
  const real = nodes.filter((nd) => nd.rank === rank).sort((a, b) => a.y - b.y);
  real.forEach((nd, i) => { nd.order = i; });
  nodes.sort((a, b) => a.rank - b.rank || a.order - b.order);
  const res = finish(A, L.view, L.rowStep, L.hitR, nodes, layerX, L.chains, L.stats.sweeps, { nodes: addedKeys, edges: [] });
  for (const e of res.edges) if (!L.edgeAt.has(e.id)) res.added.edges.push(e.id);
  return res;
}

/** Adds the BFS-parent chain of a state that is not shown, down to the first shown ancestor (plan 4.9). */
export function revealState(layoutResult, analysis, stateId, opts = {}) {
  const A = analysis;
  let L = layoutResult;
  const shown = new Set(L.nodes.map((nd) => nd.index));
  if (!(stateId >= 0 && stateId < A.n)) throw new Error(`revealState: state ${stateId} is outside the model`);
  const chain = [];
  for (let s = stateId; !shown.has(s); s = A.parent[s]) {
    if (A.parent[s] < 0) throw new Error(`revealState: state ${s} has no shown ancestor`);
    chain.unshift(s);
  }
  const added = { nodes: [], edges: [] };
  for (const s of chain) {
    L = expand(L, A, A.parent[s], { ...opts, only: [s] });
    added.nodes.push(...L.added.nodes);
    added.edges.push(...L.added.edges);
  }
  if (!chain.length) return { ...L, added };
  L.added = added;
  return L;
}
