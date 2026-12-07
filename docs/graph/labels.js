// Caption and edge-label placement in screen space. Pure: no DOM.
//
// Coordinates: every x, y and bbox in the result is in label-layer px, that is screen px relative to the
// svg minus the camera translate (the label group is translated by camera.x, camera.y and not scaled).
// A world point (wx, wy) is at (wx * k, wy * k) in this space. Text is 11 px with a 14 px line; `y` is the
// baseline of the first line, further lines follow at y + 14 * i.

import { rectsOverlap, polylineHitsRect } from "./geom.js";
import { CONST, defaultMeasure } from "./layout.js";

export const BUDGET = { macro: 12, map: 50, inspect: 60 };

const EDGE_CAP = 40, LINE = CONST.CAPTION_LINE, ASC = 10.5, PAD = 4, INSET = 2, MARK_GROW = 2, CELL = 64;
const LABEL_GAP = 10;   // min horizontal space between two labels, so neighbours on one line never read as one phrase
const MID_OFF = 4;      // a "mid" edge label sits this far above or below its own curve, never on it
const GAP = 7;          // mark edge to caption

class Grid {
  constructor() { this.cells = new Map(); }
  add(rect) {
    for (let cx = Math.floor(rect.x0 / CELL); cx <= Math.floor(rect.x1 / CELL); cx++) {
      for (let cy = Math.floor(rect.y0 / CELL); cy <= Math.floor(rect.y1 / CELL); cy++) {
        const key = cx * 65536 + cy;
        let list = this.cells.get(key);
        if (!list) { list = []; this.cells.set(key, list); }
        list.push(rect);
      }
    }
  }
  /** First stored rect that overlaps `rect` grown by pad and passes `accept`, or null. */
  hit(rect, pad, accept) {
    for (let cx = Math.floor((rect.x0 - pad) / CELL); cx <= Math.floor((rect.x1 + pad) / CELL); cx++) {
      for (let cy = Math.floor((rect.y0 - pad) / CELL); cy <= Math.floor((rect.y1 + pad) / CELL); cy++) {
        const list = this.cells.get(cx * 65536 + cy);
        if (!list) continue;
        for (const o of list) if (rectsOverlap(rect, o, pad) && (!accept || accept(o))) return o;
      }
    }
    return null;
  }
}

const edgeBoxes = new WeakMap();
function worldBox(e) {
  let b = edgeBoxes.get(e);
  if (!b) {
    b = { x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity };
    for (let i = 0; i < e.pts.length; i += 2) {
      if (e.pts[i] < b.x0) b.x0 = e.pts[i]; if (e.pts[i] > b.x1) b.x1 = e.pts[i];
      if (e.pts[i + 1] < b.y0) b.y0 = e.pts[i + 1]; if (e.pts[i + 1] > b.y1) b.y1 = e.pts[i + 1];
    }
    edgeBoxes.set(e, b);
  }
  return b;
}

function nodeCandidate(nd, anchor, w, hgt, k) {
  const cx = nd.x * k, cy = nd.y * k, ring = nd.init ? CONST.INIT_RING : 0;
  const gl = (nd.w / 2 + ring) * k + GAP, gr = (nd.w / 2 + ring + (nd.stopBar ? 7.5 : 0)) * k + GAP;
  const gv = Math.max(nd.h / 2 + ring, nd.stopBar ? 9 : 0) * k + GAP;
  let x0, y0, ta, tx;
  switch (anchor) {
    case "S": x0 = cx - w / 2; y0 = cy + gv; ta = "middle"; tx = cx; break;
    case "S2": x0 = cx - w / 2; y0 = cy + gv + hgt + 6; ta = "middle"; tx = cx; break;
    case "N": x0 = cx - w / 2; y0 = cy - gv - hgt; ta = "middle"; tx = cx; break;
    case "E": x0 = cx + gr; y0 = cy - hgt / 2; ta = "start"; tx = x0; break;
    case "W": x0 = cx - gl - w; y0 = cy - hgt / 2; ta = "end"; tx = x0 + w; break;
    case "NE": x0 = cx + 0.8 * gr; y0 = cy - 0.8 * gv - hgt; ta = "start"; tx = x0; break;
    case "SE": x0 = cx + 0.8 * gr; y0 = cy + 0.8 * gv; ta = "start"; tx = x0; break;
    case "NW": x0 = cx - 0.8 * gl - w; y0 = cy - 0.8 * gv - hgt; ta = "end"; tx = x0 + w; break;
    case "SW": x0 = cx - 0.8 * gl - w; y0 = cy + 0.8 * gv; ta = "end"; tx = x0 + w; break;
    default: throw new Error(`placeLabels: unknown anchor ${anchor} on node ${nd.key}`);
  }
  return { anchor, x: tx, y: y0 + ASC, textAnchor: ta, bbox: { x0, y0, x1: x0 + w, y1: y0 + hgt } };
}

function edgeCandidate(at, i, w, k) {
  // labelAt is given at zoom 1; the 18 px (above) and 14 px (below) offsets stay constant on screen.
  const cx = at.x * k;
  const cy = at.place === "above" ? (at.y + 18) * k - 18 : at.place === "below" ? (at.y - 14) * k + 14 : at.y * k;
  const y0 = cy - LINE / 2;
  return { anchor: `${at.place}${i}`, x: cx, y: y0 + ASC, textAnchor: "middle", bbox: { x0: cx - w / 2, y0, x1: cx + w / 2, y1: y0 + LINE } };
}

// A "mid" candidate is a point on the curve itself. Text centred there is struck through by its own edge,
// so it becomes two candidates: the box just above the point and the box just below it. These are tested
// against their own edge as well (selfTest).
function edgeCandidates(at, i, w, k) {
  if (at.place !== "mid") return [edgeCandidate(at, i, w, k)];
  const cx = at.x * k, cy = at.y * k;
  const mk = (name, y0) => ({ anchor: `${name}${i}`, x: cx, y: y0 + ASC, textAnchor: "middle", selfTest: true, bbox: { x0: cx - w / 2, y0, x1: cx + w / 2, y1: y0 + LINE } });
  return [mk("midA", cy - MID_OFF - LINE), mk("midB", cy + MID_OFF)];
}

export function placeLabels({ camera, viewport, tier, layout, extraEdges = [], state = {}, obstacles = null, previous = null, measure = defaultMeasure }) {
  if (!camera || !(camera.k > 0)) throw new Error("placeLabels: camera needs a positive k");
  if (!viewport || !(viewport.w > 0) || !(viewport.h > 0)) throw new Error("placeLabels: viewport needs a positive w and h");
  if (!(tier in BUDGET)) throw new Error(`placeLabels: unknown tier ${tier}`);
  const k = camera.k;
  const selectedKey = state.selectedKey === undefined ? null : state.selectedKey;
  const neighbourKeys = state.neighbourKeys || new Set(), walkedKeys = state.walkedKeys || new Set();
  const highlight = state.highlightEdgeIds || new Set();
  const prev = previous || new Map();

  // The viewport in label-layer px.
  const view = { x0: -camera.x, y0: -camera.y, x1: viewport.w - camera.x, y1: viewport.h - camera.y };
  const inner = { x0: view.x0 + INSET, y0: view.y0 + INSET, x1: view.x1 - INSET, y1: view.y1 - INSET };
  const inView = (x, y) => x >= view.x0 && x <= view.x1 && y >= view.y0 && y <= view.y1;

  // Node marks on screen.
  const marks = new Grid();
  for (const nd of layout.nodes) {
    const ring = nd.init ? CONST.INIT_RING : 0;
    const hw = (nd.w / 2 + ring) * k, hv = Math.max(nd.h / 2 + ring, nd.stopBar ? 9 : 0) * k;
    const box = { x0: nd.x * k - hw, y0: nd.y * k - hv, x1: nd.x * k + hw + (nd.stopBar ? 7.5 * k : 0), y1: nd.y * k + hv, key: nd.key };
    if (box.x1 < view.x0 - 80 || box.x0 > view.x1 + 80 || box.y1 < view.y0 - 80 || box.y0 > view.y1 + 80) continue;
    marks.add(box);
  }
  const over = obstacles && obstacles.rects ? obstacles.rects.map((r) => ({ x0: r.x0 - camera.x, y0: r.y0 - camera.y, x1: r.x1 - camera.x, y1: r.y1 - camera.y })) : [];
  const allEdges = extraEdges.length ? layout.edges.concat(extraEdges) : layout.edges;
  const arcs = allEdges.filter((e) => e.shape === "under" || (e.onPath && (e.shape === "arch" || e.shape === "reverse" || e.shape === "self")));
  const placedGrid = new Grid();

  const toWorld = (b, pad) => ({ x0: (b.x0 - pad) / k, y0: (b.y0 - pad) / k, x1: (b.x1 + pad) / k, y1: (b.y1 + pad) / k });
  const curveHits = (edges, b, pad, skipId) => {
    const wb = toWorld(b, pad);
    for (const e of edges) {
      if (e.id === skipId) continue;
      if (!rectsOverlap(wb, worldBox(e))) continue;
      if (polylineHitsRect(e.pts, wb)) return true;
    }
    return false;
  };
  const rejected = (c, ownKey, ownEdgeId) => {
    const b = c.bbox;
    if (b.x0 - PAD < inner.x0 || b.y0 - PAD < inner.y0 || b.x1 + PAD > inner.x1 || b.y1 + PAD > inner.y1) return true;      // (a)
    if (marks.hit(b, PAD + MARK_GROW, (o) => o.key !== ownKey)) return true;                                              // (b) other marks
    if (ownKey !== null && marks.hit(b, MARK_GROW, (o) => o.key === ownKey)) return true;                                 // (b) own mark
    // (c) other labels: LABEL_GAP apart side by side, PAD apart above and below (a second caption row, S2,
    // sits 6 px under the first one).
    if (placedGrid.hit({ x0: b.x0 - (LABEL_GAP - PAD), y0: b.y0, x1: b.x1 + (LABEL_GAP - PAD), y1: b.y1 }, PAD, null)) return true;
    if (curveHits(arcs, b, PAD, ownEdgeId)) return true;                                                                  // (d)
    for (const o of over) if (rectsOverlap(b, o, PAD)) return true;                                                       // (e)
    return false;
  };
  // allowCross: when every free candidate has an edge through it, place the first one anyway (only for the
  // counterexample and the selected node, which must always be named); everything else is left unlabelled
  // rather than drawn struck through by a line.
  const choose = (cands, ownKey, ownEdgeId, allowCross) => {
    let firstOk = null;
    for (const c of cands) {
      if (rejected(c, ownKey, ownEdgeId)) continue;
      if (!curveHits(allEdges, c.bbox, 0, c.selfTest ? null : ownEdgeId)) return c;
      if (!firstOk) firstOk = c;
    }
    return allowCross ? firstOk : null;
  };

  const out = [];
  const doneNodes = new Set(), doneEdges = new Set();
  let captions = 0, edgeLabels = 0;
  const budget = BUDGET[tier];

  const placeNode = (nd, dyn) => {
    if (!nd || doneNodes.has(nd.key)) return;
    doneNodes.add(nd.key);
    if (!nd.caption || captions >= budget) return;
    if (tier === "macro" && ![0, 1, 3, 5].includes(dyn)) return;
    if (!inView(nd.x * k, nd.y * k)) return;
    const lines = tier === "inspect" ? nd.caption.two : nd.caption.one;
    if (!lines.length) return;
    const strong = nd.key === selectedKey || nd.priority === 0;
    let w = 0;
    for (const line of lines) w = Math.max(w, measure(line, { size: CONST.CAPTION_FONT, weight: strong ? 600 : 400 }));
    const id = `n:${nd.key}`, hgt = lines.length * LINE;
    const names = nd.anchors.slice();
    const sticky = prev.get(id);
    if (sticky !== undefined && names.includes(sticky)) { names.splice(names.indexOf(sticky), 1); names.unshift(sticky); }
    const c = choose(names.map((a) => nodeCandidate(nd, a, w, hgt, k)), nd.key, null, nd.onPath || nd.key === selectedKey);
    if (!c) return;
    placedGrid.add(c.bbox);
    captions++;
    out.push({ id, kind: "node", key: nd.key, x: c.x, y: c.y, textAnchor: c.textAnchor, lines: lines.slice(), anchor: c.anchor, bbox: c.bbox, accent: nd.onPath, strong });
  };
  const placeEdge = (e) => {
    if (!e || doneEdges.has(e.id)) return;
    doneEdges.add(e.id);
    if (!e.label || tier === "macro" || edgeLabels >= EDGE_CAP) return;
    const w = measure(e.label, { size: CONST.EDGE_LABEL_FONT, weight: e.onPath ? 600 : 400 });
    const id = `e:${e.id}`;
    let cands = e.labelAt.flatMap((at, i) => edgeCandidates(at, i, w, k));
    const sticky = prev.get(id);
    if (sticky !== undefined) cands = cands.filter((c) => c.anchor === sticky).concat(cands.filter((c) => c.anchor !== sticky));
    const c = choose(cands, null, e.id, e.onPath);
    if (!c) return;
    placedGrid.add(c.bbox);
    edgeLabels++;
    out.push({ id, kind: "edge", key: e.id, x: c.x, y: c.y, textAnchor: c.textAnchor, lines: [e.label], anchor: c.anchor, bbox: c.bbox, accent: e.onPath, strong: e.onPath });
  };
  const nodeOf = (key) => { const i = layout.nodeAt.get(key); return i === undefined ? null : layout.nodes[i]; };
  const byRank = (a, b) => a.rank - b.rank || a.order - b.order;

  // 1. path node captions: last step, first step, the others in step order.
  const pathNodes = layout.nodes.filter((nd) => nd.onPath).sort((a, b) => a.priority - b.priority || a.steps[0] - b.steps[0]);
  for (const nd of pathNodes) placeNode(nd, nd.priority);
  // 2. path edge labels.
  for (const e of layout.edges) if (e.onPath) placeEdge(e);
  // 3. selected node, 4. its incident edges.
  if (selectedKey !== null) {
    placeNode(nodeOf(selectedKey), 3);
    for (const e of allEdges) if (e.from === selectedKey || e.to === selectedKey) placeEdge(e);
  }
  // 5. highlighted action.
  if (highlight.size) for (const e of allEdges) if (highlight.has(e.id)) placeEdge(e);
  // 6. neighbours of the selected node.
  for (const nd of [...neighbourKeys].map(nodeOf).filter(Boolean).sort(byRank)) placeNode(nd, 4);
  // 7. init, 8. walked.
  for (const nd of layout.nodes) if (nd.init) placeNode(nd, 5);
  for (const key of walkedKeys) placeNode(nodeOf(key), 5);
  // 9. the rest by static priority.
  for (const nd of layout.nodes.filter((n) => !doneNodes.has(n.key)).sort((a, b) => a.priority - b.priority || byRank(a, b))) placeNode(nd, nd.priority);
  // 10. tree-edge labels on tiny graphs.
  if (state.tinyGraph && tier === "inspect") for (const e of layout.edges) placeEdge(e);
  return out;
}
