// Camera math: tiers, first frame, fit, overscroll clamp, keep-in-view. Pure: no DOM.
// camera = { x, y, k }; screen = world * k + (x, y). viewport = { w, h } in CSS px.

export const ZOOM = { MIN: 0.15, MAX: 3, FIT_MIN: 0.005, FIT_MAX: 1.15 };

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export function tierOf(k) {
  return k < 0.45 ? "macro" : k < 0.85 ? "map" : "inspect";
}

function checkViewport(viewport) {
  if (!viewport || !(viewport.w > 0) || !(viewport.h > 0)) throw new Error("camera: viewport needs a positive w and h");
}

const leftOf = (nd) => nd.w / 2 + (nd.init ? 4 : 0);
const rightOf = (nd) => nd.w / 2 + (nd.init ? 4 : 0) + (nd.stopBar ? 7.5 : 0);
const vertOf = (nd) => { const v = nd.h / 2 + (nd.init ? 4 : 0); return nd.stopBar ? Math.max(v, 9) : v; };

/** Usable area after padding and the label allowances of plan 4.10. */
function area(layout, viewport, pad, tight = false) {
  const aL = 36, aT = 24, aB = layout.spineY === null ? 24 : 50;
  // tight: no room reserved for a caption right of the last layer (it then takes another anchor).
  const aR = Math.max(36, !tight && layout.captionRight > 0 ? Math.min(150, layout.captionRight) + 12 : 0);
  const w = Math.max(40, viewport.w - 2 * pad - aL - aR), h = Math.max(40, viewport.h - 2 * pad - aT - aB);
  // When the allowances do not fit, the area keeps its 40 px floor and is centred.
  const x0 = Math.min(pad + aL, (viewport.w - w) / 2), y0 = Math.min(pad + aT, (viewport.h - h) / 2);
  return { x0, y0, w, h, x1: x0 + w, y1: y0 + h, pad, aB };
}

function fitK(box, ar) {
  const bw = box.x1 - box.x0, bh = box.y1 - box.y0;
  return Math.min(bw > 0 ? ar.w / bw : Infinity, bh > 0 ? ar.h / bh : Infinity);
}

function centred(box, ar, k) {
  return {
    x: ar.x0 + ar.w / 2 - k * (box.x0 + box.x1) / 2,
    y: ar.y0 + ar.h / 2 - k * (box.y0 + box.y1) / 2,
    k,
  };
}

function nodeByKey(layout, key) {
  const i = layout.nodeAt.get(key);
  if (i === undefined) throw new Error(`camera: node ${key} is not in the layout`);
  return layout.nodes[i];
}

export function frameInitial(layout, viewport, { activeKey = null, hasTrace = layout.pathBounds !== null } = {}) {
  checkViewport(viewport);
  const P = viewport.w < 640 ? 24 : 48;
  let ar = area(layout, viewport, P);
  let kAll = fitK(layout.bounds, ar);
  if (kAll < 0.65) {
    const tight = area(layout, viewport, P, true);
    if (fitK(layout.bounds, tight) >= 0.65) { ar = tight; kAll = fitK(layout.bounds, tight); }
  }
  if (hasTrace && layout.pathBounds) {
    if (kAll >= 0.65) return { ...centred(layout.bounds, ar, Math.min(kAll, ZOOM.FIT_MAX)), rule: 1 };
    const pb = layout.pathBounds;
    for (const pa of [ar, area(layout, viewport, P, true)]) {
      const kPath = fitK(pb, pa);
      if (kPath < 0.65) continue;
      const k = Math.min(kPath, ZOOM.FIT_MAX);
      // The path box sits low: pathBounds already holds the lasso and its label room, so below it only the
      // bottom overlay row (pill, controls; 36 px) and half the padding are kept, and the rest goes to the canopy.
      return { x: pa.x0 + pa.w / 2 - k * (pb.x0 + pb.x1) / 2, y: viewport.h - P / 2 - 36 - k * pb.y1, k, rule: 2 };
    }
    // Rule 3: the active step at the left inset, the path running off the right edge between two steps.
    let active = activeKey !== null ? nodeByKey(layout, activeKey) : null;
    if (!active) active = layout.nodes.find((nd) => nd.steps.includes(1)) || layout.nodes[0];
    const r = active.rank, X = layout.layerX;
    const pitch = r + 1 < X.length ? X[r + 1] - X[r] : r > 0 ? X[r] - X[r - 1] : 148;
    const usable = viewport.w - P;
    const m = Math.max(1, Math.round(usable / (0.85 * pitch) - 0.5));
    let k = clamp(usable / ((m + 0.5) * pitch), 0.65, 1.0);
    const leftWorld = active.x - leftOf(active);
    const straddles = (kk) => {
      const edge = (viewport.w - P) / kk + leftWorld;        // world x of the right viewport edge
      for (const nd of layout.nodes) {
        if (!nd.onPath) continue;
        if (nd.x - leftOf(nd) - 4 < edge && nd.x + rightOf(nd) + 4 > edge) return true;
      }
      return false;
    };
    if (straddles(k)) {
      // Layer steps differ when captions widen them: nudge k until the edge falls between two steps.
      let found = false;
      for (let d = 0.005; d <= 0.35 && !found; d += 0.005) {
        for (const kk of [k - d, k + d]) {
          if (kk >= 0.65 && kk <= 1.0 && !straddles(kk)) { k = kk; found = true; break; }
        }
      }
    }
    const above = layout.bounds.y0 < -layout.rowStep / 2;
    return { x: P - k * leftWorld, y: (above ? 0.62 : 0.5) * viewport.h, k, rule: 3 };
  }
  if (kAll >= 0.65) return { ...centred(layout.bounds, ar, Math.min(kAll, ZOOM.FIT_MAX)), rule: 4 };
  // Rule 5: Init and the first two depths at the left inset.
  const box = { x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity };
  let init = null;
  for (const nd of layout.nodes) {
    if (nd.rank > 2) continue;
    if (nd.init && (!init || nd.order < init.order)) init = nd;
    box.x0 = Math.min(box.x0, nd.x - leftOf(nd)); box.x1 = Math.max(box.x1, nd.x + rightOf(nd));
    box.y0 = Math.min(box.y0, nd.y - vertOf(nd)); box.y1 = Math.max(box.y1, nd.y + vertOf(nd));
  }
  if (!init) init = layout.nodes[0];
  const k = clamp(fitK(box, ar), 0.75, 1.05);
  let y = viewport.h / 2 - k * (box.y0 + box.y1) / 2;
  const iy = init.y * k + y, inset = P + vertOf(init) * k;
  if (iy < inset) y += inset - iy;
  else if (iy > viewport.h - inset) y -= iy - (viewport.h - inset);
  return { x: P - k * (init.x - leftOf(init)), y, k, rule: 5 };
}

export function frameFit(layout, viewport) {
  checkViewport(viewport);
  const ar = area(layout, viewport, viewport.w < 640 ? 20 : 36);
  const k = clamp(fitK(layout.bounds, ar), ZOOM.FIT_MIN, ZOOM.FIT_MAX);
  return centred(layout.bounds, ar, k);
}

/**
 * Keeps k in the zoom range and the drawing within 65 % overscroll. The lower zoom bound is ZOOM.MIN,
 * or the fit zoom of this layout when that is smaller (so a fitted long trace is not pushed back in).
 */
export function clampCamera(camera, layout, viewport) {
  checkViewport(viewport);
  const kMin = Math.min(ZOOM.MIN, frameFit(layout, viewport).k);
  const k = clamp(camera.k, kMin, ZOOM.MAX);
  let { x, y } = camera;
  if (k !== camera.k) {
    // Keep the world point at the viewport centre where it is.
    x = viewport.w / 2 - ((viewport.w / 2 - camera.x) / camera.k) * k;
    y = viewport.h / 2 - ((viewport.h / 2 - camera.y) / camera.k) * k;
  }
  const b = layout.bounds;
  x = clamp(x, 0.35 * viewport.w - b.x1 * k, 0.65 * viewport.w - b.x0 * k);
  y = clamp(y, 0.35 * viewport.h - b.y1 * k, 0.65 * viewport.h - b.y0 * k);
  return { x, y, k };
}

/** The smallest translation that puts the nodes inside the viewport inset; null when they already are. */
export function ensureVisible(camera, layout, viewport, keys, inset = 36) {
  checkViewport(viewport);
  if (!keys || !keys.length) return null;
  const k = camera.k;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  const boxOf = (nd) => ({
    x0: (nd.x - leftOf(nd)) * k + camera.x, x1: (nd.x + rightOf(nd)) * k + camera.x,
    y0: (nd.y - vertOf(nd)) * k + camera.y, y1: (nd.y + vertOf(nd)) * k + camera.y,
  });
  for (const key of keys) {
    const b = boxOf(nodeByKey(layout, key));
    x0 = Math.min(x0, b.x0); x1 = Math.max(x1, b.x1); y0 = Math.min(y0, b.y0); y1 = Math.max(y1, b.y1);
  }
  const first = boxOf(nodeByKey(layout, keys[0]));
  const axis = (lo, hi, flo, fhi, size) => {
    const a = inset, b = size - inset;
    if (hi - lo > b - a) { lo = flo; hi = fhi; }           // the set does not fit: keep the first node in view
    if (lo < a) return a - lo;
    if (hi > b) return b - hi;
    return 0;
  };
  const dx = axis(x0, x1, first.x0, first.x1, viewport.w), dy = axis(y0, y1, first.y0, first.y1, viewport.h);
  if (dx === 0 && dy === 0) return null;
  return { x: camera.x + dx, y: camera.y + dy, k };
}
