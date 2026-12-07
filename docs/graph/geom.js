// Plane geometry for the graph layout. Pure: no DOM, runs in Node and in the browser.
// A cubic is [[x, y], [x, y], [x, y], [x, y]]. A polyline is a flat Float64Array x0, y0, x1, y1, ...

export function cubicAt(p, t) {
  const m = 1 - t, a = m * m * m, b = 3 * m * m * t, c = 3 * m * t * t, d = t * t * t;
  return [a * p[0][0] + b * p[1][0] + c * p[2][0] + d * p[3][0], a * p[0][1] + b * p[1][1] + c * p[2][1] + d * p[3][1]];
}

/** n + 1 points along the segments, spread by segment length (each segment gets its share, even in t inside it). */
export function samplePath(segments, n = 32) {
  if (!segments.length) throw new Error("samplePath: no segments");
  const out = new Float64Array((n + 1) * 2), S = segments.length;
  const cum = [0];
  for (const seg of segments) {
    let len = 0, px = seg[0][0], py = seg[0][1];
    for (let i = 1; i <= 8; i++) { const q = cubicAt(seg, i / 8); len += Math.hypot(q[0] - px, q[1] - py); px = q[0]; py = q[1]; }
    cum.push(cum[cum.length - 1] + len);
  }
  const total = cum[S];
  let s = 0;
  for (let i = 0; i <= n; i++) {
    const g = total > 0 ? (i / n) * total : 0;
    while (s < S - 1 && g > cum[s + 1]) s++;
    const len = cum[s + 1] - cum[s];
    const pt = cubicAt(segments[s], i === n ? 1 : len > 0 ? Math.min(1, (g - cum[s]) / len) : 0);
    out[i * 2] = pt[0]; out[i * 2 + 1] = pt[1];
  }
  if (S > 1) { const last = segments[S - 1][3]; out[n * 2] = last[0]; out[n * 2 + 1] = last[1]; }
  return out;
}

const f2 = (v) => {
  const r = Math.round(v * 100) / 100;
  return Object.is(r, -0) ? "0" : String(r);
};

export function pathD(segments) {
  if (!segments.length) throw new Error("pathD: no segments");
  let d = `M${f2(segments[0][0][0])} ${f2(segments[0][0][1])}`;
  for (const s of segments) d += ` C${f2(s[1][0])} ${f2(s[1][1])} ${f2(s[2][0])} ${f2(s[2][1])} ${f2(s[3][0])} ${f2(s[3][1])}`;
  return d;
}

function segPointDist2(ax, ay, bx, by, px, py) {
  const dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy;
  let t = l2 === 0 ? 0 : ((px - ax) * dx + (py - ay) * dy) / l2;
  if (t < 0) t = 0; else if (t > 1) t = 1;
  const qx = ax + t * dx - px, qy = ay + t * dy - py;
  return qx * qx + qy * qy;
}

export function polylineHitsCircle(pts, cx, cy, r) {
  const r2 = r * r, n = pts.length / 2;
  if (n === 1) return (pts[0] - cx) ** 2 + (pts[1] - cy) ** 2 <= r2;
  for (let i = 0; i + 1 < n; i++) {
    if (segPointDist2(pts[i * 2], pts[i * 2 + 1], pts[i * 2 + 2], pts[i * 2 + 3], cx, cy) <= r2) return true;
  }
  return false;
}

function segHitsRect(ax, ay, bx, by, r) {
  // Liang-Barsky clip of the segment against the rect.
  let t0 = 0, t1 = 1;
  const dx = bx - ax, dy = by - ay;
  const p = [-dx, dx, -dy, dy], q = [ax - r.x0, r.x1 - ax, ay - r.y0, r.y1 - ay];
  for (let i = 0; i < 4; i++) {
    if (p[i] === 0) { if (q[i] < 0) return false; continue; }
    const t = q[i] / p[i];
    if (p[i] < 0) { if (t > t1) return false; if (t > t0) t0 = t; }
    else { if (t < t0) return false; if (t < t1) t1 = t; }
  }
  return true;
}

export function polylineHitsRect(pts, rect) {
  const n = pts.length / 2;
  if (n === 1) return pts[0] >= rect.x0 && pts[0] <= rect.x1 && pts[1] >= rect.y0 && pts[1] <= rect.y1;
  for (let i = 0; i + 1 < n; i++) {
    if (segHitsRect(pts[i * 2], pts[i * 2 + 1], pts[i * 2 + 2], pts[i * 2 + 3], rect)) return true;
  }
  return false;
}

/** Proper crossings between two polylines. angle is the acute angle in degrees, 0..90. */
export function polylineCrossings(a, b) {
  const out = [], na = a.length / 2, nb = b.length / 2;
  for (let i = 0; i + 1 < na; i++) {
    const x1 = a[i * 2], y1 = a[i * 2 + 1], x2 = a[i * 2 + 2], y2 = a[i * 2 + 3];
    const lox = Math.min(x1, x2), hix = Math.max(x1, x2), loy = Math.min(y1, y2), hiy = Math.max(y1, y2);
    for (let j = 0; j + 1 < nb; j++) {
      const x3 = b[j * 2], y3 = b[j * 2 + 1], x4 = b[j * 2 + 2], y4 = b[j * 2 + 3];
      if (Math.max(x3, x4) < lox || Math.min(x3, x4) > hix || Math.max(y3, y4) < loy || Math.min(y3, y4) > hiy) continue;
      const d = (x2 - x1) * (y4 - y3) - (y2 - y1) * (x4 - x3);
      if (Math.abs(d) < 1e-12) continue;
      const u = ((x3 - x1) * (y4 - y3) - (y3 - y1) * (x4 - x3)) / d;
      const w = ((x3 - x1) * (y2 - y1) - (y3 - y1) * (x2 - x1)) / d;
      if (u >= 0 && u < 1 && w >= 0 && w < 1) {
        let ang = Math.abs(Math.atan2(y2 - y1, x2 - x1) - Math.atan2(y4 - y3, x4 - x3)) * 180 / Math.PI;
        if (ang > 180) ang = 360 - ang;
        if (ang > 90) ang = 180 - ang;
        out.push({ x: x1 + u * (x2 - x1), y: y1 + u * (y2 - y1), angle: ang });
      }
    }
  }
  return out;
}

export function rectsOverlap(a, b, pad = 0) {
  return a.x0 - pad < b.x1 && a.x1 + pad > b.x0 && a.y0 - pad < b.y1 && a.y1 + pad > b.y0;
}

/**
 * Crossings between two layers. pairs = [[positionInFirstLayer, positionInSecondLayer], ...],
 * m = size of the second layer. Edges that share an end do not count. Fenwick tree, O(E log m).
 */
export function countInversions(pairs, m) {
  const es = pairs.slice().sort((p, q) => p[0] - q[0] || p[1] - q[1]);
  const bit = new Int32Array(m + 1);
  let c = 0;
  for (let i = es.length - 1; i >= 0; i--) {
    const q = es[i][1];
    if (q < 0 || q >= m) throw new Error(`countInversions: position ${q} outside 0..${m - 1}`);
    for (let x = q; x > 0; x -= x & -x) c += bit[x];
    for (let x = q + 1; x <= m; x += x & -x) bit[x]++;
  }
  return c;
}
