// Brandes-Koepf coordinate assignment with the corrections of Brandes, Walter, Zink (arXiv 2008.01252):
// Alg. 3a (place the whole block) and the appendix variant of Alg. 3b (class offsets through neighborings).
// Pure: no DOM. Used only by layout.js.
//
// Terms: a "layer" is a rank (a column on screen), the coordinate computed here is y on screen,
// position 0 of a layer is its top node. "prev"/"next" are neighbours in the layer before / after.

const key = (a, b, V) => (a < b ? a * V + b : b * V + a);

/**
 * input = {
 *   layers: number[][]            vertex ids per layer in final order, ids are 0..V-1
 *   prev: number[][], next: number[][]   neighbours in the layer before / after
 *   delta(u, v): number           minimum distance between u and the node right after it in its layer, v
 *   spine: number[] | null        one vertex per layer (the last one of that layer), forced into one straight block
 *   dummy: Uint8Array | null      1 = dummy of a long edge (an edge between two dummies is an inner segment)
 *   name(v): string               used in error messages
 * }
 * Returns Float64Array of coordinates. With a spine the spine is at 0 and every other vertex is above it (negative).
 * Without a spine the smallest coordinate is 0.
 */
function prepare(input) {
  const { layers, prev, next, delta } = input;
  const spine = input.spine || null, dummy = input.dummy || null;
  const name = input.name || ((v) => `vertex ${v}`);
  const h = layers.length;
  let V = 0;
  for (const L of layers) V += L.length;
  if (V === 0) throw new Error("bk: no vertices");
  const layerOf = new Int32Array(V).fill(-1), pos0 = new Int32Array(V);
  for (let i = 0; i < h; i++) {
    if (!layers[i].length) throw new Error(`bk: layer ${i} is empty`);
    layers[i].forEach((v, j) => {
      if (v < 0 || v >= V || layerOf[v] !== -1) throw new Error(`bk: bad or repeated vertex id ${v} in layer ${i}`);
      layerOf[v] = i; pos0[v] = j;
    });
  }
  const isSpine = new Uint8Array(V);
  if (spine) {
    if (spine.length !== h) throw new Error("bk: spine needs one vertex per layer");
    for (let i = 0; i < h; i++) {
      const s = spine[i];
      if (layerOf[s] !== i || pos0[s] !== layers[i].length - 1) throw new Error(`bk: spine ${name(s)} is not the last node of layer ${i}`);
      isSpine[s] = 1;
    }
  }

  // Step 1: type 1 conflicts. A non-inner edge that crosses an inner segment is marked.
  const marked = new Set();
  const innerSeg = (u, v) => (dummy && dummy[u] && dummy[v]) || (isSpine[u] && isSpine[v]);
  if (dummy && dummy.some((d) => d)) {
    for (let i = 0; i + 1 < h; i++) {
      const inner = [], other = [];
      for (const u of layers[i]) for (const v of next[u]) (innerSeg(u, v) ? inner : other).push([u, v]);
      if (spine) inner.push([spine[i], spine[i + 1]]);
      for (const [a, b] of other) {
        for (const [c, d] of inner) {
          if ((pos0[a] - pos0[c]) * (pos0[b] - pos0[d]) < 0) { marked.add(key(a, b, V)); break; }
        }
      }
    }
  }

  const run = (down, ascending) => {
    // Layers in processing order, each in processing direction.
    const Ls = [];
    for (let i = 0; i < h; i++) {
      const L = layers[down ? i : h - 1 - i];
      Ls.push(ascending ? L : L.slice().reverse());
    }
    const pos = new Int32Array(V), lay = new Int32Array(V);
    Ls.forEach((L, i) => L.forEach((v, j) => { pos[v] = j; lay[v] = i; }));
    const neigh = down ? prev : next;
    const sp = spine ? (down ? spine : spine.slice().reverse()) : null;

    // Step 2: vertical alignment.
    const root = new Int32Array(V), align = new Int32Array(V);
    for (let v = 0; v < V; v++) { root[v] = v; align[v] = v; }
    for (let i = 1; i < h; i++) {
      let r = -1;
      for (const v of Ls[i]) {
        if (isSpine[v]) {
          const u = sp[i - 1];
          if (align[u] !== root[u]) throw new Error(`bk: spine ${name(u)} was aligned with a non-spine node`);
          align[u] = v; root[v] = root[u]; align[v] = root[v]; r = pos[u];
          continue;
        }
        const ns = neigh[v];
        const d = ns.length;
        if (d === 0) continue;
        const sorted = d === 1 ? ns : ns.slice().sort((a, b) => pos[a] - pos[b]);
        const lo = Math.floor((d - 1) / 2), hi = Math.ceil((d - 1) / 2);
        for (let m = lo; m <= hi; m++) {
          const u = sorted[m];
          if (align[v] === v && !isSpine[u] && !marked.has(key(u, v, V)) && r < pos[u]) {
            align[u] = v; root[v] = root[u]; align[v] = root[v]; r = pos[u];
          }
        }
      }
    }

    // Step 3: place blocks (Alg. 3a), with an explicit stack.
    const sink = new Int32Array(V), x = new Float64Array(V), defined = new Uint8Array(V);
    const shift = new Float64Array(V).fill(Infinity);
    for (let v = 0; v < V; v++) sink[v] = v;
    const sep = (u, v) => {
      const d = delta(u, v);
      if (!(d > 0)) throw new Error(`bk: separation between ${name(u)} and ${name(v)} must be positive`);
      return d;
    };
    const placeBlock = (v0) => {
      if (defined[v0]) return;
      defined[v0] = 1; x[v0] = 0;
      const stack = [{ v: v0, w: v0, phase: 0, u: -1 }];
      while (stack.length) {
        const f = stack[stack.length - 1];
        if (f.phase === 0) {
          if (pos[f.w] > 0) {
            const u = root[Ls[lay[f.w]][pos[f.w] - 1]];
            f.u = u; f.phase = 1;
            if (!defined[u]) { defined[u] = 1; x[u] = 0; stack.push({ v: u, w: u, phase: 0, u: -1 }); continue; }
          } else f.phase = 2;
        }
        if (f.phase === 1) {
          const u = f.u, v = f.v;
          if (sink[v] === v) sink[v] = sink[u];
          if (sink[v] === sink[u]) x[v] = Math.max(x[v], x[u] + sep(Ls[lay[f.w]][pos[f.w] - 1], f.w));
          f.phase = 2;
        }
        if (f.phase === 2) {
          f.w = align[f.w];
          if (f.w !== f.v) { f.phase = 0; continue; }
          // Align the whole block now.
          let w = f.v;
          while (align[w] !== f.v) { w = align[w]; x[w] = x[f.v]; sink[w] = sink[f.v]; }
          stack.pop();
        }
      }
    };
    for (let i = 0; i < h; i++) for (const v of Ls[i]) if (root[v] === v) placeBlock(v);

    // Step 4: class offsets (Alg. 3b, appendix variant).
    const neighborings = Array.from({ length: h }, () => []);
    for (let i = 0; i < h; i++) {
      const L = Ls[i];
      for (let j = L.length - 1; j >= 1; j--) {
        if (sink[L[j - 1]] !== sink[L[j]]) neighborings[lay[sink[L[j]]]].push([L[j - 1], L[j]]);
      }
    }
    for (let i = 0; i < h; i++) {
      const s0 = sink[Ls[i][0]];
      if (shift[s0] === Infinity) shift[s0] = 0;
      for (const [u, v] of neighborings[i]) {
        const sv = shift[sink[v]];
        if (sv === Infinity) throw new Error(`bk: class of ${name(v)} has no offset yet`);
        shift[sink[u]] = Math.min(shift[sink[u]], sv + x[v] - (x[u] + sep(u, v)));
      }
    }

    // Step 5: absolute coordinates, once per vertex.
    const out = new Float64Array(V);
    for (let v = 0; v < V; v++) {
      const s = shift[sink[v]];
      if (!Number.isFinite(s)) throw new Error(`bk: no offset for the class of ${name(v)}`);
      out[v] = x[v] + s;
    }
    if (!ascending) for (let v = 0; v < V; v++) out[v] = -out[v];
    return { y: out, root };
  };
  return { run, V, h, layers, spine, delta, name };
}

/** One of the four runs, before balancing: coordinates and the block root of every vertex. For tests. */
export function singleRun(input, down, ascending) {
  return prepare(input).run(down, ascending);
}

export function assignCoordinates(input) {
  const { run, V, h, layers, spine, delta, name } = prepare(input);

  // Step 6: four runs. Order: [down asc, up asc, down desc, up desc].
  const runs = [run(true, true).y, run(false, true).y, run(true, false).y, run(false, false).y];

  // Step 7: balance.
  if (spine) {
    for (const r of runs) {
      const s = r[spine[0]];
      for (let v = 0; v < V; v++) r[v] -= s;
    }
  } else {
    let best = 0, bestW = Infinity;
    const mins = [], maxs = [];
    runs.forEach((r, i) => {
      let lo = Infinity, hi = -Infinity;
      for (let v = 0; v < V; v++) { if (r[v] < lo) lo = r[v]; if (r[v] > hi) hi = r[v]; }
      mins.push(lo); maxs.push(hi);
      if (hi - lo < bestW) { bestW = hi - lo; best = i; }
    });
    runs.forEach((r, i) => {
      const off = i < 2 ? mins[best] - mins[i] : maxs[best] - maxs[i];
      for (let v = 0; v < V; v++) r[v] += off;
    });
  }
  const y = new Float64Array(V), four = [0, 0, 0, 0];
  for (let v = 0; v < V; v++) {
    for (let i = 0; i < 4; i++) four[i] = runs[i][v];
    four.sort((a, b) => a - b);
    y[v] = Math.round((four[1] + four[2])) / 2;   // mean of the two middle values, on the 0.5 grid
  }
  if (!spine) {
    let lo = Infinity;
    for (let v = 0; v < V; v++) if (y[v] < lo) lo = y[v];
    for (let v = 0; v < V; v++) y[v] -= lo;
  }

  // Step 8: post-conditions. No fallback.
  for (let i = 0; i < h; i++) {
    const L = layers[i];
    for (let j = 1; j < L.length; j++) {
      const d = delta(L[j - 1], L[j]);
      if (y[L[j]] - y[L[j - 1]] < d - 1e-6) {
        throw new Error(`bk: ${name(L[j - 1])} and ${name(L[j])} are ${y[L[j]] - y[L[j - 1]]} apart in layer ${i}, need ${d}`);
      }
    }
    if (spine && y[spine[i]] !== 0) throw new Error(`bk: spine ${name(spine[i])} is at ${y[spine[i]]}, not 0`);
  }
  return y;
}
