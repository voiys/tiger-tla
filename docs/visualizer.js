// tiger-tla workbench visualizer (WP-B). Zero dependencies, plain SVG + DOM.
// Contract: ../CONTRACT.md §4 (GraphModel), §5.2 (exports), §3 (bus). Rendering notes: GRAPH_CONTRACT.md.
//
//   createVisualizer({ bus, graphEl, timelineEl, traceEl }) -> { destroy }
//   modelFromWasmResult(result, { id, title, tla, cfg }) -> GraphModel
//   mergeFixtureGraph(model, fixture) -> GraphModel
//   parseStateText(text) -> { [var]: value }
//
// This file holds the parsers, the controller, the timeline and the trace list. The state graph is
// graph/view.js (canvas, renderer, overlays) on top of the pure layout modules graph/layout.js,
// labels.js and camera.js.

import { h, icon, fmt, textWidth, fitText } from "./graph/dom.js";
import { parseStateText, oneLine, diffEntries } from "./graph/statetext.js";
import { analyze } from "./graph/layout.js";
import { createGraphView } from "./graph/view.js";

export { parseStateText };

const SCHEMA = "tiger-tla.graph/1";
const PLAY_SPEEDS = [
  { speed: 0.5, ms: 1800, label: "0.5×", title: "Slow pace (1.8s per step) — click to change" },
  { speed: 1, ms: 1050, label: "1×", title: "Normal pace (1.0s per step) — click to change" },
  { speed: 2, ms: 450, label: "2×", title: "Fast pace (0.45s per step) — click to change" },
];
function speedInfo(speed) {
  return PLAY_SPEEDS.find((p) => p.speed === speed) || PLAY_SPEEDS[1];
}
function nextSpeed(speed) {
  const i = PLAY_SPEEDS.findIndex((p) => p.speed === speed);
  return PLAY_SPEEDS[(i + 1 + PLAY_SPEEDS.length) % PLAY_SPEEDS.length].speed;
}

// ------------------------------------------------------------------ TLA+ text parsing

function parseActionLabel(body) {
  if (body === "Initial predicate") return { name: null, detail: null };
  const m = body.match(/^(.*?) (line \d+, col \d+ to line \d+, col \d+ of module \S+)$/);
  return m ? { name: m[1], detail: m[2] } : { name: body, detail: null };
}

/** TLC trace text (src/general_bfs.zig trace_state, src/pipeline.zig write_lasso) -> trace parts. */
function parseTraceText(text) {
  const steps = [];
  let cur = null, last = null, loopTo = null, loopAction = null, stuttering = false;
  for (const raw of String(text).replace(/\r\n/g, "\n").split("\n")) {
    const line = raw.replace(/\s+$/, "");
    let m;
    if (/^State \d+: Stuttering$/.test(line)) { stuttering = true; cur = null; continue; }
    if ((m = line.match(/^State (\d+): <(.*)>$/))) {
      if (+m[1] !== steps.length + 1) throw new Error(`trace_text: expected State ${steps.length + 1}, found State ${m[1]}`);
      const a = parseActionLabel(m[2]);
      cur = { state: null, action: a.name, action_detail: a.detail, values: {} };
      steps.push(cur); last = null;
      continue;
    }
    if ((m = line.match(/^Back to state (\d+): <(.*)>$/))) {
      loopTo = +m[1] - 1; loopAction = parseActionLabel(m[2]).name; cur = null;
      continue;
    }
    if (!cur || line === "") continue;
    if ((m = line.match(/^(?:\/\\ )?([A-Za-z_][A-Za-z0-9_]*) = (.*)$/))) { cur.values[m[1]] = m[2]; last = m[1]; }
    else if (last !== null) cur.values[last] += "\n" + line.trim();
    else throw new Error(`trace_text: cannot read "${line.slice(0, 80)}" in State ${steps.length}`);
  }
  if (steps.length === 0) return null;
  if (loopTo !== null && (loopTo < 0 || loopTo >= steps.length)) throw new Error(`trace_text: "Back to state ${loopTo + 1}" is outside the trace`);
  // A diff trace prints only the variables that changed: carry the rest forward.
  const order = Object.keys(steps[0].values);
  for (let i = 1; i < steps.length; i++) {
    const merged = {};
    for (const k of order) merged[k] = k in steps[i].values ? steps[i].values[k] : steps[i - 1].values[k];
    for (const k of Object.keys(steps[i].values)) if (!(k in merged)) merged[k] = steps[i].values[k];
    steps[i].values = merged;
  }
  return { steps, loop_to: loopTo, loop_action: loopAction, stuttering };
}

const ERROR_KINDS = { parse_error: "parse", config_error: "config", runtime_error: "runtime" };

function invariantNames(cfg) {
  const names = [];
  let on = false;
  for (const raw of String(cfg || "").split("\n")) {
    const line = raw.replace(/\\\*.*$/, "").trim();
    if (!line) continue;
    const m = line.match(/^(INVARIANTS?)\b\s*(.*)$/);
    const words = m ? m[2] : (on && !/^[A-Z_]+\b/.test(line) ? line : null);
    if (m) on = true; else if (words === null) on = false;
    if (words) for (const w of words.split(/[\s,]+/)) if (w) names.push(w);
  }
  return names;
}

/** Builds a trace-only GraphModel from a wasm_check result (see GRAPH_CONTRACT.md "Parsing rules"). */
// Step changes are spoken through the page's polite status region (#live), debounced so scrubbing or
// autoplay reads only where it stops. Pages without that region (the harness) have nothing to speak to.
let liveTimer = 0;
function announceStep(text) {
  const live = document.getElementById("live");
  if (!live) return;
  clearTimeout(liveTimer);
  liveTimer = setTimeout(() => { live.textContent = ""; requestAnimationFrame(() => { live.textContent = text; }); }, 300);
}

export function modelFromWasmResult(result, meta = {}) {
  if (!result || typeof result !== "object" || typeof result.status !== "string") {
    throw new Error("modelFromWasmResult: result must be a wasm_check result object with a status");
  }
  const { id = null, title = null, tla = null, cfg = null, rawDistinct = null } = meta || {};
  const parsed = result.trace_text ? parseTraceText(result.trace_text) : null;
  let trace = null;
  const actions = Array.isArray(result.actions) ? result.actions.slice() : [];
  if (parsed) {
    const kind = result.status === "deadlock" ? "deadlock"
      : (result.status === "property" || parsed.loop_to !== null || parsed.stuttering) ? "liveness" : "safety";
    trace = { kind, steps: parsed.steps, loop_to: parsed.loop_to, loop_action: parsed.loop_action, stuttering: parsed.stuttering };
    if (actions.length === 0) {
      for (const st of parsed.steps) if (st.action !== null && !actions.includes(st.action)) actions.push(st.action);
      if (parsed.loop_action !== null && !actions.includes(parsed.loop_action)) actions.push(parsed.loop_action);
    }
  }
  let error = null;
  if (ERROR_KINDS[result.status]) {
    const kind = ERROR_KINDS[result.status];
    const msg = result.message || "The checker stopped without a message.";
    const at = msg.match(/\bline (\d+),? col(?:umn)? (\d+)/);
    const mod = tla ? String(tla).match(/MODULE\s+([A-Za-z_][A-Za-z0-9_]*)/) : null;
    let line = at ? +at[1] : null;
    let col = at ? +at[2] : null;
    if (line === null && kind === "config" && cfg) {
      const ref = msg.match(/\b([A-Za-z_][A-Za-z0-9_]*)\s+specified in the configuration file/i)
        || msg.match(/Circular configuration override for\s+([A-Za-z_][A-Za-z0-9_]*)/i)
        || msg.match(/\b(?:INIT|NEXT|SPECIFICATION|INVARIANT|INVARIANTS|PROPERTY|PROPERTIES|SYMMETRY|VIEW|CONSTANT|CONSTANTS|CONSTRAINT|CONSTRAINTS|ACTION_CONSTRAINT|ACTION_CONSTRAINTS)\s+([A-Za-z_][A-Za-z0-9_]*)/)
        || msg.match(/\b(?:specification|initial predicate|next-state relation|invariant|property|symmetry|view|action constraint|constraint|constant)\s+([A-Za-z_][A-Za-z0-9_]*)/i)
        || msg.match(/['"`]([A-Za-z_][A-Za-z0-9_]*)['"`]/);
      const needle = ref ? ref[1] : null;
      const cfgLines = String(cfg).split("\n");
      for (let i = 0; i < cfgLines.length; i++) {
        const clean = cfgLines[i].replace(/\\\*.*$/, "");
        if (needle) {
          const idx = clean.search(new RegExp(`\\b${needle}\\b`));
          if (idx >= 0) { line = i + 1; col = idx + 1; break; }
        }
      }
    }
    error = {
      kind, message: msg,
      line, col,
      file: kind === "config" ? (mod ? mod[1] + ".cfg" : "model.cfg") : (mod ? mod[1] + ".tla" : null),
    };
  }
  let symbolic = null;
  if (result.symbolic_active) {
    const inv = invariantNames(cfg);
    symbolic = {
      k: result.symbolic_k ?? 0, proved: !!result.symbolic_proved,
      base_ok_through: result.symbolic_proved ? (result.symbolic_k ?? 0) : null,
      invariant: result.violated_name || (inv.length ? inv.join(", ") : null),
    };
  }
  let symmetry = null;
  if (result.auto_sym_active) {
    const raw = Number.isFinite(rawDistinct) ? rawDistinct : null;
    symmetry = { raw_distinct: raw, canonical_distinct: result.distinct ?? null,
      groups: result.auto_sym_blocks ?? null, elements: result.auto_sym_elems ?? null };
  }
  const graph = result.graph && typeof result.graph === "object" && Number.isInteger(result.graph.state_count)
    ? result.graph : null;
  const statesText = Array.isArray(result.states_text) ? result.states_text : null;
  const levelCounts = Array.isArray(result.level_counts) ? result.level_counts : null;
  if (trace && graph && statesText) {
    const index = new Map();
    statesText.forEach((t, i) => { if (t !== null) index.set(stateKey(parseStateText(t)), i); });
    trace = {
      ...trace,
      steps: trace.steps.map((st) => {
        const hit = index.get(stateKey(st.values));
        return { ...st, state: hit === undefined ? null : hit };
      }),
    };
  }
  const vars = Array.isArray(result.vars) && result.vars.length
    ? result.vars.slice()
    : (trace ? Object.keys(trace.steps[0].values) : []);
  const mod = tla ? String(tla).match(/MODULE\s+([A-Za-z_][A-Za-z0-9_]*)/) : null;
  return {
    schema: SCHEMA, id, title,
    ...(tla !== null || cfg !== null ? { spec: { module: mod ? mod[1] : null, tla: tla ?? "", cfg: cfg ?? "", flags: [] } } : {}),
    result,
    vars,
    actions, states_text: statesText, graph, level_counts: levelCounts,
    trace, symmetry, symbolic, error,
  };
}

const normSpec = (t) => String(t ?? "").replace(/\r\n/g, "\n").split("\n").map((l) => l.replace(/\s+$/, "")).join("\n").trim();
function stateKey(values) {
  return Object.keys(values).sort().map((k) => k + "=" + oneLine(values[k])).join("\n");
}

/** Attaches the fixture's graph to a live model when both describe the same spec and the same run. */
export function mergeFixtureGraph(model, fixture) {
  if (!model || !fixture || fixture.schema !== SCHEMA) return model;
  if (model.spec && fixture.spec) {
    if (normSpec(model.spec.tla) !== normSpec(fixture.spec.tla)) return model;
    if (normSpec(model.spec.cfg) !== normSpec(fixture.spec.cfg)) return model;
  }
  const a = model.result || {}, b = fixture.result || {};
  if (a.status !== b.status || (a.distinct ?? null) !== (b.distinct ?? null)) return model;
  const out = {
    ...model,
    id: model.id ?? fixture.id ?? null,
    title: model.title ?? fixture.title ?? null,
    vars: fixture.vars && fixture.vars.length ? fixture.vars : model.vars,
    actions: fixture.actions && fixture.actions.length ? fixture.actions : model.actions,
    states_text: fixture.states_text ?? null,
    graph: fixture.graph ?? null,
    level_counts: fixture.level_counts ?? model.level_counts ?? null,
    symmetry: fixture.symmetry ?? model.symmetry ?? null,
    symbolic: model.symbolic ?? fixture.symbolic ?? null,
  };
  if (model.trace && out.graph && out.states_text) {
    const index = new Map();
    out.states_text.forEach((t, i) => { if (t !== null) index.set(stateKey(parseStateText(t)), i); });
    out.trace = {
      ...model.trace,
      steps: model.trace.steps.map((st) => {
        const hit = index.get(stateKey(st.values));
        return { ...st, state: hit === undefined ? null : hit };
      }),
    };
  }
  return out;
}


// ------------------------------------------------------------------ derived model data

/** What the controller, the timeline and the graph view read from a model. `analysis` is the layout
 *  engine's view of it (graph/layout.js analyze), null when there is neither a graph nor a trace. */
function derive(model) {
  const g = model.graph || null;
  const trace = model.trace || null;
  const n = g ? g.state_count : 0;
  if (g) {
    if (g.offsets.length !== n + 1) throw new Error(`GraphModel: offsets has ${g.offsets.length} entries, expected ${n + 1}`);
    if (g.edges.length !== g.offsets[n]) throw new Error("GraphModel: edges does not match offsets");
  }
  let vars = model.vars && model.vars.length ? model.vars.slice() : [];
  if (!vars.length && trace && trace.steps.length) vars = Object.keys(trace.steps[0].values);
  if (!vars.length && model.states_text && model.states_text[0]) vars = Object.keys(parseStateText(model.states_text[0]));

  const values = new Map();
  const valuesOf = (id) => {
    if (id === null || id === undefined || id < 0 || !model.states_text) return null;
    let v = values.get(id);
    if (v === undefined) {
      const t = model.states_text[id];
      v = t === null || t === undefined ? null : parseStateText(t);
      values.set(id, v);
    }
    return v;
  };
  const actName = (ai) => (ai >= 0 && model.actions && model.actions[ai] !== undefined ? model.actions[ai] : null);
  /** Unique successors of a state with their action names, in CSR order. */
  const succsOf = (id) => {
    const out = [], at = new Map();
    for (let e = g.offsets[id]; e < g.offsets[id + 1]; e++) {
      const t = g.edges[e], a = actName(g.edge_acts[e]);
      let rec = at.get(t);
      if (!rec) { rec = { to: t, acts: [] }; at.set(t, rec); out.push(rec); }
      if (a !== null && !rec.acts.includes(a)) rec.acts.push(a);
    }
    return out;
  };

  const traceOnGraph = !!(g && trace && trace.steps.length && trace.steps.every((st) => st.state !== null && st.state !== undefined && st.state >= 0 && st.state < n));
  const inits = new Set(g ? g.init_indices : []);
  const levelMin = g && n ? g.level.reduce((a, b) => Math.min(a, b), Infinity) : 1;
  const drawable = (g && n > 0) || (trace && trace.steps.length > 0);
  const analysis = drawable ? analyze(model) : null;

  return { model, g, n, trace, vars, valuesOf, actName, succsOf, traceOnGraph, inits, levelMin, analysis };
}

// ------------------------------------------------------------------ step sequences (trace or walk)

function buildSeq(steps, vars, meta) {
  const moving = new Set();
  const rows = steps.map((st, i) => {
    const cells = new Map();
    if (i > 0) {
      const prev = steps[i - 1].values;
      for (const v of vars) {
        if (!(v in st.values) || st.values[v] === prev[v]) continue;
        const entries = diffEntries(v, prev[v] === undefined ? null : prev[v], st.values[v]);
        const one = entries.length === 1 ? entries[0] : null;
        moving.add(v);
        cells.set(v, {
          key: one && one.label !== v ? one.label.slice(v.length) : "",
          old: one ? (one.old ?? "") : oneLine(prev[v] ?? ""),
          value: one ? one.value : oneLine(st.values[v]),
        });
      }
    }
    return { cells };
  });
  // Variables that change somewhere in the sequence come first (model order kept within each group).
  const lead = vars.filter((v) => moving.has(v));
  return {
    steps, rows, vars: [...lead, ...vars.filter((v) => !moving.has(v))], changedCount: lead.length,
    kind: meta.kind, loop_to: meta.loop_to ?? null, loop_action: meta.loop_action ?? null, stuttering: !!meta.stuttering,
  };
}

function shortDetail(detail) {
  if (!detail) return null;
  const m = detail.match(/^line (\d+), col \d+ to line (\d+), col \d+ of module (\S+)$/);
  if (!m) return detail;
  return m[1] === m[2] ? `line ${m[1]}` : `lines ${m[1]} to ${m[2]}`;
}

/** The one line shown in the timeline slot when there are no steps; the trace slot stays empty. */
function emptyNote(ctx) {
  if (!ctx.model) return null;
  return ctx.explorable ? "Click any state on the graph to step through it." : "No failing path — all rules held.";
}

// ------------------------------------------------------------------ timeline view

const TL_ROWS_SHOWN = 6;   // variable rows visible before the swimlane scrolls

function createTimelineView(ctx, mount) {
  const bus = ctx.bus;
  const pane = h("div", { class: "viz viz-timeline" });
  mount.replaceChildren(pane);
  let seq = null, active = 0, n = 0, lanes = [];
  let W = 116, NAMES = 112, font = "", numFont = "";
  let scroller = null, track = null, spL = null, spR = null, counter = null, scrub = null, playBtn = null, paceBtn = null, buttons = {};
  let cache = new Map(), mounted = new Map(), activeCol = null, hlName = null;
  let viewW = 0, followRaf = 0, scrollRaf = 0, ro = null, followSource = "";

  const cellFit = (text, width) => fitText(text, width, font);

  function makeCol(i) {
    const st = seq.steps[i], row = seq.rows[i];
    const loop = seq.loop_to !== null && i >= seq.loop_to;
    const name = st.action === null ? (i === 0 ? "Init" : "Step") : st.action;
    const numW = textWidth(String(i + 1), numFont) + 6;
    const col = h("div", { class: "viz-tl-col" + (loop ? " is-loop" : "") + (i === 0 ? " is-initial" : ""), "data-step": i });
    col.appendChild(h("button", {
      type: "button", class: "viz-tl-head", tabindex: -1, "data-step": i, title: st.action === null ? "Initial state" : st.action,
    }, h("span", { class: "viz-tl-n viz-num" }, String(i + 1)), " ", h("span", { class: "viz-tl-a" + (st.action === null ? " is-plain" : "") }, cellFit(name, W - 16 - numW))));
    for (const v of lanes) {
      const c = row.cells.get(v);
      if (c) {
        col.appendChild(h("div", { class: "viz-tl-cell is-changed", title: `${v}${c.key}: ${c.old} → ${c.value}` },
          h("span", { class: "viz-tl-narrow" }, cellFit(c.key ? `${c.key} ${c.value}` : c.value, W - 14))));
      } else if (i === 0 && v in st.values) {
        col.appendChild(h("div", { class: "viz-tl-cell is-first", title: `${v} = ${oneLine(st.values[v])}` },
          h("span", { class: "viz-tl-narrow" }, cellFit(oneLine(st.values[v]), W - 14))));
      } else col.appendChild(h("div", { class: "viz-tl-cell" }));
    }
    if (hlName !== null && st.action === hlName) col.classList.add("is-hl");
    return col;
  }

  /** The active column keeps a fixed width and spells out "old -> new" to avoid column shifting. */
  function fillWide(col, i) {
    if (col._wide) return;
    col._wide = true;
    const st = seq.steps[i], row = seq.rows[i];
    const avail = W - 16, arrow = " → ", arrowW = textWidth(arrow, font);
    lanes.forEach((v, j) => {
      const cell = col.children[j + 1], c = row.cells.get(v);
      if (c) {
        const keyText = c.key ? c.key + " " : "";
        const rest = avail - textWidth(keyText, font) - arrowW;
        const newW = Math.min(textWidth(c.value, font), Math.max(rest * 0.55, rest - textWidth(c.old, font)));
        const oldText = cellFit(c.old, Math.max(12, rest - newW)), newText = cellFit(c.value, Math.max(12, newW));
        cell.appendChild(h("span", { class: "viz-tl-wide" }, keyText ? h("span", { class: "viz-tl-key" }, keyText) : null,
          h("span", { class: "viz-tl-old" }, oldText + arrow), h("span", { class: "viz-tl-new" }, newText)));
      } else if (v in st.values) {
        cell.appendChild(h("span", { class: "viz-tl-wide" + (i === 0 ? "" : " is-same") }, cellFit(oneLine(st.values[v]), avail)));
      }
    });
  }

  function rewindow() {
    scrollRaf = 0;
    if (!seq || !scroller) return;
    const sl = scroller.scrollLeft, w = Math.max(0, viewW - NAMES);
    const a = Math.max(0, Math.floor(sl / W) - 3), b = Math.min(n, Math.ceil((sl + w) / W) + 3);
    for (const [i, col] of mounted) if (i < a || i >= b) { col.remove(); mounted.delete(i); }
    let ref = spR;
    for (let i = b - 1; i >= a; i--) {
      let col = mounted.get(i);
      if (!col) {
        col = cache.get(i);
        if (!col) { col = makeCol(i); cache.set(i, col); }
        col.classList.toggle("is-hl", hlName !== null && seq.steps[i].action === hlName);
        track.insertBefore(col, ref);
        mounted.set(i, col);
        if (i === active) { fillWide(col, i); col.classList.add("is-active"); activeCol = col; }
      }
      ref = col;
    }
    spL.style.width = a * W + "px";
    spR.style.width = (n - b) * W + "px";
  }

  function follow() {
    followRaf = 0;
    if (!seq || !scroller) return;
    const t0 = performance.now();
    const w = Math.max(0, viewW - NAMES), sl = scroller.scrollLeft, left = active * W;
    if (left < sl || left + W > sl + w) {
      scroller.scrollLeft = Math.max(0, left - Math.max(0, (w - W) / 2));
      rewindow();
    }
    ctx.addStepMs(performance.now() - t0);
  }

  function setActive(i, source) {
    if (!seq) return;
    if (activeCol) activeCol.classList.remove("is-active");
    active = i;
    activeCol = mounted.get(i) || null;
    if (activeCol) { fillWide(activeCol, i); activeCol.classList.add("is-active"); }
    counter.textContent = `Step ${i + 1} of ${n}`;
    scrub.value = String(i + 1);
    const st = seq.steps[i];
    const said = `${seq.kind === "walk" ? "Walk step" : "Step"} ${i + 1} of ${n}${st.action ? `: ${st.action}` : ""}`;
    scrub.setAttribute("aria-valuetext", said);
    // The scrubber speaks its own value; every other way of stepping goes through the page's status region.
    if (source !== "init" && document.activeElement !== scrub) announceStep(said);
    const atStart = i === 0, atEnd = i === n - 1;
    buttons.first.setAttribute("aria-disabled", String(atStart)); buttons.prev.setAttribute("aria-disabled", String(atStart));
    buttons.next.setAttribute("aria-disabled", String(atEnd)); buttons.last.setAttribute("aria-disabled", String(atEnd));
    followSource = source;
    if (!followRaf) followRaf = requestAnimationFrame(follow);
  }

  function setHighlight(name) {
    hlName = name;
    for (const [i, col] of mounted) col.classList.toggle("is-hl", name !== null && seq.steps[i].action === name);
  }

  function setPlaying(on) {
    if (!playBtn) return;
    const isQuietBtn = playBtn.classList.contains("viz-quiet-play");
    if (isQuietBtn) {
      playBtn.replaceChildren(icon(on ? "pause" : "play"), h("span", null, on ? "Pause" : "Play"));
    } else {
      playBtn.replaceChildren(icon(on ? "pause" : "play"));
    }
    playBtn.setAttribute("aria-label", on ? "Pause" : "Play");
    playBtn.title = on ? "Pause" : "Play";
  }

  function setPace(speed) {
    if (!paceBtn) return;
    const info = speedInfo(speed);
    paceBtn.textContent = info.label;
    paceBtn.setAttribute("aria-label", `Playback pace: ${info.label}`);
    paceBtn.title = info.title;
  }

  function onTransport(e) {
    const b = e.target.closest("[data-transport]");
    if (!b || b.getAttribute("aria-disabled") === "true") return;
    const k = b.getAttribute("data-transport");
    if (k === "first") ctx.goStep(0, "timeline");
    else if (k === "prev") ctx.goStep(active - 1, "timeline");
    else if (k === "next") ctx.goStep(active + 1, "timeline");
    else if (k === "last") ctx.goStep(n - 1, "timeline");
    else if (k === "pace") bus.setPlaySpeed(nextSpeed(bus.get().playSpeed), "timeline");
    else if (k === "play") {
      const playing = bus.get().playing;
      if (!playing && seq && active === n - 1 && !ctx.explore) ctx.goStep(0, "timeline");
      bus.setPlaying(!playing, "timeline");
    }
  }

  let cachedMono = "";
  function measure() {
    if (!cachedMono) {
      const cs = getComputedStyle(pane);
      cachedMono = cs.getPropertyValue("--font-mono").trim() || "monospace";
    }
    font = `12px ${cachedMono}`; numFont = `600 11px ${cachedMono}`;
    const narrow = viewW > 0 && viewW < 440;
    W = narrow ? 104 : 148; NAMES = narrow ? 76 : 112;
  }

  function teardown() {
    if (ro) { ro.disconnect(); ro = null; }
    if (followRaf) { cancelAnimationFrame(followRaf); followRaf = 0; }
    if (scrollRaf) { cancelAnimationFrame(scrollRaf); scrollRaf = 0; }
    cache = new Map(); mounted = new Map(); activeCol = null; scroller = track = null; playBtn = null; paceBtn = null;
  }

  function render(nextSeq, nextActive) {
    const keepW = viewW;
    teardown();
    seq = nextSeq;
    pane.replaceChildren();
    const quiet = seq ? null : emptyNote(ctx);
    if (!seq && !quiet) { mount.replaceChildren(); return; }
    if (pane.parentNode !== mount) mount.replaceChildren(pane);
    if (!seq) {
      if (ctx.explorable && ctx.d && ctx.d.n > 1) {
        const pb = h("button", { type: "button", class: "viz-btn viz-quiet-play", "data-transport": "play", "aria-label": "Play", title: "Step through the graph automatically (Space)" }, icon("play"), h("span", null, "Play"));
        const sp = h("button", { type: "button", class: "viz-btn viz-pace-btn", "data-transport": "pace" });
        playBtn = pb;
        paceBtn = sp;
        setPace(bus.get().playSpeed);
        const grp = h("div", { class: "viz-quiet-group", role: "group", "aria-label": "Playback" }, pb, sp);
        const row = h("div", { class: "viz-tl-bar viz-quiet-row" }, grp, h("p", { class: "viz-quiet" }, "or click any state on the graph to walk through it."));
        row.addEventListener("click", onTransport);
        pane.appendChild(row);
      } else {
        pane.appendChild(h("p", { class: "viz-quiet" }, quiet));
      }
      return;
    }
    n = seq.steps.length; active = Math.max(0, Math.min(n - 1, nextActive));
    // Lanes: a trace hides the variables that never change in it unless "Show unchanged" is on. A walk keeps
    // them all, since any of them may change at the next step.
    const still = seq.vars.length - seq.changedCount;
    const hide = !ctx.showSame && seq.kind !== "walk" && seq.changedCount > 0 && still > 0;
    lanes = hide ? seq.vars.slice(0, seq.changedCount) : seq.vars;
    viewW = keepW;
    measure();
    pane.style.setProperty("--viz-tl-w", W + "px");
    pane.style.setProperty("--viz-tl-names", NAMES + "px");
    pane.style.setProperty("--viz-tl-h", 30 + Math.min(lanes.length, TL_ROWS_SHOWN) * 26 + 2 + "px");
    const walk = seq.kind === "walk";
    pane.classList.toggle("is-walk", walk);
    const mk = (k, label, ic) => {
      const b = h("button", { type: "button", class: "viz-btn viz-btn-icon", "data-transport": k, "aria-label": label, title: label }, icon(ic));
      buttons[k] = b;
      return b;
    };
    const spBtn = h("button", { type: "button", class: "viz-btn viz-pace-btn", "data-transport": "pace" });
    paceBtn = spBtn;
    const transport = h("div", { class: "viz-transport", role: "group", "aria-label": walk ? "Walk steps" : "Trace steps" },
      mk("first", "First step", "first"), mk("prev", "Previous step", "prev"), mk("play", "Play", "play"), mk("next", "Next step", "next"), mk("last", "Last step", "last"), spBtn);
    playBtn = buttons.play;
    const canAutoPlay = (!walk && n >= 2) || (walk && ctx.explorable && ctx.d && ctx.d.n > 1);
    if (!canAutoPlay) { playBtn.setAttribute("aria-disabled", "true"); playBtn.title = "Play"; }
    setPace(bus.get().playSpeed);
    transport.addEventListener("click", onTransport);
    counter = h("output", { class: "viz-step-counter viz-num", "aria-live": "off" });
    scrub = h("input", { type: "range", id: "step-scrubber", class: "viz-scrub", min: 1, max: n, step: 1, value: active + 1, "aria-label": walk ? "Walk step" : "Trace step" });
    if (n < 2) scrub.disabled = true;
    scrub.addEventListener("input", () => ctx.goStep(+scrub.value - 1, "timeline"));
    const note = seq.loop_to !== null ? h("span", { class: "viz-tl-note viz-num" }, `Repeats from step ${seq.loop_to + 1}`)
      : seq.stuttering ? h("span", { class: "viz-tl-note" }, "Can stay idle here forever") : null;
    pane.appendChild(h("div", { class: "viz-tl-bar" }, transport, counter, scrub, note));

    const names = h("div", { class: "viz-tl-names" }, h("div", { class: "viz-tl-corner" }, "Variable"),
      lanes.map((v) => h("div", { class: "viz-tl-name", title: v }, cellFit(v, NAMES - 18))));
    spL = h("div", { class: "viz-tl-spacer" }); spR = h("div", { class: "viz-tl-spacer" });
    track = h("div", { class: "viz-tl-track" }, spL, spR);
    scroller = h("div", { class: "viz-tl-scroll", tabindex: 0, role: "group", "aria-label": "Variable values at each step. The trace list has the same steps as text." }, names, track);
    pane.appendChild(scroller);
    if (hide) pane.appendChild(h("p", { class: "viz-tl-rest viz-num" }, still === 1 ? "1 variable never changes" : `${fmt(still)} variables never change`));
    track.addEventListener("click", (e) => { const b = e.target.closest(".viz-tl-head"); if (b) ctx.goStep(+b.getAttribute("data-step"), "timeline"); });
    track.addEventListener("pointerover", (e) => { const b = e.target.closest(".viz-tl-head"); if (b) { const a = seq.steps[+b.getAttribute("data-step")].action; if (a !== null) bus.highlightAction(a, "timeline"); } });
    track.addEventListener("pointerout", (e) => { if (e.target.closest(".viz-tl-head")) ctx.restoreHighlight("timeline"); });
    scroller.addEventListener("scroll", () => { if (!scrollRaf) scrollRaf = requestAnimationFrame(rewindow); }, { passive: true });
    ro = new ResizeObserver((entries) => {
      const w = entries[entries.length - 1].contentRect.width;
      const wasNarrow = viewW > 0 && viewW < 440, first = viewW === 0;
      viewW = w;
      if (!first && wasNarrow !== (w < 440)) { render(seq, active); return; }
      rewindow();
      if (first) follow();
    });
    ro.observe(scroller);
    hlName = bus.get().highlightedAction;
    if (viewW) rewindow();
    setActive(active, "render");
    setPlaying(bus.get().playing);
  }

  return { render, setActive, setHighlight, setPlaying, setPace, destroy() { teardown(); mount.replaceChildren(); } };
}

// ------------------------------------------------------------------ trace list view

const FIRST_ROW_VARS = 8;   // the initial-state row lists this many variables until "Show unchanged" is on

function createTraceView(ctx, mount) {
  const bus = ctx.bus;
  const pane = h("div", { class: "viz viz-trace" });
  mount.replaceChildren(pane);
  let seq = null, rows = [], active = -1, list = null, sameFilled = false, hlName = null, scrollRaf = 0;

  function kv(name, value, same) {
    return h("span", { class: "viz-kv" + (same ? " is-same" : "") }, h("span", { class: "viz-k" }, name), h("span", { class: "viz-eq" }, " = "), h("span", { class: "viz-v" }, value));
  }

  function makeRow(i) {
    const st = seq.steps[i], cells = seq.rows[i].cells;
    const all = i === 0 ? seq.vars.filter((v) => v in st.values) : null;
    const changed = all ? all.slice(0, FIRST_ROW_VARS) : seq.vars.filter((v) => cells.has(v));
    const rest = all ? all.length - changed.length : 0;
    const detail = shortDetail(st.action_detail);
    const b = h("button", { type: "button", class: "viz-trace-row", "data-step": i, tabindex: -1 },
      h("span", { class: "viz-trace-n viz-num" }, String(i + 1)),
      h("span", { class: "viz-trace-body" },
        h("span", { class: "viz-trace-top" },
          st.action === null ? h("span", { class: "viz-trace-plain" }, i === 0 ? "Initial state" : "Step") : h("span", { class: "viz-trace-action" }, st.action),
          detail ? h("span", { class: "viz-trace-detail viz-num", title: st.action_detail }, detail) : null),
        h("span", { class: "viz-trace-vars" }, changed.length ? changed.map((v) => kv(v, st.values[v], false)) : h("span", { class: "viz-trace-none" }, "No variable changed")),
        rest > 0 ? h("span", { class: "viz-trace-more viz-num" }, `and ${fmt(rest)} more variables`) : null,
        h("span", { class: "viz-trace-same" })));
    return b;
  }

  function fillSame() {
    if (sameFilled || !seq) return;
    sameFilled = true;
    rows.forEach((row, i) => {
      const st = seq.steps[i], cells = seq.rows[i].cells;
      const slot = row.querySelector(".viz-trace-same");
      const names = seq.vars.filter((v) => v in st.values);
      if (i === 0) { for (const v of names.slice(FIRST_ROW_VARS)) slot.appendChild(kv(v, st.values[v], false)); return; }
      for (const v of names) if (!cells.has(v)) slot.appendChild(kv(v, st.values[v], true));
    });
  }

  function headText() {
    const n = seq.steps.length, steps = `${fmt(n)} ${n === 1 ? "step" : "steps"}`;
    if (seq.kind === "walk") return `Your walk: ${steps}`;
    if (seq.kind === "deadlock") return `Path to stuck state: ${steps}`;
    if (seq.loop_to !== null) return `Failing path: ${steps}, then steps ${seq.loop_to + 1} to ${n} loop forever`;
    if (seq.stuttering) return `Failing path: ${steps}, then nothing has to happen`;
    return `Failing path: ${steps}`;
  }

  function render(nextSeq, nextActive) {
    if (scrollRaf) { cancelAnimationFrame(scrollRaf); scrollRaf = 0; }
    const hadFocus = pane.contains(document.activeElement) && document.activeElement.classList.contains("viz-trace-row");
    seq = nextSeq; rows = []; active = -1; sameFilled = false;
    pane.replaceChildren();
    // No steps: the slot is left empty (the timeline slot carries the one note), so the shell can collapse it.
    if (!seq) { mount.replaceChildren(); return; }
    if (pane.parentNode !== mount) mount.replaceChildren(pane);
    const box = h("input", { type: "checkbox", class: "viz-check" });
    box.checked = ctx.showSame;
    box.addEventListener("change", () => { ctx.setShowSame(box.checked); if (ctx.showSame) fillSame(); pane.classList.toggle("show-same", ctx.showSame); });
    pane.appendChild(h("div", { class: "viz-trace-head" }, h("p", { class: "viz-trace-title viz-num" }, headText()), h("label", { class: "viz-toggle" }, box, "Show unchanged")));
    list = h("ol", { class: "viz-trace-list" });
    seq.steps.forEach((st, i) => {
      if (seq.loop_to !== null && i === seq.loop_to) list.appendChild(h("li", { class: "viz-trace-note is-loop viz-num" }, `Repeats from step ${i + 1}`));
      const row = makeRow(i);
      rows.push(row);
      list.appendChild(h("li", { class: seq.loop_to !== null && i >= seq.loop_to ? "is-loop" : null }, row));
    });
    if (seq.loop_to !== null) {
      const back = h("button", { type: "button", class: "viz-trace-back" }, "Back to step ", h("span", { class: "viz-num" }, String(seq.loop_to + 1)),
        seq.loop_action ? [" by ", h("span", { class: "viz-trace-action" }, seq.loop_action)] : null);
      back.addEventListener("click", () => ctx.goStep(seq.loop_to, "trace"));
      if (seq.loop_action) {
        back.addEventListener("pointerenter", () => bus.highlightAction(seq.loop_action, "trace"));
        back.addEventListener("pointerleave", () => ctx.restoreHighlight("trace"));
        back.addEventListener("focus", () => bus.highlightAction(seq.loop_action, "trace"));
        back.addEventListener("blur", () => ctx.restoreHighlight("trace"));
      }
      list.appendChild(h("li", { class: "is-loop" }, back));
    } else if (seq.stuttering) list.appendChild(h("li", { class: "viz-trace-note" }, "Can stay idle here forever"));
    else if (seq.kind === "deadlock") list.appendChild(h("li", { class: "viz-trace-note" }, "Stuck: no next action can run from this state."));
    pane.appendChild(list);
    pane.classList.toggle("show-same", ctx.showSame);
    if (ctx.showSame) fillSame();
    list.addEventListener("click", (e) => { const b = e.target.closest(".viz-trace-row"); if (b) ctx.goStep(+b.getAttribute("data-step"), "trace"); });
    list.addEventListener("keydown", onKey);
    list.addEventListener("pointerover", (e) => { const b = e.target.closest(".viz-trace-row"); if (b) hover(+b.getAttribute("data-step")); });
    list.addEventListener("pointerout", (e) => { if (e.target.closest(".viz-trace-row")) ctx.restoreHighlight("trace"); });
    list.addEventListener("focusin", (e) => { const b = e.target.closest(".viz-trace-row"); if (b) hover(+b.getAttribute("data-step")); });
    list.addEventListener("focusout", (e) => { if (e.target.closest(".viz-trace-row")) ctx.restoreHighlight("trace"); });
    hlName = null;
    setActive(nextActive, "render");
    setHighlight(bus.get().highlightedAction);
    if (hadFocus && rows[active]) rows[active].focus({ preventScroll: true });
  }
  function hover(i) { const a = seq.steps[i].action; if (a !== null) bus.highlightAction(a, "trace"); }

  function onKey(e) {
    const b = e.target.closest(".viz-trace-row");
    if (!b || e.altKey || e.ctrlKey || e.metaKey) return;
    const i = +b.getAttribute("data-step");
    const to = { ArrowDown: i + 1, ArrowUp: i - 1, Home: 0, End: rows.length - 1 }[e.key];
    if (to === undefined) return;
    e.preventDefault(); e.stopPropagation();
    const next = Math.max(0, Math.min(rows.length - 1, to));
    ctx.goStep(next, "trace");
    rows[next].focus({ preventScroll: true });
  }

  function keepVisible() {
    scrollRaf = 0;
    const row = rows[active];
    if (!row || !list || list.scrollHeight <= list.clientHeight + 1) return;
    const t0 = performance.now();
    const li = row.parentNode, top = li.offsetTop - list.offsetTop, bottom = top + li.offsetHeight;
    if (top < list.scrollTop || li.offsetHeight > list.clientHeight) list.scrollTop = Math.max(0, top - 4);   // instant: no smooth scrolling
    else if (bottom > list.scrollTop + list.clientHeight) list.scrollTop = bottom - list.clientHeight + 8;
    ctx.addStepMs(performance.now() - t0);
  }

  function setActive(i, source) {
    if (!seq) return;
    const prev = rows[active];
    if (prev) { prev.classList.remove("is-active"); prev.removeAttribute("aria-current"); prev.setAttribute("tabindex", "-1"); }
    active = i;
    const row = rows[i];
    if (!row) return;
    row.classList.add("is-active"); row.setAttribute("aria-current", "step"); row.setAttribute("tabindex", "0");
    void source;
    if (!scrollRaf) scrollRaf = requestAnimationFrame(keepVisible);
  }

  function setHighlight(name) {
    if (!seq || name === hlName) return;
    if (hlName !== null) seq.steps.forEach((st, i) => { if (st.action === hlName) rows[i].classList.remove("is-hl"); });
    hlName = name;
    if (name !== null) seq.steps.forEach((st, i) => { if (st.action === name) rows[i].classList.add("is-hl"); });
  }

  return { render, setActive, setHighlight, destroy() { if (scrollRaf) cancelAnimationFrame(scrollRaf); mount.replaceChildren(); } };
}

// ------------------------------------------------------------------ controller

/** Subscribes to the bus and renders bus.get().model into the three mount elements. */
export function createVisualizer({ bus, graphEl, timelineEl, traceEl, onLiveStep = null } = {}) {
  if (!bus || typeof bus.subscribe !== "function") throw new Error("createVisualizer: bus is required");
  for (const [name, el] of [["graphEl", graphEl], ["timelineEl", timelineEl], ["traceEl", traceEl]]) {
    if (!(el instanceof Element)) throw new Error(`createVisualizer: ${name} must be an element`);
  }
  const perf = (window.__tigerPerf = window.__tigerPerf || {});
  if (typeof perf.lastStepMs !== "number") perf.lastStepMs = 0;
  if (!Array.isArray(perf.lastFrameMs)) perf.lastFrameMs = [];

  const ctx = { bus, model: null, d: null, seq: null, explore: null, explorable: false, showSame: false };
  let internal = false, playTimer = 0;

  ctx.seqActive = () => (ctx.explore ? ctx.explore.cursor : bus.get().activeStep);
  ctx.addStepMs = (ms) => { perf.lastStepMs += ms; };
  ctx.restoreHighlight = (source) => {
    const st = ctx.seq ? ctx.seq.steps[ctx.seqActive()] : null;
    bus.highlightAction(st ? st.action : null, source);
  };
  ctx.goStep = (i, source) => {
    if (!ctx.seq) return;
    const idx = Math.max(0, Math.min(ctx.seq.steps.length - 1, i | 0));
    if (!ctx.explore) { bus.setActiveStep(idx, source); return; }
    ctx.explore.cursor = idx;
    syncWalk(source, false);
  };

  ctx.fail = (err) => fail(err);
  const graph = createGraphView(ctx, graphEl);
  const timeline = createTimelineView(ctx, timelineEl);
  const trace = createTraceView(ctx, traceEl);
  // "Show unchanged" lives in the trace list and also decides which lanes the timeline draws.
  ctx.setShowSame = (on) => {
    ctx.showSame = !!on;
    try { if (ctx.seq) timeline.render(ctx.seq, ctx.seqActive()); } catch (err) { fail(err); }
  };

  function fail(err) {
    // A model the visualizer cannot draw: say so in place, and surface the error to the page.
    graph.teardown();
    graphEl.replaceChildren(h("div", { class: "viz viz-graphpane", "data-mode": "failed" }, h("div", { class: "viz-panel" },
      h("h3", { class: "viz-title" }, "This result could not be drawn"),
      h("pre", { class: "viz-error-msg" }, String(err && err.message ? err.message : err)),
      h("p", { class: "viz-sub" }, "Run the check again. If it keeps happening, the result data is malformed."))));
    timelineEl.replaceChildren(); traceEl.replaceChildren();
    if (typeof window.reportError === "function") window.reportError(err); else setTimeout(() => { throw err; }, 0);
  }

  function emitLiveStep(source) {
    if (typeof onLiveStep !== "function") return;
    if (!ctx.model || !ctx.d) { onLiveStep(null); return; }
    const st = bus.get();
    const hl = st.highlightedAction;
    if (source === "editor") return;
    if (ctx.seq) {
      const idx = Math.max(0, Math.min(ctx.seq.steps.length - 1, ctx.seqActive()));
      const step = ctx.seq.steps[idx];
      const stepAct = idx === 0 ? "Init" : (step.action || null);
      const isHoverPreview = !!(hl && hl !== step.action && (source === "graph" || source === "timeline" || source === "trace"));
      const changedVars = idx === 0
        ? ctx.seq.vars.filter((v) => v in step.values)
        : [...ctx.seq.rows[idx].cells.keys()];
      const violatedName = (!ctx.explore && idx === ctx.seq.steps.length - 1 && ctx.model.result && ctx.model.result.status === "invariant")
        ? (ctx.model.result.violated_name || null) : null;
      onLiveStep({
        actionName: isHoverPreview ? hl : stepAct,
        changedVars: isHoverPreview ? [] : changedVars,
        stateValues: step.values || {},
        violatedName: isHoverPreview ? null : violatedName,
        isHoverPreview,
        stepIndex: idx,
        totalSteps: ctx.seq.steps.length,
      });
      return;
    }
    if (ctx.explorable && st.selectedStateId !== null && st.selectedStateId !== undefined) {
      const id = st.selectedStateId;
      const isInit = ctx.d.inits.has(id);
      const p = ctx.d.g.parent[id];
      const stepAct = isInit ? "Init" : (p >= 0 ? ctx.d.actName(ctx.d.g.in_act[id]) : null);
      const isHoverPreview = !!(hl && hl !== stepAct);
      const values = ctx.d.valuesOf(id) || {};
      const parentVals = (!isInit && p >= 0) ? (ctx.d.valuesOf(p) || {}) : null;
      const changedVars = parentVals
        ? ctx.d.vars.filter((v) => values[v] !== parentVals[v])
        : ctx.d.vars.filter((v) => v in values);
      onLiveStep({
        actionName: isHoverPreview ? hl : stepAct,
        changedVars: isHoverPreview ? [] : changedVars,
        stateValues: values,
        violatedName: null,
        isHoverPreview,
        stepIndex: 0,
        totalSteps: 1,
      });
      return;
    }
    onLiveStep(hl ? { actionName: hl, changedVars: [], stateValues: {}, violatedName: null, isHoverPreview: true } : null);
  }

  function loadModel(model) {
    stopPlay();
    ctx.model = model; ctx.explore = null; ctx.seq = null; ctx.explorable = false;
    ctx.d = model ? derive(model) : null;
    if (model) {
      const d = ctx.d, r = model.result || {};
      ctx.explorable = !!(d.g && d.n > 0 && !d.trace && !model.error && !ERROR_KINDS[r.status]);
      if (d.trace && d.trace.steps.length) ctx.seq = buildSeq(d.trace.steps, d.vars, d.trace);
    }
    graph.resetWhole();
    graph.render();
    const at = bus.get().activeStep;
    timeline.render(ctx.seq, at);
    trace.render(ctx.seq, at);
    emitLiveStep("model");
  }

  // ---- walking a passing model

  function treePath(id) {
    const g = ctx.d.g, out = [];
    for (let s = id, guard = 0; s >= 0 && guard <= ctx.d.n; guard++) {
      out.push({ state: s, action: g.parent[s] >= 0 ? ctx.d.actName(g.in_act[s]) : null });
      if (ctx.d.inits.has(s)) break;
      s = g.parent[s];
    }
    out.reverse();
    out[0].action = null;
    return out;
  }
  function walkSeq() {
    const d = ctx.d;
    return buildSeq(ctx.explore.path.map((p) => ({ state: p.state, action: p.action, action_detail: null, values: d.valuesOf(p.state) || {} })), d.vars, { kind: "walk" });
  }
  /** Pushes the walk's current step to the bus and to all three views. */
  function syncWalk(source, rebuilt) {
    const ex = ctx.explore, cur = ex.path[ex.cursor];
    if (rebuilt) ctx.seq = walkSeq();
    internal = true;
    try {
      if (!bus.get().exploring) bus.setExploring(true, source);
      bus.selectState(cur.state, source);
      bus.highlightAction(cur.action, source);
    } finally { internal = false; }
    if (rebuilt) { timeline.render(ctx.seq, ex.cursor); trace.render(ctx.seq, ex.cursor); }
    else { timeline.setActive(ex.cursor, source); trace.setActive(ex.cursor, source); }
    graph.setSelection(source);
    graph.setWalk();
    emitLiveStep(source);
  }
  ctx.walkTo = (id, action, source) => {
    if (!ctx.explorable || id === null || id === undefined) return;
    if (!ctx.explore) {
      // First click: the walk starts at Init and runs to the clicked state along the BFS tree.
      const path = treePath(id);
      ctx.explore = { path, cursor: path.length - 1 };
      syncWalk(source, true);
      return;
    }
    const ex = ctx.explore;
    const cur = ex.path[ex.cursor].state;
    const onPath = ex.path.findIndex((p) => p.state === id);
    const succ = cur === id ? null : ctx.d.succsOf(cur).find((sc) => sc.to === id);
    if (succ) { ex.path.length = ex.cursor + 1; ex.path.push({ state: id, action: action ?? succ.acts[0] ?? null }); ex.cursor++; }
    else if (cur !== id && onPath >= 0) ex.cursor = onPath;
    else if (cur !== id) { ex.path = treePath(id); ex.cursor = ex.path.length - 1; }
    syncWalk(source, true);
  };
  ctx.exploreBack = () => {
    const ex = ctx.explore;
    if (!ex || ex.path.length < 2) return;
    ex.path.length = Math.max(1, ex.cursor);
    ex.cursor = ex.path.length - 1;
    syncWalk("graph", true);
  };
  ctx.exploreRestart = () => {
    const ex = ctx.explore;
    if (!ex) return;
    ex.path.length = 1; ex.cursor = 0;
    syncWalk("graph", true);
  };
  function endWalk() {
    ctx.explore = null; ctx.seq = null;
    timeline.render(null, 0); trace.render(null, 0);
    graph.setSelection("init"); graph.setWalk();
  }

  // ---- autoplay (supports both failing traces and passing explorable graphs)

  function buildAutoTour(d) {
    if (!d || !d.g || !d.g.init_indices.length) return [];
    const init = d.g.init_indices[0];
    const limit = Math.min(24, Math.max(d.n + 1, 6));
    const visited = new Set([init]);
    const tour = [{ state: init, action: null }];
    let cur = init;
    for (let step = 0; step < limit; step++) {
      const succs = d.succsOf(cur).filter((sc) => sc.to !== cur);
      if (succs.length === 0) break;
      const fresh = succs.find((sc) => !visited.has(sc.to));
      if (fresh) {
        visited.add(fresh.to);
        tour.push({ state: fresh.to, action: fresh.acts[0] ?? null });
        cur = fresh.to;
      } else {
        const backToInit = tour.length >= 2 ? succs.find((sc) => sc.to === init) : null;
        if (backToInit) tour.push({ state: init, action: backToInit.acts[0] ?? null });
        break;
      }
    }
    return tour;
  }

  function stopPlay() { if (playTimer) { clearInterval(playTimer); playTimer = 0; } }
  function startPlay() {
    stopPlay();
    const ms = speedInfo(bus.get().playSpeed).ms;
    if (ctx.model && ctx.model.trace && ctx.model.trace.steps.length > 1) {
      if (bus.get().activeStep >= ctx.model.trace.steps.length - 1) bus.setActiveStep(0, "timeline");
      playTimer = setInterval(() => {
        const st = bus.get();
        if (!st.playing || !st.model || !st.model.trace) { stopPlay(); return; }
        bus.setActiveStep(st.activeStep + 1, "timeline");
      }, ms);
      return;
    }
    if (ctx.explorable && ctx.d && ctx.d.n > 1) {
      const tour = buildAutoTour(ctx.d);
      if (tour.length < 2) { bus.setPlaying(false, "timeline"); return; }
      const ex = ctx.explore;
      const atEnd = !ex || !ex.tour || ex.cursor >= ex.tour.length - 1;
      if (atEnd) {
        ctx.explore = { path: [tour[0]], cursor: 0, tour };
        syncWalk("timeline", true);
      }
      playTimer = setInterval(() => {
        const st = bus.get();
        if (!st.playing || !ctx.explore || !ctx.explore.tour) { stopPlay(); return; }
        const curEx = ctx.explore;
        if (curEx.cursor < curEx.path.length - 1) {
          curEx.cursor++;
          syncWalk("timeline", false);
        } else if (curEx.path.length < curEx.tour.length) {
          curEx.path.push(curEx.tour[curEx.path.length]);
          curEx.cursor = curEx.path.length - 1;
          syncWalk("timeline", true);
        }
        if (curEx.cursor >= curEx.tour.length - 1) {
          stopPlay();
          bus.setPlaying(false, "timeline");
        }
      }, ms);
      return;
    }
    bus.setPlaying(false, "timeline");
  }

  function onBus(state, changed, source) {
    try {
      if (changed.includes("model")) { loadModel(state.model); return; }
      if (!ctx.model) return;
      const stepped = changed.includes("activeStep");
      const t0 = stepped ? performance.now() : 0;
      if (stepped || changed.includes("selectedStateId")) {
        if (!internal && ctx.explore && state.selectedStateId !== null && state.selectedStateId !== ctx.explore.path[ctx.explore.cursor].state) {
          ctx.walkTo(state.selectedStateId, null, source);
        } else if (!internal || !ctx.explore) {
          graph.setSelection(source);
          if (ctx.seq && !ctx.explore && stepped) { timeline.setActive(state.activeStep, source); trace.setActive(state.activeStep, source); }
        }
      }
      if (changed.includes("highlightedAction")) {
        graph.setHighlight(state.highlightedAction);
        timeline.setHighlight(state.highlightedAction);
        trace.setHighlight(state.highlightedAction);
      }
      if (changed.includes("playSpeed")) {
        timeline.setPace(state.playSpeed);
        if (state.playing) startPlay();
      }
      if (changed.includes("playing")) { timeline.setPlaying(state.playing); if (state.playing) startPlay(); else stopPlay(); }
      if (changed.includes("exploring") && !state.exploring && ctx.explore && !internal) endWalk();
      if (stepped || changed.includes("selectedStateId") || changed.includes("highlightedAction")) emitLiveStep(source);
      if (stepped) perf.lastStepMs = performance.now() - t0;
    } catch (err) { fail(err); }
  }

  const off = bus.subscribe(onBus);
  try { loadModel(bus.get().model); } catch (err) { fail(err); }

  return {
    destroy() {
      off(); stopPlay();
      graph.destroy(); timeline.destroy(); trace.destroy();
    },
  };
}
