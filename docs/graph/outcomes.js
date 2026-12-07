// Outcome views that draw no state graph (WP-B): proof schematic, error location, summary with the
// depth wave. NEON §3.5. Everything here is plain DOM; the graph canvas is graph/view.js.

import { h, svg, fmt, plural } from "./dom.js";

const ERROR_KINDS = { parse_error: "parse", config_error: "config", runtime_error: "runtime" };
export const WHOLE_MAX = 5000;

/**
 * States per BFS depth as bars. Full size: a slider that reads one depth at a time (hover or arrow keys).
 * Compact (180 x 44): a picture; a click on a bar calls onPick(depth).
 * mark = { depth, word } paints one bar in the accent colour (the violation or the deadlock).
 */
export function depthWave(counts, { compact = false, onPick = null, mark = null } = {}) {
  if (!Array.isArray(counts) || !counts.length) throw new Error("depthWave: level counts are required");
  const n = counts.length;
  const max = counts.reduce((a, b) => Math.max(a, b), 1);
  const peak = counts.indexOf(max) + 1;
  const total = counts.reduce((a, b) => a + b, 0);
  const bars = counts.map((c, i) => h("i", {
    class: "viz-wave-bar" + (mark && mark.depth === i + 1 ? " is-mark" : ""),
    style: `height:${Math.max(3, Math.round((c / max) * 100))}%`,
  }));
  const say = (d) => `Depth ${fmt(d)}: ${plural(counts[d - 1], "state", "states")}`;
  const summary = `States per depth: ${plural(total, "state", "states")} over ${plural(n, "depth", "depths")}, most at depth ${fmt(peak)} (${fmt(max)}).`
    + (mark ? ` ${mark.word} at depth ${fmt(mark.depth)}.` : "");
  let cur = 0;
  const strip = h("div", { class: "viz-wave-bars" + (n > 90 ? " is-tight" : "") }, bars);
  const depthAt = (e) => {
    const r = strip.getBoundingClientRect();
    return Math.max(1, Math.min(n, Math.floor(((e.clientX - r.left) / Math.max(1, r.width)) * n) + 1));
  };
  function setCurrent(depth) {
    const d = depth && depth >= 1 && depth <= n ? depth : 0;
    if (d === cur) return;
    if (cur) bars[cur - 1].classList.remove("is-current");
    cur = d;
    if (cur) bars[cur - 1].classList.add("is-current");
  }

  if (compact) {
    strip.setAttribute("role", "img");
    strip.setAttribute("aria-label", summary);
    if (onPick) strip.addEventListener("click", (e) => onPick(depthAt(e)));
    return { el: h("div", { class: "viz-wave is-compact" + (onPick ? " is-pick" : "") }, strip), setCurrent };
  }

  const readout = h("p", { class: "viz-wave-readout viz-num" });
  function read(d) {
    setCurrent(d);
    readout.textContent = say(d);
    strip.setAttribute("aria-valuenow", String(d));
    strip.setAttribute("aria-valuetext", say(d));
  }
  for (const [k, v] of Object.entries({ role: "slider", tabindex: "0", "aria-label": "States per depth", "aria-valuemin": "1", "aria-valuemax": String(n), "aria-orientation": "horizontal" })) strip.setAttribute(k, v);
  strip.addEventListener("pointermove", (e) => read(depthAt(e)));
  strip.addEventListener("pointerdown", (e) => read(depthAt(e)));
  strip.addEventListener("keydown", (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const to = { ArrowRight: cur + 1, ArrowUp: cur + 1, ArrowLeft: cur - 1, ArrowDown: cur - 1, Home: 1, End: n, PageUp: cur + 10, PageDown: cur - 10 }[e.key];
    if (to === undefined) return;
    e.preventDefault(); e.stopPropagation();
    read(Math.max(1, Math.min(n, to)));
  });
  read(peak);
  const el = h("div", { class: "viz-wave" }, strip, readout,
    h("div", { class: "viz-wave-axis viz-num" }, h("span", null, "Depth 1"),
      h("span", null, `Peak: ${plural(max, "state", "states")} at depth ${fmt(peak)}`), h("span", null, `Depth ${fmt(n)}`)));
  return { el, setCurrent };
}

function proofGlyphs(kind, k) {
  // Circles are states; a tick means the invariant holds there. Dashed circles are any states, reachable or not.
  const count = Math.max(1, Math.min(4, kind === "base" ? k + 1 : Math.max(1, k)));
  const step = 44, rad = 11, total = count + (kind === "step" ? 1 : 0);
  const w = total * step + 4, kids = [];
  for (let i = 0; i < total; i++) {
    const cx = 16 + i * step, cy = 18, target = kind === "step" && i === total - 1;
    if (i > 0) kids.push(svg("path", { class: "viz-proof-arrow", d: `M${cx - step + rad + (kind === "base" && i === 1 ? 6 : 3)} ${cy}H${cx - rad - 4}m-5 -4 5 4 -5 4` }));
    if (kind === "base" && i === 0) kids.push(svg("circle", { class: "viz-proof-ring", cx, cy, r: rad + 3.5 }));
    kids.push(svg("circle", { class: "viz-proof-state" + (kind === "step" && !target ? " is-any" : "") + (target ? " is-target" : ""), cx, cy, r: rad }));
    kids.push(svg("path", { class: "viz-proof-tick", d: `M${cx - 4.5} ${cy + 0.5}l3 3.2 6 -7` }));
  }
  return svg("svg", { class: "viz-proof-art", viewBox: `0 0 ${w} 36`, width: w, height: 36, "aria-hidden": "true", focusable: "false" }, kids);
}

export function proofView(model) {
  const r = model.result || {}, sym = model.symbolic || { k: r.symbolic_k ?? 0, proved: !!r.symbolic_proved, invariant: null };
  const k = sym.k ?? 0;
  const inv = sym.invariant || "the invariant";
  const invEl = () => (sym.invariant ? h("code", { class: "viz-code" }, sym.invariant) : "the invariant");
  if (!sym.proved) {
    return h("div", { class: "viz-panel viz-proof" },
      h("p", { class: "viz-lead" }, `The induction on ${inv} did not close at depth ${k}, and no counterexample was found.`));
  }
  const baseText = k === 0
    ? ["Every initial state satisfies ", invEl(), "."]
    : ["Init and every path of up to ", h("span", { class: "viz-num" }, String(sym.base_ok_through ?? k)), ` ${k === 1 ? "step" : "steps"} from it satisfy `, invEl(), "."];
  const stepText = k <= 1
    ? ["From any state that satisfies ", invEl(), ", every next state satisfies it too."]
    : ["After any ", h("span", { class: "viz-num" }, String(k)), " consecutive states that satisfy ", invEl(), ", the next state satisfies it too."];
  return h("div", { class: "viz-panel viz-proof" },
    h("p", { class: "viz-lead" }, invEl(), " holds in every reachable state, however large the domains are."),
    h("ol", { class: "viz-proof-steps" },
      h("li", null, proofGlyphs("base", k), h("div", null, h("strong", null, "Base case"), h("p", null, baseText))),
      h("li", null, proofGlyphs("step", k), h("div", null, h("strong", null, "Inductive step"), h("p", null, stepText)))),
    k >= 1 ? h("p", { class: "viz-sub" }, "Induction depth k = ", h("span", { class: "viz-num" }, String(k))) : null);
}

/** Where the error is and a way to get there. The message itself is the verdict's job (shell). */
export function errorView(model) {
  const r = model.result || {};
  const err = model.error || { kind: ERROR_KINDS[r.status] || "runtime", message: r.message || null, line: null, col: null, file: null };
  const editor = err.kind === "config" || (err.file && /\.cfg$/.test(err.file)) ? "cfg" : "tla";
  const where = err.line ? `Line ${err.line}${err.col ? `, column ${err.col}` : ""}${err.file ? ` of ${err.file}` : ""}`
    : err.file ? `In ${err.file}. No line number was reported.` : "No line number was reported for this error.";
  const go = err.line ? h("button", { type: "button", class: "viz-btn", "data-action": "goto-line" }, `Go to line ${err.line}`) : null;
  if (go) {
    go.addEventListener("click", () => {
      window.dispatchEvent(new CustomEvent("tiger:goto-line", { detail: { editor, line: err.line, col: err.col ?? 1 } }));
    });
  }
  // The verdict already states the location; with a line number the button carries it alone.
  return h("div", { class: "viz-panel viz-error", "data-error-kind": err.kind }, go || h("p", { class: "viz-error-loc viz-lead viz-num" }, where));
}

/** A result without a drawable graph: one sentence, and the depth wave when the level counts are known. */
export function summaryView(model) {
  const r = model.result || {};
  const distinct = r.distinct ?? 0;
  const big = distinct > WHOLE_MAX;
  // The verdict already gives the count and the outcome; this says only why there is no graph.
  const lead = big ? `Graphs of more than ${fmt(WHOLE_MAX)} states are not drawn.` : "No state graph to draw for this run.";
  const counts = model.level_counts && model.level_counts.length > 1 ? model.level_counts : null;
  return h("div", { class: "viz-panel viz-summary" },
    counts ? depthWave(counts).el : null,
    h("p", { class: "viz-lead viz-num" }, lead));
}
