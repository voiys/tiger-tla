// tiger-tla workbench shell (CONTRACT §5.3): layout, splitters, top bar, example dialog, verdict
// header, editors, run plumbing, share link, global keys. Zero dependencies.
import { createBus } from "./bus.js";

const $ = (id) => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`shell: #${id} is missing from index.html`);
  return el;
};

const SVG_NS = "http://www.w3.org/2000/svg";
const STORAGE_PREFIX = "tiger-tla.workbench.";
const DEFAULT_SPLIT = { main: 40, editors: 68, results: 64 };
const SPLIT_STEP_PX = 16;
const ERROR_STATUSES = new Set(["parse_error", "config_error", "runtime_error", "engine-failed", "boot-failed"]);
const IS_MAC = /mac|iphone|ipad|ipod/i.test(navigator.userAgentData?.platform || navigator.platform || "");

const numberFormat = new Intl.NumberFormat("en-US");
const msFine = new Intl.NumberFormat("en-US", { style: "unit", unit: "millisecond", maximumFractionDigits: 2 });
const msCoarse = new Intl.NumberFormat("en-US", { style: "unit", unit: "millisecond", maximumFractionDigits: 1 });
const secFormat = new Intl.NumberFormat("en-US", { style: "unit", unit: "second", minimumFractionDigits: 2, maximumFractionDigits: 2 });

const el = {
  topbar: $("topbar"),
  prevExample: $("prev-example"),
  nextExample: $("next-example"),
  examplesButton: $("examples-button"),
  examplesKbd: $("examples-kbd"),
  examplesDialog: $("examples-dialog"),
  examplesSearch: $("examples-search"),
  examplesList: $("examples-list"),
  examplesEmpty: $("examples-empty"),
  examplesEmptyText: $("examples-empty-text"),
  examplesClear: $("examples-clear"),
  examplesClose: $("examples-close"),
  checkPlayButton: $("check-play-button"),
  checkButton: $("check-button"),
  shareButton: $("share-button"),
  optionsButton: $("options-button"),
  optionsDot: $("options-dot"),
  learnButton: $("learn-button"),
  learnDialog: $("learn-dialog"),
  learnBody: $("learn-body"),
  learnClose: $("learn-close"),
  benchmarksButton: $("benchmarks-button"),
  benchmarksDialog: $("benchmarks-dialog"),
  benchmarksBody: $("benchmarks-body"),
  benchmarksClose: $("benchmarks-close"),
  shortcutsPopover: $("shortcuts"),
  optDeadlock: $("opt-deadlock"),
  optSymbolic: $("opt-symbolic"),
  optSymmetry: $("opt-symmetry"),
  workspace: $("workspace"),
  editors: $("editors"),
  results: $("results"),
  splitMain: $("split-main"),
  splitEditors: $("split-editors"),
  splitResults: $("split-results"),
  stepsToggle: $("steps-toggle"),
  outcome: $("outcome"),
  specSource: $("spec-source"),
  specDiagStatus: document.getElementById("spec-diag-status"),
  cfgDiagStatus: document.getElementById("cfg-diag-status"),
  pluscalNote: $("pluscal-note"),
  verdict: $("verdict"),
  verdictGlyph: $("verdict-glyph"),
  verdictTitle: $("verdict-title"),
  verdictDetail: $("verdict-detail"),
  mTime: $("m-time"),
  mDistinct: $("m-distinct"),
  mGenerated: $("m-generated"),
  mDepth: $("m-depth"),
  graphSlot: $("viz-graph-slot"),
  timelineSlot: $("viz-timeline-slot"),
  traceSlot: $("trace-slot"),
  installCmd: $("install-cmd"),
  installCopy: $("install-copy"),
  live: $("live"),
};

const bus = createBus();

// ---------- Per-viewer storage (splitter positions and the steps toggle) ----------

// Storage can be blocked (private windows, site-data settings). The layout works without it, so a
// failure is recorded on <html data-storage="unavailable"> and logged once instead of thrown.
let storageFailureLogged = false;
function storageUnavailable(err) {
  document.documentElement.dataset.storage = "unavailable";
  if (!storageFailureLogged) {
    storageFailureLogged = true;
    console.info(`tiger-tla: pane sizes will not be remembered (${err && err.message ? err.message : err})`);
  }
}

function storageGet(key) {
  try {
    return window.localStorage.getItem(STORAGE_PREFIX + key);
  } catch (err) {
    storageUnavailable(err);
    return null;
  }
}

function storageSet(key, value) {
  try {
    if (value === null) window.localStorage.removeItem(STORAGE_PREFIX + key);
    else window.localStorage.setItem(STORAGE_PREFIX + key, String(value));
  } catch (err) {
    storageUnavailable(err);
  }
}

// ---------- Small helpers ----------

function plural(n, one, many) {
  return n === 1 ? one : many;
}

function count(n, one, many) {
  return `${numberFormat.format(n)} ${plural(n, one, many)}`;
}

function formatMs(ms) {
  if (ms < 1) return msFine.format(ms);
  if (ms < 1000) return msCoarse.format(ms);
  return secFormat.format(ms / 1000);
}

function announce(text) {
  el.live.textContent = "";
  // A fresh text node after a frame makes a repeated message announce again.
  requestAnimationFrame(() => { el.live.textContent = text; });
}

function prefersReducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function isSplitLayout() {
  return getComputedStyle(el.splitMain).display !== "none";
}

// ---------- Editors (CONTRACT §5.3 adapter) ----------

function textareaAdapter(textarea) {
  return {
    element: textarea,
    getText: () => textarea.value,
    setText: (s) => { textarea.value = s; },
    onChange: (fn) => { textarea.addEventListener("input", () => fn()); },
    focus: () => textarea.focus(),
    gotoLine(line, col) {
      const text = textarea.value;
      const lines = text.split("\n");
      const index = Math.max(0, Math.min(lines.length - 1, line - 1));
      let start = 0;
      for (let i = 0; i < index; i++) start += lines[i].length + 1;
      const end = start + lines[index].length;
      const caret = col && col > 0 ? Math.min(end, start + col - 1) : start;
      textarea.focus();
      textarea.setSelectionRange(col && col > 0 ? caret : start, end, "forward");
      const lineHeight = parseFloat(getComputedStyle(textarea).lineHeight) || 20;
      textarea.scrollTop = Math.max(0, index * lineHeight - textarea.clientHeight / 3);
    },
  };
}

const slots = {
  tla: { slotEl: $("tla-editor-slot"), labelId: "tla-heading", adapter: null },
  cfg: { slotEl: $("cfg-editor-slot"), labelId: "cfg-heading", adapter: null },
};

let suppressEditorChange = 0;

function editorFacade(name) {
  return {
    getText: () => slots[name].adapter.getText(),
    setText: (s) => setEditorText(name, s),
    focus: () => slots[name].adapter.focus(),
    get element() { return slots[name].adapter.element; },
  };
}

const editors = { tla: editorFacade("tla"), cfg: editorFacade("cfg") };

function setEditorText(name, text) {
  // Adapters may or may not fire onChange for programmatic writes; either way it is not a user edit.
  suppressEditorChange += 1;
  try {
    slots[name].adapter.setText(String(text ?? ""));
  } finally {
    suppressEditorChange -= 1;
  }
}

function attachAdapter(name, adapter) {
  slots[name].adapter = adapter;
  adapter.onChange(() => {
    if (suppressEditorChange > 0) return;
    if (slots[name].adapter !== adapter) return; // a replaced adapter no longer speaks for the slot
    onEditorEdited();
  });
}

function mountEditor(name, adapter) {
  const slot = slots[name];
  if (!slot) throw new TypeError(`mountEditor: unknown slot "${name}" (expected "tla" or "cfg")`);
  for (const method of ["getText", "setText", "onChange", "focus"]) {
    if (!adapter || typeof adapter[method] !== "function") {
      throw new TypeError(`mountEditor: adapter.${method} must be a function`);
    }
  }
  if (!(adapter.element instanceof HTMLElement)) {
    throw new TypeError("mountEditor: adapter.element must be an HTMLElement");
  }
  const text = slot.adapter.getText();
  const hadFocus = slot.slotEl.contains(document.activeElement);
  slot.slotEl.replaceChildren(adapter.element);
  const labellable = adapter.element.matches("textarea, input, [contenteditable]");
  if (labellable && !adapter.element.hasAttribute("aria-label") && !adapter.element.hasAttribute("aria-labelledby")) {
    adapter.element.setAttribute("aria-labelledby", slot.labelId);
  }
  attachAdapter(name, adapter);
  setEditorText(name, text);
  if (hadFocus) adapter.focus();
}

attachAdapter("tla", textareaAdapter($("tla-editor")));
attachAdapter("cfg", textareaAdapter($("cfg-editor")));

function gotoLine(name, line, col) {
  const slot = slots[name];
  if (!slot) throw new Error(`tiger:goto-line: unknown editor "${name}"`);
  if (!Number.isInteger(line) || line < 1) throw new Error(`tiger:goto-line: bad line ${line}`);
  if (!isSplitLayout()) slot.slotEl.scrollIntoView({ block: "center", behavior: prefersReducedMotion() ? "auto" : "smooth" });
  if (typeof slot.adapter.gotoLine === "function") slot.adapter.gotoLine(line, col ?? null);
  else slot.adapter.focus();
}

// ---------- Presets and options ----------

let PRESETS = [];
let PRESET_GROUPS = [];
let DEFAULT_PRESET_ID = null;
let findPreset = () => null;
let viz = null;
let learnMod = null;
let benchmarksMod = null;

let activePreset = null;   // the preset last loaded into the editors, or null
let sourceLabel = "";      // shown beside "Spec" when no preset is active

function neighborPreset(delta) {
  if (PRESETS.length === 0) return null;
  const idx = activePreset ? PRESETS.findIndex((p) => p.id === activePreset.id) : -1;
  if (idx < 0) return PRESETS[delta > 0 ? 0 : PRESETS.length - 1];
  const next = idx + delta;
  if (next < 0 || next >= PRESETS.length) return null;
  return PRESETS[next];
}

function updateExampleStepper() {
  const total = PRESETS.length;
  const idx = activePreset ? PRESETS.findIndex((p) => p.id === activePreset.id) : -1;
  const atFirst = total === 0 || idx === 0;
  const atLast = total === 0 || idx === total - 1;
  const prev = neighborPreset(-1);
  const next = neighborPreset(1);

  el.prevExample.disabled = atFirst;
  if (atFirst) {
    const label = total > 0 ? `First example (1 of ${total})` : "No previous example";
    el.prevExample.setAttribute("aria-label", label);
    el.prevExample.title = label;
  } else if (prev) {
    const label = `Previous example (${idx} of ${total}): ${prev.name} ([)`;
    el.prevExample.setAttribute("aria-label", label);
    el.prevExample.title = label;
  }

  el.nextExample.disabled = atLast;
  if (atLast) {
    const label = total > 0 ? `Last example (${total} of ${total})` : "No next example";
    el.nextExample.setAttribute("aria-label", label);
    el.nextExample.title = label;
  } else if (next) {
    const label = `Next example (${idx + 2} of ${total}): ${next.name} (])`;
    el.nextExample.setAttribute("aria-label", label);
    el.nextExample.title = label;
  }
}

function stepExample(delta) {
  const target = neighborPreset(delta);
  if (!target) return;
  loadPreset(target.id, { run: false });
  check({ reveal: true });
}

function options() {
  return { deadlock: el.optDeadlock.checked, symbolic: el.optSymbolic.checked, symmetry: el.optSymmetry.checked };
}

function presetIsUnedited() {
  return !!activePreset && editors.tla.getText() === activePreset.tla && editors.cfg.getText() === activePreset.cfg;
}

function updateSourceNote() {
  let text = sourceLabel;
  if (activePreset) text = presetIsUnedited() ? activePreset.name : `${activePreset.name}, edited`;
  el.specSource.textContent = text;
  el.specSource.title = text;
  el.pluscalNote.hidden = !/--(?:fair\s+)?algorithm\b/.test(editors.tla.getText());
}

function fillEditors({ tla, cfg, deadlock, symbolic, symmetry }) {
  suppressEditorChange += 1;
  try {
    slots.tla.adapter.setText(String(tla ?? ""), { deferSync: true });
    slots.cfg.adapter.setText(String(cfg ?? ""), { deferSync: true });
  } finally {
    suppressEditorChange -= 1;
  }
  if (cmWorkspace && cmWorkspace.isConnected && cmWorkspace.isConnected()) {
    cmWorkspace.client.sync();
    cmWorkspace.refreshAllSemantics();
  }
  el.optDeadlock.checked = !!deadlock;
  el.optSymbolic.checked = !!symbolic;
  el.optSymmetry.checked = !!symmetry;
  syncOptionsIndicator();
}

function syncOptionsIndicator() {
  const active = [];
  if (el.optSymbolic.checked) active.push("Symbolic");
  if (el.optSymmetry.checked) active.push("Symmetry");
  el.optionsDot.hidden = active.length === 0;
  const label = active.length > 0 ? `Checker options (${active.join(", ")} on)` : "Checker options";
  el.optionsButton.setAttribute("aria-label", label);
  el.optionsButton.title = label;
}

// The page path without the one-shot loading parameters, so that a reload shows what the address
// bar's fragment says and not the example or fixture the page was first opened with.
function pagePath() {
  const query = new URLSearchParams(window.location.search);
  for (const key of ["preset", "__fixture", "__state"]) query.delete(key);
  const rest = query.toString();
  return window.location.pathname + (rest ? `?${rest}` : "");
}

function loadPreset(id, { run = true, updateUrl = true } = {}) {
  const preset = findPreset(id);
  if (!preset) throw new Error(`No example called "${id}"`);
  activePreset = preset;
  sourceLabel = "";
  fillEditors(preset);
  updateSourceNote();
  updateExampleStepper();
  if (updateUrl) window.history.replaceState(null, "", `${pagePath()}#preset=${encodeURIComponent(preset.id)}`);
  if (run) check();
  return preset;
}

function onEditorEdited() {
  updateSourceNote();
  markStale();
}

// ---------- Verdict ----------

const GLYPHS = {
  ok: [["path", { d: "M4.5 10.5 8 14l7.5-8" }]],
  fail: [["path", { d: "M5.5 5.5l9 9M14.5 5.5l-9 9" }]],
  error: [["circle", { cx: 10, cy: 10, r: 7.25 }], ["path", { d: "M10 6.25v4.5M10 13.6v.1" }]],
};

function glyph(kind) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 20 20");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("focusable", "false");
  for (const [tag, attrs] of GLYPHS[kind]) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    svg.appendChild(node);
  }
  return svg;
}

// Trace facts for the title. Prefer the parsed model; fall back to the engine's trace text so the
// title is right even when a model has no parsed trace.
function traceFacts(model) {
  const trace = model.trace;
  if (trace && Array.isArray(trace.steps) && trace.steps.length > 0) {
    return { steps: trace.steps.length, loopTo: Number.isInteger(trace.loop_to) ? trace.loop_to : null, stuttering: !!trace.stuttering };
  }
  const text = model.result && typeof model.result.trace_text === "string" ? model.result.trace_text : "";
  const steps = (text.match(/^State \d+:/gm) || []).length;
  const back = text.match(/^Back to state (\d+)/m);
  return { steps, loopTo: back ? Number(back[1]) - 1 : null, stuttering: /^(?:\d+:\s*)?Stuttering/m.test(text) };
}

function invariantNames(model) {
  if (model.symbolic && model.symbolic.invariant) return [model.symbolic.invariant];
  const cfg = model.spec && typeof model.spec.cfg === "string" ? model.spec.cfg : editors.cfg.getText();
  const names = [];
  let inSection = false;
  for (const raw of cfg.split("\n")) {
    const line = raw.replace(/\\\*.*$/, "").trim();
    if (!line) continue;
    const m = line.match(/^INVARIANTS?\b(.*)$/);
    if (m) { inSection = true; names.push(...m[1].trim().split(/[\s,]+/).filter(Boolean)); continue; }
    if (/^[A-Z_]+\b/.test(line) && /^(?:INIT|NEXT|SPECIFICATION|PROPERTY|PROPERTIES|CONSTANTS?|CONSTRAINTS?|ACTION_CONSTRAINTS?|SYMMETRY|VIEW|CHECK_DEADLOCK|ALIAS|POSTCONDITION)\b/.test(line)) { inSection = false; continue; }
    if (inSection) names.push(...line.split(/[\s,]+/).filter(Boolean));
  }
  return names;
}

function errorLine(model) {
  if (model.error && Number.isInteger(model.error.line)) return model.error.line;
  const m = /\bline (\d+)/i.exec(model.result.message ?? "");
  return m ? Number(m[1]) : null;
}

// -> { tone: "ok" | "fail" | "error" | "neutral", glyph, title, message, notes[] }
function describe(model) {
  const r = model.result;
  const name = r.violated_name || null;
  const facts = traceFacts(model);
  const notes = [];
  const out = { tone: "fail", glyph: "fail", title: "", message: null, notes };

  if (r.translated_pluscal) notes.push("Translated from PlusCal before checking.");
  if (r.auto_sym_fallback) notes.push(`Symmetry was not applied: ${r.auto_sym_fallback}`);

  switch (r.status) {
    case "ok": {
      out.tone = "ok";
      out.glyph = "ok";
      const symbolicK = model.symbolic && Number.isInteger(model.symbolic.k) ? model.symbolic.k : r.symbolic_k;
      const proved = r.symbolic_proved || (model.symbolic && model.symbolic.proved);
      const symmetric = r.auto_sym_active || !!model.symmetry;
      if (proved) {
        const names = invariantNames(model);
        const subject = names.length === 1 ? `Rule ${names[0]}` : names.length > 1 ? `${numberFormat.format(names.length)} rules` : "All rules";
        out.title = `${subject} proved for every size`;
        notes.push(
          Number.isInteger(symbolicK) && symbolicK >= 1
            ? `Holds for every possible starting value (proof depth k = ${numberFormat.format(symbolicK)}), so states were not listed.`
            : "Holds for every possible starting value, so states were not listed.",
        );
      } else if (symmetric) {
        const canonical = model.symmetry && Number.isFinite(model.symmetry.canonical_distinct) ? model.symmetry.canonical_distinct : r.distinct;
        const raw = model.symmetry && Number.isFinite(model.symmetry.raw_distinct) ? model.symmetry.raw_distinct : null;
        out.title = `All rules held across ${count(canonical, "unique shape", "unique shapes")}`;
        if (raw !== null) out.title += ` (${count(raw, "state", "states")})`;
        if (r.auto_sym_blocks > 0) {
          notes.push(`Symmetry merged ${count(r.auto_sym_blocks, "group", "groups")} of interchangeable values (${count(r.auto_sym_elems, "value", "values")}).`);
        }
      } else {
        out.title = `All rules held across ${count(r.distinct, "state", "states")}`;
        if (r.symbolic_active) notes.push(r.symbolic_k >= 1 ? `Checked symbolically to depth k = ${numberFormat.format(r.symbolic_k)}.` : "Checked symbolically.");
      }
      break;
    }
    case "invariant":
      out.title = (name ? `Rule ${name}` : "A rule") + " broken" + (facts.steps > 0 ? ` at step ${numberFormat.format(facts.steps)}` : "");
      break;
    case "deadlock":
      out.title = facts.steps > 0 ? `Got stuck after ${count(facts.steps, "step", "steps")}` : "Got stuck — no next move";
      notes.push("No next action is allowed from this state.");
      break;
    case "property": {
      const subject = name ?? "Expected outcome";
      if (facts.steps > 0 && facts.loopTo !== null) {
        const from = facts.loopTo + 1;
        out.title = from >= facts.steps
          ? `${subject} never happened: step ${numberFormat.format(facts.steps)} loops forever`
          : `${subject} never happened: steps ${numberFormat.format(from)}–${numberFormat.format(facts.steps)} loop forever`;
      } else if (facts.steps > 0 && facts.stuttering) {
        out.title = `${subject} never happened: stuck idle after step ${numberFormat.format(facts.steps)}`;
      } else {
        out.title = `${subject} never happened`;
      }
      break;
    }
    case "action_property":
      out.title = (name ? `Step rule ${name}` : "A step rule") + " broken" + (facts.steps > 0 ? ` at step ${numberFormat.format(facts.steps)}` : "");
      break;
    case "assumption":
      out.title = name ? `Starting rule ${name} is false` : "A starting rule is false";
      out.message = r.message;
      break;
    case "assertion":
      out.title = facts.steps > 0 ? `Check failed at step ${numberFormat.format(facts.steps)}` : "Check failed";
      out.message = r.message;
      break;
    case "tautology":
      out.tone = "error";
      out.glyph = "error";
      out.title = name ? `Check ${name} is always true` : "A check is always true";
      out.message = r.message;
      break;
    case "parse_error":
    case "config_error": {
      const line = errorLine(model);
      const what = r.status === "parse_error" ? "The spec has a parse error" : "The config has an error";
      out.tone = "error";
      out.glyph = "error";
      out.title = line !== null ? `${what} on line ${numberFormat.format(line)}` : what;
      out.message = (model.error && model.error.message) || r.message || null;
      break;
    }
    case "runtime_error":
      out.tone = "error";
      out.glyph = "error";
      out.title = "The checker stopped with an error";
      // A few failures are worded in terms of the checker's internals; say those plainly and keep
      // the original in the console for whoever debugs it.
      if (r.message && /wasm|pointer|alloc/i.test(r.message)) {
        console.error(`tiger-tla: checker failure: ${r.message}`);
        out.message = "The checker returned no result for this spec.";
      } else {
        out.message = r.message || null;
      }
      break;
    default:
      out.tone = "error";
      out.glyph = "error";
      out.title = `The checker stopped with exit code ${r.exit_code}`;
      out.message = r.message || null;
  }
  return out;
}

function setMetric(dd, value, text) {
  const data = document.createElement("data");
  if (text === null) {
    data.value = "";
    data.textContent = "–";
    const sr = document.createElement("span");
    sr.className = "sr-only";
    sr.textContent = " (not available)";
    dd.replaceChildren(data, sr);
  } else {
    data.value = String(value);
    data.textContent = text;
    dd.replaceChildren(data);
  }
}

function renderMetrics(result) {
  const r = result || {};
  const enumerated = !!result && !ERROR_STATUSES.has(r.status) && !r.symbolic_proved && !r.symbolic_active;
  const hasDepth = !!result && !ERROR_STATUSES.has(r.status) && !r.symbolic_proved && Number.isFinite(r.depth) && (enumerated || r.depth > 0);
  const num = (v) => (enumerated && Number.isFinite(v) ? numberFormat.format(v) : null);
  setMetric(el.mTime, r.elapsed_ms, Number.isFinite(r.elapsed_ms) && r.elapsed_ms > 0 ? formatMs(r.elapsed_ms) : null);
  setMetric(el.mDistinct, r.distinct, num(r.distinct));
  setMetric(el.mGenerated, r.generated, num(r.generated));
  setMetric(el.mDepth, r.depth, hasDepth ? numberFormat.format(r.depth) : null);
}

let stopTimer = 0;
let checkUiTimer = 0;

// view: { status, tone, glyph?, title, message?, notes?, actions?: [{label, run}], result? }
function renderVerdict(view, { quiet = false } = {}) {
  window.clearTimeout(stopTimer);
  window.clearTimeout(checkUiTimer);
  delete el.verdict.dataset.checking;
  el.verdict.dataset.status = view.status;
  el.verdict.dataset.tone = view.tone;
  delete el.verdict.dataset.stale;

  if (view.glyph) {
    el.verdictGlyph.replaceChildren(glyph(view.glyph));
    el.verdictGlyph.hidden = false;
  } else {
    el.verdictGlyph.replaceChildren();
    el.verdictGlyph.hidden = true;
  }
  el.verdictTitle.textContent = view.title;

  const detail = [];
  if (view.message) {
    const p = document.createElement("p");
    p.className = "verdict-message";
    // Checker messages are prose hard-wrapped at 80 columns; rejoin the lines, keep blank-line breaks.
    p.textContent = String(view.message).replace(/([^\n])\n(?!\n)/g, "$1 ");
    detail.push(p);
  }
  for (const note of view.notes ?? []) {
    const p = document.createElement("p");
    if (typeof note === "string") {
      p.textContent = note;
    } else if (note && typeof note === "object") {
      p.append(document.createTextNode(note.text ?? ""));
      if (note.ref && note.ref.url) {
        const a = document.createElement("a");
        a.className = "verdict-ref-link";
        a.href = note.ref.url;
        a.target = "_blank";
        a.rel = "noopener";
        a.textContent = `${note.ref.label} ↗`;
        p.append(a);
      } else if (note.learnTab) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "verdict-ref-link";
        b.textContent = note.learnLabel || "Syntax guide";
        b.addEventListener("click", () => openLearn(note.learnTab));
        p.append(b);
      }
    }
    detail.push(p);
  }
  for (const action of view.actions ?? []) detail.push(actionButton(action));
  el.verdictDetail.replaceChildren(...detail);
  el.verdictDetail.hidden = detail.length === 0;

  renderMetrics(view.result ?? null);
  if (!quiet) announce([view.title, view.message].filter(Boolean).join(". "));
}

function actionButton({ label, run }) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "btn btn-small";
  button.textContent = label;
  button.addEventListener("click", run);
  return button;
}

function addVerdictNote(text, key) {
  if (key && el.verdictDetail.querySelector(`[data-note="${key}"]`)) return;
  const p = document.createElement("p");
  if (key) p.dataset.note = key;
  p.textContent = text;
  el.verdictDetail.append(p);
  el.verdictDetail.hidden = false;
}

function renderIdle(notes = []) {
  el.results.removeAttribute("data-steps");
  el.stepsToggle.hidden = true;
  renderVerdict({ status: "idle", tone: "neutral", title: "Pick an example or write a spec, then Check", notes }, { quiet: notes.length === 0 });
}

function renderChecking({ stoppable }) {
  window.clearTimeout(stopTimer);
  window.clearTimeout(checkUiTimer);
  const hasPrevious = el.verdict.dataset.status && el.verdict.dataset.status !== "idle" && el.verdict.dataset.status !== "checking";
  const showCheckingState = () => {
    renderVerdict({ status: "checking", tone: "neutral", title: "Checking…" });
    if (stoppable) {
      stopTimer = window.setTimeout(() => {
        if (el.verdict.dataset.status !== "checking") return;
        el.verdictDetail.append(actionButton({ label: "Stop", run: stopCheck }));
        el.verdictDetail.hidden = false;
      }, 540);
    }
  };
  if (hasPrevious && stoppable) {
    // Sub-160 ms checks complete without collapsing the verdict header or shifting the graph below.
    el.verdict.dataset.checking = "true";
    checkUiTimer = window.setTimeout(showCheckingState, 160);
    return;
  }
  showCheckingState();
}

function renderEngineFailed(message) {
  el.results.removeAttribute("data-steps");
  el.stepsToggle.hidden = true;
  renderVerdict({
    status: "engine-failed",
    tone: "error",
    glyph: "error",
    title: "The checker did not load",
    message: message || null,
    notes: ["Your spec is still in the editors. Check your connection, then try again."],
    actions: [{ label: "Try again", run: () => { resetEngine(); check(); } }],
  });
}

function renderModelVerdict(model, extraNotes = []) {
  const view = describe(model);
  const showPresetNote = !ERROR_STATUSES.has(model.result.status) && activePreset && activePreset.note && presetIsUnedited();
  const presetTakeaway = showPresetNote
    ? [activePreset.ref
        ? { text: activePreset.note, ref: activePreset.ref }
        : (activePreset.group === "everyday" || activePreset.group === "bugs" || activePreset.group === "stuck" || activePreset.group === "loops")
          ? { text: activePreset.note, learnTab: "syntax", learnLabel: "Syntax guide" }
          : activePreset.note]
    : [];
  const filteredViewNotes = presetTakeaway.length > 0 && model.result.status === "deadlock"
    ? view.notes.filter((n) => n !== "No next action is allowed from this state.")
    : view.notes;
  renderVerdict({
    status: model.result.status,
    tone: view.tone,
    glyph: view.glyph,
    title: view.title,
    message: view.message,
    notes: [...presetTakeaway, ...filteredViewNotes, ...extraNotes],
    result: model.result,
  });
}

function markStale() {
  const status = el.verdict.dataset.status;
  if (status === "idle" || status === "checking" || el.verdict.dataset.stale) return;
  el.verdict.dataset.stale = "true";
}

// ---------- Engine ----------

let worker = null;
let engineState = "none"; // none | loading | ready | failed
let runSeq = 0;
let queuedJob = null;
const jobs = new Map();   // run id -> { tla, cfg, preset }
const lspHandlers = new Set();
let cmWorkspace = null;

function makeLspTransport() {
  return {
    send(message) {
      ensureEngine();
      if (worker) worker.postMessage({ type: "lsp", payload: message });
    },
    subscribe(handler) {
      lspHandlers.add(handler);
    },
    unsubscribe(handler) {
      lspHandlers.delete(handler);
    },
  };
}

function updateDiagStatus(node, diags) {
  if (!node) return;
  if (!diags || diags.length === 0) {
    node.hidden = true;
    node.textContent = "";
    node.classList.remove("has-error");
    return;
  }
  let errs = 0;
  let warns = 0;
  for (const d of diags) {
    if ((d.severity ?? 1) === 1) errs += 1;
    else warns += 1;
  }
  const parts = [];
  if (errs > 0) parts.push(count(errs, "error", "errors"));
  if (warns > 0) parts.push(count(warns, "warning", "warnings"));
  node.textContent = parts.join(", ");
  node.classList.toggle("has-error", errs > 0);
  node.hidden = false;
}

function resetEngine() {
  if (worker) worker.terminate();
  worker = null;
  engineState = "none";
  queuedJob = null;
  jobs.clear();
  if (cmWorkspace) {
    if (typeof cmWorkspace.disconnect === "function") cmWorkspace.disconnect();
    else if (cmWorkspace.client) cmWorkspace.client.disconnect();
  }
}

// The raw failure names internal files, which mean nothing to the person checking a spec. Keep
// the HTTP status when there is one, say the rest plainly, and leave the raw text in the console.
function engineFailureText(raw) {
  const http = /HTTP (\d{3})/.exec(String(raw ?? ""));
  return http ? `The checker could not be downloaded (HTTP ${http[1]}).` : "The checker could not be started.";
}

function engineFailed(message) {
  resetEngine();
  engineState = "failed";
  bus.setModel(null, "shell");
  if (message) console.error(`tiger-tla: checker failed to load: ${message}`);
  renderEngineFailed(engineFailureText(message));
}

function ensureEngine() {
  if (worker) return;
  engineState = "loading";
  const w = new Worker("worker.js");
  worker = w;
  w.onerror = (ev) => {
    if (worker !== w) return;
    ev.preventDefault();
    engineFailed(ev.message || "The checker file could not be loaded.");
  };
  w.onmessage = (ev) => {
    if (worker !== w) return;
    const msg = ev.data;
    if (msg.type === "ready") {
      engineState = "ready";
      if (cmWorkspace && (!cmWorkspace.isConnected || !cmWorkspace.isConnected())) {
        cmWorkspace.connect(makeLspTransport());
      }
      if (queuedJob) { w.postMessage(queuedJob); queuedJob = null; }
    } else if (msg.type === "lsp") {
      for (const fn of lspHandlers) fn(msg.payload);
    } else if (msg.type === "result") {
      const job = jobs.get(msg.id);
      jobs.delete(msg.id);
      if (msg.id !== runSeq || !job) return; // superseded by a newer check
      handleResult(msg.result, job, msg.id).catch(reportFailure);
    } else if (msg.type === "error") {
      engineFailed(msg.message);
    } else {
      throw new Error(`shell: unexpected message from the checker: ${JSON.stringify(msg)}`);
    }
  };
}

function check({ reveal = false, notes = [], autoplay = false } = {}) {
  const tla = editors.tla.getText();
  const cfg = editors.cfg.getText();
  if (tla.trim() === "") {
    runSeq += 1;
    bus.setModel(null, "shell");
    renderIdle(["The spec is empty."]);
    return;
  }
  runSeq += 1;
  const id = runSeq;
  const opts = options();
  const preset = presetIsUnedited()
    && opts.deadlock === !!activePreset.deadlock && opts.symbolic === !!activePreset.symbolic && opts.symmetry === !!activePreset.symmetry
    ? activePreset : null;
  jobs.set(id, { tla, cfg, preset, notes, autoplay: !!autoplay, title: activePreset ? activePreset.name : null });
  const message = { type: "check", id, tla, cfg, ...opts };
  renderChecking({ stoppable: true });
  ensureEngine();
  if (engineState === "ready") worker.postMessage(message);
  else queuedJob = message; // only the latest request matters while the checker loads
  if (reveal && !isSplitLayout()) {
    el.verdict.scrollIntoView({ block: "start", behavior: prefersReducedMotion() ? "auto" : "smooth" });
  }
}

function stopCheck() {
  resetEngine();
  runSeq += 1;
  bus.setModel(null, "shell");
  renderIdle(["Stopped before the check finished."]);
  ensureEngine();
  el.checkButton.focus();
}

async function fetchFixture(id) {
  const url = `../fixtures/${encodeURIComponent(id)}.json`;
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
  return response.json();
}

async function handleResult(result, job, id) {
  const preset = job.preset;
  let model = viz.modelFromWasmResult(result, {
    id: preset ? preset.id : null,
    title: preset ? preset.name : job.title,
    tla: job.tla,
    cfg: job.cfg,
    rawDistinct: preset && preset.symmetry && preset.tlc ? preset.tlc.distinct : null,
  });
  const notes = [...job.notes];
  if (model.graph === null && preset && preset.fixture) {
    let fixture = null;
    try {
      fixture = await fetchFixture(preset.fixture);
    } catch (err) {
      notes.push(`The full state graph for this example could not be loaded (${err.message}). Showing the trace only.`);
    }
    if (id !== runSeq) return;
    if (fixture) model = viz.mergeFixtureGraph(model, fixture);
  }
  showModel(model, notes);
  if (job.autoplay) {
    window.setTimeout(() => {
      if (id !== runSeq) return;
      bus.setPlaying(true, "shell");
    }, 180);
  }
}

function checkAndPlay() {
  const st = bus.get();
  if (st.playing) {
    bus.setPlaying(false, "shell");
    return;
  }
  const hasPlayable = !!(st.model && ((st.model.trace && st.model.trace.steps.length > 1) || (st.model.graph && st.model.graph.state_count > 1)));
  if (hasPlayable && !el.verdict.dataset.stale && el.verdict.dataset.status !== "idle" && el.verdict.dataset.status !== "checking") {
    if (st.model.trace && st.activeStep >= st.model.trace.steps.length - 1) bus.setActiveStep(0, "shell");
    bus.setPlaying(true, "shell");
    return;
  }
  check({ reveal: true, autoplay: true });
}

function syncCheckPlayButton(playing) {
  const label = playing ? "Pause" : "Play";
  const path = playing ? "M4 3h2.8v10H4zm5.2 0H12v10H9.2z" : "M4.5 3.2 12.5 8 4.5 12.8z";
  el.checkPlayButton.innerHTML = `<svg class="btn-play-glyph" viewBox="0 0 16 16" width="11" height="11" fill="currentColor" aria-hidden="true" focusable="false"><path d="${path}"/></svg><span>${label}</span>`;
  el.checkPlayButton.setAttribute("aria-pressed", String(!!playing));
  el.checkPlayButton.title = playing ? "Pause playback (Space)" : "Check and play step-by-step";
}

function modelExpectsSteps(model) {
  if (!model || !model.result) return false;
  if (ERROR_STATUSES.has(model.result.status)) return false;
  if (model.trace && Array.isArray(model.trace.steps) && model.trace.steps.length > 0) return true;
  const g = model.graph;
  if (g && g.state_count > 1 && !model.result.symbolic_proved) return true;
  return false;
}

function showModel(model, notes = []) {
  if (!model || !model.result || typeof model.result.status !== "string") {
    throw new Error("shell: a model needs result.status");
  }
  // Set the grid mode before bus.setModel so graph.render() measures the final slot height synchronously.
  const expectSteps = modelExpectsSteps(model);
  el.results.toggleAttribute("data-steps", expectSteps);
  el.stepsToggle.hidden = !expectSteps;
  renderModelVerdict(model, notes);
  bus.setModel(model, "shell");
}

// Public: put a finished GraphModel on screen (QA fixtures, and any caller that already has one).
function loadModel(model) {
  runSeq += 1; // a check still in flight must not overwrite this
  if (model && model.spec) {
    const flags = Array.isArray(model.spec.flags) ? model.spec.flags : [];
    activePreset = null;
    sourceLabel = model.title || model.spec.module || "";
    fillEditors({
      tla: model.spec.tla ?? "",
      cfg: model.spec.cfg ?? "",
      deadlock: !flags.includes("-deadlock"),
      symbolic: flags.includes("--symbolic"),
      symmetry: flags.includes("--auto-symmetry"),
    });
    updateSourceNote();
  }
  showModel(model);
}

function reportFailure(err) {
  console.error(err);
  runSeq += 1;
  bus.setModel(null, "shell");
  renderVerdict({
    status: "runtime_error",
    tone: "error",
    glyph: "error",
    title: "The result could not be shown",
    message: err && err.message ? err.message : String(err),
  });
}

// ---------- Share link ----------

function encodeShareState() {
  const opts = options();
  const payload = JSON.stringify({
    tla: editors.tla.getText(),
    cfg: editors.cfg.getText(),
    d: opts.deadlock ? 1 : 0,
    s: opts.symbolic ? 1 : 0,
    y: opts.symmetry ? 1 : 0,
  });
  const bytes = new TextEncoder().encode(payload);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function decodeShareState(encoded) {
  const b64 = encoded.replace(/-/g, "+").replace(/_/g, "/");
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const data = JSON.parse(new TextDecoder().decode(bytes));
  if (!data || typeof data !== "object") throw new Error("not a spec");
  return {
    tla: typeof data.tla === "string" ? data.tla : "",
    cfg: typeof data.cfg === "string" ? data.cfg : "",
    deadlock: data.d !== 0,
    symbolic: data.s === 1,
    symmetry: data.y === 1,
  };
}

const labelTimers = new WeakMap();
function flashLabel(button, text) {
  if (!button.dataset.label) button.dataset.label = button.textContent;
  // Hold the width so the neighbours do not shift while the label changes.
  button.style.minWidth = `${Math.ceil(button.getBoundingClientRect().width)}px`;
  button.textContent = text;
  announce(text);
  window.clearTimeout(labelTimers.get(button));
  labelTimers.set(button, window.setTimeout(() => {
    button.textContent = button.dataset.label;
    button.style.minWidth = "";
  }, 1600));
}

let shareFlashTimer = 0;
function flashShareCopied(message) {
  el.shareButton.dataset.copied = "true";
  el.shareButton.setAttribute("aria-label", message);
  el.shareButton.title = message;
  announce(message);
  window.clearTimeout(shareFlashTimer);
  shareFlashTimer = window.setTimeout(() => {
    delete el.shareButton.dataset.copied;
    el.shareButton.setAttribute("aria-label", "Copy share link");
    el.shareButton.title = "Copy share link";
  }, 1600);
}

async function copyShareLink() {
  const encoded = encodeShareState();
  const url = `${window.location.origin}${window.location.pathname}#spec=${encoded}`;
  window.history.replaceState(null, "", `${pagePath()}#spec=${encoded}`);
  try {
    await navigator.clipboard.writeText(url);
    flashShareCopied("Share link copied");
  } catch (err) {
    flashShareCopied("Share link is in the address bar");
  }
}

async function copyInstallCommand() {
  const command = el.installCmd.textContent.trim();
  try {
    await navigator.clipboard.writeText(command);
    flashLabel(el.installCopy, "Copied");
  } catch (err) {
    // Fall back to selecting the command so it can be copied by hand.
    const range = document.createRange();
    range.selectNodeContents(el.installCmd);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    flashLabel(el.installCopy, "Selected");
  }
}

// ---------- Example dialog ----------

let exampleOptions = []; // [{ preset, node }]
let activeExample = -1;

function exampleMatches(preset, groupLabel, tokens) {
  const haystack = `${preset.name} ${preset.note ?? ""} ${groupLabel}`.toLowerCase();
  return tokens.every((t) => haystack.includes(t));
}

function renderExamples() {
  const query = el.examplesSearch.value;
  const tokens = query.toLowerCase().split(/\s+/).filter(Boolean);
  const known = new Set(PRESET_GROUPS.map((g) => g.id));
  const groups = PRESET_GROUPS.map((g) => ({ ...g }));
  if (PRESETS.some((p) => !known.has(p.group))) groups.push({ id: null, label: "Other" });

  exampleOptions = [];
  const nodes = [];
  for (const group of groups) {
    const members = PRESETS.filter((p) => (group.id === null ? !known.has(p.group) : p.group === group.id)
      && exampleMatches(p, group.label, tokens));
    if (members.length === 0) continue;
    const wrap = document.createElement("div");
    wrap.className = "examples-group";
    wrap.setAttribute("role", "group");
    const label = document.createElement("div");
    label.className = "examples-group-label";
    label.id = `examples-group-${group.id ?? "other"}`;
    label.textContent = group.label;
    wrap.setAttribute("aria-labelledby", label.id);
    wrap.append(label);
    for (const preset of members) {
      const node = document.createElement("div");
      node.className = "example";
      node.id = `example-${preset.id}`;
      node.setAttribute("role", "option");
      node.setAttribute("aria-selected", "false");
      node.dataset.presetId = preset.id;
      const name = document.createElement("span");
      name.className = "example-name";
      name.textContent = preset.name;
      node.append(name);
      if (preset.note) {
        const note = document.createElement("span");
        note.className = "example-note";
        note.textContent = preset.note;
        node.append(note);
      }
      const index = exampleOptions.length;
      node.addEventListener("click", () => chooseExample(index));
      node.addEventListener("pointermove", () => { if (activeExample !== index) setActiveExample(index, { scroll: false }); });
      exampleOptions.push({ preset, node });
      wrap.append(node);
    }
    nodes.push(wrap);
  }
  el.examplesList.replaceChildren(...nodes);

  const empty = exampleOptions.length === 0;
  el.examplesList.hidden = empty;
  el.examplesEmpty.hidden = !empty;
  if (empty) {
    el.examplesEmptyText.textContent = `No examples match “${query.trim()}”`;
    el.examplesSearch.removeAttribute("aria-activedescendant");
    activeExample = -1;
    announce(el.examplesEmptyText.textContent);
    return;
  }
  const current = tokens.length === 0 && activePreset ? exampleOptions.findIndex((o) => o.preset.id === activePreset.id) : -1;
  setActiveExample(current >= 0 ? current : 0, { scroll: true });
  if (tokens.length > 0) announce(count(exampleOptions.length, "example", "examples"));
}

function setActiveExample(index, { scroll }) {
  if (exampleOptions.length === 0) return;
  const next = (index + exampleOptions.length) % exampleOptions.length;
  if (activeExample >= 0 && exampleOptions[activeExample]) exampleOptions[activeExample].node.setAttribute("aria-selected", "false");
  activeExample = next;
  const node = exampleOptions[next].node;
  node.setAttribute("aria-selected", "true");
  el.examplesSearch.setAttribute("aria-activedescendant", node.id);
  if (scroll) node.scrollIntoView({ block: "nearest" });
}

function chooseExample(index) {
  const option = exampleOptions[index];
  if (!option) return;
  el.examplesDialog.close();
  loadPreset(option.preset.id, { run: false });
  check({ reveal: true });
}

function openExamples() {
  if (el.examplesDialog.open) return;
  el.examplesSearch.value = "";
  renderExamples();
  el.examplesDialog.showModal();
  if (activeExample >= 0 && exampleOptions[activeExample]) {
    exampleOptions[activeExample].node.scrollIntoView({ block: "nearest" });
  }
  el.examplesSearch.focus();
}

function toggleExamples() {
  if (el.examplesDialog.open) el.examplesDialog.close();
  else openExamples();
}

function wireExamples() {
  el.examplesKbd.textContent = IS_MAC ? "⌘K" : "Ctrl+K";
  el.examplesButton.setAttribute("aria-keyshortcuts", IS_MAC ? "Meta+K" : "Control+K");
  el.checkButton.setAttribute("aria-keyshortcuts", IS_MAC ? "Meta+Enter" : "Control+Enter");
  for (const kbd of document.querySelectorAll("kbd[data-mod]")) kbd.textContent = IS_MAC ? "⌘" : "Ctrl";

  el.prevExample.addEventListener("click", () => stepExample(-1));
  el.nextExample.addEventListener("click", () => stepExample(1));
  el.examplesButton.addEventListener("click", openExamples);
  el.examplesClose.addEventListener("click", () => el.examplesDialog.close());
  el.examplesSearch.addEventListener("input", renderExamples);
  el.examplesClear.addEventListener("click", () => {
    el.examplesSearch.value = "";
    renderExamples();
    el.examplesSearch.focus();
  });
  el.examplesSearch.addEventListener("keydown", (ev) => {
    if (ev.isComposing) return;
    if (ev.key === "ArrowDown") { ev.preventDefault(); setActiveExample(activeExample + 1, { scroll: true }); }
    else if (ev.key === "ArrowUp") { ev.preventDefault(); setActiveExample(activeExample - 1, { scroll: true }); }
    else if (ev.key === "Home" && exampleOptions.length > 0 && el.examplesSearch.value === "") { ev.preventDefault(); setActiveExample(0, { scroll: true }); }
    else if (ev.key === "End" && exampleOptions.length > 0 && el.examplesSearch.value === "") { ev.preventDefault(); setActiveExample(exampleOptions.length - 1, { scroll: true }); }
    else if (ev.key === "Enter" && !ev.metaKey && !ev.ctrlKey) { ev.preventDefault(); chooseExample(activeExample); }
  });
  // A click on the scrim (the dialog element itself, outside its content box) closes it.
  el.examplesDialog.addEventListener("click", (ev) => {
    if (ev.target === el.examplesDialog) el.examplesDialog.close();
  });
  el.examplesDialog.addEventListener("close", () => {
    // Focus goes back to the trigger unless choosing an example already moved it on purpose.
    if (!document.activeElement || document.activeElement === document.body) el.examplesButton.focus();
  });
}

// ---------- Splitters ----------

function setupSplitter({ handle, container, axis, name, minA, minB }) {
  // `wanted` is what the viewer chose; `pct` is that value held inside the current limits. A small
  // window clamps `pct` only, so the chosen ratio comes back when the window grows again.
  let wanted = DEFAULT_SPLIT[name];
  const stored = Number.parseFloat(storageGet(`split-${name}`) ?? "");
  if (Number.isFinite(stored) && stored > 0 && stored < 100) wanted = stored;
  let pct = wanted;

  const extent = () => {
    const rect = container.getBoundingClientRect();
    return { start: axis === "x" ? rect.left : rect.top, size: (axis === "x" ? rect.width : rect.height) - 1 };
  };

  function bounds(size) {
    if (size <= 0) return { min: 0, max: 100 };
    let min = (minA / size) * 100;
    let max = ((size - minB) / size) * 100;
    if (min > max) { min = 50; max = 50; }
    return { min, max };
  }

  function apply(next, { save, chosen = true }) {
    const { size } = extent();
    const { min, max } = bounds(size);
    pct = Math.max(min, Math.min(max, next));
    if (chosen) wanted = pct;
    container.style.setProperty(`--split-${name}-a`, `${pct}fr`);
    container.style.setProperty(`--split-${name}-b`, `${100 - pct}fr`);
    handle.setAttribute("aria-valuenow", String(Math.max(Math.ceil(min), Math.min(Math.floor(max), Math.round(pct)))));
    handle.setAttribute("aria-valuemin", String(Math.ceil(min)));
    handle.setAttribute("aria-valuemax", String(Math.floor(max)));
    handle.setAttribute("aria-valuetext", `${Math.round(pct)} percent`);
    if (save) storageSet(`split-${name}`, pct.toFixed(2));
  }

  function reset() {
    storageSet(`split-${name}`, null);
    apply(DEFAULT_SPLIT[name], { save: false });
  }

  handle.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0) return;
    ev.preventDefault();
    handle.setPointerCapture(ev.pointerId);
    handle.dataset.dragging = "true";
    document.documentElement.dataset.resizing = axis;
    handle.focus({ preventScroll: true });
  });
  handle.addEventListener("pointermove", (ev) => {
    if (!handle.dataset.dragging) return;
    const { start, size } = extent();
    if (size <= 0) return;
    apply((((axis === "x" ? ev.clientX : ev.clientY) - start) / size) * 100, { save: false });
  });
  const endDrag = (ev) => {
    if (!handle.dataset.dragging) return;
    delete handle.dataset.dragging;
    delete document.documentElement.dataset.resizing;
    if (handle.hasPointerCapture(ev.pointerId)) handle.releasePointerCapture(ev.pointerId);
    apply(pct, { save: true });
  };
  handle.addEventListener("pointerup", endDrag);
  handle.addEventListener("pointercancel", endDrag);
  handle.addEventListener("dblclick", reset);

  handle.addEventListener("keydown", (ev) => {
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    const { size } = extent();
    if (size <= 0) return;
    const step = (SPLIT_STEP_PX / size) * 100;
    const { min, max } = bounds(size);
    const back = axis === "x" ? "ArrowLeft" : "ArrowUp";
    const forward = axis === "x" ? "ArrowRight" : "ArrowDown";
    let next = null;
    if (ev.key === back) next = pct - step;
    else if (ev.key === forward) next = pct + step;
    else if (ev.key === "Home") next = min;
    else if (ev.key === "End") next = max;
    if (next === null) return;
    ev.preventDefault();
    apply(next, { save: true });
  });

  // Keep the split inside its limits (and the ARIA range honest) as the window changes size.
  new ResizeObserver(() => { if (isSplitLayout()) apply(wanted, { save: false, chosen: false }); }).observe(container);
  if (isSplitLayout()) apply(wanted, { save: false, chosen: false });
}

// ---------- Global keys (CONTRACT §7) ----------

function isTypingTarget(target) {
  if (!(target instanceof Element)) return false;
  return !!target.closest("input, textarea, select, [contenteditable]:not([contenteditable='false']), .editor-slot");
}

// Widgets that use the arrow keys, Home and End themselves.
function ownsNavigationKeys(target) {
  if (!(target instanceof Element)) return false;
  return !!target.closest("svg.viz-graph, [role='separator'], [role='slider'], [role='listbox'], [role='grid'], [role='tree'], [role='tablist'], [role='radiogroup'], [role='menu']");
}

function activatesOnSpace(target) {
  if (!(target instanceof Element)) return false;
  return !!target.closest("button, a[href], summary, [role='button'], [role='option'], [role='checkbox'], [role='switch']");
}

function onGlobalKeydown(ev) {
  if (ev.defaultPrevented || ev.isComposing || typeof ev.key !== "string") return;
  const mod = ev.metaKey || ev.ctrlKey;

  if (mod && ev.key === "Enter") {
    ev.preventDefault();
    if (el.examplesDialog.open) el.examplesDialog.close();
    if (ev.shiftKey) checkAndPlay();
    else check({ reveal: true });
    return;
  }
  if (mod && !ev.shiftKey && !ev.altKey && ev.key.toLowerCase() === "k") {
    ev.preventDefault();
    toggleExamples();
    return;
  }
  if (ev.altKey && !mod && !el.examplesDialog.open && (ev.key === "[" || ev.key === "]")) {
    ev.preventDefault();
    stepExample(ev.key === "[" ? -1 : 1);
    return;
  }
  // The dialog and the shortcuts popover handle their own keys (the platform closes them on Esc).
  if (el.examplesDialog.open || el.benchmarksDialog.open || el.learnDialog.open || document.querySelector("[popover]:popover-open")) return;
  if (mod || ev.altKey || isTypingTarget(ev.target)) return;

  if (ev.key === "[") { ev.preventDefault(); stepExample(-1); return; }
  if (ev.key === "]") { ev.preventDefault(); stepExample(1); return; }
  if (ev.key === "?") {
    ev.preventDefault();
    if (typeof el.shortcutsPopover.togglePopover === "function") el.shortcutsPopover.togglePopover();
    return;
  }

  const state = bus.get();
  const steps = state.model && state.model.trace ? state.model.trace.steps.length : 0;
  const playableGraph = !!(state.model && state.model.graph && state.model.graph.state_count > 1);

  if (ev.key === "Escape") {
    if (state.playing) bus.setPlaying(false, "keys");
    if (state.selectedStateId !== null) bus.selectState(null, "keys");
    if (state.highlightedAction !== null) bus.highlightAction(null, "keys");
    return;
  }
  if (ev.key === " " || ev.key === "Spacebar") {
    if (activatesOnSpace(ev.target) || (steps < 2 && !playableGraph)) return;
    ev.preventDefault();
    bus.setPlaying(!state.playing, "keys");
    return;
  }
  if (steps === 0 || ownsNavigationKeys(ev.target)) return;
  let next = null;
  if (ev.key === "ArrowLeft") next = state.activeStep - 1;
  else if (ev.key === "ArrowRight") next = state.activeStep + 1;
  else if (ev.key === "Home") next = 0;
  else if (ev.key === "End") next = steps - 1;
  if (next === null) return;
  ev.preventDefault();
  bus.setActiveStep(next, "keys");
}

// ---------- Trace slot: keyboard access to a scrolling region ----------

// The trace can scroll inside its slot. If the visualizer put nothing focusable in it, the slot
// itself takes a tab stop so a keyboard user can still scroll it.
function syncTraceFocusability() {
  const slot = el.traceSlot;
  const scrolls = slot.scrollHeight > slot.clientHeight + 1 || slot.scrollWidth > slot.clientWidth + 1;
  const hasStop = !!slot.querySelector("a[href], button, input, select, textarea, [tabindex]:not([tabindex='-1'])");
  if (scrolls && !hasStop) {
    slot.tabIndex = 0;
    slot.setAttribute("role", "region");
    slot.setAttribute("aria-label", "Trace");
  } else {
    slot.removeAttribute("tabindex");
    slot.removeAttribute("role");
    slot.removeAttribute("aria-label");
  }
}

// ---------- Boot ----------

function openLearn(initialTab = "lessons") {
  if (!el.learnDialog.open) el.learnDialog.showModal();
  const mount = (m) => m.mountLearn(el.learnBody, {
    initialTab,
    onPickExample: (id, play) => {
      el.learnDialog.close();
      loadPreset(id, { run: false });
      check({ reveal: true, autoplay: !!play });
    },
  });
  if (learnMod) { mount(learnMod); return; }
  import("./learn.js")
    .then((m) => { learnMod = m; mount(m); })
    .catch(() => { el.learnBody.textContent = "Could not load the learning guide."; });
}

function openBenchmarks() {
  if (el.benchmarksDialog.open) return;
  el.benchmarksDialog.showModal();
  if (benchmarksMod) { benchmarksMod.mountBenchmarks(el.benchmarksBody); return; }
  import("./benchmarks.js")
    .then((m) => { benchmarksMod = m; m.mountBenchmarks(el.benchmarksBody); })
    .catch(() => { el.benchmarksBody.textContent = "Could not load benchmarks."; });
}

function wire() {
  wireExamples();

  el.learnButton.addEventListener("click", () => openLearn("lessons"));
  el.learnClose.addEventListener("click", () => el.learnDialog.close());
  el.learnDialog.addEventListener("click", (ev) => {
    if (ev.target === el.learnDialog) el.learnDialog.close();
  });
  el.learnDialog.addEventListener("close", () => {
    if (!document.activeElement || document.activeElement === document.body) el.learnButton.focus();
  });

  el.benchmarksButton.addEventListener("click", () => openBenchmarks());
  el.benchmarksClose.addEventListener("click", () => el.benchmarksDialog.close());
  el.benchmarksDialog.addEventListener("click", (ev) => {
    if (ev.target === el.benchmarksDialog) el.benchmarksDialog.close();
  });
  el.benchmarksDialog.addEventListener("close", () => {
    if (!document.activeElement || document.activeElement === document.body) el.benchmarksButton.focus();
  });

  el.checkPlayButton.addEventListener("click", () => checkAndPlay());
  el.checkButton.addEventListener("click", () => check({ reveal: true }));
  el.shareButton.addEventListener("click", () => { copyShareLink().catch(reportFailure); });
  el.installCopy.addEventListener("click", () => { copyInstallCommand().catch(reportFailure); });
  for (const input of [el.optDeadlock, el.optSymbolic, el.optSymmetry]) {
    input.addEventListener("change", () => {
      syncOptionsIndicator();
      check();
    });
  }
  syncOptionsIndicator();

  setupSplitter({ handle: el.splitMain, container: el.workspace, axis: "x", name: "main", minA: 280, minB: 360 });
  setupSplitter({ handle: el.splitEditors, container: el.editors, axis: "y", name: "editors", minA: 96, minB: 88 });
  setupSplitter({ handle: el.splitResults, container: el.outcome, axis: "y", name: "results", minA: 240, minB: 240 });

  // The popovers open just under the top bar, which is taller when its rows wrap.
  new ResizeObserver(() => {
    document.documentElement.style.setProperty("--topbar-h", `${Math.round(el.topbar.getBoundingClientRect().height)}px`);
  }).observe(el.topbar);

  document.addEventListener("keydown", onGlobalKeydown);

  window.addEventListener("tiger:goto-line", (ev) => {
    const d = ev.detail || {};
    gotoLine(d.editor, d.line, d.col);
  });
  window.addEventListener("tiger:check", () => check({ reveal: false }));

  let traceSync = 0;
  const scheduleTraceSync = () => {
    cancelAnimationFrame(traceSync);
    traceSync = requestAnimationFrame(syncTraceFocusability);
  };
  bus.subscribe((state, changed) => { if (changed.includes("model")) scheduleTraceSync(); });
  new ResizeObserver(scheduleTraceSync).observe(el.traceSlot);

  // The graph shares the column with the step controls and the trace only while there are steps
  // to show (CONTRACT §6: the timeline's transport buttons). Without them the graph takes the room.
  const syncSteps = () => {
    if (!bus.get().model && el.results.hasAttribute("data-steps")) return;
    const hasSteps = !!el.timelineSlot.querySelector("[data-transport]");
    if (hasSteps === el.results.hasAttribute("data-steps")) return;
    el.results.toggleAttribute("data-steps", hasSteps);
    // The toggle exists only while there are steps to hide.
    el.stepsToggle.hidden = !hasSteps;
    scheduleTraceSync();
  };

  // "Hide steps" gives the graph the whole column. The timeline and trace slots stay in the
  // document (the visualizer keeps rendering into them); only their container stops being shown.
  const setStepsHidden = (hidden, { save }) => {
    el.results.toggleAttribute("data-steps-hidden", hidden);
    el.stepsToggle.setAttribute("aria-expanded", String(!hidden));
    el.stepsToggle.textContent = hidden ? "Show steps" : "Hide steps";
    if (save) storageSet("steps-hidden", hidden ? "1" : null);
    scheduleTraceSync();
  };
  el.stepsToggle.addEventListener("click", () => {
    setStepsHidden(!el.results.hasAttribute("data-steps-hidden"), { save: true });
  });
  setStepsHidden(storageGet("steps-hidden") === "1", { save: false });
  new MutationObserver(syncSteps).observe(el.timelineSlot, { childList: true, subtree: true });
  syncSteps();
}

async function start() {
  const query = new URLSearchParams(window.location.search);
  const hash = new URLSearchParams(window.location.hash.slice(1));
  const fallback = (DEFAULT_PRESET_ID && findPreset(DEFAULT_PRESET_ID)) || PRESETS[0] || null;
  const loadFallback = (run, notes = []) => {
    if (!fallback) { renderIdle(notes); return; }
    loadPreset(fallback.id, { run: false, updateUrl: false });
    if (run) check({ notes });
    else renderIdle(notes);
  };

  // QA hooks (CONTRACT §8).
  if (query.has("__state")) {
    const state = query.get("__state");
    if (fallback) loadPreset(fallback.id, { run: false, updateUrl: false });
    if (state === "idle") renderIdle();
    else if (state === "checking") renderChecking({ stoppable: false });
    else if (state === "engine-failed") { engineState = "failed"; renderEngineFailed(engineFailureText("HTTP 404")); }
    else throw new Error(`Unknown __state "${state}" (expected idle, checking or engine-failed)`);
    return;
  }
  if (query.has("__fixture")) {
    const id = query.get("__fixture");
    let model;
    try {
      model = await fetchFixture(id);
    } catch (err) {
      throw new Error(`Fixture "${id}" could not be loaded: ${err.message}`);
    }
    loadModel(model);
    return;
  }

  const presetId = query.get("preset") ?? hash.get("preset");
  if (presetId !== null) {
    if (findPreset(presetId)) loadPreset(presetId, { run: true, updateUrl: false });
    else loadFallback(true, [`This link asks for an example called “${presetId}”, which does not exist. Showing ${fallback ? fallback.name : "nothing"} instead.`]);
    return;
  }
  if (hash.has("spec")) {
    let shared = null;
    try {
      shared = decodeShareState(hash.get("spec"));
    } catch (err) {
      loadFallback(true, [`This shared link could not be read (${err.message}). Showing ${fallback ? fallback.name : "nothing"} instead.`]);
      return;
    }
    activePreset = null;
    sourceLabel = "From a shared link";
    fillEditors(shared);
    updateSourceNote();
    check();
    return;
  }
  loadFallback(true);
}

function mountCodeMirrorWorkspace() {
  if (!window.TigerTlaEditor || typeof window.TigerTlaEditor.createPlaygroundWorkspace !== "function") {
    return null;
  }
  const tlaHost = document.createElement("div");
  tlaHost.className = "cm-host";
  const cfgHost = document.createElement("div");
  cfgHost.className = "cm-host";

  const tlaListeners = new Set();
  const cfgListeners = new Set();

  const cm = window.TigerTlaEditor.createPlaygroundWorkspace({
    tlaParent: tlaHost,
    cfgParent: cfgHost,
    initialTla: editors.tla.getText(),
    initialCfg: editors.cfg.getText(),
    onTlaChange: () => { for (const fn of tlaListeners) fn(); },
    onCfgChange: () => { for (const fn of cfgListeners) fn(); },
    onRunCheck: () => {
      if (el.examplesDialog.open) el.examplesDialog.close();
      check({ reveal: true });
    },
    onRunCheckPlay: () => {
      if (el.examplesDialog.open) el.examplesDialog.close();
      checkAndPlay();
    },
    onHoverAction: (name) => {
      bus.highlightAction(name, "editor");
    },
    onDiagnostics: (uri, diags) => {
      if (uri.endsWith(".cfg")) updateDiagStatus(el.cfgDiagStatus, diags);
      else updateDiagStatus(el.specDiagStatus, diags);
    },
  });

  cm.tlaView.contentDOM.setAttribute("tabindex", "0");
  cm.cfgView.contentDOM.setAttribute("tabindex", "0");

  function cmAdapter(host, view, listeners) {
    return {
      element: host,
      getText: () => view.state.doc.toString(),
      setText: (s, opts) => {
        const next = String(s ?? "");
        if (view.state.doc.toString() === next) return;
        view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: next } });
        if (!opts?.deferSync && cm.isConnected && cm.isConnected()) {
          cm.client.sync();
          cm.refreshAllSemantics();
        }
      },
      onChange: (fn) => { listeners.add(fn); },
      focus: () => view.focus(),
      gotoLine(line, col) {
        const doc = view.state.doc;
        const ln = doc.line(Math.max(1, Math.min(doc.lines, line)));
        const offset = col && col > 0 ? Math.min(ln.length, col - 1) : 0;
        const pos = ln.from + offset;
        view.dispatch({
          selection: { anchor: pos, head: col && col > 0 ? pos : ln.to },
          scrollIntoView: true,
        });
        view.focus();
      },
    };
  }

  mountEditor("tla", cmAdapter(tlaHost, cm.tlaView, tlaListeners));
  mountEditor("cfg", cmAdapter(cfgHost, cm.cfgView, cfgListeners));
  return cm;
}

async function boot() {
  wire();
  try {
    const [visualizer, presets, learn, benchmarks] = await Promise.all([
      import("./visualizer.js"),
      import("./presets.js"),
      import("./learn.js").catch(() => null),
      import("./benchmarks.js").catch(() => null),
    ]);
    viz = visualizer;
    learnMod = learn;
    benchmarksMod = benchmarks;
    if (benchmarksMod && typeof benchmarksMod.prefetchBenchmarks === "function") benchmarksMod.prefetchBenchmarks();
    PRESETS = presets.PRESETS;
    PRESET_GROUPS = presets.PRESET_GROUPS;
    DEFAULT_PRESET_ID = presets.DEFAULT_PRESET_ID ?? null;
    findPreset = presets.findPreset;
    updateExampleStepper();
    const savedSpeed = Number.parseFloat(storageGet("play-speed") ?? "");
    if (savedSpeed === 0.5 || savedSpeed === 1 || savedSpeed === 2) bus.setPlaySpeed(savedSpeed, "boot");
    bus.subscribe((st, changed) => {
      if (changed.includes("playing")) syncCheckPlayButton(st.playing);
      if (changed.includes("playSpeed")) storageSet("play-speed", String(st.playSpeed));
    });
    syncCheckPlayButton(false);

    let lastLiveStep = null;
    visualizer.createVisualizer({
      bus,
      graphEl: el.graphSlot,
      timelineEl: el.timelineSlot,
      traceEl: el.traceSlot,
      onLiveStep: (payload) => {
        lastLiveStep = payload;
        if (cmWorkspace && typeof cmWorkspace.setLiveHighlight === "function") {
          cmWorkspace.setLiveHighlight(payload);
        }
      },
    });
    cmWorkspace = mountCodeMirrorWorkspace();
    if (cmWorkspace && lastLiveStep && typeof cmWorkspace.setLiveHighlight === "function") {
      cmWorkspace.setLiveHighlight(lastLiveStep);
    }

    window.tigerWorkbench = {
      bus,
      editors,
      mountEditor,
      cmWorkspace,
      loadPreset: (id) => loadPreset(id),
      check: () => check(),
      loadModel,
    };
    const query = new URLSearchParams(window.location.search);
    const isQaStatic = query.has("__state") || query.has("__fixture");
    if (cmWorkspace && !isQaStatic) {
      ensureEngine();
      cmWorkspace.connect(makeLspTransport());
    }
    await start();
  } catch (err) {
    console.error(err);
    renderVerdict({
      status: "boot-failed",
      tone: "error",
      glyph: "error",
      title: "The workbench could not start",
      message: err && err.message ? err.message : String(err),
      actions: [{ label: "Reload", run: () => window.location.reload() }],
    });
  } finally {
    document.documentElement.dataset.workbench = "ready";
  }
}

boot();
