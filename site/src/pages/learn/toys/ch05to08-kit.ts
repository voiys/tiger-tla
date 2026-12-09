/**
 * Shared kit for the Chapter 5–8 physical toys (owned by P-03b).
 *
 * Module scope is pure: the Edge Worker reaches this file through
 * chapters/index.ts -> part2.ts -> ch0X.ts, so nothing here may touch
 * window/document or import CSS at import time. Every DOM helper below only
 * runs when a toy is mounted in the browser.
 */
import type {
  BilingualLine,
  BilingualLineRole,
  BilingualSpec,
  ToyMountContext,
  WasmCheckResult,
} from "../../../contracts.ts";
import { createSpring, isSpringSettled, stepSpring, type SpringValue } from "../engine/spring.ts";
import { toyValues } from "../engine/toyKit.ts";

export { parseFunctionValue, unquote } from "../engine/toyKit.ts";

// ============================================================================
// Pure spec builder (Edge-safe)
// ============================================================================

export interface RowMeta {
  readonly action?: string;
  readonly vars?: ReadonlyArray<string>;
  readonly rule?: string;
}

/** One spec row: [role, TLA+, Plain English, meta?]. Line numbers are assigned by position. */
export type SpecRow = readonly [BilingualLineRole, string, string, RowMeta?];

export const BLANK: SpecRow = ["blank", "", ""];

export interface SpecHeader {
  readonly id: string;
  readonly moduleName: string;
  readonly title: string;
  readonly summary: string;
  readonly cfg: string;
  readonly checkOptions: BilingualSpec["checkOptions"];
}

export const defineSpec = (header: SpecHeader, rows: ReadonlyArray<SpecRow>): BilingualSpec => {
  const lines: Array<BilingualLine> = rows.map(([role, tla, en, meta], idx) => {
    const line: {
      line: number;
      role: BilingualLineRole;
      tla: string;
      en: string;
      actionTag?: string;
      vars?: ReadonlyArray<string>;
      ruleName?: string;
    } = { line: idx + 1, role, tla, en };
    if (meta?.action !== undefined) line.actionTag = meta.action;
    if (meta?.vars !== undefined) line.vars = meta.vars;
    if (meta?.rule !== undefined) line.ruleName = meta.rule;
    return line;
  });
  return { ...header, lines };
};

/** Exact TLA+ source of a spec (lines joined by "\n", no trailing newline). */
export const specSource = (spec: BilingualSpec): string => spec.lines.map((line) => line.tla).join("\n");

/** `TakeFirst(0)` -> `TakeFirst`; null stays null. */
export const baseAction = (tag: string | null | undefined): string | null => {
  if (tag === null || tag === undefined) return null;
  const paren = tag.indexOf("(");
  return paren === -1 ? tag : tag.slice(0, paren);
};

/** True when a toy control tagged `tag` should light up for the studio's `wanted` tag. */
export const actionMatches = (tag: string, wanted: string | null | undefined): boolean => {
  if (wanted === null || wanted === undefined) return false;
  return wanted === tag || wanted === baseAction(tag);
};

// ============================================================================
// Challenge source inspection (pure, Edge-safe)
// ============================================================================

/**
 * Removes TLA+ comments: `\* ...` to end of line and nested `(* ... *)` blocks.
 * String literals are skipped so a `"(*"` inside a string stays intact.
 * Newlines inside removed block comments are kept so line structure survives.
 */
export const stripTlaComments = (src: string): string => {
  let out = "";
  let i = 0;
  let depth = 0;
  while (i < src.length) {
    const c = src[i];
    const n = src[i + 1];
    if (depth > 0) {
      if (c === "(" && n === "*") {
        depth += 1;
        i += 2;
      } else if (c === "*" && n === ")") {
        depth -= 1;
        i += 2;
      } else {
        if (c === "\n") out += "\n";
        i += 1;
      }
      continue;
    }
    if (c === '"') {
      const close = src.indexOf('"', i + 1);
      const stop = close === -1 ? src.length : close + 1;
      out += src.slice(i, stop);
      i = stop;
      continue;
    }
    if (c === "(" && n === "*") {
      depth = 1;
      i += 2;
      continue;
    }
    if (c === "\\" && n === "*") {
      const eol = src.indexOf("\n", i);
      i = eol === -1 ? src.length : eol;
      continue;
    }
    out += c;
    i += 1;
  }
  return out;
};

/**
 * Splits a PlusCal module into the algorithm body (the text inside
 * `(* --algorithm ... *)`, with its own comments removed) and the TLA+ outside
 * it (comments removed). `algorithm` is null when there is no algorithm block.
 */
export const splitPlusCal = (src: string): { readonly algorithm: string | null; readonly outside: string } => {
  const open = /\(\*\s*--(?:fair\s+)?algorithm\b/.exec(src);
  if (open === null) return { algorithm: null, outside: stripTlaComments(src) };
  let depth = 1;
  let i = open.index + 2;
  while (i < src.length && depth > 0) {
    if (src[i] === "(" && src[i + 1] === "*") {
      depth += 1;
      i += 2;
    } else if (src[i] === "*" && src[i + 1] === ")") {
      depth -= 1;
      i += 2;
    } else if (src[i] === "\\" && src[i + 1] === "*") {
      const eol = src.indexOf("\n", i);
      i = eol === -1 ? src.length : eol;
    } else {
      i += 1;
    }
  }
  const body = src.slice(open.index + 2, depth === 0 ? i - 2 : src.length);
  return {
    algorithm: stripTlaComments(body),
    outside: stripTlaComments(src.slice(0, open.index) + src.slice(depth === 0 ? i : src.length)),
  };
};

/** Collapses runs of whitespace to one space and trims. */
export const squash = (text: string): string => text.replace(/\s+/g, " ").trim();

const escapeRe = (text: string): string => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/**
 * Body of the top-level definition `name == ...` or `name(args) == ...` in
 * comment-free TLA+ (everything up to the next column-0 definition, `====` or
 * `----`), whitespace-squashed. Null when the definition is missing.
 */
export const definitionBody = (src: string, name: string): string | null => {
  const head = new RegExp(`^${escapeRe(name)}\\s*(?:\\([^)]*\\))?\\s*==`, "m").exec(src);
  if (head === null) return null;
  const rest = src.slice(head.index + head[0].length);
  const stop = /^(?:[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==|={4,}|-{4,})/m.exec(rest);
  return squash(stop === null ? rest : rest.slice(0, stop.index));
};

/** True when the `.cfg` (comments ignored) holds `INVARIANT name` / `PROPERTY name` (plural keywords too). */
export const cfgHas = (cfg: string, keyword: "INVARIANT" | "PROPERTY", value: string): boolean =>
  new RegExp(`(?:^|\\s)${keyword}(?:S|IES)?\\s+${escapeRe(value)}(?:\\s|$)`).test(stripTlaComments(cfg));

/** One-line verdict for checker failures that are not the bug the chapter is about. */
export const checkerProblem = (result: WasmCheckResult): string | null => {
  const message = (result.message ?? "").trim().replace(/\.+$/, "");
  const detail = message === "" ? "" : `: ${message}`;
  switch (result.status) {
    case "parse_error":
      return `Parse error (exit ${result.exit_code})${detail}. Fix the syntax and check again.`;
    case "config_error":
      return `Config error (exit ${result.exit_code})${detail}.`;
    case "runtime_error":
      return `The checker hit a runtime error (exit ${result.exit_code})${detail}.`;
    default:
      return null;
  }
};

// ============================================================================
// Studio state sync (pure)
// ============================================================================

export interface StudioState {
  /** `var -> TLA+ value text` of the graph state the studio shows. */
  readonly values: Readonly<Record<string, string>>;
  /** tiger-tla BFS depth of that state (Init = 1). */
  readonly depth: number;
}

/**
 * Remembers the last (wasmResult, activeStep) pair a toy mirrored. `take`
 * returns the studio's state only when that pair changed and points at a real
 * graph state, so a toy can keep its local simulation whenever the checker has
 * no result yet (or refused a step) and follow the studio otherwise.
 */
export const createStudioSync = (): { readonly take: (ctx: ToyMountContext) => StudioState | null } => {
  let lastResult: WasmCheckResult | null | undefined;
  let lastStep = Number.NaN;
  return {
    take: (ctx) => {
      if (ctx.wasmResult === lastResult && ctx.activeStep === lastStep) return null;
      lastResult = ctx.wasmResult;
      lastStep = ctx.activeStep;
      if (ctx.wasmResult === null || ctx.wasmResult.states_text?.[ctx.activeStep] === undefined) return null;
      const level = ctx.wasmResult.graph?.level[ctx.activeStep];
      return { values: toyValues(ctx), depth: level !== undefined && level > 0 ? level : 1 };
    },
  };
};

/** Splits `text` on `separator` at bracket depth 0, outside string literals. */
const splitTopLevel = (text: string, separator: string): ReadonlyArray<string> => {
  const parts: Array<string> = [];
  let depth = 0;
  let inString = false;
  let start = 0;
  for (let i = 0; i < text.length; i += 1) {
    const c = text[i];
    if (inString) {
      if (c === '"') inString = false;
      continue;
    }
    if (c === '"') inString = true;
    else if (c === "[" || c === "{" || c === "(" || (c === "<" && text[i + 1] === "<")) depth += 1;
    else if (c === "]" || c === "}" || c === ")" || (c === ">" && text[i + 1] === ">" && depth > 0)) depth -= 1;
    else if (depth === 0 && text.startsWith(separator, i)) {
      parts.push(text.slice(start, i).trim());
      start = i + separator.length;
    }
    if ((c === "<" && text[i + 1] === "<") || (c === ">" && text[i + 1] === ">")) i += 1;
  }
  const last = text.slice(start).trim();
  if (last !== "" || parts.length > 0) parts.push(last);
  return parts;
};

/** `{a, [x |-> 1]}` -> ["a", "[x |-> 1]"] (elements keep their TLA+ spelling). Null when not a set literal. */
export const parseSetValue = (value: string | undefined): ReadonlyArray<string> | null => {
  if (value === undefined) return null;
  const text = value.trim();
  if (!text.startsWith("{") || !text.endsWith("}")) return null;
  return splitTopLevel(text.slice(1, -1), ",");
};

/** `<<"a", "b">>` -> ["a", "b"] (elements keep their TLA+ spelling). Null when not a tuple. */
export const parseTuple = (value: string | undefined): ReadonlyArray<string> | null => {
  if (value === undefined) return null;
  const text = value.trim();
  if (!text.startsWith("<<") || !text.endsWith(">>")) return null;
  return splitTopLevel(text.slice(2, -2), ",");
};

// ============================================================================
// Runtime-only DOM helpers (never called at module scope)
// ============================================================================

const SVG_NS = "http://www.w3.org/2000/svg";

type Attrs = Readonly<Record<string, string | number>>;

export const el = <K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Attrs = {},
  text?: string,
): HTMLElementTagNameMap[K] => {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  if (text !== undefined) node.textContent = text;
  return node;
};

export const svgEl = <K extends keyof SVGElementTagNameMap>(tag: K, attrs: Attrs = {}): SVGElementTagNameMap[K] => {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  return node;
};

export const prefersReducedMotion = (): boolean =>
  typeof window !== "undefined" &&
  typeof window.matchMedia === "function" &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Rounds to 2 decimals so SVG/transform strings stay short. */
export const r2 = (n: number): string => (Math.round(n * 100) / 100).toString();

/**
 * A bank of named TIGER_SPRING values driven by one requestAnimationFrame loop.
 * The loop starts when a target changes, calls `render` each frame, and stops
 * by itself once every spring has settled. `destroy()` cancels it for good.
 */
export interface SpringDriver {
  readonly value: (key: string) => number;
  readonly to: (key: string, target: number) => void;
  /** Jump straight to a value (no animation), e.g. on reset. */
  readonly snap: (key: string, value: number) => void;
  /** Kick a spring away from its target so it springs back (press detents, stamps). */
  readonly impulse: (key: string, velocity: number) => void;
  readonly destroy: () => void;
}

export const createSpringDriver = (render: () => void): SpringDriver => {
  const springs = new Map<string, SpringValue>();
  let raf = 0;
  let last = 0;
  let destroyed = false;
  let reduced = prefersReducedMotion();
  const media =
    typeof window !== "undefined" && typeof window.matchMedia === "function"
      ? window.matchMedia("(prefers-reduced-motion: reduce)")
      : null;
  const onMedia = (): void => {
    reduced = media?.matches === true;
  };
  media?.addEventListener("change", onMedia);

  const frame = (now: number): void => {
    raf = 0;
    if (destroyed) return;
    const delta = last === 0 ? 16 : now - last;
    last = now;
    let moving = false;
    for (const [key, spring] of springs) {
      if (isSpringSettled(spring) && spring.pos === spring.target) continue;
      const next = stepSpring(spring, delta, reduced);
      springs.set(key, next);
      if (!isSpringSettled(next) || next.pos !== next.target) moving = true;
    }
    render();
    if (moving) raf = requestAnimationFrame(frame);
    else last = 0;
  };

  const kick = (): void => {
    if (destroyed || raf !== 0) return;
    last = 0;
    raf = requestAnimationFrame(frame);
  };

  const get = (key: string): SpringValue => {
    const existing = springs.get(key);
    if (existing !== undefined) return existing;
    const fresh = createSpring(0);
    springs.set(key, fresh);
    return fresh;
  };

  return {
    value: (key) => get(key).pos,
    to: (key, target) => {
      const current = springs.get(key);
      if (current === undefined) {
        springs.set(key, createSpring(target));
        return;
      }
      if (current.target === target) return;
      springs.set(key, { pos: current.pos, vel: current.vel, target });
      kick();
    },
    snap: (key, value) => {
      springs.set(key, createSpring(value));
      render();
    },
    impulse: (key, velocity) => {
      if (reduced) return;
      const current = get(key);
      springs.set(key, { pos: current.pos, vel: current.vel + velocity, target: current.target });
      kick();
    },
    destroy: () => {
      destroyed = true;
      if (raf !== 0) cancelAnimationFrame(raf);
      raf = 0;
      media?.removeEventListener("change", onMedia);
      springs.clear();
    },
  };
};

/**
 * Scoped stylesheet shared by every Ch 5–8 toy. Injected inside the toy root
 * at mount time (never at import time) and removed with it on destroy.
 */
const TOY_CSS = `
.t58 { position: relative; font-family: var(--font-sans); color: var(--ink); background: var(--bg-elevated);
  border: 1px solid var(--rule); border-radius: var(--radius-m, 6px); padding: var(--space-4, 16px);
  display: grid; gap: var(--space-3, 12px); min-width: 0; overflow: hidden; }
.t58 * { box-sizing: border-box; }
.t58-head { display: flex; flex-wrap: wrap; align-items: center; min-height: 28px; justify-content: space-between; gap: 8px; }
.t58-title { font-family: var(--font-mono); font-size: var(--text-xs); letter-spacing: 0.06em; text-transform: uppercase; color: var(--ink-muted); margin: 0; }
.t58-chip { font-family: var(--font-mono); font-size: var(--text-xs); font-variant-numeric: tabular-nums; padding: 2px 8px;
  border: 1px solid var(--rule); border-radius: 999px; color: var(--ink-muted); background: var(--bg);
  white-space: normal; overflow-wrap: anywhere; max-width: 100%; justify-self: start; }
.t58-chip[data-tone="ok"] { color: var(--proof-green); border-color: var(--proof-green); background: var(--proof-green-tint); }
.t58-chip[data-tone="bad"] { color: var(--violation-red); border-color: var(--violation-red); background: var(--violation-red-tint); }
.t58-chip[data-tone="warn"] { color: var(--warn-amber); border-color: var(--warn-amber); background: var(--warn-amber-tint); }
.t58-stage { position: relative; width: 100%; min-width: 0; }
.t58-stage svg { display: block; width: 100%; height: auto; overflow: visible; }
.t58-controls { display: flex; flex-wrap: wrap; gap: 8px; }
.t58-group { display: grid; gap: 6px; min-width: 0; }
.t58-group-label { font-family: var(--font-mono); font-size: var(--text-xs); color: var(--ink-muted); }
.t58-btn { min-height: 44px; min-width: 44px; padding: 0 12px; font-family: var(--font-mono); font-size: var(--text-xs);
  letter-spacing: 0.02em; color: var(--ink); background: var(--bg); border: 1px solid var(--line-strong, var(--rule));
  border-radius: var(--radius-s, 4px); cursor: pointer; white-space: nowrap; font-variant-numeric: tabular-nums;
  transition: background-color var(--dur-fast, 120ms) var(--ease-out, ease-out), border-color var(--dur-fast, 120ms) var(--ease-out, ease-out), transform var(--dur-fast, 120ms) var(--ease-out, ease-out); }
.t58-btn:hover:not(:disabled), .t58-btn[data-hl="true"]:not(:disabled) { background: var(--vermilion-tint); border-color: var(--vermilion); }
.t58-btn[data-active="true"] { border-color: var(--ink); box-shadow: inset 3px 0 0 var(--ink); }
.t58-btn:active:not(:disabled) { transform: scale(0.97); }
.t58-btn:focus-visible { outline: 2px solid var(--focus, var(--vermilion)); outline-offset: 2px; }
.t58-btn:disabled { color: var(--ink-muted); opacity: 0.55; cursor: not-allowed; border-style: dashed; }
.t58-btn[data-kind="primary"] { background: var(--ink); color: var(--bg); border-color: var(--ink); }
.t58-btn[data-kind="primary"]:hover:not(:disabled) { background: var(--vermilion); border-color: var(--vermilion); color: var(--on-vermilion); }
.t58-btn[data-kind="fault"] { border-color: var(--violation-red); }
.t58-stamp { flex: none; pointer-events: none; font-family: var(--font-mono); font-weight: 700; white-space: nowrap;
  font-size: var(--text-sm); letter-spacing: 0.12em; padding: 2px 10px; border: 2px solid currentColor; border-radius: 4px;
  background: var(--bg-elevated); transform-origin: center; opacity: 0; visibility: hidden; will-change: transform, opacity; }
.t58-stamp[data-tone="ok"] { color: var(--proof-green); }
.t58-stamp[data-tone="bad"] { color: var(--violation-red); }
.t58-stamp[data-tone="warn"] { color: var(--warn-amber); }
.t58-note { font-size: var(--text-sm); color: var(--ink-muted); margin: 0; line-height: var(--leading-snug, 1.4); }
.t58-log { font-family: var(--font-mono); font-size: var(--text-xs); margin: 0; padding: 0; list-style: none; display: grid; gap: 2px;
  max-height: 168px; overflow: auto; font-variant-numeric: tabular-nums; }
.t58-log li { white-space: pre; overflow-x: auto; padding: 2px 6px; border-left: 3px solid transparent; }
.t58-log li[data-tone="ok"] { border-left-color: var(--proof-green); }
.t58-log li[data-tone="bad"] { border-left-color: var(--violation-red); background: var(--violation-red-tint); }
.t58-log li[data-tone="cur"] { border-left-color: var(--vermilion); background: var(--vermilion-tint); }
.t58-code { font-family: var(--font-mono); font-size: var(--text-xs); line-height: 22px; margin: 0; padding: 8px 0;
  background: var(--bg); border: 1px solid var(--rule); border-radius: var(--radius-s, 4px); overflow-x: auto; max-width: 100%; }
.t58-code > div { white-space: pre; padding: 0 10px; border-left: 3px solid transparent; }
.t58-code > div[data-yield="true"] { border-left-color: var(--vermilion); background: var(--vermilion-tint); }
.t58-code > div[data-hl="true"] { border-left-color: var(--ink); background: var(--active-line); }
pre.t58-code { padding: 8px 10px; }
.t58-split { display: grid; gap: var(--space-3, 12px); grid-template-columns: minmax(0, 1fr); }
@media (min-width: 720px) { .t58-split { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); } }
.t58-sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
@media (prefers-reduced-motion: reduce) { .t58-btn, .t58-btn:active:not(:disabled) { transition: none; transform: none; } }
`;

export interface ToyShell {
  readonly root: HTMLElement;
  readonly stage: HTMLElement;
  readonly controls: HTMLElement;
  readonly footer: HTMLElement;
  /** Verdict stamp, laid out in the header so it never covers the stage. */
  readonly stamp: HTMLElement;
  /** Screen-reader live region for state changes. */
  readonly announce: (message: string) => void;
  readonly destroy: () => void;
}

export const createToyShell = (host: HTMLElement, title: string, ariaLabel: string): ToyShell => {
  const root = el("section", { class: "t58", "aria-label": ariaLabel });
  const style = el("style");
  style.textContent = TOY_CSS;
  const head = el("header", { class: "t58-head" });
  const heading = el("p", { class: "t58-title" }, title);
  const stamp = el("span", { class: "t58-stamp", "aria-hidden": "true" });
  head.append(heading, stamp);
  const stage = el("div", { class: "t58-stage" });
  const controls = el("div", { class: "t58-group" });
  const footer = el("div", { class: "t58-group" });
  const live = el("p", { class: "t58-sr", "aria-live": "polite" });
  root.append(style, head, stage, controls, footer, live);
  host.append(root);
  return {
    root,
    stage,
    controls,
    footer,
    stamp,
    announce: (message) => {
      live.textContent = message;
    },
    destroy: () => {
      root.remove();
    },
  };
};

/** Paints the spring-driven verdict stamp (spring value 0 = hidden, 1 = fully stamped). */
export const applyStamp = (stamp: HTMLElement, springValue: number, text: string, tone: "ok" | "bad" | "warn"): void => {
  stamp.textContent = text;
  stamp.dataset.tone = tone;
  const s = Math.max(0, springValue);
  stamp.style.opacity = r2(Math.min(1, s));
  stamp.style.visibility = s < 0.01 ? "hidden" : "visible";
  stamp.style.transform = `translate3d(0, 0, 0) rotate(-6deg) scale(${r2(0.6 + 0.4 * s)})`;
};

/** An action button wired to the studio's hover/fire callbacks. */
export interface ActionButton {
  readonly node: HTMLButtonElement;
  readonly tag: string;
}

export const actionButton = (
  tag: string,
  label: string,
  getCtx: () => ToyMountContext,
  onClick: () => void,
  kind?: "primary" | "fault",
): ActionButton => {
  const node = el("button", { type: "button", class: "t58-btn", "data-action": tag }, label);
  if (kind !== undefined) node.dataset.kind = kind;
  node.addEventListener("pointerenter", () => getCtx().onHoverAction(baseAction(tag)));
  node.addEventListener("pointerleave", () => getCtx().onHoverAction(null));
  node.addEventListener("focus", () => getCtx().onHoverAction(baseAction(tag)));
  node.addEventListener("blur", () => getCtx().onHoverAction(null));
  node.addEventListener("click", () => {
    if (node.disabled) return;
    onClick();
  });
  return { node, tag };
};

/** Sync data-hl / data-active on action buttons from the studio context. */
export const syncActionHighlights = (buttons: ReadonlyArray<ActionButton>, ctx: ToyMountContext): void => {
  for (const button of buttons) {
    button.node.dataset.hl = String(actionMatches(button.tag, ctx.highlightedAction));
    button.node.dataset.active = String(actionMatches(button.tag, ctx.activeAction));
  }
};

/** Plain (non-action) control button. */
export const plainButton = (label: string, onClick: () => void, kind?: "primary" | "fault"): HTMLButtonElement => {
  const node = el("button", { type: "button", class: "t58-btn" }, label);
  if (kind !== undefined) node.dataset.kind = kind;
  node.addEventListener("click", () => {
    if (!node.disabled) onClick();
  });
  return node;
};

/** Merge a partial context update into the current one. */
export const mergeCtx = (current: ToyMountContext, next: Partial<ToyMountContext>): ToyMountContext => ({
  ...current,
  ...next,
});
