/**
 * DOM-free helpers for building and reading line-locked BilingualSpecs and
 * WASM check results. Imported by chapter modules, which the Edge Worker
 * evaluates, so nothing here may touch window/document at module scope.
 */
import type {
  BilingualLine,
  BilingualLineRole,
  BilingualSpec,
  WasmCheckResult,
} from "../../../contracts.ts";

export interface SpecRowMeta {
  /** Action/operator this row belongs to (hover/step sync). */
  readonly action?: string;
  /** Variables read or written on this row. */
  readonly vars?: ReadonlyArray<string>;
  /** Invariant/property defined by this row. */
  readonly rule?: string;
}

/** `[role, tla, plainEnglish, meta?]`, one per source line. */
export type SpecRow = readonly [BilingualLineRole, string, string, SpecRowMeta?];

export interface SpecHead {
  readonly id: string;
  readonly moduleName: string;
  readonly title: string;
  readonly summary: string;
  readonly cfg: string;
  readonly checkOptions: BilingualSpec["checkOptions"];
}

/** Builds a spec whose `line` numbers are 1..N in row order (the 1:1 line lock). */
export const defineSpec = (head: SpecHead, rows: ReadonlyArray<SpecRow>): BilingualSpec => {
  const lines: ReadonlyArray<BilingualLine> = rows.map(([role, tla, en, meta], index) => {
    const line: {
      line: number;
      role: BilingualLineRole;
      tla: string;
      en: string;
      actionTag?: string;
      vars?: ReadonlyArray<string>;
      ruleName?: string;
    } = { line: index + 1, role, tla, en };
    if (meta?.action !== undefined) line.actionTag = meta.action;
    if (meta?.vars !== undefined) line.vars = meta.vars;
    if (meta?.rule !== undefined) line.ruleName = meta.rule;
    return line;
  });
  return { ...head, lines };
};

/** The exact TLA+ source of a spec (`lines.length === tla.split("\n").length`). */
export const specTla = (spec: BilingualSpec): string => spec.lines.map((line) => line.tla).join("\n");

/** `Grant("c1")` -> `Grant`; `AliceChecks` -> `AliceChecks`. */
export const baseActionName = (label: string): string => {
  const paren = label.indexOf("(");
  return (paren === -1 ? label : label.slice(0, paren)).trim();
};

/** True when a graph/trace action label belongs to a spec action tag (exact or `Tag(` prefix). */
export const actionMatches = (label: string, tag: string): boolean =>
  label === tag || baseActionName(label) === baseActionName(tag);

/**
 * Parses one `states_text` entry (`/\ x = 1\n/\ y = "a"` or `x = 1`) into a
 * `var -> TLA+ value text` map. Values keep their TLA+ spelling (`"green"`, `-1`,
 * `[c1 |-> "idle", ...]`).
 */
export const parseStateText = (text: string): Readonly<Record<string, string>> => {
  const out: Record<string, string> = {};
  const body = text.trim();
  const parts = body.startsWith("/\\") ? body.split(/(?:^|\n)\s*\/\\\s*/) : [body];
  for (const raw of parts) {
    const part = raw.trim();
    if (part === "") continue;
    const eq = part.indexOf(" = ");
    if (eq === -1) continue;
    out[part.slice(0, eq).trim()] = part.slice(eq + 3).trim();
  }
  return out;
};

/** `"green"` -> `green`; other values are returned as-is. */
export const unquote = (value: string | undefined): string =>
  value !== undefined && value.length >= 2 && value.startsWith('"') && value.endsWith('"') ? value.slice(1, -1) : (value ?? "");

/** Parses a TLA+ function/record literal `[a |-> 1, b |-> "x"]` or `("a" :> 1 @@ ...)` into a flat map. */
export const parseFunctionValue = (value: string | undefined): Readonly<Record<string, string>> => {
  const out: Record<string, string> = {};
  if (value === undefined) return out;
  const text = value.trim();
  if (text.startsWith("[") && text.endsWith("]")) {
    for (const entry of splitTopLevel(text.slice(1, -1), ",")) {
      const arrow = entry.indexOf("|->");
      if (arrow === -1) continue;
      out[unquote(entry.slice(0, arrow).trim())] = entry.slice(arrow + 3).trim();
    }
    return out;
  }
  const inner = text.startsWith("(") && text.endsWith(")") ? text.slice(1, -1) : text;
  for (const entry of splitTopLevel(inner, "@@")) {
    const arrow = entry.indexOf(":>");
    if (arrow === -1) continue;
    out[unquote(entry.slice(0, arrow).trim())] = entry.slice(arrow + 2).trim();
  }
  return out;
};

const splitTopLevel = (text: string, separator: string): ReadonlyArray<string> => {
  const parts: Array<string> = [];
  let depth = 0;
  let inString = false;
  let start = 0;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (char === '"' && text[index - 1] !== "\\") inString = !inString;
    if (inString) continue;
    if (char === "[" || char === "(" || char === "{" || char === "<") depth += 1;
    else if (char === "]" || char === ")" || char === "}" || char === ">") depth = Math.max(0, depth - 1);
    else if (depth === 0 && text.startsWith(separator, index)) {
      parts.push(text.slice(start, index));
      start = index + separator.length;
      index += separator.length - 1;
    }
  }
  parts.push(text.slice(start));
  return parts.map((part) => part.trim()).filter((part) => part !== "");
};

/** Outgoing edges of a state as `{ to, action }` (action = label from `result.actions`). */
export const outgoingEdges = (
  result: WasmCheckResult | null,
  stateIndex: number,
): ReadonlyArray<{ readonly to: number; readonly action: string }> => {
  const graph = result?.graph;
  if (graph === undefined || stateIndex < 0 || stateIndex >= graph.state_count) return [];
  const from = graph.offsets[stateIndex] ?? 0;
  const to = graph.offsets[stateIndex + 1] ?? from;
  const edges: Array<{ to: number; action: string }> = [];
  for (let edge = from; edge < to; edge += 1) {
    const target = graph.edges[edge];
    if (target === undefined) continue;
    const act = graph.edge_acts[edge] ?? -1;
    edges.push({ to: target, action: result?.actions?.[act] ?? "?" });
  }
  return edges;
};

/** The state values of graph state `index`, parsed from `states_text`. */
export const stateValues = (result: WasmCheckResult | null, index: number): Readonly<Record<string, string>> => {
  const text = result?.states_text?.[index];
  return text === undefined ? {} : parseStateText(text);
};
