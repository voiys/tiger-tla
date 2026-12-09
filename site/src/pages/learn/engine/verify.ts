/**
 * DOM-free helpers for hardened `challenge.verify` predicates (Ch 1–4).
 *
 * A verify predicate must judge the REAL check result (the reachable graph and
 * every `states_text` entry), never the raw source text: a learner can always
 * hide a keyword in a comment, redefine an invariant as TRUE, or drop it from
 * the .cfg and still get `status: "ok"`. Chapter modules import this file,
 * which the Edge Worker evaluates, so nothing here touches window/document.
 */
import type { WasmCheckResult } from "../../../contracts.ts";
import { outgoingEdges, parseStateText } from "./spec.ts";

/**
 * Removes TLA+ / .cfg comments: `\* ...` to end of line and `(* ... *)` blocks
 * (which nest in TLA+). String literals are kept verbatim, so `"\*"` survives.
 * Newlines inside removed block comments are preserved to keep line numbers.
 */
export const stripTlaComments = (source: string): string => {
  let out = "";
  let depth = 0;
  let index = 0;
  while (index < source.length) {
    const char = source[index] ?? "";
    const next = source[index + 1] ?? "";
    if (depth > 0) {
      if (char === "(" && next === "*") {
        depth += 1;
        index += 2;
      } else if (char === "*" && next === ")") {
        depth -= 1;
        index += 2;
      } else {
        if (char === "\n") out += "\n";
        index += 1;
      }
      continue;
    }
    if (char === '"') {
      let end = index + 1;
      while (end < source.length && source[end] !== '"' && source[end] !== "\n") end += source[end] === "\\" ? 2 : 1;
      out += source.slice(index, end + 1);
      index = end + 1;
      continue;
    }
    if (char === "(" && next === "*") {
      depth = 1;
      index += 2;
      continue;
    }
    if (char === "\\" && next === "*") {
      while (index < source.length && source[index] !== "\n") index += 1;
      continue;
    }
    out += char;
    index += 1;
  }
  return out;
};

/** Normalised, comment-free .cfg text (one directive per whitespace-collapsed line). */
const cfgCode = (cfg: string): string => stripTlaComments(cfg).replace(/[ \t]+/g, " ");

/** True when the comment-free .cfg checks `INVARIANT name` (also `INVARIANTS a name b`). */
export const cfgChecksInvariant = (cfg: string, name: string): boolean => {
  const code = cfgCode(cfg);
  const block = /\bINVARIANTS?\b([\s\S]*?)(?=\b(?:INIT|NEXT|SPECIFICATION|INVARIANTS?|PROPERTY|PROPERTIES|CONSTANTS?|CONSTRAINTS?|ACTION_CONSTRAINTS?|SYMMETRY|VIEW|CHECK_DEADLOCK|ALIAS|POSTCONDITION)\b|$)/g;
  for (let match = block.exec(code); match !== null; match = block.exec(code)) {
    if ((match[1] ?? "").split(/\s+/).includes(name)) return true;
  }
  return false;
};

/** True when the comment-free .cfg turns deadlock checking off. */
export const cfgDisablesDeadlock = (cfg: string): boolean => /\bCHECK_DEADLOCK\s+FALSE\b/.test(cfgCode(cfg));

/**
 * The comment-free body of top-level definition `name == body` in a TLA+
 * module: everything up to the next top-level definition or the `====` footer.
 * Returns null when the module does not define `name`.
 */
export const definitionBody = (tla: string, name: string): string | null => {
  const code = stripTlaComments(tla);
  const lines = code.split("\n");
  const start = lines.findIndex((line) => new RegExp(`^${name}(?:\\([^)]*\\))?\\s*==`).test(line));
  if (start === -1) return null;
  const first = (lines[start] ?? "").replace(/^[^=]*==/, "");
  const body = [first];
  for (const line of lines.slice(start + 1)) {
    if (/^\S/.test(line)) break;
    body.push(line);
  }
  return body.join("\n").trim();
};

/** Parsed `var -> value text` for every graph state (index-aligned with `states_text`). */
export const allStates = (res: WasmCheckResult): ReadonlyArray<Readonly<Record<string, string>>> =>
  (res.states_text ?? []).map((text) => parseStateText(text));

/** Graph states reachable from `init_indices` by following real CSR edges (BFS). */
export const reachableStates = (res: WasmCheckResult): ReadonlySet<number> => {
  const graph = res.graph;
  const seen = new Set<number>();
  if (graph === undefined) return seen;
  const queue = graph.init_indices.filter((id) => id >= 0 && id < graph.state_count);
  for (const id of queue) seen.add(id);
  for (let head = 0; head < queue.length; head += 1) {
    for (const edge of outgoingEdges(res, queue[head] ?? -1)) {
      if (seen.has(edge.to)) continue;
      seen.add(edge.to);
      queue.push(edge.to);
    }
  }
  return seen;
};

/** Every real transition `[from, to]` of the graph. */
export const allTransitions = (res: WasmCheckResult): ReadonlyArray<readonly [number, number]> => {
  const count = res.graph?.state_count ?? 0;
  const out: Array<readonly [number, number]> = [];
  for (let from = 0; from < count; from += 1) for (const edge of outgoingEdges(res, from)) out.push([from, edge.to]);
  return out;
};

/**
 * Common precondition for every chapter: the check finished `ok`, exposed its
 * state graph, and `states_text` covers every graph state.
 */
export const hasCompleteGraph = (res: WasmCheckResult): boolean =>
  res.status === "ok" &&
  res.graph !== undefined &&
  res.graph.state_count > 0 &&
  res.graph.init_indices.length > 0 &&
  (res.states_text?.length ?? 0) === res.graph.state_count;

/** Integer value of a TLA+ value text (`-1`, `40`), NaN otherwise. */
export const intOf = (value: string | undefined): number => (value !== undefined && /^-?\d+$/.test(value.trim()) ? Number(value) : Number.NaN);

/** Human summary of a checker result that did not finish `ok`. */
export const checkerSummary = (res: WasmCheckResult): string =>
  `The checker returned ${res.status.replace(/_/g, " ")}${res.violated_name === undefined ? "" : ` (${res.violated_name})`}${res.message === undefined ? "" : `: ${res.message}`}.`;

/** Collects failure reasons; `passed` only when none were added. */
export const verdict = (
  reasons: ReadonlyArray<string | false | null | undefined>,
  ok: string,
): { readonly passed: boolean; readonly feedback: string } => {
  const failures = reasons.filter((reason): reason is string => typeof reason === "string" && reason !== "");
  return failures.length === 0 ? { passed: true, feedback: ok } : { passed: false, feedback: failures[0] ?? "" };
};
