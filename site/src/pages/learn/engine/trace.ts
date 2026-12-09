/**
 * Walk/trace model over a WASM check result (DOM-free, pure).
 *
 * A Walk is a list of steps through the reachable-state graph: step 0 is an
 * initial state, step k+1 follows one graph edge from step k. For a violation
 * the studio starts from the counterexample (trace_text mapped onto graph
 * state ids); for a passing model it starts at the first initial state and
 * grows as the learner fires actions.
 */
import type { WasmCheckResult } from "../../../contracts.ts";
import { actionMatches, outgoingEdges, parseStateText } from "./spec.ts";

export interface WalkStep {
  /** Graph state index (into `graph`, `states_text`). */
  readonly state: number;
  /** Action label that led INTO this state (`null` for the initial state). */
  readonly action: string | null;
}

export interface ParsedTraceState {
  readonly action: string | null;
  readonly text: string;
}

const STATE_HEADER = /^State\s+\d+:\s*<(.*)>\s*$/;

/** Parses TLC-style `trace_text` into its states (`Back to state` / stuttering lines are ignored). */
export const parseTraceText = (traceText: string | undefined): ReadonlyArray<ParsedTraceState> => {
  if (traceText === undefined || traceText.trim() === "") return [];
  const states: Array<{ action: string | null; lines: Array<string> }> = [];
  for (const rawLine of traceText.split("\n")) {
    const header = STATE_HEADER.exec(rawLine.trim());
    if (header !== null) {
      const label = header[1] ?? "";
      const lineAt = label.search(/\sline\s\d+/);
      const action = label.startsWith("Initial predicate") ? null : (lineAt === -1 ? label : label.slice(0, lineAt)).trim();
      states.push({ action, lines: [] });
      continue;
    }
    const current = states[states.length - 1];
    if (current !== undefined && rawLine.trim() !== "" && !/^(Back to state|Stuttering)/i.test(rawLine.trim())) {
      current.lines.push(rawLine);
    }
  }
  return states.map((state) => ({ action: state.action, text: state.lines.join("\n") }));
};

/** Canonical key for comparing a state text from `trace_text` with one from `states_text`. */
export const stateKey = (text: string): string => {
  const values = parseStateText(text);
  return Object.keys(values)
    .sort()
    .map((name) => `${name}=${values[name]}`)
    .join("|");
};

export interface CounterexampleWalk {
  readonly steps: ReadonlyArray<WalkStep>;
  /** Trace states that could not be located in the graph (should be 0; reported, never hidden). */
  readonly unmatched: number;
}

/** Maps a violation's `trace_text` onto graph state ids. Null when there is no trace. */
export const counterexampleWalk = (result: WasmCheckResult): CounterexampleWalk | null => {
  const trace = parseTraceText(result.trace_text);
  const texts = result.states_text;
  if (trace.length === 0 || texts === undefined) return null;
  const index = new Map<string, number>();
  texts.forEach((text, id) => {
    const key = stateKey(text);
    if (!index.has(key)) index.set(key, id);
  });
  const steps: Array<WalkStep> = [];
  let unmatched = 0;
  for (const state of trace) {
    const id = index.get(stateKey(state.text));
    if (id === undefined) {
      unmatched += 1;
      continue;
    }
    steps.push({ state: id, action: state.action });
  }
  return steps.length === 0 ? null : { steps, unmatched };
};

/** The starting walk for a result: its counterexample, else its first initial state. */
export const initialWalk = (result: WasmCheckResult | null): ReadonlyArray<WalkStep> => {
  if (result === null) return [];
  const counterexample = counterexampleWalk(result);
  if (counterexample !== null) {
    if (counterexample.unmatched > 0) {
      console.warn(`[tiger-tla learn] ${counterexample.unmatched} counterexample state(s) were not found in the state graph`);
    }
    return counterexample.steps;
  }
  const init = result.graph?.init_indices[0];
  return init === undefined ? [] : [{ state: init, action: null }];
};

/** Shortest path (BFS tree via `parent`/`in_act`) from an initial state to `state`. */
export const pathToState = (result: WasmCheckResult, state: number): ReadonlyArray<WalkStep> => {
  const graph = result.graph;
  if (graph === undefined || state < 0 || state >= graph.state_count) return [];
  const steps: Array<WalkStep> = [];
  let current = state;
  for (let guard = 0; current >= 0 && guard <= graph.state_count; guard += 1) {
    const act = graph.in_act[current] ?? -1;
    steps.push({ state: current, action: act < 0 ? null : (result.actions?.[act] ?? null) });
    current = graph.parent[current] ?? -1;
  }
  return steps.reverse();
};

/** The edge to fire for a toy/spec action tag from `state` (exact label first, then base-name match). */
export const findEdge = (
  result: WasmCheckResult | null,
  state: number,
  tag: string,
): { readonly to: number; readonly action: string } | null => {
  const edges = outgoingEdges(result, state);
  const exact = edges.find((edge) => edge.action === tag);
  // A parameterized tag (`Grant("c2")`) must match exactly; a bare tag (`Grant`) takes the first enabled instance.
  if (exact !== undefined || tag.includes("(")) return exact ?? null;
  return edges.find((edge) => actionMatches(edge.action, tag)) ?? null;
};

/** Variables whose value differs between two graph states. */
export const changedVariables = (result: WasmCheckResult | null, from: number | null, to: number): ReadonlyArray<string> => {
  if (result === null || from === null) return [];
  const a = parseStateText(result.states_text?.[from] ?? "");
  const b = parseStateText(result.states_text?.[to] ?? "");
  return Object.keys(b).filter((name) => a[name] !== b[name]);
};
