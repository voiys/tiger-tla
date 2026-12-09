/**
 * Turns a raw `WasmCheckResult` for LastTicket into the small, schema-typed
 * summary the hero renders: verdict numbers, the reachable graph (nodes keyed
 * by `alice|bob|tickets`, edges labelled by action) and the counterexample.
 * Anything missing or malformed is an error string: the hero shows it instead
 * of guessing.
 */
import * as Schema from "effect/Schema";

import type { WasmCheckResult } from "../../contracts.ts";
import { HERO_ACTIONS, isHeroAction } from "./heroSpec.ts";
import { isBuyer, stateKey, type TicketState } from "./sim.ts";

export const BuyerSchema = Schema.Literals(["browsing", "buying", "done"]);
export const ActionSchema = Schema.Literals(["AliceChecks", "AliceBuys", "BobChecks", "BobBuys"]);

export const TicketStateSchema = Schema.Struct({
  tickets: Schema.Number,
  alice: BuyerSchema,
  bob: BuyerSchema,
});

export const GraphNodeSchema = Schema.Struct({
  key: Schema.String,
  state: TicketStateSchema,
  level: Schema.Number,
});
export type GraphNode = typeof GraphNodeSchema.Type;

export const GraphEdgeSchema = Schema.Struct({
  from: Schema.Number,
  to: Schema.Number,
  action: ActionSchema,
});
export type GraphEdge = typeof GraphEdgeSchema.Type;

export const TraceStepSchema = Schema.Struct({
  key: Schema.String,
  state: TicketStateSchema,
  action: Schema.NullOr(ActionSchema),
});
export type TraceStep = typeof TraceStepSchema.Type;

export const HeroCheckSchema = Schema.Struct({
  fixed: Schema.Boolean,
  status: Schema.String,
  exitCode: Schema.Number,
  distinct: Schema.Number,
  generated: Schema.Number,
  depth: Schema.Number,
  violatedName: Schema.NullOr(Schema.String),
  elapsedMs: Schema.Number,
  nodes: Schema.Array(GraphNodeSchema),
  edges: Schema.Array(GraphEdgeSchema),
  trace: Schema.Array(TraceStepSchema),
});
export type HeroCheck = typeof HeroCheckSchema.Type;

export type ParseOutcome = { readonly ok: true; readonly check: HeroCheck } | { readonly ok: false; readonly error: string };

const VALUE_LINE = /^(?:\/\\\s*)?(alice|bob|tickets)\s*=\s*(.+)$/;

/** Parses a TLC-style state block (`/\ alice = "buying"` lines) into a TicketState. */
const parseStateText = (text: string): TicketState | null => {
  let tickets: number | null = null;
  let alice: TicketState["alice"] | null = null;
  let bob: TicketState["bob"] | null = null;
  for (const raw of text.split("\n")) {
    const match = VALUE_LINE.exec(raw.trim());
    if (match === null) continue;
    const [, name, value = ""] = match;
    const unquoted = value.trim().replace(/^"(.*)"$/, "$1");
    if (name === "tickets") {
      const parsed = Number(unquoted);
      if (!Number.isInteger(parsed)) return null;
      tickets = parsed;
    } else if (isBuyer(unquoted)) {
      if (name === "alice") alice = unquoted;
      else bob = unquoted;
    } else {
      return null;
    }
  }
  return tickets === null || alice === null || bob === null ? null : { tickets, alice, bob };
};

const TRACE_HEADER = /^State\s+\d+:\s*<([^>]*)>\s*$/;

/** Splits `trace_text` into states; the header's first word is the action (or "Initial"). */
const parseTrace = (traceText: string): ReadonlyArray<TraceStep> | null => {
  const steps: Array<TraceStep> = [];
  const blocks = traceText.split(/\n\s*\n/).map((block) => block.trim()).filter((block) => block !== "");
  for (const block of blocks) {
    const [header = "", ...body] = block.split("\n");
    const match = TRACE_HEADER.exec(header.trim());
    if (match === null) return null;
    const label = (match[1] ?? "").trim().split(/\s+/)[0] ?? "";
    const state = parseStateText(body.join("\n"));
    if (state === null) return null;
    if (steps.length === 0) {
      steps.push({ key: stateKey(state), state, action: null });
    } else {
      if (!isHeroAction(label)) return null;
      steps.push({ key: stateKey(state), state, action: label });
    }
  }
  return steps;
};

export const summarizeCheck = (result: WasmCheckResult, fixed: boolean): ParseOutcome => {
  const fail = (error: string): ParseOutcome => ({ ok: false, error });
  if (result.status === "parse_error" || result.status === "config_error" || result.status === "runtime_error") {
    return fail(`tiger-tla.wasm returned ${result.status} (exit ${result.exit_code}): ${result.message ?? "no message"}`);
  }
  const { graph, states_text: statesText } = result;
  if (graph === undefined || statesText === undefined) return fail("tiger-tla.wasm returned no state graph (graph/states_text missing).");
  if (statesText.length !== graph.state_count) {
    return fail(`state graph mismatch: ${graph.state_count} states but ${statesText.length} state texts.`);
  }
  if (result.distinct === undefined || result.generated === undefined || result.depth === undefined) {
    return fail("tiger-tla.wasm result is missing distinct/generated/depth.");
  }

  const actionNames = result.actions ?? HERO_ACTIONS;
  const nodes: Array<GraphNode> = [];
  for (let index = 0; index < graph.state_count; index += 1) {
    const state = parseStateText(statesText[index] ?? "");
    if (state === null) return fail(`could not read state ${index + 1} from tiger-tla.wasm: ${JSON.stringify(statesText[index])}`);
    nodes.push({ key: stateKey(state), state, level: graph.level[index] ?? 0 });
  }

  const edges: Array<GraphEdge> = [];
  for (let from = 0; from < graph.state_count; from += 1) {
    const start = graph.offsets[from] ?? 0;
    const end = graph.offsets[from + 1] ?? start;
    for (let edge = start; edge < end; edge += 1) {
      const to = graph.edges[edge];
      const actName = actionNames[graph.edge_acts[edge] ?? -1];
      if (to === undefined || actName === undefined || !isHeroAction(actName)) {
        return fail(`malformed CSR edge ${edge} in tiger-tla.wasm graph.`);
      }
      edges.push({ from, to, action: actName });
    }
  }

  let trace: ReadonlyArray<TraceStep> = [];
  if (result.trace_text !== undefined && result.trace_text.trim() !== "") {
    const parsed = parseTrace(result.trace_text);
    if (parsed === null) return fail("could not read the counterexample trace from tiger-tla.wasm.");
    trace = parsed;
  }

  return {
    ok: true,
    check: {
      fixed,
      status: result.status,
      exitCode: result.exit_code,
      distinct: result.distinct,
      generated: result.generated,
      depth: result.depth,
      violatedName: result.violated_name ?? null,
      elapsedMs: result.elapsed_ms,
      nodes,
      edges,
      trace,
    },
  };
};
