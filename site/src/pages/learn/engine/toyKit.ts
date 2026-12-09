/**
 * Helpers for chapter toys (Ch 1–8), DOM-free at module scope.
 *
 * ToyMountContext semantics inside the Learn studio:
 * - `wasmResult`: the latest check of the chapter buffer (null while the
 *   checker boots or after a failed check).
 * - `activeStep`: the GRAPH STATE INDEX the studio is showing (an index into
 *   `wasmResult.graph` / `wasmResult.states_text`), or -1 when there is none.
 *   Read the values with `toyValues(ctx)`.
 * - `activeAction`: label of the action that led into the current state
 *   (`AliceBuys`, `Grant("c2")`), null at an initial state.
 * - `highlightedAction`: action hovered in the spec, graph or toy (bare tag
 *   like `Grant` or full label).
 * - `onFireAction(tag)`: take one step. A bare tag (`Grant`) fires the first
 *   enabled instance; a full label (`Grant("c2")`) fires exactly that one.
 *   `Init` returns to the initial state. A disabled action flashes its guard.
 * - `onSelectStep(i)`: jump to graph state `i` (shortest path from Init).
 */
import type { ToyMountContext } from "../../../contracts.ts";
import { actionMatches, outgoingEdges, parseFunctionValue, stateValues, unquote } from "./spec.ts";

export { parseFunctionValue, unquote };

/** `var -> TLA+ value text` for the state the studio is showing. */
export const toyValues = (ctx: Pick<ToyMountContext, "wasmResult" | "activeStep">): Readonly<Record<string, string>> =>
  stateValues(ctx.wasmResult, ctx.activeStep);

/** Action labels enabled from the current state. */
export const enabledActions = (ctx: Pick<ToyMountContext, "wasmResult" | "activeStep">): ReadonlyArray<string> =>
  outgoingEdges(ctx.wasmResult, ctx.activeStep).map((edge) => edge.action);

/** Whether `tag` can fire now (full labels match exactly, bare tags match any instance). */
export const isActionEnabled = (ctx: Pick<ToyMountContext, "wasmResult" | "activeStep">, tag: string): boolean =>
  enabledActions(ctx).some((label) => (tag.includes("(") ? label === tag : actionMatches(label, tag)));

/** Whether `tag` is the action being hovered elsewhere (spec line, graph edge). */
export const isActionHighlighted = (ctx: Pick<ToyMountContext, "highlightedAction">, tag: string): boolean => {
  const hot = ctx.highlightedAction;
  if (hot === null || hot === "") return false;
  return hot.includes("(") && tag.includes("(") ? hot === tag : actionMatches(hot, tag);
};

/** Integer value of a variable (NaN when absent or not an integer). */
export const intValue = (values: Readonly<Record<string, string>>, name: string): number => {
  const raw = values[name];
  return raw !== undefined && /^-?\d+$/.test(raw) ? Number(raw) : Number.NaN;
};
