/**
 * Shared chrome for chapter toys (Ch 1–8): header with verdict stamp, an SVG
 * stage, a control row of action buttons and a live state readout. Module
 * scope is DOM-free; everything is created inside `createToyFrame`, which a
 * toy calls from its `mountToy(host, ctx)`.
 *
 * Action buttons carry `data-action` (bare tag or full label). The frame wires
 * click -> ctx.onFireAction, hover -> ctx.onHoverAction, and on every `sync`
 * marks each button `data-enabled` / `data-hot` / `data-active` from the
 * context. Disabled actions stay clickable on purpose: the studio answers by
 * flashing the unsatisfied guard in the spec. Styles live in engine/learn.css
 * (`.toy*` classes).
 */
import type { ToyMountContext } from "../../../contracts.ts";
import { html, svg, verdictLabel } from "./motion.ts";
import { actionMatches } from "./spec.ts";
import { isActionEnabled, isActionHighlighted, toyValues } from "./toyKit.ts";

export interface ToyFrame {
  readonly root: HTMLElement;
  /** The SVG stage (`viewBox` set from options). */
  readonly stage: SVGSVGElement;
  /** Row of action buttons and groups. */
  readonly controls: HTMLElement;
  /** One polite HTML status line under the stage, for text too long to sit in the SVG. */
  readonly status: HTMLElement;
  readonly readout: HTMLElement;
  /** Adds an action button (`tag` = bare action or full label). */
  readonly button: (tag: string, label: string, group?: HTMLElement) => HTMLButtonElement;
  /** A labelled group inside the controls row (e.g. one per actor). */
  readonly group: (label: string) => HTMLElement;
  /** Re-derives button states, stamp and readout from the context. */
  readonly sync: (ctx: ToyMountContext) => void;
  readonly destroy: () => void;
}

export interface ToyFrameOptions {
  readonly title: string;
  readonly viewBox: string;
  readonly stageLabel: string;
  /** Variables to show in the readout (default: all, in state order). */
  readonly readoutVars?: ReadonlyArray<string>;
}

export const createToyFrame = (host: HTMLElement, initial: ToyMountContext, options: ToyFrameOptions): ToyFrame => {
  let ctx = initial;
  const stamp = html("span", { class: "toy-stamp", "data-tone": "idle" });
  const stage = svg("svg", { class: "toy-stage", viewBox: options.viewBox, role: "img", "aria-label": options.stageLabel });
  const controls = html("div", { class: "toy-controls" });
  const readout = html("div", { class: "toy-readout", "aria-live": "polite" });
  const status = html("p", { class: "toy-status", role: "status" });
  status.hidden = true;
  const root = html(
    "div",
    { class: "toy" },
    html("div", { class: "toy-head" }, html("h2", { class: "toy-title" }, options.title), stamp),
    html("div", { class: "toy-stage-wrap" }, stage, status),
    controls,
    readout,
  );
  host.replaceChildren(root);

  const onClick = (event: MouseEvent): void => {
    const btn = event.target instanceof Element ? event.target.closest<HTMLElement>("[data-action]") : null;
    const tag = btn?.dataset.action;
    if (tag !== undefined) ctx.onFireAction(tag);
  };
  let hovered: string | null = null;
  const onOver = (event: PointerEvent): void => {
    const btn = event.target instanceof Element ? event.target.closest<HTMLElement>("[data-action]") : null;
    const tag = btn?.dataset.action ?? null;
    if (tag === hovered) return;
    hovered = tag;
    ctx.onHoverAction(tag);
  };
  const onLeave = (): void => {
    if (hovered === null) return;
    hovered = null;
    ctx.onHoverAction(null);
  };
  controls.addEventListener("click", onClick);
  controls.addEventListener("pointerover", onOver);
  controls.addEventListener("pointerleave", onLeave);

  const sync = (next: ToyMountContext): void => {
    ctx = next;
    const ready = ctx.wasmResult?.graph !== undefined && ctx.activeStep >= 0;
    root.dataset.ready = ready ? "true" : "false";
    for (const btn of controls.querySelectorAll<HTMLButtonElement>("button[data-action]")) {
      const tag = btn.dataset.action ?? "";
      const enabled = tag === "Init" ? ready : ready && isActionEnabled(ctx, tag);
      btn.dataset.enabled = enabled ? "true" : "false";
      btn.setAttribute("aria-disabled", enabled ? "false" : "true");
      btn.dataset.hot = isActionHighlighted(ctx, tag) ? "true" : "false";
      const active = ctx.activeAction;
      btn.dataset.active = active !== null && (tag.includes("(") ? active === tag : actionMatches(active, tag)) ? "true" : "false";
    }
    const verdict = verdictLabel(ctx.wasmResult?.status);
    stamp.textContent = ctx.wasmResult?.violated_name === undefined ? verdict.text : `${verdict.text} · ${ctx.wasmResult.violated_name}`;
    stamp.dataset.tone = verdict.tone;
    const values = toyValues(ctx);
    const names = options.readoutVars ?? Object.keys(values);
    readout.replaceChildren(
      ...(ready
        ? names.map((name) => html("code", { class: "toy-value" }, `${name} = ${values[name] ?? "?"}`))
        : [html("span", { class: "toy-value toy-value-idle" }, ctx.wasmResult === null ? "Starting checker…" : "No state graph for this spec")]),
    );
  };

  return {
    root,
    stage,
    controls,
    status,
    readout,
    button: (tag, label, group) => {
      const btn = html("button", { type: "button", class: "toy-btn", "data-action": tag }, label);
      (group ?? controls).append(btn);
      return btn;
    },
    group: (label) => {
      const el = html("div", { class: "toy-group", role: "group", "aria-label": label }, html("span", { class: "toy-group-label" }, label));
      controls.append(el);
      return el;
    },
    sync,
    destroy: () => {
      controls.removeEventListener("click", onClick);
      controls.removeEventListener("pointerover", onOver);
      controls.removeEventListener("pointerleave", onLeave);
      root.remove();
    },
  };
};
