/**
 * Runtime motion + DOM helpers shared by the Learn studio and every chapter
 * toy (Ch 1–8). Module scope is DOM-free (toys are reachable from the Edge
 * Worker through LEARN_CHAPTERS); `window`/`document` are only touched inside
 * the functions below, which run in the browser after mount.
 */
import { createSpring, isSpringSettled, stepSpring, type SpringValue } from "./spring.ts";

export const SVG_NS = "http://www.w3.org/2000/svg";

/** Live `prefers-reduced-motion: reduce` check (call at runtime only). */
export const prefersReducedMotion = (): boolean =>
  typeof window !== "undefined" &&
  typeof window.matchMedia === "function" &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

type AttrValue = string | number | boolean | null | undefined;

const applyAttrs = (el: Element, attrs: Readonly<Record<string, AttrValue>>): void => {
  for (const [name, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) el.removeAttribute(name);
    else el.setAttribute(name, value === true ? "" : String(value));
  }
};

/** `svg("circle", { cx: 4, r: 2 }, child...)` */
export const svg = <K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Readonly<Record<string, AttrValue>> = {},
  ...children: ReadonlyArray<Node | string>
): SVGElementTagNameMap[K] => {
  const el = document.createElementNS(SVG_NS, tag);
  applyAttrs(el, attrs);
  el.append(...children);
  return el;
};

/** `html("button", { class: "x", type: "button" }, "Label")` */
export const html = <K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Readonly<Record<string, AttrValue>> = {},
  ...children: ReadonlyArray<Node | string>
): HTMLElementTagNameMap[K] => {
  const el = document.createElement(tag);
  applyAttrs(el, attrs);
  el.append(...children);
  return el;
};

export const setAttrs = applyAttrs;

/**
 * A keyed set of springs driven by one requestAnimationFrame loop that only
 * runs while something is moving. `render` is called every frame with the
 * current positions; under reduced motion targets are applied instantly.
 */
export interface SpringSet {
  /** Sets a target (creating the spring at `target` the first time). `snap` jumps without animating. */
  readonly set: (key: string, target: number, snap?: boolean) => void;
  readonly get: (key: string) => number;
  /** Adds velocity for a tactile "press" kick. */
  readonly kick: (key: string, velocity: number) => void;
  readonly destroy: () => void;
}

export const createSpringSet = (render: (get: (key: string) => number) => void): SpringSet => {
  const springs = new Map<string, SpringValue>();
  let frame = 0;
  let last = 0;
  let destroyed = false;

  const get = (key: string): number => springs.get(key)?.pos ?? 0;

  const tick = (now: number): void => {
    frame = 0;
    if (destroyed) return;
    const delta = last === 0 ? 16 : now - last;
    last = now;
    const reduce = prefersReducedMotion();
    let moving = false;
    for (const [key, spring] of springs) {
      const next = stepSpring(spring, delta, reduce);
      springs.set(key, next);
      if (!isSpringSettled(next)) moving = true;
    }
    render(get);
    if (moving) frame = window.requestAnimationFrame(tick);
    else last = 0;
  };

  const wake = (): void => {
    if (destroyed || frame !== 0) return;
    frame = window.requestAnimationFrame(tick);
  };

  return {
    set: (key, target, snap = false) => {
      const existing = springs.get(key);
      if (existing === undefined || snap || prefersReducedMotion()) {
        springs.set(key, createSpring(target));
        render(get);
        return;
      }
      if (existing.target === target) return;
      springs.set(key, { ...existing, target });
      wake();
    },
    get,
    kick: (key, velocity) => {
      const existing = springs.get(key);
      if (existing === undefined || prefersReducedMotion()) return;
      springs.set(key, { ...existing, vel: existing.vel + velocity });
      wake();
    },
    destroy: () => {
      destroyed = true;
      if (frame !== 0) window.cancelAnimationFrame(frame);
      frame = 0;
      springs.clear();
    },
  };
};

/** Shared verdict stamp text for toys (`OK`, `VIOLATION`, `DEADLOCK`, `LASSO LOOP`). */
export const verdictLabel = (status: string | undefined): { readonly text: string; readonly tone: "ok" | "bad" | "idle" } => {
  switch (status) {
    case undefined:
      return { text: "CHECKING…", tone: "idle" };
    case "ok":
      return { text: "OK", tone: "ok" };
    case "invariant":
    case "action_property":
    case "assertion":
      return { text: "VIOLATION", tone: "bad" };
    case "deadlock":
      return { text: "DEADLOCK", tone: "bad" };
    case "property":
      return { text: "LASSO LOOP", tone: "bad" };
    default:
      return { text: status.toUpperCase().replace(/_/g, " "), tone: "bad" };
  }
};
