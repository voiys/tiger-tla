/**
 * Chapter 5 toy — Dining Engineers (circular probe ring). Owned by P-03b.
 *
 * A local JS replica of DiningEngineers' Next relation drives an SVG lab
 * table: probes spring from the table into an engineer's hand, red
 * wait-arrows show who waits on whom, and when no action is enabled the
 * arrows close into a ring and a DEADLOCK stamp springs in. The probe order
 * (starter `First(s) == s` vs fixed lower-ID-first) is read from the spec the
 * studio shows, so applying the fix changes the toy too.
 *
 * DOM is only touched inside mountDiningEngineersToy (never at import time).
 */
import type { BilingualSpec, ToyController, ToyMountContext } from "../../../contracts.ts";
import {
  actionButton,
  applyStamp,
  createSpringDriver,
  createStudioSync,
  createToyShell,
  el,
  mergeCtx,
  parseFunctionValue,
  plainButton,
  r2,
  svgEl,
  syncActionHighlights,
  unquote,
  type ActionButton,
} from "./ch05to08-kit.ts";

type EngState = "coding" | "one_probe" | "debugging";
const SEATS = [0, 1, 2] as const;
const FREE = 3;

interface DiningState {
  readonly state: ReadonlyArray<EngState>;
  readonly probe: ReadonlyArray<number>;
}

const initialState = (): DiningState => ({ state: ["coding", "coding", "coding"], probe: [FREE, FREE, FREE] });

/** True when the spec uses the fixed lower-ID-first ordering (line 6). */
export const usesOrderedProbes = (spec: BilingualSpec): boolean =>
  spec.lines.some((line) => line.tla.startsWith("First(s) == IF"));

const makeOrdering = (ordered: boolean) => {
  const first = (s: number): number => {
    const n = (s + 1) % 3;
    return ordered ? (s < n ? s : n) : s;
  };
  const second = (s: number): number => {
    const n = (s + 1) % 3;
    return ordered ? (s < n ? n : s) : n;
  };
  return { first, second };
};

type Kind = "TakeFirst" | "TakeSecond" | "ReleaseBoth";

const enabled = (st: DiningState, kind: Kind, s: number, ord: ReturnType<typeof makeOrdering>): boolean => {
  switch (kind) {
    case "TakeFirst":
      return st.state[s] === "coding" && st.probe[ord.first(s)] === FREE;
    case "TakeSecond":
      return st.state[s] === "one_probe" && st.probe[ord.second(s)] === FREE;
    case "ReleaseBoth":
      return st.state[s] === "debugging";
  }
};

const apply = (st: DiningState, kind: Kind, s: number, ord: ReturnType<typeof makeOrdering>): DiningState => {
  const state = [...st.state];
  const probe = [...st.probe];
  switch (kind) {
    case "TakeFirst":
      probe[ord.first(s)] = s;
      state[s] = "one_probe";
      break;
    case "TakeSecond":
      probe[ord.second(s)] = s;
      state[s] = "debugging";
      break;
    case "ReleaseBoth":
      probe[ord.first(s)] = FREE;
      probe[ord.second(s)] = FREE;
      state[s] = "coding";
      break;
  }
  return { state, probe };
};

const KINDS: ReadonlyArray<Kind> = ["TakeFirst", "TakeSecond", "ReleaseBoth"];

const ENG_STATES: ReadonlyArray<EngState> = ["coding", "one_probe", "debugging"];

/** Reads `state` / `probe` from a studio graph state; null when the spec on screen uses other shapes. */
export const diningFromValues = (values: Readonly<Record<string, string>>): DiningState | null => {
  const stateFn = parseFunctionValue(values.state);
  const probeFn = parseFunctionValue(values.probe);
  const state: Array<EngState> = [];
  const probe: Array<number> = [];
  for (const s of SEATS) {
    const st = unquote(stateFn[String(s)]);
    const pr = Number(probeFn[String(s)]);
    if (!ENG_STATES.includes(st as EngState) || !Number.isInteger(pr) || pr < 0 || pr > FREE) return null;
    state.push(st as EngState);
    probe.push(pr);
  }
  return { state, probe };
};

const sameDining = (a: DiningState, b: DiningState): boolean =>
  SEATS.every((s) => a.state[s] === b.state[s] && a.probe[s] === b.probe[s]);

// Geometry (SVG user units). CY leaves room above seat E0 for its status label.
const CX = 160;
const CY = 140;
const SEAT_R = 100;
const PROBE_R = 48;
const HAND_R = 74;
const deg = (d: number): number => (d * Math.PI) / 180;
const seatAngle = (s: number): number => -90 + s * 120;
const probeAngle = (p: number): number => seatAngle(p) + 60;
const polar = (r: number, angleDeg: number): readonly [number, number] => [
  CX + r * Math.cos(deg(angleDeg)),
  CY + r * Math.sin(deg(angleDeg)),
];

const probeTarget = (p: number, holder: number): readonly [number, number] => {
  if (holder === FREE) return polar(PROBE_R, probeAngle(p));
  // Probe p sits clockwise (+60°) of seat p and counter-clockwise (-60°) of seat p+1.
  const side = p === holder ? 24 : -24;
  return polar(HAND_R, seatAngle(holder) + side);
};

const STATE_TONE: Readonly<Record<EngState, string>> = {
  coding: "var(--ink)",
  one_probe: "var(--warn-amber)",
  debugging: "var(--proof-green)",
};

export const mountDiningEngineersToy = (host: HTMLElement, initialCtx: ToyMountContext): ToyController => {
  let ctx = initialCtx;
  let ord = makeOrdering(usesOrderedProbes(ctx.spec));
  let sim = initialState();
  /** tiger-tla BFS depth: the initial state is depth 1. */
  let depth = 1;
  const studio = createStudioSync();
  let timers: Array<ReturnType<typeof setTimeout>> = [];
  const history: Array<string> = [];

  const shell = createToyShell(host, "Dining Engineers · lab table", "Dining Engineers interactive toy");

  // ---- SVG stage -----------------------------------------------------------
  const svg = svgEl("svg", { viewBox: "0 0 320 240", role: "img", "aria-label": "Three engineers around a table sharing three probes" });
  const table = svgEl("circle", {
    cx: CX,
    cy: CY,
    r: 62,
    fill: "var(--bg-recessed, var(--bg))",
    stroke: "var(--rule)",
    "stroke-width": 1.5,
  });
  const ring = svgEl("circle", {
    cx: CX,
    cy: CY,
    r: 86,
    fill: "none",
    stroke: "var(--violation-red)",
    "stroke-width": 3,
    "stroke-dasharray": "10 8",
    opacity: 0,
  });
  const defs = svgEl("defs");
  const marker = svgEl("marker", {
    id: "t58-ch05-arrow",
    viewBox: "0 0 10 10",
    refX: 9,
    refY: 5,
    markerWidth: 7,
    markerHeight: 7,
    orient: "auto-start-reverse",
  });
  marker.append(svgEl("path", { d: "M0,0 L10,5 L0,10 z", fill: "var(--violation-red)" }));
  defs.append(marker);
  svg.append(defs, table, ring);

  const waitArrows = SEATS.map(() => {
    const path = svgEl("path", {
      fill: "none",
      stroke: "var(--violation-red)",
      "stroke-width": 2,
      "stroke-dasharray": "4 4",
      "marker-end": "url(#t58-ch05-arrow)",
      opacity: 0,
    });
    svg.append(path);
    return path;
  });

  const seatNodes = SEATS.map((s) => {
    const [x, y] = polar(SEAT_R, seatAngle(s));
    const g = svgEl("g", { transform: `translate(${r2(x)} ${r2(y)})` });
    const body = svgEl("circle", { r: 20, fill: "var(--bg)", stroke: "var(--ink)", "stroke-width": 2 });
    const label = svgEl("text", {
      "text-anchor": "middle",
      "dominant-baseline": "central",
      "font-family": "var(--font-mono)",
      "font-size": 12,
      "font-weight": 700,
      fill: "var(--ink)",
    });
    label.textContent = `E${s}`;
    const status = svgEl("text", {
      y: s === 0 ? -28 : 34,
      "text-anchor": "middle",
      "font-family": "var(--font-mono)",
      "font-size": 10,
      fill: "var(--ink-muted)",
    });
    g.append(body, label, status);
    svg.append(g);
    return { g, body, status, x, y };
  });

  const probeNodes = SEATS.map((p) => {
    const g = svgEl("g");
    const rect = svgEl("rect", {
      x: -11,
      y: -6,
      width: 22,
      height: 12,
      rx: 3,
      fill: "var(--ink)",
      stroke: "var(--ink)",
      "stroke-width": 1,
    });
    const label = svgEl("text", {
      "text-anchor": "middle",
      "dominant-baseline": "central",
      "font-family": "var(--font-mono)",
      "font-size": 8,
      "font-weight": 600,
      fill: "var(--bg)",
    });
    label.textContent = `P${p}`;
    g.append(rect, label);
    svg.append(g);
    return g;
  });

  shell.stage.prepend(svg);

  // ---- Controls ------------------------------------------------------------
  const buttons: Array<ActionButton & { kind: Kind; seat: number }> = [];
  const getCtx = (): ToyMountContext => ctx;
  const rows = el("div", { class: "t58-group" });
  for (const s of SEATS) {
    const row = el("div", { class: "t58-controls", role: "group", "aria-label": `Engineer ${s}` });
    for (const kind of KINDS) {
      const tag = `${kind}(${s})`;
      const button = actionButton(tag, tag, getCtx, () => fire(kind, s));
      buttons.push({ ...button, kind, seat: s });
      row.append(button.node);
    }
    rows.append(row);
  }
  const scenario = el("div", { class: "t58-controls" });
  const grabAll = plainButton("Everyone grabs First", () => runEveryoneGrabsFirst(), "primary");
  const randomStep = plainButton("Random step", () => {
    const options = buttons.filter((b) => enabled(sim, b.kind, b.seat, ord));
    const pick = options[Math.floor(Math.random() * options.length)];
    if (pick !== undefined) fire(pick.kind, pick.seat);
  });
  const reset = plainButton("Reset", () => resetSim(true));
  scenario.append(grabAll, randomStep, reset);
  shell.controls.append(rows, scenario);

  const status = el("p", { class: "t58-note", "aria-live": "off" });
  const orderNote = el("p", { class: "t58-note" });
  shell.footer.append(status, orderNote);

  // ---- Springs & render ----------------------------------------------------
  const drive = createSpringDriver(() => paint());

  const enabledCount = (): number => buttons.filter((b) => enabled(sim, b.kind, b.seat, ord)).length;

  const paint = (): void => {
    for (const p of SEATS) {
      const node = probeNodes[p];
      if (node === undefined) continue;
      node.setAttribute("transform", `translate(${r2(drive.value(`p${p}x`))} ${r2(drive.value(`p${p}y`))})`);
    }
    for (const s of SEATS) {
      const seat = seatNodes[s];
      if (seat === undefined) continue;
      const press = 1 + 0.08 * drive.value(`press${s}`);
      seat.g.setAttribute("transform", `translate(${r2(seat.x)} ${r2(seat.y)}) scale(${r2(press)})`);
    }
    const lock = drive.value("deadlock");
    ring.setAttribute("opacity", r2(Math.max(0, lock)));
    for (const s of SEATS) {
      const arrow = waitArrows[s];
      if (arrow === undefined) continue;
      arrow.setAttribute("opacity", r2(Math.max(0, drive.value(`wait${s}`))));
    }
    applyStamp(shell.stamp, drive.value("deadlock"), "DEADLOCK", "bad");
  };

  const syncTargets = (): void => {
    for (const p of SEATS) {
      const [x, y] = probeTarget(p, sim.probe[p] ?? FREE);
      drive.to(`p${p}x`, x);
      drive.to(`p${p}y`, y);
    }
    for (const s of SEATS) {
      const seat = seatNodes[s];
      const st = sim.state[s] ?? "coding";
      if (seat !== undefined) {
        seat.body.setAttribute("stroke", STATE_TONE[st]);
        seat.status.textContent = st;
      }
      // Wait arrow: engineer s holds one probe and its Second probe is held by someone else.
      const arrow = waitArrows[s];
      const holder = sim.probe[ord.second(s)] ?? FREE;
      const waiting = st === "one_probe" && holder !== FREE && holder !== s;
      if (arrow !== undefined && waiting) {
        const from = seatNodes[s];
        const to = seatNodes[holder];
        if (from !== undefined && to !== undefined) {
          // Bow each arrow toward the table centre so the three of them read as a ring.
          const mx = CX + ((from.x + to.x) / 2 - CX) * 0.35;
          const my = CY + ((from.y + to.y) / 2 - CY) * 0.35;
          const shrink = (ax: number, ay: number, bx: number, by: number): readonly [number, number] => {
            const dx = bx - ax;
            const dy = by - ay;
            const len = Math.hypot(dx, dy) || 1;
            return [bx - (dx / len) * 24, by - (dy / len) * 24];
          };
          const [sx, sy] = shrink(to.x, to.y, from.x, from.y);
          const [ex, ey] = shrink(from.x, from.y, to.x, to.y);
          arrow.setAttribute("d", `M${r2(sx)},${r2(sy)} Q${r2(mx)},${r2(my)} ${r2(ex)},${r2(ey)}`);
        }
      }
      drive.to(`wait${s}`, waiting ? 1 : 0);
    }
    const stuck = enabledCount() === 0;
    drive.to("deadlock", stuck ? 1 : 0);
    for (const button of buttons) button.node.disabled = !enabled(sim, button.kind, button.seat, ord);
    randomStep.disabled = stuck;
    status.textContent = stuck
      ? `depth ${depth} · 0 enabled actions: DEADLOCK. tiger-tla stops here with exit code 11.`
      : `depth ${depth} · ${enabledCount()} enabled action${enabledCount() === 1 ? "" : "s"}${history.length > 0 ? ` · last: ${history[history.length - 1]}` : ""}`;
    orderNote.textContent = ord.first(2) === 0
      ? "Ordered probes (fixed spec): engineer 2 reaches for P0 before P2, so the circle can never close."
      : "Starter ordering: every engineer reaches for the probe on the same side first (First(s) = s).";
    syncActionHighlights(buttons, ctx);
  };

  function fire(kind: Kind, s: number): void {
    if (!enabled(sim, kind, s, ord)) return;
    sim = apply(sim, kind, s, ord);
    depth += 1;
    const tag = `${kind}(${s})`;
    history.push(tag);
    drive.impulse(`press${s}`, 9);
    syncTargets();
    shell.announce(`${tag} fired. ${enabledCount() === 0 ? "Deadlock: no action is enabled." : `${enabledCount()} actions enabled.`}`);
    ctx.onFireAction(tag);
  }

  const clearTimers = (): void => {
    for (const t of timers) clearTimeout(t);
    timers = [];
  };

  function runEveryoneGrabsFirst(): void {
    resetSim(true);
    SEATS.forEach((s, i) => {
      timers.push(
        setTimeout(() => {
          if (enabled(sim, "TakeFirst", s, ord)) fire("TakeFirst", s);
        }, i * 320),
      );
    });
  }

  /** Back to Init; `toStudio` also moves the studio there (Reset and demo replays, not spec swaps). */
  function resetSim(toStudio: boolean): void {
    clearTimers();
    sim = initialState();
    depth = 1;
    history.length = 0;
    syncTargets();
    shell.announce("Reset: every engineer is coding and every probe is free.");
    if (toStudio) ctx.onFireAction("Init");
  }

  /** Mirror the studio's current graph state (trace stepping, graph clicks, new check results). */
  const followStudio = (): void => {
    const shown = studio.take(ctx);
    if (shown === null) return;
    const next = diningFromValues(shown.values);
    if (next === null) return;
    if (!sameDining(next, sim)) {
      clearTimers();
      history.length = 0;
      if (ctx.activeAction !== null) history.push(ctx.activeAction);
      sim = next;
    }
    depth = shown.depth;
    syncTargets();
  };

  // Initial placement without animation.
  for (const p of SEATS) {
    const [x, y] = probeTarget(p, FREE);
    drive.snap(`p${p}x`, x);
    drive.snap(`p${p}y`, y);
  }
  syncTargets();
  followStudio();
  paint();

  return {
    update: (next) => {
      const specChanged = next.spec !== undefined && next.spec !== ctx.spec;
      ctx = mergeCtx(ctx, next);
      if (specChanged) {
        ord = makeOrdering(usesOrderedProbes(ctx.spec));
        resetSim(false);
      }
      followStudio();
      syncActionHighlights(buttons, ctx);
    },
    destroy: () => {
      clearTimers();
      drive.destroy();
      shell.destroy();
    },
  };
};
