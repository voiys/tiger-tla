/**
 * Chapter 6 toy — Starving Worker & Fair Scheduler (lasso loop bar). Owned by P-03b.
 *
 * Two worker lanes (alice, bob) share one CPU lock bay. A local JS replica of
 * FairScheduler's Next relation runs the steps; the "adversary" autoplay
 * always prefers Bob, which is legal under WF_vars(Next). Under the starter
 * spec the loop never ends and the lasso ring keeps spinning ("LASSO LOOP");
 * under the fixed spec (SF_vars(Enter(w))) the fairness gate forces
 * Enter("alice") once it has been enabled and skipped. The fairness clause is
 * read from the spec the studio shows (line 28).
 *
 * DOM is only touched inside mountFairSchedulerToy (never at import time).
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

type Worker = "alice" | "bob";
type Status = "idle" | "waiting" | "running";
type Kind = "Want" | "Enter" | "Leave";

const WORKERS: ReadonlyArray<Worker> = ["alice", "bob"];
const KINDS: ReadonlyArray<Kind> = ["Want", "Enter", "Leave"];
const STATIONS: ReadonlyArray<Status> = ["idle", "waiting", "running"];

interface SchedState {
  readonly status: Readonly<Record<Worker, Status>>;
  readonly lock: "free" | Worker;
}

const initialState = (): SchedState => ({ status: { alice: "idle", bob: "idle" }, lock: "free" });

/** True when line 28 uses strong fairness on Enter (the fixed spec). */
export const usesStrongFairness = (spec: BilingualSpec): boolean =>
  spec.lines.some((line) => line.role === "spec" && /SF_vars\s*\(\s*Enter/.test(line.tla));

const enabled = (st: SchedState, kind: Kind, w: Worker): boolean => {
  switch (kind) {
    case "Want":
      return st.status[w] === "idle";
    case "Enter":
      return st.status[w] === "waiting" && st.lock === "free";
    case "Leave":
      return st.status[w] === "running";
  }
};

const apply = (st: SchedState, kind: Kind, w: Worker): SchedState => {
  switch (kind) {
    case "Want":
      return { status: { ...st.status, [w]: "waiting" }, lock: st.lock };
    case "Enter":
      return { status: { ...st.status, [w]: "running" }, lock: w };
    case "Leave":
      return { status: { ...st.status, [w]: "idle" }, lock: "free" };
  }
};

const tagOf = (kind: Kind, w: Worker): string => `${kind}("${w}")`;

/** Reads `status` / `lock` from a studio graph state; null when the spec on screen uses other shapes. */
export const schedFromValues = (values: Readonly<Record<string, string>>): SchedState | null => {
  const statusFn = parseFunctionValue(values.status);
  const alice = unquote(statusFn.alice) as Status;
  const bob = unquote(statusFn.bob) as Status;
  const lock = unquote(values.lock);
  if (!STATIONS.includes(alice) || !STATIONS.includes(bob)) return null;
  if (lock !== "free" && lock !== "alice" && lock !== "bob") return null;
  return { status: { alice, bob }, lock };
};

const sameSched = (a: SchedState, b: SchedState): boolean =>
  a.lock === b.lock && WORKERS.every((w) => a.status[w] === b.status[w]);

// Geometry
const LANE_Y: Readonly<Record<Worker, number>> = { alice: 46, bob: 118 };
const STATION_X: Readonly<Record<Status, number>> = { idle: 34, waiting: 104, running: 174 };
const RING_CX = 270;
const RING_CY = 82;
const RING_R = 40;
/** Lasso ring positions for Bob's loop while Alice waits. */
const LOOP_STATES: ReadonlyArray<Status> = ["idle", "waiting", "running"];

export const mountFairSchedulerToy = (host: HTMLElement, initialCtx: ToyMountContext): ToyController => {
  let ctx = initialCtx;
  let strong = usesStrongFairness(ctx.spec);
  let sim = initialState();
  /** tiger-tla BFS depth: the initial state is depth 1. */
  let depth = 1;
  const studio = createStudioSync();
  let aliceWait = 0;
  let bobLoops = 0;
  let skippedAliceEnter = 0;
  let forcedByGate = false;
  let lassoSeen = false;
  let auto: ReturnType<typeof setInterval> | null = null;
  let ringTurns = 0;

  const shell = createToyShell(host, "Fair Scheduler · one CPU lock", "Fair scheduler interactive toy");

  // ---- SVG stage -----------------------------------------------------------
  const svg = svgEl("svg", { viewBox: "0 0 330 168", role: "img", "aria-label": "Two worker lanes sharing one CPU lock, with a lasso loop ring" });
  for (const w of WORKERS) {
    const y = LANE_Y[w];
    svg.append(
      svgEl("line", { x1: 18, y1: y, x2: 196, y2: y, stroke: "var(--rule)", "stroke-width": 2 }),
    );
    const name = svgEl("text", { x: 18, y: y - 20, "font-family": "var(--font-mono)", "font-size": 10, fill: "var(--ink-muted)" });
    name.textContent = w;
    svg.append(name);
    for (const st of STATIONS) {
      svg.append(
        svgEl("circle", { cx: STATION_X[st], cy: y, r: 5, fill: "var(--bg)", stroke: "var(--ink-muted)", "stroke-width": 1.5 }),
      );
      const label = svgEl("text", {
        x: STATION_X[st],
        y: y + 20,
        "text-anchor": "middle",
        "font-family": "var(--font-mono)",
        "font-size": 9,
        fill: "var(--ink-muted)",
      });
      label.textContent = st;
      svg.append(label);
    }
  }
  // CPU bay
  const bay = svgEl("rect", { x: 156, y: 22, width: 36, height: 120, rx: 6, fill: "none", stroke: "var(--ink)", "stroke-width": 1.5, "stroke-dasharray": "3 3" });
  const bayLabel = svgEl("text", { x: 174, y: 160, "text-anchor": "middle", "font-family": "var(--font-mono)", "font-size": 9, fill: "var(--ink-muted)" });
  bayLabel.textContent = "CPU lock";
  const lockSlider = svgEl("rect", { x: 158, width: 32, height: 10, rx: 3, fill: "var(--ink)" });
  svg.append(bay, bayLabel, lockSlider);

  const pucks = WORKERS.map((w) => {
    const g = svgEl("g");
    const body = svgEl("circle", { r: 12, fill: "var(--bg-elevated)", stroke: "var(--ink)", "stroke-width": 2 });
    const letter = svgEl("text", {
      "text-anchor": "middle",
      "dominant-baseline": "central",
      "font-family": "var(--font-mono)",
      "font-size": 11,
      "font-weight": 700,
      fill: "var(--ink)",
    });
    letter.textContent = w === "alice" ? "A" : "B";
    g.append(body, letter);
    svg.append(g);
    return { w, g, body };
  });

  const waitBadge = svgEl("text", {
    x: 104,
    y: LANE_Y.alice - 20,
    "text-anchor": "middle",
    "font-family": "var(--font-mono)",
    "font-size": 10,
    "font-weight": 700,
    fill: "var(--warn-amber)",
  });
  svg.append(waitBadge);

  // Lasso ring
  const ring = svgEl("circle", { cx: RING_CX, cy: RING_CY, r: RING_R, fill: "none", stroke: "var(--rule)", "stroke-width": 2 });
  const ringTitle = svgEl("text", { x: RING_CX, y: 24, "text-anchor": "middle", "font-family": "var(--font-mono)", "font-size": 9, fill: "var(--ink-muted)" });
  ringTitle.textContent = "Bob's loop";
  svg.append(ring, ringTitle);
  LOOP_STATES.forEach((st, i) => {
    const a = (-90 + i * 120) * (Math.PI / 180);
    const x = RING_CX + RING_R * Math.cos(a);
    const y = RING_CY + RING_R * Math.sin(a);
    svg.append(svgEl("circle", { cx: x, cy: y, r: 4, fill: "var(--ink-muted)" }));
    // Every label is centred on its node (top one above, others below) so none crosses the viewBox edge.
    const label = svgEl("text", {
      x,
      y: y + (i === 0 ? -8 : 16),
      "text-anchor": "middle",
      "font-family": "var(--font-mono)",
      "font-size": 8,
      fill: "var(--ink-muted)",
    });
    label.textContent = st;
    svg.append(label);
  });
  const ringMarker = svgEl("circle", { r: 7, fill: "var(--violation-red)" });
  const ringCount = svgEl("text", {
    x: RING_CX,
    y: RING_CY + 4,
    "text-anchor": "middle",
    "font-family": "var(--font-mono)",
    "font-size": 11,
    "font-weight": 700,
    fill: "var(--ink)",
  });
  svg.append(ringMarker, ringCount);
  shell.stage.prepend(svg);

  // ---- Controls ------------------------------------------------------------
  const getCtx = (): ToyMountContext => ctx;
  const buttons: Array<ActionButton & { kind: Kind; w: Worker }> = [];
  const lanes = el("div", { class: "t58-group" });
  for (const w of WORKERS) {
    const row = el("div", { class: "t58-controls", role: "group", "aria-label": `Worker ${w}` });
    for (const kind of KINDS) {
      const tag = tagOf(kind, w);
      const button = actionButton(tag, tag, getCtx, () => {
        // A manual step leaves the adversary run, so its forced-progress verdict no longer applies.
        forcedByGate = false;
        stopAuto();
        fire(kind, w);
      });
      buttons.push({ ...button, kind, w });
      row.append(button.node);
    }
    lanes.append(row);
  }
  const scenario = el("div", { class: "t58-controls" });
  const adversary = plainButton("Run adversary scheduler", () => toggleAuto(), "primary");
  const reset = plainButton("Reset", () => resetSim(true));
  scenario.append(adversary, reset);
  shell.controls.append(lanes, scenario);

  const fairnessChip = el("span", { class: "t58-chip" });
  const status = el("p", { class: "t58-note" });
  shell.footer.append(fairnessChip, status);

  // ---- Springs & render ----------------------------------------------------
  const drive = createSpringDriver(() => paint());

  const paint = (): void => {
    for (const puck of pucks) {
      const x = drive.value(`${puck.w}x`);
      const press = 1 + 0.1 * drive.value(`${puck.w}press`);
      puck.g.setAttribute("transform", `translate(${r2(x)} ${r2(LANE_Y[puck.w])}) scale(${r2(press)})`);
    }
    lockSlider.setAttribute("y", r2(drive.value("lockY") - 5));
    lockSlider.setAttribute("opacity", r2(Math.min(1, Math.max(0, drive.value("lockOn")))));
    const angle = drive.value("ring") * ((2 * Math.PI) / 3) - Math.PI / 2;
    ringMarker.setAttribute("cx", r2(RING_CX + RING_R * Math.cos(angle)));
    ringMarker.setAttribute("cy", r2(RING_CY + RING_R * Math.sin(angle)));
    const verdict = drive.value("stamp");
    if (forcedByGate) applyStamp(shell.stamp, verdict, "PROGRESS", "ok");
    else applyStamp(shell.stamp, verdict, "LASSO LOOP", "bad");
  };

  const lockTarget = (): number => (sim.lock === "free" ? 82 : LANE_Y[sim.lock]);

  const syncView = (): void => {
    for (const w of WORKERS) drive.to(`${w}x`, STATION_X[sim.status[w]]);
    drive.to("lockY", lockTarget());
    drive.to("lockOn", sim.lock === "free" ? 0.25 : 1);
    for (const puck of pucks) {
      const st = sim.status[puck.w];
      puck.body.setAttribute(
        "stroke",
        st === "running" ? "var(--proof-green)" : st === "waiting" ? "var(--warn-amber)" : "var(--ink)",
      );
    }
    waitBadge.textContent = sim.status.alice === "waiting" ? `WAITING ×${aliceWait}` : "";
    ringCount.textContent = String(bobLoops);
    drive.to("ring", ringTurns);
    drive.to("stamp", lassoSeen || forcedByGate ? 1 : 0);
    for (const button of buttons) button.node.disabled = !enabled(sim, button.kind, button.w);
    adversary.textContent = auto === null ? "Run adversary scheduler" : "Stop scheduler";
    fairnessChip.textContent = strong
      ? "Spec: SF_vars(Enter(w)) /\\ WF_vars(Leave(w))"
      : "Spec: WF_vars(Next) only";
    fairnessChip.dataset.tone = strong ? "ok" : "warn";
    status.textContent = forcedByGate
      ? `depth ${depth} · Enter("alice") was enabled ${skippedAliceEnter}× and skipped; strong fairness forced it. NoStarvation holds (checker: exit 0).`
      : lassoSeen
        ? `depth ${depth} · Bob looped ${bobLoops}× while Alice waited. Weak fairness allows this forever: lasso counterexample, NoStarvation violated (checker: exit 13).`
        : `depth ${depth} · alice ${sim.status.alice}, bob ${sim.status.bob}, lock ${sim.lock}`;
    syncActionHighlights(buttons, ctx);
  };

  function fire(kind: Kind, w: Worker): void {
    if (!enabled(sim, kind, w)) return;
    const prev = sim;
    sim = apply(sim, kind, w);
    depth += 1;
    if (sim.status.alice === "waiting") aliceWait += 1;
    else aliceWait = 0;
    if (w === "alice" && kind === "Enter") {
      lassoSeen = false;
    }
    // Bob completing a loop (Leave) while Alice waits: one more turn of the lasso.
    if (w === "bob" && kind === "Leave" && prev.status.alice === "waiting") {
      bobLoops += 1;
      if (bobLoops >= 2 && !strong) lassoSeen = true;
    }
    if (w === "bob" && sim.status.alice === "waiting") {
      const idx = LOOP_STATES.indexOf(sim.status.bob);
      const current = ((ringTurns % 3) + 3) % 3;
      let deltaSteps = idx - current;
      if (deltaSteps <= 0) deltaSteps += 3;
      ringTurns += deltaSteps;
    }
    drive.impulse(`${w}press`, 8);
    syncView();
    const tag = tagOf(kind, w);
    shell.announce(`${tag} fired. alice ${sim.status.alice}, bob ${sim.status.bob}.`);
    ctx.onFireAction(tag);
  }

  /** Adversary: always prefer Bob's moves; Alice only moves when she must (or when SF forces her in). */
  const adversaryStep = (): void => {
    if (sim.status.alice === "idle") {
      fire("Want", "alice");
      return;
    }
    const aliceCanEnter = enabled(sim, "Enter", "alice");
    if (aliceCanEnter && strong && skippedAliceEnter >= 2) {
      forcedByGate = true;
      fire("Enter", "alice");
      stopAuto();
      syncView();
      return;
    }
    const bobMove = KINDS.find((kind) => enabled(sim, kind, "bob"));
    if (bobMove !== undefined) {
      if (aliceCanEnter) skippedAliceEnter += 1;
      fire(bobMove, "bob");
      return;
    }
    const aliceMove = KINDS.find((kind) => enabled(sim, kind, "alice"));
    if (aliceMove !== undefined) fire(aliceMove, "alice");
  };

  function stopAuto(): void {
    if (auto !== null) clearInterval(auto);
    auto = null;
    syncView();
  }

  function toggleAuto(): void {
    if (auto !== null) {
      stopAuto();
      return;
    }
    if (forcedByGate) resetSim(true);
    auto = setInterval(adversaryStep, 520);
    adversaryStep();
    syncView();
  }

  /** Back to Init; `toStudio` also moves the studio there (Reset and replays, not spec swaps). */
  function resetSim(toStudio: boolean): void {
    if (auto !== null) clearInterval(auto);
    auto = null;
    sim = initialState();
    depth = 1;
    clearLoopStory();
    drive.snap("ring", 0);
    syncView();
    if (toStudio) ctx.onFireAction("Init");
  }

  function clearLoopStory(): void {
    aliceWait = 0;
    bobLoops = 0;
    skippedAliceEnter = 0;
    forcedByGate = false;
    lassoSeen = false;
    ringTurns = 0;
  }

  /** Mirror the studio's current graph state (trace stepping, graph clicks, new check results). */
  const followStudio = (): void => {
    const shown = studio.take(ctx);
    if (shown === null) return;
    const next = schedFromValues(shown.values);
    if (next === null) return;
    if (!sameSched(next, sim)) {
      if (auto !== null) clearInterval(auto);
      auto = null;
      clearLoopStory();
      drive.snap("ring", 0);
      if (next.status.alice === "waiting") aliceWait = 1;
      sim = next;
    }
    depth = shown.depth;
    syncView();
  };

  for (const w of WORKERS) drive.snap(`${w}x`, STATION_X.idle);
  drive.snap("lockY", 82);
  drive.snap("lockOn", 0.25);
  syncView();
  followStudio();
  paint();

  return {
    update: (next) => {
      const specChanged = next.spec !== undefined && next.spec !== ctx.spec;
      ctx = mergeCtx(ctx, next);
      if (specChanged) {
        strong = usesStrongFairness(ctx.spec);
        resetSim(false);
      }
      followStudio();
      syncActionHighlights(buttons, ctx);
    },
    destroy: () => {
      if (auto !== null) clearInterval(auto);
      auto = null;
      drive.destroy();
      shell.destroy();
    },
  };
};
