/**
 * Chapter 7 toy — Two-Phase Commit cluster (coordinator + 3 RMs + message bag). Owned by P-03b.
 *
 * A local JS replica of TwoPhaseCommit's Next relation. Every button is one
 * action of the spec (CrashAbort is the spec's own fault-injection action, so
 * firing it explores exactly what the checker explores). Envelopes spring
 * from their sender into the grow-only `msgs` bag; receives fly a ghost copy
 * to the receiver. A committed + aborted pair draws a vermilion fracture and
 * a SPLIT BRAIN stamp. The Commit guard (`prepared # {}` vs `prepared = RMs`)
 * is read from line 30 of the spec the studio shows.
 *
 * DOM is only touched inside mountTwoPhaseCommitToy (never at import time).
 */
import type { BilingualSpec, ToyController, ToyMountContext } from "../../../contracts.ts";
import { outgoingEdges, stateValues } from "../engine/spec.ts";
import {
  actionButton,
  applyStamp,
  createSpringDriver,
  createStudioSync,
  createToyShell,
  el,
  mergeCtx,
  parseFunctionValue,
  parseSetValue,
  plainButton,
  r2,
  svgEl,
  syncActionHighlights,
  unquote,
  type ActionButton,
} from "./ch05to08-kit.ts";

type Rm = "rm1" | "rm2" | "rm3";
type RmState = "working" | "prepared" | "committed" | "aborted";
type TmState = "init" | "committed" | "aborted";
type Msg = `prepared:${Rm}` | "commit" | "abort";

const RMS: ReadonlyArray<Rm> = ["rm1", "rm2", "rm3"];
type RmKind = "Prepare" | "CrashAbort" | "ReceivePrepared" | "ReceiveDecision";
const RM_KINDS: ReadonlyArray<RmKind> = ["Prepare", "CrashAbort", "ReceivePrepared", "ReceiveDecision"];
type TmKind = "Commit" | "Abort";

interface TpcState {
  readonly rmState: Readonly<Record<Rm, RmState>>;
  readonly tmState: TmState;
  readonly prepared: ReadonlySet<Rm>;
  /** Insertion-ordered so envelopes keep their bag slot. */
  readonly msgs: ReadonlyArray<Msg>;
}

const initialState = (): TpcState => ({
  rmState: { rm1: "working", rm2: "working", rm3: "working" },
  tmState: "init",
  prepared: new Set(),
  msgs: [],
});

/** True when line 30 waits for every RM (the fixed spec). */
export const commitWaitsForAll = (spec: BilingualSpec): boolean =>
  spec.lines.some((line) => line.actionTag === "Commit" && /prepared\s*=\s*RMs/.test(line.tla));

const has = (st: TpcState, m: Msg): boolean => st.msgs.includes(m);
const addMsg = (msgs: ReadonlyArray<Msg>, m: Msg): ReadonlyArray<Msg> => (msgs.includes(m) ? msgs : [...msgs, m]);

const rmEnabled = (st: TpcState, kind: RmKind, r: Rm): boolean => {
  switch (kind) {
    case "Prepare":
    case "CrashAbort":
      return st.rmState[r] === "working";
    case "ReceivePrepared":
      return st.tmState === "init" && has(st, `prepared:${r}`);
    case "ReceiveDecision":
      return has(st, "commit") || (has(st, "abort") && st.rmState[r] !== "committed");
  }
};

const tmEnabled = (st: TpcState, kind: TmKind, waitAll: boolean): boolean => {
  if (st.tmState !== "init") return false;
  if (kind === "Abort") return true;
  return waitAll ? RMS.every((r) => st.prepared.has(r)) : st.prepared.size > 0;
};

const rmApply = (st: TpcState, kind: RmKind, r: Rm): TpcState => {
  switch (kind) {
    case "Prepare":
      return { ...st, rmState: { ...st.rmState, [r]: "prepared" }, msgs: addMsg(st.msgs, `prepared:${r}`) };
    case "CrashAbort":
      return { ...st, rmState: { ...st.rmState, [r]: "aborted" } };
    case "ReceivePrepared": {
      const prepared = new Set(st.prepared);
      prepared.add(r);
      return { ...st, prepared };
    }
    case "ReceiveDecision": {
      // Either disjunct may fire; prefer the commit branch when both are enabled (the checker explores both).
      const next: RmState = has(st, "commit") ? "committed" : "aborted";
      return { ...st, rmState: { ...st.rmState, [r]: next } };
    }
  }
};

const tmApply = (st: TpcState, kind: TmKind): TpcState =>
  kind === "Commit"
    ? { ...st, tmState: "committed", msgs: addMsg(st.msgs, "commit") }
    : { ...st, tmState: "aborted", msgs: addMsg(st.msgs, "abort") };

const RM_STATES: ReadonlyArray<RmState> = ["working", "prepared", "committed", "aborted"];
const TM_STATES: ReadonlyArray<TmState> = ["init", "committed", "aborted"];
const isRm = (value: string): value is Rm => (RMS as ReadonlyArray<string>).includes(value);

/** One `msgs` record (`[type |-> "prepared", rm |-> "rm1"]`) as a toy message; null when unknown. */
const msgFromRecord = (text: string): Msg | null => {
  const rec = parseFunctionValue(text);
  const type = unquote(rec.type);
  if (type === "commit" || type === "abort") return type;
  const rm = unquote(rec.rm);
  return type === "prepared" && isRm(rm) ? `prepared:${rm}` : null;
};

/**
 * Reads the four variables from a studio graph state; null when the spec on
 * screen uses other shapes. `order` keeps already-visible envelopes in their
 * bag slot and appends new ones (TLA+ prints sets sorted, not in send order).
 */
export const tpcFromValues = (values: Readonly<Record<string, string>>, order: ReadonlyArray<Msg>): TpcState | null => {
  const rmFn = parseFunctionValue(values.rmState);
  const rmState: Partial<Record<Rm, RmState>> = {};
  for (const r of RMS) {
    const st = unquote(rmFn[r]) as RmState;
    if (!RM_STATES.includes(st)) return null;
    rmState[r] = st;
  }
  const tmState = unquote(values.tmState) as TmState;
  if (!TM_STATES.includes(tmState)) return null;
  const preparedRaw = parseSetValue(values.prepared);
  const msgsRaw = parseSetValue(values.msgs);
  if (preparedRaw === null || msgsRaw === null) return null;
  const prepared = new Set<Rm>();
  for (const item of preparedRaw) {
    const r = unquote(item);
    if (!isRm(r)) return null;
    prepared.add(r);
  }
  const seen: Array<Msg> = [];
  for (const item of msgsRaw) {
    const m = msgFromRecord(item);
    if (m === null) return null;
    seen.push(m);
  }
  const msgs = [...order.filter((m) => seen.includes(m)), ...seen.filter((m) => !order.includes(m))];
  return { rmState: rmState as Record<Rm, RmState>, tmState, prepared, msgs };
};

const sameTpc = (a: TpcState, b: TpcState): boolean =>
  a.tmState === b.tmState &&
  RMS.every((r) => a.rmState[r] === b.rmState[r] && a.prepared.has(r) === b.prepared.has(r)) &&
  a.msgs.length === b.msgs.length &&
  a.msgs.every((m) => b.msgs.includes(m));

/** Consistent == \A r1, r2 \in RMs : ~(rmState[r1] = "committed" /\ rmState[r2] = "aborted") */
const splitBrain = (st: TpcState): readonly [Rm, Rm] | null => {
  const c = RMS.find((r) => st.rmState[r] === "committed");
  const a = RMS.find((r) => st.rmState[r] === "aborted");
  return c !== undefined && a !== undefined ? [c, a] : null;
};

// Geometry
const COORD = { x: 170, y: 32 } as const;
const RM_POS: Readonly<Record<Rm, { x: number; y: number }>> = {
  rm1: { x: 58, y: 186 },
  rm2: { x: 170, y: 186 },
  rm3: { x: 282, y: 186 },
};
const BAG_Y = 110;
const slotX = (i: number): number => 46 + i * 82;

const RM_TONE: Readonly<Record<RmState, string>> = {
  working: "var(--ink)",
  prepared: "var(--warn-amber)",
  committed: "var(--proof-green)",
  aborted: "var(--violation-red)",
};

const MSG_LABEL = (m: Msg): string => (m === "commit" ? "COMMIT" : m === "abort" ? "ABORT" : `PREPARED ${m.slice(9)}`);
const MSG_TONE = (m: Msg): string =>
  m === "commit" ? "var(--proof-green)" : m === "abort" ? "var(--violation-red)" : "var(--warn-amber)";

/** The split-brain replay from the prediction checkpoint. */
const SPLIT_BRAIN_SCRIPT: ReadonlyArray<{ readonly rm?: Rm; readonly kind: RmKind | TmKind }> = [
  { rm: "rm1", kind: "Prepare" },
  { rm: "rm1", kind: "ReceivePrepared" },
  { rm: "rm2", kind: "CrashAbort" },
  { kind: "Commit" },
  { rm: "rm1", kind: "ReceiveDecision" },
];

export const mountTwoPhaseCommitToy = (host: HTMLElement, initialCtx: ToyMountContext): ToyController => {
  let ctx = initialCtx;
  let waitAll = commitWaitsForAll(ctx.spec);
  let sim = initialState();
  /** tiger-tla BFS depth: the initial state is depth 1. */
  let depth = 1;
  const studio = createStudioSync();
  let timers: Array<ReturnType<typeof setTimeout>> = [];
  let ghost: { from: { x: number; y: number }; to: { x: number; y: number }; label: string; tone: string } | null = null;
  let blockedNote = "";

  const shell = createToyShell(host, "Two-Phase Commit · coordinator + 3 RMs", "Two-phase commit cluster interactive toy");

  // ---- SVG stage -----------------------------------------------------------
  const svg = svgEl("svg", { viewBox: "0 0 340 222", role: "img", "aria-label": "Coordinator above three resource managers with a message bag between them" });
  const bag = svgEl("rect", { x: 6, y: BAG_Y - 17, width: 328, height: 34, rx: 6, fill: "var(--bg)", stroke: "var(--rule)", "stroke-dasharray": "4 3" });
  const bagLabel = svgEl("text", { x: 10, y: BAG_Y - 21, "font-family": "var(--font-mono)", "font-size": 8, fill: "var(--ink-muted)" });
  bagLabel.textContent = "msgs (grow-only bag: delivery late, reordered, or never)";
  svg.append(bag, bagLabel);

  for (const r of RMS) {
    svg.append(
      svgEl("line", { x1: COORD.x, y1: COORD.y + 24, x2: RM_POS[r].x, y2: RM_POS[r].y - 18, stroke: "var(--rule)", "stroke-width": 1 }),
    );
  }

  const fracture = svgEl("polyline", { fill: "none", stroke: "var(--vermilion)", "stroke-width": 3, "stroke-linejoin": "bevel", opacity: 0 });

  // 156 wide: the longest line, "prepared {rm1, rm2, rm3}" (24 mono chars at 8px), needs about 116.
  const coordBox = svgEl("rect", { x: COORD.x - 78, y: COORD.y - 24, width: 156, height: 48, rx: 6, fill: "var(--bg-elevated)", stroke: "var(--ink)", "stroke-width": 2 });
  const coordName = svgEl("text", { x: COORD.x, y: COORD.y - 10, "text-anchor": "middle", "font-family": "var(--font-mono)", "font-size": 9, "font-weight": 700, fill: "var(--ink)" });
  coordName.textContent = "COORDINATOR";
  const coordTm = svgEl("text", { x: COORD.x, y: COORD.y + 3, "text-anchor": "middle", "font-family": "var(--font-mono)", "font-size": 8, fill: "var(--ink-muted)" });
  const coordPrepared = svgEl("text", { x: COORD.x, y: COORD.y + 15, "text-anchor": "middle", "font-family": "var(--font-mono)", "font-size": 8, fill: "var(--ink-muted)" });
  svg.append(coordBox, coordName, coordTm, coordPrepared);

  const rmNodes = RMS.map((r) => {
    const g = svgEl("g");
    const box = svgEl("rect", { x: -46, y: -18, width: 92, height: 36, rx: 6, fill: "var(--bg-elevated)", stroke: "var(--ink)", "stroke-width": 2 });
    const name = svgEl("text", { y: -4, "text-anchor": "middle", "font-family": "var(--font-mono)", "font-size": 9, "font-weight": 700, fill: "var(--ink)" });
    name.textContent = r.toUpperCase();
    const state = svgEl("text", { y: 10, "text-anchor": "middle", "font-family": "var(--font-mono)", "font-size": 8, fill: "var(--ink-muted)" });
    g.append(box, name, state);
    svg.append(g);
    return { r, g, box, state };
  });
  svg.append(fracture);

  // Envelopes (one per possible message, created lazily).
  const envelopeLayer = svgEl("g");
  svg.append(envelopeLayer);
  const envelopes = new Map<Msg, SVGGElement>();
  const makeEnvelope = (label: string, tone: string): SVGGElement => {
    const g = svgEl("g");
    const rect = svgEl("rect", { x: -36, y: -10, width: 72, height: 20, rx: 3, fill: "var(--bg-elevated)", stroke: tone, "stroke-width": 1.5 });
    const text = svgEl("text", { "text-anchor": "middle", "dominant-baseline": "central", "font-family": "var(--font-mono)", "font-size": 7.5, "font-weight": 700, fill: tone });
    text.textContent = label;
    g.append(rect, text);
    return g;
  };
  const ghostNode = makeEnvelope("", "var(--ink)");
  ghostNode.setAttribute("opacity", "0");
  svg.append(ghostNode);
  shell.stage.prepend(svg);

  // ---- Controls ------------------------------------------------------------
  const getCtx = (): ToyMountContext => ctx;
  const rmButtons: Array<ActionButton & { kind: RmKind; r: Rm }> = [];
  const tmButtons: Array<ActionButton & { kind: TmKind }> = [];

  const coordRow = el("div", { class: "t58-group" });
  coordRow.append(el("span", { class: "t58-group-label" }, "Coordinator decision"));
  const coordControls = el("div", { class: "t58-controls" });
  for (const kind of ["Commit", "Abort"] as const) {
    const button = actionButton(kind, kind, getCtx, () => {
      clearTimers();
      fireTm(kind);
    });
    tmButtons.push({ ...button, kind });
    coordControls.append(button.node);
  }
  coordRow.append(coordControls);

  const rmRows = el("div", { class: "t58-group" });
  for (const r of RMS) {
    const row = el("div", { class: "t58-group" });
    row.append(el("span", { class: "t58-group-label" }, r));
    const controls = el("div", { class: "t58-controls", role: "group", "aria-label": `Resource manager ${r}` });
    for (const kind of RM_KINDS) {
      const tag = `${kind}("${r}")`;
      const button = actionButton(tag, kind, getCtx, () => {
        clearTimers();
        fireRm(kind, r);
      }, kind === "CrashAbort" ? "fault" : undefined);
      button.node.setAttribute("aria-label", tag);
      rmButtons.push({ ...button, kind, r });
      controls.append(button.node);
    }
    row.append(controls);
    rmRows.append(row);
  }

  const scenario = el("div", { class: "t58-controls" });
  const replay = plainButton("Replay split-brain", () => runSplitBrain(), "primary");
  const reset = plainButton("Reset", () => resetSim(true));
  scenario.append(replay, reset);
  shell.controls.append(coordRow, rmRows, scenario);

  const guardChip = el("span", { class: "t58-chip" });
  const status = el("p", { class: "t58-note" });
  shell.footer.append(guardChip, status);

  // ---- Springs & render ----------------------------------------------------
  const drive = createSpringDriver(() => paint());

  const paint = (): void => {
    for (const [m, node] of envelopes) {
      node.setAttribute(
        "transform",
        `translate(${r2(drive.value(`env:${m}:x`))} ${r2(drive.value(`env:${m}:y`))})`,
      );
    }
    for (const node of rmNodes) {
      const p = RM_POS[node.r];
      const press = 1 + 0.07 * drive.value(`press:${node.r}`);
      node.g.setAttribute("transform", `translate(${p.x} ${p.y}) scale(${r2(press)})`);
    }
    const coordPress = 1 + 0.06 * drive.value("press:tm");
    coordBox.setAttribute("transform", `translate(${COORD.x} ${COORD.y}) scale(${r2(coordPress)}) translate(${-COORD.x} ${-COORD.y})`);
    if (ghost !== null) {
      const t = Math.max(0, Math.min(1.05, drive.value("ghost")));
      const x = ghost.from.x + (ghost.to.x - ghost.from.x) * t;
      const y = ghost.from.y + (ghost.to.y - ghost.from.y) * t;
      ghostNode.setAttribute("transform", `translate(${r2(x)} ${r2(y)})`);
      ghostNode.setAttribute("opacity", r2(t >= 0.999 ? 0 : 0.9));
    }
    fracture.setAttribute("opacity", r2(Math.max(0, Math.min(1, drive.value("split")))));
    const split = splitBrain(sim);
    const agreed = RMS.every((r) => sim.rmState[r] === "committed") || RMS.every((r) => sim.rmState[r] === "aborted");
    if (split !== null || drive.value("stampBad") > 0.01) applyStamp(shell.stamp, drive.value("stampBad"), "SPLIT BRAIN", "bad");
    else applyStamp(shell.stamp, agreed ? drive.value("stampOk") : 0, sim.tmState === "committed" ? "ALL COMMITTED" : "ALL ABORTED", "ok");
  };

  const launchEnvelope = (m: Msg, from: { x: number; y: number }): void => {
    if (envelopes.has(m)) return;
    const node = makeEnvelope(MSG_LABEL(m), MSG_TONE(m));
    envelopeLayer.append(node);
    envelopes.set(m, node);
    drive.snap(`env:${m}:x`, from.x);
    drive.snap(`env:${m}:y`, from.y);
    const i = sim.msgs.indexOf(m);
    drive.to(`env:${m}:x`, slotX(i));
    drive.to(`env:${m}:y`, BAG_Y);
  };

  const flyGhost = (m: Msg, to: { x: number; y: number }): void => {
    const i = sim.msgs.indexOf(m);
    ghost = { from: { x: slotX(i), y: BAG_Y }, to, label: MSG_LABEL(m), tone: MSG_TONE(m) };
    const text = ghostNode.querySelector("text");
    const rect = ghostNode.querySelector("rect");
    if (text !== null) {
      text.textContent = ghost.label;
      text.setAttribute("fill", ghost.tone);
    }
    rect?.setAttribute("stroke", ghost.tone);
    drive.snap("ghost", 0);
    drive.to("ghost", 1);
  };

  const syncView = (): void => {
    coordTm.textContent = `tmState ${sim.tmState}`;
    coordPrepared.textContent = `prepared {${[...sim.prepared].sort().join(", ")}}`;
    coordBox.setAttribute("stroke", sim.tmState === "committed" ? "var(--proof-green)" : sim.tmState === "aborted" ? "var(--violation-red)" : "var(--ink)");
    for (const node of rmNodes) {
      const st = sim.rmState[node.r];
      node.state.textContent = st;
      node.box.setAttribute("stroke", RM_TONE[st]);
    }
    const split = splitBrain(sim);
    if (split !== null) {
      const a = RM_POS[split[0]];
      const b = RM_POS[split[1]];
      const pts: Array<string> = [];
      const n = 7;
      for (let i = 0; i <= n; i += 1) {
        const t = i / n;
        const x = a.x + (b.x - a.x) * t;
        const y = a.y + 24 + (i % 2 === 0 ? 0 : 8) - (i === 0 || i === n ? 6 : 0);
        pts.push(`${r2(x)},${r2(y)}`);
      }
      fracture.setAttribute("points", pts.join(" "));
    }
    drive.to("split", split !== null ? 1 : 0);
    drive.to("stampBad", split !== null ? 1 : 0);
    const agreed = RMS.every((r) => sim.rmState[r] === "committed") || RMS.every((r) => sim.rmState[r] === "aborted");
    drive.to("stampOk", agreed ? 1 : 0);
    for (const b of rmButtons) b.node.disabled = !rmEnabled(sim, b.kind, b.r);
    for (const b of tmButtons) b.node.disabled = !tmEnabled(sim, b.kind, waitAll);
    guardChip.textContent = waitAll ? "Commit guard: prepared = RMs" : "Commit guard: prepared # {}  (bug)";
    guardChip.dataset.tone = waitAll ? "ok" : "bad";
    status.textContent = split !== null
      ? `depth ${depth} · ${split[0]} committed while ${split[1]} aborted: Consistent violated (checker: exit 12).`
      : blockedNote !== ""
        ? blockedNote
        : `depth ${depth} · msgs holds ${sim.msgs.length} message${sim.msgs.length === 1 ? "" : "s"}`;
    syncActionHighlights([...rmButtons, ...tmButtons], ctx);
  };

  function fireRm(kind: RmKind, r: Rm): boolean {
    if (!rmEnabled(sim, kind, r)) return false;
    blockedNote = "";
    const before = sim;
    sim = rmApply(sim, kind, r);
    depth += 1;
    drive.impulse(`press:${r}`, 8);
    if (kind === "Prepare") launchEnvelope(`prepared:${r}`, RM_POS[r]);
    if (kind === "ReceivePrepared") {
      drive.impulse("press:tm", 6);
      flyGhost(`prepared:${r}`, COORD);
    }
    if (kind === "ReceiveDecision") flyGhost(has(before, "commit") ? "commit" : "abort", RM_POS[r]);
    syncView();
    const tag = `${kind}("${r}")`;
    shell.announce(`${tag} fired. ${r} is ${sim.rmState[r]}.`);
    if (kind === "ReceiveDecision") sendReceiveDecision();
    else ctx.onFireAction(tag);
    return true;
  }

  function fireTm(kind: TmKind): boolean {
    if (!tmEnabled(sim, kind, waitAll)) {
      if (kind === "Commit" && waitAll) {
        blockedNote = `Commit is blocked: prepared = {${[...sim.prepared].sort().join(", ")}} is not all of RMs, so the coordinator keeps waiting.`;
        syncView();
      }
      return false;
    }
    blockedNote = "";
    sim = tmApply(sim, kind);
    depth += 1;
    drive.impulse("press:tm", 8);
    launchEnvelope(kind === "Commit" ? "commit" : "abort", COORD);
    syncView();
    shell.announce(`${kind} fired. Coordinator is ${sim.tmState}.`);
    ctx.onFireAction(kind);
    return true;
  }

  /**
   * tiger-tla labels every ReceiveDecision(r) edge plain "ReceiveDecision" (no
   * argument), and the studio fires the first enabled one. When that first edge
   * is not the RM that was clicked, jump the studio to the exact successor
   * instead so toy and studio stay on the same state.
   */
  function sendReceiveDecision(): void {
    const edges = outgoingEdges(ctx.wasmResult, ctx.activeStep).filter((edge) => edge.action === "ReceiveDecision");
    const exact = edges.find((edge) => {
      const st = tpcFromValues(stateValues(ctx.wasmResult, edge.to), sim.msgs);
      return st !== null && sameTpc(st, sim);
    });
    if (exact === undefined || exact === edges[0]) ctx.onFireAction("ReceiveDecision");
    else ctx.onSelectStep(exact.to);
  }

  const clearTimers = (): void => {
    for (const t of timers) clearTimeout(t);
    timers = [];
  };

  function runSplitBrain(): void {
    resetSim(true);
    SPLIT_BRAIN_SCRIPT.forEach((step, i) => {
      timers.push(
        setTimeout(() => {
          const ok =
            step.kind === "Commit" || step.kind === "Abort"
              ? fireTm(step.kind)
              : step.rm !== undefined && fireRm(step.kind, step.rm);
          if (!ok) clearTimers();
        }, 180 + i * 560),
      );
    });
  }

  /** Back to Init; `toStudio` also moves the studio there (Reset and replays, not spec swaps). */
  function resetSim(toStudio: boolean): void {
    clearTimers();
    sim = initialState();
    depth = 1;
    blockedNote = "";
    ghost = null;
    ghostNode.setAttribute("opacity", "0");
    for (const node of envelopes.values()) node.remove();
    envelopes.clear();
    syncView();
    if (toStudio) ctx.onFireAction("Init");
  }

  /** Where a message flies in from when it appears without a local send. */
  const senderOf = (m: Msg): { x: number; y: number } => (m.startsWith("prepared:") ? RM_POS[m.slice(9) as Rm] : COORD);

  /** Mirror the studio's current graph state (trace stepping, graph clicks, new check results). */
  const followStudio = (): void => {
    const shown = studio.take(ctx);
    if (shown === null) return;
    const next = tpcFromValues(shown.values, sim.msgs);
    if (next === null) return;
    if (!sameTpc(next, sim)) {
      clearTimers();
      blockedNote = "";
      ghost = null;
      ghostNode.setAttribute("opacity", "0");
      sim = next;
      for (const [m, node] of envelopes) {
        if (sim.msgs.includes(m)) continue;
        node.remove();
        envelopes.delete(m);
      }
      for (const m of sim.msgs) {
        if (!envelopes.has(m)) launchEnvelope(m, senderOf(m));
        else drive.to(`env:${m}:x`, slotX(sim.msgs.indexOf(m)));
      }
    }
    depth = shown.depth;
    syncView();
  };

  syncView();
  followStudio();
  paint();

  return {
    update: (next) => {
      const specChanged = next.spec !== undefined && next.spec !== ctx.spec;
      ctx = mergeCtx(ctx, next);
      if (specChanged) {
        waitAll = commitWaitsForAll(ctx.spec);
        resetSim(false);
      }
      followStudio();
      syncActionHighlights([...rmButtons, ...tmButtons], ctx);
    },
    destroy: () => {
      clearTimers();
      drive.destroy();
      shell.destroy();
    },
  };
};
