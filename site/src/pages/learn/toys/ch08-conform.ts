/**
 * Chapter 8 toy — PlusCal atomic steps + NDJSON trace conformance stepper. Owned by P-03b.
 *
 * Panel 1 shows the PlusCal labels of the spec on screen (yield points) and
 * lets you interleave two ATMs against a shared vault meter, using the
 * translated actions (`check(i)`/`deduct(i)` for the starter, `withdraw(i)`
 * for the fix). Panel 2 replays NDJSON logs line by line against the fixed
 * BankATM model with a JavaScript port of conform's matching rule: keep every
 * model state consistent with the log so far; no matching successor means
 * divergence (exit 20). The WASM build exports wasm_check and
 * wasm_pcal_translate only, so this replay is simulated and the UI says so.
 * Every preset's exit code was checked against the native tiger-tla 0.9.0 CLI.
 *
 * DOM is only touched inside mountTraceConformanceToy (never at import time).
 */
import type { BilingualSpec, ToyController, ToyMountContext } from "../../../contracts.ts";
import {
  actionButton,
  applyStamp,
  baseAction,
  createSpringDriver,
  createStudioSync,
  createToyShell,
  el,
  mergeCtx,
  parseTuple,
  plainButton,
  r2,
  svgEl,
  syncActionHighlights,
  unquote,
  type ActionButton,
} from "./ch05to08-kit.ts";

// ============================================================================
// Pure model + conformance engine (no DOM)
// ============================================================================

const AMT = 7;
const PROCS = [1, 2] as const;
type Proc = (typeof PROCS)[number];

interface AtmState {
  readonly balance: number;
  readonly pc: Readonly<Record<Proc, string>>;
}

/** True when the spec uses the single atomic withdraw: label (the fixed spec). */
export const usesAtomicWithdraw = (spec: BilingualSpec): boolean =>
  spec.lines.some((line) => line.tla.trim() === "withdraw:");

const initialAtm = (atomic: boolean): AtmState => ({
  balance: 10,
  pc: atomic ? { 1: "withdraw", 2: "withdraw" } : { 1: "check", 2: "check" },
});

type Step = "check" | "deduct" | "withdraw";

/** Reads `balance` / `pc` from a studio graph state; null when the spec on screen uses other shapes. */
export const atmFromValues = (values: Readonly<Record<string, string>>, atomic: boolean): AtmState | null => {
  const raw = values.balance;
  const balance = raw !== undefined && /^-?\d+$/.test(raw.trim()) ? Number(raw) : Number.NaN;
  const pc = parseTuple(values.pc)?.map(unquote);
  const allowed = atomic ? ["withdraw", "Done"] : ["check", "deduct", "Done"];
  if (!Number.isInteger(balance) || pc === undefined || pc.length !== PROCS.length) return null;
  const [pc1, pc2] = pc;
  if (pc1 === undefined || pc2 === undefined || !allowed.includes(pc1) || !allowed.includes(pc2)) return null;
  return { balance, pc: { 1: pc1, 2: pc2 } };
};

const sameAtm = (a: AtmState, b: AtmState): boolean => a.balance === b.balance && PROCS.every((p) => a.pc[p] === b.pc[p]);

const atmEnabled = (st: AtmState, step: Step, p: Proc): boolean => st.pc[p] === step;

const atmApply = (st: AtmState, step: Step, p: Proc): AtmState => {
  switch (step) {
    case "check":
      return { balance: st.balance, pc: { ...st.pc, [p]: st.balance >= AMT ? "deduct" : "Done" } };
    case "deduct":
      return { balance: st.balance - AMT, pc: { ...st.pc, [p]: "Done" } };
    case "withdraw":
      return st.balance >= AMT
        ? { balance: st.balance - AMT, pc: { ...st.pc, [p]: "Done" } }
        : { balance: st.balance, pc: { ...st.pc, [p]: "Done" } };
  }
};

/** Successors of the translated fixed BankATM Next (withdraw(self) \/ Terminating). */
const conformSuccessors = (st: AtmState): ReadonlyArray<{ readonly action: string; readonly state: AtmState }> => {
  const out: Array<{ action: string; state: AtmState }> = [];
  for (const p of PROCS) if (st.pc[p] === "withdraw") out.push({ action: `withdraw(${p})`, state: atmApply(st, "withdraw", p) });
  if (PROCS.every((p) => st.pc[p] === "Done")) out.push({ action: "Terminating", state: st });
  return out;
};

const SPEC_VARS = ["balance", "amt", "pc"] as const;

type Observation = Readonly<Record<string, unknown>>;

/** JSON <-> model value matching for the three BankATM variables (conform's table, restricted). */
const matches = (st: AtmState, obs: Observation): boolean => {
  if ("balance" in obs && obs.balance !== st.balance) return false;
  if ("pc" in obs) {
    const pc = obs.pc;
    if (typeof pc !== "object" || pc === null || Array.isArray(pc)) return false;
    const entries = pc as Record<string, unknown>;
    const keys = Object.keys(entries).filter((k) => k !== "...");
    if (!("..." in entries) && keys.length !== PROCS.length) return false;
    for (const k of keys) {
      const p = Number(k) as Proc;
      if (p !== 1 && p !== 2) return false;
      if (entries[k] !== st.pc[p]) return false;
    }
  }
  if ("amt" in obs) {
    const amt = obs.amt;
    if (typeof amt !== "object" || amt === null) return false;
    for (const value of Object.values(amt as Record<string, unknown>)) if (value !== AMT) return false;
  }
  return true;
};

export type LineVerdict =
  | { readonly kind: "match"; readonly via: string }
  | { readonly kind: "diverged"; readonly expected: string }
  | { readonly kind: "parse_error"; readonly message: string };

export interface ConformRun {
  readonly verdicts: ReadonlyArray<LineVerdict>;
  /** Final verdict once every line is consumed (or the run stopped early). */
  readonly exitCode: number | null;
  readonly summary: string;
}

const describe = (st: AtmState): string => `balance = ${st.balance}, pc = <<"${st.pc[1]}", "${st.pc[2]}">>`;

/**
 * Replays the first `upTo` lines of an NDJSON trace. Mirrors `ttla conform`
 * (and `--trace`, which adds coverage gates such as --require-all-fields).
 */
export const replayTrace = (lines: ReadonlyArray<string>, upTo: number, requireAllFields: boolean): ConformRun => {
  const verdicts: Array<LineVerdict> = [];
  let candidates: ReadonlyArray<AtmState> = [initialAtm(true)];
  const observed = new Set<string>();
  const n = Math.min(upTo, lines.length);
  for (let i = 0; i < n; i += 1) {
    const raw = lines[i] ?? "";
    let obs: Observation;
    try {
      const parsed: unknown = JSON.parse(raw);
      if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
        verdicts.push({ kind: "parse_error", message: "an observation must be a JSON object" });
        return { verdicts, exitCode: 21, summary: `line ${i + 1}: observation is not a JSON object → exit 21` };
      }
      obs = parsed as Observation;
    } catch {
      verdicts.push({ kind: "parse_error", message: "not valid JSON" });
      return { verdicts, exitCode: 21, summary: `line ${i + 1}: not valid JSON → exit 21 (trace parse error)` };
    }
    for (const key of Object.keys(obs)) observed.add(key);
    if (i === 0) {
      const next = candidates.filter((st) => matches(st, obs));
      if (next.length === 0) {
        const expected = candidates.map(describe).join(" | ");
        verdicts.push({ kind: "diverged", expected });
        return { verdicts, exitCode: 20, summary: `line 1 matches no initial state (${expected}) → exit 20` };
      }
      candidates = next;
      verdicts.push({ kind: "match", via: "Init" });
      continue;
    }
    const steps = candidates.flatMap(conformSuccessors);
    const hits = steps.filter((s) => matches(s.state, obs));
    if (hits.length === 0) {
      const expected = steps.map((s) => `${s.action}: balance = ${s.state.balance}`).join(" | ") || "no step enabled";
      verdicts.push({ kind: "diverged", expected });
      return {
        verdicts,
        exitCode: 20,
        summary: `line ${i + 1}: no spec step matches ${raw.trim()} (spec allows ${expected}) → exit 20 (diverged)`,
      };
    }
    candidates = hits.map((h) => h.state);
    verdicts.push({ kind: "match", via: [...new Set(hits.map((h) => h.action))].join(" | ") });
  }
  if (n < lines.length) return { verdicts, exitCode: null, summary: `${n} of ${lines.length} lines replayed` };
  if (requireAllFields) {
    const missing = SPEC_VARS.filter((v) => !observed.has(v));
    if (missing.length > 0) {
      return {
        verdicts,
        exitCode: 23,
        summary: `every line matched, but --require-all-fields: ${missing.join(", ")} never observed → exit 23 (coverage failed)`,
      };
    }
  }
  return { verdicts, exitCode: 0, summary: `all ${lines.length} lines are a behaviour of BankATM → exit 0` };
};

const L1 = '{"balance": 10, "pc": {"1": "withdraw", "2": "withdraw"}}';
const L2 = '{"balance": 3, "pc": {"1": "Done", "2": "withdraw"}}';

export interface TracePreset {
  readonly id: string;
  readonly label: string;
  readonly command: string;
  readonly requireAllFields: boolean;
  readonly lines: ReadonlyArray<string>;
  /** Exit code the native tiger-tla 0.9.0 CLI returns for this file. */
  readonly expectedExit: number;
}

export const TRACE_PRESETS: ReadonlyArray<TracePreset> = [
  {
    id: "clean",
    label: "Clean log",
    command: "ttla conform BankATM.tla trace.ndjson",
    requireAllFields: false,
    lines: [L1, L2, '{"balance": 3, "pc": {"1": "Done", "2": "Done"}}'],
    expectedExit: 0,
  },
  {
    id: "overdraft",
    label: "Overdraft log (-4)",
    command: "ttla conform BankATM.tla trace.ndjson",
    requireAllFields: false,
    lines: [L1, L2, '{"balance": -4, "pc": {"1": "Done", "2": "Done"}}'],
    expectedExit: 20,
  },
  {
    id: "injected",
    label: 'Inject {"balance": 99}',
    command: "ttla conform BankATM.tla trace.ndjson",
    requireAllFields: false,
    lines: [L1, '{"balance": 99}'],
    expectedExit: 20,
  },
  {
    id: "truncated",
    label: "Truncated line",
    command: "ttla conform BankATM.tla trace.ndjson",
    requireAllFields: false,
    lines: [L1, '{"balance": 3, "pc": '],
    expectedExit: 21,
  },
  {
    id: "coverage",
    label: "Clean log + --require-all-fields",
    command: "ttla --trace trace.ndjson --require-all-fields BankATM.tla",
    requireAllFields: true,
    lines: [L1, L2, '{"balance": 3, "pc": {"1": "Done", "2": "Done"}}'],
    expectedExit: 23,
  },
];

const CI_SNIPPET = [
  "- uses: voiys/tiger-tla@v0.10.0",
  "- run: ttla pcal BankATM.tla",
  "- run: ttla BankATM.tla",
  "- run: ttla conform BankATM.tla trace.ndjson",
  "- run: ttla --prove --por BankATM.tla",
].join("\n");

// ============================================================================
// Runtime toy
// ============================================================================

const METER_ZERO = 150;
const METER_UNIT = 12;

export const mountTraceConformanceToy = (host: HTMLElement, initialCtx: ToyMountContext): ToyController => {
  let ctx = initialCtx;
  let atomic = usesAtomicWithdraw(ctx.spec);
  let atm = initialAtm(atomic);
  /** tiger-tla BFS depth: the initial state is depth 1. */
  let depth = 1;
  const studio = createStudioSync();
  let timers: Array<ReturnType<typeof setTimeout>> = [];
  let preset: TracePreset = TRACE_PRESETS[0] as TracePreset;
  let cursor = 0;

  const shell = createToyShell(host, "BankATM · PlusCal + trace conformance", "PlusCal and NDJSON trace conformance toy");
  const split = el("div", { class: "t58-split" });

  // ---- Panel 1a: PlusCal source with yield points -------------------------
  const plusPanel = el("div", { class: "t58-group" });
  plusPanel.append(el("span", { class: "t58-group-label" }, "PlusCal labels mark atomic steps (highlighted lines = yield points)"));
  const code = el("div", { class: "t58-code", role: "list", "aria-label": "PlusCal algorithm" });
  const actionsNote = el("p", { class: "t58-note" });
  plusPanel.append(code, actionsNote);

  // ---- Panel 1b: two ATMs + vault meter -----------------------------------
  const atmPanel = el("div", { class: "t58-group" });
  atmPanel.append(el("span", { class: "t58-group-label" }, "Shared vault · two ATMs, amt = 7 each"));
  const svg = svgEl("svg", { viewBox: "0 0 300 92", role: "img", "aria-label": "Vault balance meter and two ATM program counters" });
  svg.append(
    svgEl("rect", { x: 20, y: 18, width: 260, height: 20, rx: 3, fill: "var(--bg)", stroke: "var(--rule)" }),
    svgEl("line", { x1: METER_ZERO, y1: 12, x2: METER_ZERO, y2: 44, stroke: "var(--ink)", "stroke-width": 1.5 }),
  );
  const meterFill = svgEl("rect", { x: 0, y: 20, width: METER_UNIT, height: 16, fill: "var(--proof-green)" });
  const meterText = svgEl("text", { x: 150, y: 10, "text-anchor": "middle", "font-family": "var(--font-mono)", "font-size": 10, "font-weight": 700, fill: "var(--ink)" });
  svg.append(meterFill, meterText);
  // One line per ATM: `ATM 1 · pc = "withdraw"` is ~140 units wide at 10px mono, so side by side they would collide.
  const pcTexts = PROCS.map((_p, i) => {
    const t = svgEl("text", { x: 20, y: 64 + i * 18, "font-family": "var(--font-mono)", "font-size": 10, fill: "var(--ink)" });
    svg.append(t);
    return t;
  });
  const invNote = el("p", { class: "t58-note" });
  const atmControls = el("div", { class: "t58-controls" });
  const atmScenario = el("div", { class: "t58-controls" });
  atmPanel.append(svg, invNote, atmControls, atmScenario);
  split.append(plusPanel, atmPanel);

  // ---- Panel 2: NDJSON conformance stepper --------------------------------
  const conformPanel = el("div", { class: "t58-group" });
  conformPanel.append(el("span", { class: "t58-group-label" }, "Trace conformance · replay a production NDJSON log against the fixed BankATM model"));
  const presetRow = el("div", { class: "t58-controls", role: "group", "aria-label": "Trace presets" });
  const presetButtons = TRACE_PRESETS.map((p) => {
    const b = plainButton(p.label, () => {
      preset = p;
      cursor = 0;
      renderConform();
    });
    presetRow.append(b);
    return { p, b };
  });
  const commandLine = el("pre", { class: "t58-code" });
  const log = el("ol", { class: "t58-log", "aria-label": "NDJSON trace lines" });
  const conformControls = el("div", { class: "t58-controls" });
  const stepBtn = plainButton("Step line", () => {
    cursor = Math.min(preset.lines.length, cursor + 1);
    renderConform();
  }, "primary");
  const runBtn = plainButton("Run all", () => {
    cursor = preset.lines.length;
    renderConform();
  });
  const rewindBtn = plainButton("Rewind", () => {
    cursor = 0;
    renderConform();
  });
  conformControls.append(stepBtn, runBtn, rewindBtn);
  const verdictChip = el("span", { class: "t58-chip" });
  const verdictNote = el("p", { class: "t58-note" });
  const simNote = el(
    "p",
    { class: "t58-note" },
    "Simulated replay matching ttla conform exit codes; run the CLI locally for real logs.",
  );
  const ci = el("pre", { class: "t58-code", "aria-label": "GitHub Actions CI steps" });
  ci.textContent = CI_SNIPPET;
  conformPanel.append(presetRow, commandLine, log, conformControls, verdictChip, verdictNote, simNote, ci);

  shell.stage.append(split);
  shell.controls.append(conformPanel);

  // ---- Springs & render ----------------------------------------------------
  const drive = createSpringDriver(() => paint());
  const paint = (): void => {
    const bal = drive.value("bal");
    meterFill.setAttribute("transform", `translate(${METER_ZERO} 0) scale(${r2(bal)} 1)`);
    meterFill.setAttribute("fill", bal < 0 ? "var(--violation-red)" : "var(--proof-green)");
    applyStamp(shell.stamp, drive.value("stamp"), "OVERDRAFT", "bad");
    const gate = drive.value("gate");
    verdictChip.style.transform = `translate3d(0, 0, 0) scale(${r2(1 + 0.08 * gate)})`;
  };

  const getCtx = (): ToyMountContext => ctx;
  let atmButtons: Array<ActionButton & { step: Step; p: Proc }> = [];

  const renderPlusCal = (): void => {
    code.replaceChildren();
    const lines = ctx.spec.lines.filter((l) => l.line >= 4 && l.line <= 14);
    for (const line of lines) {
      const row = el("div", { role: "listitem" }, line.tla === "" ? " " : line.tla);
      const isLabel = /^\s*\w+:/.test(line.tla);
      row.dataset.yield = String(isLabel);
      if (line.actionTag !== undefined) row.dataset.action = line.actionTag;
      code.append(row);
    }
    actionsNote.textContent = atomic
      ? "pcal translates this into one action per process: withdraw(self). No other ATM can run between the check and the deduct."
      : "pcal translates this into two actions per process: check(self) and deduct(self). The other ATM can run in between.";
  };

  const buildAtmButtons = (): void => {
    atmControls.replaceChildren();
    atmButtons = [];
    const steps: ReadonlyArray<Step> = atomic ? ["withdraw"] : ["check", "deduct"];
    for (const p of PROCS) {
      for (const step of steps) {
        const tag = `${step}(${p})`;
        const b = actionButton(tag, `ATM ${p}: ${step}`, getCtx, () => {
          clearTimers();
          fireAtm(step, p);
        });
        b.node.setAttribute("aria-label", tag);
        atmButtons.push({ ...b, step, p });
        atmControls.append(b.node);
      }
    }
  };

  const syncCodeHighlight = (): void => {
    for (const row of Array.from(code.children)) {
      if (!(row instanceof HTMLElement)) continue;
      const tag = row.dataset.action;
      row.dataset.hl = String(tag !== undefined && (baseAction(ctx.highlightedAction) === tag || baseAction(ctx.activeAction) === tag));
    }
  };

  const syncAtm = (): void => {
    drive.to("bal", atm.balance);
    drive.to("stamp", atm.balance < 0 ? 1 : 0);
    meterText.textContent = `balance = ${atm.balance}`;
    PROCS.forEach((p, i) => {
      const t = pcTexts[i];
      if (t !== undefined) t.textContent = `ATM ${p} · pc = "${atm.pc[p]}"`;
    });
    invNote.textContent = atm.balance >= 0
      ? `depth ${depth} · NoOverdraft holds (balance >= 0)`
      : `depth ${depth} · NoOverdraft violated: balance = ${atm.balance} (checker: exit 12)`;
    invNote.style.color = atm.balance >= 0 ? "" : "var(--violation-red)";
    for (const b of atmButtons) b.node.disabled = !atmEnabled(atm, b.step, b.p);
    syncActionHighlights(atmButtons, ctx);
    syncCodeHighlight();
  };

  function fireAtm(step: Step, p: Proc): boolean {
    if (!atmEnabled(atm, step, p)) return false;
    atm = atmApply(atm, step, p);
    depth += 1;
    syncAtm();
    const tag = `${step}(${p})`;
    shell.announce(`${tag} fired. balance ${atm.balance}.`);
    ctx.onFireAction(tag);
    return true;
  }

  const clearTimers = (): void => {
    for (const t of timers) clearTimeout(t);
    timers = [];
  };

  /** Back to Init; `toStudio` also moves the studio there (Reset and replays, not spec swaps). */
  const resetAtm = (toStudio: boolean): void => {
    clearTimers();
    atm = initialAtm(atomic);
    depth = 1;
    syncAtm();
    if (toStudio) ctx.onFireAction("Init");
  };

  /** Mirror the studio's current graph state (trace stepping, graph clicks, new check results). */
  const followStudio = (): void => {
    const shown = studio.take(ctx);
    if (shown === null) return;
    const next = atmFromValues(shown.values, atomic);
    if (next === null) return;
    if (!sameAtm(next, atm)) {
      clearTimers();
      atm = next;
    }
    depth = shown.depth;
    syncAtm();
  };

  const interleave = plainButton("Interleave: both ATMs check first", () => {
    resetAtm(true);
    const script: ReadonlyArray<readonly [Step, Proc]> = atomic
      ? [["withdraw", 1], ["withdraw", 2]]
      : [["check", 1], ["check", 2], ["deduct", 1], ["deduct", 2]];
    script.forEach(([step, p], i) => {
      timers.push(setTimeout(() => {
        if (!fireAtm(step, p)) clearTimers();
      }, 160 + i * 480));
    });
  }, "primary");
  const atmReset = plainButton("Reset ATMs", () => resetAtm(true));
  atmScenario.append(interleave, atmReset);

  const renderConform = (): void => {
    for (const { p, b } of presetButtons) b.setAttribute("aria-pressed", String(p === preset));
    for (const { p, b } of presetButtons) b.dataset.active = String(p === preset);
    commandLine.textContent = `$ ${preset.command}`;
    const run = replayTrace(preset.lines, cursor, preset.requireAllFields);
    log.replaceChildren();
    preset.lines.forEach((line, i) => {
      const verdict = run.verdicts[i];
      const tag = verdict === undefined
        ? i === cursor ? "  NEXT    " : "          "
        : verdict.kind === "match"
          ? "  MATCH   "
          : verdict.kind === "diverged"
            ? "  DIVERGED"
            : "  PARSE   ";
      const item = el("li", {}, `${String(i + 1).padStart(2, "0")}${tag}  ${line}`);
      item.dataset.tone = verdict === undefined ? (i === cursor && run.exitCode === null ? "cur" : "") : verdict.kind === "match" ? "ok" : "bad";
      if (verdict?.kind === "match") item.title = `matched by ${verdict.via}`;
      log.append(item);
    });
    const done = run.exitCode !== null;
    stepBtn.disabled = done;
    runBtn.disabled = done;
    if (done) {
      const code = run.exitCode ?? 0;
      const name = code === 0 ? "OK" : code === 20 ? "DIVERGED" : code === 21 ? "PARSE_ERROR" : code === 23 ? "COVERAGE_FAILED" : "ERROR";
      verdictChip.textContent = `exit ${code} · ${name}`;
      verdictChip.dataset.tone = code === 0 ? "ok" : "bad";
      drive.impulse("gate", 6);
    } else {
      verdictChip.textContent = `replaying · line ${cursor + 1} of ${preset.lines.length}`;
      verdictChip.dataset.tone = "ink";
    }
    verdictNote.textContent = run.summary;
  };

  renderPlusCal();
  buildAtmButtons();
  drive.snap("bal", atm.balance);
  syncAtm();
  renderConform();
  followStudio();
  paint();

  return {
    update: (next) => {
      const specChanged = next.spec !== undefined && next.spec !== ctx.spec;
      ctx = mergeCtx(ctx, next);
      if (specChanged) {
        atomic = usesAtomicWithdraw(ctx.spec);
        renderPlusCal();
        buildAtmButtons();
        resetAtm(false);
      }
      followStudio();
      syncActionHighlights(atmButtons, ctx);
      syncCodeHighlight();
    },
    destroy: () => {
      clearTimers();
      drive.destroy();
      shell.destroy();
    },
  };
};
