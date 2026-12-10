/**
 * Landing page (`/`, P-02). DS §4.1 + BP §4 HERO SPEC.
 *
 * One private Foldkit `Runtime.makeElement` per mount (started with
 * `Runtime.embed`, torn down in `dispose`). Everything that touches the
 * outside world is a Command closing over this mount's `ctx`:
 *   - RunHeroCheck: `ctx.wasm.check` (the shared worker lease; released in
 *     dispose, never terminated) — the verdict badge and the state graph are
 *     driven ONLY by its result.
 *   - FetchStats: `/stats.json` for the benchmark band (errors are shown;
 *     aborted with the mount).
 *   - SyncSpec: pushes toy/graph state into the `[ TLA+ ⇄ Plain English ]`
 *     spec mounted by the HeroSpec Mount (`mountBilingualSpec`).
 * Springs (`stepSpring` + `TIGER_SPRING`) advance in an
 * `animationFrameEntry` that only runs while something is moving.
 */
import "../../components/BilingualSpec.css";
import "./landing.css";

import * as Effect from "effect/Effect";
import * as Option from "effect/Option";
import * as Queue from "effect/Queue";
import * as Schema from "effect/Schema";
import * as Stream from "effect/Stream";
import { Command, Dom, Mount, Runtime, Subscription, type Update } from "foldkit";
import type { Html, HtmlBuilder } from "foldkit/html";
import { defineMessageUnion } from "foldkit/message";

import { mountBilingualSpec, type BilingualSpecHandle, type BilingualSpecOptions } from "../../components/BilingualSpec.ts";
import stateSpaceMarkUrl from "../../assets/state-space-mark.jpg";
import {
  SITE_TITLES,
  SITE_VERSION,
  setPageTitle,
  type PageContext,
  type PageView,
} from "../../contracts.ts";
import { LEARN_CHAPTERS } from "../learn/chapters/index.ts";
import { isSpringSettled, stepSpring, type SpringValue } from "../learn/engine/spring.ts";
import { BENCH_SOURCE, StatsSchema, rankBench, tigerRowFrom, type BenchRow, type RankedBench, type Stats } from "./bench.ts";
import {
  HERO_ACTIONS,
  HERO_FIXED_SPEC,
  HERO_INVARIANT,
  HERO_SPEC,
  isHeroAction,
  specSource,
  type HeroAction,
} from "./heroSpec.ts";
import { INITIAL_STATE, buyerStage, stateKey, step, violatesNeverOversold, type TicketState } from "./sim.ts";
import { ActionSchema, HeroCheckSchema, TicketStateSchema, summarizeCheck, type HeroCheck } from "./wasmResult.ts";

export { HERO_SPEC, HERO_FIXED_SPEC };

// ============================================================================
// Module-scope formatters (never built inside update/view)
// ============================================================================

const fmtSeconds = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const fmtMegabytes = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const fmtMs = new Intl.NumberFormat("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const fmtInt = new Intl.NumberFormat("en-US");
const fmtSigned = new Intl.NumberFormat("en-US", { signDisplay: "negative" });

// ============================================================================
// Static content
// ============================================================================

const INSTALL_TABS = [
  {
    id: "curl",
    label: "macOS · Linux",
    command: "curl -fsSL https://raw.githubusercontent.com/voiys/tiger-tla/main/install.sh | sh",
  },
  {
    id: "windows",
    label: "Windows",
    command: "irm https://raw.githubusercontent.com/voiys/tiger-tla/main/install.ps1 | iex",
  },
  { id: "nix", label: "Nix", command: "nix run github:voiys/tiger-tla -- -workers auto Spec.tla" },
  { id: "mise", label: "mise", command: "mise use github:voiys/tiger-tla" },
  { id: "actions", label: "Actions", command: `- uses: voiys/tiger-tla@v${SITE_VERSION}` },
  {
    id: "zig",
    label: "Source",
    command: "git clone https://github.com/voiys/tiger-tla.git && cd tiger-tla && zig build -Doptimize=ReleaseSafe",
  },
] as const;
type InstallTabId = (typeof INSTALL_TABS)[number]["id"];
const InstallTabIdSchema = Schema.Literals(["curl", "windows", "nix", "mise", "actions", "zig"]);

const JOURNEYS = [
  {
    href: "/learn",
    title: "Learn TLA+",
    body: "Eight chapters. Each is a small system with a bug in it and a checker that finds it.",
    cta: "Open the course",
  },
  {
    href: "/docs",
    title: "Docs",
    body: "Every flag, exit code and JSON field. Guides for CI, trace validation and the LSP.",
    cta: "Read the docs",
  },
  {
    href: "/playground",
    title: "Playground",
    body: "The checker, compiled to WebAssembly. Write a spec, walk its states, share the link.",
    cta: "Open the playground",
  },
  {
    href: "/skill.md",
    title: "For coding agents",
    body: "Subcommands, exit codes and -json output in one file an agent can read cold.",
    cta: "Read /skill.md",
  },
] as const;

const PILLARS = [
  { title: "One binary, no JVM", body: "Static binary with x86_64 and ARM64 JITs. No ahead-of-time compile step." },
  {
    title: "Takes your TLC setup",
    body: "Same .tla and .cfg. ttla java … tlc2.TLC accepts your existing command line. PlusCal and an LSP 3.17 server are in the same binary.",
  },
  {
    title: "Induction and traces",
    body: "--prove checks that an invariant is inductive. conform replays an NDJSON trace from a running system against the spec.",
  },
  { title: "Scriptable", body: "-json verdicts, a documented exit code for every outcome, and /skill.md for coding agents." },
] as const;

const ACTION_LABEL: Readonly<Record<HeroAction, string>> = {
  AliceChecks: "Alice checks",
  AliceBuys: "Alice buys",
  BobChecks: "Bob checks",
  BobBuys: "Bob buys",
};

/** The interleaving Auto-Break Race tries when no counterexample from tiger-tla is in hand. */
const RACE_SCHEDULE: ReadonlyArray<HeroAction> = ["AliceChecks", "BobChecks", "AliceBuys", "BobBuys"];
const AUTOPLAY_STEP_MS = 700;
const COPIED_RESET_MS = 1600;

// ============================================================================
// Model
// ============================================================================

const SpringSchema = Schema.Struct({ pos: Schema.Number, vel: Schema.Number, target: Schema.Number });

/** What the spec can mark active: a hero action, or `Init` for the start state. */
const SpecActionSchema = Schema.Literals(["Init", "AliceChecks", "AliceBuys", "BobChecks", "BobBuys"]);
type SpecAction = typeof SpecActionSchema.Type;

/** A blocked click flashes the failing guard; the nonce makes every click a fresh flash. */
const FlashSchema = Schema.Struct({ action: ActionSchema, nonce: Schema.Number });

const WasmStateSchema = Schema.Struct({
  status: Schema.Literals(["running", "done", "error"]),
  runId: Schema.Number,
  fixed: Schema.Boolean,
  check: Schema.NullOr(HeroCheckSchema),
  error: Schema.NullOr(Schema.String),
});

const StatsStateSchema = Schema.Struct({
  status: Schema.Literals(["loading", "ok", "error"]),
  stats: Schema.NullOr(StatsSchema),
  error: Schema.NullOr(Schema.String),
});

const Model = Schema.Struct({
  fixed: Schema.Boolean,
  sim: TicketStateSchema,
  lastAction: Schema.NullOr(SpecActionSchema),
  changedVars: Schema.Array(Schema.String),
  flash: Schema.NullOr(FlashSchema),
  notice: Schema.NullOr(Schema.String),
  hoveredAction: Schema.NullOr(Schema.String),
  hoveredNode: Schema.NullOr(Schema.Number),
  reducedMotion: Schema.Boolean,
  springs: Schema.Struct({
    alice: SpringSchema,
    bob: SpringSchema,
    counter: SpringSchema,
    crack: SpringSchema,
  }),
  autoplay: Schema.Struct({
    active: Schema.Boolean,
    index: Schema.Number,
    elapsed: Schema.Number,
    schedule: Schema.Array(ActionSchema),
  }),
  wasm: WasmStateSchema,
  installTab: InstallTabIdSchema,
  copied: Schema.NullOr(InstallTabIdSchema),
  copyError: Schema.NullOr(Schema.String),
  copyNonce: Schema.Number,
  stats: StatsStateSchema,
});
type Model = typeof Model.Type;

// ============================================================================
// Messages
// ============================================================================

const Message = defineMessageUnion({
  ClickedAction: { action: ActionSchema },
  HoveredAction: { action: Schema.NullOr(Schema.String) },
  SelectedSpecAction: { action: Schema.String },
  ClickedReset: {},
  ClickedAutoBreak: {},
  ClickedRunCheck: {},
  ClickedToggleFix: {},
  ClickedGraphNode: { index: Schema.Number },
  HoveredGraphNode: { index: Schema.NullOr(Schema.Number) },
  ClickedTraceStep: { index: Schema.Number },
  Ticked: { deltaMs: Schema.Number },
  ChangedReducedMotion: { reduced: Schema.Boolean },
  GotHeroCheck: { runId: Schema.Number, check: HeroCheckSchema },
  FailedHeroCheck: { runId: Schema.Number, error: Schema.String },
  GotStats: { stats: StatsSchema },
  FailedStats: { error: Schema.String },
  SelectedInstallTab: { tab: InstallTabIdSchema },
  PressedInstallTabKey: { tab: InstallTabIdSchema, key: Schema.String },
  ClickedCopy: { tab: InstallTabIdSchema },
  CopiedInstall: { tab: InstallTabIdSchema, nonce: Schema.Number },
  FailedCopy: { error: Schema.String },
  ExpiredCopied: { nonce: Schema.Number },
  CompletedSetTitle: {},
  CompletedSyncSpec: {},
  CompletedFocus: {},
});
type Message = typeof Message.Type;

type UpdateReturn = Update.Return<Model, Message>;
type SpecEvent = typeof Message.HoveredAction.Type | typeof Message.SelectedSpecAction.Type;

// ============================================================================
// Pure helpers
// ============================================================================

const settle = (target: number): SpringValue => ({ pos: target, vel: 0, target });

const retargetSprings = (model: Model, sim: TicketState): Model["springs"] => {
  const to = (spring: SpringValue, target: number): SpringValue =>
    model.reducedMotion ? settle(target) : { pos: spring.pos, vel: spring.vel, target };
  return {
    alice: to(model.springs.alice, buyerStage(sim.alice)),
    bob: to(model.springs.bob, buyerStage(sim.bob)),
    counter: to(model.springs.counter, Math.max(-1, Math.min(1, sim.tickets))),
    crack: to(model.springs.crack, violatesNeverOversold(sim) ? 1 : 0),
  };
};

const springsMoving = (springs: Model["springs"]): boolean =>
  !isSpringSettled(springs.alice) || !isSpringSettled(springs.bob) || !isSpringSettled(springs.counter) || !isSpringSettled(springs.crack);

const currentCheck = (model: Model): HeroCheck | null =>
  model.wasm.status === "done" && model.wasm.check !== null && model.wasm.check.fixed === model.fixed ? model.wasm.check : null;

const specFor = (fixed: boolean) => (fixed ? HERO_FIXED_SPEC : HERO_SPEC);

const stopAutoplay = (model: Model): Model["autoplay"] => ({ ...model.autoplay, active: false, elapsed: 0 });

const withSim = (model: Model, sim: TicketState, patch: Partial<Model>): Model => ({
  ...model,
  ...patch,
  sim,
  springs: retargetSprings(model, sim),
});

const fire = (model: Model, action: HeroAction, keepAutoplay: boolean): Model => {
  const result = step(model.sim, action, model.fixed);
  const autoplay = keepAutoplay ? model.autoplay : stopAutoplay(model);
  if (!result.enabled) {
    // Keep the last fired step highlighted; only flash the guard that said no.
    return {
      ...model,
      autoplay,
      notice: `${ACTION_LABEL[action]}: blocked, ${result.reason}.`,
      flash: { action, nonce: (model.flash?.nonce ?? 0) + 1 },
    };
  }
  const notice = violatesNeverOversold(result.next)
    ? `${ACTION_LABEL[action]}: tickets = ${fmtSigned.format(result.next.tickets)}. NeverOversold is broken.`
    : null;
  return withSim(model, result.next, {
    autoplay,
    notice,
    lastAction: action,
    changedVars: result.changedVars,
  });
};

const resetSim = (model: Model, notice: string | null): Model =>
  withSim(model, INITIAL_STATE, {
    lastAction: null,
    changedVars: [],
    notice,
    autoplay: stopAutoplay(model),
  });

const raceSchedule = (model: Model): ReadonlyArray<HeroAction> => {
  const check = currentCheck(model);
  if (check !== null && check.trace.length > 1) {
    return check.trace.flatMap((traceStep) => (traceStep.action === null ? [] : [traceStep.action]));
  }
  return RACE_SCHEDULE;
};

/**
 * What the spec panel shows; SyncSpec runs only when this changes. Active
 * (last fired step), highlighted (hover/focus) and changed vars are separate
 * channels, so hovering never hides the last step or its changed variables.
 */
interface SpecView {
  readonly fixed: boolean;
  readonly activeAction: string | null;
  readonly highlightedAction: string | null;
  readonly changedVars: ReadonlyArray<string>;
  readonly violatedName: string | null;
  readonly flash: { readonly action: string; readonly nonce: number } | null;
}

const specViewOf = (model: Model): SpecView => ({
  fixed: model.fixed,
  activeAction: model.lastAction,
  highlightedAction: model.hoveredAction,
  changedVars: model.changedVars,
  violatedName: violatesNeverOversold(model.sim) ? HERO_INVARIANT : null,
  flash: model.flash,
});

const specViewKey = (view: SpecView): string =>
  [
    view.fixed,
    view.activeAction ?? "",
    view.highlightedAction ?? "",
    view.changedVars.join(","),
    view.violatedName ?? "",
    view.flash === null ? "" : `${view.flash.action}#${view.flash.nonce}`,
  ].join("|");

const STATE_VARS = ["tickets", "alice", "bob"] as const;

/** Variables whose value differs between two states, in spec order. */
const diffVars = (before: TicketState, after: TicketState): ReadonlyArray<string> =>
  STATE_VARS.filter((name) => before[name] !== after[name]);

/** The edge that first reaches node `index` (from the previous BFS level), if any. */
const parentEdge = (check: HeroCheck, index: number) =>
  check.edges.find((edge) => edge.to === index && check.nodes[edge.from]?.level === (check.nodes[index]?.level ?? 0) - 1);

/** Step that reaches a graph node; the root (no parent) is the start state, `Init`. */
const graphActionOfNode = (check: HeroCheck, index: number): SpecAction | null => {
  const node = check.nodes[index];
  if (node === undefined) return null;
  return parentEdge(check, index)?.action ?? "Init";
};

const nextTab = (tab: InstallTabId, key: string): InstallTabId | null => {
  const index = INSTALL_TABS.findIndex((entry) => entry.id === tab);
  const count = INSTALL_TABS.length;
  const target =
    key === "ArrowRight"
      ? (index + 1) % count
      : key === "ArrowLeft"
        ? (index - 1 + count) % count
        : key === "Home"
          ? 0
          : key === "End"
            ? count - 1
            : null;
  return target === null ? null : (INSTALL_TABS[target]?.id ?? null);
};

const installCommand = (tab: InstallTabId): string => INSTALL_TABS.find((entry) => entry.id === tab)?.command ?? "";

// ============================================================================
// Program (one per mount: Commands close over this mount's ctx)
// ============================================================================

const makeProgram = (container: HTMLElement, ctx: PageContext, initialReducedMotion: boolean) => {
  /** Live spec handle (set by the HeroSpec Mount) and the latest options for (re)mounts. */
  let specHandle: BilingualSpecHandle | null = null;
  let latestSpecView: SpecView = {
    fixed: false,
    activeAction: null,
    highlightedAction: null,
    changedVars: [],
    violatedName: null,
    flash: null,
  };
  /**
   * BilingualSpec flashes when `flashAction` changes identity, so the object
   * is rebuilt only for a new flash nonce (not on every hover re-sync).
   */
  let flashNonce = -1;
  let flashAction: BilingualSpecOptions["flashAction"] = null;

  const specOptions = (view: SpecView): Partial<BilingualSpecOptions> => {
    if (view.flash !== null && view.flash.nonce !== flashNonce) {
      flashNonce = view.flash.nonce;
      flashAction = { action: view.flash.action };
    }
    return {
      spec: specFor(view.fixed),
      activeAction: view.activeAction,
      highlightedAction: view.highlightedAction,
      changedVars: view.changedVars,
      violatedName: view.violatedName,
      flashAction,
    };
  };

  const SetTitle = Command.define("SetTitle", {
    messages: [Message.CompletedSetTitle],
    execute: Effect.sync(() => {
      setPageTitle(SITE_TITLES.home);
      return Message.CompletedSetTitle();
    }),
  });

  const RunHeroCheck = Command.define("RunHeroCheck", {
    args: { runId: Schema.Number, fixed: Schema.Boolean },
    messages: [Message.GotHeroCheck, Message.FailedHeroCheck],
    execute: ({ runId, fixed }) =>
      Effect.promise(() => {
        const spec = specFor(fixed);
        return ctx.wasm
          .check({ tla: specSource(spec), cfg: spec.cfg, deadlock: spec.checkOptions.deadlock, graph: true })
          .then(
            (result) => {
              const outcome = summarizeCheck(result, fixed);
              return outcome.ok
                ? Message.GotHeroCheck({ runId, check: outcome.check })
                : Message.FailedHeroCheck({ runId, error: outcome.error });
            },
            (error: unknown) =>
              Message.FailedHeroCheck({
                runId,
                error: error instanceof Error ? error.message : String(error),
              }),
          );
      }),
  });

  const FetchStats = Command.define("FetchStats", {
    messages: [Message.GotStats, Message.FailedStats],
    execute: Effect.promise(async (signal) => {
      try {
        const response = await fetch("/stats.json", { headers: { accept: "application/json" }, signal });
        if (!response.ok) return Message.FailedStats({ error: `/stats.json returned HTTP ${response.status}` });
        const stats = await Schema.decodeUnknownPromise(StatsSchema)(await response.json());
        return Message.GotStats({ stats });
      } catch (error) {
        return Message.FailedStats({ error: `/stats.json: ${error instanceof Error ? error.message : String(error)}` });
      }
    }),
  });

  const CopyInstall = Command.define("CopyInstall", {
    args: { tab: InstallTabIdSchema, nonce: Schema.Number },
    messages: [Message.CopiedInstall, Message.FailedCopy],
    execute: ({ tab, nonce }) =>
      Effect.promise(async () => {
        try {
          if (navigator.clipboard === undefined) throw new Error("clipboard API unavailable (needs HTTPS)");
          await navigator.clipboard.writeText(installCommand(tab));
          return Message.CopiedInstall({ tab, nonce });
        } catch (error) {
          return Message.FailedCopy({
            error: `Copy failed: ${error instanceof Error ? error.message : String(error)}. Select the command and copy it by hand.`,
          });
        }
      }),
  });

  const ExpireCopied = Command.define("ExpireCopied", {
    args: { nonce: Schema.Number },
    messages: [Message.ExpiredCopied],
    execute: ({ nonce }) => Effect.sleep(COPIED_RESET_MS).pipe(Effect.as(Message.ExpiredCopied({ nonce }))),
  });

  const SyncSpec = Command.define("SyncSpec", {
    args: {
      fixed: Schema.Boolean,
      activeAction: Schema.NullOr(Schema.String),
      highlightedAction: Schema.NullOr(Schema.String),
      changedVars: Schema.Array(Schema.String),
      violatedName: Schema.NullOr(Schema.String),
      flash: Schema.NullOr(Schema.Struct({ action: Schema.String, nonce: Schema.Number })),
    },
    messages: [Message.CompletedSyncSpec],
    execute: (view) =>
      Effect.sync(() => {
        latestSpecView = view;
        specHandle?.update(specOptions(view));
        return Message.CompletedSyncSpec();
      }),
  });

  const FocusInstallTab = Command.define("FocusInstallTab", {
    args: { tab: InstallTabIdSchema },
    messages: [Message.CompletedFocus],
    execute: ({ tab }) =>
      Dom.focus(`#landing-install-tab-${tab}`).pipe(
        Effect.catch((error) => Effect.sync(() => console.error("[landing] could not focus install tab:", error))),
        Effect.as(Message.CompletedFocus()),
      ),
  });

  /** Mounts the bilingual spec into its host element and streams its hover/select events. */
  const HeroSpec = Mount.defineStream("HeroSpec", {
    messages: [Message.HoveredAction, Message.SelectedSpecAction],
    execute: ({ element }) =>
      Stream.callback<SpecEvent>((queue) =>
        Effect.gen(function* () {
          yield* Effect.acquireRelease(
            Effect.sync(() => {
              if (!(element instanceof HTMLElement)) throw new Error("[landing] HeroSpec host must be an HTMLElement");
              const handle = mountBilingualSpec(element, {
                spec: specFor(latestSpecView.fixed),
                mode: "en",
                ...specOptions(latestSpecView),
                onHoverAction: (action) => Queue.offerUnsafe(queue, Message.HoveredAction({ action })),
                onSelectAction: (action) => Queue.offerUnsafe(queue, Message.SelectedSpecAction({ action })),
              });
              const onLeave = (): void => {
                Queue.offerUnsafe(queue, Message.HoveredAction({ action: null }));
              };
              element.addEventListener("pointerleave", onLeave);
              specHandle = handle;
              return { handle, onLeave };
            }),
            ({ handle, onLeave }) =>
              Effect.sync(() => {
                element.removeEventListener("pointerleave", onLeave);
                handle.destroy();
                if (specHandle === handle) specHandle = null;
              }),
          );
          return yield* Effect.never;
        }),
      ),
  });

  const startCheck = (model: Model, fixed: boolean): UpdateReturn => {
    const runId = model.wasm.runId + 1;
    return {
      model: { ...model, wasm: { ...model.wasm, status: "running", runId, fixed, error: null } },
      commands: [RunHeroCheck({ runId, fixed })],
    };
  };

  const coreUpdate = (model: Model, message: Message): UpdateReturn =>
    Message.match<UpdateReturn>(message, {
      ClickedAction: ({ action }) => ({ model: fire(model, action, false) }),
      HoveredAction: ({ action }) => ({ model: model.hoveredAction === action ? model : { ...model, hoveredAction: action } }),
      SelectedSpecAction: ({ action }) => {
        if (action === "Init") return { model: resetSim(model, "Back to the start state.") };
        return isHeroAction(action) ? { model: fire(model, action, false) } : { model };
      },
      ClickedReset: () => ({ model: resetSim(model, null) }),
      ClickedAutoBreak: () => {
        const schedule = raceSchedule(model);
        const base = resetSim(model, "Replaying the race: Alice and Bob both check before either buys.");
        return { model: { ...base, autoplay: { active: true, index: 0, elapsed: AUTOPLAY_STEP_MS * 0.6, schedule } } };
      },
      ClickedRunCheck: () => startCheck(model, model.fixed),
      ClickedToggleFix: () => {
        const fixed = !model.fixed;
        const base = resetSim(
          { ...model, fixed },
          fixed ? "Guard added: both buy steps now need tickets > 0. Re-checking…" : "Guard removed: back to the buggy spec. Re-checking…",
        );
        return startCheck(base, fixed);
      },
      ClickedGraphNode: ({ index }) => {
        const check = currentCheck(model);
        const node = check?.nodes[index];
        if (check === null || node === undefined) return { model };
        const action = graphActionOfNode(check, index);
        const parent = parentEdge(check, index);
        const from = parent === undefined ? undefined : check.nodes[parent.from];
        return {
          model: withSim(model, node.state, {
            lastAction: action,
            changedVars: from === undefined ? [] : diffVars(from.state, node.state),
            autoplay: stopAutoplay(model),
            notice: `Jumped to state ${index + 1}${action === null || action === "Init" ? ", the start" : `, reached by ${ACTION_LABEL[action]}`}.`,
          }),
        };
      },
      HoveredGraphNode: ({ index }) => {
        const check = currentCheck(model);
        const action = check !== null && index !== null ? graphActionOfNode(check, index) : null;
        return { model: { ...model, hoveredNode: index, hoveredAction: action } };
      },
      ClickedTraceStep: ({ index }) => {
        const check = currentCheck(model);
        const traceStep = check?.trace[index];
        if (check === null || traceStep === undefined) return { model };
        const previous = index > 0 ? check.trace[index - 1] : undefined;
        return {
          model: withSim(model, traceStep.state, {
            lastAction: traceStep.action ?? "Init",
            changedVars: previous === undefined ? [] : diffVars(previous.state, traceStep.state),
            autoplay: stopAutoplay(model),
            notice: violatesNeverOversold(traceStep.state)
              ? `Step ${index}: tickets = ${fmtSigned.format(traceStep.state.tickets)}. This is the state tiger-tla flagged.`
              : null,
          }),
        };
      },
      Ticked: ({ deltaMs }) => {
        const springs = {
          alice: stepSpring(model.springs.alice, deltaMs, model.reducedMotion),
          bob: stepSpring(model.springs.bob, deltaMs, model.reducedMotion),
          counter: stepSpring(model.springs.counter, deltaMs, model.reducedMotion),
          crack: stepSpring(model.springs.crack, deltaMs, model.reducedMotion),
        };
        const moved = { ...model, springs };
        if (!model.autoplay.active) return { model: moved };
        const elapsed = model.autoplay.elapsed + Math.min(Math.max(deltaMs, 0), 100);
        if (elapsed < AUTOPLAY_STEP_MS) return { model: { ...moved, autoplay: { ...model.autoplay, elapsed } } };
        const action = model.autoplay.schedule[model.autoplay.index];
        if (action === undefined) return { model: { ...moved, autoplay: stopAutoplay(model) } };
        const fired = fire(moved, action, true);
        const index = model.autoplay.index + 1;
        const blocked = fired.sim === moved.sim;
        const done = index >= model.autoplay.schedule.length || blocked;
        return {
          model: {
            ...fired,
            autoplay: { ...model.autoplay, index, elapsed: 0, active: !done },
          },
        };
      },
      ChangedReducedMotion: ({ reduced }) => {
        const next = { ...model, reducedMotion: reduced };
        return { model: reduced ? { ...next, springs: retargetSprings(next, next.sim) } : next };
      },
      GotHeroCheck: ({ runId, check }) =>
        runId !== model.wasm.runId
          ? { model }
          : { model: { ...model, wasm: { ...model.wasm, status: "done", check, error: null } } },
      FailedHeroCheck: ({ runId, error }) =>
        runId !== model.wasm.runId ? { model } : { model: { ...model, wasm: { ...model.wasm, status: "error", error } } },
      GotStats: ({ stats }) => ({ model: { ...model, stats: { status: "ok", stats, error: null } } }),
      FailedStats: ({ error }) => ({ model: { ...model, stats: { status: "error", stats: null, error } } }),
      SelectedInstallTab: ({ tab }) => ({ model: { ...model, installTab: tab, copied: null, copyError: null } }),
      PressedInstallTabKey: ({ tab, key }) => {
        const target = nextTab(tab, key);
        return target === null
          ? { model }
          : { model: { ...model, installTab: target, copied: null, copyError: null }, commands: [FocusInstallTab({ tab: target })] };
      },
      ClickedCopy: ({ tab }) => {
        const nonce = model.copyNonce + 1;
        return { model: { ...model, copyNonce: nonce, copyError: null }, commands: [CopyInstall({ tab, nonce })] };
      },
      CopiedInstall: ({ tab, nonce }) =>
        nonce !== model.copyNonce ? { model } : { model: { ...model, copied: tab }, commands: [ExpireCopied({ nonce })] },
      FailedCopy: ({ error }) => ({ model: { ...model, copied: null, copyError: error } }),
      ExpiredCopied: ({ nonce }) => (nonce !== model.copyNonce ? { model } : { model: { ...model, copied: null } }),
      CompletedSetTitle: () => ({ model }),
      CompletedSyncSpec: () => ({ model }),
      CompletedFocus: () => ({ model }),
    });

  /** Every update re-syncs the spec panel when (and only when) what it shows changed. */
  const update = (model: Model, message: Message): UpdateReturn => {
    const result = coreUpdate(model, message);
    const before = specViewOf(model);
    const after = specViewOf(result.model);
    if (specViewKey(before) === specViewKey(after)) return result;
    return { ...result, commands: [...(result.commands ?? []), SyncSpec({ ...after, changedVars: [...after.changedVars] })] };
  };

  const subscriptions = Subscription.make<Model, Message>()(() => ({
    frame: Subscription.animationFrameEntry<Model, Message>({
      isActive: (model) => model.autoplay.active || springsMoving(model.springs),
      toMessage: (deltaMs) => Message.Ticked({ deltaMs }),
    }),
    reducedMotion: Subscription.persistentEntry(
      Dom.streamFromMediaQuery({
        query: "(prefers-reduced-motion: reduce)",
        mapMatches: (reduced) => Message.ChangedReducedMotion({ reduced }),
      }),
    ),
  }));

  const init = (): UpdateReturn => {
    const sim = INITIAL_STATE;
    const model: Model = {
      fixed: false,
      sim,
      lastAction: null,
      changedVars: [],
      flash: null,
      notice: null,
      hoveredAction: null,
      hoveredNode: null,
      reducedMotion: initialReducedMotion,
      springs: {
        alice: settle(buyerStage(sim.alice)),
        bob: settle(buyerStage(sim.bob)),
        counter: settle(sim.tickets),
        crack: settle(0),
      },
      autoplay: { active: false, index: 0, elapsed: 0, schedule: [] },
      wasm: { status: "running", runId: 1, fixed: false, check: null, error: null },
      installTab: "curl",
      copied: null,
      copyError: null,
      copyNonce: 0,
      stats: { status: "loading", stats: null, error: null },
    };
    return { model, commands: [SetTitle(), RunHeroCheck({ runId: 1, fixed: false }), FetchStats()] };
  };

  const view = (model: Model, h: HtmlBuilder<Message>): Html =>
    h.div(
      [h.Class("landing-page")],
      [
        viewHero(model, h),
        h.div(
          [h.Class("landing-root")],
          [
            viewWorkbench(model, h, h.div([h.Class("landing-spec-host"), h.OnMount(HeroSpec())], [])),
            viewBench(model, h),
            viewJourneys(h),
          ],
        ),
      ],
    );

  return Runtime.makeElement({ Model, init, update, view, subscriptions, container });
};

// ============================================================================
// Views
// ============================================================================

type H = HtmlBuilder<Message>;

/**
 * Plain anchors. The router intercepts unmodified left-clicks on same-origin
 * links and leaves Cmd/Ctrl/Shift/Alt-clicks (new tab/window) and non-page
 * files like /skill.md to the browser.
 */
const navLink = (h: H, href: string, className: string, children: ReadonlyArray<Html | string>): Html =>
  h.a([h.Href(href), h.Class(className)], [...children]);

/** Screen 1: the poster. Obsidian matte, a flat paper panel, the uncropped State-Space Mark. */
const viewHero = (model: Model, h: H): Html =>
  h.section(
    [h.Class("landing-hero"), h.AriaLabelledBy("landing-title")],
    [
      h.div(
        [h.Class("landing-hero-paper surface-paper")],
        [
          h.p([h.Class("landing-hero-label")], ["tiger-tla"]),
          h.div(
            [h.Class("landing-hero-body")],
            [
              h.h1([h.Id("landing-title"), h.Class("landing-title")], ["The bug is in the interleaving you didn't test."]),
              h.p(
                [h.Class("landing-lead")],
                [
                  "tiger-tla checks all of them. A TLA+ and PlusCal model checker in one native binary, no JVM. When an invariant breaks, you get the exact steps.",
                ],
              ),
              h.div(
                [h.Class("landing-ctas")],
                [
                  navLink(h, "/learn/01-states", "btn btn-primary", ["Start chapter 1"]),
                  navLink(h, "/playground", "btn btn-ghost", ["Open the playground"]),
                ],
              ),
            ],
          ),
          viewInstall(model, h),
        ],
      ),
      h.div(
        [h.Class("landing-mark-plate")],
        [
          h.img([
            h.Src(stateSpaceMarkUrl),
            h.Alt("The tiger-tla State-Space Mark: a black maze of states torn through by one vermilion path."),
            h.Width("900"),
            h.Height("900"),
            h.Class("landing-mark-img"),
          ]),
        ],
      ),
    ],
  );

const viewInstall = (model: Model, h: H): Html => {
  const active = INSTALL_TABS.find((entry) => entry.id === model.installTab) ?? INSTALL_TABS[0];
  const copied = model.copied === active.id;
  return h.section(
    [h.Class("landing-hero-foot"), h.AriaLabelledBy("landing-install-title")],
    [
      h.h2([h.Id("landing-install-title"), h.Class("sr-only")], ["Install"]),
      h.div(
        [h.Role("tablist"), h.Class("landing-install-tabs"), h.AriaLabel("Install method")],
        INSTALL_TABS.map((entry) => {
          const selected = entry.id === active.id;
          return h.button(
            [
              h.Type("button"),
              h.Id(`landing-install-tab-${entry.id}`),
              h.Role("tab"),
              h.Class("landing-install-tab"),
              h.AriaSelected(selected),
              h.AriaControls("landing-install-panel"),
              h.Attribute("tabindex", selected ? "0" : "-1"),
              h.OnClick(Message.SelectedInstallTab({ tab: entry.id })),
              h.OnKeyDownPreventDefault((key) =>
                nextTab(entry.id, key) === null ? Option.none() : Option.some(Message.PressedInstallTabKey({ tab: entry.id, key })),
              ),
            ],
            [entry.label],
          );
        }),
      ),
      h.div(
        [
          h.Id("landing-install-panel"),
          h.Role("tabpanel"),
          h.Class("landing-install-panel"),
          h.AriaLabelledBy(`landing-install-tab-${active.id}`),
        ],
        [
          h.div(
            [h.Class("landing-install-cmd-box")],
            [
              h.span([h.Class("landing-install-prompt"), h.AriaHidden(true)], ["$"]),
              h.code(
                [h.Class("landing-install-cmd"), h.Attribute("tabindex", "0")],
                // A <wbr> after every "/" lets the wide layout wrap the URL at a
                // path boundary instead of mid-word; copy text is unaffected.
                active.command.split(/(?<=\/)/).flatMap((segment, index) => (index === 0 ? [segment] : [h.wbr([]), segment])),
              ),
            ],
          ),
          h.button(
            [
              h.Type("button"),
              h.Class("btn btn-primary landing-copy"),
              h.AriaLabel(copied ? "Copied" : `Copy the ${active.label} command`),
              h.OnClick(Message.ClickedCopy({ tab: active.id })),
            ],
            [copied ? "Copied" : "Copy"],
          ),
        ],
      ),
      h.p(
        [h.Class("landing-install-status"), h.AriaLive("polite")],
        [model.copyError ?? "", copied ? h.span([h.Class("sr-only")], ["Copied to clipboard."]) : h.empty],
      ),
    ],
  );
};

// ---------------------------------------------------------------------------
// Workbench: toy + graph + spec
// ---------------------------------------------------------------------------

const viewWorkbench = (model: Model, h: H, specHost: Html): Html =>
  h.section(
    [h.Id("live-race"), h.Class("landing-band landing-workbench-band"), h.AriaLabel("The last ticket, checked live")],
    [
      h.header(
        [h.Class("landing-band-head")],
        [
          h.h2([h.Class("landing-h2")], ["Two buyers check the last ticket. Both buy it."]),
          h.p(
            [h.Class("landing-band-lead")],
            ["Fire the four steps in any order. One order ends at tickets = −1. Add one guard and no order does."],
          ),
          h.p([h.Class("landing-spec-hint")], ["Click a step in the spec to fire it."]),
        ],
      ),
      h.div(
        [h.Class("landing-workbench")],
        [
          h.div([h.Class("landing-bench-panel")], [viewToy(model, h), viewGraph(model, h)]),
          specHost,
        ],
      ),
    ],
  );

const verdictBadge = (model: Model, h: H): Html => {
  if (model.wasm.status === "error") return h.span([h.Class("badge badge-violation")], ["Check failed"]);
  const check = currentCheck(model);
  if (check === null) return h.span([h.Class("badge badge-ink lt-checking")], ["Checking…"]);
  if (check.status === "ok") return h.span([h.Class("badge badge-pass")], [`PASS · ${fmtInt.format(check.distinct)} states`]);
  if (check.status === "invariant") {
    return h.span([h.Class("badge badge-violation")], [`VIOLATION: ${check.violatedName ?? "invariant"}`]);
  }
  return h.span([h.Class("badge badge-warn")], [`${check.status.toUpperCase()} · exit ${check.exitCode}`]);
};

const verdictDetail = (model: Model): string => {
  if (model.wasm.status === "error") return model.wasm.error ?? "Unknown error.";
  const check = currentCheck(model);
  if (check === null) return "Exploring every interleaving…";
  return `exit ${check.exitCode} · ${fmtInt.format(check.distinct)} distinct · ${fmtInt.format(check.generated)} generated · depth ${check.depth} · ${fmtMs.format(check.elapsedMs)} ms`;
};

/** Single-weight ticket glyph (currentColor), shown once a buyer is done. */
const ticketIcon = (h: H): Html =>
  h.svg(
    [
      h.Class("lt-chip-ticket"),
      h.ViewBox("0 0 24 24"),
      h.Width("18"),
      h.Height("18"),
      h.Fill("none"),
      h.Stroke("currentColor"),
      h.StrokeWidth("1.75"),
      h.StrokeLinejoin("round"),
      h.StrokeLinecap("round"),
      h.AriaHidden(true),
      h.Attribute("focusable", "false"),
    ],
    [
      h.path([h.D("M4.5 6h15A1.5 1.5 0 0 1 21 7.5V10a2 2 0 0 0 0 4v2.5a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 16.5V14a2 2 0 0 0 0-4V7.5A1.5 1.5 0 0 1 4.5 6Z")], []),
      h.path([h.D("M15 6.75v1.5M15 11.25v1.5M15 15.75v1.5")], []),
    ],
  );

const lane = (model: Model, h: H, who: "alice" | "bob"): Html => {
  const spring = model.springs[who];
  const status = model.sim[who];
  const name = who === "alice" ? "Alice" : "Bob";
  return h.div(
    [h.Class("lt-lane"), h.DataAttribute("who", who), h.DataAttribute("status", status)],
    [
      h.span([h.Class("sr-only")], [`${name}: ${status}`]),
      h.span([h.Class("lt-lane-name"), h.AriaHidden(true)], [name]),
      h.div(
        [h.Class("lt-track"), h.AriaHidden(true)],
        [
          h.span([h.Class("lt-slot")], ["browsing"]),
          h.span([h.Class("lt-slot")], ["buying"]),
          h.span([h.Class("lt-slot")], ["done"]),
          h.span(
            [
              h.Class("lt-chip"),
              h.DataAttribute("status", status),
              h.Style({ transform: `translate3d(${(spring.pos * 100).toFixed(2)}%, 0, 0)` }),
            ],
            [h.span([h.Class("lt-chip-initial")], [name.charAt(0)]), status === "done" ? ticketIcon(h) : h.empty],
          ),
        ],
      ),
    ],
  );
};

const actionButton = (model: Model, h: H, action: HeroAction): Html => {
  const result = step(model.sim, action, model.fixed);
  const hovered = model.hoveredAction === action;
  return h.button(
    [
      h.Type("button"),
      h.Class("btn lt-action"),
      h.DataAttribute("action", action),
      h.DataAttribute("hovered", hovered ? "true" : "false"),
      h.AriaDisabled(!result.enabled),
      h.Title(result.enabled ? `Fire ${action}` : `${action} is blocked: ${result.reason}`),
      h.OnClick(Message.ClickedAction({ action })),
      h.OnMouseEnter(Message.HoveredAction({ action })),
      h.OnMouseLeave(Message.HoveredAction({ action: null })),
      h.OnFocus(Message.HoveredAction({ action })),
      h.OnBlur(Message.HoveredAction({ action: null })),
    ],
    [ACTION_LABEL[action]],
  );
};

const viewToy = (model: Model, h: H): Html => {
  const counterOffset = -(1 - model.springs.counter.pos) * 1.15;
  const crack = Math.max(0, Math.min(1, model.springs.crack.pos));
  const oversold = violatesNeverOversold(model.sim);
  return h.div(
    [h.Class("lt-toy"), h.DataAttribute("oversold", oversold ? "true" : "false")],
    [
      h.div(
        [h.Class("lt-toy-head")],
        [
          h.p(
            [h.Class("lt-counter")],
            [
              h.span([h.Class("sr-only")], [`Tickets left: ${fmtSigned.format(model.sim.tickets)}`]),
              h.span([h.Class("lt-counter-label"), h.AriaHidden(true)], ["Tickets left"]),
              h.span(
                [h.Class("lt-counter-window"), h.AriaHidden(true)],
                [
                  h.span(
                    [h.Class("lt-counter-reel"), h.Style({ transform: `translate3d(0, ${counterOffset.toFixed(3)}em, 0)` })],
                    [h.span([], ["1"]), h.span([], ["0"]), h.span([h.Class("lt-counter-neg")], ["−1"])],
                  ),
                ],
              ),
            ],
          ),
          h.div([h.Class("lt-verdict")], [verdictBadge(model, h)]),
        ],
      ),
      h.p([h.Class("lt-verdict-detail")], [verdictDetail(model)]),
      h.div(
        [h.Class("lt-lanes")],
        [
          lane(model, h, "alice"),
          lane(model, h, "bob"),
          h.div(
            [
              h.Class("lt-stamp"),
              h.AriaHidden(true),
              h.Style({ opacity: crack.toFixed(3), transform: `translate3d(-50%, -50%, 0) rotate(-8deg) scale(${(0.7 + 0.3 * crack).toFixed(3)})` }),
            ],
            ["tickets = −1 · OVERSOLD"],
          ),
        ],
      ),
      h.div([h.Class("lt-actions"), h.Role("group"), h.AriaLabel("Steps")], HERO_ACTIONS.map((action) => actionButton(model, h, action))),
      h.div(
        [h.Class("lt-controls")],
        [
          h.div(
            [h.Class("lt-control-group"), h.Role("group"), h.AriaLabel("Run controls")],
            [
              h.button([h.Type("button"), h.Class("btn btn-ghost"), h.OnClick(Message.ClickedReset())], ["Reset"]),
              h.button(
                [h.Type("button"), h.Class("btn btn-ghost"), h.AriaPressed(model.autoplay.active ? "true" : "false"), h.OnClick(Message.ClickedAutoBreak())],
                [model.autoplay.active ? "Racing…" : "Replay the race"],
              ),
              h.button(
                [h.Type("button"), h.Class("btn btn-ghost"), h.AriaBusy(model.wasm.status === "running"), h.OnClick(Message.ClickedRunCheck())],
                [model.wasm.status === "running" ? "Checking…" : "Check again"],
              ),
            ],
          ),
          h.button(
            [
              h.Type("button"),
              h.Class("btn btn-primary lt-fix"),
              h.AriaPressed(model.fixed ? "true" : "false"),
              h.OnClick(Message.ClickedToggleFix()),
            ],
            [model.fixed ? "Remove the guard" : "Add tickets > 0 guard"],
          ),
        ],
      ),
      h.p([h.Class("lt-notice"), h.AriaLive("polite"), h.Role("status")], [model.notice ?? ""]),
    ],
  );
};

// ---------------------------------------------------------------------------
// State graph + trace strip (from tiger-tla.wasm's CSR graph)
// ---------------------------------------------------------------------------

const GRAPH_COL = 120;
const GRAPH_PAD_X = 34;
const GRAPH_HEIGHT = 190;
const GRAPH_PAD_Y = 28;
/** Invisible hit circle radius (viewBox units). */
const NODE_HIT_R = 24;
/** Touch layouts never scale the SVG below this many CSS px per hit circle. */
const TOUCH_TARGET_PX = 44;

interface Placed {
  readonly x: number;
  readonly y: number;
}

const placeNodes = (check: HeroCheck): ReadonlyArray<Placed> => {
  const byLevel = new Map<number, Array<number>>();
  check.nodes.forEach((node, index) => {
    const bucket = byLevel.get(node.level) ?? [];
    bucket.push(index);
    byLevel.set(node.level, bucket);
  });
  const positions: Array<Placed> = check.nodes.map(() => ({ x: 0, y: 0 }));
  for (const [level, indices] of byLevel) {
    const span = GRAPH_HEIGHT - GRAPH_PAD_Y * 2;
    indices.forEach((nodeIndex, slot) => {
      const y = indices.length === 1 ? GRAPH_HEIGHT / 2 : GRAPH_PAD_Y + (span * slot) / (indices.length - 1);
      positions[nodeIndex] = { x: GRAPH_PAD_X + (level - 1) * GRAPH_COL, y };
    });
  }
  return positions;
};

const describeState = (state: TicketState): string =>
  `alice ${state.alice} · bob ${state.bob} · tickets ${fmtSigned.format(state.tickets)}`;

const viewGraph = (model: Model, h: H): Html => {
  const check = currentCheck(model);
  if (check === null) {
    return h.div(
      [h.Class("lt-graph lt-graph-empty")],
      [
        h.h3([h.Class("lt-subhead")], ["Reachable states"]),
        h.p(
          [h.Class("lt-graph-placeholder")],
          [model.wasm.status === "error" ? `No graph: ${model.wasm.error ?? "check failed"}` : "Exploring the state space…"],
        ),
      ],
    );
  }
  const positions = placeNodes(check);
  const maxLevel = Math.max(1, ...check.nodes.map((node) => node.level));
  const width = GRAPH_PAD_X * 2 + (maxLevel - 1) * GRAPH_COL;
  const touchWidth = Math.ceil((width * TOUCH_TARGET_PX) / (NODE_HIT_R * 2));
  const currentKey = stateKey(model.sim);
  const traceKeys = check.trace.map((traceStep) => traceStep.key);
  const onTrace = (from: number, to: number): boolean => {
    const a = check.nodes[from]?.key;
    const b = check.nodes[to]?.key;
    return traceKeys.some((key, index) => key === a && traceKeys[index + 1] === b);
  };
  const focusNode = model.hoveredNode ?? check.nodes.findIndex((node) => node.key === currentKey);
  const focused = focusNode >= 0 ? check.nodes[focusNode] : undefined;

  const edges = check.edges.map((edge) => {
    const a = positions[edge.from];
    const b = positions[edge.to];
    if (a === undefined || b === undefined) return h.empty;
    const classes = [
      "lt-edge",
      edge.action.startsWith("Alice") ? "lt-edge-alice" : "lt-edge-bob",
      onTrace(edge.from, edge.to) ? "is-trace" : "",
      model.hoveredAction === edge.action ? "is-hovered" : "",
    ].filter((name) => name !== "");
    return h.line(
      [h.Class(classes.join(" ")), h.X1(String(a.x)), h.Y1(String(a.y)), h.X2(String(b.x)), h.Y2(String(b.y))],
      [h.title([], [edge.action])],
    );
  });

  const nodes = check.nodes.map((node, index) => {
    const p = positions[index];
    if (p === undefined) return h.empty;
    const classes = [
      "lt-node",
      node.key === currentKey ? "is-current" : "",
      traceKeys.includes(node.key) ? "is-trace" : "",
      violatesNeverOversold(node.state) ? "is-bad" : "",
      model.hoveredNode === index ? "is-hovered" : "",
    ].filter((name) => name !== "");
    return h.g(
      [
        h.Class(classes.join(" ")),
        h.Transform(`translate(${p.x} ${p.y})`),
        h.Role("button"),
        h.Attribute("tabindex", "0"),
        h.AriaLabel(`State ${index + 1}: ${describeState(node.state)}`),
        h.OnClick(Message.ClickedGraphNode({ index })),
        h.OnKeyDownPreventDefault((key) => (key === "Enter" || key === " " ? Option.some(Message.ClickedGraphNode({ index })) : Option.none())),
        h.OnMouseEnter(Message.HoveredGraphNode({ index })),
        h.OnMouseLeave(Message.HoveredGraphNode({ index: null })),
        h.OnFocus(Message.HoveredGraphNode({ index })),
        h.OnBlur(Message.HoveredGraphNode({ index: null })),
      ],
      [
        h.circle([h.Class("lt-node-hit"), h.R(String(NODE_HIT_R))], []),
        h.circle([h.Class("lt-node-dot"), h.R("15")], []),
        h.text([h.TextAnchor("middle"), h.Y("4.5")], [fmtSigned.format(node.state.tickets)]),
      ],
    );
  });

  return h.div(
    [h.Class("lt-graph")],
    [
      h.div(
        [h.Class("lt-graph-head")],
        [
          h.h3([h.Class("lt-subhead")], ["Reachable states ", h.span([h.Class("lt-subhead-count")], [fmtInt.format(check.nodes.length)])]),
          h.p(
            [h.Class("lt-graph-legend"), h.AriaHidden(true)],
            [
              h.span([h.Class("lt-key lt-key-alice")], ["Alice"]),
              h.span([h.Class("lt-key lt-key-bob")], ["Bob"]),
              h.span([h.Class("lt-key lt-key-trace")], ["counterexample"]),
            ],
          ),
        ],
      ),
      h.div(
        [h.Class("lt-graph-scroll")],
        [
          h.svg(
            [
              h.ViewBox(`0 0 ${width} ${GRAPH_HEIGHT}`),
              h.Class("lt-graph-svg"),
              h.Style({ "--lt-graph-touch-w": `${touchWidth}px` }),
              h.Role("group"),
              h.AriaLabel("State graph. Each circle is a reachable state, labelled with the tickets left."),
            ],
            [h.g([], edges), h.g([], nodes)],
          ),
        ],
      ),
      h.p([h.Class("lt-graph-caption")], [focused === undefined ? "The current state is not in this graph." : describeState(focused.state)]),
      viewTrace(model, h, check),
    ],
  );
};

const viewTrace = (model: Model, h: H, check: HeroCheck): Html => {
  if (check.trace.length === 0) {
    return h.div(
      [h.Class("lt-trace")],
      [
        h.h3([h.Class("lt-subhead")], ["Counterexample"]),
        check.status === "ok"
          ? h.p([h.Class("lt-trace-none")], [`None. ${HERO_INVARIANT} holds in all ${fmtInt.format(check.distinct)} reachable states.`])
          : h.p([h.Class("lt-trace-missing")], [`The check ended with ${check.status} (exit ${check.exitCode}) but returned no trace.`]),
      ],
    );
  }
  const currentKey = stateKey(model.sim);
  return h.div(
    [h.Class("lt-trace")],
    [
      h.h3(
        [h.Class("lt-subhead is-bad")],
        ["Counterexample ", h.span([h.Class("lt-subhead-count")], [`${fmtInt.format(check.trace.length)} states`])],
      ),
      h.ol(
        [h.Class("lt-trace-steps")],
        check.trace.map((traceStep, index) => {
          const action = traceStep.action ?? "Init";
          return h.li(
            [],
            [
              h.button(
                [
                  h.Type("button"),
                  h.Class("lt-trace-step"),
                  h.DataAttribute("current", traceStep.key === currentKey ? "true" : "false"),
                  h.DataAttribute("bad", violatesNeverOversold(traceStep.state) ? "true" : "false"),
                  h.AriaLabel(`Step ${index}: ${action}, ${describeState(traceStep.state)}`),
                  h.OnClick(Message.ClickedTraceStep({ index })),
                  h.OnMouseEnter(Message.HoveredAction({ action })),
                  h.OnMouseLeave(Message.HoveredAction({ action: null })),
                  h.OnFocus(Message.HoveredAction({ action })),
                  h.OnBlur(Message.HoveredAction({ action: null })),
                ],
                [
                  h.span([h.Class("lt-trace-n")], [String(index)]),
                  h.span([h.Class("lt-trace-act")], [action]),
                  h.span([h.Class("lt-trace-t")], [`t=${fmtSigned.format(traceStep.state.tickets)}`]),
                ],
              ),
            ],
          );
        }),
      ),
    ],
  );
};

// ---------------------------------------------------------------------------
// Benchmark band
// ---------------------------------------------------------------------------

const benchRowView = (h: H, row: BenchRow, maxSeconds: number, maxMegabytes: number): Html =>
  h.tr(
    [h.Class(row.isTiger ? "lb-row is-tiger" : "lb-row")],
    [
      h.th(
        [h.Attribute("scope", "row"), h.Class("lb-name")],
        [h.code([], [row.name]), row.note === undefined ? h.empty : h.span([h.Class("lb-note")], [row.note])],
      ),
      h.td(
        [h.Class("lb-cell")],
        [
          h.span([h.Class("lb-value")], [`${fmtSeconds.format(row.seconds)} s`]),
          h.span([h.Class("lb-bar"), h.AriaHidden(true)], [h.span([h.Style({ width: `${((row.seconds / maxSeconds) * 100).toFixed(2)}%` })], [])]),
        ],
      ),
      h.td(
        [h.Class("lb-cell")],
        [
          h.span([h.Class("lb-value")], [`${fmtMegabytes.format(row.megabytes)} MB`]),
          h.span(
            [h.Class("lb-bar lb-bar-ram"), h.AriaHidden(true)],
            [h.span([h.Style({ width: `${((row.megabytes / maxMegabytes) * 100).toFixed(2)}%` })], [])],
          ),
        ],
      ),
    ],
  );

/** One sentence naming where tiger-tla actually ranks first; null when it leads nothing. */
const rankSummary = (ranked: RankedBench): string | null => {
  const firsts = [
    ranked.speedRank === 1 ? "the fastest wall time" : ranked.instantSpeedRank === 1 ? "the fastest wall time without a warm cache" : null,
    ranked.ramRank === 1 ? "the lowest peak RAM" : null,
  ].filter((phrase): phrase is string => phrase !== null);
  return firsts.length === 0 ? null : `Of these ${ranked.rows.length} checkers, tiger-tla has ${firsts.join(" and ")}.`;
};

const viewBenchTable = (h: H, stats: Stats): Html => {
  const tiger = tigerRowFrom(stats);
  if (typeof tiger === "string") return h.p([h.Class("lb-error"), h.Role("alert")], [tiger]);
  const ranked = rankBench(tiger);
  const summary = rankSummary(ranked);
  return h.div(
    [h.Class("lb-results")],
    [
      summary === null ? h.empty : h.p([h.Class("lb-summary")], [summary]),
      h.div(
        [h.Class("lb-table-wrap")],
        [
          h.table(
            [h.Class("lb-table")],
            [
              h.caption([h.Class("sr-only")], [`Wall time and peak RAM. ${BENCH_SOURCE}.`]),
              h.thead(
                [],
                [
                  h.tr(
                    [],
                    [
                      h.th([h.Attribute("scope", "col")], ["Checker"]),
                      h.th([h.Attribute("scope", "col")], ["Wall time"]),
                      h.th([h.Attribute("scope", "col")], ["Peak RAM"]),
                    ],
                  ),
                ],
              ),
              h.tbody([], ranked.rows.map((row) => benchRowView(h, row, ranked.maxSeconds, ranked.maxMegabytes))),
            ],
          ),
        ],
      ),
      h.p(
        [h.Class("lb-source")],
        [
          `${BENCH_SOURCE}. Included in the TLA+ Foundation's `,
          h.a(
            [
              h.Href("https://github.com/tlaplus/model-checker-hardening/blob/main/generic/ttla.toml"),
              h.Target("_blank"),
              h.Rel("noopener noreferrer"),
            ],
            ["FuzzTLA"],
          ),
          " differential fuzzer.",
        ],
      ),
    ],
  );
};

const viewBench = (model: Model, h: H): Html => {
  const stats = model.stats.stats;
  return h.section(
    [h.Class("landing-band lb"), h.AriaLabelledBy("lb-title")],
    [
      h.div(
        [h.Class("lb-sheet surface-figure")],
        [
          h.h2([h.Id("lb-title"), h.Class("landing-h2")], ["A result that doesn't match TLC doesn't count."]),
          model.stats.status === "loading"
            ? h.p([h.Class("lb-loading")], ["Loading benchmark figures…"])
            : model.stats.status === "error" || stats === null
              ? h.p([h.Class("lb-error"), h.Role("alert")], [`Benchmark figures unavailable: ${model.stats.error ?? "no data"}`])
              : h.div(
                  [h.Class("lb-body")],
                  [
                    h.dl(
                      [h.Class("lb-stats")],
                      [
                        h.div([], [h.dt([], ["12 models, wall time"]), h.dd([], [stats.suite2_total])]),
                        h.div([], [h.dt([], ["Peak RAM"]), h.dd([], [stats.peak_ram])]),
                        h.div([], [h.dt([], ["5 small models, wall time"]), h.dd([], [stats.quick_suite])]),
                        h.div([], [h.dt([], ["vs Java TLC (geomean)"]), h.dd([], [stats.speedup_vs_tlc])]),
                      ],
                    ),
                    viewBenchTable(h, stats),
                  ],
                ),
          h.ul(
            [h.Class("lb-pillars")],
            PILLARS.map((pillar) => h.li([], [h.h3([], [pillar.title]), h.p([], [pillar.body])])),
          ),
        ],
      ),
    ],
  );
};

// ---------------------------------------------------------------------------
// Journeys + chapter strip
// ---------------------------------------------------------------------------

const viewJourneys = (h: H): Html =>
  h.section(
    [h.Class("landing-band lj"), h.AriaLabelledBy("lj-title")],
    [
      h.h2([h.Id("lj-title"), h.Class("landing-h2")], ["Start here"]),
      h.ul(
        [h.Class("lj-rows")],
        JOURNEYS.map((journey) =>
          h.li(
            [],
            [
              navLink(h, journey.href, "lj-row", [
                h.span([h.Class("lj-row-title")], [journey.title]),
                h.span([h.Class("lj-body")], [journey.body]),
                h.span([h.Class("lj-cta")], [`${journey.cta} →`]),
              ]),
            ],
          ),
        ),
      ),
      h.nav(
        [h.Class("lj-chapters"), h.AriaLabelledBy("lj-chapters-title")],
        [
          h.h3([h.Id("lj-chapters-title"), h.Class("lt-subhead")], ["Chapters"]),
          h.ol(
            [],
            LEARN_CHAPTERS.map((chapter) =>
              h.li(
                [],
                [
                  navLink(h, `/learn/${chapter.slug}`, "lj-chapter", [
                    h.span([h.Class("lj-chapter-n")], [String(chapter.index).padStart(2, "0")]),
                    h.span([], [chapter.title]),
                  ]),
                ],
              ),
            ),
          ),
        ],
      ),
    ],
  );

// ============================================================================
// PageView
// ============================================================================

export const landingPage: PageView = {
  id: "landing",
  mount: (container, ctx) => {
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const handle = Runtime.embed(makeProgram(container, ctx, reduced));
    return {
      dispose: () => {
        handle.dispose();
        // Release this page's lease on the shared worker. Never terminate it.
        ctx.wasm.dispose();
      },
    };
  },
};
