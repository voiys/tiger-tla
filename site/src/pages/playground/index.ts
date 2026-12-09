/**
 * /playground, /playground?preset=<id> and /p/:id (P-05).
 *
 * One embedded Foldkit runtime per mount owns all UI state (preset picker,
 * options, narrow-screen Spec / Result pane, verdict + metrics, share dialog,
 * load errors). The
 * third-party widgets (CodeMirror 6 + LSP, CsrGraph / timeline / trace) live
 * in a Studio (./studio.ts) whose hosts are keyed, childless vnodes with
 * Mounts, so Foldkit never diffs inside them and route changes never remount
 * the editor. Route changes arrive through the inbound `route` Port
 * (`updateRoute`); widget events through the inbound `studio` Port.
 *
 * Share flow: POST /api/share -> copy link -> `ctx.navigate("/p/<id>")`; the
 * router pushes the URL and calls `updateRoute`, which recognizes the id it
 * just created and keeps the editors as they are (no refetch), then sets the
 * share title through `setPageTitle` so title + canonical stay in sync.
 */
import "./playground.css";

import * as Effect from "effect/Effect";
import * as Option from "effect/Option";
import * as Schema from "effect/Schema";
import { Command, Dom, Mount, Port, Runtime, Subscription, type Update } from "foldkit";
import type { Html, HtmlBuilder } from "foldkit/html";
import { defineMessageUnion } from "foldkit/message";

import {
  SHARE_LIMITS,
  SITE_TITLES,
  setPageTitle,
  type PageContext,
  type PageView,
  type ShareFlags,
  type SiteRoute,
} from "../../contracts.ts";
import type { PresetCatalog } from "./legacy.ts";
import {
  createShare,
  fetchShare,
  measureShare,
  readEmbeddedShare,
  readHashSource,
  shareOverLimit,
  type ShareFetch,
} from "./source.ts";
import { Studio, type ResultSummary, type StudioEvent } from "./studio.ts";

// ============================================================================
// Formatting (module scope: first Intl use initialises ICU, too slow for update)
// ============================================================================

const COUNT = new Intl.NumberFormat("en-US");
const MS_FINE = new Intl.NumberFormat("en-US", { style: "unit", unit: "millisecond", maximumFractionDigits: 2 });
const MS_COARSE = new Intl.NumberFormat("en-US", { style: "unit", unit: "millisecond", maximumFractionDigits: 1 });
const SECONDS = new Intl.NumberFormat("en-US", { style: "unit", unit: "second", minimumFractionDigits: 2, maximumFractionDigits: 2 });
const KIB = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1 });

const formatMs = (ms: number): string => (ms < 10 ? MS_FINE.format(ms) : ms < 1000 ? MS_COARSE.format(ms) : SECONDS.format(ms / 1000));
const formatCount = (value: number | null): string => (value === null ? "–" : COUNT.format(value));
const formatKib = (bytes: number): string => `${KIB.format(bytes / 1024)} KiB`;
const plural = (n: number, one: string, many: string): string => `${COUNT.format(n)} ${n === 1 ? one : many}`;

// ============================================================================
// Model
// ============================================================================

const FlagsSchema = Schema.Struct({ deadlock: Schema.Boolean, symbolic: Schema.Boolean, symmetry: Schema.Boolean });
const PresetInfo = Schema.Struct({
  id: Schema.String,
  group: Schema.String,
  name: Schema.String,
  note: Schema.String,
  flags: Schema.Struct({ deadlock: Schema.Boolean, symbolic: Schema.Boolean, symmetry: Schema.Boolean }),
});
type PresetInfo = typeof PresetInfo.Type;
const GroupInfo = Schema.Struct({ id: Schema.String, label: Schema.String });

const RouteState = Schema.Union([
  Schema.TaggedStruct("Playground", { presetId: Schema.NullOr(Schema.String) }),
  Schema.TaggedStruct("Shared", { id: Schema.String }),
]);
type RouteState = typeof RouteState.Type;

const SourceState = Schema.Union([
  Schema.TaggedStruct("None", {}),
  Schema.TaggedStruct("Preset", { id: Schema.String, name: Schema.String, note: Schema.String }),
  Schema.TaggedStruct("Share", { id: Schema.String, title: Schema.String }),
  Schema.TaggedStruct("Link", {}),
]);
type SourceState = typeof SourceState.Type;

const LoadState = Schema.Union([
  Schema.TaggedStruct("Idle", {}),
  Schema.TaggedStruct("LoadingShare", { id: Schema.String }),
  Schema.TaggedStruct("MissingShare", { id: Schema.String }),
  Schema.TaggedStruct("ShareFailed", { id: Schema.String, message: Schema.String }),
]);
type LoadState = typeof LoadState.Type;

const Summary = Schema.Struct({
  status: Schema.String,
  exitCode: Schema.Number,
  distinct: Schema.NullOr(Schema.Number),
  generated: Schema.NullOr(Schema.Number),
  depth: Schema.NullOr(Schema.Number),
  elapsedMs: Schema.Number,
  violatedName: Schema.NullOr(Schema.String),
  message: Schema.NullOr(Schema.String),
  errorFile: Schema.NullOr(Schema.Literals(["tla", "cfg"])),
  errorLine: Schema.NullOr(Schema.Number),
  errorCol: Schema.NullOr(Schema.Number),
  traceSteps: Schema.Number,
  traceKind: Schema.NullOr(Schema.String),
  stateCount: Schema.NullOr(Schema.Number),
  symbolicActive: Schema.Boolean,
  symbolicProved: Schema.Boolean,
  symbolicK: Schema.NullOr(Schema.Number),
  symmetryActive: Schema.Boolean,
  symmetryFallback: Schema.NullOr(Schema.String),
  pluscal: Schema.Boolean,
});
type Summary = typeof Summary.Type;

const PaneSchema = Schema.Literals(["spec", "result"]);
type Pane = typeof PaneSchema.Type;

const DiagCount = Schema.Struct({ errors: Schema.Number, warnings: Schema.Number });
const Sizes = Schema.Struct({ specBytes: Schema.Number, cfgBytes: Schema.Number, titleChars: Schema.Number });

const ShareState = Schema.Struct({
  phase: Schema.Literals(["closed", "editing", "posting", "done", "failed"]),
  title: Schema.String,
  error: Schema.String,
  sizes: Sizes,
  url: Schema.String,
  ogUrl: Schema.String,
  copy: Schema.Literals(["idle", "copied", "failed"]),
  /** Example title shown in the empty Title field (the spec's MODULE name). */
  placeholder: Schema.String,
});

const Model = Schema.Struct({
  assets: Schema.Literals(["loading", "ready", "failed"]),
  assetsError: Schema.String,
  presets: Schema.Array(PresetInfo),
  groups: Schema.Array(GroupInfo),
  defaultPresetId: Schema.String,
  route: RouteState,
  source: SourceState,
  load: LoadState,
  /** Bumped per LoadShare; only the latest answer may touch the editors. */
  loadSeq: Schema.Number,
  edited: Schema.Boolean,
  notes: Schema.Array(Schema.String),
  tab: Schema.Literals(["tla", "cfg"]),
  /** Which pane shows under 1024px (both show side by side above it). */
  pane: PaneSchema,
  flags: FlagsSchema,
  checkPhase: Schema.Literals(["idle", "checking", "done", "failed"]),
  checkSeq: Schema.Number,
  checkFailure: Schema.String,
  autoplay: Schema.Boolean,
  result: Schema.NullOr(Summary),
  stale: Schema.Boolean,
  diagTla: DiagCount,
  diagCfg: DiagCount,
  widgetError: Schema.String,
  playing: Schema.Boolean,
  canPlay: Schema.Boolean,
  pickerOpen: Schema.Boolean,
  pickerQuery: Schema.String,
  share: ShareState,
  lastSharedId: Schema.NullOr(Schema.String),
});
type Model = typeof Model.Type;

const StudioEventSchema = Schema.Union([
  Schema.TaggedStruct("Edited", {}),
  Schema.TaggedStruct("Diagnostics", {
    file: Schema.Literals(["tla", "cfg"]),
    errors: Schema.Number,
    warnings: Schema.Number,
  }),
  Schema.TaggedStruct("Playback", { playing: Schema.Boolean, speed: Schema.Number, canPlay: Schema.Boolean }),
  Schema.TaggedStruct("Shortcut", { play: Schema.Boolean }),
  Schema.TaggedStruct("WidgetFailed", { widget: Schema.Literals(["editor", "graph", "lsp"]), message: Schema.String }),
]);

const ports = {
  inbound: { route: Port.inbound(RouteState), studio: Port.inbound(StudioEventSchema) },
  outbound: {},
};

// ============================================================================
// Messages
// ============================================================================

const Message = defineMessageUnion({
  LoadedAssets: { presets: Schema.Array(PresetInfo), groups: Schema.Array(GroupInfo), defaultPresetId: Schema.String },
  FailedAssets: { message: Schema.String },
  ChangedRoute: { route: RouteState },
  GotStudioEvent: { event: StudioEventSchema },
  AppliedDocs: { run: Schema.Boolean },
  ClickedCheck: {},
  ClickedCheckAndPlay: {},
  CompletedCheck: { seq: Schema.Number, summary: Summary },
  FailedCheck: { seq: Schema.Number, message: Schema.String },
  ToggledFlag: { flag: Schema.Literals(["deadlock", "symbolic", "symmetry"]) },
  ClickedTab: { tab: Schema.Literals(["tla", "cfg"]), focus: Schema.Boolean },
  ClickedPane: { pane: PaneSchema },
  ClickedGotoError: {},
  ToggledPicker: {},
  InputPickerQuery: { query: Schema.String },
  ClickedClearSearch: {},
  PickedPreset: { id: Schema.String },
  PressedStep: { delta: Schema.Number },
  PressedEscape: {},
  ClickedShare: {},
  InputShareTitle: { title: Schema.String },
  MeasuredShare: { sizes: Sizes, placeholder: Schema.String },
  SubmittedShare: {},
  CreatedShare: { id: Schema.String, url: Schema.String, ogUrl: Schema.String, title: Schema.String },
  FailedCreateShare: { message: Schema.String },
  ClickedCopyLink: {},
  CopiedLink: { ok: Schema.Boolean },
  ClosedShare: {},
  LoadedShare: {
    seq: Schema.Number,
    id: Schema.String,
    title: Schema.String,
    spec: Schema.String,
    cfg: Schema.String,
    flags: FlagsSchema,
    presetId: Schema.NullOr(Schema.String),
  },
  MissingShare: { seq: Schema.Number, id: Schema.String },
  FailedLoadShare: { seq: Schema.Number, id: Schema.String, message: Schema.String },
  ClickedRetryShare: {},
  Completed: {},
});
type Message = typeof Message.Type;

// ============================================================================
// Helpers
// ============================================================================

const toRouteState = (route: SiteRoute): RouteState =>
  route._tag === "SharedPlayground"
    ? { _tag: "Shared", id: route.id }
    : { _tag: "Playground", presetId: route._tag === "Playground" ? (route.presetId ?? null) : null };

const findPresetInfo = (model: Model, id: string): PresetInfo | undefined => model.presets.find((preset) => preset.id === id);

const titleFor = (model: Model): string => {
  if (model.route._tag === "Shared") {
    return SITE_TITLES.share(model.source._tag === "Share" && model.source.id === model.route.id ? model.source.title : `Shared spec ${model.route.id}`);
  }
  if (model.route.presetId !== null) {
    const preset = findPresetInfo(model, model.route.presetId);
    return preset === undefined ? SITE_TITLES.playground : SITE_TITLES.preset(preset.name);
  }
  return SITE_TITLES.playground;
};

const sourceLabel = (source: SourceState): string => {
  switch (source._tag) {
    case "None":
      return "Untitled spec";
    case "Preset":
      return source.name;
    case "Share":
      return source.title;
    case "Link":
      return "From a shared link";
  }
};

const moduleName = (tla: string): string | null => /-{4,}\s*MODULE\s+([A-Za-z_][A-Za-z0-9_]*)/.exec(tla)?.[1] ?? null;

/** First `max` code points, so a share title never trips the server's char cap. */
const clampChars = (text: string, max: number): string => Array.from(text).slice(0, max).join("");

const moduleTitle = (tla: string): string => clampChars(moduleName(tla) ?? "Untitled spec", SHARE_LIMITS.MAX_TITLE_CHARS);

const isDisposedLease = (error: unknown): boolean =>
  typeof error === "object" && error !== null && (error as { readonly reason?: unknown }).reason === "disposed";

const cleanTitle = (title: string): string =>
  title.replace(/[\p{Cc}\p{Zl}\p{Zp}]+/gu, " ").replace(/\s+/g, " ").trim();

const EMPTY_SIZES = { specBytes: 0, cfgBytes: 0, titleChars: 0 } as const;
const CLOSED_SHARE: Model["share"] = {
  phase: "closed",
  title: "",
  error: "",
  sizes: EMPTY_SIZES,
  url: "",
  ogUrl: "",
  copy: "idle",
  placeholder: "",
};

const neighborPreset = (model: Model, delta: number): PresetInfo | undefined => {
  if (model.presets.length === 0) return undefined;
  const currentId = model.source._tag === "Preset" ? model.source.id : model.defaultPresetId;
  const index = model.presets.findIndex((preset) => preset.id === currentId);
  const base = index < 0 ? 0 : index;
  const next = (base + delta + model.presets.length) % model.presets.length;
  return model.presets[next];
};

const matchesQuery = (preset: PresetInfo, groupLabel: string, query: string): boolean => {
  const needle = query.trim().toLowerCase();
  if (needle === "") return true;
  return [preset.name, preset.id, preset.note, groupLabel].some((text) => text.toLowerCase().includes(needle));
};

const ERROR_STATUSES = new Set(["parse_error", "config_error", "runtime_error"]);

interface Verdict {
  readonly tone: "pass" | "violation" | "warn" | "ink";
  readonly badge: string;
  readonly title: string;
}

const verdictOf = (summary: Summary): Verdict => {
  const name = summary.violatedName;
  switch (summary.status) {
    case "ok":
      return summary.symbolicProved
        ? { tone: "pass", badge: "Proved", title: `Invariants proved inductive${summary.symbolicK === null ? "" : ` (k = ${summary.symbolicK})`}` }
        : { tone: "pass", badge: "Pass", title: "No violations: every reachable state checked" };
    case "invariant":
      return { tone: "violation", badge: "Invariant", title: name === null ? "An invariant is violated" : `Invariant ${name} is violated` };
    case "deadlock":
      return { tone: "violation", badge: "Deadlock", title: "Deadlock: a reachable state has no next step" };
    case "property":
      return { tone: "violation", badge: "Property", title: name === null ? "A temporal property is violated" : `Property ${name} is violated` };
    case "action_property":
      return { tone: "violation", badge: "Action", title: name === null ? "An action property is violated" : `Action property ${name} is violated` };
    case "assumption":
      return { tone: "violation", badge: "Assume", title: name === null ? "An ASSUME is false" : `Assumption ${name} is false` };
    case "assertion":
      return { tone: "violation", badge: "Assert", title: "An Assert failed" };
    case "tautology":
      return { tone: "warn", badge: "Tautology", title: "A property is a tautology (it can never fail)" };
    case "parse_error":
      return { tone: "warn", badge: "Parse", title: "The spec does not parse" };
    case "config_error":
      return { tone: "warn", badge: "Config", title: "The .cfg file has an error" };
    case "runtime_error":
      return { tone: "warn", badge: "Runtime", title: "Evaluation failed at runtime" };
    default:
      return { tone: "warn", badge: summary.status, title: `Checker finished with status ${summary.status}` };
  }
};

// ============================================================================
// Program
// ============================================================================

const makeProgram = (container: HTMLElement, ctx: PageContext, studio: Studio) => {
  // --- Commands --------------------------------------------------------------

  const BootAssets = Command.define("BootAssets", {
    messages: [Message.LoadedAssets, Message.FailedAssets],
    execute: Effect.tryPromise({ try: () => studio.boot(), catch: (error) => error }).pipe(
      Effect.map((catalog: PresetCatalog) =>
        Message.LoadedAssets({
          presets: catalog.presets.map(({ id, group, name, note, deadlock, symbolic, symmetry }) => ({
            id,
            group,
            name,
            note,
            flags: { deadlock, symbolic, symmetry },
          })),
          groups: catalog.groups.map(({ id, label }) => ({ id, label })),
          defaultPresetId: catalog.defaultPresetId,
        }),
      ),
      Effect.catch((error) => {
        console.error("[tiger-tla] playground assets failed:", error);
        return Effect.succeed(Message.FailedAssets({ message: error instanceof Error ? error.message : String(error) }));
      }),
    ),
  });

  /** Puts a preset into the editors; `run` checks it right after. */
  const ApplyPreset = Command.define("ApplyPreset", {
    args: { id: Schema.String, run: Schema.Boolean },
    messages: [Message.AppliedDocs],
    execute: ({ id, run }) =>
      Effect.tryPromise({ try: () => studio.boot(), catch: (error) => error }).pipe(
        Effect.map((catalog) => {
          const preset = catalog.presets.find((entry) => entry.id === id);
          if (preset === undefined) throw new Error(`playground: no preset ${id}`);
          studio.setDocs(preset.tla, preset.cfg);
          return Message.AppliedDocs({ run });
        }),
        Effect.orDie,
      ),
  });

  /** Puts docs the update already accepted (legacy link, loaded share) into the editors, then checks. */
  const ApplyDocs = Command.define("ApplyDocs", {
    args: { tla: Schema.String, cfg: Schema.String },
    messages: [Message.AppliedDocs],
    execute: ({ tla, cfg }) =>
      Effect.sync(() => {
        studio.setDocs(tla, cfg);
        return Message.AppliedDocs({ run: true });
      }),
  });

  const RunCheck = Command.define("RunCheck", {
    args: { seq: Schema.Number, flags: FlagsSchema, presetId: Schema.NullOr(Schema.String), title: Schema.String },
    messages: [Message.CompletedCheck, Message.FailedCheck],
    execute: ({ seq, flags, presetId, title }) => {
      // The check owns this snapshot: the next keystroke reports Edited again (stale).
      studio.markClean();
      const docs = studio.getDocs();
      latestCheckSeq = seq;
      return Effect.tryPromise({
        try: () =>
          ctx.wasm.check({
            tla: docs.tla,
            cfg: docs.cfg,
            deadlock: flags.deadlock,
            symbolic: flags.symbolic,
            symmetry: flags.symmetry,
            graph: true,
          }),
        catch: (error) => error,
      }).pipe(
        Effect.map((result) => {
          if (seq !== latestCheckSeq) return Message.FailedCheck({ seq, message: "superseded" });
          const summary: ResultSummary = studio.showResult(result, { presetId, title, tla: docs.tla, cfg: docs.cfg });
          return Message.CompletedCheck({ seq, summary });
        }),
        Effect.catch((error) => {
          const message = error instanceof Error ? error.message : String(error);
          // A disposed lease means the page is gone: nothing to report or clear.
          if (seq === latestCheckSeq && !isDisposedLease(error)) {
            console.error("[tiger-tla] playground check failed:", error);
            studio.clearResult();
          }
          return Effect.succeed(Message.FailedCheck({ seq, message }));
        }),
      );
    },
  });
  let latestCheckSeq = 0;

  /**
   * Fetches a share but never touches the editors: `LoadedShare` carries the
   * docs and the update applies them only if `seq` and the route still match.
   */
  const LoadShare = Command.define("LoadShare", {
    args: { id: Schema.String, seq: Schema.Number },
    messages: [Message.LoadedShare, Message.MissingShare, Message.FailedLoadShare],
    execute: ({ id, seq }) =>
      Effect.tryPromise({
        try: async (): Promise<ShareFetch> => {
          const embedded = readEmbeddedShare(document, id);
          if (embedded !== null) return { _tag: "Found", record: embedded };
          return fetchShare(id);
        },
        catch: (error) => error,
      }).pipe(
        Effect.flatMap((outcome) =>
          Effect.tryPromise({ try: () => studio.boot(), catch: (error) => error }).pipe(Effect.as(outcome)),
        ),
        Effect.map((outcome) => {
          switch (outcome._tag) {
            case "Missing":
              return Message.MissingShare({ seq, id });
            case "Failed":
              return Message.FailedLoadShare({ seq, id, message: outcome.message });
            case "Found": {
              const { record } = outcome;
              return Message.LoadedShare({
                seq,
                id: record.id,
                title: record.title,
                spec: record.spec,
                cfg: record.cfg,
                flags: record.flags,
                presetId: record.presetId ?? null,
              });
            }
          }
        }),
        Effect.catch((error) => {
          console.error(`[tiger-tla] loading share ${id} failed:`, error);
          return Effect.succeed(Message.FailedLoadShare({ seq, id, message: error instanceof Error ? error.message : String(error) }));
        }),
      ),
  });

  const MeasureShare = Command.define("MeasureShare", {
    args: { title: Schema.String },
    messages: [Message.MeasuredShare],
    execute: ({ title }) =>
      Effect.sync(() => {
        const docs = studio.getDocs();
        return Message.MeasuredShare({
          sizes: measureShare(docs.tla, docs.cfg, cleanTitle(title)),
          placeholder: moduleName(docs.tla) ?? "Two-phase commit",
        });
      }),
  });

  const PostShare = Command.define("PostShare", {
    args: { title: Schema.String, flags: FlagsSchema, presetId: Schema.NullOr(Schema.String) },
    messages: [Message.CreatedShare, Message.FailedCreateShare],
    execute: ({ title, flags, presetId }) => {
      // The share owns this snapshot: the next keystroke marks the page edited again.
      studio.markClean();
      const docs = studio.getDocs();
      const cleaned = cleanTitle(title);
      const finalTitle = cleaned === "" ? moduleTitle(docs.tla) : cleaned;
      const tooBig = shareOverLimit(measureShare(docs.tla, docs.cfg, finalTitle));
      if (tooBig !== null) return Effect.succeed(Message.FailedCreateShare({ message: tooBig }));
      if (docs.tla.trim() === "") return Effect.succeed(Message.FailedCreateShare({ message: "The spec is empty." }));
      const shareFlags: ShareFlags = flags;
      return Effect.promise(() =>
        createShare({
          title: finalTitle,
          spec: docs.tla,
          cfg: docs.cfg,
          flags: shareFlags,
          ...(presetId === null ? {} : { presetId }),
        }),
      ).pipe(
        Effect.map((outcome) =>
          outcome._tag === "Created"
            ? Message.CreatedShare({
                id: outcome.response.id,
                url: outcome.response.url,
                ogUrl: outcome.response.ogUrl,
                title: finalTitle,
              })
            : Message.FailedCreateShare({ message: outcome.message }),
        ),
      );
    },
  });

  const CopyText = Command.define("CopyText", {
    args: { text: Schema.String },
    messages: [Message.CopiedLink],
    execute: ({ text }) =>
      Effect.tryPromise({ try: () => navigator.clipboard.writeText(text), catch: (error) => error }).pipe(
        Effect.as(Message.CopiedLink({ ok: true })),
        Effect.catch((error) => {
          console.error("[tiger-tla] clipboard write failed:", error);
          return Effect.succeed(Message.CopiedLink({ ok: false }));
        }),
      ),
  });

  const Navigate = Command.define("Navigate", {
    args: { href: Schema.String },
    messages: [Message.Completed],
    execute: ({ href }) =>
      Effect.sync(() => {
        ctx.navigate(href);
        return Message.Completed();
      }),
  });

  const SetTitle = Command.define("SetTitle", {
    args: { title: Schema.String },
    messages: [Message.Completed],
    execute: ({ title }) =>
      Effect.sync(() => {
        setPageTitle(title);
        return Message.Completed();
      }),
  });

  const SetPlaying = Command.define("SetPlaying", {
    args: { on: Schema.Boolean },
    messages: [Message.Completed],
    execute: ({ on }) =>
      Effect.sync(() => {
        studio.setPlaying(on);
        return Message.Completed();
      }),
  });

  const GotoLine = Command.define("GotoLine", {
    args: { file: Schema.Literals(["tla", "cfg"]), line: Schema.Number, col: Schema.NullOr(Schema.Number) },
    messages: [Message.Completed],
    execute: ({ file, line, col }) =>
      Effect.sync(() => {
        studio.gotoLine(file, line, col);
        return Message.Completed();
      }),
  });

  /** Focuses an element by id on the next frame (after the view that reveals it has painted). */
  const FocusElement = Command.define("FocusElement", {
    args: { id: Schema.String },
    messages: [Message.Completed],
    execute: ({ id }) =>
      Effect.sync(() => {
        requestAnimationFrame(() => {
          const element = container.ownerDocument.getElementById(id);
          if (element instanceof HTMLElement) element.focus();
        });
        return Message.Completed();
      }),
  });

  // --- Update ----------------------------------------------------------------

  type UpdateReturn = Update.Return<Model, Message>;

  const startCheck = (model: Model, autoplay: boolean, notes: ReadonlyArray<string> = []): UpdateReturn => {
    if (model.assets !== "ready") return { model };
    const seq = model.checkSeq + 1;
    const presetId = model.source._tag === "Preset" && !model.edited ? model.source.id : null;
    return {
      model: {
        ...model,
        checkSeq: seq,
        // Narrow screens show one pane: a check always lands on its verdict and graph.
        pane: "result",
        checkPhase: "checking",
        checkFailure: "",
        autoplay,
        stale: false,
        notes: [...notes],
      },
      commands: [RunCheck({ seq, flags: model.flags, presetId, title: sourceLabel(model.source) })],
    };
  };

  /** Loads a preset by id (the route already says so); unknown ids fall back to the default with a note. */
  const loadPreset = (model: Model, id: string, notes: ReadonlyArray<string> = []): UpdateReturn => {
    const preset = findPresetInfo(model, id);
    const fallback = findPresetInfo(model, model.defaultPresetId);
    const target = preset ?? fallback;
    if (target === undefined) return { model };
    const extraNotes =
      preset === undefined ? [`This link asks for an example called “${id}”, which does not exist. Showing ${target.name} instead.`] : [];
    const next: Model = {
      ...model,
      source: { _tag: "Preset", id: target.id, name: target.name, note: target.note },
      load: { _tag: "Idle" },
      lastSharedId: null,
      edited: false,
      flags: target.flags,
      notes: [...notes, ...extraNotes],
      pickerOpen: false,
    };
    return { model: next, commands: [ApplyPreset({ id: target.id, run: true }), SetTitle({ title: titleFor(next) })] };
  };

  /** Resolve what to show for a route once the assets are in. */
  const enterRoute = (model: Model, route: RouteState, isBoot: boolean): UpdateReturn => {
    // `lastSharedId` is good for exactly the next route change: consume it here.
    const withRoute: Model = { ...model, route, lastSharedId: null };
    if (route._tag === "Shared") {
      if (model.lastSharedId === route.id) {
        // We just created this share and navigated here: keep the editors as they are.
        const next = ownShare(withRoute, route.id, model.share.title);
        return { model: next, commands: [SetTitle({ title: titleFor(next) })] };
      }
      if (model.source._tag === "Share" && model.source.id === route.id && model.load._tag === "Idle") {
        return { model: withRoute, commands: [SetTitle({ title: titleFor(withRoute) })] };
      }
      return requestShare(withRoute, route.id);
    }
    if (route.presetId !== null) {
      if (!isBoot && model.source._tag === "Preset" && model.source.id === route.presetId && !model.edited) {
        return { model: withRoute, commands: [SetTitle({ title: titleFor(withRoute) })] };
      }
      return loadPreset(withRoute, route.presetId);
    }
    if (!isBoot && model.source._tag !== "None") {
      // Plain /playground after client navigation: keep whatever is in the editors.
      const next: Model = { ...withRoute, load: { _tag: "Idle" } };
      return { model: next, commands: [SetTitle({ title: titleFor(next) })] };
    }
    if (!isBoot) {
      // Nothing was ever loaded (e.g. "Open the playground" from a missing share).
      return loadPreset(withRoute, model.defaultPresetId);
    }
    const hash = readHashSource(window.location.hash);
    switch (hash._tag) {
      case "Preset":
        return loadPreset(withRoute, hash.id);
      case "Spec":
        return {
          model: { ...withRoute, source: { _tag: "Link" }, flags: hash.spec.flags, edited: false, notes: [] },
          commands: [ApplyDocs({ tla: hash.spec.tla, cfg: hash.spec.cfg }), SetTitle({ title: titleFor(withRoute) })],
        };
      case "BadSpec":
        return loadPreset(withRoute, model.defaultPresetId, [`This shared link could not be read (${hash.reason}). Showing the default example instead.`]);
      case "None":
        return loadPreset(withRoute, model.defaultPresetId);
    }
  };

  /** The editors hold share `id` (we just created it): adopt it as the source without refetching. */
  const ownShare = (model: Model, id: string, shareTitle: string): Model => ({
    ...model,
    source: { _tag: "Share", id, title: shareTitle === "" ? sourceLabel(model.source) : shareTitle },
    edited: false,
    load: { _tag: "Idle" },
    lastSharedId: null,
  });

  const requestShare = (model: Model, id: string): UpdateReturn => {
    const seq = model.loadSeq + 1;
    const next: Model = { ...model, loadSeq: seq, load: { _tag: "LoadingShare", id }, notes: [] };
    return { model: next, commands: [LoadShare({ id, seq }), SetTitle({ title: titleFor(next) })] };
  };

  const onStudioEvent = (model: Model, event: StudioEvent): UpdateReturn => {
    switch (event._tag) {
      case "Edited":
        // Any edit after a check started (running, done or failed) makes its answer stale.
        return { model: { ...model, edited: true, lastSharedId: null, stale: model.result !== null || model.checkPhase !== "idle" } };
      case "Diagnostics": {
        const count = { errors: event.errors, warnings: event.warnings };
        return { model: event.file === "tla" ? { ...model, diagTla: count } : { ...model, diagCfg: count } };
      }
      case "Playback":
        return { model: { ...model, playing: event.playing, canPlay: event.canPlay } };
      case "Shortcut":
        return event.play ? checkAndPlay(model) : startCheck({ ...model, pickerOpen: false }, false);
      case "WidgetFailed":
        return {
          model: {
            ...model,
            widgetError:
              event.widget === "lsp"
                ? `Diagnostics are off: the checker did not start (${event.message}).`
                : `The ${event.widget === "editor" ? "editor" : "state graph"} could not start: ${event.message}`,
          },
        };
    }
  };

  const checkAndPlay = (model: Model): UpdateReturn => {
    if (model.playing) return { model, commands: [SetPlaying({ on: false })] };
    if (model.canPlay && !model.stale && model.checkPhase === "done") {
      return { model: { ...model, pane: "result" }, commands: [SetPlaying({ on: true })] };
    }
    return startCheck({ ...model, pickerOpen: false }, true);
  };

  const pickPreset = (model: Model, id: string): UpdateReturn => {
    const closed: Model = { ...model, pickerOpen: false, pickerQuery: "" };
    if (model.route._tag === "Playground" && model.route.presetId === id) return loadPreset(closed, id);
    return { model: closed, commands: [Navigate({ href: `/playground?preset=${encodeURIComponent(id)}` })] };
  };

  const update = (model: Model, message: Message): UpdateReturn =>
    Message.match<UpdateReturn>(message, {
      LoadedAssets: ({ presets, groups, defaultPresetId }) => {
        const ready: Model = { ...model, assets: "ready", presets: [...presets], groups: [...groups], defaultPresetId };
        return enterRoute(ready, model.route, true);
      },
      FailedAssets: ({ message: reason }) => ({ model: { ...model, assets: "failed", assetsError: reason } }),
      ChangedRoute: ({ route }) => {
        if (model.assets !== "ready") return { model: { ...model, route } };
        return enterRoute({ ...model, share: model.share.phase === "done" ? model.share : CLOSED_SHARE }, route, false);
      },
      GotStudioEvent: ({ event }) => onStudioEvent(model, event),
      AppliedDocs: ({ run }) => (run ? startCheck(model, false, model.notes) : { model }),
      ClickedCheck: () => startCheck({ ...model, pickerOpen: false }, false),
      ClickedCheckAndPlay: () => checkAndPlay(model),
      CompletedCheck: ({ seq, summary }) => {
        if (seq !== model.checkSeq) return { model };
        const next: Model = { ...model, checkPhase: "done", result: summary, autoplay: false };
        return model.autoplay ? { model: next, commands: [SetPlaying({ on: true })] } : { model: next };
      },
      FailedCheck: ({ seq, message: reason }) =>
        seq !== model.checkSeq
          ? { model }
          : { model: { ...model, checkPhase: "failed", checkFailure: reason, result: null, autoplay: false } },
      ToggledFlag: ({ flag }) => ({
        model: {
          ...model,
          flags: { ...model.flags, [flag]: !model.flags[flag] },
          stale: model.result !== null,
        },
      }),
      ClickedTab: ({ tab, focus }) => ({ model: { ...model, tab }, commands: focus ? [FocusElement({ id: `pg-tab-${tab}` })] : [] }),
      ClickedPane: ({ pane }) => ({ model: { ...model, pane } }),
      ClickedGotoError: () => {
        const result = model.result;
        if (result === null || result.errorFile === null || result.errorLine === null) return { model };
        return {
          model: { ...model, tab: result.errorFile, pane: "spec" },
          commands: [GotoLine({ file: result.errorFile, line: result.errorLine, col: result.errorCol })],
        };
      },
      ToggledPicker: () =>
        model.pickerOpen
          ? { model: { ...model, pickerOpen: false } }
          : { model: { ...model, pickerOpen: true, share: CLOSED_SHARE }, commands: [FocusElement({ id: PICKER_SEARCH_ID })] },
      InputPickerQuery: ({ query }) => ({ model: { ...model, pickerQuery: query } }),
      ClickedClearSearch: () => ({ model: { ...model, pickerQuery: "" }, commands: [FocusElement({ id: PICKER_SEARCH_ID })] }),
      PickedPreset: ({ id }) => pickPreset(model, id),
      PressedStep: ({ delta }) => {
        if (model.assets !== "ready" || model.pickerOpen || model.share.phase !== "closed") return { model };
        const target = neighborPreset(model, delta);
        return target === undefined ? { model } : pickPreset(model, target.id);
      },
      PressedEscape: () => ({
        model: {
          ...model,
          pickerOpen: false,
          share: model.share.phase === "posting" ? model.share : CLOSED_SHARE,
        },
      }),
      ClickedShare: () => {
        if (model.share.phase !== "closed") return { model: { ...model, share: CLOSED_SHARE } };
        const title = model.source._tag === "None" || model.source._tag === "Link" ? "" : sourceLabel(model.source);
        return {
          model: { ...model, pickerOpen: false, share: { ...CLOSED_SHARE, phase: "editing", title } },
          commands: [MeasureShare({ title })],
        };
      },
      InputShareTitle: ({ title }) => ({
        model: { ...model, share: { ...model.share, title, phase: model.share.phase === "failed" ? "editing" : model.share.phase } },
        commands: [MeasureShare({ title })],
      }),
      MeasuredShare: ({ sizes, placeholder }) => ({ model: { ...model, share: { ...model.share, sizes, placeholder } } }),
      SubmittedShare: () => {
        if (model.share.phase !== "editing" && model.share.phase !== "failed") return { model };
        const presetId = model.source._tag === "Preset" && !model.edited ? model.source.id : null;
        return {
          model: { ...model, share: { ...model.share, phase: "posting", error: "" } },
          commands: [PostShare({ title: model.share.title, flags: model.flags, presetId })],
        };
      },
      CreatedShare: ({ id, url, ogUrl, title }) => {
        const share: Model["share"] = { ...model.share, phase: "done", url, ogUrl, title, copy: "idle" };
        if (model.route._tag === "Shared" && model.route.id === id) {
          // Already on /p/<id> (same content shared again): the router will not navigate.
          const next = ownShare({ ...model, share }, id, title);
          return { model: next, commands: [CopyText({ text: url }), SetTitle({ title: titleFor(next) })] };
        }
        return {
          model: { ...model, lastSharedId: id, share },
          commands: [CopyText({ text: url }), Navigate({ href: `/p/${id}` })],
        };
      },
      FailedCreateShare: ({ message: reason }) => ({
        model: { ...model, share: { ...model.share, phase: "failed", error: reason } },
      }),
      ClickedCopyLink: () => (model.share.url === "" ? { model } : { model, commands: [CopyText({ text: model.share.url })] }),
      CopiedLink: ({ ok }) => ({ model: { ...model, share: { ...model.share, copy: ok ? "copied" : "failed" } } }),
      ClosedShare: () => ({ model: { ...model, share: CLOSED_SHARE } }),
      LoadedShare: ({ seq, id, title, spec, cfg, flags, presetId }) => {
        if (!isCurrentLoad(model, seq, id)) return { model };
        const next: Model = {
          ...model,
          source: { _tag: "Share", id, title },
          load: { _tag: "Idle" },
          lastSharedId: null,
          flags,
          edited: false,
          stale: false,
          notes: presetId === null ? [] : [`Shared from the “${findPresetInfo(model, presetId)?.name ?? presetId}” example.`],
        };
        // ApplyDocs answers AppliedDocs({ run: true }), which starts the check.
        return { model: next, commands: [ApplyDocs({ tla: spec, cfg }), SetTitle({ title: titleFor(next) })] };
      },
      MissingShare: ({ seq, id }) =>
        isCurrentLoad(model, seq, id)
          ? { model: { ...model, load: { _tag: "MissingShare", id } }, commands: [SetTitle({ title: SITE_TITLES.notFound })] }
          : { model },
      FailedLoadShare: ({ seq, id, message: reason }) =>
        isCurrentLoad(model, seq, id) ? { model: { ...model, load: { _tag: "ShareFailed", id, message: reason } } } : { model },
      ClickedRetryShare: () =>
        model.route._tag === "Shared" && model.load._tag === "ShareFailed" ? requestShare(model, model.route.id) : { model },
      Completed: () => ({ model }),
    });

  const isCurrentLoad = (model: Model, seq: number, id: string): boolean =>
    seq === model.loadSeq && model.route._tag === "Shared" && model.route.id === id;

  // --- Mounts ----------------------------------------------------------------

  const MountWorkspace = Mount.define("MountWorkspace", {
    messages: [Message.Completed],
    execute: ({ element }) =>
      Effect.acquireRelease(
        Effect.sync(() => studio.attachWorkspace(element)),
        () => Effect.sync(() => studio.detachWorkspace()),
      ).pipe(Effect.as(Message.Completed())),
  });

  const MountVisualizer = Mount.define("MountVisualizer", {
    messages: [Message.Completed],
    execute: ({ element }) =>
      Effect.acquireRelease(
        Effect.sync(() => studio.attachVisualizer(element)),
        () => Effect.sync(() => studio.detachVisualizer()),
      ).pipe(Effect.as(Message.Completed())),
  });

  // --- Subscriptions ---------------------------------------------------------

  const subscriptions = Subscription.make<Model, Message>()(() => ({
    route: Port.subscriptionEntry(ports.inbound.route, (route) => Message.ChangedRoute({ route })),
    studio: Port.subscriptionEntry(ports.inbound.studio, (event) => Message.GotStudioEvent({ event })),
    keys: Subscription.persistentEntry(
      Dom.streamFromKeyBindings<Message>({
        bindings: [
          { keys: "Mod+Enter", whileTyping: "Allow", mapEvent: () => Message.ClickedCheck() },
          { keys: "Mod+Shift+Enter", whileTyping: "Allow", mapEvent: () => Message.ClickedCheckAndPlay() },
          { keys: "[", mapEvent: () => Message.PressedStep({ delta: -1 }) },
          { keys: "]", mapEvent: () => Message.PressedStep({ delta: 1 }) },
          { keys: "Escape", whileTyping: "Allow", preventDefault: false, mapEvent: () => Message.PressedEscape() },
        ],
      }),
    ),
  }));

  // --- Init ------------------------------------------------------------------

  const init = (): UpdateReturn => ({
    model: {
      assets: "loading",
      assetsError: "",
      presets: [],
      groups: [],
      defaultPresetId: "",
      route: toRouteState(ctx.route),
      source: { _tag: "None" },
      load: ctx.route._tag === "SharedPlayground" ? { _tag: "LoadingShare", id: ctx.route.id } : { _tag: "Idle" },
      loadSeq: 0,
      edited: false,
      notes: [],
      tab: "tla",
      pane: "spec",
      flags: { deadlock: true, symbolic: false, symmetry: false },
      checkPhase: "idle",
      checkSeq: 0,
      checkFailure: "",
      autoplay: false,
      result: null,
      stale: false,
      diagTla: { errors: 0, warnings: 0 },
      diagCfg: { errors: 0, warnings: 0 },
      widgetError: "",
      playing: false,
      canPlay: false,
      pickerOpen: false,
      pickerQuery: "",
      share: CLOSED_SHARE,
      lastSharedId: null,
    },
    commands: [BootAssets()],
  });

  return Runtime.makeElement({
    Model,
    init,
    update,
    view: (model: Model, h: HtmlBuilder<Message>) => view(model, h, { MountWorkspace, MountVisualizer }),
    subscriptions,
    ports,
    container,
  });
};

// ============================================================================
// View
// ============================================================================

const PICKER_SEARCH_ID = "pg-picker-search";
const PICKER_ID = "pg-picker";
const SHARE_PANEL_ID = "pg-share";

interface Mounts {
  readonly MountWorkspace: () => Parameters<HtmlBuilder<Message>["OnMount"]>[0];
  readonly MountVisualizer: () => Parameters<HtmlBuilder<Message>["OnMount"]>[0];
}

const diagBadge = (count: { readonly errors: number; readonly warnings: number }, h: HtmlBuilder<Message>): Html => {
  if (count.errors === 0 && count.warnings === 0) return h.span([h.Class("pg-diag"), h.Hidden(true)], []);
  const parts: string[] = [];
  if (count.errors > 0) parts.push(plural(count.errors, "error", "errors"));
  if (count.warnings > 0) parts.push(plural(count.warnings, "warning", "warnings"));
  return h.span([h.Class(`pg-diag tabular ${count.errors > 0 ? "has-error" : "has-warning"}`)], [parts.join(", ")]);
};

const toolbarView = (model: Model, h: HtmlBuilder<Message>): Html => {
  const ready = model.assets === "ready";
  const checking = model.checkPhase === "checking";
  const sourceNote = model.source._tag === "Preset" ? model.source.note : model.route._tag === "Shared" ? "Shared spec" : "";
  const label = sourceLabel(model.source) + (model.edited && model.source._tag !== "None" ? " · edited" : "");
  return h.keyed("header")("bar", [h.Class("pg-bar")], [
    h.div([h.Class("pg-title")], [
      h.h1([h.Class("pg-heading")], [label]),
      h.p([h.Class("pg-note"), h.Hidden(sourceNote === "")], [sourceNote]),
    ]),
    h.div([h.Class("pg-actions"), h.Role("toolbar"), h.AriaLabel("Playground actions")], [
      h.div([h.Class("pg-stepper")], [
        h.button(
          [h.Type("button"), h.Class("btn btn-ghost pg-icon-btn"), h.Disabled(!ready), h.AriaLabel("Previous example ([)"), h.Title("Previous example ([)"), h.OnClick(Message.PressedStep({ delta: -1 }))],
          ["‹"],
        ),
        h.button(
          [
            h.Type("button"),
            h.Class("btn pg-examples-btn"),
            h.Disabled(!ready),
            h.AriaExpanded(model.pickerOpen),
            h.AriaControls(PICKER_ID),
            h.OnClick(Message.ToggledPicker()),
          ],
          [`Examples`, h.span([h.Class("pg-count tabular")], [ready ? COUNT.format(model.presets.length) : "…"])],
        ),
        h.button(
          [h.Type("button"), h.Class("btn btn-ghost pg-icon-btn"), h.Disabled(!ready), h.AriaLabel("Next example (])"), h.Title("Next example (])"), h.OnClick(Message.PressedStep({ delta: 1 }))],
          ["›"],
        ),
      ]),
      h.button(
        [h.Type("button"), h.Class("btn btn-primary pg-check-btn"), h.Disabled(!ready), h.Title("Check (⌘/Ctrl+Enter)"), h.OnClick(Message.ClickedCheck())],
        [checking ? "Checking…" : "Check"],
      ),
      h.button(
        [
          h.Type("button"),
          h.Class("btn pg-play-btn"),
          h.Disabled(!ready),
          h.AriaPressed(model.playing ? "true" : "false"),
          h.Title("Check & play step by step (⌘/Ctrl+Shift+Enter)"),
          h.OnClick(Message.ClickedCheckAndPlay()),
        ],
        [model.playing ? "Pause" : "Check & Play"],
      ),
      h.button(
        [
          h.Type("button"),
          h.Class("btn pg-share-btn"),
          h.Disabled(!ready),
          h.AriaExpanded(model.share.phase !== "closed"),
          h.AriaControls(SHARE_PANEL_ID),
          h.OnClick(Message.ClickedShare()),
        ],
        ["Share"],
      ),
    ]),
    // Popovers live in the bar so they anchor under it however the toolbar wraps.
    pickerView(model, h),
    shareView(model, h),
  ]);
};

const optionsView = (model: Model, h: HtmlBuilder<Message>): Html => {
  const toggle = (flag: "deadlock" | "symbolic" | "symmetry", text: string, hint: string): Html =>
    h.label([h.Class("pg-opt"), h.Title(hint)], [
      h.input([h.Type("checkbox"), h.Checked(model.flags[flag]), h.OnChange(() => Message.ToggledFlag({ flag }))]),
      h.span([], [text]),
    ]);
  return h.div([h.Class("pg-options"), h.Role("group"), h.AriaLabel("Checker options")], [
    toggle("deadlock", "Deadlock", "Report states with no next step (off = -deadlock)"),
    toggle("symbolic", "Symbolic", "k-induction proof of the invariants (--symbolic)"),
    toggle("symmetry", "Symmetry", "Automatic symmetry reduction (--auto-symmetry)"),
  ]);
};

const editorPaneView = (model: Model, h: HtmlBuilder<Message>, mounts: Mounts): Html => {
  const other = (file: "tla" | "cfg"): "tla" | "cfg" => (file === "tla" ? "cfg" : "tla");
  const tab = (file: "tla" | "cfg", text: string, count: Model["diagTla"]): Html =>
    h.button(
      [
        h.Type("button"),
        h.Class("pg-tab"),
        h.Role("tab"),
        h.Id(`pg-tab-${file}`),
        h.AriaSelected(model.tab === file),
        h.AriaControls("pg-editors"),
        h.Tabindex(model.tab === file ? 0 : -1),
        h.OnClick(Message.ClickedTab({ tab: file, focus: false })),
        h.OnKeyDownPreventDefault((key) => {
          if (key === "ArrowLeft" || key === "ArrowRight") return Option.some(Message.ClickedTab({ tab: other(file), focus: true }));
          if (key === "Home") return Option.some(Message.ClickedTab({ tab: "tla", focus: true }));
          if (key === "End") return Option.some(Message.ClickedTab({ tab: "cfg", focus: true }));
          return Option.none();
        }),
      ],
      [h.span([], [text]), diagBadge(count, h)],
    );
  return h.keyed("section")("editor-pane", [h.Class("pg-pane pg-editor-pane"), h.AriaLabel("Spec editor")], [
    h.div([h.Class("pg-tabs-row")], [
      h.div([h.Class("pg-tabs"), h.Role("tablist"), h.AriaLabel("Files")], [tab("tla", "Spec .tla", model.diagTla), tab("cfg", "Config .cfg", model.diagCfg)]),
      optionsView(model, h),
    ]),
    h.keyed("div")(
      "editors",
      [
        h.Id("pg-editors"),
        h.Class("pg-editors"),
        h.Role("tabpanel"),
        h.Attribute("aria-labelledby", `pg-tab-${model.tab}`),
        h.DataAttribute("tab", model.tab),
        h.OnMount(mounts.MountWorkspace()),
      ],
      [],
    ),
    h.p([h.Class("pg-widget-error"), h.Role("status"), h.Hidden(model.widgetError === "")], [model.widgetError]),
  ]);
};

const metric = (label: string, value: string, h: HtmlBuilder<Message>): Html =>
  h.div([h.Class("pg-metric")], [h.dt([], [label]), h.dd([h.Class("tabular")], [value])]);

const verdictView = (model: Model, h: HtmlBuilder<Message>): Html => {
  const result = model.result;
  let tone: Verdict["tone"] = "ink";
  let badge = "";
  let title = model.assets === "loading" ? "Loading the checker and editor…" : "Pick an example or write a spec, then Check";
  const details: Html[] = [];
  if (model.checkPhase === "checking") {
    tone = "ink";
    badge = "Checking";
    title = "Exploring the state space…";
  } else if (model.checkPhase === "failed") {
    tone = "warn";
    badge = "Error";
    title = "The checker could not run this spec";
    details.push(h.pre([h.Class("pg-message")], [model.checkFailure]));
  } else if (result !== null) {
    const verdict = verdictOf(result);
    tone = verdict.tone;
    badge = verdict.badge;
    title = verdict.title;
    if (result.message !== null && (ERROR_STATUSES.has(result.status) || result.status === "assertion")) {
      details.push(h.pre([h.Class("pg-message")], [result.message]));
    }
    if (result.errorFile !== null && result.errorLine !== null) {
      details.push(
        h.button(
          [h.Type("button"), h.Class("btn pg-goto"), h.OnClick(Message.ClickedGotoError())],
          [`Go to ${result.errorFile === "cfg" ? ".cfg" : ".tla"} line ${result.errorLine}`],
        ),
      );
    }
    const facts: string[] = [];
    if (result.traceSteps > 0) {
      facts.push(`${result.traceKind === "liveness" ? "Lasso" : "Counterexample"} trace: ${plural(result.traceSteps, "state", "states")}.`);
    }
    if (result.symmetryActive) facts.push("Symmetry reduction was on: counts are canonical states.");
    if (result.symmetryFallback !== null) facts.push(`Symmetry: ${result.symmetryFallback}`);
    if (result.symbolicActive && !result.symbolicProved && result.status === "ok") facts.push("Symbolic proof did not close; the explicit-state check passed.");
    if (result.pluscal) facts.push("PlusCal was translated to TLA+ before checking.");
    for (const fact of facts) details.push(h.p([h.Class("pg-fact")], [fact]));
  }
  for (const note of model.notes) details.push(h.p([h.Class("pg-fact pg-note-line")], [note]));
  return h.keyed("div")("verdict", [h.Class("pg-verdict"), h.DataAttribute("tone", tone)], [
    h.div([h.Class("pg-verdict-line")], [
      h.span([h.Class(`badge badge-${tone} pg-badge`), h.Hidden(badge === "")], [badge]),
      h.h2([h.Class("pg-verdict-title")], [title]),
      h.span([h.Class("badge badge-warn pg-stale"), h.Hidden(!model.stale)], ["Edited · re-check"]),
    ]),
    h.dl([h.Class("pg-metrics")], [
      metric("Distinct", formatCount(result?.distinct ?? null), h),
      metric("Generated", formatCount(result?.generated ?? null), h),
      metric("Depth", formatCount(result?.depth ?? null), h),
      metric("Time", result === null ? "–" : formatMs(result.elapsedMs), h),
    ]),
    h.div([h.Class("pg-details")], details),
  ]);
};

const resultPaneView = (model: Model, h: HtmlBuilder<Message>, mounts: Mounts): Html =>
  h.keyed("section")("result-pane", [h.Class("pg-pane pg-result-pane"), h.AriaLabel("Result")], [
    verdictView(model, h),
    h.keyed("div")("viz", [h.Class("pg-viz"), h.OnMount(mounts.MountVisualizer())], []),
  ]);

/** Under 1024px one pane shows at a time; CSS hides this toggle above that, where both sit side by side. */
const paneToggleView = (model: Model, h: HtmlBuilder<Message>): Html => {
  const segment = (pane: Pane, text: string): Html =>
    h.button(
      [
        h.Type("button"),
        h.Class("pg-view-btn"),
        h.Id(`pg-view-${pane}`),
        h.AriaPressed(model.pane === pane ? "true" : "false"),
        h.OnClick(Message.ClickedPane({ pane })),
      ],
      [text],
    );
  return h.keyed("div")("view", [h.Class("pg-view"), h.Role("group"), h.AriaLabel("Visible pane")], [segment("spec", "Spec"), segment("result", "Result")]);
};

const pickerView = (model: Model, h: HtmlBuilder<Message>): Html => {
  const groupLabel = new Map(model.groups.map((group) => [group.id, group.label]));
  const currentId = model.source._tag === "Preset" ? model.source.id : null;
  const sections = model.groups
    .map((group) => {
      const items = model.presets.filter((preset) => preset.group === group.id && matchesQuery(preset, group.label, model.pickerQuery));
      if (items.length === 0) return null;
      return h.li([h.Class("pg-picker-group")], [
        h.p([h.Class("pg-group-label")], [group.label, h.span([h.Class("pg-group-count tabular")], [COUNT.format(items.length)])]),
        h.ul(
          [h.Class("pg-picker-list")],
          items.map((preset) =>
            h.li([], [
              h.button(
                [
                  h.Type("button"),
                  h.Class("pg-picker-item"),
                  h.AriaCurrent(preset.id === currentId ? "true" : "false"),
                  h.OnClick(Message.PickedPreset({ id: preset.id })),
                ],
                [h.span([h.Class("pg-picker-name")], [preset.name]), h.span([h.Class("pg-picker-desc")], [preset.note])],
              ),
            ]),
          ),
        ),
      ]);
    })
    .filter((section): section is Html => section !== null);
  const total = model.presets.filter((preset) => matchesQuery(preset, groupLabel.get(preset.group) ?? "", model.pickerQuery)).length;
  return h.keyed("div")("picker", [h.Id(PICKER_ID), h.Class("pg-popover pg-picker"), h.Role("dialog"), h.AriaLabel("Examples"), h.Hidden(!model.pickerOpen)], [
    h.div([h.Class("pg-popover-head")], [
      h.label([h.Class("sr-only"), h.For(PICKER_SEARCH_ID)], ["Search examples"]),
      h.input([
        h.Id(PICKER_SEARCH_ID),
        h.Class("pg-input"),
        h.Type("search"),
        h.Placeholder(`Search ${COUNT.format(model.presets.length)} examples…`),
        h.Autocomplete("off"),
        h.Spellcheck(false),
        h.Value(model.pickerQuery),
        h.OnInput((query) => Message.InputPickerQuery({ query })),
      ]),
      h.span([h.Class("pg-count tabular"), h.AriaLive("polite")], [`${COUNT.format(total)} shown`]),
      h.button([h.Type("button"), h.Class("btn btn-ghost"), h.OnClick(Message.ToggledPicker())], ["Close"]),
    ]),
    total === 0
      ? h.div([h.Class("pg-empty")], [
          h.p([], ["No example matches that search."]),
          h.button([h.Type("button"), h.Class("btn"), h.OnClick(Message.ClickedClearSearch())], ["Clear search"]),
        ])
      : h.ul([h.Class("pg-picker-groups")], sections),
  ]);
};

const sizeMeter = (label: string, used: number, cap: number, unit: "bytes" | "chars", h: HtmlBuilder<Message>): Html => {
  const over = used > cap;
  const text = unit === "bytes" ? `${formatKib(used)} / ${formatKib(cap)}` : `${COUNT.format(used)} / ${COUNT.format(cap)} chars`;
  return h.div([h.Class(`pg-meter${over ? " is-over" : ""}`)], [
    h.span([h.Class("pg-meter-label")], [label]),
    h.span([h.Class("pg-meter-track"), h.AriaHidden(true)], [
      h.span([h.Class("pg-meter-fill"), h.Style({ width: `${Math.min(100, (used / cap) * 100).toFixed(1)}%` })], []),
    ]),
    h.span([h.Class("pg-meter-value tabular")], [text]),
  ]);
};

const shareView = (model: Model, h: HtmlBuilder<Message>): Html => {
  const share = model.share;
  const open = share.phase !== "closed";
  const overLimit = shareOverLimit(share.sizes);
  const body: Html[] = [];
  if (share.phase === "done") {
    body.push(
      h.p([h.Class("pg-share-status"), h.Role("status")], [
        share.copy === "copied" ? "Link copied to the clipboard." : share.copy === "failed" ? "Copy failed: select the link and copy it by hand." : "Link created.",
      ]),
      h.div([h.Class("pg-share-url")], [
        h.input([h.Class("pg-input tabular"), h.Type("text"), h.Readonly(true), h.Value(share.url), h.AriaLabel("Share link")]),
        h.button([h.Type("button"), h.Class("btn"), h.OnClick(Message.ClickedCopyLink())], ["Copy"]),
      ]),
      h.a([h.Class("pg-og"), h.Href(share.ogUrl), h.Target("_blank"), h.Rel("noopener")], [
        h.img([h.Src(share.ogUrl), h.Alt(`Preview card for ${share.title}`), h.Width("1200"), h.Height("630"), h.Loading("lazy")]),
        h.span([h.Class("pg-og-caption")], ["Open preview card"]),
      ]),
    );
  } else {
    body.push(
      h.label([h.Class("pg-field")], [
        h.span([h.Class("pg-field-label")], ["Title"]),
        h.input([
          h.Class("pg-input"),
          h.Type("text"),
          h.Value(share.title),
          h.Placeholder(share.placeholder === "" ? "Two-phase commit" : share.placeholder),
          h.Maxlength(SHARE_LIMITS.MAX_TITLE_CHARS * 2),
          h.Disabled(share.phase === "posting"),
          h.OnInput((title) => Message.InputShareTitle({ title })),
        ]),
      ]),
      sizeMeter("Spec", share.sizes.specBytes, SHARE_LIMITS.MAX_SPEC_BYTES, "bytes", h),
      sizeMeter("Config", share.sizes.cfgBytes, SHARE_LIMITS.MAX_CFG_BYTES, "bytes", h),
      sizeMeter("Title", share.sizes.titleChars, SHARE_LIMITS.MAX_TITLE_CHARS, "chars", h),
      h.p([h.Class("pg-share-error"), h.Role("alert"), h.Hidden(share.error === "" && overLimit === null)], [share.error !== "" ? share.error : (overLimit ?? "")]),
      h.div([h.Class("pg-share-actions")], [
        h.button(
          [h.Type("submit"), h.Class("btn btn-primary"), h.Disabled(share.phase === "posting" || overLimit !== null)],
          [share.phase === "posting" ? "Creating link…" : "Create link & copy"],
        ),
        h.button([h.Type("button"), h.Class("btn btn-ghost"), h.OnClick(Message.ClosedShare())], ["Cancel"]),
      ]),
    );
  }
  return h.keyed("form")(
    "share",
    [h.Id(SHARE_PANEL_ID), h.Class("pg-popover pg-share"), h.Role("dialog"), h.AriaLabel("Share this spec"), h.Hidden(!open), h.OnSubmit(Message.SubmittedShare())],
    [
      h.div([h.Class("pg-popover-head")], [
        h.h2([h.Class("pg-popover-title")], ["Share this spec"]),
        h.button([h.Type("button"), h.Class("btn btn-ghost"), h.OnClick(Message.ClosedShare())], ["Close"]),
      ]),
      ...body,
    ],
  );
};

const loadPanelView = (model: Model, h: HtmlBuilder<Message>): Html => {
  let content: Html[] = [];
  if (model.assets === "failed") {
    content = [
      h.h2([], ["The playground could not start"]),
      h.pre([h.Class("pg-message")], [model.assetsError]),
      h.p([], ["Reload the page to try again."]),
    ];
  } else if (model.load._tag === "LoadingShare") {
    content = [h.p([h.Role("status")], [`Loading shared spec ${model.load.id}…`])];
  } else if (model.load._tag === "MissingShare") {
    content = [
      h.h2([], [`No shared spec called ${model.load.id}`]),
      h.p([], ["Check the link for typos, or open the playground."]),
      h.a([h.Class("btn btn-primary"), h.Href("/playground")], ["Open the playground"]),
    ];
  } else if (model.load._tag === "ShareFailed") {
    content = [
      h.h2([], [`Shared spec ${model.load.id} could not be loaded`]),
      h.pre([h.Class("pg-message")], [model.load.message]),
      h.button([h.Type("button"), h.Class("btn"), h.OnClick(Message.ClickedRetryShare())], ["Try again"]),
    ];
  }
  return h.keyed("div")("load", [h.Class("pg-load"), h.Hidden(content.length === 0)], content);
};

/** What a screen reader hears when the check state changes (the verdict box itself is not live). */
const liveText = (model: Model): string => {
  if (model.assets === "failed") return "The playground could not start.";
  if (model.load._tag === "LoadingShare") return "Loading shared spec.";
  if (model.load._tag === "MissingShare") return `No shared spec called ${model.load.id}.`;
  if (model.load._tag === "ShareFailed") return `Shared spec ${model.load.id} could not be loaded.`;
  if (model.checkPhase === "checking") return "Checking.";
  if (model.checkPhase === "failed") return "The checker could not run this spec.";
  if (model.result !== null) return verdictOf(model.result).title + (model.stale ? ". Edited since this check." : ".");
  return "";
};

const view = (model: Model, h: HtmlBuilder<Message>, mounts: Mounts): Html =>
  h.section([h.Class("playground-root"), h.DataAttribute("tab", model.tab), h.DataAttribute("pane", model.pane)], [
    toolbarView(model, h),
    loadPanelView(model, h),
    paneToggleView(model, h),
    h.keyed("div")("grid", [h.Class("pg-grid")], [editorPaneView(model, h, mounts), resultPaneView(model, h, mounts)]),
    h.div([h.Id("pg-status"), h.Class("sr-only"), h.AriaLive("polite")], [liveText(model)]),
    // /visualizer.js speaks trace steps into #live by writing textContent: keep it childless here.
    h.keyed("div")("live", [h.Id("live"), h.Class("sr-only"), h.AriaLive("polite")], []),
  ]);

// ============================================================================
// PageView
// ============================================================================

export const playgroundPage: PageView = {
  id: "playground",
  mount: (container, ctx) => {
    let send: ((event: StudioEvent) => void) | null = null;
    const backlog: StudioEvent[] = [];
    const studio = new Studio(ctx.wasm, (event) => {
      if (send === null) backlog.push(event);
      else send(event);
    });
    const handle = Runtime.embed(makeProgram(container, ctx, studio));
    send = (event) => handle.ports.studio.send(event);
    for (const event of backlog.splice(0)) send(event);
    return {
      updateRoute: (route) => {
        if (route._tag !== "Playground" && route._tag !== "SharedPlayground") return;
        handle.ports.route.send(toRouteState(route));
      },
      dispose: () => {
        send = null;
        try {
          handle.dispose();
        } finally {
          studio.dispose();
        }
      },
    };
  },
};
