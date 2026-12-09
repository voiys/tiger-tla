/**
 * Chapter studio controller (client only; module scope is DOM-free).
 *
 * One `LearnStudio` per chapter visit owns the live state that the toy, the
 * bilingual spec, the state graph, the editor and the challenge banner all
 * share, so every view stays in sync without talking to each other:
 *
 *   buffer (TLA+) --Check--> WasmCheckResult --> walk (graph state path) + cursor
 *        toy / spec line / graph edge / action chip --fire(tag)--> walk grows
 *        hover anywhere --> highlightedAction --> spec rows + graph edges + toy
 *
 * Edit safety (motion blueprint §1.4): the buffer is `Synced` when it equals
 * the starter or fixed spec exactly; any other text is `StaleCustomEdit`, which
 * keeps the editor on screen with a `Custom edit` badge and shows the Plain
 * English only as a labelled reference of the last synced spec.
 *
 * User-facing copy talks about the learner's task (check, fix, step), never
 * about how the checker is built or hosted.
 *
 * The toy and the bench mount into two separate elements (left and right
 * pane); `attachToy`/`attachBench` may happen in any order.
 */
import { mountBilingualSpec, renderBilingualSpecHtml, type BilingualSpecHandle } from "../../../components/BilingualSpec.ts";
import type {
  BilingualSpec,
  LearnChapterDef,
  SpecMode,
  ToyController,
  ToyMountContext,
  WasmCheckResult,
  WasmClient,
} from "../../../contracts.ts";
import { mountStateGraph, type StateGraphHandle } from "./graph.ts";
import { html, prefersReducedMotion, verdictLabel } from "./motion.ts";
import { outgoingEdges, parseStateText, specTla } from "./spec.ts";
import { changedVariables, findEdge, initialWalk, pathToState, type WalkStep } from "./trace.ts";

const COUNT = new Intl.NumberFormat("en-US");
const MS = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1, minimumFractionDigits: 1 });
const PLAY_INTERVAL_MS = 900;
const MAX_AUTOPLAY_STEPS = 24;
const STALE_NOTICE = "Custom edit";

const VIOLATION_STATUSES = new Set(["invariant", "deadlock", "property", "action_property", "assertion"]);

export interface StudioCallbacks {
  /** The challenge verified (`challenge.verify(...).passed`); persist the PASS badge. */
  readonly onPassed: (slug: string) => void;
  /** Whether the chapter was already passed (for the banner's PASS badge). */
  readonly isPassed: (slug: string) => boolean;
}

type Speed = 0.5 | 1 | 2;

export class LearnStudio {
  readonly chapter: LearnChapterDef;
  private readonly wasm: WasmClient;
  private readonly callbacks: StudioCallbacks;
  private readonly starterTla: string;
  private readonly fixedTla: string;

  private buffer: string;
  private lastSynced: BilingualSpec;
  private editing = false;
  private mode: SpecMode = "en";

  private result: WasmCheckResult | null = null;
  private checking = false;
  private checkError: string | null = null;
  private checkSeq = 0;
  private verdict: { readonly passed: boolean; readonly feedback: string } | null = null;

  private walk: ReadonlyArray<WalkStep> = [];
  private cursor = 0;
  private walkIsCounterexample = false;
  /** Violation of the latest check (counterexample end state + rule). Sticky until the next check. */
  private violation: { readonly state: number | null; readonly name: string | null } | null = null;
  /** The violated rule is named in the spec once the learner has reached it (or asked for it with Check). */
  private violationRevealed = false;
  private hoverAction: string | null = null;
  private flash: { readonly action: string } | null = null;
  private notice = "";
  private playing = false;
  private speed: Speed = 1;
  private playTimer: ReturnType<typeof setTimeout> | undefined;

  private toyHost: HTMLElement | null = null;
  private toy: ToyController | null = null;
  private bench: BenchView | null = null;
  private destroyed = false;

  constructor(chapter: LearnChapterDef, wasm: WasmClient, callbacks: StudioCallbacks) {
    this.chapter = chapter;
    this.wasm = wasm;
    this.callbacks = callbacks;
    this.starterTla = specTla(chapter.starterSpec);
    this.fixedTla = specTla(chapter.fixedSpec);
    this.buffer = this.starterTla;
    this.lastSynced = chapter.starterSpec;
    void this.runCheck("auto");
  }

  get attachedParts(): number {
    return (this.toyHost === null ? 0 : 1) + (this.bench === null ? 0 : 1);
  }

  // --------------------------------------------------------------------------
  // Mount points
  // --------------------------------------------------------------------------

  attachToy(host: HTMLElement): void {
    this.detachToy();
    this.toyHost = host;
    const stage = html("div", { class: "learn-toy-stage" });
    host.replaceChildren(stage);
    try {
      this.toy = this.chapter.mountToy(stage, this.toyContext());
    } catch (error) {
      console.error(`[tiger-tla learn] ${this.chapter.slug} mountToy threw:`, error);
      stage.replaceChildren(
        html("p", { class: "learn-error", role: "alert" }, `The ${this.chapter.toyName} toy failed to start: ${error instanceof Error ? error.message : String(error)}`),
      );
    }
  }

  detachToy(): void {
    const toy = this.toy;
    this.toy = null;
    if (toy !== null) {
      try {
        toy.destroy();
      } catch (error) {
        console.error(`[tiger-tla learn] ${this.chapter.slug} toy destroy() threw:`, error);
      }
    }
    this.toyHost?.replaceChildren();
    this.toyHost = null;
  }

  attachBench(host: HTMLElement): void {
    this.detachBench();
    this.bench = new BenchView(host, this);
    this.render();
  }

  detachBench(): void {
    this.bench?.destroy();
    this.bench = null;
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.stopPlaying();
    this.detachToy();
    this.detachBench();
  }

  // --------------------------------------------------------------------------
  // Read model (used by BenchView)
  // --------------------------------------------------------------------------

  get state(): StudioState {
    const synced = this.syncedSpec();
    const step = this.walk[this.cursor];
    const prev = this.walk[this.cursor - 1];
    const result = this.result;
    const violatedState = this.violation?.state ?? null;
    const atViolation = violatedState !== null && step?.state === violatedState;
    if (atViolation) this.violationRevealed = true;
    return {
      chapter: this.chapter,
      buffer: this.buffer,
      synced,
      lastSynced: this.lastSynced,
      editing: this.editing || synced === null,
      stale: synced === null,
      mode: this.mode,
      result,
      checking: this.checking,
      checkError: this.checkError,
      verdict: this.verdict,
      passed: this.callbacks.isPassed(this.chapter.slug),
      walk: this.walk,
      cursor: this.cursor,
      currentState: step?.state ?? -1,
      activeAction: step?.action ?? null,
      changedVars: step === undefined ? [] : changedVariables(result, prev?.state ?? null, step.state),
      violatedName: this.violationRevealed ? (this.violation?.name ?? null) : null,
      atViolation,
      violatedState,
      hoverAction: this.hoverAction,
      flash: this.flash,
      notice: this.notice,
      playing: this.playing,
      speed: this.speed,
      isFixApplied: this.buffer === this.fixedTla,
    };
  }

  // --------------------------------------------------------------------------
  // Commands
  // --------------------------------------------------------------------------

  setMode(mode: SpecMode): void {
    this.mode = mode;
  }

  toggleEditing(): void {
    if (this.syncedSpec() === null) {
      this.setNotice("Your edits stay in the editor. Use Reset or Apply fix to go back to the chapter spec.");
      return;
    }
    this.editing = !this.editing;
    this.render();
  }

  editBuffer(text: string): void {
    if (text === this.buffer) return;
    this.buffer = text;
    const synced = this.syncedSpec();
    if (synced !== null) this.lastSynced = synced;
    this.render();
  }

  applyFix(): void {
    this.buffer = this.fixedTla;
    this.lastSynced = this.chapter.fixedSpec;
    this.editing = false;
    this.setNotice("Loaded the solution. Checking…");
    void this.runCheck("user");
  }

  reset(): void {
    this.buffer = this.starterTla;
    this.lastSynced = this.chapter.starterSpec;
    this.editing = false;
    this.verdict = null;
    this.setNotice("Reset to the starter spec.");
    void this.runCheck("auto");
  }

  check(): void {
    void this.runCheck("user");
  }

  hover(action: string | null): void {
    if (action === this.hoverAction) return;
    this.hoverAction = action;
    this.render();
  }

  fire(tag: string): void {
    const result = this.result;
    if (result === null || result.graph === undefined) {
      this.setNotice(this.checking ? "The checker is still running — try again in a moment." : "Run the checker first: there is no state graph yet.");
      return;
    }
    this.stopPlaying();
    if (tag === "Init") {
      this.selectState(result.graph.init_indices[0] ?? 0);
      return;
    }
    const from = this.walk[this.cursor]?.state ?? -1;
    const edge = findEdge(result, from, tag);
    if (edge === null) {
      const anyEdges = outgoingEdges(result, from).length > 0;
      this.flash = { action: tag };
      this.setNotice(
        !anyEdges && result.status !== "ok"
          ? `The checker stopped exploring at the ${result.status === "deadlock" ? "deadlock" : "violation"}, so no steps leave this state. Fix the spec to explore further.`
          : !anyEdges
            ? "No action is enabled in this state: the system is stuck here."
            : `${tag}: action guard not currently satisfied — see the highlighted condition.`,
      );
      return;
    }
    this.walk = [...this.walk.slice(0, this.cursor + 1), { state: edge.to, action: edge.action }];
    this.cursor = this.walk.length - 1;
    this.walkIsCounterexample = false;
    this.setNotice(`${edge.action} → state ${edge.to + 1}`);
  }

  selectState(state: number): void {
    const result = this.result;
    if (result === null) return;
    this.stopPlaying();
    const path = pathToState(result, state);
    if (path.length === 0) return;
    this.walk = path;
    this.cursor = path.length - 1;
    this.walkIsCounterexample = this.violation !== null && this.violation.state === state;
    this.setNotice(`Jumped to state ${state + 1} (depth ${path.length}).`);
  }

  stepBy(delta: number): void {
    this.stopPlaying();
    this.moveCursor(delta);
  }

  togglePlay(): void {
    if (this.playing) {
      this.stopPlaying();
      this.render();
      return;
    }
    if (this.result?.graph === undefined) return;
    if (this.cursor >= this.walk.length - 1 && !this.canExtend()) this.cursor = 0;
    this.playing = true;
    this.render();
    this.schedulePlay();
  }

  setSpeed(speed: Speed): void {
    this.speed = speed;
    this.render();
  }

  // --------------------------------------------------------------------------
  // Internals
  // --------------------------------------------------------------------------

  /** The spec whose check options apply: the synced spec, else the last one the buffer matched. */
  private activeSpec(): BilingualSpec {
    return this.syncedSpec() ?? this.lastSynced;
  }

  private syncedSpec(): BilingualSpec | null {
    if (this.buffer === this.starterTla) return this.chapter.starterSpec;
    if (this.buffer === this.fixedTla) return this.chapter.fixedSpec;
    return null;
  }

  private setNotice(text: string): void {
    this.notice = text;
    this.render();
  }

  private canExtend(): boolean {
    const state = this.walk[this.walk.length - 1]?.state;
    return state !== undefined && this.walk.length < MAX_AUTOPLAY_STEPS && outgoingEdges(this.result, state).length > 0 && !this.walkIsCounterexample;
  }

  private moveCursor(delta: number): boolean {
    const target = this.cursor + delta;
    if (target >= 0 && target < this.walk.length) {
      this.cursor = target;
      this.render();
      return true;
    }
    if (delta > 0 && this.canExtend()) {
      const state = this.walk[this.walk.length - 1]?.state ?? -1;
      const edges = outgoingEdges(this.result, state);
      const edge = edges[Math.floor(Math.random() * edges.length)];
      if (edge === undefined) return false;
      this.walk = [...this.walk, { state: edge.to, action: edge.action }];
      this.cursor = this.walk.length - 1;
      this.render();
      return true;
    }
    return false;
  }

  private schedulePlay(): void {
    clearTimeout(this.playTimer);
    if (!this.playing || this.destroyed) return;
    this.playTimer = setTimeout(
      () => {
        if (!this.playing || this.destroyed) return;
        if (!this.moveCursor(1)) {
          this.playing = false;
          this.render();
          return;
        }
        this.schedulePlay();
      },
      prefersReducedMotion() ? PLAY_INTERVAL_MS * 1.4 : PLAY_INTERVAL_MS / this.speed,
    );
  }

  private stopPlaying(): void {
    this.playing = false;
    clearTimeout(this.playTimer);
  }

  private async runCheck(trigger: "auto" | "user"): Promise<void> {
    const seq = ++this.checkSeq;
    const tla = this.buffer;
    const spec = this.activeSpec();
    const cfg = this.chapter.challenge.solutionCfg ?? spec.cfg;
    this.checking = true;
    this.checkError = null;
    this.stopPlaying();
    this.render();
    let result: WasmCheckResult;
    try {
      result = await this.wasm.check({
        tla,
        cfg,
        deadlock: spec.checkOptions.deadlock,
        symbolic: spec.checkOptions.symbolic ?? false,
        symmetry: spec.checkOptions.symmetry ?? false,
        graph: true,
      });
    } catch (error) {
      if (this.destroyed || seq !== this.checkSeq) return;
      this.checking = false;
      this.checkError = error instanceof Error ? error.message : String(error);
      console.error(`[tiger-tla learn] ${this.chapter.slug} check failed:`, error);
      this.render();
      return;
    }
    if (this.destroyed || seq !== this.checkSeq) return;
    this.checking = false;
    this.result = result;
    const walk = initialWalk(result);
    this.walk = walk;
    const isViolation = VIOLATION_STATUSES.has(result.status);
    this.walkIsCounterexample = isViolation && walk.length > 0;
    this.violation = isViolation ? { state: walk[walk.length - 1]?.state ?? null, name: result.violated_name ?? null } : null;
    this.violationRevealed = trigger === "user";
    // A user check jumps straight to the violation; the first auto check starts at Init (no spoilers).
    this.cursor = trigger === "user" ? Math.max(0, walk.length - 1) : 0;
    if (trigger === "user" || tla !== this.starterTla) {
      try {
        this.verdict = this.chapter.challenge.verify(result, tla, cfg);
      } catch (error) {
        console.error(`[tiger-tla learn] ${this.chapter.slug} challenge.verify threw:`, error);
        this.verdict = { passed: false, feedback: `The challenge check itself failed: ${error instanceof Error ? error.message : String(error)}` };
      }
      if (this.verdict.passed) this.callbacks.onPassed(this.chapter.slug);
    }
    this.notice = `Checked in ${MS.format(result.elapsed_ms)} ms: ${verdictLabel(result.status).text.toLowerCase()}${result.violated_name === undefined ? "" : ` (${result.violated_name})`}.`;
    this.render();
  }

  private toyContext(): ToyMountContext {
    const state = this.state;
    return {
      spec: state.synced ?? state.lastSynced,
      wasmResult: state.result,
      activeStep: state.currentState,
      activeAction: state.activeAction,
      highlightedAction: state.hoverAction,
      onFireAction: (tag) => this.fire(tag),
      onHoverAction: (tag) => this.hover(tag),
      onSelectStep: (index) => this.selectState(index),
    };
  }

  private render(): void {
    if (this.destroyed) return;
    const flash = this.flash;
    this.bench?.render(this.state);
    if (this.toy !== null) {
      try {
        this.toy.update(this.toyContext());
      } catch (error) {
        console.error(`[tiger-tla learn] ${this.chapter.slug} toy update() threw:`, error);
      }
    }
    if (flash !== null && this.flash === flash) this.flash = null;
  }
}

export interface StudioState {
  readonly chapter: LearnChapterDef;
  readonly buffer: string;
  readonly synced: BilingualSpec | null;
  readonly lastSynced: BilingualSpec;
  readonly editing: boolean;
  readonly stale: boolean;
  readonly mode: SpecMode;
  readonly result: WasmCheckResult | null;
  readonly checking: boolean;
  readonly checkError: string | null;
  readonly verdict: { readonly passed: boolean; readonly feedback: string } | null;
  readonly passed: boolean;
  readonly walk: ReadonlyArray<WalkStep>;
  readonly cursor: number;
  readonly currentState: number;
  readonly activeAction: string | null;
  readonly changedVars: ReadonlyArray<string>;
  /** Violated rule to mark in the spec (sticky once the learner reached it, until the next check). */
  readonly violatedName: string | null;
  /** True while the cursor sits on the violating state. */
  readonly atViolation: boolean;
  /** Counterexample end state of the latest check (sticky across node clicks). */
  readonly violatedState: number | null;
  readonly hoverAction: string | null;
  readonly flash: { readonly action: string } | null;
  readonly notice: string;
  readonly playing: boolean;
  readonly speed: Speed;
  readonly isFixApplied: boolean;
}

// ============================================================================
// Bench (right pane) view
// ============================================================================

const button = (label: string, cls: string, onClick: () => void, attrs: Record<string, string> = {}): HTMLButtonElement => {
  const el = html("button", { type: "button", class: cls, ...attrs }, label);
  el.addEventListener("click", onClick);
  return el;
};

class BenchView {
  private readonly host: HTMLElement;
  private readonly studio: LearnStudio;
  private readonly root: HTMLElement;
  private readonly editBtn: HTMLButtonElement;
  private readonly checkBtn: HTMLButtonElement;
  private readonly fixBtn: HTMLButtonElement;
  private readonly specHost: HTMLElement;
  private readonly editorWrap: HTMLElement;
  private readonly editorBadge: HTMLElement;
  private readonly editorGutter: HTMLElement;
  private readonly editor: HTMLTextAreaElement;
  private readonly reference: HTMLDetailsElement;
  private readonly referenceBody: HTMLElement;
  private readonly verdictBadge: HTMLElement;
  private readonly verdictStats: HTMLElement;
  private readonly verdictMessage: HTMLElement;
  private readonly noticeEl: HTMLElement;
  private readonly graphHost: HTMLElement;
  private readonly graphCaption: HTMLElement;
  private readonly prevBtn: HTMLButtonElement;
  private readonly playBtn: HTMLButtonElement;
  private readonly nextBtn: HTMLButtonElement;
  private readonly speedBtns: ReadonlyArray<HTMLButtonElement>;
  private readonly stepLabel: HTMLElement;
  private readonly inspector: HTMLElement;
  private readonly chips: HTMLElement;
  private readonly challengeBanner: HTMLElement;
  private readonly challengeFeedback: HTMLElement;
  private readonly passBadge: HTMLElement;
  private readonly copyBtn: HTMLButtonElement;
  private readonly copyStatus: HTMLElement;
  private spec: BilingualSpecHandle;
  private graph: StateGraphHandle;
  private renderedReference: BilingualSpec | null = null;
  private renderedChips = "";
  private renderedInspector = "";
  private lastViolated: string | null = null;
  private copyTimer: ReturnType<typeof setTimeout> | undefined;

  constructor(host: HTMLElement, studio: LearnStudio) {
    this.host = host;
    this.studio = studio;
    const chapter = studio.chapter;
    const state = studio.state;

    // --- toolbar ---
    this.editBtn = button("Edit TLA+", "learn-btn", () => studio.toggleEditing(), { "aria-pressed": "false" });
    this.checkBtn = button("Check", "learn-btn learn-btn-primary", () => studio.check());
    this.fixBtn = button("Apply fix", "learn-btn", () => studio.applyFix(), { title: "Load solution and check" });
    const resetBtn = button("Reset", "learn-btn", () => studio.reset());
    const preset = chapter.relatedPresetIds[0];
    const playground = html(
      "a",
      { class: "learn-btn learn-btn-link", href: preset === undefined ? "/playground" : `/playground?preset=${encodeURIComponent(preset)}` },
      "Open in Playground →",
    );
    const toolbar = html("div", { class: "learn-bench-toolbar", role: "toolbar", "aria-label": "Spec tools" }, this.editBtn, this.checkBtn, this.fixBtn, resetBtn, playground);

    // --- spec + editor ---
    this.specHost = html("div", { class: "learn-bench-spec" });
    this.editorBadge = html("span", { class: "learn-editor-badge", role: "status" });
    this.editorGutter = html("pre", { class: "learn-editor-gutter", "aria-hidden": "true" });
    this.editor = html("textarea", {
      class: "learn-editor-input",
      spellcheck: "false",
      autocapitalize: "off",
      autocomplete: "off",
      wrap: "off",
      "aria-label": `${chapter.starterSpec.moduleName}.tla source`,
      "aria-describedby": `learn-editor-hint-${chapter.slug}`,
    });
    this.referenceBody = html("div", { class: "learn-reference-body" });
    this.reference = html(
      "details",
      { class: "learn-reference" },
      html("summary", {}, "Plain English for the chapter spec (not your edit)"),
      this.referenceBody,
    );
    this.editorWrap = html(
      "div",
      { class: "learn-editor" },
      html(
        "div",
        { class: "learn-editor-bar" },
        html("span", { class: "learn-editor-title" }, `${chapter.starterSpec.moduleName}.tla`),
        this.editorBadge,
        html("span", { class: "learn-editor-hint", id: `learn-editor-hint-${chapter.slug}` }, "⌘/Ctrl+Enter to check · Esc to leave the editor"),
      ),
      html("div", { class: "learn-editor-body" }, this.editorGutter, this.editor),
      this.reference,
    );

    // --- verdict ---
    this.verdictBadge = html("span", { class: "learn-verdict-badge" });
    this.verdictStats = html("span", { class: "learn-verdict-stats" });
    this.verdictMessage = html("p", { class: "learn-verdict-message" });
    this.noticeEl = html("p", { class: "learn-notice", role: "status", "aria-live": "polite" });
    const verdict = html("div", { class: "learn-verdict", "aria-live": "polite" }, html("div", { class: "learn-verdict-row" }, this.verdictBadge, this.verdictStats), this.verdictMessage);

    // --- graph + scrubber ---
    this.graphHost = html("div", { class: "learn-graph" });
    this.graphCaption = html("span", { class: "learn-graph-caption" });
    this.prevBtn = button("◀ Prev", "learn-btn learn-btn-small", () => studio.stepBy(-1), { "aria-label": "Previous step" });
    this.playBtn = button("Play", "learn-btn learn-btn-small", () => studio.togglePlay());
    this.nextBtn = button("Next ▶", "learn-btn learn-btn-small", () => studio.stepBy(1), { "aria-label": "Next step" });
    this.speedBtns = ([0.5, 1, 2] as const).map((speed) =>
      button(`${speed}×`, "learn-btn learn-btn-small learn-speed", () => studio.setSpeed(speed), { "data-speed": String(speed) }),
    );
    this.stepLabel = html("span", { class: "learn-step-label" });
    const scrubber = html(
      "div",
      { class: "learn-scrubber", role: "group", "aria-label": "Trace controls" },
      this.prevBtn,
      this.playBtn,
      this.nextBtn,
      html("span", { class: "learn-speed-group", role: "group", "aria-label": "Playback speed" }, ...this.speedBtns),
      this.stepLabel,
    );
    this.inspector = html("dl", { class: "learn-inspector" });
    this.chips = html("div", { class: "learn-chips", role: "group", "aria-label": "Enabled actions" });
    const graphSection = html(
      "section",
      { class: "learn-bench-card learn-bench-graph", "aria-labelledby": `learn-graph-title-${chapter.slug}` },
      html("header", { class: "learn-card-head" }, html("h2", { class: "learn-bench-title", id: `learn-graph-title-${chapter.slug}` }, "State space"), this.graphCaption),
      this.graphHost,
      scrubber,
      html("div", { class: "learn-state-panel" }, this.inspector, this.chips),
    );

    // --- challenge ---
    this.passBadge = html("span", { class: "learn-pass-badge" }, "Passed");
    this.challengeFeedback = html("p", { class: "learn-challenge-feedback", role: "status" });
    this.challengeBanner = html(
      "section",
      { class: "learn-bench-card learn-challenge", "aria-labelledby": `learn-challenge-title-${chapter.slug}` },
      html("header", { class: "learn-card-head" }, html("h2", { class: "learn-bench-title", id: `learn-challenge-title-${chapter.slug}` }, "Challenge"), this.passBadge),
      html("p", { class: "learn-challenge-goal" }, chapter.challenge.goal),
      html("details", { class: "learn-challenge-hint" }, html("summary", {}, "Hint"), html("p", {}, chapter.challenge.hint)),
      this.challengeFeedback,
    );

    // --- Run locally ---
    this.copyStatus = html("span", { class: "learn-copy-status", role: "status" });
    this.copyBtn = button("Copy", "learn-btn learn-btn-small", () => this.copyCli());
    const related = chapter.relatedPresetIds.map((id) => html("a", { class: "learn-related-link", href: `/playground?preset=${encodeURIComponent(id)}` }, id));
    const cli = html(
      "section",
      { class: "learn-bench-card learn-cli", "aria-labelledby": `learn-cli-title-${chapter.slug}` },
      html("header", { class: "learn-card-head" }, html("h2", { class: "learn-bench-title", id: `learn-cli-title-${chapter.slug}` }, "Run locally"), this.copyStatus),
      html("div", { class: "learn-cli-strip" }, html("code", { class: "learn-cli-code" }, html("span", { class: "learn-cli-prompt", "aria-hidden": "true" }, "$ "), chapter.cliBridgeCommand), this.copyBtn),
      related.length === 0 ? "" : html("p", { class: "learn-related" }, "Related presets: ", ...related.flatMap((link, index) => (index === 0 ? [link] : [" · ", link]))),
    );

    this.root = html(
      "div",
      { class: "learn-bench" },
      toolbar,
      html("div", { class: "learn-bench-source" }, this.specHost, this.editorWrap),
      verdict,
      this.noticeEl,
      graphSection,
      this.challengeBanner,
      cli,
    );
    host.replaceChildren(this.root);

    this.spec = mountBilingualSpec(this.specHost, {
      spec: state.synced ?? state.lastSynced,
      mode: state.mode,
      onModeChange: (mode) => studio.setMode(mode),
      onHoverAction: (action) => studio.hover(action),
      onSelectAction: (action) => studio.fire(action),
    });
    this.graph = mountStateGraph(this.graphHost, {
      result: state.result,
      walk: state.walk,
      cursor: state.cursor,
      highlightedAction: state.hoverAction,
      violatedState: state.violatedState,
      onSelectState: (index) => studio.selectState(index),
      onHoverAction: (action) => studio.hover(action),
    });

    this.editor.addEventListener("input", this.onEditorInput);
    this.editor.addEventListener("keydown", this.onEditorKey);
    this.editor.addEventListener("scroll", this.onEditorScroll);
    this.chips.addEventListener("click", this.onChipClick);
    this.chips.addEventListener("pointerover", this.onChipHover);
    this.chips.addEventListener("pointerleave", this.onChipLeave);
  }

  render(state: StudioState): void {
    const { result } = state;

    // Toolbar
    this.editBtn.setAttribute("aria-pressed", state.editing ? "true" : "false");
    this.editBtn.textContent = state.stale ? "Editing (custom)" : state.editing ? "Done editing" : "Edit TLA+";
    this.checkBtn.disabled = state.checking;
    this.checkBtn.textContent = state.checking ? "Checking…" : "Check";
    this.fixBtn.disabled = state.isFixApplied;

    // Spec vs editor (edit-safety state machine)
    this.specHost.hidden = state.editing;
    this.editorWrap.hidden = !state.editing;
    if (this.editor.value !== state.buffer) this.editor.value = state.buffer;
    const lineCount = state.buffer.split("\n").length;
    if (this.editorGutter.dataset.lines !== String(lineCount)) {
      this.editorGutter.dataset.lines = String(lineCount);
      this.editorGutter.textContent = Array.from({ length: lineCount }, (_, index) => String(index + 1).padStart(2, "0")).join("\n");
    }
    this.editorBadge.hidden = !state.stale;
    this.editorBadge.textContent = state.stale ? STALE_NOTICE : "";
    this.reference.hidden = !state.stale;
    if (state.stale && this.renderedReference !== state.lastSynced) {
      this.renderedReference = state.lastSynced;
      // renderBilingualSpecHtml escapes every text run.
      this.referenceBody.innerHTML = renderBilingualSpecHtml(state.lastSynced, "en");
    }

    this.spec.update({
      spec: state.synced ?? state.lastSynced,
      staleNotice: state.stale ? STALE_NOTICE : null,
      activeAction: state.activeAction,
      highlightedAction: state.hoverAction,
      changedVars: state.changedVars,
      violatedName: state.violatedName,
      // No step badge while sitting on the initial state: "Step 1" says nothing there.
      activeStep: state.walk.length === 0 || (state.cursor === 0 && state.activeAction === null) ? null : state.cursor + 1,
      flashAction: state.flash,
    });
    if (state.violatedName !== null && state.violatedName !== this.lastViolated) {
      const line = (state.synced ?? state.lastSynced).lines.find((entry) => entry.ruleName === state.violatedName)?.line;
      if (line !== undefined) this.spec.revealLine(line);
    }
    this.lastViolated = state.violatedName;

    // Verdict
    const label = state.checking ? { text: "Checking…", tone: "idle" as const } : state.checkError !== null ? { text: "Checker error", tone: "bad" as const } : verdictLabel(result?.status);
    this.verdictBadge.textContent = result?.violated_name !== undefined && !state.checking && state.checkError === null ? `${label.text}: ${result.violated_name}` : label.text;
    this.verdictBadge.dataset.tone = label.tone;
    this.verdictStats.textContent =
      result === null || state.checkError !== null
        ? ""
        : `${COUNT.format(result.distinct ?? 0)} distinct states · ${COUNT.format(result.generated ?? 0)} generated · depth ${COUNT.format(result.depth ?? 0)} · ${MS.format(result.elapsed_ms)} ms`;
    this.verdictMessage.textContent = state.checkError ?? (result !== null && result.message !== undefined && result.status !== "ok" ? result.message : "");
    this.verdictMessage.hidden = this.verdictMessage.textContent === "";
    this.verdictMessage.setAttribute("role", state.checkError === null ? "status" : "alert");
    this.noticeEl.textContent = state.notice;

    // Graph + scrubber
    this.graph.update({
      result,
      walk: state.walk,
      cursor: state.cursor,
      highlightedAction: state.hoverAction,
      violatedState: state.violatedState,
    });
    const coverage = this.graph.coverage();
    this.graphCaption.textContent =
      coverage.total === 0 ? "" : coverage.shown < coverage.total ? `showing ${COUNT.format(coverage.shown)} of ${COUNT.format(coverage.total)} states` : `${COUNT.format(coverage.total)} states`;
    const hasWalk = state.walk.length > 0;
    this.prevBtn.disabled = !hasWalk || state.cursor <= 0;
    this.nextBtn.disabled = !hasWalk || (state.cursor >= state.walk.length - 1 && outgoingEdges(result, state.currentState).length === 0) || (state.cursor >= state.walk.length - 1 && state.atViolation);
    this.playBtn.disabled = !hasWalk;
    this.playBtn.textContent = state.playing ? "Pause" : "Play";
    this.playBtn.setAttribute("aria-pressed", state.playing ? "true" : "false");
    for (const btn of this.speedBtns) btn.setAttribute("aria-pressed", Number(btn.dataset.speed) === state.speed ? "true" : "false");
    this.stepLabel.textContent = hasWalk
      ? `Step ${state.cursor + 1} of ${state.walk.length} · ${state.activeAction ?? "Init"}${state.atViolation && result?.violated_name !== undefined ? ` · ✗ ${result.violated_name}` : ""}`
      : "";

    const values = result === null || state.currentState < 0 ? {} : parseStateText(result.states_text?.[state.currentState] ?? "");
    const changed = new Set(state.changedVars);
    const inspectorKey = JSON.stringify([values, [...changed]]);
    if (inspectorKey !== this.renderedInspector) {
      this.renderedInspector = inspectorKey;
      this.inspector.replaceChildren(
        ...Object.entries(values).flatMap(([name, value]) => [
          html("dt", { "data-changed": changed.has(name) ? "true" : "false" }, name),
          html("dd", { "data-changed": changed.has(name) ? "true" : "false" }, value),
        ]),
      );
    }
    const edges = outgoingEdges(result, state.currentState);
    const labels = [...new Set(edges.map((edge) => edge.action))];
    const chipsKey = labels.join("\u0000") + `|${state.hoverAction ?? ""}`;
    if (chipsKey !== this.renderedChips) {
      this.renderedChips = chipsKey;
      this.chips.replaceChildren(
        html("span", { class: "learn-chips-label" }, labels.length === 0 ? (result === null ? "" : "No enabled actions here") : "Enabled:"),
        ...labels.map((label) =>
          html("button", { type: "button", class: "learn-chip", "data-action": label, "data-hot": state.hoverAction !== null && (state.hoverAction === label || label.startsWith(`${state.hoverAction}(`)) ? "true" : "false" }, label),
        ),
      );
    }

    // Challenge
    this.passBadge.hidden = !state.passed;
    const verdict = state.verdict;
    this.challengeFeedback.dataset.tone = verdict === null ? "idle" : verdict.passed ? "ok" : "bad";
    this.challengeFeedback.textContent =
      verdict === null
        ? state.passed
          ? "You already solved this chapter. Edit the spec or Apply fix to verify again."
          : "Not solved yet. Edit the spec, then press Check."
        : verdict.feedback;
    this.challengeBanner.dataset.tone = verdict?.passed === true ? "ok" : "idle";
  }

  destroy(): void {
    clearTimeout(this.copyTimer);
    this.editor.removeEventListener("input", this.onEditorInput);
    this.editor.removeEventListener("keydown", this.onEditorKey);
    this.editor.removeEventListener("scroll", this.onEditorScroll);
    this.chips.removeEventListener("click", this.onChipClick);
    this.chips.removeEventListener("pointerover", this.onChipHover);
    this.chips.removeEventListener("pointerleave", this.onChipLeave);
    this.spec.destroy();
    this.graph.destroy();
    this.host.replaceChildren();
  }

  private readonly onEditorInput = (): void => {
    this.studio.editBuffer(this.editor.value);
  };

  private readonly onEditorKey = (event: KeyboardEvent): void => {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
      event.preventDefault();
      this.studio.check();
      return;
    }
    // Tab indents inside the editor, so Escape is the way out (WCAG 2.1.2 No Keyboard Trap):
    // focus moves to the Edit toggle, and Tab / Shift+Tab continue from there.
    if (event.key === "Escape") {
      event.preventDefault();
      this.editBtn.focus();
      return;
    }
    if (event.key === "Tab" && !event.shiftKey && !event.altKey && !event.metaKey && !event.ctrlKey) {
      event.preventDefault();
      const { selectionStart, selectionEnd, value } = this.editor;
      this.editor.value = `${value.slice(0, selectionStart)}  ${value.slice(selectionEnd)}`;
      this.editor.selectionStart = this.editor.selectionEnd = selectionStart + 2;
      this.studio.editBuffer(this.editor.value);
    }
  };

  private readonly onEditorScroll = (): void => {
    this.editorGutter.scrollTop = this.editor.scrollTop;
  };

  private readonly onChipClick = (event: MouseEvent): void => {
    const action = event.target instanceof Element ? event.target.closest<HTMLElement>(".learn-chip")?.dataset.action : undefined;
    if (action !== undefined) this.studio.fire(action);
  };

  private readonly onChipHover = (event: PointerEvent): void => {
    const action = event.target instanceof Element ? event.target.closest<HTMLElement>(".learn-chip")?.dataset.action : undefined;
    this.studio.hover(action ?? null);
  };

  private readonly onChipLeave = (): void => {
    this.studio.hover(null);
  };

  private copyCli(): void {
    const command = this.studio.chapter.cliBridgeCommand;
    const done = (text: string): void => {
      this.copyStatus.textContent = text;
      clearTimeout(this.copyTimer);
      this.copyTimer = setTimeout(() => {
        this.copyStatus.textContent = "";
      }, 2200);
    };
    if (navigator.clipboard === undefined) {
      done("Copy unavailable here — select the command instead");
      return;
    }
    navigator.clipboard.writeText(command).then(
      () => done("Copied"),
      (error: unknown) => {
        console.error("[tiger-tla learn] clipboard write failed:", error);
        done("Copy failed — select the command instead");
      },
    );
  }
}
