/**
 * The imperative half of the playground: CodeMirror 6 + LSP workspace
 * (/editor.bundle.js), the selection bus (/bus.js) and the CsrGraph /
 * timeline / trace visualizer (/visualizer.js). One Studio per page mount.
 *
 * The Foldkit program owns every piece of UI state; the Studio only owns the
 * third-party widgets and reports what happens inside them through `emit`
 * (wired to the program's inbound Port). Hosts arrive through Foldkit Mounts
 * (`attachWorkspace` / `attachVisualizer`) and may arrive before the assets
 * have loaded; the Studio builds each widget as soon as both are present.
 *
 * Wasm: `ctx.wasm` is a page lease on the shared worker. The Studio talks LSP
 * through it and never terminates the worker; the router releases the lease
 * after the page's `dispose()`.
 */
import type { WasmCheckResult, WasmClient } from "../../contracts.ts";
import {
  loadBusModule,
  loadEditorBundle,
  loadPresetCatalog,
  loadVisualizerModule,
  type Bus,
  type GraphModel,
  type LiveStepPayload,
  type LspDiagnostic,
  type LspTransport,
  type PlaygroundWorkspace,
  type PresetCatalog,
  type TigerTlaEditor,
  type VisualizerModule,
} from "./legacy.ts";

export type EditorFile = "tla" | "cfg";

export type StudioEvent =
  | { readonly _tag: "Edited" }
  | { readonly _tag: "Diagnostics"; readonly file: EditorFile; readonly errors: number; readonly warnings: number }
  | { readonly _tag: "Playback"; readonly playing: boolean; readonly speed: number; readonly canPlay: boolean }
  | { readonly _tag: "Shortcut"; readonly play: boolean }
  | { readonly _tag: "WidgetFailed"; readonly widget: "editor" | "graph" | "lsp"; readonly message: string };

export interface ResultSummary {
  readonly status: string;
  readonly exitCode: number;
  readonly distinct: number | null;
  readonly generated: number | null;
  readonly depth: number | null;
  readonly elapsedMs: number;
  readonly violatedName: string | null;
  readonly message: string | null;
  readonly errorFile: EditorFile | null;
  readonly errorLine: number | null;
  readonly errorCol: number | null;
  readonly traceSteps: number;
  readonly traceKind: string | null;
  readonly stateCount: number | null;
  readonly symbolicActive: boolean;
  readonly symbolicProved: boolean;
  readonly symbolicK: number | null;
  readonly symmetryActive: boolean;
  readonly symmetryFallback: string | null;
  readonly pluscal: boolean;
}

interface Assets {
  readonly catalog: PresetCatalog;
  readonly bus: Bus;
  readonly visualizer: VisualizerModule;
  readonly editor: TigerTlaEditor;
}

const DIAGNOSTICS_THROTTLE_MS = 120;

const messageOf = (error: unknown): string => (error instanceof Error ? error.message : String(error));

export class Studio {
  private readonly wasm: WasmClient;
  private readonly emit: (event: StudioEvent) => void;
  private assets: Promise<Assets> | null = null;
  private loaded: Assets | null = null;
  private disposed = false;

  private docs = { tla: "", cfg: "" };
  private suppressChange = 0;
  /** True once an edit has been reported since the last `setDocs` / `markClean`. */
  private dirty = false;

  private workspaceHost: HTMLElement | null = null;
  private workspace: PlaygroundWorkspace | null = null;
  private readonly lspUnsubscribers = new Map<(message: string) => void, () => void>();

  private visualizerHost: HTMLElement | null = null;
  private visualizer: { readonly destroy: () => void } | null = null;
  private lastLiveStep: LiveStepPayload | null = null;
  private busUnsubscribe: (() => void) | null = null;

  private readonly diagnostics = new Map<EditorFile, { errors: number; warnings: number }>();
  private readonly diagnosticsTimers = new Map<EditorFile, ReturnType<typeof setTimeout>>();
  private readonly pendingDiagnostics = new Map<EditorFile, ReadonlyArray<LspDiagnostic>>();

  constructor(wasm: WasmClient, emit: (event: StudioEvent) => void) {
    this.wasm = wasm;
    this.emit = (event) => {
      if (!this.disposed) emit(event);
    };
  }

  /** Loads presets, bus, visualizer and editor bundle in parallel (idempotent). */
  boot(): Promise<PresetCatalog> {
    if (this.assets === null) {
      this.assets = Promise.all([loadPresetCatalog(), loadBusModule(), loadVisualizerModule(), loadEditorBundle()]).then(
        ([catalog, busModule, visualizer, editor]) => {
          const assets: Assets = { catalog, bus: busModule.createBus(), visualizer, editor };
          this.loaded = assets;
          if (!this.disposed) {
            this.wireBus(assets.bus);
            this.buildWorkspace();
            this.buildVisualizer();
          }
          return assets;
        },
      );
      // Mounts may be waiting on this; the Foldkit command reports the failure.
      this.assets.catch(() => undefined);
    }
    return this.assets.then((assets) => assets.catalog);
  }

  // -------------------------------------------------------------------------
  // Documents
  // -------------------------------------------------------------------------

  getDocs(): { readonly tla: string; readonly cfg: string } {
    const workspace = this.workspace;
    return workspace === null ? { ...this.docs } : { tla: workspace.getTla(), cfg: workspace.getCfg() };
  }

  /** Programmatic load (preset, share, legacy link): never counts as a user edit. */
  setDocs(tla: string, cfg: string): void {
    this.docs = { tla, cfg };
    this.dirty = false;
    this.lastLiveStep = null;
    const workspace = this.workspace;
    if (workspace === null) return;
    this.suppressChange += 1;
    try {
      workspace.setDocs(tla, cfg);
    } finally {
      this.suppressChange -= 1;
    }
  }

  /**
   * The page took a snapshot of the docs (a check started, a share was posted):
   * the next keystroke must report `Edited` again so the result goes stale.
   */
  markClean(): void {
    this.dirty = false;
  }

  focusEditor(file: EditorFile): void {
    const workspace = this.workspace;
    if (workspace === null) return;
    (file === "tla" ? workspace.tlaView : workspace.cfgView).focus();
  }

  /** Deferred one frame so a tab switch in the same update has painted first. */
  gotoLine(file: EditorFile, line: number, col: number | null): void {
    requestAnimationFrame(() => {
      if (this.disposed) return;
      this.gotoLineNow(file, line, col);
    });
  }

  private gotoLineNow(file: EditorFile, line: number, col: number | null): void {
    const workspace = this.workspace;
    if (workspace === null) return;
    const view = file === "tla" ? workspace.tlaView : workspace.cfgView;
    const doc = view.state.doc;
    const target = doc.line(Math.max(1, Math.min(doc.lines, line)));
    const offset = col !== null && col > 0 ? Math.min(target.length, col - 1) : 0;
    const pos = target.from + offset;
    view.dispatch({ selection: { anchor: pos, head: col !== null && col > 0 ? pos : target.to }, scrollIntoView: true });
    view.focus();
  }

  private onEditorChange(): void {
    if (this.suppressChange > 0 || this.dirty) return;
    this.dirty = true;
    this.emit({ _tag: "Edited" });
  }

  // -------------------------------------------------------------------------
  // Workspace (CodeMirror 6 + LSP)
  // -------------------------------------------------------------------------

  attachWorkspace(host: Element): void {
    if (!(host instanceof HTMLElement)) throw new Error("playground: workspace host must be an HTMLElement");
    this.detachWorkspace();
    this.workspaceHost = host;
    this.buildWorkspace();
  }

  detachWorkspace(): void {
    const workspace = this.workspace;
    if (workspace !== null) {
      this.docs = { tla: workspace.getTla(), cfg: workspace.getCfg() };
      this.workspace = null;
      try {
        workspace.disconnect();
      } finally {
        workspace.tlaView.destroy();
        workspace.cfgView.destroy();
      }
    }
    for (const unsubscribe of this.lspUnsubscribers.values()) unsubscribe();
    this.lspUnsubscribers.clear();
    for (const timer of this.diagnosticsTimers.values()) clearTimeout(timer);
    this.diagnosticsTimers.clear();
    this.pendingDiagnostics.clear();
    this.workspaceHost?.replaceChildren();
    this.workspaceHost = null;
  }

  private buildWorkspace(): void {
    const host = this.workspaceHost;
    const assets = this.loaded;
    if (this.disposed || host === null || assets === null || this.workspace !== null) return;
    const tlaHost = document.createElement("div");
    tlaHost.className = "cm-host pg-cm pg-cm-tla";
    tlaHost.dataset.file = "tla";
    const cfgHost = document.createElement("div");
    cfgHost.className = "cm-host pg-cm pg-cm-cfg";
    cfgHost.dataset.file = "cfg";
    host.replaceChildren(tlaHost, cfgHost);

    let workspace: PlaygroundWorkspace;
    try {
      workspace = assets.editor.createPlaygroundWorkspace({
        tlaParent: tlaHost,
        cfgParent: cfgHost,
        initialTla: this.docs.tla,
        initialCfg: this.docs.cfg,
        onTlaChange: () => this.onEditorChange(),
        onCfgChange: () => this.onEditorChange(),
        onRunCheck: () => this.emit({ _tag: "Shortcut", play: false }),
        onRunCheckPlay: () => this.emit({ _tag: "Shortcut", play: true }),
        onHoverAction: (name) => this.loaded?.bus.highlightAction(name, "editor"),
        onDiagnostics: (uri, diagnostics) => this.queueDiagnostics(uri.endsWith(".cfg") ? "cfg" : "tla", diagnostics),
      });
    } catch (error) {
      host.replaceChildren();
      console.error("[tiger-tla] playground editor failed to start:", error);
      this.emit({ _tag: "WidgetFailed", widget: "editor", message: messageOf(error) });
      return;
    }
    workspace.tlaView.contentDOM.setAttribute("tabindex", "0");
    workspace.cfgView.contentDOM.setAttribute("tabindex", "0");
    this.workspace = workspace;
    if (this.lastLiveStep !== null) workspace.setLiveHighlight(this.lastLiveStep);
    this.connectLsp(workspace);
  }

  /** Connects once the wasm is up: the bundle's LSP `initialize` times out after 5 s. */
  private connectLsp(workspace: PlaygroundWorkspace): void {
    this.wasm.whenReady().then(
      () => {
        if (this.disposed || this.workspace !== workspace) return;
        const transport: LspTransport = {
          send: (message) => this.wasm.sendLsp(message),
          subscribe: (handler) => {
            this.lspUnsubscribers.get(handler)?.();
            this.lspUnsubscribers.set(handler, this.wasm.onLspMessage(handler));
          },
          unsubscribe: (handler) => {
            this.lspUnsubscribers.get(handler)?.();
            this.lspUnsubscribers.delete(handler);
          },
        };
        workspace.connect(transport);
      },
      (error: unknown) => {
        if (this.disposed) return;
        this.emit({ _tag: "WidgetFailed", widget: "lsp", message: messageOf(error) });
      },
    );
  }

  /** LSP republishes on every keystroke; the page hears at most one count per file per 120 ms. */
  private queueDiagnostics(file: EditorFile, diagnostics: ReadonlyArray<LspDiagnostic>): void {
    this.pendingDiagnostics.set(file, diagnostics);
    if (this.diagnosticsTimers.has(file)) return;
    this.diagnosticsTimers.set(
      file,
      setTimeout(() => {
        this.diagnosticsTimers.delete(file);
        const latest = this.pendingDiagnostics.get(file) ?? [];
        this.pendingDiagnostics.delete(file);
        let errors = 0;
        let warnings = 0;
        for (const diagnostic of latest) {
          if ((diagnostic.severity ?? 1) === 1) errors += 1;
          else warnings += 1;
        }
        const previous = this.diagnostics.get(file);
        if (previous !== undefined && previous.errors === errors && previous.warnings === warnings) return;
        this.diagnostics.set(file, { errors, warnings });
        this.emit({ _tag: "Diagnostics", file, errors, warnings });
      }, DIAGNOSTICS_THROTTLE_MS),
    );
  }

  // -------------------------------------------------------------------------
  // Visualizer (CsrGraph + timeline + trace)
  // -------------------------------------------------------------------------

  attachVisualizer(host: Element): void {
    if (!(host instanceof HTMLElement)) throw new Error("playground: visualizer host must be an HTMLElement");
    this.detachVisualizer();
    this.visualizerHost = host;
    this.buildVisualizer();
  }

  detachVisualizer(): void {
    const visualizer = this.visualizer;
    this.visualizer = null;
    visualizer?.destroy();
    this.visualizerHost?.replaceChildren();
    this.visualizerHost = null;
  }

  private buildVisualizer(): void {
    const host = this.visualizerHost;
    const assets = this.loaded;
    if (this.disposed || host === null || assets === null || this.visualizer !== null) return;
    const graphEl = document.createElement("div");
    graphEl.className = "pg-slot pg-slot-graph";
    const timelineEl = document.createElement("div");
    timelineEl.className = "pg-slot pg-slot-timeline";
    const traceEl = document.createElement("div");
    traceEl.className = "pg-slot pg-slot-trace";
    traceEl.tabIndex = -1;
    host.replaceChildren(graphEl, timelineEl, traceEl);
    try {
      this.visualizer = assets.visualizer.createVisualizer({
        bus: assets.bus,
        graphEl,
        timelineEl,
        traceEl,
        onLiveStep: (payload) => {
          this.lastLiveStep = payload;
          this.workspace?.setLiveHighlight(payload);
        },
      });
    } catch (error) {
      host.replaceChildren();
      console.error("[tiger-tla] playground visualizer failed to start:", error);
      this.emit({ _tag: "WidgetFailed", widget: "graph", message: messageOf(error) });
    }
  }

  private wireBus(bus: Bus): void {
    let last = { playing: false, speed: 1, canPlay: false };
    const off = bus.subscribe((state, changed) => {
      if (!changed.includes("playing") && !changed.includes("playSpeed") && !changed.includes("model")) return;
      const next = { playing: state.playing, speed: state.playSpeed, canPlay: canPlay(state.model) };
      if (next.playing === last.playing && next.speed === last.speed && next.canPlay === last.canPlay) return;
      last = next;
      this.emit({ _tag: "Playback", ...next });
    });
    this.busUnsubscribe = () => {
      off();
    };
  }

  // -------------------------------------------------------------------------
  // Results + playback
  // -------------------------------------------------------------------------

  /** Builds the graph model, hands it to the bus (all views redraw) and summarizes it. */
  showResult(
    result: WasmCheckResult,
    meta: { readonly presetId: string | null; readonly title: string | null; readonly tla: string; readonly cfg: string },
  ): ResultSummary {
    const assets = this.loaded;
    if (assets === null) throw new Error("playground: result arrived before the visualizer loaded");
    const model = assets.visualizer.modelFromWasmResult(result, {
      id: meta.presetId,
      title: meta.title,
      tla: meta.tla,
      cfg: meta.cfg,
      rawDistinct: null,
    });
    assets.bus.setModel(model, "shell");
    return summarize(result, model);
  }

  clearResult(): void {
    this.loaded?.bus.setModel(null, "shell");
  }

  setPlaying(on: boolean): void {
    const bus = this.loaded?.bus;
    if (bus === undefined) return;
    const state = bus.get();
    if (on && state.model?.trace !== null && state.model?.trace !== undefined && state.activeStep >= state.model.trace.steps.length - 1) {
      bus.setActiveStep(0, "shell");
    }
    bus.setPlaying(on, "shell");
  }

  setSpeed(speed: number): void {
    this.loaded?.bus.setPlaySpeed(speed, "shell");
  }

  dispose(): void {
    if (this.disposed) return;
    this.detachVisualizer();
    this.detachWorkspace();
    this.disposed = true;
    this.loaded?.bus.setPlaying(false, "shell");
    this.busUnsubscribe?.();
    this.busUnsubscribe = null;
  }
}

const canPlay = (model: GraphModel | null): boolean =>
  model !== null && ((model.trace !== null && model.trace.steps.length > 1) || (model.graph !== null && model.graph.state_count > 1));

const finite = (value: number | undefined): number | null => (typeof value === "number" && Number.isFinite(value) ? value : null);

export const summarize = (result: WasmCheckResult, model: GraphModel): ResultSummary => {
  const error = model.error;
  return {
    status: result.status,
    exitCode: result.exit_code,
    distinct: finite(result.distinct),
    generated: finite(result.generated),
    depth: finite(result.depth),
    elapsedMs: result.elapsed_ms,
    violatedName: result.violated_name ?? null,
    message: result.message ?? error?.message ?? null,
    errorFile: error === null ? null : error.kind === "config" ? "cfg" : "tla",
    errorLine: error?.line ?? null,
    errorCol: error?.col ?? null,
    traceSteps: model.trace?.steps.length ?? 0,
    traceKind: model.trace?.kind ?? null,
    stateCount: model.graph?.state_count ?? null,
    symbolicActive: result.symbolic_active === true,
    symbolicProved: result.symbolic_proved === true,
    symbolicK: finite(result.symbolic_k),
    symmetryActive: result.auto_sym_active === true,
    symmetryFallback: result.auto_sym_fallback ?? null,
    pluscal: result.translated_pluscal === true,
  };
};
