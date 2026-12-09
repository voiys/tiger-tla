/**
 * Typed loaders for the reused zero-dependency workbench modules in
 * site/public (copied verbatim from docs/ by scripts/sync-assets.ts):
 *
 *   /presets.js        ES module: DEFAULT_PRESET_ID, PRESET_GROUPS, PRESETS, findPreset
 *   /bus.js            ES module: createBus()
 *   /visualizer.js     ES module: createVisualizer(), modelFromWasmResult()
 *   /editor.bundle.js  classic script: window.TigerTlaEditor.createPlaygroundWorkspace()
 *
 * They are fetched at runtime (never bundled), so every module's shape is
 * checked on load and a mismatch fails loudly with the file name instead of
 * surfacing later as `undefined is not a function`.
 */
import type { WasmCheckResult } from "../../contracts.ts";

// ---------------------------------------------------------------------------
// Presets
// ---------------------------------------------------------------------------

export interface Preset {
  readonly id: string;
  readonly group: string;
  readonly name: string;
  readonly note: string;
  readonly deadlock: boolean;
  readonly symbolic: boolean;
  readonly symmetry: boolean;
  readonly tla: string;
  readonly cfg: string;
}

export interface PresetGroup {
  readonly id: string;
  readonly label: string;
}

export interface PresetCatalog {
  readonly defaultPresetId: string;
  readonly groups: ReadonlyArray<PresetGroup>;
  readonly presets: ReadonlyArray<Preset>;
}

// ---------------------------------------------------------------------------
// Selection bus (docs/bus.js)
// ---------------------------------------------------------------------------

export type PlaySpeed = 0.5 | 1 | 2;

export interface BusState {
  readonly model: GraphModel | null;
  readonly activeStep: number;
  readonly selectedStateId: number | null;
  readonly highlightedAction: string | null;
  readonly playing: boolean;
  readonly playSpeed: PlaySpeed;
  readonly exploring: boolean;
}

export interface Bus {
  readonly get: () => BusState;
  readonly subscribe: (listener: (state: BusState, changed: ReadonlyArray<string>, source: string) => void) => () => boolean;
  readonly setModel: (model: GraphModel | null, source?: string) => void;
  readonly setActiveStep: (index: number, source?: string) => void;
  readonly highlightAction: (name: string | null, source?: string) => void;
  readonly setPlaying: (on: boolean, source?: string) => void;
  readonly setPlaySpeed: (speed: number, source?: string) => void;
}

// ---------------------------------------------------------------------------
// Visualizer (docs/visualizer.js)
// ---------------------------------------------------------------------------

export interface TraceStep {
  readonly action: string | null;
  readonly values: Readonly<Record<string, string>>;
  readonly state?: number | null;
}

/** The `tiger-tla.graph/1` model built by `modelFromWasmResult` (fields P-05 reads). */
export interface GraphModel {
  readonly result: WasmCheckResult;
  readonly vars: ReadonlyArray<string>;
  readonly trace: { readonly kind: string; readonly steps: ReadonlyArray<TraceStep> } | null;
  readonly graph: { readonly state_count: number } | null;
  readonly error: {
    readonly kind: string;
    readonly message: string;
    readonly line: number | null;
    readonly col: number | null;
    readonly file: string | null;
  } | null;
}

export interface LiveStepPayload {
  readonly actionName?: string | null;
  readonly changedVars?: ReadonlyArray<string>;
}

export interface VisualizerModule {
  readonly createVisualizer: (options: {
    readonly bus: Bus;
    readonly graphEl: Element;
    readonly timelineEl: Element;
    readonly traceEl: Element;
    readonly onLiveStep?: (payload: LiveStepPayload | null) => void;
  }) => { readonly destroy: () => void };
  readonly modelFromWasmResult: (
    result: WasmCheckResult,
    meta: {
      readonly id: string | null;
      readonly title: string | null;
      readonly tla: string;
      readonly cfg: string;
      readonly rawDistinct: number | null;
    },
  ) => GraphModel;
}

// ---------------------------------------------------------------------------
// CodeMirror 6 + LSP workspace (docs/editor.bundle.js)
// ---------------------------------------------------------------------------

export interface LspTransport {
  readonly send: (message: string) => void;
  readonly subscribe: (handler: (message: string) => void) => void;
  readonly unsubscribe: (handler: (message: string) => void) => void;
}

export interface LspDiagnostic {
  readonly severity?: number;
}

export interface EditorViewLike {
  readonly state: { readonly doc: { readonly lines: number; readonly length: number; toString(): string; line(n: number): { readonly from: number; readonly to: number; readonly length: number } } };
  readonly contentDOM: HTMLElement;
  readonly dom: HTMLElement;
  dispatch(spec: unknown): void;
  focus(): void;
  destroy(): void;
}

export interface PlaygroundWorkspace {
  readonly tlaView: EditorViewLike;
  readonly cfgView: EditorViewLike;
  readonly connect: (transport: LspTransport) => void;
  readonly disconnect: () => void;
  readonly isConnected: () => boolean;
  readonly getTla: () => string;
  readonly getCfg: () => string;
  readonly setDocs: (tla: string, cfg: string) => void;
  readonly setLiveHighlight: (payload: LiveStepPayload | null) => void;
}

export interface WorkspaceOptions {
  readonly tlaParent: HTMLElement;
  readonly cfgParent: HTMLElement;
  readonly initialTla: string;
  readonly initialCfg: string;
  readonly onTlaChange: () => void;
  readonly onCfgChange: () => void;
  readonly onRunCheck: () => void;
  readonly onRunCheckPlay: () => void;
  readonly onHoverAction: (name: string | null) => void;
  readonly onDiagnostics: (uri: string, diagnostics: ReadonlyArray<LspDiagnostic>) => void;
}

export interface TigerTlaEditor {
  readonly createPlaygroundWorkspace: (options: WorkspaceOptions) => PlaygroundWorkspace;
}

declare global {
  interface Window {
    TigerTlaEditor?: TigerTlaEditor;
  }
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

export class LegacyAssetError extends Error {
  readonly asset: string;
  constructor(asset: string, message: string, options?: { readonly cause?: unknown }) {
    super(`${asset}: ${message}`, options);
    this.asset = asset;
  }
}

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;

/** Runtime ES module import of a file served from site/public (never bundled). */
const importPublic = async (path: string): Promise<Record<string, unknown>> => {
  try {
    // Absolute URL on purpose: Vite dev rewrites root-relative dynamic imports
    // to `<path>?import`, which its public-dir middleware answers with a 500.
    const url = new URL(path, window.location.origin).href;
    const mod: unknown = await import(/* @vite-ignore */ url);
    if (!isRecord(mod)) throw new LegacyAssetError(path, "did not evaluate to a module namespace");
    return mod;
  } catch (error) {
    if (error instanceof LegacyAssetError) throw error;
    throw new LegacyAssetError(path, `could not be loaded (${error instanceof Error ? error.message : String(error)})`, {
      cause: error,
    });
  }
};

const isPreset = (value: unknown): value is Preset =>
  isRecord(value) &&
  typeof value.id === "string" &&
  typeof value.group === "string" &&
  typeof value.name === "string" &&
  typeof value.note === "string" &&
  typeof value.deadlock === "boolean" &&
  typeof value.symbolic === "boolean" &&
  typeof value.symmetry === "boolean" &&
  typeof value.tla === "string" &&
  typeof value.cfg === "string";

const isPresetGroup = (value: unknown): value is PresetGroup =>
  isRecord(value) && typeof value.id === "string" && typeof value.label === "string";

export const PRESETS_URL = "/presets.js";
export const BUS_URL = "/bus.js";
export const VISUALIZER_URL = "/visualizer.js";
export const EDITOR_BUNDLE_URL = "/editor.bundle.js";

/** Validates a `/presets.js` namespace. Exported for tests (they feed docs/presets.js). */
export const toPresetCatalog = (mod: Record<string, unknown>): PresetCatalog => {
  const { DEFAULT_PRESET_ID, PRESET_GROUPS, PRESETS } = mod;
  if (!Array.isArray(PRESETS) || !PRESETS.every(isPreset)) {
    throw new LegacyAssetError(PRESETS_URL, "PRESETS is not an array of { id, group, name, note, deadlock, symbolic, symmetry, tla, cfg }");
  }
  if (!Array.isArray(PRESET_GROUPS) || !PRESET_GROUPS.every(isPresetGroup)) {
    throw new LegacyAssetError(PRESETS_URL, "PRESET_GROUPS is not an array of { id, label }");
  }
  if (typeof DEFAULT_PRESET_ID !== "string" || !PRESETS.some((preset) => preset.id === DEFAULT_PRESET_ID)) {
    throw new LegacyAssetError(PRESETS_URL, "DEFAULT_PRESET_ID does not name a preset");
  }
  const groupIds = new Set(PRESET_GROUPS.map((group) => group.id));
  const orphan = PRESETS.find((preset) => !groupIds.has(preset.group));
  if (orphan !== undefined) throw new LegacyAssetError(PRESETS_URL, `preset ${orphan.id} names unknown group ${orphan.group}`);
  return { defaultPresetId: DEFAULT_PRESET_ID, groups: PRESET_GROUPS, presets: PRESETS };
};

export const loadPresetCatalog = async (): Promise<PresetCatalog> => toPresetCatalog(await importPublic(PRESETS_URL));

export const loadBusModule = async (): Promise<{ readonly createBus: () => Bus }> => {
  const mod = await importPublic(BUS_URL);
  if (typeof mod.createBus !== "function") throw new LegacyAssetError(BUS_URL, "createBus is not exported");
  return mod as unknown as { readonly createBus: () => Bus };
};

export const loadVisualizerModule = async (): Promise<VisualizerModule> => {
  const mod = await importPublic(VISUALIZER_URL);
  if (typeof mod.createVisualizer !== "function" || typeof mod.modelFromWasmResult !== "function") {
    throw new LegacyAssetError(VISUALIZER_URL, "createVisualizer / modelFromWasmResult are not exported");
  }
  return mod as unknown as VisualizerModule;
};

let editorBundle: Promise<TigerTlaEditor> | null = null;

/** Injects `/editor.bundle.js` once per document (it defines `window.TigerTlaEditor`). */
export const loadEditorBundle = (): Promise<TigerTlaEditor> => {
  const ready = (): TigerTlaEditor | null => {
    const api = window.TigerTlaEditor;
    return api !== undefined && typeof api.createPlaygroundWorkspace === "function" ? api : null;
  };
  const existing = ready();
  if (existing !== null) return Promise.resolve(existing);
  if (editorBundle !== null) return editorBundle;
  const loading = new Promise<TigerTlaEditor>((resolve, reject) => {
    const script = document.createElement("script");
    script.src = EDITOR_BUNDLE_URL;
    script.async = true;
    script.dataset.tigerEditor = "";
    script.addEventListener("load", () => {
      const api = ready();
      if (api === null) {
        reject(new LegacyAssetError(EDITOR_BUNDLE_URL, "loaded but did not define window.TigerTlaEditor.createPlaygroundWorkspace"));
      } else {
        resolve(api);
      }
    });
    script.addEventListener("error", () => {
      reject(new LegacyAssetError(EDITOR_BUNDLE_URL, "could not be downloaded"));
    });
    document.head.append(script);
  });
  // A failed load must be retryable on the next mount, not cached forever.
  editorBundle = loading.catch((error: unknown) => {
    editorBundle = null;
    document.querySelector("script[data-tiger-editor]")?.remove();
    throw error;
  });
  return editorBundle;
};
