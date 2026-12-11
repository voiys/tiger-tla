/**
 * FROZEN shared contracts for the tiger-tla site (owned by P-01).
 *
 * Sections 1–8 are the exact interfaces from DESIGN_SPEC.md §3.3. Section 9
 * adds the shared route grammar (used by BOTH the Edge Worker and the Foldkit
 * client router so they can never disagree) and section 10 the Edge module
 * signatures that src/worker.ts dispatches to. Wave 3 workers consume these
 * types; they never edit this file.
 */
// Worker-only types come from the MODULE form of @cloudflare/workers-types on
// purpose: tsconfig does not load its ambient globals, whose HTMLRewriter
// `Element`/`Text`/`Comment` interfaces merge into the DOM ones and break
// `el.append(...)`, `prepend`, `before` and `after` in every page.
import type { ExecutionContext, KVNamespace } from "@cloudflare/workers-types";
import * as Schema from "effect/Schema";

// ============================================================================
// 1. Bilingual [ TLA+ <-> Plain English ] Line-Locked Spec Contract
// ============================================================================

export type BilingualLineRole =
  | "header"
  | "extends"
  | "comment"
  | "constant"
  | "variables"
  | "init"
  | "action_header"
  | "guard"
  | "update"
  | "frame"
  | "next"
  | "spec"
  | "invariant"
  | "property"
  | "pluscal"
  | "blank"
  | "footer";

export type SpecMode = "tla" | "en";

export interface BilingualLine {
  /** 1-based line number matching TLA+ source line index + 1 */
  readonly line: number;
  /** Semantic role driving syntax/pill styling in both TLA+ and Plain English modes */
  readonly role: BilingualLineRole;
  /** Exact TLA+ line (no trailing newline) */
  readonly tla: string;
  /** 1:1 line-aligned Plain English counterpart (no trailing newline) */
  readonly en: string;
  /** Optional action/operator name for bidirectional hover/step sync (e.g. "AliceChecks") */
  readonly actionTag?: string;
  /** Variables read or mutated on this line (for changedVars live highlight) */
  readonly vars?: ReadonlyArray<string>;
  /** Invariant or temporal property name defined on this line (for violatedName flash) */
  readonly ruleName?: string;
}

export interface BilingualSpec {
  readonly id: string;
  readonly moduleName: string;
  readonly title: string;
  readonly summary: string;
  /** Strict invariant enforced by tests: lines.length === tla.split("\n").length */
  readonly lines: ReadonlyArray<BilingualLine>;
  readonly cfg: string;
  readonly checkOptions: {
    readonly deadlock: boolean;
    readonly symbolic?: boolean;
    readonly symmetry?: boolean;
  };
}

// ============================================================================
// 2. Interactive 8-Chapter Curriculum Contract
// ============================================================================

export type LearnChapterSlug =
  | "01-states"
  | "02-nondeterminism"
  | "03-invariants"
  | "04-sets-functions"
  | "05-deadlock"
  | "06-liveness"
  | "07-protocols"
  | "08-closing-the-loop";

export interface LearnPredictionCheckpoint {
  readonly prompt: string;
  readonly options: ReadonlyArray<{
    readonly id: string;
    readonly label: string;
    readonly correct: boolean;
    readonly explanation: string;
  }>;
}

export interface LearnChallengeSpec {
  readonly goal: string;
  readonly hint: string;
  /** Drop-in fixed TLA+ used by the 1-click "Apply fix" button (Svelte 5 escape hatch) */
  readonly solutionTla: string;
  readonly solutionCfg?: string;
  /** Pure predicate verified against live WASM result + current source */
  readonly verify: (result: WasmCheckResult, tla: string, cfg: string) => {
    readonly passed: boolean;
    readonly feedback: string;
  };
}

export interface ToyActionEvent {
  readonly actionTag: string;
  readonly nextStateIndex?: number;
}

export interface ToyMountContext {
  readonly spec: BilingualSpec;
  readonly wasmResult: WasmCheckResult | null;
  readonly activeStep: number;
  readonly activeAction: string | null;
  readonly highlightedAction: string | null;
  readonly onFireAction: (actionTag: string) => void;
  readonly onHoverAction: (actionTag: string | null) => void;
  readonly onSelectStep: (stepIndex: number) => void;
}

export interface ToyController {
  readonly update: (next: Partial<ToyMountContext>) => void;
  readonly destroy: () => void;
}

export interface LearnChapterDef {
  readonly index: 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8;
  readonly slug: LearnChapterSlug;
  readonly title: string;
  readonly subtitle: string;
  readonly estimatedMinutes: number;
  readonly toyName: string;
  readonly prerequisites: ReadonlyArray<LearnChapterSlug>;
  readonly conceptsIntroduced: ReadonlyArray<string>;
  readonly directAnswerLead: string;
  readonly narrativeSections: ReadonlyArray<{
    readonly heading: string;
    readonly paragraphs: ReadonlyArray<string>;
    readonly callout?: { readonly kind: "tip" | "pitfall" | "note"; readonly text: string };
  }>;
  readonly prediction: LearnPredictionCheckpoint;
  readonly starterSpec: BilingualSpec;
  readonly fixedSpec: BilingualSpec;
  readonly challenge: LearnChallengeSpec;
  readonly relatedPresetIds: ReadonlyArray<string>;
  readonly cliBridgeCommand: string;
  /** Mounts the chapter's interactive physical toy with spring physics */
  readonly mountToy: (host: HTMLElement, ctx: ToyMountContext) => ToyController;
}

// ============================================================================
// 3. Diátaxis Documentation & CLI Reference Contract
// ============================================================================

export type DocQuadrant = "tutorials" | "guides" | "reference" | "explanation";

export interface DocSection {
  readonly id: string;
  readonly heading: string;
  readonly bodyMarkdown: string;
}

export interface DocEntry {
  readonly quadrant: DocQuadrant;
  readonly slug: string;
  readonly path: `/docs/${DocQuadrant}/${string}`;
  readonly title: string;
  readonly description: string;
  /** 40-60 word self-contained AEO/GEO Direct Answer lead rendered first */
  readonly directAnswer: string;
  readonly keywords: ReadonlyArray<string>;
  readonly order: number;
  readonly sections: ReadonlyArray<DocSection>;
  readonly markdown: string;
  readonly relatedPaths?: ReadonlyArray<string>;
}

export interface CliFlagDef {
  readonly flag: string;
  readonly arg?: string;
  readonly category: "core" | "trace" | "storage" | "proof" | "output" | "compat";
  readonly summary: string;
  readonly example: string;
}

export interface ExitCodeEntry {
  readonly code: number;
  readonly name: string;
  readonly meaning: string;
}

// ============================================================================
// 4. Share API & KV Persistence Contract (Effect v4 Schema)
// ============================================================================

export const SHARE_LIMITS = {
  MAX_RAW_BODY_BYTES: 96 * 1024,
  MAX_SPEC_BYTES: 64 * 1024,
  MAX_CFG_BYTES: 16 * 1024,
  MAX_TITLE_CHARS: 120,
  ID_PATTERN: /^[A-Za-z0-9_-]{8,16}$/,
} as const;

export const ShareFlagsSchema = Schema.Struct({
  deadlock: Schema.Boolean,
  symbolic: Schema.Boolean,
  symmetry: Schema.Boolean,
});
export type ShareFlags = typeof ShareFlagsSchema.Type;

export const ShareCreateInputSchema = Schema.Struct({
  title: Schema.optional(Schema.String),
  spec: Schema.String,
  cfg: Schema.String,
  flags: Schema.optional(ShareFlagsSchema),
  presetId: Schema.optional(Schema.String),
});
export type ShareCreateInput = typeof ShareCreateInputSchema.Type;

export const ShareRecordSchema = Schema.Struct({
  id: Schema.String,
  title: Schema.String,
  spec: Schema.String,
  cfg: Schema.String,
  flags: ShareFlagsSchema,
  presetId: Schema.optional(Schema.String),
  createdAt: Schema.String,
});
export type ShareRecord = typeof ShareRecordSchema.Type;

export interface ShareCreateResponse {
  readonly id: string;
  readonly url: string;
  readonly ogUrl: string;
  readonly createdAt: string;
}

// ============================================================================
// 5. Edge OG PNG & SEO/AEO Metadata Contract
// ============================================================================

export type OgCardKind = "landing" | "learn" | "chapter" | "docs" | "playground" | "share";

export interface OgCardSpec {
  readonly kind: OgCardKind;
  readonly eyebrow: string;
  readonly title: string;
  readonly subtitle: string;
  readonly badge?: { readonly label: string; readonly tone: "vermilion" | "green" | "ink" };
  /** Up to 8 lines of TLA+ code rendered in the right editorial frame */
  readonly codePreviewLines?: ReadonlyArray<string>;
  readonly stats?: ReadonlyArray<{ readonly label: string; readonly value: string }>;
}

export interface RouteMeta {
  readonly status: 200 | 404;
  readonly canonicalPath: string;
  readonly title: string;
  readonly description: string;
  readonly ogType: "website" | "article";
  readonly ogImagePath: string;
  readonly markdownAlternatePath?: string;
  readonly jsonLd: Readonly<Record<string, unknown>>;
  /** Optional BreadcrumbList JSON-LD emitted alongside the primary entity */
  readonly breadcrumbJsonLd?: Readonly<Record<string, unknown>>;
  /** Clean semantic HTML rendered inside <div id="root"> before JS boots (AR-READ-01) */
  readonly semanticFallbackHtml: string;
  /** Optional embedded initial ShareRecord for /p/:id */
  readonly initialShare?: ShareRecord;
}

// ============================================================================
// 6. WASM Checker & Visualizer Contract
// ============================================================================

export type WasmCheckStatus =
  | "ok"
  | "invariant"
  | "deadlock"
  | "property"
  | "action_property"
  | "assumption"
  | "assertion"
  | "tautology"
  | "parse_error"
  | "config_error"
  | "runtime_error";

export interface WasmCsrGraph {
  readonly state_count: number;
  readonly init_indices: ReadonlyArray<number>;
  readonly offsets: ReadonlyArray<number>;
  readonly edges: ReadonlyArray<number>;
  readonly edge_acts: ReadonlyArray<number>;
  readonly parent: ReadonlyArray<number>;
  readonly level: ReadonlyArray<number>;
  readonly in_act: ReadonlyArray<number>;
}

export interface WasmCheckResult {
  readonly status: WasmCheckStatus;
  readonly exit_code: number;
  readonly generated?: number;
  readonly distinct?: number;
  readonly depth?: number;
  readonly violated_name?: string;
  readonly trace_text?: string;
  readonly message?: string;
  readonly symbolic_active?: boolean;
  readonly symbolic_proved?: boolean;
  readonly symbolic_k?: number;
  readonly auto_sym_active?: boolean;
  readonly auto_sym_blocks?: number;
  readonly auto_sym_elems?: number;
  readonly auto_sym_fallback?: string;
  readonly vars?: ReadonlyArray<string>;
  readonly actions?: ReadonlyArray<string>;
  readonly states_text?: ReadonlyArray<string>;
  readonly graph?: WasmCsrGraph;
  readonly level_counts?: ReadonlyArray<number>;
  readonly elapsed_ms: number;
  readonly translated_pluscal?: boolean;
}

export interface WasmCheckRequest {
  readonly tla: string;
  readonly cfg: string;
  readonly deadlock: boolean;
  readonly symbolic?: boolean;
  readonly symmetry?: boolean;
  readonly graph?: boolean;
}

export interface WasmClient {
  readonly whenReady: () => Promise<{ readonly bytes: number }>;
  readonly check: (req: WasmCheckRequest) => Promise<WasmCheckResult>;
  readonly sendLsp: (jsonRpcPayload: string) => void;
  readonly resetLsp: () => void;
  readonly onLspMessage: (listener: (jsonRpcPayload: string) => void) => () => void;
  readonly dispose: () => void;
}

// ============================================================================
// 7. Site Router & PageView Contract (Zero-Conflict Page Mounting)
// ============================================================================

export type SiteRoute =
  | { readonly _tag: "Home" }
  | { readonly _tag: "LearnIndex" }
  | { readonly _tag: "LearnChapter"; readonly slug: string }
  | { readonly _tag: "DocsIndex" }
  | { readonly _tag: "DocsArticle"; readonly quadrant: DocQuadrant; readonly slug: string }
  | { readonly _tag: "Playground"; readonly presetId?: string }
  | { readonly _tag: "SharedPlayground"; readonly id: string }
  | { readonly _tag: "NotFound"; readonly path: string };

export type ThemeMode = "light" | "dark";

export interface PageContext {
  readonly route: SiteRoute;
  readonly theme: ThemeMode;
  readonly wasm: WasmClient;
  readonly navigate: (href: string) => void;
  readonly setTheme: (theme: ThemeMode) => void;
  readonly openSearch: () => void;
  readonly onThemeChange: (listener: (theme: ThemeMode) => void) => () => void;
}

export interface PageMountHandle {
  readonly updateRoute?: (route: SiteRoute) => void;
  readonly dispose: () => void;
}

export interface PageView {
  readonly id: "landing" | "learn" | "docs" | "playground";
  readonly mount: (container: HTMLElement, ctx: PageContext) => PageMountHandle;
}

// ============================================================================
// 8. Cloudflare Worker Environment Bindings
// ============================================================================

/**
 * The static-assets binding (workerd's `Fetcher`), typed with the DOM
 * `Request`/`Response` the whole site compiles against. Pass a `Request`, a
 * URL string or a `URL`; read the `Response` like any other.
 */
export interface AssetsFetcher {
  fetch(input: Request | string | URL, init?: RequestInit): Promise<Response>;
}

export interface WorkerEnv {
  readonly ASSETS: AssetsFetcher;
  readonly SHARES_KV: KVNamespace;
  readonly SITE_ORIGIN?: string;
}

// ============================================================================
// 9. Shared Route Grammar (Edge Worker + Foldkit client router)
// ============================================================================

export const SITE_VERSION = "0.11.1" as const;
export const GITHUB_REPO_URL = "https://github.com/voiys/tiger-tla" as const;
export const THEME_STORAGE_KEY = "tiger-tla-theme" as const;

export const LEARN_CHAPTER_SLUGS: ReadonlyArray<LearnChapterSlug> = [
  "01-states",
  "02-nondeterminism",
  "03-invariants",
  "04-sets-functions",
  "05-deadlock",
  "06-liveness",
  "07-protocols",
  "08-closing-the-loop",
];

export const DOC_QUADRANTS: ReadonlyArray<DocQuadrant> = ["tutorials", "guides", "reference", "explanation"];

export const isLearnChapterSlug = (value: string): value is LearnChapterSlug =>
  (LEARN_CHAPTER_SLUGS as ReadonlyArray<string>).includes(value);

export const isDocQuadrant = (value: string): value is DocQuadrant =>
  (DOC_QUADRANTS as ReadonlyArray<string>).includes(value);

/** Doc slugs and preset ids: lowercase kebab-case only (no dots, so never a file path). */
const SLUG_PATTERN = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
const PRESET_ID_PATTERN = /^[A-Za-z0-9_-]{1,64}$/;

/** Collapses duplicate slashes and strips a trailing slash (except for "/"). */
export const normalizeSitePath = (pathname: string): string => {
  const collapsed = pathname.replace(/\/{2,}/g, "/");
  const trimmed = collapsed.length > 1 ? collapsed.replace(/\/+$/, "") : collapsed;
  return trimmed === "" ? "/" : trimmed;
};

const readPresetParam = (search: string | undefined): string | undefined => {
  if (search === undefined || search === "") return undefined;
  const value = new URLSearchParams(search.startsWith("?") ? search.slice(1) : search).get("preset");
  return value !== null && PRESET_ID_PATTERN.test(value) ? value : undefined;
};

/**
 * Parses an HTML page path into a SiteRoute. Pure and DOM-free: the Edge Worker
 * uses it for meta/status decisions and the Foldkit router uses it for client
 * navigation, so both always agree. Learn slugs are validated against the
 * closed chapter set; doc slugs are only shape-checked (DOCS_CATALOG decides
 * existence). Anything else, including `*.md` mirrors, is NotFound.
 */
export const parseSitePath = (pathname: string, search?: string): SiteRoute => {
  const path = normalizeSitePath(pathname);
  const segments = path === "/" ? [] : path.slice(1).split("/");
  const [first, second, third, ...rest] = segments;

  if (first === undefined) return { _tag: "Home" };
  if (first === "learn") {
    if (second === undefined) return { _tag: "LearnIndex" };
    if (third === undefined && isLearnChapterSlug(second)) return { _tag: "LearnChapter", slug: second };
  }
  if (first === "docs") {
    if (second === undefined) return { _tag: "DocsIndex" };
    if (third !== undefined && rest.length === 0 && isDocQuadrant(second) && SLUG_PATTERN.test(third)) {
      return { _tag: "DocsArticle", quadrant: second, slug: third };
    }
  }
  if (first === "playground" && second === undefined) {
    const presetId = readPresetParam(search);
    return presetId === undefined ? { _tag: "Playground" } : { _tag: "Playground", presetId };
  }
  if (first === "p" && second !== undefined && third === undefined && SHARE_LIMITS.ID_PATTERN.test(second)) {
    return { _tag: "SharedPlayground", id: second };
  }
  return { _tag: "NotFound", path };
};

/** Canonical HTML path for a route (Playground keeps `?preset=` so it round-trips). */
export const sitePathFor = (route: SiteRoute): string => {
  switch (route._tag) {
    case "Home":
      return "/";
    case "LearnIndex":
      return "/learn";
    case "LearnChapter":
      return `/learn/${route.slug}`;
    case "DocsIndex":
      return "/docs";
    case "DocsArticle":
      return `/docs/${route.quadrant}/${route.slug}`;
    case "Playground":
      return route.presetId === undefined ? "/playground" : `/playground?preset=${encodeURIComponent(route.presetId)}`;
    case "SharedPlayground":
      return `/p/${route.id}`;
    case "NotFound":
      return route.path;
  }
};

/** Explicit Markdown mirror path for a route (`/index.md`, `/learn/01-states.md`, ...), or null. */
export const markdownPathFor = (route: SiteRoute): string | null => {
  switch (route._tag) {
    case "Home":
      return "/index.md";
    case "LearnIndex":
      return "/learn.md";
    case "LearnChapter":
      return `/learn/${route.slug}.md`;
    case "DocsIndex":
      return "/docs.md";
    case "DocsArticle":
      return `/docs/${route.quadrant}/${route.slug}.md`;
    case "Playground":
      return "/playground.md";
    case "SharedPlayground":
    case "NotFound":
      return null;
  }
};

/** Inverse of markdownPathFor: `/learn/01-states.md` -> LearnChapter. Null when not a mirror. */
export const parseMarkdownPath = (pathname: string): SiteRoute | null => {
  const path = normalizeSitePath(pathname);
  if (path === "/index.md") return { _tag: "Home" };
  if (!path.endsWith(".md")) return null;
  const route = parseSitePath(path.slice(0, -".md".length));
  switch (route._tag) {
    case "LearnIndex":
    case "LearnChapter":
    case "DocsIndex":
    case "DocsArticle":
      return route;
    case "Playground":
      return route.presetId === undefined ? route : { _tag: "Playground" };
    default:
      return null;
  }
};

/** Which PageView owns a route (null = rendered by the shell itself, i.e. NotFound). */
export const pageIdForRoute = (route: SiteRoute): PageView["id"] | null => {
  switch (route._tag) {
    case "Home":
      return "landing";
    case "LearnIndex":
    case "LearnChapter":
      return "learn";
    case "DocsIndex":
    case "DocsArticle":
      return "docs";
    case "Playground":
    case "SharedPlayground":
      return "playground";
    case "NotFound":
      return null;
  }
};

/**
 * True for paths the client router may handle without a full page load.
 * Files (`/skill.md`, `/llms.txt`, `/tiger-tla.wasm`), `/api/*` and `/og/*`
 * always go to the network.
 */
export const isClientRoutablePath = (pathname: string): boolean => {
  const path = normalizeSitePath(pathname);
  if (path.startsWith("/api/") || path === "/api" || path.startsWith("/og/")) return false;
  const lastSegment = path.slice(path.lastIndexOf("/") + 1);
  return !lastSegment.includes(".");
};

// ============================================================================
// 10. Edge Worker Module Contracts (src/worker.ts -> P-05 / P-06 modules)
// ============================================================================

/** Per-request context handed from src/worker.ts to every Edge module. */
export interface EdgeContext {
  readonly request: Request;
  readonly url: URL;
  readonly env: WorkerEnv;
  readonly ctx: ExecutionContext;
  /** Public origin without trailing slash: env.SITE_ORIGIN in prod, the request origin in dev. */
  readonly origin: string;
}

/** P-05 `src/server/share.ts` */
export type HandleSharePost = (edge: EdgeContext) => Promise<Response>;
export type HandleShareGet = (edge: EdgeContext, id: string) => Promise<Response>;
export type GetShareRecord = (env: WorkerEnv, id: string) => Promise<ShareRecord | null>;

/** P-06 `src/server/og.ts`: owns every `/og/*` path, returns its own 404s. */
export type HandleOgRequest = (edge: EdgeContext) => Promise<Response>;

/** P-06 `src/server/seo.ts` */
export type ResolveRouteMeta = (edge: EdgeContext, route: SiteRoute) => Promise<RouteMeta>;
export type InjectEdgeMeta = (shellHtml: string, meta: RouteMeta, origin: string) => string;
export type RenderRobotsTxt = (origin: string) => string;
export type RenderSitemapXml = (origin: string) => string;

/** P-06 `src/server/markdown.ts` */
export type WantsMarkdown = (request: Request) => boolean;
/** Returns the Markdown body for a route (200) or a Markdown 404; src/worker.ts adds `Vary: Accept`. */
export type HandleMarkdownRoute = (edge: EdgeContext, route: SiteRoute) => Promise<Response>;

/** P-06 `src/content/agent/index.ts` */
export type BuildAgentText = (origin: string) => string;

// ============================================================================
// 11. Client module contracts (src/router.ts -> P-04b)
// ============================================================================

/** P-04b `src/pages/docs/index.ts`: opens the global ⌘K palette (docs, chapters, all presets). */
export type OpenGlobalSearch = (ctx: PageContext) => void;

/**
 * window CustomEvents from mounted pages to the root router. Pages normally go
 * through PageContext (`navigate`, `setTheme`, `openSearch`), which dispatches
 * these; `setPageTitle` below is the one helper with no PageContext method.
 */
export const SITE_EVENTS = {
  NAVIGATE: "tiger:navigate",
  SET_THEME: "tiger:set-theme",
  OPEN_SEARCH: "tiger:open-search",
  SET_TITLE: "tiger:set-title",
} as const;

export interface SiteEventMap {
  readonly "tiger:navigate": CustomEvent<{ readonly href: string }>;
  readonly "tiger:set-theme": CustomEvent<{ readonly theme: ThemeMode }>;
  readonly "tiger:open-search": CustomEvent<null>;
  readonly "tiger:set-title": CustomEvent<{ readonly title: string; readonly path: string }>;
}

/**
 * The ONE place `<title>` text is built. The Edge (P-06 resolveRouteMeta) and
 * the client (router fallback + pages calling setPageTitle) both use it, so a
 * cold load and a client navigation to the same URL show the same title.
 * Data-backed routes pass the human title of what they show (chapter, doc,
 * preset, share); `fallbackTitleForRoute` covers the no-data case.
 */
export const SITE_TITLES = {
  home: "tiger-tla — a fast TLA+ model checker",
  learnIndex: "Learn TLA+ interactively — tiger-tla",
  chapter: (chapterTitle: string): string => `${chapterTitle} — Learn TLA+ — tiger-tla`,
  docsIndex: "Documentation — tiger-tla",
  doc: (docTitle: string): string => `${docTitle} — tiger-tla docs`,
  playground: "Playground — tiger-tla",
  preset: (presetTitle: string): string => `${presetTitle} — Playground — tiger-tla`,
  share: (shareTitle: string): string => `${shareTitle} — tiger-tla playground`,
  notFound: "Page not found — tiger-tla",
} as const;

const DOC_QUADRANT_LABEL: Readonly<Record<DocQuadrant, string>> = {
  tutorials: "Tutorials",
  guides: "Guides",
  reference: "Reference",
  explanation: "Explanation",
};

const humanizeSlug = (slug: string): string => {
  const text = slug.replace(/^\d+-/, "").split("-").filter((word) => word !== "").join(" ");
  return text.charAt(0).toUpperCase() + text.slice(1);
};

/**
 * Title from the route alone. The router shows it right after a client
 * navigation (until the page calls setPageTitle); the Edge uses it when it has
 * no data for the route either.
 */
export const fallbackTitleForRoute = (route: SiteRoute): string => {
  switch (route._tag) {
    case "Home":
      return SITE_TITLES.home;
    case "LearnIndex":
      return SITE_TITLES.learnIndex;
    case "LearnChapter":
      return SITE_TITLES.chapter(`Chapter ${Number.parseInt(route.slug, 10)}: ${humanizeSlug(route.slug)}`);
    case "DocsIndex":
      return SITE_TITLES.docsIndex;
    case "DocsArticle":
      return SITE_TITLES.doc(`${humanizeSlug(route.slug)} (${DOC_QUADRANT_LABEL[route.quadrant]})`);
    case "Playground":
      return route.presetId === undefined ? SITE_TITLES.playground : SITE_TITLES.preset(route.presetId);
    case "SharedPlayground":
      return SITE_TITLES.share(`Shared spec ${route.id}`);
    case "NotFound":
      return SITE_TITLES.notFound;
  }
};

/**
 * Refines `document.title` for the page on screen. The Edge already sets the
 * precise title on a full load; after client navigation the router shows
 * `fallbackTitleForRoute` until the page calls this. Pass the complete title,
 * built with SITE_TITLES so it matches the Edge's. Ignored when the user has
 * navigated away from `window.location.pathname` by the time it arrives.
 * Never set `document.title` directly: Foldkit re-applies the router's title.
 */
export const setPageTitle = (title: string): void => {
  window.dispatchEvent(
    new CustomEvent(SITE_EVENTS.SET_TITLE, { detail: { title, path: window.location.pathname } }),
  );
};

/**
 * index.html markers that injectEdgeMeta replaces. The head block between
 * HEAD_START/HEAD_END holds the default title/meta; ROOT_FALLBACK sits inside
 * <div id="root"> and is replaced by RouteMeta.semanticFallbackHtml.
 */
export const SHELL_MARKERS = {
  HEAD_START: "<!--tiger:head:start-->",
  HEAD_END: "<!--tiger:head:end-->",
  ROOT_FALLBACK: "<!--tiger:root-->",
} as const;
