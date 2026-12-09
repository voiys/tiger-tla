/**
 * Root Foldkit application (owned by P-01): editorial shell (header, mobile
 * drawer, footer), URL routing, theme persistence, ⌘K, View Transitions and the
 * keyed page host that mounts each Wave 3 `PageView`. Wave 3 never edits this.
 *
 * Page lifecycle (DESIGN_SPEC §3.2)
 * - The page host is ONE keyed `<main id="page-host">` whose key is the page id
 *   (`page:landing|learn|docs|playground|not-found`). A key change makes the
 *   differ replace the element: the old element's `MountActivePage` releases
 *   (old page `dispose()`), the new one acquires (new page `mount()`), both
 *   synchronously inside the render, so the swap lands inside the View
 *   Transition when the page chunk is already loaded.
 * - A route change that keeps the page id (e.g. /learn -> /learn/03-invariants)
 *   keeps the element and calls `PageMountHandle.updateRoute(route)`; a page
 *   without `updateRoute` is disposed and re-mounted in place instead.
 * - Every mount gets a fresh `<div class="page-root" id="tiger-page-N">` inside
 *   a router-owned `.page-slot`. Pages hand that container to their own
 *   `Runtime.makeElement` + `Runtime.embed`; Foldkit replaces the container on
 *   boot and restores it asynchronously on dispose, so the router removes the
 *   whole slot instead of waiting.
 * - Page modules are lazy chunks, preloaded before `pushState`. A chunk that
 *   fails to load during a client navigation falls back to a full page load
 *   (recovers from stale chunks after a deploy); a page whose `mount()` throws
 *   renders a visible error panel and logs the error. Nothing is swallowed.
 *
 * Route grammar comes from `parseSitePath` in contracts.ts, the same function
 * the Edge Worker uses, so client and Edge can never disagree about a URL.
 */
import * as Effect from "effect/Effect";
import * as Option from "effect/Option";
import * as Schema from "effect/Schema";
import { Command, Dom, Mount, Runtime, Subscription, type Update } from "foldkit";
import type { Document, Html, HtmlBuilder } from "foldkit/html";
import { defineMessageUnion } from "foldkit/message";
import { UrlRequest, load, pushUrl, replaceUrl } from "foldkit/navigation";
import { defineRouteUnion } from "foldkit/route";
import { modifyFields } from "foldkit/struct";
import { Url, toString as urlToString } from "foldkit/url";

import {
  SITE_EVENTS,
  SITE_TITLES,
  THEME_STORAGE_KEY,
  fallbackTitleForRoute,
  isClientRoutablePath,
  normalizeSitePath,
  pageIdForRoute,
  parseSitePath,
  sitePathFor,
  type OpenGlobalSearch,
  type PageContext,
  type PageMountHandle,
  type PageView,
  type SiteEventMap,
  type SiteRoute,
  type ThemeMode,
  type WasmClient,
} from "./contracts.ts";
import { notFoundView, siteFooterView, siteHeaderView } from "./layout.ts";
import { leaseWasmClient } from "./wasm/client.ts";

// ============================================================================
// Route
// ============================================================================

const DocQuadrantSchema = Schema.Literals(["tutorials", "guides", "reference", "explanation"]);
const ThemeModeSchema = Schema.Literals(["light", "dark"]);

/** Schema-validated mirror of `SiteRoute` (same tags and fields). */
export const AppRoute = defineRouteUnion({
  Home: {},
  LearnIndex: {},
  LearnChapter: { slug: Schema.String },
  DocsIndex: {},
  DocsArticle: { quadrant: DocQuadrantSchema, slug: Schema.String },
  Playground: { presetId: Schema.optional(Schema.String) },
  SharedPlayground: { id: Schema.String },
  NotFound: { path: Schema.String },
});
export type AppRoute = typeof AppRoute.Type;

export const toAppRoute = (route: SiteRoute): AppRoute => {
  switch (route._tag) {
    case "Home":
      return AppRoute.Home();
    case "LearnIndex":
      return AppRoute.LearnIndex();
    case "LearnChapter":
      return AppRoute.LearnChapter({ slug: route.slug });
    case "DocsIndex":
      return AppRoute.DocsIndex();
    case "DocsArticle":
      return AppRoute.DocsArticle({ quadrant: route.quadrant, slug: route.slug });
    case "Playground":
      return route.presetId === undefined ? AppRoute.Playground({}) : AppRoute.Playground({ presetId: route.presetId });
    case "SharedPlayground":
      return AppRoute.SharedPlayground({ id: route.id });
    case "NotFound":
      return AppRoute.NotFound({ path: route.path });
  }
};

export const toSiteRoute = (route: AppRoute): SiteRoute => route;

const searchOf = (url: Url): string =>
  Option.match(url.search, { onNone: () => "", onSome: (search) => `?${search}` });

const urlToAppRoute = (url: Url): AppRoute => toAppRoute(parseSitePath(url.pathname, searchOf(url)));

/** Identity of a route (path + the query params the grammar keeps). */
const routeKey = (route: SiteRoute): string => sitePathFor(route);

/** Pathname only (drops `?preset=`), for comparing against `location.pathname`. */
const routePathname = (route: SiteRoute): string => {
  const path = sitePathFor(route);
  const queryStart = path.indexOf("?");
  return queryStart === -1 ? path : path.slice(0, queryStart);
};

/** Key of the `<main id="page-host">` element: one per PageView (plus not-found). */
export const pageInstanceKey = (route: SiteRoute): string => `page:${pageIdForRoute(route) ?? "not-found"}`;

// ============================================================================
// Theme store (document is the source of truth before boot; the Model after)
// ============================================================================

const THEME_COLOR: Readonly<Record<ThemeMode, string>> = { dark: "#121211", light: "#f4ebda" };
const themeListeners = new Set<(theme: ThemeMode) => void>();
let activeTheme: ThemeMode | null = null;

const readDocumentTheme = (): ThemeMode => (document.documentElement.dataset.theme === "light" ? "light" : "dark");

const currentTheme = (): ThemeMode => {
  activeTheme ??= readDocumentTheme();
  return activeTheme;
};

const syncThemeColor = (theme: ThemeMode): void => {
  document.querySelector('meta[name="theme-color"]')?.setAttribute("content", THEME_COLOR[theme]);
};

/** Applies + persists a theme and notifies `PageContext.onThemeChange` listeners. */
const applyTheme = (theme: ThemeMode): void => {
  const root = document.documentElement;
  if (root.dataset.theme !== theme) root.dataset.theme = theme;
  syncThemeColor(theme);
  try {
    localStorage.setItem(THEME_STORAGE_KEY, theme);
  } catch (error) {
    console.warn("[tiger-tla] theme applied but not persisted (localStorage unavailable):", error);
  }
  if (theme === currentTheme()) return;
  activeTheme = theme;
  for (const listener of [...themeListeners]) {
    try {
      listener(theme);
    } catch (error) {
      console.error("[tiger-tla] onThemeChange listener threw:", error);
    }
  }
};

// ============================================================================
// Page → router requests (window CustomEvents, see SITE_EVENTS in contracts.ts)
// ============================================================================

const dispatchSiteEvent = <Type extends keyof SiteEventMap>(type: Type, detail: SiteEventMap[Type]["detail"]): void => {
  window.dispatchEvent(new CustomEvent(type, { detail }));
};

const requestNavigation = (href: string): void => dispatchSiteEvent(SITE_EVENTS.NAVIGATE, { href });
const requestTheme = (theme: ThemeMode): void => dispatchSiteEvent(SITE_EVENTS.SET_THEME, { theme });
const requestSearch = (): void => dispatchSiteEvent(SITE_EVENTS.OPEN_SEARCH, null);

// ============================================================================
// Page modules (lazy chunks, named exports — see DESIGN_SPEC §3.1)
// ============================================================================

type PageId = PageView["id"];

const PAGE_LOADERS: { readonly [Id in PageId]: () => Promise<PageView> } = {
  landing: async () => (await import("./pages/landing/index.ts")).landingPage,
  learn: async () => (await import("./pages/learn/index.ts")).learnPage,
  docs: async () => (await import("./pages/docs/index.ts")).docsPage,
  playground: async () => (await import("./pages/playground/index.ts")).playgroundPage,
};

const PAGE_EXPORTS: { readonly [Id in PageId]: string } = {
  landing: "landingPage",
  learn: "learnPage",
  docs: "docsPage",
  playground: "playgroundPage",
};

const loadedPages = new Map<PageId, PageView>();
const pendingPages = new Map<PageId, Promise<PageView>>();

/** Loads a page chunk once. A failed load is not cached: the next call retries. */
const loadPage = (id: PageId): Promise<PageView> => {
  const loaded = loadedPages.get(id);
  if (loaded !== undefined) return Promise.resolve(loaded);
  const pending = pendingPages.get(id);
  if (pending !== undefined) return pending;
  const promise = PAGE_LOADERS[id]().then(
    (page) => {
      pendingPages.delete(id);
      if (page === undefined || page.id !== id) {
        throw new Error(`src/pages/${id}/index.ts must export \`${PAGE_EXPORTS[id]}\`: a PageView with id "${id}"`);
      }
      loadedPages.set(id, page);
      return page;
    },
    (error: unknown) => {
      pendingPages.delete(id);
      throw error;
    },
  );
  pendingPages.set(id, promise);
  return promise;
};

/** Starts fetching the chunk for a path (entry.ts calls this before booting). */
export const preloadPageFor = (pathname: string, search: string): void => {
  const id = pageIdForRoute(parseSitePath(pathname, search));
  if (id === null || loadedPages.has(id)) return;
  loadPage(id).catch((error: unknown) => {
    console.error(`[tiger-tla] could not preload the ${id} page module:`, error);
  });
};

// ============================================================================
// Page host
// ============================================================================

const LOADING_INDICATOR_DELAY_MS = 150;
const NAVIGATING_INDICATOR_DELAY_MS = 120;

let pageSequence = 0;

class PageSession {
  readonly pageId: PageId;
  private route: SiteRoute;
  private readonly slot: HTMLDivElement;
  private handle: PageMountHandle | null = null;
  private lease: WasmClient | null = null;
  private readonly cleanups = new Set<() => void>();
  private loadingTimer: ReturnType<typeof setTimeout> | undefined;
  private disposed = false;

  constructor(host: HTMLElement, pageId: PageId, route: SiteRoute) {
    this.pageId = pageId;
    this.route = route;
    this.slot = document.createElement("div");
    this.slot.className = "page-slot";
    this.slot.dataset.page = pageId;
    host.append(this.slot);
    const loaded = loadedPages.get(pageId);
    if (loaded !== undefined) this.mountPage(loaded);
    else this.loadThenMount();
  }

  updateRoute(route: SiteRoute): void {
    if (this.disposed || routeKey(route) === routeKey(this.route)) return;
    this.route = route;
    const handle = this.handle;
    if (handle === null) return; // still loading (or failed): mount picks up this.route
    if (handle.updateRoute === undefined) {
      const page = loadedPages.get(this.pageId);
      this.teardownPage();
      if (page !== undefined) this.mountPage(page);
      return;
    }
    try {
      handle.updateRoute(route);
    } catch (error) {
      console.error(`[tiger-tla] ${this.pageId} page updateRoute(${routeKey(route)}) threw:`, error);
      this.teardownPage();
      this.renderError(`The ${this.pageId} page failed to switch to ${routeKey(route)}.`, error);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    clearTimeout(this.loadingTimer);
    this.teardownPage();
    this.slot.remove();
  }

  private loadThenMount(): void {
    this.loadingTimer = setTimeout(() => {
      if (!this.disposed && this.handle === null) this.renderLoading();
    }, LOADING_INDICATOR_DELAY_MS);
    loadPage(this.pageId).then(
      (page) => {
        if (!this.disposed) this.mountPage(page);
      },
      (error: unknown) => {
        if (this.disposed) return;
        clearTimeout(this.loadingTimer);
        console.error(`[tiger-tla] could not load the ${this.pageId} page module:`, error);
        this.renderError(`The ${this.pageId} page could not be loaded. Check your connection and reload.`, error);
      },
    );
  }

  private mountPage(page: PageView): void {
    clearTimeout(this.loadingTimer);
    const container = document.createElement("div");
    pageSequence += 1;
    container.id = `tiger-page-${pageSequence}`;
    container.className = "page-root";
    container.dataset.page = this.pageId;
    this.slot.replaceChildren(container);
    const lease = leaseWasmClient();
    this.lease = lease;
    try {
      this.handle = page.mount(container, this.makeContext(lease));
    } catch (error) {
      console.error(`[tiger-tla] ${this.pageId} page mount() threw:`, error);
      this.teardownPage();
      this.renderError(`The ${this.pageId} page failed to start.`, error);
    }
  }

  /** Disposes the mounted page (page first, then its theme listeners and wasm lease). */
  private teardownPage(): void {
    const handle = this.handle;
    this.handle = null;
    if (handle !== null) {
      try {
        handle.dispose();
      } catch (error) {
        console.error(`[tiger-tla] ${this.pageId} page dispose() threw:`, error);
      }
    }
    for (const cleanup of [...this.cleanups]) cleanup();
    this.cleanups.clear();
    this.lease?.dispose();
    this.lease = null;
  }

  private makeContext(wasm: WasmClient): PageContext {
    const session = this;
    return {
      /** Live: always the latest route of this page (also passed to updateRoute). */
      get route(): SiteRoute {
        return session.route;
      },
      /** Live: the current theme. Subscribe with onThemeChange to react to toggles. */
      get theme(): ThemeMode {
        return currentTheme();
      },
      wasm,
      navigate: requestNavigation,
      setTheme: requestTheme,
      openSearch: requestSearch,
      onThemeChange: (listener) => {
        themeListeners.add(listener);
        const unsubscribe = (): void => {
          themeListeners.delete(listener);
          session.cleanups.delete(unsubscribe);
        };
        session.cleanups.add(unsubscribe);
        return unsubscribe;
      },
    };
  }

  private renderLoading(): void {
    const status = document.createElement("p");
    status.className = "page-loading";
    status.setAttribute("role", "status");
    status.textContent = "Loading…";
    this.slot.replaceChildren(status);
  }

  private renderError(message: string, error: unknown): void {
    const panel = document.createElement("section");
    panel.className = "page-error";
    panel.setAttribute("role", "alert");
    const eyebrow = document.createElement("p");
    eyebrow.className = "eyebrow eyebrow-accent";
    eyebrow.textContent = "Something broke";
    const heading = document.createElement("h1");
    heading.textContent = message;
    const reload = document.createElement("button");
    reload.type = "button";
    reload.className = "btn btn-primary";
    reload.textContent = "Reload page";
    reload.addEventListener("click", () => window.location.reload());
    const detail = document.createElement("pre");
    detail.textContent = error instanceof Error ? `${error.name}: ${error.message}` : String(error);
    panel.append(eyebrow, heading, reload, detail);
    this.slot.replaceChildren(panel);
  }
}

let activeSession: PageSession | null = null;
/** pageInstanceKey of the `<main>` currently in the DOM (null before first render). */
let mountedKey: string | null = null;
/** Set right before a client push; consumed once the new route is on screen. */
let pendingNavigation: { readonly href: string } | null = null;
/** Bumped by every navigation start and every URL change; stale preloads give up. */
let navigationSequence = 0;

/** Scroll + focus after a client navigation, once the DOM shows its route. */
const settleNavigation = (): void => {
  if (pendingNavigation === null) return;
  const target = new URL(pendingNavigation.href, window.location.href);
  if (target.pathname !== window.location.pathname || target.search !== window.location.search) return;
  pendingNavigation = null;
  const host = document.getElementById("page-host");
  let hashId = "";
  if (target.hash.length > 1) {
    const rawHash = target.hash.slice(1);
    try {
      hashId = decodeURIComponent(rawHash);
    } catch {
      hashId = rawHash;
    }
  }
  const hashTarget = hashId === "" ? null : document.getElementById(hashId);
  if (hashTarget !== null) {
    hashTarget.scrollIntoView();
    if (hashTarget === host) host.focus({ preventScroll: true });
    return;
  }
  window.scrollTo(0, 0);
  host?.focus({ preventScroll: true });
};

const attachActivePage = (element: Element, route: SiteRoute): PageSession | null => {
  if (!(element instanceof HTMLElement)) throw new Error("[tiger-tla] MountActivePage needs an HTMLElement host");
  mountedKey = pageInstanceKey(route);
  const pageId = pageIdForRoute(route);
  if (pageId === null) {
    settleNavigation();
    return null;
  }
  const session = new PageSession(element, pageId, route);
  activeSession = session;
  settleNavigation();
  return session;
};

const detachActivePage = (session: PageSession | null, key: string): void => {
  session?.dispose();
  if (session !== null && activeSession === session) activeSession = null;
  if (mountedKey === key) mountedKey = null;
};

/** Route changed (any source). Updates the mounted page when the key is unchanged. */
const syncActivePage = (route: SiteRoute): void => {
  navigationSequence += 1;
  if (pageInstanceKey(route) !== mountedKey) return; // a keyed swap is coming: its Mount settles
  if (activeSession !== null && activeSession.pageId === pageIdForRoute(route)) activeSession.updateRoute(route);
  settleNavigation();
};

type NavigationPlan = "push" | "replace" | "reload" | "superseded";

/** Preloads the target chunk so the swap happens inside one render. Never rejects. */
const prepareNavigation = async (href: string): Promise<NavigationPlan> => {
  navigationSequence += 1;
  const sequence = navigationSequence;
  const target = new URL(href, window.location.href);
  const pageId = pageIdForRoute(parseSitePath(target.pathname, target.search));
  if (pageId !== null && !loadedPages.has(pageId)) {
    const root = document.documentElement;
    const indicator = setTimeout(() => {
      root.dataset.navigating = "true";
    }, NAVIGATING_INDICATOR_DELAY_MS);
    try {
      await loadPage(pageId);
    } catch (error) {
      console.error(
        `[tiger-tla] could not load the ${pageId} page module for ${target.pathname}; doing a full page load instead:`,
        error,
      );
      return sequence === navigationSequence ? "reload" : "superseded";
    } finally {
      clearTimeout(indicator);
      delete root.dataset.navigating;
    }
  }
  if (sequence !== navigationSequence) return "superseded";
  pendingNavigation = { href: target.href };
  return target.href === window.location.href ? "replace" : "push";
};

// ============================================================================
// Global search (P-04b owns the palette; loaded on first use)
// ============================================================================

let shellWasmLease: WasmClient | null = null;

const openSearchPalette = async (route: SiteRoute): Promise<void> => {
  try {
    const module = await import("./pages/docs/index.ts");
    const openGlobalSearch: OpenGlobalSearch = module.openGlobalSearch;
    shellWasmLease ??= leaseWasmClient();
    const wasm = shellWasmLease;
    openGlobalSearch({
      route,
      theme: currentTheme(),
      wasm,
      navigate: requestNavigation,
      setTheme: requestTheme,
      openSearch: requestSearch,
      onThemeChange: (listener) => {
        themeListeners.add(listener);
        return () => {
          themeListeners.delete(listener);
        };
      },
    });
  } catch (error) {
    console.error("[tiger-tla] could not open search:", error);
  }
};

// ============================================================================
// Model / Flags / Message
// ============================================================================

export const Model = Schema.Struct({
  route: AppRoute,
  theme: ThemeModeSchema,
  isNavOpen: Schema.Boolean,
  title: Schema.String,
  /** Origin for <link rel="canonical"> (the Edge's SITE_ORIGIN when it injected one). */
  canonicalOrigin: Schema.String,
});
export type Model = typeof Model.Type;

export const Flags = Schema.Struct({
  title: Schema.String,
  theme: ThemeModeSchema,
  canonicalOrigin: Schema.String,
});
export type Flags = typeof Flags.Type;

/** Boot flags read from the Edge-rendered document (title, theme, canonical origin). */
export const readBootFlags = (): Flags => {
  const theme = currentTheme();
  syncThemeColor(theme);
  const canonicalHref = document.querySelector('link[rel="canonical"]')?.getAttribute("href") ?? null;
  let canonicalOrigin = window.location.origin;
  if (canonicalHref !== null) {
    try {
      canonicalOrigin = new URL(canonicalHref, window.location.href).origin;
    } catch (error) {
      console.error("[tiger-tla] ignoring malformed <link rel=canonical>:", canonicalHref, error);
    }
  }
  const title = document.title.trim();
  return { title: title === "" ? SITE_TITLES.home : title, theme, canonicalOrigin };
};

export const Message = defineMessageUnion({
  ClickedLink: { request: UrlRequest },
  RequestedNavigation: { href: Schema.String, isSameOrigin: Schema.Boolean },
  ChangedUrl: { url: Url },
  CompletedNavigateInternal: {},
  CompletedJumpToHash: {},
  CompletedLoadExternal: {},
  ClickedThemeToggle: {},
  RequestedTheme: { theme: ThemeModeSchema },
  CompletedApplyTheme: {},
  ClickedSearch: {},
  PressedSearchShortcut: {},
  RequestedSearch: {},
  CompletedOpenSearch: {},
  ClickedNavToggle: {},
  PressedEscape: {},
  RequestedPageTitle: { title: Schema.String, path: Schema.String },
  MountedActivePage: {},
  CompletedSyncActivePage: {},
});
export type Message = typeof Message.Type;

// ============================================================================
// Init
// ============================================================================

export const init: Runtime.RoutingApplicationInit<Model, Message, Flags> = (flags, url) => ({
  model: {
    route: urlToAppRoute(url),
    theme: flags.theme,
    isNavOpen: false,
    title: flags.title,
    canonicalOrigin: flags.canonicalOrigin,
  },
});

// ============================================================================
// Commands
// ============================================================================

const NavigateInternal = Command.define("NavigateInternal", {
  args: { href: Schema.String },
  messages: [Message.CompletedNavigateInternal],
  execute: ({ href }) =>
    Effect.promise(() => prepareNavigation(href)).pipe(
      Effect.flatMap((plan) => {
        switch (plan) {
          case "push":
            return pushUrl(href);
          case "replace":
            return replaceUrl(href);
          case "reload":
            return load(href);
          case "superseded":
            return Effect.void;
        }
      }),
      Effect.as(Message.CompletedNavigateInternal()),
    ),
});

const JumpToHash = Command.define("JumpToHash", {
  args: { href: Schema.String },
  messages: [Message.CompletedJumpToHash],
  execute: ({ href }) =>
    Effect.sync(() => {
      pendingNavigation = { href };
    }).pipe(Effect.andThen(pushUrl(href)), Effect.as(Message.CompletedJumpToHash())),
});

const LoadExternal = Command.define("LoadExternal", {
  args: { href: Schema.String },
  messages: [Message.CompletedLoadExternal],
  execute: ({ href }) => load(href).pipe(Effect.as(Message.CompletedLoadExternal())),
});

const ApplyTheme = Command.define("ApplyTheme", {
  args: { theme: ThemeModeSchema },
  messages: [Message.CompletedApplyTheme],
  execute: ({ theme }) =>
    Effect.sync(() => {
      applyTheme(theme);
      return Message.CompletedApplyTheme();
    }),
});

const OpenSearch = Command.define("OpenSearch", {
  args: { route: AppRoute },
  messages: [Message.CompletedOpenSearch],
  execute: ({ route }) =>
    Effect.promise(() => openSearchPalette(toSiteRoute(route))).pipe(Effect.as(Message.CompletedOpenSearch())),
});

const SyncActivePage = Command.define("SyncActivePage", {
  args: { route: AppRoute },
  messages: [Message.CompletedSyncActivePage],
  execute: ({ route }) =>
    Effect.sync(() => {
      syncActivePage(toSiteRoute(route));
      return Message.CompletedSyncActivePage();
    }),
});

// ============================================================================
// Mount (the keyed page host)
// ============================================================================

const MountActivePage = Mount.define("MountActivePage", {
  args: { route: AppRoute },
  messages: [Message.MountedActivePage],
  execute: ({ element, route }) =>
    Effect.gen(function* () {
      const siteRoute = toSiteRoute(route);
      const key = pageInstanceKey(siteRoute);
      yield* Effect.acquireRelease(
        Effect.sync(() => attachActivePage(element, siteRoute)),
        (session) => Effect.sync(() => detachActivePage(session, key)),
      );
      return Message.MountedActivePage();
    }),
});

// ============================================================================
// Update
// ============================================================================

type UpdateReturn = Update.Return<Model, Message>;

const closeNav = (model: Model): Model => (model.isNavOpen ? modifyFields(model, { isNavOpen: () => false }) : model);

const navigateTo = (model: Model, href: string): UpdateReturn => {
  const target = new URL(href);
  if (!isClientRoutablePath(target.pathname)) {
    // Same-origin files (/skill.md, /llms.txt, /tiger-tla.wasm), /api/*, /og/*.
    return { model, commands: [LoadExternal({ href })] };
  }
  const route = toAppRoute(parseSitePath(target.pathname, target.search));
  if (routeKey(route) === routeKey(model.route) && target.hash.length > 1) {
    return { model: closeNav(model), commands: [JumpToHash({ href })] };
  }
  return { model: closeNav(model), commands: [NavigateInternal({ href })] };
};

const setTheme = (model: Model, theme: ThemeMode): UpdateReturn => ({
  model: modifyFields(model, { theme: () => theme }),
  commands: [ApplyTheme({ theme })],
});

const openSearch = (model: Model): UpdateReturn => ({
  model: closeNav(model),
  commands: [OpenSearch({ route: model.route })],
});

export const update = (model: Model, message: Message): UpdateReturn =>
  Message.match<UpdateReturn>(message, {
    ClickedLink: ({ request }) =>
      UrlRequest.match<UpdateReturn>(request, {
        Internal: ({ url }) => navigateTo(model, urlToString(url)),
        External: ({ href }) => ({ model, commands: [LoadExternal({ href })] }),
      }),
    RequestedNavigation: ({ href, isSameOrigin }) =>
      isSameOrigin ? navigateTo(model, href) : { model, commands: [LoadExternal({ href })] },
    ChangedUrl: ({ url }) => {
      const route = urlToAppRoute(url);
      const isNewRoute = routeKey(route) !== routeKey(model.route);
      return {
        model: modifyFields(closeNav(model), {
          route: () => route,
          title: (title) => (isNewRoute ? fallbackTitleForRoute(route) : title),
        }),
        commands: [SyncActivePage({ route })],
      };
    },
    ClickedThemeToggle: () => setTheme(model, model.theme === "dark" ? "light" : "dark"),
    RequestedTheme: ({ theme }) => setTheme(model, theme),
    ClickedSearch: () => openSearch(model),
    PressedSearchShortcut: () => openSearch(model),
    RequestedSearch: () => openSearch(model),
    ClickedNavToggle: () => ({ model: modifyFields(model, { isNavOpen: (isOpen) => !isOpen }) }),
    PressedEscape: () => ({ model: closeNav(model) }),
    RequestedPageTitle: ({ title, path }) =>
      normalizeSitePath(path) === routePathname(model.route) && title.trim() !== ""
        ? { model: modifyFields(model, { title: () => title.trim() }) }
        : { model },
    CompletedNavigateInternal: () => ({ model }),
    CompletedJumpToHash: () => ({ model }),
    CompletedLoadExternal: () => ({ model }),
    CompletedApplyTheme: () => ({ model }),
    CompletedOpenSearch: () => ({ model }),
    MountedActivePage: () => ({ model }),
    CompletedSyncActivePage: () => ({ model }),
  });

// ============================================================================
// Subscriptions
// ============================================================================

type SiteEventTarget = Window & Dom.TypedEventTarget<SiteEventMap>;
const siteEventTarget = (): SiteEventTarget => window as SiteEventTarget;

const rejectSiteEvent = (type: string, reason: string, detail: unknown): Option.Option<never> => {
  console.error(`[tiger-tla] ignored ${type}: ${reason}`, detail);
  return Option.none();
};

export const subscriptions = Subscription.make<Model, Message>()((entry) => ({
  keyBindings: entry(
    { isNavOpen: Schema.Boolean },
    {
      modelToDependencies: (model) => ({ isNavOpen: model.isNavOpen }),
      dependenciesToStream: ({ isNavOpen }) =>
        Dom.streamFromKeyBindings<Message>({
          bindings: [
            { keys: "Mod+K", whileTyping: "Allow", mapEvent: () => Message.PressedSearchShortcut() },
            { keys: "Escape", isEnabled: isNavOpen, whileTyping: "Allow", mapEvent: () => Message.PressedEscape() },
          ],
        }),
    },
  ),
  navigateRequests: Subscription.persistentEntry(
    Dom.streamFromEventFilterMap({
      target: siteEventTarget,
      type: SITE_EVENTS.NAVIGATE,
      filterMapEvent: (event) => {
        const href: unknown = event.detail?.href;
        if (typeof href !== "string" || href.trim() === "") {
          return rejectSiteEvent(SITE_EVENTS.NAVIGATE, "detail.href must be a non-empty string", event.detail);
        }
        let url: URL;
        try {
          url = new URL(href, window.location.href);
        } catch {
          return rejectSiteEvent(SITE_EVENTS.NAVIGATE, "detail.href is not a valid URL", event.detail);
        }
        return Option.some(
          Message.RequestedNavigation({ href: url.href, isSameOrigin: url.origin === window.location.origin }),
        );
      },
    }),
  ),
  themeRequests: Subscription.persistentEntry(
    Dom.streamFromEventFilterMap({
      target: siteEventTarget,
      type: SITE_EVENTS.SET_THEME,
      filterMapEvent: (event) => {
        const theme: unknown = event.detail?.theme;
        return theme === "light" || theme === "dark"
          ? Option.some(Message.RequestedTheme({ theme }))
          : rejectSiteEvent(SITE_EVENTS.SET_THEME, 'detail.theme must be "light" or "dark"', event.detail);
      },
    }),
  ),
  searchRequests: Subscription.persistentEntry(
    Dom.streamFromEvent({
      target: siteEventTarget,
      type: SITE_EVENTS.OPEN_SEARCH,
      mapEvent: () => Message.RequestedSearch(),
    }),
  ),
  titleRequests: Subscription.persistentEntry(
    Dom.streamFromEventFilterMap({
      target: siteEventTarget,
      type: SITE_EVENTS.SET_TITLE,
      filterMapEvent: (event) => {
        const title: unknown = event.detail?.title;
        const path: unknown = event.detail?.path;
        return typeof title === "string" && typeof path === "string"
          ? Option.some(Message.RequestedPageTitle({ title, path }))
          : rejectSiteEvent(SITE_EVENTS.SET_TITLE, "detail must be { title: string, path: string }", event.detail);
      },
    }),
  ),
}));

// ============================================================================
// View
// ============================================================================

const pageHostView = (route: AppRoute, h: HtmlBuilder<Message>): Html =>
  h.keyed("main")(
    pageInstanceKey(route),
    [h.Id("page-host"), h.Class("page-host"), h.Tabindex(-1), h.OnMount(MountActivePage({ route }))],
    // Page routes: no vnode children, so the differ never touches the page's DOM.
    route._tag === "NotFound" ? [notFoundView(h, route.path)] : [],
  );

export const view = (model: Model, h: HtmlBuilder<Message>): Document => {
  const route = toSiteRoute(model.route);
  return {
    title: model.title,
    lang: "en",
    // Always set: Foldkit restores the *served* canonical when this is
    // undefined, which would point a client-side 404 at the cold-loaded page.
    canonical: `${model.canonicalOrigin}${sitePathFor(route)}`,
    body: h.div(
      [h.Class("site-shell")],
      [
        h.a([h.Href("#page-host"), h.Class("skip-link")], ["Skip to content"]),
        siteHeaderView(h, {
          route,
          theme: model.theme,
          isNavOpen: model.isNavOpen,
          onToggleTheme: Message.ClickedThemeToggle(),
          onOpenSearch: Message.ClickedSearch(),
          onToggleNav: Message.ClickedNavToggle(),
        }),
        pageHostView(model.route, h),
        siteFooterView(h),
      ],
    ),
  };
};

/** Cross-fade when the page (not just its in-page route) changes; Foldkit skips it under reduced motion. */
export const viewTransition: Runtime.ViewTransitionConfig<Model, Message> = ({ previousModel, model, message }) =>
  message._tag === "ChangedUrl" && pageInstanceKey(previousModel.route) !== pageInstanceKey(model.route);

// ============================================================================
// Application
// ============================================================================

export const makeSiteApplication = (container: HTMLElement) =>
  Runtime.makeApplication({
    Model,
    Flags,
    init,
    update,
    view,
    subscriptions,
    container,
    routing: {
      onUrlRequest: (request) => Message.ClickedLink({ request }),
      onUrlChange: (url) => Message.ChangedUrl({ url }),
    },
    viewTransition,
    devTools: { Message },
  });
