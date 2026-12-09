/**
 * Global ⌘K / Ctrl+K command palette (contracts.ts §11 `OpenGlobalSearch`).
 *
 * A singleton native modal `<dialog class="search-modal-root">` appended to
 * <body>: `showModal()` makes the rest of the page inert (focus is trapped),
 * Escape / backdrop / close button all go through `dialog.close()`, which
 * removes the node and restores focus to whatever was focused before. Calling
 * `openGlobalSearch` while it is open only re-focuses the input.
 *
 * Built with plain DOM + textContent (never innerHTML) rather than a Foldkit
 * runtime because it lives outside any page container and must work from
 * every page, including before the docs page was ever mounted.
 *
 * Sources (see searchIndex.ts): DOCS_CATALOG, the 8 Learn chapters
 * (lazy-loaded chunk) and the 54 presets from `/presets.js`, an ES module
 * served from site/public that is imported at runtime (not bundled) and
 * cached; nothing is written to `window`.
 */
import type { OpenGlobalSearch, PageContext } from "../../contracts.ts";
import { DOCS_CATALOG } from "../../content/docs/index.ts";
import { orderDocs } from "./catalog.ts";
import {
  CATEGORY_LABEL,
  SEARCH_CATEGORIES,
  buildDocItems,
  buildLearnItems,
  buildPresetItems,
  highlightRange,
  parsePresetModule,
  searchItems,
  type SearchCategory,
  type SearchItem,
} from "./searchIndex.ts";

const PRESETS_MODULE_URL = "/presets.js";
const COUNT_FORMAT = new Intl.NumberFormat("en-US");

// ---------------------------------------------------------------------------
// Cached data sources (a failed load is not cached, so reopening retries)
// ---------------------------------------------------------------------------

let presetItemsPromise: Promise<ReadonlyArray<SearchItem>> | null = null;
let learnItemsPromise: Promise<ReadonlyArray<SearchItem>> | null = null;

/**
 * Absolute URL on purpose: Vite's dev server rewrites root-relative dynamic
 * imports to `/presets.js?import` and refuses to serve public/ files that way
 * (500). Absolute URLs are left alone in dev and in the production bundle.
 */
const presetsModuleHref = (): string => new URL(PRESETS_MODULE_URL, window.location.origin).href;

const loadPresetItems = (): Promise<ReadonlyArray<SearchItem>> => {
  presetItemsPromise ??= import(/* @vite-ignore */ presetsModuleHref())
    .then((mod: unknown) => buildPresetItems(parsePresetModule(mod)))
    .catch((error: unknown) => {
      presetItemsPromise = null;
      throw error;
    });
  return presetItemsPromise;
};

const loadLearnItems = (): Promise<ReadonlyArray<SearchItem>> => {
  learnItemsPromise ??= import("../learn/chapters/index.ts")
    .then((mod) => buildLearnItems(mod.LEARN_CHAPTERS))
    .catch((error: unknown) => {
      learnItemsPromise = null;
      throw error;
    });
  return learnItemsPromise;
};

const docItems = (): ReadonlyArray<SearchItem> => buildDocItems(orderDocs(DOCS_CATALOG));

const SVG_NS = "http://www.w3.org/2000/svg";
/** Same magnifying glass as the header search trigger (layout.ts SEARCH_PATHS). */
const SEARCH_ICON_PATHS = ["M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14Z", "m20 20-3.5-3.5"];

const searchIcon = (): SVGSVGElement => {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", "sm-glyph");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", "20");
  svg.setAttribute("height", "20");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.75");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  for (const d of SEARCH_ICON_PATHS) {
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("d", d);
    svg.append(path);
  }
  return svg;
};

// ---------------------------------------------------------------------------
// DOM helpers
// ---------------------------------------------------------------------------

const el = <K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className: string,
  children: ReadonlyArray<Node | string> = [],
): HTMLElementTagNameMap[K] => {
  const node = document.createElement(tag);
  if (className !== "") node.className = className;
  node.append(...children);
  return node;
};

/** Title with the first matching token wrapped in <mark> (text nodes only). */
const highlighted = (text: string, query: string): ReadonlyArray<Node | string> => {
  const range = highlightRange(text, query);
  if (range === null) return [text];
  const [start, end] = range;
  return [text.slice(0, start), el("mark", "", [text.slice(start, end)]), text.slice(end)];
};

let paletteSequence = 0;

// ---------------------------------------------------------------------------
// Palette
// ---------------------------------------------------------------------------

type CategoryFilter = SearchCategory | "all";

interface LoadState {
  docs: ReadonlyArray<SearchItem>;
  learn: ReadonlyArray<SearchItem>;
  presets: ReadonlyArray<SearchItem>;
  learnFailed: boolean;
  presetsFailed: boolean;
  learnLoading: boolean;
  presetsLoading: boolean;
}

class SearchPalette {
  readonly dialog: HTMLDialogElement;
  private readonly input: HTMLInputElement;
  private readonly list: HTMLUListElement;
  private readonly status: HTMLParagraphElement;
  private readonly pills = new Map<CategoryFilter, HTMLButtonElement>();
  private readonly listId: string;
  private ctx: PageContext;
  private category: CategoryFilter = "all";
  private results: ReadonlyArray<SearchItem> = [];
  private activeIndex = 0;
  private readonly restoreFocus: HTMLElement | null;
  private disposed = false;
  private readonly state: LoadState = {
    docs: docItems(),
    learn: [],
    presets: [],
    learnFailed: false,
    presetsFailed: false,
    learnLoading: true,
    presetsLoading: true,
  };

  constructor(ctx: PageContext, private readonly onDispose: () => void) {
    this.ctx = ctx;
    paletteSequence += 1;
    const id = `search-modal-${paletteSequence}`;
    this.listId = `${id}-list`;
    const active = document.activeElement;
    this.restoreFocus = active instanceof HTMLElement && active !== document.body ? active : null;

    this.dialog = el("dialog", "search-modal-root");
    this.dialog.setAttribute("aria-labelledby", `${id}-title`);

    const title = el("h2", "sr-only", ["Search docs, Learn chapters and presets"]);
    title.id = `${id}-title`;

    this.input = el("input", "sm-input");
    this.input.type = "search";
    this.input.placeholder = "Search docs, chapters, presets…";
    this.input.autocomplete = "off";
    this.input.spellcheck = false;
    this.input.setAttribute("role", "combobox");
    this.input.setAttribute("aria-autocomplete", "list");
    this.input.setAttribute("aria-expanded", "true");
    this.input.setAttribute("aria-controls", this.listId);
    this.input.setAttribute("aria-label", "Search");
    this.input.setAttribute("enterkeyhint", "go");

    const close = el("button", "sm-close", [el("span", "kbd", ["Esc"])]);
    close.type = "button";
    close.setAttribute("aria-label", "Close search");
    close.addEventListener("click", () => this.close());

    const head = el("div", "sm-head", [searchIcon(), this.input, close]);

    const pillRow = el("div", "sm-pills");
    pillRow.setAttribute("role", "group");
    pillRow.setAttribute("aria-label", "Filter by category");
    const categories = ["all", ...SEARCH_CATEGORIES] as ReadonlyArray<CategoryFilter>;
    categories.forEach((category, index) => {
      const pill = el("button", "sm-pill");
      pill.type = "button";
      pill.dataset.category = category;
      pill.addEventListener("click", () => {
        this.setCategory(category);
        this.input.focus();
      });
      // one tab stop for the row (the pressed pill); arrows / Home / End move and select
      pill.addEventListener("keydown", (event) => {
        if (event.isComposing || event.altKey || event.ctrlKey || event.metaKey) return;
        let next: number | null = null;
        if (event.key === "ArrowRight" || event.key === "ArrowDown") next = (index + 1) % categories.length;
        else if (event.key === "ArrowLeft" || event.key === "ArrowUp") next = (index - 1 + categories.length) % categories.length;
        else if (event.key === "Home") next = 0;
        else if (event.key === "End") next = categories.length - 1;
        else if (event.key === " ") next = index;
        if (next === null) return;
        event.preventDefault();
        const target = categories[next];
        if (target === undefined) return;
        this.setCategory(target);
        this.pills.get(target)?.focus();
      });
      this.pills.set(category, pill);
      pillRow.append(pill);
    });

    this.status = el("p", "sm-status");
    this.status.setAttribute("role", "status");
    this.status.setAttribute("aria-live", "polite");

    this.list = el("ul", "sm-list");
    this.list.id = this.listId;
    this.list.setAttribute("role", "listbox");
    this.list.setAttribute("aria-label", "Results");

    const foot = el("div", "sm-foot", [
      el("span", "", [el("span", "kbd", ["↑"]), " ", el("span", "kbd", ["↓"]), " move"]),
      el("span", "", [el("span", "kbd", ["Enter"]), " open"]),
      el("span", "", [el("span", "kbd", ["Esc"]), " close"]),
    ]);
    foot.setAttribute("aria-hidden", "true");

    const panel = el("div", "sm-panel", [title, head, pillRow, this.status, this.list, foot]);
    this.dialog.append(panel);

    this.input.addEventListener("input", () => {
      this.activeIndex = 0;
      this.render();
    });
    this.input.addEventListener("keydown", (event) => this.onKeyDown(event));
    this.list.addEventListener("click", (event) => this.onListClick(event));
    this.list.addEventListener("mousemove", (event) => {
      const option = event.target instanceof Element ? event.target.closest<HTMLElement>("[data-index]") : null;
      const index = option === null ? -1 : Number(option.dataset.index);
      if (index >= 0 && index !== this.activeIndex) {
        this.activeIndex = index;
        this.syncActive(false);
      }
    });
    // Backdrop: clicks on the ::backdrop land on the <dialog> itself.
    this.dialog.addEventListener("click", (event) => {
      if (event.target === this.dialog) this.close();
    });
    this.dialog.addEventListener("cancel", (event) => {
      event.preventDefault();
      this.close();
    });
    this.dialog.addEventListener("close", () => this.dispose());

    document.body.append(this.dialog);
    this.dialog.showModal();
    this.render();
    this.focusInput();
    this.load();
  }

  reopen(ctx: PageContext): void {
    this.ctx = ctx;
    this.focusInput();
    this.input.select();
  }

  isAlive(): boolean {
    return !this.disposed && this.dialog.isConnected && this.dialog.open;
  }

  close(): void {
    if (this.disposed) return;
    if (this.dialog.open) this.dialog.close();
    else this.dispose();
  }

  private dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.dialog.remove();
    if (this.restoreFocus !== null && this.restoreFocus.isConnected) this.restoreFocus.focus({ preventScroll: true });
    this.onDispose();
  }

  private focusInput(): void {
    this.input.focus({ preventScroll: true });
  }

  private load(): void {
    loadLearnItems().then(
      (items) => {
        this.state.learn = items;
        this.state.learnFailed = false;
      },
      (error: unknown) => {
        console.error("[tiger-tla] search: could not load Learn chapters:", error);
        this.state.learnFailed = true;
      },
    ).finally(() => {
      this.state.learnLoading = false;
      if (!this.disposed) this.render();
    });
    loadPresetItems().then(
      (items) => {
        this.state.presets = items;
        this.state.presetsFailed = false;
      },
      (error: unknown) => {
        console.error(`[tiger-tla] search: could not load presets from ${PRESETS_MODULE_URL}:`, error);
        this.state.presetsFailed = true;
      },
    ).finally(() => {
      this.state.presetsLoading = false;
      if (!this.disposed) this.render();
    });
  }

  private allItems(): ReadonlyArray<SearchItem> {
    return [...this.state.docs, ...this.state.learn, ...this.state.presets];
  }

  private setCategory(category: CategoryFilter): void {
    this.category = category;
    this.activeIndex = 0;
    this.render();
  }

  private render(): void {
    const query = this.input.value;
    const items = this.allItems();

    // pills with live match counts
    const perCategory = new Map<CategoryFilter, number>();
    const matched = searchItems(items, query, "all");
    perCategory.set("all", matched.length);
    for (const category of SEARCH_CATEGORIES) perCategory.set(category, matched.filter((result) => result.item.category === category).length);
    for (const [category, pill] of this.pills) {
      const label = category === "all" ? "All" : CATEGORY_LABEL[category];
      const loading =
        (category === "learn" && this.state.learnLoading) || (category === "presets" && this.state.presetsLoading);
      pill.replaceChildren(label, " ", el("span", "sm-pill-count", [loading ? "…" : COUNT_FORMAT.format(perCategory.get(category) ?? 0)]));
      pill.setAttribute("aria-pressed", String(this.category === category));
      pill.tabIndex = this.category === category ? 0 : -1;
    }

    this.results = (this.category === "all" ? matched : matched.filter((result) => result.item.category === this.category)).map(
      (result) => result.item,
    );
    if (this.activeIndex >= this.results.length) this.activeIndex = Math.max(0, this.results.length - 1);

    const rows: HTMLLIElement[] = [];
    const showGroups = query.trim() === "" && this.category === "all";
    let lastCategory: SearchCategory | null = null;
    this.results.forEach((item, index) => {
      if (showGroups && item.category !== lastCategory) {
        const header = el("li", "sm-group", [CATEGORY_LABEL[item.category]]);
        header.setAttribute("role", "presentation");
        rows.push(header);
        lastCategory = item.category;
      }
      const link = el("a", "sm-link", [
        el("span", `sm-tag sm-tag-${item.category}`, [item.tag]),
        el("span", "sm-text", [
          el("span", "sm-title", [...highlighted(item.title, query)]),
          el("span", "sm-sub", [item.subtitle]),
        ]),
        el("span", "sm-cat", [CATEGORY_LABEL[item.category]]),
      ]);
      link.href = item.href;
      link.tabIndex = -1;
      const row = el("li", "sm-option", [link]);
      row.id = `${this.listId}-${index}`;
      row.dataset.index = String(index);
      row.setAttribute("role", "option");
      rows.push(row);
    });
    const loading = this.state.learnLoading || this.state.presetsLoading;
    if (this.results.length === 0 && !loading) rows.push(this.emptyRow(query));
    this.list.replaceChildren(...rows);

    // status line: counts, loading and load failures (details go to the console)
    const notes: string[] = [];
    if (this.state.learnFailed) notes.push("Learn chapters could not be loaded.");
    if (this.state.presetsFailed) notes.push("Presets could not be loaded.");
    if (notes.length > 0) notes.push("Close and reopen search to try again.");
    const count = `${COUNT_FORMAT.format(this.results.length)} result${this.results.length === 1 ? "" : "s"}`;
    this.status.textContent = [count, loading ? "Loading…" : "", ...notes]
      .filter((part) => part !== "")
      .join(" ");
    this.status.classList.toggle("is-error", notes.length > 0);

    this.syncActive(true);
  }

  /** Empty state: ways out instead of a dead end. */
  private emptyRow(query: string): HTMLLIElement {
    const actions: HTMLButtonElement[] = [];
    if (query.trim() !== "") {
      const clear = el("button", "sm-empty-btn", ["Clear search"]);
      clear.type = "button";
      clear.addEventListener("click", () => {
        this.input.value = "";
        this.activeIndex = 0;
        this.render();
        this.focusInput();
      });
      actions.push(clear);
    }
    if (this.category !== "all") {
      const all = el("button", "sm-empty-btn", ["Search all"]);
      all.type = "button";
      all.addEventListener("click", () => {
        this.setCategory("all");
        this.focusInput();
      });
      actions.push(all);
    }
    const scope = this.category === "all" ? "" : ` in ${CATEGORY_LABEL[this.category]}`;
    const text = query.trim() === "" ? `Nothing${scope} yet.` : `No matches for “${query.trim()}”${scope}.`;
    const row = el("li", "sm-empty", [el("p", "sm-empty-text", [text]), el("div", "sm-empty-actions", actions)]);
    row.setAttribute("role", "presentation");
    return row;
  }

  private syncActive(scroll: boolean): void {
    const options = this.list.querySelectorAll<HTMLElement>(".sm-option");
    options.forEach((option) => {
      const isActive = Number(option.dataset.index) === this.activeIndex;
      option.setAttribute("aria-selected", String(isActive));
      option.classList.toggle("is-active", isActive);
      if (isActive && scroll) option.scrollIntoView({ block: "nearest" });
    });
    if (this.results.length === 0) this.input.removeAttribute("aria-activedescendant");
    else this.input.setAttribute("aria-activedescendant", `${this.listId}-${this.activeIndex}`);
  }

  private move(delta: number): void {
    if (this.results.length === 0) return;
    this.activeIndex = (this.activeIndex + delta + this.results.length) % this.results.length;
    this.syncActive(true);
  }

  private onKeyDown(event: KeyboardEvent): void {
    if (event.isComposing) return;
    switch (event.key) {
      case "Escape":
        // type="search" clears itself on Escape and swallows the dialog's cancel: close explicitly
        event.preventDefault();
        event.stopPropagation();
        this.close();
        return;
      case "ArrowDown":
        event.preventDefault();
        this.move(1);
        return;
      case "ArrowUp":
        event.preventDefault();
        this.move(-1);
        return;
      case "Home":
        if (event.ctrlKey || event.metaKey) {
          event.preventDefault();
          this.activeIndex = 0;
          this.syncActive(true);
        }
        return;
      case "End":
        if (event.ctrlKey || event.metaKey) {
          event.preventDefault();
          this.activeIndex = Math.max(0, this.results.length - 1);
          this.syncActive(true);
        }
        return;
      case "Enter": {
        const item = this.results[this.activeIndex];
        if (item === undefined) return;
        event.preventDefault();
        if (event.metaKey || event.ctrlKey) {
          window.open(item.href, "_blank", "noopener");
          return;
        }
        this.go(item.href);
        return;
      }
      default:
        return;
    }
  }

  private onListClick(event: MouseEvent): void {
    const link = event.target instanceof Element ? event.target.closest<HTMLAnchorElement>("a.sm-link") : null;
    if (link === null) return;
    // Modified / middle clicks: let the browser open a new tab, keep the palette.
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault(); // the router's document listener skips prevented clicks
    this.go(link.getAttribute("href") ?? "/");
  }

  private go(href: string): void {
    const ctx = this.ctx;
    this.close();
    ctx.navigate(href);
  }
}

let activePalette: SearchPalette | null = null;

export const openGlobalSearch: OpenGlobalSearch = (ctx) => {
  if (activePalette !== null && activePalette.isAlive()) {
    activePalette.reopen(ctx);
    return;
  }
  activePalette?.close();
  const palette: SearchPalette = new SearchPalette(ctx, () => {
    if (activePalette === palette) activePalette = null;
  });
  activePalette = palette;
};

/** Test/HMR hook: closes the palette if open. */
export const closeGlobalSearch = (): void => {
  activePalette?.close();
};
