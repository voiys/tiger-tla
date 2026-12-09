/**
 * [ TLA+ ⇄ Plain English ] line-locked, in-place morphing spec view (P-03a).
 *
 *   mountBilingualSpec(host, options) -> BilingualSpecHandle    client only
 *   renderBilingualSpecHtml(spec, mode?) -> string              DOM-free, escaped
 *
 * Rules: no DOM access and no CSS import at module scope (the Edge Worker may
 * import `renderBilingualSpecHtml` for semantic fallbacks). Client pages that
 * mount the component import "src/components/BilingualSpec.css" themselves.
 *
 * Geometry (motion blueprint §1.1–1.2): every row holds BOTH layers (TLA+ and
 * Plain English) stacked in one grid cell, so the row box is the max of both
 * and toggling the mode only flips `data-mode` on the root. Nothing is
 * re-rendered, no row changes height, the scroll width never changes: zero
 * layout shift. The CSS cross-fades the layers (150 ms, 8 ms stagger capped at
 * 12 rows, instant under prefers-reduced-motion).
 *
 * Highlight state (`activeAction`, `highlightedAction`, `changedVars`,
 * `violatedName`, `flashAction`) only rewrites `data-*` attributes on existing
 * rows; the rows are rebuilt only when `spec` changes.
 */
import type { BilingualLine, BilingualSpec, SpecMode } from "../contracts.ts";

export interface BilingualSpecOptions {
  readonly spec: BilingualSpec;
  /** Initial mode. Default "en": Plain English on first paint. */
  readonly mode?: SpecMode;
  /** Action of the current step (`Grant("c1")` or `Grant`): its rows get `data-active`. */
  readonly activeAction?: string | null;
  /** Action hovered elsewhere (toy, graph): its rows get `data-hovered`. */
  readonly highlightedAction?: string | null;
  /** Variables changed by the current step (rows of the active action touching them get `data-changed`). */
  readonly changedVars?: ReadonlyArray<string>;
  /** Violated invariant/property name to flash (rows with that `ruleName` get `data-violated`). */
  readonly violatedName?: string | null;
  /** Alias of `violatedName`. */
  readonly violatedRule?: string | null;
  /** Trace step shown in the header badge (`Step 3`); null/undefined hides it. */
  readonly activeStep?: number | null;
  /** Briefly flashes the guard rows of this action (e.g. "guard not satisfied"). Pass a new object to re-flash. */
  readonly flashAction?: { readonly action: string } | null;
  /**
   * Edit-safety: when set, the spec shown is NOT the code being checked (the
   * user edited TLA+). The header shows this badge (e.g. "Custom edit") and
   * the body is marked as a reference so English is never
   * presented as if it matched the edited code.
   */
  readonly staleNotice?: string | null;
  /** Hide the built-in mode tabs (when a host renders its own toggle). */
  readonly hideToggle?: boolean;
  readonly onModeChange?: (mode: SpecMode) => void;
  /** Pointer enters/leaves a row that belongs to an action (`null` on leave). */
  readonly onHoverAction?: (actionTag: string | null) => void;
  /** Click on a row that belongs to an action. */
  readonly onSelectAction?: (actionTag: string) => void;
  /** Alias of `onSelectAction`. */
  readonly onClickAction?: (actionTag: string) => void;
  /** Pointer enters/leaves an invariant/property row (`null` on leave). */
  readonly onHoverRule?: (ruleName: string | null) => void;
}

export interface BilingualSpecHandle {
  readonly update: (next: Partial<BilingualSpecOptions>) => void;
  readonly setMode: (mode: SpecMode) => void;
  readonly getMode: () => SpecMode;
  /** Scrolls the first row of an action/rule into view inside the spec viewport. */
  readonly revealLine: (line: number) => void;
  readonly destroy: () => void;
}

// ============================================================================
// Escaping + tokenizing (pure, shared by the DOM view and the static renderer)
// ============================================================================

const escapeHtml = (value: string): string =>
  value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");

const span = (cls: string, text: string): string => `<span class="tok-${cls}">${escapeHtml(text)}</span>`;

const TLA_KEYWORDS = new Set([
  "MODULE", "EXTENDS", "VARIABLE", "VARIABLES", "CONSTANT", "CONSTANTS", "ASSUME", "THEOREM", "IF", "THEN",
  "ELSE", "CASE", "OTHER", "LET", "IN", "UNCHANGED", "EXCEPT", "DOMAIN", "SUBSET", "UNION", "CHOOSE",
  "ENABLED", "LOCAL", "INSTANCE", "WITH", "LAMBDA", "RECURSIVE", "TRUE", "FALSE", "BOOLEAN",
]);
const TLA_STD = new Set(["Nat", "Int", "Integers", "Naturals", "Sequences", "FiniteSets", "TLC", "Seq", "Len", "Append", "Head", "Tail", "Cardinality"]);
const PLUSCAL_KEYWORDS = new Set([
  "algorithm", "fair", "process", "begin", "end", "while", "do", "await", "when", "with", "either", "or", "if",
  "then", "else", "elsif", "skip", "goto", "variables", "variable", "define", "macro", "procedure", "call",
  "return", "assert", "print",
]);

/** One alternation, tried left to right at each position. */
const TLA_TOKEN =
  /(\\\*.*$|\(\*[\s\S]*?(?:\*\)|$))|("(?:[^"\\]|\\.)*")|(\\[EA](?![A-Za-z])|\b[WS]F_[A-Za-z0-9_]+|<>|\[\]|~>|=>)|(\b[A-Za-z_][A-Za-z0-9_]*')|(\b[A-Za-z_][A-Za-z0-9_]*\b)|(\b\d+\b)|(-{4,}|={4,})|(\/\\|\\\/|==|\\[a-z]+|\|->|->|\.\.|<<|>>|>=|<=|#|~|=|<|>|\+|-|%|:|@@|:>|!)/g;

interface TokenContext {
  readonly vars: ReadonlySet<string>;
  readonly ops: ReadonlySet<string>;
  readonly pluscal: boolean;
}

const tokenizeTla = (text: string, context: TokenContext): string => {
  let out = "";
  let last = 0;
  TLA_TOKEN.lastIndex = 0;
  for (let match = TLA_TOKEN.exec(text); match !== null; match = TLA_TOKEN.exec(text)) {
    if (match[0] === "") {
      TLA_TOKEN.lastIndex += 1;
      continue;
    }
    out += escapeHtml(text.slice(last, match.index));
    last = match.index + match[0].length;
    const [token, comment, str, quant, primed, ident, num, rule, op] = match;
    if (comment !== undefined) out += span("comment", comment);
    else if (str !== undefined) out += span("str", str);
    else if (quant !== undefined) out += span("quant", quant);
    else if (primed !== undefined) out += span("primed", primed);
    else if (ident !== undefined) {
      if (TLA_KEYWORDS.has(ident)) out += span(ident === "UNCHANGED" ? "kw tok-unchanged-kw" : "kw", ident);
      else if (context.pluscal && PLUSCAL_KEYWORDS.has(ident)) out += span("kw", ident);
      else if (context.vars.has(ident)) out += span("var", ident);
      else if (context.ops.has(ident)) out += span("fn", ident);
      else if (TLA_STD.has(ident)) out += span("std", ident);
      else out += escapeHtml(ident);
    } else if (num !== undefined) out += span("num", num);
    else if (rule !== undefined) out += span("kw", rule);
    else if (op !== undefined) out += span("op", op);
    else out += escapeHtml(token);
  }
  out += escapeHtml(text.slice(last));
  return out;
};

const EN_TOKEN =
  /(\/\/.*$)|("(?:[^"\\]|\\.)*")|(\b(?:pick any|pick some|for every|for some|there exists|eventually|always|infinitely often|leads to|until)\b)|(\b[A-Za-z_][A-Za-z0-9_]*\b)|(\b\d+\b)/g;

const EN_KEYWORDS = new Set(["only", "if", "next", "keep", "unchanged", "starts", "as", "otherwise", "else", "is", "in", "or", "and"]);

const tokenizeEnglishBody = (text: string, context: TokenContext): string => {
  let out = "";
  let last = 0;
  EN_TOKEN.lastIndex = 0;
  for (let match = EN_TOKEN.exec(text); match !== null; match = EN_TOKEN.exec(text)) {
    if (match[0] === "") {
      EN_TOKEN.lastIndex += 1;
      continue;
    }
    out += escapeHtml(text.slice(last, match.index));
    last = match.index + match[0].length;
    const [token, comment, str, quant, word, num] = match;
    if (comment !== undefined) out += span("comment", comment);
    else if (str !== undefined) out += span("str", str);
    else if (quant !== undefined) out += span("quant", quant);
    else if (word !== undefined) {
      if (context.vars.has(word)) out += span("var", word);
      else if (context.ops.has(word)) out += span("fn", word);
      else if (EN_KEYWORDS.has(word)) out += span("kw-soft", word);
      else out += escapeHtml(word);
    } else if (num !== undefined) out += span("num", num);
    else out += escapeHtml(token);
  }
  out += escapeHtml(text.slice(last));
  return out;
};

/** Splits `  • only if x` into indent, bullet and body. */
const BULLET = /^(\s*)(•\s+)?(.*)$/;
const LEAD_LABEL = /^(Model:|Uses:|State tracked:|Setting:|Start state:|Allowed steps?(?: \([^)]*\))?:|Step\s+("[^"]*"):|End of model)(.*)$/;
const RULE_LABEL = /^(Safety rule|Progress rule|Property|Invariant)(\s+"[^"]*")?(:?)(.*)$/;

const ROLE_WRAP: Partial<Record<BilingualLine["role"], string>> = {
  guard: "guard",
  update: "update",
  frame: "unchanged",
};

const highlightEnglish = (line: BilingualLine, context: TokenContext): string => {
  const text = line.en;
  if (text === "") return "";
  if (line.role === "comment") return span("comment", text);
  const [, indent = "", bullet = "", body = ""] = BULLET.exec(text) ?? [];
  const bulletHtml = bullet === "" ? "" : span("bullet", bullet);

  const rule = RULE_LABEL.exec(body);
  if (rule !== null && (line.role === "invariant" || line.role === "property")) {
    const kind = line.role === "property" ? "progress" : "safety";
    const [, label = "", name = "", colon = "", rest = ""] = rule;
    return `${escapeHtml(indent)}${bulletHtml}<span class="tok-rule tok-rule-${kind}">${escapeHtml(label)}${name === "" ? "" : `<span class="tok-rule-name">${escapeHtml(name)}</span>`}${escapeHtml(colon)}</span>${tokenizeEnglishBody(rest, context)}`;
  }

  const lead = LEAD_LABEL.exec(body);
  if (lead !== null) {
    const [, label = "", stepName, rest = ""] = lead;
    const labelHtml =
      stepName === undefined
        ? span("kw", label)
        : `${span("kw", "Step")} ${span("fn", stepName)}${span("kw", ":")}`;
    return `${escapeHtml(indent)}${bulletHtml}${labelHtml}${tokenizeEnglishBody(rest, context)}`;
  }

  const wrap = ROLE_WRAP[line.role];
  const inner = tokenizeEnglishBody(body, context);
  const bodyHtml = wrap === undefined ? inner : `<span class="tok-${wrap}">${inner}</span>`;
  return `${escapeHtml(indent)}${bulletHtml}${bodyHtml}`;
};

const tokenContextFor = (spec: BilingualSpec): TokenContext => {
  const vars = new Set<string>();
  const ops = new Set<string>();
  for (const line of spec.lines) {
    if (line.role === "variables" || line.role === "constant") for (const name of line.vars ?? []) vars.add(name);
    if (line.actionTag !== undefined) ops.add(line.actionTag);
    if (line.ruleName !== undefined) ops.add(line.ruleName);
  }
  for (const name of ["Init", "Next", "Spec", "vars", "TypeOK"]) ops.add(name);
  for (const name of vars) ops.delete(name);
  return { vars, ops, pluscal: spec.lines.some((line) => line.role === "pluscal") };
};

const rowLayersHtml = (line: BilingualLine, context: TokenContext, mode: SpecMode): string => {
  const tla = line.role === "comment" ? span("comment", line.tla) : tokenizeTla(line.tla, { ...context, pluscal: context.pluscal && line.role === "pluscal" });
  const en = highlightEnglish(line, context);
  return `<span class="bspec-layer bspec-tla" aria-hidden="${mode === "tla" ? "false" : "true"}">${tla}</span><span class="bspec-layer bspec-en" aria-hidden="${mode === "en" ? "false" : "true"}">${en}</span>`;
};

const pad2 = (value: number): string => (value < 10 ? `0${value}` : String(value));

const rowAttrs = (line: BilingualLine, index: number, interactive: boolean): string => {
  const parts = [
    `class="bspec-row"`,
    `style="--row-idx: ${index}"`,
    `data-line="${line.line}"`,
    `data-role="${escapeHtml(line.role)}"`,
  ];
  if (line.actionTag !== undefined) {
    parts.push(`data-action="${escapeHtml(line.actionTag)}"`);
    // Live view only: an action row is a button that steps the trace (keyboard: Enter/Space).
    if (interactive) parts.push(`tabindex="0"`, `role="button"`);
  }
  if (line.ruleName !== undefined) parts.push(`data-rule="${escapeHtml(line.ruleName)}"`);
  return parts.join(" ");
};

const linesHtml = (spec: BilingualSpec, mode: SpecMode, interactive: boolean): string => {
  const context = tokenContextFor(spec);
  return spec.lines
    .map(
      (line, index) =>
        `<li ${rowAttrs(line, index, interactive)}><span class="bspec-ln" aria-hidden="true">${pad2(line.line)}</span><span class="bspec-gutter" aria-hidden="true"></span><span class="bspec-code">${rowLayersHtml(line, context, mode)}</span></li>`,
    )
    .join("");
};

const MODE_LABEL: Readonly<Record<SpecMode, string>> = { tla: "TLA+", en: "Plain English" };

/**
 * Static, escaped HTML for both runtimes (Edge fallback, no-JS, tests). Same
 * rows as the live view, but read-only: the header names the language shown
 * (no faux tabs), rows are not focusable, and the hidden layer is aria-hidden.
 */
export const renderBilingualSpecHtml = (spec: BilingualSpec, mode: SpecMode = "en"): string =>
  `<section class="bspec" data-static="true" data-mode="${mode}" aria-label="${escapeHtml(`${spec.title} specification`)}"><header class="bspec-bar"><span class="bspec-module">${escapeHtml(spec.moduleName)}.tla</span><span class="bspec-mode-label">${MODE_LABEL[mode]}</span></header><div class="bspec-scroll"><ol class="bspec-lines">${linesHtml(spec, mode, false)}</ol></div></section>`;

// ============================================================================
// Live view
// ============================================================================

const baseAction = (label: string): string => {
  const paren = label.indexOf("(");
  return (paren === -1 ? label : label.slice(0, paren)).trim();
};

const sameAction = (rowTag: string | undefined, action: string | null | undefined): boolean =>
  rowTag !== undefined && action !== null && action !== undefined && action !== "" && baseAction(rowTag) === baseAction(action);

const FLASH_MS = 900;

let instanceCounter = 0;

export const mountBilingualSpec = (host: HTMLElement, options: BilingualSpecOptions): BilingualSpecHandle => {
  let current: BilingualSpecOptions = options;
  let mode: SpecMode = options.mode ?? "en";
  let destroyed = false;
  let renderedSpec: BilingualSpec | null = null;
  let rows: ReadonlyArray<HTMLLIElement> = [];
  let hoveredAction: string | null = null;
  let hoveredRule: string | null = null;
  let flashTimer: ReturnType<typeof setTimeout> | undefined;
  let lastFlash: BilingualSpecOptions["flashAction"] = null;
  instanceCounter += 1;
  const idBase = `bspec-${instanceCounter}`;

  const root = document.createElement("section");
  root.className = "bspec";
  const bar = document.createElement("header");
  bar.className = "bspec-bar";
  const moduleLabel = document.createElement("span");
  moduleLabel.className = "bspec-module";
  const stepBadge = document.createElement("span");
  stepBadge.className = "bspec-step";
  const staleBadge = document.createElement("span");
  staleBadge.className = "bspec-stale";
  staleBadge.setAttribute("role", "status");
  // The swap glyph sits OUTSIDE the tablist: a tablist may only own tabs.
  const toggle = document.createElement("div");
  toggle.className = "bspec-toggle";
  const swap = document.createElement("span");
  swap.className = "bspec-swap";
  swap.setAttribute("aria-hidden", "true");
  swap.textContent = "⇄";
  const tablist = document.createElement("div");
  tablist.className = "bspec-tablist";
  tablist.setAttribute("role", "tablist");
  tablist.setAttribute("aria-label", "Specification language");
  const panelId = `${idBase}-panel`;
  const tabs = (["tla", "en"] as const).map((target) => {
    const tab = document.createElement("button");
    tab.type = "button";
    tab.className = "bspec-tab";
    tab.id = `${idBase}-tab-${target}`;
    tab.setAttribute("role", "tab");
    tab.setAttribute("aria-controls", panelId);
    tab.dataset.target = target;
    tab.textContent = MODE_LABEL[target];
    tablist.append(tab);
    return tab;
  });
  toggle.append(swap, tablist);
  bar.append(moduleLabel, stepBadge, staleBadge, toggle);

  const scroll = document.createElement("div");
  scroll.className = "bspec-scroll";
  scroll.id = panelId;
  scroll.tabIndex = 0;
  const list = document.createElement("ol");
  list.className = "bspec-lines";
  scroll.append(list);
  root.append(bar, scroll);
  host.replaceChildren(root);

  const renderMode = (): void => {
    root.dataset.mode = mode;
    for (const tab of tabs) {
      const selected = tab.dataset.target === mode;
      tab.setAttribute("aria-selected", selected ? "true" : "false");
      tab.tabIndex = selected ? 0 : -1;
    }
    renderPanelSemantics();
    for (const row of rows) {
      const tla = row.querySelector<HTMLElement>(".bspec-tla");
      const en = row.querySelector<HTMLElement>(".bspec-en");
      tla?.setAttribute("aria-hidden", mode === "tla" ? "false" : "true");
      en?.setAttribute("aria-hidden", mode === "en" ? "false" : "true");
    }
  };

  /** With visible tabs the code viewport is their tabpanel; without, a labelled region. */
  const renderPanelSemantics = (): void => {
    if (current.hideToggle === true) {
      scroll.setAttribute("role", "region");
      scroll.removeAttribute("aria-labelledby");
      scroll.setAttribute("aria-label", `${current.spec.title} in ${MODE_LABEL[mode]}`);
    } else {
      scroll.setAttribute("role", "tabpanel");
      scroll.removeAttribute("aria-label");
      scroll.setAttribute("aria-labelledby", `${idBase}-tab-${mode}`);
    }
  };

  const renderSpec = (): void => {
    const spec = current.spec;
    renderedSpec = spec;
    root.setAttribute("aria-label", `${spec.title} specification`);
    moduleLabel.textContent = `${spec.moduleName}.tla`;
    // Escaped HTML from the pure renderer above (every text run goes through escapeHtml).
    list.innerHTML = linesHtml(spec, mode, true);
    rows = Array.from(list.children).filter((child): child is HTMLLIElement => child instanceof HTMLLIElement);
  };

  const renderHighlights = (): void => {
    const active = current.activeAction ?? null;
    const hovered = hoveredAction ?? current.highlightedAction ?? null;
    const changed = new Set(current.changedVars ?? []);
    const violated = current.violatedName ?? current.violatedRule ?? null;
    for (const row of rows) {
      const tag = row.dataset.action;
      const rule = row.dataset.rule;
      const index = Number(row.dataset.line) - 1;
      const vars = current.spec.lines[index]?.vars ?? [];
      const isActive = sameAction(tag, active);
      row.dataset.active = isActive ? "true" : "false";
      row.dataset.hovered = sameAction(tag, hovered) || (rule !== undefined && rule === hoveredRule) ? "true" : "false";
      row.dataset.changed = isActive && vars.some((name) => changed.has(name)) ? "true" : "false";
      row.dataset.violated = rule !== undefined && violated !== null && rule === violated ? "true" : "false";
    }
    const step = current.activeStep;
    stepBadge.hidden = step === null || step === undefined || step < 0;
    stepBadge.textContent = step === null || step === undefined ? "" : `Step ${step}`;
    const stale = current.staleNotice ?? null;
    staleBadge.hidden = stale === null;
    staleBadge.textContent = stale ?? "";
    if (stale === null) delete root.dataset.stale;
    else root.dataset.stale = "true";
    if (toggle.hidden !== (current.hideToggle === true)) {
      toggle.hidden = current.hideToggle === true;
      renderPanelSemantics();
    }
  };

  const renderFlash = (): void => {
    const flash = current.flashAction ?? null;
    if (flash === null || flash === lastFlash) return;
    lastFlash = flash;
    clearTimeout(flashTimer);
    for (const row of rows) {
      const index = Number(row.dataset.line) - 1;
      const role = current.spec.lines[index]?.role;
      row.dataset.flash = sameAction(row.dataset.action, flash.action) && (role === "guard" || role === "action_header") ? "true" : "false";
    }
    flashTimer = setTimeout(() => {
      for (const row of rows) row.dataset.flash = "false";
    }, FLASH_MS);
  };

  const setMode = (next: SpecMode): void => {
    if (destroyed || next === mode) return;
    mode = next;
    renderMode();
    current.onModeChange?.(mode);
  };

  const rowFromEvent = (event: Event): HTMLLIElement | null =>
    event.target instanceof Element ? event.target.closest<HTMLLIElement>("li.bspec-row") : null;

  /** Hover and keyboard focus share one highlight path (focus mirrors pointer hover). */
  const setHover = (action: string | null, rule: string | null): void => {
    if (action !== hoveredAction) {
      hoveredAction = action;
      current.onHoverAction?.(action);
    }
    if (rule !== hoveredRule) {
      hoveredRule = rule;
      current.onHoverRule?.(rule);
    }
    renderHighlights();
  };

  const selectAction = (action: string): void => {
    (current.onSelectAction ?? current.onClickAction)?.(action);
    if (current.onSelectAction !== undefined && current.onClickAction !== undefined) current.onClickAction(action);
  };

  const onTabClick = (event: MouseEvent): void => {
    const target = event.target instanceof Element ? event.target.closest<HTMLElement>(".bspec-tab")?.dataset.target : undefined;
    if (target === "tla" || target === "en") setMode(target);
  };
  const onTabKey = (event: KeyboardEvent): void => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight" && event.key !== "Home" && event.key !== "End") return;
    event.preventDefault();
    const next: SpecMode = event.key === "Home" ? "tla" : event.key === "End" ? "en" : mode === "tla" ? "en" : "tla";
    setMode(next);
    tabs.find((tab) => tab.dataset.target === next)?.focus();
  };
  const onPointerOver = (event: PointerEvent): void => {
    const row = rowFromEvent(event);
    setHover(row?.dataset.action ?? null, row?.dataset.rule ?? null);
  };
  const onPointerLeave = (): void => {
    const focused = document.activeElement instanceof Element ? document.activeElement.closest<HTMLLIElement>("li.bspec-row") : null;
    setHover(focused !== null && list.contains(focused) ? (focused.dataset.action ?? null) : null, null);
  };
  const onClick = (event: MouseEvent): void => {
    const action = rowFromEvent(event)?.dataset.action;
    if (action !== undefined) selectAction(action);
  };
  const onRowKey = (event: KeyboardEvent): void => {
    if (event.key !== "Enter" && event.key !== " ") return;
    const row = rowFromEvent(event);
    const action = row?.dataset.action;
    if (row === null || action === undefined || event.target !== row) return;
    event.preventDefault();
    selectAction(action);
  };
  const onFocusIn = (event: FocusEvent): void => {
    const row = rowFromEvent(event);
    if (row?.dataset.action !== undefined) setHover(row.dataset.action, row.dataset.rule ?? null);
  };
  const onFocusOut = (event: FocusEvent): void => {
    const next = event.relatedTarget instanceof Element ? event.relatedTarget.closest<HTMLLIElement>("li.bspec-row[data-action]") : null;
    if (next === null || !list.contains(next)) setHover(null, null);
  };

  tablist.addEventListener("click", onTabClick);
  tablist.addEventListener("keydown", onTabKey);
  list.addEventListener("pointerover", onPointerOver);
  list.addEventListener("pointerleave", onPointerLeave);
  list.addEventListener("click", onClick);
  list.addEventListener("keydown", onRowKey);
  list.addEventListener("focusin", onFocusIn);
  list.addEventListener("focusout", onFocusOut);

  renderSpec();
  renderMode();
  renderHighlights();
  renderFlash();

  return {
    update: (next) => {
      if (destroyed) return;
      current = { ...current, ...next };
      if (current.spec !== renderedSpec) {
        renderSpec();
        renderMode();
      }
      if (next.mode !== undefined && next.mode !== mode) {
        mode = next.mode;
        renderMode();
      }
      renderHighlights();
      renderFlash();
    },
    setMode,
    getMode: () => mode,
    revealLine: (line) => {
      const row = rows[line - 1];
      if (row === undefined) return;
      const top = row.offsetTop;
      const bottom = top + row.offsetHeight;
      if (top < scroll.scrollTop || bottom > scroll.scrollTop + scroll.clientHeight) {
        const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        scroll.scrollTo({ top: Math.max(0, top - scroll.clientHeight / 3), behavior: reduce ? "auto" : "smooth" });
      }
    },
    destroy: () => {
      if (destroyed) return;
      destroyed = true;
      clearTimeout(flashTimer);
      tablist.removeEventListener("click", onTabClick);
      tablist.removeEventListener("keydown", onTabKey);
      list.removeEventListener("pointerover", onPointerOver);
      list.removeEventListener("pointerleave", onPointerLeave);
      list.removeEventListener("click", onClick);
      list.removeEventListener("keydown", onRowKey);
      list.removeEventListener("focusin", onFocusIn);
      list.removeEventListener("focusout", onFocusOut);
      root.remove();
    },
  };
};
