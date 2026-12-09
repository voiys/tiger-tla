/**
 * /docs and /docs/:quadrant/:slug (P-04b) + the global ⌘K palette.
 *
 * Exports (consumed by src/router.ts):
 *   - `docsPage: PageView` (id "docs"). One embedded Foldkit runtime per mount;
 *     `/docs` <-> `/docs/:quadrant/:slug` changes arrive through `updateRoute`
 *     over an inbound Port, so the page (and the CLI builder state) survives
 *     route changes without a remount.
 *   - `openGlobalSearch` (search.ts): idempotent singleton palette.
 *
 * Everything renders through Foldkit VDOM text nodes (markdownView.ts), never
 * innerHTML. DOM/CSS scope is `.docs-root` (the page) and `.search-modal-root`
 * (the palette); `.page-root` belongs to the router.
 */
import "./docs.css";

import * as Effect from "effect/Effect";
import * as Option from "effect/Option";
import * as Schema from "effect/Schema";
import { Command, Port, Runtime, Subscription, type Update } from "foldkit";
import type { Html, HtmlBuilder } from "foldkit/html";
import { defineMessageUnion } from "foldkit/message";
import { modifyFields } from "foldkit/struct";

import {
  DOC_QUADRANTS,
  LEARN_CHAPTER_SLUGS,
  SITE_EVENTS,
  SITE_TITLES,
  isDocQuadrant,
  setPageTitle,
  type DocEntry,
  type PageView,
  type SiteRoute,
} from "../../contracts.ts";
import { CLI_FLAGS, DOCS_CATALOG, EXIT_CODES, findDoc } from "../../content/docs/index.ts";
import {
  COMPASS_ORDER,
  QUADRANT_META,
  docsInQuadrant,
  markdownHrefOf,
  neighboursOf,
  orderDocs,
  pageMarkdown,
  readingMinutes,
} from "./catalog.ts";
import {
  BUILDER_OPTIONS,
  CHECK_MODES,
  INITIAL_BUILDER,
  SUBCOMMANDS,
  buildCommand,
  filterExitCodes,
  optionApplies,
  setOptionValue,
  toggleOption,
  valueOf,
  type BuilderOption,
  type BuilderState,
  type CheckMode,
  type Subcommand,
} from "./cliBuilder.ts";
import { SlugRegistry, collectHeadings, hasTlaCode, parseInline, parseMarkdown, type Block, type HeadingRef } from "./markdown.ts";
import { copyLabel, renderBlocks, renderInline, renderInlinePlain, type CopyState } from "./markdownView.ts";

export { openGlobalSearch } from "./search.ts";

// ============================================================================
// Module-scope formatters + constants
// ============================================================================

const MINUTES_FORMAT = new Intl.NumberFormat("en-US", { style: "unit", unit: "minute", unitDisplay: "short" });

const CLI_DOC = { quadrant: "reference", slug: "cli" } as const;
const BUILDER_SECTION_ID = "command-builder";
const COPY_RESET_MS = 1600;

const SUBCOMMAND_IDS = ["check", "pcal", "conform", "lsp"] as const satisfies ReadonlyArray<Subcommand>;
const CHECK_MODE_IDS = ["bfs", "simulate", "symbolic", "prove", "trace"] as const satisfies ReadonlyArray<CheckMode>;

// ============================================================================
// Model
// ============================================================================

const DocRouteSchema = Schema.Struct({
  quadrant: Schema.NullOr(Schema.String),
  slug: Schema.NullOr(Schema.String),
});
type DocRoute = typeof DocRouteSchema.Type;

const BuilderSchema = Schema.Struct({
  sub: Schema.Literals(SUBCOMMAND_IDS),
  mode: Schema.Literals(CHECK_MODE_IDS),
  spec: Schema.String,
  trace: Schema.String,
  simParams: Schema.String,
  on: Schema.Array(Schema.String),
  values: Schema.Record(Schema.String, Schema.String),
});

const CopiedSchema = Schema.NullOr(Schema.Struct({ key: Schema.String, ok: Schema.Boolean }));

const Model = Schema.Struct({
  quadrant: Schema.NullOr(Schema.String),
  slug: Schema.NullOr(Schema.String),
  isNavOpen: Schema.Boolean,
  isBuilderOpen: Schema.Boolean,
  copied: CopiedSchema,
  copySeq: Schema.Number,
  builder: BuilderSchema,
  exitFilter: Schema.String,
  exitOnlyRelevant: Schema.Boolean,
});
type Model = typeof Model.Type;

const docRouteOf = (route: SiteRoute): DocRoute =>
  route._tag === "DocsArticle" ? { quadrant: route.quadrant, slug: route.slug } : { quadrant: null, slug: null };

const docFor = (model: Pick<Model, "quadrant" | "slug">): DocEntry | undefined =>
  model.quadrant !== null && model.slug !== null && isDocQuadrant(model.quadrant) ? findDoc(model.quadrant, model.slug) : undefined;

/** Same string the Edge puts in <title> for this URL (SITE_TITLES, contracts.ts §11). */
const titleFor = (route: DocRoute): string => {
  if (route.slug === null) return SITE_TITLES.docsIndex;
  const doc = docFor(route);
  // Unknown articles are a real 404 at the Edge; the page shows its own not-found state.
  return doc === undefined ? SITE_TITLES.notFound : SITE_TITLES.doc(doc.title);
};

// ============================================================================
// Messages
// ============================================================================

const Message = defineMessageUnion({
  ChangedRoute: { route: DocRouteSchema },
  CompletedSetTitle: {},
  ClickedNavToggle: {},
  ClickedNavLink: {},
  ClickedCopy: { key: Schema.String, text: Schema.String },
  CompletedCopy: { key: Schema.String, ok: Schema.Boolean },
  ExpiredCopy: { seq: Schema.Number },
  ClickedOpenSearch: {},
  CompletedOpenSearch: {},
  ToggledBuilder: { open: Schema.Boolean },
  SelectedSubcommand: { sub: Schema.Literals(SUBCOMMAND_IDS) },
  SelectedMode: { mode: Schema.Literals(CHECK_MODE_IDS) },
  ToggledOption: { key: Schema.String },
  ChangedOptionValue: { key: Schema.String, value: Schema.String },
  ChangedSpec: { value: Schema.String },
  ChangedTrace: { value: Schema.String },
  ChangedSimParams: { value: Schema.String },
  ClickedResetBuilder: {},
  ChangedExitFilter: { value: Schema.String },
  ToggledExitRelevant: {},
});
type Message = typeof Message.Type;

// ============================================================================
// Commands
// ============================================================================

const SetTitle = Command.define("SetTitle", {
  args: { title: Schema.String },
  messages: [Message.CompletedSetTitle],
  execute: ({ title }) =>
    Effect.sync(() => {
      setPageTitle(title);
      return Message.CompletedSetTitle();
    }),
});

const CopyText = Command.define("CopyText", {
  args: { key: Schema.String, text: Schema.String },
  messages: [Message.CompletedCopy],
  execute: ({ key, text }) =>
    Effect.tryPromise({
      try: async () => {
        if (typeof navigator === "undefined" || navigator.clipboard === undefined) {
          throw new Error("Clipboard API unavailable (needs a secure context)");
        }
        await navigator.clipboard.writeText(text);
      },
      catch: (error) => error,
    }).pipe(
      Effect.match({
        onSuccess: () => Message.CompletedCopy({ key, ok: true }),
        onFailure: (error) => {
          console.error("[tiger-tla] docs: copy to clipboard failed:", error);
          return Message.CompletedCopy({ key, ok: false });
        },
      }),
    ),
});

const ExpireCopy = Command.define("ExpireCopy", {
  args: { seq: Schema.Number },
  messages: [Message.ExpiredCopy],
  execute: ({ seq }) => Effect.sleep(COPY_RESET_MS).pipe(Effect.as(Message.ExpiredCopy({ seq }))),
});

/** Same request PageContext.openSearch() makes: the router lazy-loads the palette. */
const OpenSearch = Command.define("OpenSearch", {
  args: {},
  messages: [Message.CompletedOpenSearch],
  execute: () =>
    Effect.sync(() => {
      window.dispatchEvent(new CustomEvent(SITE_EVENTS.OPEN_SEARCH, { detail: null }));
      return Message.CompletedOpenSearch();
    }),
});

// ============================================================================
// Update
// ============================================================================

type UpdateReturn = Update.Return<Model, Message>;

const withBuilder = (model: Model, next: BuilderState): UpdateReturn => ({
  model: modifyFields(model, {
    builder: () => ({
      sub: next.sub,
      mode: next.mode,
      spec: next.spec,
      trace: next.trace,
      simParams: next.simParams,
      on: [...next.on],
      values: { ...next.values },
    }),
  }),
});

const update = (model: Model, message: Message): UpdateReturn =>
  Message.match<UpdateReturn>(message, {
    ChangedRoute: ({ route }) => ({
      model: modifyFields(model, {
        quadrant: () => route.quadrant,
        slug: () => route.slug,
        isNavOpen: () => false,
      }),
      commands: [SetTitle({ title: titleFor(route) })],
    }),
    CompletedSetTitle: () => ({ model }),
    ClickedNavToggle: () => ({ model: modifyFields(model, { isNavOpen: (open) => !open }) }),
    ClickedNavLink: () => ({ model: modifyFields(model, { isNavOpen: () => false }) }),
    ClickedCopy: ({ key, text }) => ({ model, commands: [CopyText({ key, text })] }),
    CompletedCopy: ({ key, ok }) => {
      const seq = model.copySeq + 1;
      return {
        model: modifyFields(model, { copied: () => ({ key, ok }), copySeq: () => seq }),
        commands: [ExpireCopy({ seq })],
      };
    },
    ExpiredCopy: ({ seq }) => ({
      model: seq === model.copySeq ? modifyFields(model, { copied: () => null }) : model,
    }),
    ClickedOpenSearch: () => ({ model, commands: [OpenSearch({})] }),
    CompletedOpenSearch: () => ({ model }),
    ToggledBuilder: ({ open }) => ({ model: modifyFields(model, { isBuilderOpen: () => open }) }),
    SelectedSubcommand: ({ sub }) => withBuilder(model, { ...model.builder, sub }),
    SelectedMode: ({ mode }) => withBuilder(model, { ...model.builder, mode }),
    ToggledOption: ({ key }) => withBuilder(model, toggleOption(model.builder, key)),
    ChangedOptionValue: ({ key, value }) => withBuilder(model, setOptionValue(model.builder, key, value)),
    ChangedSpec: ({ value }) => withBuilder(model, { ...model.builder, spec: value }),
    ChangedTrace: ({ value }) => withBuilder(model, { ...model.builder, trace: value }),
    ChangedSimParams: ({ value }) => withBuilder(model, { ...model.builder, simParams: value }),
    ClickedResetBuilder: () => withBuilder(model, INITIAL_BUILDER),
    ChangedExitFilter: ({ value }) => ({ model: modifyFields(model, { exitFilter: () => value }) }),
    ToggledExitRelevant: () => ({ model: modifyFields(model, { exitOnlyRelevant: (only) => !only }) }),
  });

// ============================================================================
// Subscriptions + ports
// ============================================================================

const ports = { inbound: { route: Port.inbound(DocRouteSchema) }, outbound: {} };

const subscriptions = Subscription.make<Model, Message>()(() => ({
  route: Port.subscriptionEntry(ports.inbound.route, (route) => Message.ChangedRoute({ route })),
}));

// ============================================================================
// Parsed article cache
// ============================================================================

interface ParsedSection {
  readonly id: string;
  readonly heading: string;
  readonly blocks: ReadonlyArray<Block>;
}

interface ParsedDoc {
  readonly sections: ReadonlyArray<ParsedSection>;
  /** Body when the entry has no sections (rendered from `markdown`). */
  readonly body: ReadonlyArray<Block>;
  readonly toc: ReadonlyArray<HeadingRef>;
  readonly hasTla: boolean;
}

const parsedDocs = new WeakMap<DocEntry, ParsedDoc>();

const isCliDoc = (doc: DocEntry): boolean => doc.quadrant === CLI_DOC.quadrant && doc.slug === CLI_DOC.slug;

const parseDoc = (doc: DocEntry): ParsedDoc => {
  const cached = parsedDocs.get(doc);
  if (cached !== undefined) return cached;
  const reserved = ["main", "page-host", "docs-direct-answer", BUILDER_SECTION_ID, ...doc.sections.map((section) => section.id)];
  const slugs = new SlugRegistry(reserved);
  const toc: HeadingRef[] = isCliDoc(doc) ? [{ level: 2, id: BUILDER_SECTION_ID, text: "Command builder" }] : [];
  const sections = doc.sections.map((section): ParsedSection => {
    const blocks = parseMarkdown(section.bodyMarkdown, { slugs });
    toc.push({ level: 2, id: section.id, text: section.heading });
    for (const heading of collectHeadings(blocks, 3)) toc.push({ level: Math.max(3, heading.level), id: heading.id, text: heading.text });
    return { id: section.id, heading: section.heading, blocks };
  });
  let body: ReadonlyArray<Block> = [];
  if (sections.length === 0) {
    const all = parseMarkdown(doc.markdown, { slugs });
    // the page renders the title as its <h1>: drop a leading Markdown H1
    const first = all[0];
    body = first !== undefined && first.t === "heading" && first.level === 1 ? all.slice(1) : all;
    for (const heading of collectHeadings(body, 3)) toc.push({ level: Math.max(2, heading.level), id: heading.id, text: heading.text });
  }
  const parsed: ParsedDoc = {
    sections,
    body,
    toc,
    hasTla: sections.some((section) => hasTlaCode(section.blocks)) || hasTlaCode(body),
  };
  parsedDocs.set(doc, parsed);
  return parsed;
};

const playgroundHrefFor = (doc: DocEntry, parsed: ParsedDoc): string | null => {
  const related = doc.relatedPaths?.find((path) => path === "/playground" || path.startsWith("/playground?"));
  if (related !== undefined) return related;
  return parsed.hasTla ? "/playground" : null;
};

const learnTitle = (slug: string): string => {
  const text = slug.replace(/^\d+-/, "").replace(/-/g, " ");
  return `Learn ch. ${Number.parseInt(slug, 10)}: ${text.charAt(0).toUpperCase()}${text.slice(1)}`;
};

const relatedLabel = (path: string): string => {
  const doc = DOCS_CATALOG.find((entry) => entry.path === path);
  if (doc !== undefined) return doc.title;
  const learn = /^\/learn\/([^/?#]+)$/.exec(path);
  if (learn !== null && (LEARN_CHAPTER_SLUGS as ReadonlyArray<string>).includes(learn[1] ?? "")) return learnTitle(learn[1] ?? "");
  if (path === "/learn") return "Learn TLA+ interactively";
  if (path.startsWith("/playground")) return "Open in Playground";
  return path;
};

// ============================================================================
// View helpers
// ============================================================================

type H = HtmlBuilder<Message>;

const formatMinutes = (minutes: number): string => MINUTES_FORMAT.format(minutes);

/** Inline Markdown (code spans, emphasis, links) as VDOM: no raw backticks reach the page. */
const inline = (h: H, text: string): ReadonlyArray<Html | string> => renderInline(h, parseInline(text));
/** Same, for text that sits inside an `<a>`: links flatten to spans (no nested anchors). */
const inlinePlain = (h: H, text: string): ReadonlyArray<Html | string> => renderInlinePlain(h, parseInline(text));


/** One polite live region per page, outside the buttons, so "Copied" is announced once. */
const copyStatusText = (copied: Model["copied"]): string =>
  copied === null ? "" : copied.ok ? "Copied to clipboard." : "Copy failed: the clipboard is not available here.";

const copyButton = (h: H, model: Model, key: string, text: string, idle: string, extraClass = ""): Html => {
  const label = copyLabel(model.copied, key, idle);
  const state = label === idle ? "" : label === "Copied" ? " is-copied" : " is-failed";
  return h.button(
    [h.Type("button"), h.Class(`btn docs-copy-btn${extraClass}${state}`), h.OnClick(Message.ClickedCopy({ key, text }))],
    [label],
  );
};

// ============================================================================
// CLI command builder view
// ============================================================================

const OPTION_GROUP_ORDER: ReadonlyArray<BuilderOption["group"]> = ["Inputs", "Search", "Storage", "Mode", "Coverage", "Translation", "Output"];
const GROUP_LABEL: Readonly<Record<BuilderOption["group"], string>> = {
  Inputs: "Inputs",
  Search: "Search",
  Storage: "Disk & memory",
  Mode: "Mode settings",
  Coverage: "Trace coverage",
  Translation: "Translation",
  Output: "Output",
};

const issueFor = (issues: ReadonlyArray<{ readonly key: string; readonly message: string }>, key: string): string | null =>
  issues.find((issue) => issue.key === key)?.message ?? null;

const textField = (
  h: H,
  args: {
    readonly id: string;
    readonly label: string;
    readonly value: string;
    readonly placeholder: string;
    readonly issue: string | null;
    readonly onInput: (value: string) => Message;
  },
): Html =>
  h.div(
    [h.Class(`cb-field${args.issue === null ? "" : " has-issue"}`)],
    [
      h.label([h.For(args.id), h.Class("cb-field-label")], [args.label]),
      h.input([
        h.Id(args.id),
        h.Class("cb-input"),
        h.Type("text"),
        h.Value(args.value),
        h.Placeholder(args.placeholder),
        h.Spellcheck(false),
        h.Autocomplete("off"),
        h.OnInput(args.onInput),
        ...(args.issue === null ? [] : [h.AriaDescribedBy(`${args.id}-issue`), h.AriaInvalid(true)]),
      ]),
      args.issue === null ? h.empty : h.p([h.Id(`${args.id}-issue`), h.Class("cb-issue")], [...inline(h, args.issue)]),
    ],
  );

const optionRow = (h: H, model: Model, option: BuilderOption, issue: string | null, hint: string | null): Html => {
  const isOn = model.builder.on.includes(option.key);
  const id = `cb-opt-${option.key}`;
  const issueId = `${id}-issue`;
  const hintId = `${id}-hint`;
  const value = valueOf(model.builder, option);
  const invalid = issue === null ? [] : [h.AriaInvalid(true), h.AriaDescribedBy(issueId)];
  const control =
    option.kind === "toggle"
      ? h.empty
      : option.kind === "choice"
        ? h.select(
            [
              h.Class("cb-select"),
              h.AriaLabel(`${option.flag} value`),
              h.Disabled(!isOn),
              ...invalid,
              h.OnChange((next) => Message.ChangedOptionValue({ key: option.key, value: next })),
            ],
            (option.choices ?? []).map((choice) => h.option([h.Value(choice), h.Selected(choice === value)], [choice])),
          )
        : h.input([
            h.Class("cb-input cb-input-inline"),
            h.Type("text"),
            h.Value(value),
            h.Placeholder(option.argLabel ?? ""),
            h.AriaLabel(`${option.flag} ${option.argLabel ?? "value"}`),
            h.Disabled(!isOn),
            ...invalid,
            h.Spellcheck(false),
            h.Autocomplete("off"),
            h.OnInput((next) => Message.ChangedOptionValue({ key: option.key, value: next })),
          ]);
  return h.li(
    [h.Class(`cb-opt${isOn ? " is-on" : ""}${issue === null ? "" : " has-issue"}`)],
    [
      h.div(
        [h.Class("cb-opt-main")],
        [
          // checkbox + flag in one <label>: the whole row is the hit area
          h.label(
            [h.Class("cb-opt-label")],
            [
              h.input([
                h.Id(id),
                h.Class("cb-check"),
                h.Type("checkbox"),
                h.Checked(isOn),
                ...(hint === null ? [] : [h.AriaDescribedBy(hintId)]),
                h.OnChange(() => Message.ToggledOption({ key: option.key })),
              ]),
              h.code([h.Class("cb-flag")], [option.attached === true ? `${option.flag}${option.argLabel ?? ""}` : option.flag]),
              option.kind === "toggle" || option.attached === true ? h.empty : h.span([h.Class("cb-arg")], [option.argLabel ?? ""]),
            ],
          ),
          control,
        ],
      ),
      issue === null ? h.empty : h.p([h.Id(issueId), h.Class("cb-issue")], [...inline(h, issue)]),
      hint === null ? h.empty : h.p([h.Id(hintId), h.Class("cb-hint")], [...inline(h, hint)]),
    ],
  );
};

/**
 * Single-select segmented control with the radio-group keyboard model: one tab
 * stop (the selected segment), arrows / Home / End move and select, Space and
 * Enter select. `idPrefix` must be unique per page (the builder renders once).
 */
const segmented = <Id extends string>(
  h: H,
  args: {
    readonly label: string;
    readonly idPrefix: string;
    readonly className: string;
    readonly items: ReadonlyArray<{ readonly id: Id; readonly label: string; readonly title?: string }>;
    readonly selected: Id;
    readonly onSelect: (id: Id) => Message;
  },
): Html => {
  const { items } = args;
  const domId = (id: Id): string => `${args.idPrefix}-${id}`;
  const targetIndex = (index: number, key: string): number | null => {
    switch (key) {
      case "ArrowRight":
      case "ArrowDown":
        return (index + 1) % items.length;
      case "ArrowLeft":
      case "ArrowUp":
        return (index - 1 + items.length) % items.length;
      case "Home":
        return 0;
      case "End":
        return items.length - 1;
      case " ":
      case "Enter":
        return index;
      default:
        return null;
    }
  };
  return h.div(
    [h.Class(`cb-seg ${args.className}`), h.Role("radiogroup"), h.AriaLabel(args.label)],
    items.map((item, index) => {
      const isSelected = item.id === args.selected;
      return h.button(
        [
          h.Type("button"),
          h.Id(domId(item.id)),
          h.Class("cb-seg-btn"),
          h.Role("radio"),
          h.AriaChecked(isSelected),
          h.Tabindex(isSelected ? 0 : -1),
          h.OnClick(args.onSelect(item.id)),
          h.OnKeyDownFocus((key, modifiers) => {
            if (modifiers.altKey || modifiers.ctrlKey || modifiers.metaKey) return Option.none();
            const next = targetIndex(index, key);
            const target = next === null ? undefined : items[next];
            return target === undefined ? Option.none() : Option.some({ focusSelector: `#${domId(target.id)}`, message: args.onSelect(target.id) });
          }),
          ...(item.title === undefined ? [] : [h.Title(item.title)]),
        ],
        [item.label],
      );
    }),
  );
};

const viewBuilder = (h: H, model: Model, headingLevel: 2 | 3): Html => {
  const state = model.builder;
  const built = buildCommand(state, CLI_FLAGS);
  const sub = SUBCOMMANDS.find((entry) => entry.id === state.sub) ?? SUBCOMMANDS[0];
  const applicable = BUILDER_OPTIONS.filter((option) => optionApplies(option, state));
  const ignored =
    state.sub === "check"
      ? BUILDER_OPTIONS.filter((option) => option.sub === "check" && !optionApplies(option, state) && option.group !== "Mode" && option.group !== "Coverage")
      : [];
  const mode = CHECK_MODES.find((entry) => entry.id === state.mode);
  const title = "Command builder";
  const possible = new Set(built.exitCodes);
  const exitRows = filterExitCodes(EXIT_CODES, model.exitFilter).filter((entry) => !model.exitOnlyRelevant || possible.has(entry.code));

  return h.div(
    [h.Class("cli-builder")],
    [
      h.div(
        [h.Class("cb-head")],
        [
          headingLevel === 2 ? h.h2([h.Class("cb-title")], [title]) : h.h3([h.Class("cb-title")], [title]),
          h.button([h.Type("button"), h.Class("btn btn-ghost cb-reset"), h.OnClick(Message.ClickedResetBuilder())], ["Reset"]),
        ],
      ),
      // subcommand
      segmented(h, {
        label: "Subcommand",
        idPrefix: "cb-sub",
        className: "cb-seg-subs",
        items: SUBCOMMANDS,
        selected: state.sub,
        onSelect: (id) => Message.SelectedSubcommand({ sub: id }),
      }),
      h.p([h.Class("cb-blurb")], [...inline(h, sub?.blurb ?? ""), " ", h.code([h.Class("cb-usage")], [sub?.usage ?? ""])]),
      // check mode
      state.sub === "check"
        ? h.div(
            [h.Class("cb-modes")],
            [
              h.p([h.Class("cb-label"), h.AriaHidden(true)], ["Run mode"]),
              segmented(h, {
                label: "Run mode",
                idPrefix: "cb-mode",
                className: "cb-seg-modes",
                items: CHECK_MODES.map((entry) => ({ id: entry.id, label: entry.label, title: entry.flag ?? "default" })),
                selected: state.mode,
                onSelect: (id) => Message.SelectedMode({ mode: id }),
              }),
              h.p([h.Class("cb-blurb")], [...inline(h, mode?.blurb ?? "")]),
            ],
          )
        : h.empty,
      // positional inputs
      state.sub === "lsp"
        ? h.p([h.Class("cb-blurb cb-note")], ["No options: the editor talks LSP 3.17 JSON-RPC to it over stdin/stdout."])
        : h.div(
            [h.Class("cb-fields")],
            [
              textField(h, {
                id: "cb-spec",
                label: state.sub === "pcal" ? "FILE" : "SPEC",
                value: state.spec,
                placeholder: "Spec.tla",
                issue: issueFor(built.issues, "spec"),
                onInput: (value) => Message.ChangedSpec({ value }),
              }),
              state.sub === "conform" || (state.sub === "check" && state.mode === "trace")
                ? textField(h, {
                    id: "cb-trace",
                    label: state.sub === "conform" ? "TRACE" : "--trace FILE|-",
                    value: state.trace,
                    placeholder: "trace.ndjson",
                    issue: issueFor(built.issues, "trace"),
                    onInput: (value) => Message.ChangedTrace({ value }),
                  })
                : h.empty,
              state.sub === "check" && state.mode === "simulate"
                ? textField(h, {
                    id: "cb-sim",
                    label: "-simulate PARAMS",
                    value: state.simParams,
                    placeholder: "num=10,stats=basic",
                    issue: issueFor(built.issues, "simParams"),
                    onInput: (value) => Message.ChangedSimParams({ value }),
                  })
                : h.empty,
            ],
          ),
      // options grouped
      ...OPTION_GROUP_ORDER.map((group) => {
        const options = applicable.filter((option) => option.group === group);
        if (options.length === 0) return h.empty;
        return h.fieldset(
          [h.Class("cb-group")],
          [
            h.legend([h.Class("cb-label")], [GROUP_LABEL[group]]),
            h.ul([h.Class("cb-opts")], options.map((option) => optionRow(h, model, option, issueFor(built.issues, option.key), issueFor(built.hints, option.key)))),
          ],
        );
      }),
      ignored.length === 0
        ? h.empty
        : h.p(
            [h.Class("cb-ignored")],
            [
              `Not read in ${mode?.label ?? state.mode} mode: `,
              ...ignored.flatMap((option, index) => [index === 0 ? "" : " ", h.code([], [option.flag])]),
            ],
          ),
      // output
      h.div(
        [h.Class("cb-output")],
        [
          h.div(
            [h.Class("cb-output-bar")],
            [h.span([h.Class("cb-label")], ["Command"]), copyButton(h, model, "builder:command", built.text, "Copy command", " btn-ghost cb-copy")],
          ),
          h.pre([h.Class("cb-command"), h.Tabindex(0), h.AriaLabel("Assembled command")], [h.code([], [h.span([h.Class("cb-prompt"), h.AriaHidden(true)], ["$ "]), built.text])]),
          // persistent polite region: mounted once, only its text changes
          h.div(
            [h.Class("cb-issues-region"), h.Role("status"), h.AriaLive("polite")],
            built.issues.length === 0
              ? []
              : [
                  h.p([h.Class("sr-only")], [`${built.issues.length} ${built.issues.length === 1 ? "problem" : "problems"}; left out of the command:`]),
                  h.ul([h.Class("cb-issues")], built.issues.map((issue) => h.li([], [...inline(h, issue.message)]))),
                ],
          ),
        ],
      ),
      // explanation
      h.div(
        [h.Class("cb-explain")],
        [
          h.p([h.Class("cb-label")], ["What it does"]),
          built.active.length === 0
            ? h.p([h.Class("cb-blurb")], [...inline(h, state.sub === "check" ? "Defaults: exhaustive check of every invariant and property in the `.cfg`, with deadlock checking on." : sub?.blurb ?? "")])
            : h.dl(
                [h.Class("cb-dl")],
                built.active.flatMap((flag) => [h.dt([], [h.code([], [flag.display])]), h.dd([], [...inline(h, flag.summary)])]),
              ),
        ],
      ),
      // exit codes
      h.div(
        [h.Class("cb-exit")],
        [
          h.div(
            [h.Class("cb-exit-bar")],
            [
              h.p([h.Class("cb-label")], ["Exit codes"]),
              h.input([
                h.Class("cb-input cb-exit-filter"),
                h.Type("search"),
                h.Value(model.exitFilter),
                h.Placeholder("Filter: 12, deadlock, trace…"),
                h.AriaLabel("Filter exit codes"),
                h.OnInput((value) => Message.ChangedExitFilter({ value })),
              ]),
              h.label(
                [h.Class("cb-exit-only")],
                [
                  h.input([h.Type("checkbox"), h.Checked(model.exitOnlyRelevant), h.OnChange(() => Message.ToggledExitRelevant())]),
                  h.span([], ["Only codes this command can return"]),
                ],
              ),
            ],
          ),
          EXIT_CODES.length === 0
            ? h.p([h.Class("cb-blurb")], ["No exit codes to show."])
            : exitRows.length === 0
              ? h.p([h.Class("cb-blurb")], [`No exit code matches “${model.exitFilter.trim()}”.`])
              : h.div(
                  [h.Class("md-table-wrap"), h.Tabindex(0), h.Role("region"), h.AriaLabel("Exit codes")],
                  [
                    h.table(
                      [h.Class("md-table cb-exit-table")],
                      [
                        h.thead([], [h.tr([], [h.th([h.Scope("col"), h.Class("md-align-right")], ["Code"]), h.th([h.Scope("col")], ["Name"]), h.th([h.Scope("col")], ["Meaning"])])]),
                        h.tbody(
                          [],
                          exitRows.map((entry) =>
                            h.tr(
                              [h.Class(possible.has(entry.code) ? "is-possible" : "is-impossible")],
                              [
                                h.td([h.Class("md-align-right cb-code tabular")], [String(entry.code)]),
                                h.td([], [h.code([], [entry.name])]),
                                h.td([], [...inline(h, entry.meaning)]),
                              ],
                            ),
                          ),
                        ),
                      ],
                    ),
                  ],
                ),
          h.p(
            [h.Class("cb-legend")],
            [h.span([h.Class("cb-swatch"), h.AriaHidden(true)], []), " Highlighted rows: codes this command line can return."],
          ),
        ],
      ),
    ],
  );
};

// ============================================================================
// Landing view (/docs)
// ============================================================================

const viewLanding = (h: H, model: Model): Html => {
  const firstTutorial = docsInQuadrant(DOCS_CATALOG, "tutorials")[0];
  const cliDoc = findDoc(CLI_DOC.quadrant, CLI_DOC.slug);

  const compassCard = (quadrant: (typeof COMPASS_ORDER)[number]): Html => {
    const meta = QUADRANT_META[quadrant];
    const docs = docsInQuadrant(DOCS_CATALOG, quadrant);
    return h.section(
      // Tutorials is the one figure on the ground (paper on the dark desk): start here.
      [h.Class(quadrant === "tutorials" ? "compass-card surface-figure" : "compass-card"), h.DataAttribute("quadrant", quadrant), h.AriaLabelledBy(`compass-${quadrant}`)],
      [
        h.header(
          [h.Class("compass-card-head")],
          [
            h.h2([h.Id(`compass-${quadrant}`), h.Class("compass-title")], [meta.label]),
            h.p([h.Class("compass-role")], [meta.role]),
          ],
        ),
        docs.length === 0
          ? h.p([h.Class("compass-empty")], ["No docs in this quadrant yet."])
          : h.ol(
              [h.Class("compass-list")],
              docs.map((doc) =>
                h.li(
                  [],
                  [
                    h.a(
                      [h.Href(doc.path), h.Class("compass-link")],
                      [h.span([h.Class("compass-link-title")], [doc.title]), h.span([h.Class("compass-link-desc")], [...inlinePlain(h, doc.description)])],
                    ),
                    h.span([h.Class("compass-min tabular")], [formatMinutes(readingMinutes(doc))]),
                  ],
                ),
              ),
            ),
      ],
    );
  };

  return h.div(
    [h.Class("docs-landing container")],
    [
      h.header(
        [h.Class("docs-hero")],
        [
          h.h1([h.Class("docs-hero-title")], ["Every flag and exit code, written down."]),
          h.p(
            [h.Class("docs-hero-lead")],
            ["Start with the tutorial. Reach for a guide when you have one job: migrate from TLC, wire CI, validate a trace. The reference has the exact flag."],
          ),
          h.div(
            [h.Class("docs-hero-actions")],
            [
              firstTutorial === undefined ? h.empty : h.a([h.Href(firstTutorial.path), h.Class("btn btn-primary")], ["Start the tutorial"]),
              cliDoc === undefined ? h.empty : h.a([h.Href(cliDoc.path), h.Class("btn btn-ghost")], ["CLI reference"]),
            ],
          ),
        ],
      ),
      h.div([h.Class("compass")], [h.div([h.Class("compass-grid")], COMPASS_ORDER.map(compassCard))]),
      h.details(
        [h.Class("docs-builder-panel"), h.Id(BUILDER_SECTION_ID), h.Open(model.isBuilderOpen), h.OnToggle((open) => Message.ToggledBuilder({ open }))],
        [
          h.summary(
            [h.Class("docs-builder-summary")],
            [
              h.span([h.Class("docs-builder-summary-title")], ["Command builder"]),
              h.span([h.Class("docs-builder-summary-hint")], ["Pick flags, copy the command, see its exit codes."]),
            ],
          ),
          model.isBuilderOpen ? viewBuilder(h, model, 3) : h.empty,
        ],
      ),
      h.div(
        [h.Class("docs-cards")],
        [
          h.section(
            [h.Class("docs-card")],
            [
              h.h2([h.Class("docs-card-title")], ["Docs for coding agents"]),
              h.p([], ["Plain-text versions of these docs, plus a skill file that teaches an agent the CLI."]),
              h.ul(
                [h.Class("docs-card-links")],
                [
                  h.li([], [h.a([h.Href("/skill.md")], [h.code([], ["/skill.md"])]), " agent skill"]),
                  h.li([], [h.a([h.Href("/llms.txt")], [h.code([], ["/llms.txt"])]), " index"]),
                  h.li([], [h.a([h.Href("/llms-full.txt")], [h.code([], ["/llms-full.txt"])]), " everything in one file"]),
                  h.li([], [h.a([h.Href("/docs.md")], [h.code([], ["/docs.md"])]), " this page as Markdown"]),
                ],
              ),
            ],
          ),
          h.section(
            [h.Class("docs-card")],
            [
              h.h2([h.Class("docs-card-title")], ["New to TLA+?"]),
              h.p([], ["Eight interactive chapters, each with a playable toy, a bilingual spec and a live model check in your browser."]),
              h.p([], [h.a([h.Href("/learn"), h.Class("btn")], ["Open the Learn track"]), " ", h.a([h.Href("/playground"), h.Class("btn btn-ghost")], ["Playground"])]),
            ],
          ),
        ],
      ),
    ],
  );
};

// ============================================================================
// Article view (/docs/:quadrant/:slug)
// ============================================================================

const viewSidebar = (h: H, model: Model, current: DocEntry | undefined): Html =>
  h.nav(
    [h.Id("docs-sidebar"), h.Class(`docs-sidebar${model.isNavOpen ? " is-open" : ""}`), h.AriaLabel("Documentation")],
    [
      h.a([h.Href("/docs"), h.Class("docs-sidebar-home"), h.OnClick(Message.ClickedNavLink())], ["All docs"]),
      ...DOC_QUADRANTS.map((quadrant) => {
        const docs = docsInQuadrant(DOCS_CATALOG, quadrant);
        return h.div(
          [h.Class("docs-sidebar-group")],
          [
            h.p([h.Class("docs-sidebar-head eyebrow")], [QUADRANT_META[quadrant].label]),
            docs.length === 0
              ? h.p([h.Class("docs-sidebar-empty")], ["No docs yet"])
              : h.ul(
                  [],
                  docs.map((doc) => {
                    const isCurrent = current !== undefined && current.quadrant === doc.quadrant && current.slug === doc.slug;
                    return h.li(
                      [],
                      [
                        h.a(
                          [
                            h.Href(doc.path),
                            h.Class(`docs-sidebar-link${isCurrent ? " is-current" : ""}`),
                            ...(isCurrent ? [h.AriaCurrent("page")] : []),
                            h.OnClick(Message.ClickedNavLink()),
                          ],
                          [doc.title],
                        ),
                      ],
                    );
                  }),
                ),
          ],
        );
      }),
    ],
  );

const viewToc = (h: H, toc: ReadonlyArray<HeadingRef>): Html =>
  h.ul(
    [h.Class("docs-toc-list")],
    toc.map((entry) => h.li([h.Class(`docs-toc-item docs-toc-l${entry.level}`)], [h.a([h.Href(`#${entry.id}`)], [entry.text])])),
  );

const viewArticle = (h: H, model: Model, doc: DocEntry): Html => {
  const parsed = parseDoc(doc);
  const meta = QUADRANT_META[doc.quadrant];
  const { prev, next } = neighboursOf(DOCS_CATALOG, doc);
  const playground = playgroundHrefFor(doc, parsed);
  const keyPrefix = `${doc.quadrant}/${doc.slug}`;
  const renderCtx = { h, keyPrefix, copied: model.copied as CopyState, onCopy: (key: string, text: string) => Message.ClickedCopy({ key, text }) };
  const related = (doc.relatedPaths ?? []).filter((path) => !path.startsWith("/playground"));

  return h.div(
    [h.Class("docs-layout container")],
    [
      h.button(
        [
          h.Type("button"),
          h.Class("btn docs-nav-toggle"),
          h.AriaExpanded(model.isNavOpen),
          h.AriaControls("docs-sidebar"),
          h.OnClick(Message.ClickedNavToggle()),
        ],
        [model.isNavOpen ? "Close docs menu" : `Docs menu · ${meta.label}`],
      ),
      viewSidebar(h, model, doc),
      h.article(
        [h.Class("docs-article"), h.AriaLabelledBy("docs-article-title")],
        [
          // Crumbs left, page tools right: one row, wraps under the crumbs when narrow.
          h.div(
            [h.Class("docs-topline")],
            [
              h.nav(
                [h.Class("docs-crumbs"), h.AriaLabel("Breadcrumb")],
                [h.a([h.Href("/docs")], ["Docs"]), h.span([h.AriaHidden(true)], [" / "]), h.span([], [meta.label])],
              ),
              h.div(
                [h.Class("docs-utility"), h.Role("toolbar"), h.AriaLabel("Page tools")],
                [
                  h.a([h.Href(markdownHrefOf(doc)), h.Class("btn btn-ghost docs-utility-btn")], ["Markdown (.md)"]),
                  copyButton(h, model, `page:${keyPrefix}`, pageMarkdown(doc), "Copy as Markdown", " btn-ghost docs-utility-btn"),
                  playground === null ? h.empty : h.a([h.Href(playground), h.Class("btn btn-ghost docs-utility-btn")], ["Open in Playground →"]),
                ],
              ),
            ],
          ),
          h.header(
            [h.Class("docs-article-head")],
            [
              h.h1([h.Id("docs-article-title"), h.Class("docs-article-title")], [doc.title]),
              h.p([h.Id("docs-direct-answer"), h.Class("docs-article-lead")], [...inline(h, doc.directAnswer)]),
              h.p([h.Class("docs-article-meta tabular")], [`${formatMinutes(readingMinutes(doc))} read`]),
            ],
          ),
          parsed.toc.length === 0
            ? h.empty
            : h.details(
                [h.Class("docs-toc-disclosure")],
                [h.summary([], ["On this page"]), viewToc(h, parsed.toc)],
              ),
          isCliDoc(doc)
            ? h.section([h.Id(BUILDER_SECTION_ID), h.Class("docs-section docs-builder-inline")], [viewBuilder(h, model, 2)])
            : h.empty,
          h.div(
            [h.Class("docs-prose")],
            parsed.sections.length > 0
              ? parsed.sections.map((section) =>
                  h.section(
                    [h.Class("docs-section"), h.AriaLabelledBy(section.id)],
                    [
                      h.h2(
                        [h.Id(section.id), h.Class("md-h md-h2")],
                        [section.heading, h.a([h.Href(`#${section.id}`), h.Class("md-anchor"), h.AriaLabel(`Link to “${section.heading}”`)], ["#"])],
                      ),
                      ...renderBlocks(renderCtx, section.blocks, section.id),
                    ],
                  ),
                )
              : [...renderBlocks(renderCtx, parsed.body, "body")],
          ),
          related.length === 0
            ? h.empty
            : h.aside(
                [h.Class("docs-related"), h.AriaLabel("Related")],
                [h.p([h.Class("eyebrow")], ["Related"]), h.ul([], related.map((path) => h.li([], [h.a([h.Href(path)], [relatedLabel(path)])])))],
              ),
          h.nav(
            [h.Class("docs-pager"), h.AriaLabel("Previous and next doc")],
            [
              prev === undefined
                ? h.span([h.Class("docs-pager-spacer")], [])
                : h.a(
                    [h.Href(prev.path), h.Class("docs-pager-link docs-pager-prev"), h.Rel("prev")],
                    [h.span([h.Class("eyebrow")], [`← ${QUADRANT_META[prev.quadrant].short}`]), h.span([h.Class("docs-pager-title")], [prev.title])],
                  ),
              next === undefined
                ? h.span([h.Class("docs-pager-spacer")], [])
                : h.a(
                    [h.Href(next.path), h.Class("docs-pager-link docs-pager-next"), h.Rel("next")],
                    [h.span([h.Class("eyebrow")], [`${QUADRANT_META[next.quadrant].short} →`]), h.span([h.Class("docs-pager-title")], [next.title])],
                  ),
            ],
          ),
        ],
      ),
      parsed.toc.length === 0
        ? h.empty
        : h.aside([h.Class("docs-toc"), h.AriaLabel("On this page")], [h.p([h.Class("eyebrow")], ["On this page"]), viewToc(h, parsed.toc)]),
    ],
  );
};

const viewNotFound = (h: H, model: Model): Html => {
  const quadrant = model.quadrant !== null && isDocQuadrant(model.quadrant) ? model.quadrant : null;
  const suggestions = quadrant === null ? orderDocs(DOCS_CATALOG).slice(0, 6) : docsInQuadrant(DOCS_CATALOG, quadrant);
  return h.div(
    [h.Class("docs-layout docs-layout-notfound container")],
    [
      h.button(
        [h.Type("button"), h.Class("btn docs-nav-toggle"), h.AriaExpanded(model.isNavOpen), h.AriaControls("docs-sidebar"), h.OnClick(Message.ClickedNavToggle())],
        [model.isNavOpen ? "Close docs menu" : "Docs menu"],
      ),
      viewSidebar(h, model, undefined),
      h.article(
        [h.Class("docs-article docs-notfound")],
        [
          h.h1([h.Class("docs-article-title")], ["This doc does not exist"]),
          h.p([h.Class("docs-article-desc")], ["Nothing lives at ", h.code([], [`/docs/${model.quadrant ?? ""}/${model.slug ?? ""}`]), ". It may have moved or the link has a typo."]),
          h.div(
            [h.Class("docs-hero-actions")],
            [
              h.button([h.Type("button"), h.Class("btn btn-primary"), h.OnClick(Message.ClickedOpenSearch())], ["Search docs ", h.span([h.Class("kbd docs-kbd")], ["⌘K"])]),
              h.a([h.Href("/docs"), h.Class("btn")], ["All docs"]),
            ],
          ),
          suggestions.length === 0
            ? h.empty
            : h.div(
                [h.Class("docs-related")],
                [
                  h.p([h.Class("eyebrow")], [quadrant === null ? "Popular docs" : `${QUADRANT_META[quadrant].label} docs`]),
                  h.ul([], suggestions.map((doc) => h.li([], [h.a([h.Href(doc.path)], [doc.title])]))),
                ],
              ),
        ],
      ),
    ],
  );
};

const view = (model: Model, h: H): Html => {
  const doc = docFor(model);
  return h.div(
    [h.Class("docs-root")],
    [
      model.slug === null ? viewLanding(h, model) : doc === undefined ? viewNotFound(h, model) : viewArticle(h, model, doc),
      h.p([h.Class("sr-only"), h.Role("status"), h.AriaLive("polite")], [copyStatusText(model.copied)]),
    ],
  );
};

// ============================================================================
// Hash anchors after an async render
// ============================================================================

const HASH_SCROLL_MAX_FRAMES = 30;

/**
 * The router settles a navigation synchronously, before the Foldkit view has
 * patched the new article in, so `#section` targets do not exist yet and it
 * falls back to the top. Re-try on the next frames until the target is inside
 * the docs page (min. 2 frames so a stale node from the previous article is not used).
 */
const scrollToHashWhenRendered = (): (() => void) => {
  let frame = 0;
  let handle = 0;
  const raw = window.location.hash.slice(1);
  if (raw === "") return () => {};
  let id = raw;
  try {
    id = decodeURIComponent(raw);
  } catch {
    id = raw;
  }
  const tick = (): void => {
    frame += 1;
    const target = frame >= 2 ? document.getElementById(id) : null;
    // Foldkit's first patch replaces the mount node, so match on the page root, not `container`
    if (target !== null && target.closest(".docs-root") !== null) {
      target.scrollIntoView({ block: "start" });
      return;
    }
    if (frame < HASH_SCROLL_MAX_FRAMES) handle = requestAnimationFrame(tick);
  };
  handle = requestAnimationFrame(tick);
  return () => cancelAnimationFrame(handle);
};

// ============================================================================
// PageView
// ============================================================================

const initialModel = (route: DocRoute): Model => ({
  quadrant: route.quadrant,
  slug: route.slug,
  isNavOpen: false,
  isBuilderOpen: false,
  copied: null,
  copySeq: 0,
  builder: {
    sub: INITIAL_BUILDER.sub,
    mode: INITIAL_BUILDER.mode,
    spec: INITIAL_BUILDER.spec,
    trace: INITIAL_BUILDER.trace,
    simParams: INITIAL_BUILDER.simParams,
    on: [...INITIAL_BUILDER.on],
    values: { ...INITIAL_BUILDER.values },
  },
  exitFilter: "",
  exitOnlyRelevant: false,
});

export const docsPage: PageView = {
  id: "docs",
  mount: (container, ctx) => {
    const handle = Runtime.embed(
      Runtime.makeElement({
        Model,
        init: () => {
          const route = docRouteOf(ctx.route);
          return { model: initialModel(route), commands: [SetTitle({ title: titleFor(route) })] };
        },
        update,
        view,
        subscriptions,
        ports,
        container,
      }),
    );
    let cancelHashScroll = scrollToHashWhenRendered();
    return {
      updateRoute: (route) => {
        handle.ports.route.send(docRouteOf(route));
        cancelHashScroll();
        cancelHashScroll = scrollToHashWhenRendered();
      },
      dispose: () => {
        cancelHashScroll();
        handle.dispose();
      },
    };
  },
};
