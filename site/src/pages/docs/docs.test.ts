import { describe, expect, test } from "bun:test";

import { LEARN_CHAPTER_SLUGS, type DocEntry } from "../../contracts.ts";
import { DOCS_CATALOG } from "../../content/docs/index.ts";
import { LEARN_CHAPTERS } from "../learn/chapters/index.ts";
import { neighboursOf, orderDocs, pageMarkdown, readingMinutes } from "./catalog.ts";
import {
  BUILDER_OPTIONS,
  INITIAL_BUILDER,
  buildCommand,
  exitCodesFor,
  filterExitCodes,
  shellQuote,
  toggleOption,
  setOptionValue,
  validateDepth,
  validateSimParams,
  validateWorkers,
  type BuilderState,
} from "./cliBuilder.ts";
import { SlugRegistry, collectHeadings, inlineText, parseInline, parseMarkdown, safeHref, stripFrontmatter, type Block } from "./markdown.ts";
import { buildDocItems, buildLearnItems, buildPresetItems, parsePresetModule, searchItems } from "./searchIndex.ts";

// ---------------------------------------------------------------------------
// Markdown
// ---------------------------------------------------------------------------

describe("markdown", () => {
  test("strips YAML frontmatter", () => {
    expect(stripFrontmatter("---\ntitle: x\n---\n# Hi\n")).toBe("# Hi\n");
    expect(stripFrontmatter("# no frontmatter")).toBe("# no frontmatter");
  });

  test("raw HTML stays literal text (never markup)", () => {
    const blocks = parseMarkdown('<script>alert("x")</script>\n\nHello <b>there</b>');
    expect(blocks).toHaveLength(2);
    const first = blocks[0];
    expect(first?.t).toBe("paragraph");
    if (first?.t === "paragraph") expect(inlineText(first.c)).toBe('<script>alert("x")</script>');
  });

  test("rejects javascript: and data: links", () => {
    expect(safeHref("javascript:alert(1)")).toBeNull();
    expect(safeHref("JaVaScRiPt:alert(1)")).toBeNull();
    expect(safeHref("data:text/html,x")).toBeNull();
    expect(safeHref("//evil.example")).toBeNull();
    // the URL parser strips tab/LF/CR and treats `\` as `/`
    expect(safeHref("java\tscript:alert(1)")).toBeNull();
    expect(safeHref("java\nscript:alert(1)")).toBeNull();
    expect(safeHref("\u0001javascript:alert(1)")).toBeNull();
    expect(safeHref("/\\evil.example")).toBeNull();
    expect(safeHref("/docs path")).toBeNull();
    expect(safeHref("/docs/reference/cli.md")).toBe("/docs/reference/cli.md");
    expect(safeHref("https://github.com/voiys/tiger-tla")).toBe("https://github.com/voiys/tiger-tla");
    const inline = parseInline("[click](javascript:alert(1))");
    expect(inline.some((node) => node.t === "link")).toBe(false);
    expect(inlineText(inline)).toBe("click");
  });

  test("inline: code, strong, em, links, escapes", () => {
    const nodes = parseInline("Run `ttla -json` **now**, *please* see [docs](/docs) \\*not em\\* snake_case_name");
    expect(nodes.map((node) => node.t)).toEqual(["text", "code", "text", "strong", "text", "em", "text", "link", "text"]);
    expect(inlineText(nodes)).toBe("Run ttla -json now, please see docs *not em* snake_case_name");
  });

  test("fenced code keeps content verbatim", () => {
    const blocks = parseMarkdown("```tla\nInit == x = 0\n  Next == x' = x + 1\n```\n");
    expect(blocks).toEqual([{ t: "code", lang: "tla", text: "Init == x = 0\n  Next == x' = x + 1" }]);
  });

  test("GFM table with alignment, escaped pipes and code spans", () => {
    const blocks = parseMarkdown("| Code | Meaning |\n|---:|:---|\n| `0` | ok \\| fine |\n| `12` | `a|b` safety |\n");
    const table = blocks[0];
    expect(table?.t).toBe("table");
    if (table?.t !== "table") return;
    expect(table.align).toEqual(["right", "left"]);
    expect(table.rows).toHaveLength(2);
    expect(inlineText(table.rows[0]?.[1] ?? [])).toBe("ok | fine");
    expect(inlineText(table.rows[1]?.[1] ?? [])).toBe("a|b safety");
  });

  test("callouts from GFM alerts and bold leads", () => {
    const blocks = parseMarkdown("> [!TIP]\n> Use `-workers auto`.\n\n> **Pitfall:** forgetting UNCHANGED.\n\n> plain quote");
    expect(blocks.map((block) => block.t)).toEqual(["callout", "callout", "quote"]);
    const [tip, pitfall] = blocks;
    if (tip?.t === "callout") expect(tip.kind).toBe("tip");
    if (pitfall?.t === "callout") {
      expect(pitfall.kind).toBe("pitfall");
      const para = pitfall.c[0];
      if (para?.t === "paragraph") expect(inlineText(para.c)).toBe("forgetting UNCHANGED.");
    }
  });

  test("nested lists and ordered start", () => {
    const blocks = parseMarkdown("3. three\n4. four\n   - nested a\n   - nested b\n");
    const list = blocks[0];
    expect(list?.t).toBe("list");
    if (list?.t !== "list") return;
    expect(list.ordered).toBe(true);
    expect(list.start).toBe(3);
    expect(list.items).toHaveLength(2);
    const nested = list.items[1]?.find((block): block is Extract<Block, { t: "list" }> => block.t === "list");
    expect(nested?.items).toHaveLength(2);
  });

  test("heading ids are unique and avoid reserved ids", () => {
    const slugs = new SlugRegistry(["usage"]);
    const blocks = parseMarkdown("## Usage\n\n### Exit codes\n\n### Exit codes\n", { slugs });
    expect(collectHeadings(blocks).map((heading) => heading.id)).toEqual(["usage-1", "exit-codes", "exit-codes-1"]);
  });
});

// ---------------------------------------------------------------------------
// CLI builder
// ---------------------------------------------------------------------------

const withOn = (state: BuilderState, ...keys: string[]): BuilderState => keys.reduce(toggleOption, state);

describe("cli builder", () => {
  test("default command", () => {
    expect(buildCommand(INITIAL_BUILDER).text).toBe("ttla -workers auto --diff-trace Spec.tla");
  });

  test("every builder flag is a real flag in src/main.zig usage", async () => {
    const usage = await Bun.file(new URL("../../../../src/main.zig", import.meta.url)).text();
    for (const option of BUILDER_OPTIONS) {
      const flag = option.flag.replace(/=$/, "");
      expect(usage.includes(`"${flag}"`) || usage.includes(` ${flag}`) || usage.includes(`${flag}=`)).toBe(true);
    }
  });

  test("run modes are exclusive and only offer options the mode reads", () => {
    const base = withOn(INITIAL_BUILDER, "deadlock", "por", "json");
    const prove = buildCommand({ ...base, mode: "prove" });
    expect(prove.argv).toContain("--prove");
    expect(prove.argv).not.toContain("--por");
    expect(prove.argv).not.toContain("-deadlock");
    expect(prove.argv).toContain("-json");
    const trace = buildCommand({ ...base, mode: "trace" });
    // trace_options().json_output = opts.json: -json is read in trace mode too
    expect(trace.text).toBe("ttla --trace trace.ndjson -json Spec.tla");
    expect(trace.argv).not.toContain("--prove");
  });

  test("-simulate params come right after the flag and are validated", () => {
    const sim = buildCommand({ ...INITIAL_BUILDER, mode: "simulate", simParams: "num=5,stats=basic" });
    expect(sim.argv.slice(0, 3)).toEqual(["ttla", "-simulate", "num=5,stats=basic"]);
    expect(validateSimParams("num=x")).not.toBeNull();
    expect(validateSimParams("stats=wrong")).not.toBeNull();
    const bad = buildCommand({ ...INITIAL_BUILDER, mode: "simulate", simParams: "bogus" });
    expect(bad.issues.some((issue) => issue.key === "simParams")).toBe(true);
    expect(bad.argv).not.toContain("bogus");
  });

  test("spec path that -simulate would swallow is rejected", () => {
    const state: BuilderState = { ...INITIAL_BUILDER, on: [], mode: "simulate", simParams: "", spec: "a=b.tla" };
    const built = buildCommand(state);
    expect(built.issues.some((issue) => issue.key === "spec")).toBe(true);
    expect(built.argv).toEqual(["ttla", "-simulate"]);
  });

  test("invalid values are reported and left out", () => {
    expect(validateWorkers("0")).not.toBeNull();
    expect(validateWorkers("1025")).not.toBeNull();
    expect(validateWorkers("auto")).toBeNull();
    const built = buildCommand(setOptionValue(INITIAL_BUILDER, "workers", "zero"));
    expect(built.argv).not.toContain("-workers");
    expect(built.issues.map((issue) => issue.key)).toContain("workers");
  });

  test("-fpmem needs -store", () => {
    const without = buildCommand(withOn(INITIAL_BUILDER, "fpmem"));
    expect(without.argv).not.toContain("-fpmem");
    const withStore = buildCommand(withOn(INITIAL_BUILDER, "store", "fpmem"));
    expect(withStore.text).toContain("-store states -fpmem 4096");
  });

  test("pcal -fair / -noFair are exclusive", () => {
    const state = withOn({ ...INITIAL_BUILDER, sub: "pcal" }, "pcalFair", "pcalNoFair");
    const built = buildCommand(state);
    expect(built.argv).toContain("-noFair");
    expect(built.argv).not.toContain("-fair");
  });

  test("conform needs SPEC and TRACE; lsp takes nothing", () => {
    expect(buildCommand({ ...INITIAL_BUILDER, sub: "conform" }).text).toBe("ttla conform Spec.tla trace.ndjson");
    expect(buildCommand({ ...INITIAL_BUILDER, sub: "conform", trace: "" }).issues.map((issue) => issue.key)).toContain("trace");
    expect(buildCommand({ ...INITIAL_BUILDER, sub: "lsp" }).text).toBe("ttla lsp");
  });

  test("-DTLA-Library= is one token; values with spaces are quoted", () => {
    const built = buildCommand(setOptionValue(withOn(INITIAL_BUILDER, "library"), "library", "my mods"));
    expect(built.argv).toContain("'-DTLA-Library=my mods'");
    expect(shellQuote("it's")).toBe(`'it'\\''s'`);
  });

  test("--triage-depth and --max-hidden-steps are 0..1024 (main.zig apply_ext_valued)", () => {
    expect(validateDepth("0")).toBeNull();
    expect(validateDepth("1024")).toBeNull();
    expect(validateDepth("1025")).not.toBeNull();
    expect(validateDepth("-1")).not.toBeNull();
    const prove = buildCommand(setOptionValue(withOn({ ...INITIAL_BUILDER, mode: "prove" }, "triageDepth"), "triageDepth", "0"));
    expect(prove.text).toContain("--triage-depth 0");
    const trace = buildCommand(setOptionValue(withOn({ ...INITIAL_BUILDER, mode: "trace" }, "maxHidden"), "maxHidden", "2048"));
    expect(trace.argv).not.toContain("--max-hidden-steps");
    expect(trace.issues.map((issue) => issue.key)).toContain("maxHidden");
  });

  test("--por with --auto-symmetry parses but gets a precedence hint", () => {
    const both = buildCommand(withOn(INITIAL_BUILDER, "por", "autoSymmetry"));
    expect(both.argv).toContain("--por");
    expect(both.argv).toContain("--auto-symmetry");
    expect(both.issues).toEqual([]);
    expect(both.hints.map((hint) => hint.key)).toEqual(["autoSymmetry"]);
    expect(buildCommand(withOn(INITIAL_BUILDER, "por")).hints).toEqual([]);
    expect(buildCommand(withOn({ ...INITIAL_BUILDER, mode: "simulate" }, "por", "autoSymmetry")).hints).toEqual([]);
  });

  test("exit codes per command", () => {
    expect(exitCodesFor(INITIAL_BUILDER)).toContain(11);
    expect(exitCodesFor(withOn(INITIAL_BUILDER, "deadlock"))).not.toContain(11);
    expect(exitCodesFor({ ...INITIAL_BUILDER, sub: "conform" })).toEqual([0, 1, 10, 12, 13, 20, 21, 22, 255]);
    expect(exitCodesFor({ ...INITIAL_BUILDER, mode: "prove" })).toEqual([0, 1, 12, 255]);
    expect(exitCodesFor({ ...INITIAL_BUILDER, mode: "trace" })).toEqual([0, 1, 12, 20, 21, 150, 151, 255]);
    expect(exitCodesFor(withOn({ ...INITIAL_BUILDER, mode: "trace" }, "requireActions"))).toEqual([0, 1, 12, 20, 21, 23, 150, 151, 255]);
    const codes = [
      { code: 0, name: "ok", meaning: "Success" },
      { code: 11, name: "deadlock", meaning: "Deadlock reached" },
      { code: 12, name: "safety", meaning: "Safety violation" },
      { code: 150, name: "parse", meaning: "parse error" },
    ];
    expect(filterExitCodes(codes, "1").map((entry) => entry.code)).toEqual([11, 12, 150]);
    expect(filterExitCodes(codes, "deadlock").map((entry) => entry.code)).toEqual([11]);
  });
});

// ---------------------------------------------------------------------------
// Search index + catalog

/** site/public/presets.js, the same file the browser imports at /presets.js (untyped JS: path kept dynamic). */
const PRESETS_FILE: string = new URL("../../../public/presets.js", import.meta.url).href;
const loadPresetsModule = (): Promise<unknown> => import(PRESETS_FILE);
// ---------------------------------------------------------------------------

describe("search index", () => {
  test("counts: docs = catalog, learn = 8, presets = 54", async () => {
    expect(buildDocItems(DOCS_CATALOG)).toHaveLength(DOCS_CATALOG.length);
    expect(buildLearnItems(LEARN_CHAPTERS)).toHaveLength(LEARN_CHAPTER_SLUGS.length);
    expect(LEARN_CHAPTER_SLUGS).toHaveLength(8);
    const presets = buildPresetItems(parsePresetModule(await loadPresetsModule()));
    expect(presets).toHaveLength(54);
    expect(new Set(presets.map((item) => item.href)).size).toBe(54);
    expect(presets[0]?.href).toMatch(/^\/playground\?preset=/);
  });

  test("parsePresetModule fails loud on bad shapes", () => {
    expect(() => parsePresetModule({})).toThrow(/PRESETS/);
    expect(() => parsePresetModule({ PRESETS: [{ id: 1 }] })).toThrow(/PRESETS\[0\]/);
  });

  test("ranking prefers title prefix, supports fuzzy and AND tokens", async () => {
    const presets = buildPresetItems(parsePresetModule(await loadPresetsModule()));
    const items = [...buildDocItems(DOCS_CATALOG), ...presets];
    const light = searchItems(items, "light", "all");
    expect(light[0]?.item.title.toLowerCase().startsWith("light")).toBe(true);
    expect(searchItems(items, "light switch", "presets")[0]?.item.key).toBe("preset:light-switch");
    expect(searchItems(items, "zzzz-nothing", "all")).toHaveLength(0);
    expect(searchItems(items, "", "presets")).toHaveLength(54);
  });
});

describe("catalog", () => {
  const doc = (quadrant: DocEntry["quadrant"], slug: string, order: number): DocEntry => ({
    quadrant,
    slug,
    path: `/docs/${quadrant}/${slug}`,
    title: slug,
    description: "",
    directAnswer: "",
    keywords: [],
    order,
    sections: [],
    markdown: "word ".repeat(500),
  });

  test("copy-as-Markdown adds title + direct answer to a body-only page, once", () => {
    const doc = { title: "T", directAnswer: "Answer with `code`.", markdown: "## Section\n\nBody." };
    expect(pageMarkdown(doc)).toBe("# T\n\nAnswer with `code`.\n\n## Section\n\nBody.");
    expect(pageMarkdown({ ...doc, markdown: "# T\n\nBody." })).toBe("# T\n\nBody.");
    expect(pageMarkdown({ ...doc, markdown: "---\ntitle: T\n---\n# T" })).toBe("---\ntitle: T\n---\n# T");
    for (const entry of DOCS_CATALOG) expect(pageMarkdown(entry).match(/^# /gm)?.length ?? 0).toBeGreaterThanOrEqual(1);
  });

  test("orders by quadrant then order, neighbours cross quadrants", () => {
    const catalog = [doc("reference", "cli", 1), doc("tutorials", "first", 1), doc("guides", "b", 2), doc("guides", "a", 1)];
    expect(orderDocs(catalog).map((entry) => entry.slug)).toEqual(["first", "a", "b", "cli"]);
    const middle = catalog[2];
    if (middle === undefined) throw new Error("fixture");
    const { prev, next } = neighboursOf(catalog, middle);
    expect(prev?.slug).toBe("a");
    expect(next?.slug).toBe("cli");
    expect(readingMinutes(middle)).toBe(2);
  });
});
