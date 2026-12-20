import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";

import { LEARN_CHAPTER_SLUGS, type DocEntry } from "../../contracts.ts";
import { EXIT_STATUS } from "../../content/agent/facts.ts";
import { DOCS_CATALOG, EXIT_CODES } from "../../content/docs/index.ts";
import { WORKED_EXAMPLE_LOG } from "../../content/docs/guides/trace-conformance.ts";
import { RUNS } from "../../figures/oracle/session.gen.ts";
import { inlineOf, inlineText } from "../../markdown/parse.ts";
import { LEARN_CHAPTERS } from "../learn/chapters/index.ts";
import { figuresOf } from "./articleFigures.ts";
import { neighboursOf, orderDocs } from "./catalog.ts";
import {
  BUILDER_OPTIONS,
  CHECK_MODES,
  INITIAL_BUILDER,
  SUBCOMMANDS,
  buildCommand,
  exitCodesFor,
  shellQuote,
  toggleOption,
  setOptionValue,
  validateDepth,
  validateSimParams,
  validateWorkers,
  type BuilderState,
} from "./cliBuilder.ts";
import { CATEGORY_LABEL, buildDocItems, buildLearnItems, buildPresetItems, highlightRanges, parsePresetModule, searchItems } from "./searchIndex.ts";

// ---------------------------------------------------------------------------
// CLI builder
// ---------------------------------------------------------------------------

const withOn = (state: BuilderState, ...keys: string[]): BuilderState => keys.reduce(toggleOption, state);

describe("cli builder", () => {
  test("default command", () => {
    expect(buildCommand(INITIAL_BUILDER).text).toBe("ttla -workers auto --diff-trace Spec.tla");
  });

  test("every builder flag is a real flag in src/main.zig usage", async () => {
    const usage = (
      await Promise.all([
        Bun.file(new URL("../../../../src/main.zig", import.meta.url)).text(),
        Bun.file(new URL("../../../../src/cli_conform.zig", import.meta.url)).text(),
        Bun.file(new URL("../../../../src/cli_trace.zig", import.meta.url)).text(),
      ])
    ).join("\n");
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
    expect(exitCodesFor(INITIAL_BUILDER)).toEqual([0, 1, 10, 11, 12, 13, 14, 75, 76, 77, 150, 151, 255]);
    expect(exitCodesFor(INITIAL_BUILDER)).toContain(11);
    expect(exitCodesFor(withOn(INITIAL_BUILDER, "deadlock"))).not.toContain(11);
    expect(exitCodesFor({ ...INITIAL_BUILDER, sub: "conform" })).toEqual([0, 1, 10, 12, 13, 20, 21, 22, 255]);
    expect(exitCodesFor({ ...INITIAL_BUILDER, mode: "prove" })).toEqual([0, 1, 12, 255]);
    expect(exitCodesFor({ ...INITIAL_BUILDER, mode: "trace" })).toEqual([0, 1, 12, 20, 21, 150, 151, 255]);
    expect(exitCodesFor(withOn({ ...INITIAL_BUILDER, mode: "trace" }, "requireActions"))).toEqual([0, 1, 12, 20, 21, 23, 150, 151, 255]);
  });
  test("every code a command line can return is a real exit status with a row in the docs table", () => {
    const states: BuilderState[] = [
      ...SUBCOMMANDS.map((entry) => ({ ...INITIAL_BUILDER, sub: entry.id })),
      ...CHECK_MODES.map((entry) => ({ ...INITIAL_BUILDER, mode: entry.id })),
      withOn({ ...INITIAL_BUILDER, mode: "trace" }, "requireActions"),
    ];
    for (const state of states) {
      for (const code of exitCodesFor(state)) {
        expect({ state: `${state.sub}/${state.mode}`, code, status: EXIT_STATUS.some((entry) => entry.code === code) }).toEqual({ state: `${state.sub}/${state.mode}`, code, status: true });
        expect({ state: `${state.sub}/${state.mode}`, code, row: EXIT_CODES.some((entry) => entry.code === code) }).toEqual({ state: `${state.sub}/${state.mode}`, code, row: true });
      }
    }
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

  test("doc subtitles: plain text to match, the description's code kept as runs to draw in mono", () => {
    for (const item of buildDocItems(DOCS_CATALOG)) {
      const doc = DOCS_CATALOG.find((entry) => `doc:${entry.quadrant}/${entry.slug}` === item.key);
      expect(item.subtitle).toBe(inlineText(inlineOf(doc?.description ?? "")));
      expect(item.subtitle).not.toContain("`");
      expect(item.fields.subtitle).toBe(item.subtitle.toLowerCase());
      if (item.subtitleRuns !== undefined) {
        expect(item.subtitleRuns.map((run) => run.text).join("")).toBe(item.subtitle);
        expect(item.subtitleRuns.some((run) => run.code)).toBe(true);
      } else expect(doc?.description).not.toContain("`");
    }
    const cli = buildDocItems(DOCS_CATALOG).find((item) => item.key === "doc:reference/cli");
    expect(cli?.subtitleRuns?.filter((run) => run.code).map((run) => run.text)).toContain("-json");
    expect(CATEGORY_LABEL.presets).toBe("Examples");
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

  test("orders by quadrant then order, neighbours cross quadrants", () => {
    const catalog = [doc("reference", "cli", 1), doc("tutorials", "first", 1), doc("guides", "b", 2), doc("guides", "a", 1)];
    expect(orderDocs(catalog).map((entry) => entry.slug)).toEqual(["first", "a", "b", "cli"]);
    const middle = catalog[2];
    if (middle === undefined) throw new Error("fixture");
    const { prev, next } = neighboursOf(catalog, middle);
    expect(prev?.slug).toBe("a");
    expect(next?.slug).toBe("cli");
  });
});

describe("search highlighting", () => {
  test("every match of every token is marked, overlaps merged", () => {
    expect(highlightRanges("Trace conformance: check a trace", "trace")).toEqual([[0, 5], [27, 32]]);
    expect(highlightRanges("abcdef", "abc cde")).toEqual([[0, 5]]);
    expect(highlightRanges("nothing", "zzz")).toEqual([]);
  });
});

// ---------------------------------------------------------------------------
// Page trees: the markup the browser and the Worker both render
// ---------------------------------------------------------------------------

describe("figures and leads in the articles (data the page draws)", () => {
  test("only the trace guide (oracle) and the architecture page (checker) place a figure", () => {
    const placed = DOCS_CATALOG.flatMap((doc) => figuresOf(doc).map((figure) => `${doc.path} ${figure.figure} ${figure.fig}`));
    expect(placed).toEqual(["/docs/guides/trace-conformance oracle Fig 1", "/docs/explanation/architecture checker Fig 1"]);
  });

  test("the worked log is the oracle figure's own log, byte for byte", () => {
    const file = readFileSync(new URL("../../figures/oracle/spec/diverging.ndjson", import.meta.url), "utf8");
    expect(WORKED_EXAMPLE_LOG).toBe(file);
    expect(WORKED_EXAMPLE_LOG.split("\n").length - 1).toBe(RUNS.diverging.log.length);
  });
});
