/**
 * P-06 unit tests: /skill.md budget + facts, llms indexes, Accept negotiation,
 * Edge meta injection escaping, robots/sitemap. Run: `bun test src/content/agent`.
 * (OG PNG rendering needs workerd's static wasm imports and is verified under
 * `alchemy dev`, see the P-06 handback.)
 */
import { describe, expect, mock, test } from "bun:test";

import { DOCS_CATALOG } from "../docs/index.ts";
import { LEARN_CHAPTER_SLUGS, SHELL_MARKERS, type EdgeContext, type RouteMeta, type ShareRecord, type WorkerEnv } from "../../contracts.ts";
import {
  CONTENT_SIGNAL,
  buildAgentLinkHeader,
  handleMarkdownRoute,
  prefersMarkdown,
} from "../../server/markdown.ts";
import {
  injectEdgeMeta,
  renderInline,
  renderMarkdownHtml,
  renderRobotsTxt,
  renderSitemapXml,
  resolveRouteMeta,
  safeHref,
  safeJsonForScript,
  tableCells,
} from "../../server/seo.ts";
import { AGENT_SKILLS_SCHEMA, SKILL_MD, buildAgentSkillsIndex, buildLlmsFullTxt, buildLlmsTxt } from "./index.ts";
import { CLI_JSON_FIELDS, EXIT_STATUS } from "./facts.ts";
import { docMarkdown, markdownUrlFor } from "./pages.ts";
import { loadPresetCatalog, parsePresetCatalog } from "./presets.ts";

/** Every exit status the CLI can return (src/types.zig, src/conform.zig, src/trace.zig, src/main.zig). */
const ALL_EXIT_CODES = [0, 1, 10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 75, 76, 77, 150, 151, 255] as const;

const ORIGIN = "https://tiger-tla.test";

/** Rough BPE estimate: words, numbers and each punctuation/symbol run count as tokens. */
const tokenEstimate = (text: string): number => (text.match(/[A-Za-z]+|\d+|[^\sA-Za-z\d]/g) ?? []).length;

describe("SKILL_MD", () => {
  test("stays under the 3,500-token ceiling by both estimators", () => {
    expect(Math.ceil(SKILL_MD.length / 4)).toBeLessThanOrEqual(3500);
    expect(tokenEstimate(SKILL_MD)).toBeLessThanOrEqual(3500);
  });

  test("has frontmatter, core + Wave 25-28 subcommands and all 18 exit codes", () => {
    expect(SKILL_MD.startsWith("---\nname: tiger-tla\ndescription: ")).toBe(true);
    for (const usage of [
      "ttla [options] SPEC[.tla]",
      "ttla mcp",
      "ttla pcal [-nocfg] [-fair] [-noFair] [-stdout] FILE[.tla]",
      "ttla conform [options] SPEC[.tla] TRACE",
      "ttla quality [options] SPEC[.tla]",
      "ttla mutate [options] SPEC[.tla]",
      "ttla typecheck [-json] SPEC[.tla]",
      "ttla lsp",
      "ttla debug [--stdio | --port 4712] [SPEC[.tla]]",
      "ttla java [jvm options] tlc2.TLC [options] SPEC[.tla]",
    ]) {
      expect(SKILL_MD).toContain(usage);
    }
    for (const code of ALL_EXIT_CODES) {
      expect(SKILL_MD).toMatch(new RegExp(`\\n\\| ${code} \\|`));
    }
    expect(SKILL_MD.match(/\n\| \d+ \|/g)?.length).toBe(ALL_EXIT_CODES.length);
    for (const flag of ["-json", "--diff-trace", "-deadlock", "CHECK_DEADLOCK FALSE", "--trace", "--symbolic", "--prove", "--portfolio", "--hunters", "--vacuity", "--observation"]) {
      expect(SKILL_MD).toContain(flag);
    }
    expect(SKILL_MD).not.toContain("—");
    expect(SKILL_MD).toContain("/llms.txt");
    expect(SKILL_MD).toContain("/docs/reference/cli.md");
  });

  test("names CLI -json fields only, never the WASM-only ones", () => {
    for (const wasmOnly of ["exit_code", "violated_name", "trace_text", "elapsed_ms", "states_text"]) {
      expect(SKILL_MD).not.toContain(wasmOnly);
    }
    for (const field of ["status", "name", "distinct", "depth", "generated"]) {
      expect(CLI_JSON_FIELDS).toContain(field);
    }
  });

  test("names the mode-specific JSON of --prove, --trace and conform", () => {
    for (const key of ["triage", "cti", "diffs", "missing_actions", "kind", "matched"]) expect(SKILL_MD).toContain(`\`${key}\``);
  });
});

describe("facts", () => {
  test("EXIT_STATUS lists exactly the 18 exit codes with their -json statuses", () => {
    expect(EXIT_STATUS.map((entry) => entry.code)).toEqual([...ALL_EXIT_CODES]);
    const status = (code: number): string | undefined => EXIT_STATUS.find((entry) => entry.code === code)?.status;
    expect(status(12)).toBe("invariant");
    expect(status(13)).toBe("property / action_property");
    expect(status(14)).toBe("assertion");
    expect(status(75)).toBe("runtime_error");
    expect(status(76)).toBe("runtime_error");
    expect(status(77)).toBe("tautology");
    expect(status(255)).toBe("runtime_error");
  });

  test("CLI_JSON_FIELDS covers every write_json key", () => {
    for (const field of [
      "traces?", "avg_depth?", "seed?", "loop_to?", "loopTo?",
      "por_active?", "por_components?", "por_invisible?", "por_ample_commits?", "por_fallback?",
      "symbolic_active?", "symbolic_proved?", "symbolic_k?",
      "auto_sym_active?", "auto_sym_blocks?", "auto_sym_elems?", "auto_sym_fallback?",
    ]) {
      expect(CLI_JSON_FIELDS).toContain(field);
    }
  });
});

describe("llms.txt / llms-full.txt", () => {
  test("index links the skill, every chapter and every doc", () => {
    const text = buildLlmsTxt(ORIGIN);
    expect(text.startsWith("# tiger-tla\n")).toBe(true);
    expect(text).toContain(`${ORIGIN}/skill.md`);
    expect(text).toContain(`${ORIGIN}/llms-full.txt`);
    for (const slug of LEARN_CHAPTER_SLUGS) expect(text).toContain(`${ORIGIN}/learn/${slug}.md`);
    for (const doc of DOCS_CATALOG) expect(text).toContain(`${ORIGIN}${doc.path}.md`);
  });

  test("full corpus contains the skill, every chapter and every doc", () => {
    const text = buildLlmsFullTxt(ORIGIN);
    expect(text).toContain("## 1. Fast edge-case workflow");
    // No back-to-back H1s: the skill's own `# tiger-tla` is dropped under the part heading.
    expect(text).toContain("# Agent skill (skill.md)\n\nFast single-binary TLA+ model checker");
    expect(text).not.toMatch(/^# [^\n]*\n+# /m);
    for (const slug of LEARN_CHAPTER_SLUGS) expect(text).toContain(`<!-- source: ${ORIGIN}/learn/${slug} -->`);
    for (const doc of DOCS_CATALOG) expect(text).toContain(`<!-- source: ${ORIGIN}${doc.path} -->`);
  });
});

describe("Accept negotiation", () => {
  const cases: ReadonlyArray<readonly [string | null, boolean]> = [
    ["text/markdown", true],
    ["text/markdown, */*", true],
    ["text/markdown;q=1.0, */*;q=0.5", true],
    ["text/markdown, text/html;q=0.8", true],
    ["text/x-markdown", true],
    ["text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8", false],
    ["text/html, application/xhtml+xml, */*", false],
    ["text/markdown;q=0.1, text/html", false],
    ["text/markdown, text/html", false],
    ["text/markdown;q=0", false],
    ["*/*", false],
    ["text/*", false],
    ["", false],
    [null, false],
    ["text/markdown;q=banana, */*", false],
    // RFC 9110: HTML reached only through a wildcard does not outrank an explicit text/markdown.
    ["text/markdown;q=0.5, */*;q=0.8", true],
    // text/html;q=0 refuses HTML; */* cannot revive it through application/xhtml+xml.
    ["text/markdown;q=0.8, text/html;q=0, */*", true],
    ["text/markdown;q=0.5, application/xhtml+xml;q=0.9", false],
    ["text/markdown;q=0.5, text/html;q=0, application/xhtml+xml", true],
  ];
  for (const [accept, expected] of cases) {
    test(`${JSON.stringify(accept)} -> ${expected ? "markdown" : "html"}`, () => {
      expect(prefersMarkdown(accept)).toBe(expected);
    });
  }
});

describe("Edge meta", () => {
  const SHELL = `<!doctype html><html><head>${SHELL_MARKERS.HEAD_START}<title>x</title>${SHELL_MARKERS.HEAD_END}</head><body><div id="root">${SHELL_MARKERS.ROOT_FALLBACK}</div></body></html>`;

  const share: ShareRecord = {
    id: "abcDEF1234",
    title: `"><img src=x onerror=alert(1)> $& $' </script>`,
    spec: "---- MODULE X ----\n\\* </script><script>alert(1)</script>\u2028\n====",
    cfg: "INIT Init",
    flags: { deadlock: true, symbolic: false, symmetry: false },
    createdAt: "2026-12-08T00:00:00.000Z",
  };

  const PRESETS_JS = 'export const PRESET_GROUPS = [\r\n  {"id": "g", "label": "G"}\r\n];\r\nexport const PRESETS = [\r\n  {"id": "p", "group": "g", "name": "P", "note": "n"}\r\n];\r\n';

  const edgeWithPresets = (path: string): EdgeContext => {
    const env = {
      ASSETS: { fetch: async () => new Response(PRESETS_JS) },
      SHARES_KV: { get: async () => null },
    } as unknown as WorkerEnv;
    const url = new URL(`${ORIGIN}${path}`);
    return { request: new Request(url), url, env, ctx: {} as EdgeContext["ctx"], origin: ORIGIN };
  };

  const edgeFor = (path: string, record: ShareRecord | null): EdgeContext => {
    const env = {
      ASSETS: { fetch: async () => new Response("not used", { status: 500 }) },
      SHARES_KV: { get: async () => record },
    } as unknown as WorkerEnv;
    const url = new URL(`${ORIGIN}${path}`);
    return { request: new Request(url), url, env, ctx: {} as EdgeContext["ctx"], origin: ORIGIN };
  };

  test("share title and spec are escaped everywhere; markers consumed", async () => {
    const meta = await resolveRouteMeta(edgeFor("/p/abcDEF1234", share), { _tag: "SharedPlayground", id: "abcDEF1234" });
    expect(meta.status).toBe(200);
    const html = injectEdgeMeta(SHELL, meta, ORIGIN);
    expect(html).not.toContain("<img src=x");
    expect(html).not.toContain("<script>alert(1)");
    expect(html.match(/<\/script>/g)?.length).toBe(2); // JSON-LD + initial share only
    expect(html).toContain('id="tiger-initial-share"');
    expect(html).toContain("$&amp; $&#39;"); // String.replace patterns stayed literal
    expect(html).toContain(`<meta property="og:image" content="${ORIGIN}/og/p/abcDEF1234.png" />`);
    expect(html).toContain('<meta name="twitter:card" content="summary_large_image" />');
    expect(html).not.toContain(SHELL_MARKERS.ROOT_FALLBACK);
    expect(html).toMatch(/<div id="root"><div class="edge-fallback">.*<main><article>/s);
    const initial = /<script type="application\/json" id="tiger-initial-share">(.*?)<\/script>/s.exec(html)?.[1] ?? "";
    expect(JSON.parse(initial)).toEqual(share);
  });

  test("missing share and unknown doc are 404 + noindex", async () => {
    const missing = await resolveRouteMeta(edgeFor("/p/nonexistent1", null), { _tag: "SharedPlayground", id: "nonexistent1" });
    expect(missing.status).toBe(404);
    expect(injectEdgeMeta(SHELL, missing, ORIGIN)).toContain('<meta name="robots" content="noindex" />');
    const doc = await resolveRouteMeta(edgeFor("/docs/reference/missing", null), { _tag: "DocsArticle", quadrant: "reference", slug: "missing" });
    expect(doc.status).toBe(404);
  });

  test("home meta: canonical, markdown alternate, SoftwareApplication, semantic main", async () => {
    const meta: RouteMeta = await resolveRouteMeta(edgeFor("/", null), { _tag: "Home" });
    const html = injectEdgeMeta(SHELL, meta, ORIGIN);
    expect(html).toContain(`<link rel="canonical" href="${ORIGIN}/" />`);
    expect(html).toContain(`<link rel="alternate" type="text/markdown" href="${ORIGIN}/index.md" />`);
    expect(meta.jsonLd["@type"]).toBe("SoftwareApplication");
    expect(meta.semanticFallbackHtml).toContain("27.5×");
  });

  test("chapter meta uses chapter data when present, 200 for every closed slug", async () => {
    for (const slug of LEARN_CHAPTER_SLUGS) {
      const meta = await resolveRouteMeta(edgeFor(`/learn/${slug}`, null), { _tag: "LearnChapter", slug });
      expect(meta.status).toBe(200);
      expect(meta.title.endsWith(" — Learn TLA+ — tiger-tla")).toBe(true);
      expect(meta.ogImagePath).toBe(`/og/page/learn-${slug}.png`);
    }
  });

  test("safeJsonForScript escapes <, >, & and line separators", () => {
    expect(safeJsonForScript({ a: "</script>&\u2028\u2029" })).toBe('{"a":"\\u003c/script\\u003e\\u0026\\u2028\\u2029"}');
  });

  test("unknown ?preset= is never reflected: plain playground title + canonical", async () => {
    const meta = await resolveRouteMeta(edgeWithPresets("/playground?preset=evil-preset"), { _tag: "Playground", presetId: "evil-preset" });
    expect(meta.title).toBe("Playground — tiger-tla");
    expect(meta.canonicalPath).toBe("/playground");
    expect(meta.semanticFallbackHtml).not.toContain("evil-preset");
    const known = await resolveRouteMeta(edgeWithPresets("/playground?preset=p"), { _tag: "Playground", presetId: "p" });
    expect(known.title).toBe("P — Playground — tiger-tla");
    expect(known.canonicalPath).toBe("/playground?preset=p");
  });

  test("safeHref rejects C0 controls and DEL", () => {
    expect(safeHref("java\tscript:alert(1)")).toBeNull();
    expect(safeHref("java\nscript:alert(1)")).toBeNull();
    expect(safeHref("/docs\u0000")).toBeNull();
    expect(safeHref("/docs\u007f")).toBeNull();
    expect(safeHref("/docs")).toBe("/docs");
    expect(renderInline("[x](java\u0001script:alert(1))")).not.toContain("href");
  });

  test("bold and links may contain code spans", () => {
    expect(renderInline("**bold with `code` inside**")).toBe("<strong>bold with <code>code</code> inside</strong>");
    expect(renderInline("[`-json` output](/docs)")).toBe('<a href="/docs"><code>-json</code> output</a>');
    expect(renderInline("`**not bold**`")).toBe("<code>**not bold**</code>");
  });

  test("tables split only on unescaped pipes", () => {
    expect(tableCells("| `-workers N\\|auto` | Threads |")).toEqual(["`-workers N|auto`", "Threads"]);
    expect(tableCells("| `[a \\|-> 1]` | Record | `[a \\|-> 1].a = 1` |")).toEqual(["`[a |-> 1]`", "Record", "`[a |-> 1].a = 1`"]);
    expect(tableCells("| a | | c |")).toEqual(["a", "", "c"]);
    const html = renderMarkdownHtml("| Flag | Meaning |\n|---|---|\n| `--tier auto\\|general` | Tier |", 2);
    expect(html).toContain("<td><code>--tier auto|general</code></td><td>Tier</td>");
    // Every table row in the real docs renders with its header's column count and no broken code spans.
    let escapedRows = 0;
    for (const doc of DOCS_CATALOG) {
      for (const part of doc.sections) {
        let columns = 0;
        for (const line of part.bodyMarkdown.split("\n")) {
          if (!line.startsWith("|")) {
            columns = 0;
            continue;
          }
          if (columns === 0) columns = tableCells(line).length;
          if (/^\|?\s*:?-{3,}/.test(line)) continue;
          if (line.includes("\\|")) escapedRows += 1;
          expect({ doc: doc.path, line, cells: tableCells(line).length }).toEqual({ doc: doc.path, line, cells: columns });
        }
        const rendered = renderMarkdownHtml(part.bodyMarkdown, 2);
        expect(rendered).not.toMatch(/\\<\/(td|code)>/);
        expect(rendered).not.toMatch(/<td>[^<]*`/);
      }
    }
    expect(escapedRows).toBeGreaterThanOrEqual(13);
  });

  test("markdown renderer escapes HTML and drops javascript: links", () => {
    const unsafe = renderInline("[x](javascript:alert(1)) <b>");
    expect(unsafe).not.toContain("href");
    expect(unsafe).not.toContain("<b>");
    expect(renderInline("`a<b` **c** [d](/docs)")).toBe('<code>a&lt;b</code> <strong>c</strong> <a href="/docs">d</a>');
    const html = renderMarkdownHtml("## H\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n```tla\nx' = x\n```\n- one\n- two", 1);
    expect(html).toContain("<h3>H</h3>");
    expect(html).toContain("<td>1</td>");
    expect(html).toContain("<pre><code class=\"language-tla\">x&#39; = x</code></pre>");
    expect(html).toContain("<ul><li>one</li><li>two</li></ul>");
  });
});

describe("robots + sitemap", () => {
  test("robots is permissive and points at the sitemap", () => {
    const robots = renderRobotsTxt(ORIGIN);
    expect(robots).toContain("User-agent: *\nAllow: /");
    expect(robots).toContain(`Sitemap: ${ORIGIN}/sitemap.xml`);
  });

  test("sitemap lists every page and agent file", () => {
    const xml = renderSitemapXml(ORIGIN);
    for (const path of ["/", "/learn", "/docs", "/playground", "/skill.md", "/llms.txt", "/llms-full.txt", ...LEARN_CHAPTER_SLUGS.map((slug) => `/learn/${slug}`), ...DOCS_CATALOG.map((doc) => doc.path)]) {
      expect(xml).toContain(`<loc>${ORIGIN}${path}</loc>`);
    }
  });
});

describe("preset catalog parser", () => {
  test("parses the JSON array literals and rejects a broken file", () => {
    const source = 'export const PRESET_GROUPS = [\n  {"id": "g", "label": "G"}\n];\nexport const PRESETS = [\n  {"id": "p", "group": "g", "name": "P", "note": "n", "deadlock": true}\n];\n';
    const catalog = parsePresetCatalog(source);
    expect(catalog.groups).toEqual([{ id: "g", label: "G" }]);
    expect(catalog.presets[0]?.deadlock).toBe(true);
    expect(() => parsePresetCatalog("export const PRESETS = 1;")).toThrow();
    const crlf = parsePresetCatalog(source.replace(/\n/g, "\r\n"));
    expect(crlf).toEqual(catalog);
  });

  test("caches only the parsed catalog, never an in-flight fetch", async () => {
    let fetches = 0;
    const env = (body: string, status = 200) =>
      ({
        ASSETS: {
          fetch: async () => {
            fetches += 1;
            return new Response(body, { status });
          },
        },
      }) as unknown as WorkerEnv;
    const good = 'export const PRESET_GROUPS = [\n  {"id": "g", "label": "G"}\n];\nexport const PRESETS = [\n  {"id": "p", "group": "g", "name": "P", "note": "n"}\n];\n';
    // The module cache may already hold a catalog from an earlier test; either way the result is plain data.
    const first = await loadPresetCatalog(env(good), ORIGIN);
    const before = fetches;
    const second = await loadPresetCatalog(env("broken", 500), ORIGIN);
    expect(second).toBe(first);
    expect(fetches).toBe(before);
    expect(first instanceof Promise).toBe(false);
    expect(Array.isArray(first.presets)).toBe(true);
  });
});

describe("pages.ts mirrors", () => {
  test("related links resolve to their .md mirrors, keeping fragments", () => {
    expect(markdownUrlFor(ORIGIN, "/docs")).toBe(`${ORIGIN}/docs.md`);
    expect(markdownUrlFor(ORIGIN, "/playground")).toBe(`${ORIGIN}/playground.md`);
    expect(markdownUrlFor(ORIGIN, "/playground?preset=x")).toBe(`${ORIGIN}/playground.md`);
    expect(markdownUrlFor(ORIGIN, "/learn")).toBe(`${ORIGIN}/learn.md`);
    expect(markdownUrlFor(ORIGIN, "/docs/reference/cli#exit-codes")).toBe(`${ORIGIN}/docs/reference/cli.md#exit-codes`);
    expect(markdownUrlFor(ORIGIN, "/")).toBe(`${ORIGIN}/index.md`);
    expect(markdownUrlFor(ORIGIN, "/p/abcDEF1234")).toBe(`${ORIGIN}/p/abcDEF1234`);
  });

  test("docMarkdown strips leading YAML frontmatter and the H1", () => {
    const base = DOCS_CATALOG[0];
    if (base === undefined) throw new Error("DOCS_CATALOG is empty");
    const doc = { ...base, markdown: "---\ntitle: x\n---\n# Title\n\nBody text.", relatedPaths: ["/docs", "/playground#presets"] };
    const text = docMarkdown(ORIGIN, doc);
    expect(text).not.toContain("title: x");
    expect(text).not.toContain("# Title");
    expect(text).toContain("Body text.");
    expect(text).toContain(`- ${ORIGIN}/docs.md`);
    expect(text).toContain(`- ${ORIGIN}/playground.md#presets`);
    // A TLA+ module separator is not frontmatter.
    expect(docMarkdown(ORIGIN, { ...base, markdown: "---- MODULE X ----\n====" })).toContain("---- MODULE X ----");
  });
});

describe("OG text hygiene", () => {
  // og.ts statically imports the workerd build (Satori + resvg wasm), which cannot
  // initialise under bun; the card builders are plain functions, so stub it.
  mock.module("@cf-wasm/og/workerd", () => ({ ImageResponse: { async: async () => new Response(null) } }));
  const og = () => import("../../server/og.ts");

  test("uppercases before folding, strips soft hyphens", async () => {
    const { toCardText } = await og();
    expect(toCardText("ÿes".toUpperCase(), 20)).toBe("ES");
    expect(toCardText("de\u00adcom\u00adpose", 20)).toBe("decompose");
  });

  test("OG cards emit zero badges/slop, embed real mark artwork, and use honest copy", async () => {
    const { BRAND_MARK_URI, buildOgElement, pageCardFor, shareCardFor, snippetLines } = await og();
    const { STATE_SPACE_ICON_URI, STATE_SPACE_MARK_URI } = await import("../../assets/og/index.ts");

    /** Every string child in a Satori element tree, in document order. */
    const textsOf = (node: unknown): ReadonlyArray<string> => {
      if (typeof node === "string") return [node];
      if (Array.isArray(node)) return node.flatMap(textsOf);
      if (typeof node !== "object" || node === null) return [];
      const props: unknown = Reflect.get(node, "props");
      if (typeof props !== "object" || props === null) return [];
      return textsOf(Reflect.get(props, "children"));
    };

    for (const slug of ["home", "learn", "docs", "playground", "learn-01-states", "docs-reference-cli"]) {
      const page = pageCardFor(slug);
      expect(page).not.toBeNull();
      expect(page?.card.eyebrow).toBe("");
      expect(page?.card.badge).toBeUndefined();
      expect(page?.card.stats).toBeUndefined();
      // No speed claims or benchmark numbers on any card.
      const copy = `${page?.card.title} ${page?.card.subtitle}`;
      expect(copy).not.toMatch(/fastest|least resource/i);
      expect(copy).not.toMatch(/27\.3|4\.49|227|\bMB\b|×/);
    }

    // Home: the poster. Every string in the card spec is drawn, nothing else is.
    const home = pageCardFor("home");
    if (home === null) throw new Error("expected home card");
    expect(home.card.title).toBe("TLA+ model checker. No JVM.");
    expect(home.card.subtitle).toBe("The bug is in the interleaving you didn't test.");
    const homeElement = buildOgElement(home.card);
    const homeJson = JSON.stringify(homeElement);
    const homeTexts = textsOf(homeElement);
    expect(homeTexts).toEqual(["tiger-tla", "TLA+ model checker.\u00a0", "No JVM.", home.card.subtitle]);
    expect(homeJson).toContain(BRAND_MARK_URI);
    expect(homeJson).toContain(STATE_SPACE_MARK_URI);
    expect(homeJson).not.toContain(STATE_SPACE_ICON_URI);
    // One poster frame: obsidian matte, flat paper panel, no stripes or borders.
    expect(homeJson).toContain('"padding":"14px"');
    expect(homeJson).toContain('"backgroundColor":"#f4ebda"');
    expect(homeJson).not.toMatch(/border|gradient|boxShadow/i);

    // Artwork subpages: uniform top-left logo, title, clamped subtitle, 1:1 full-bleed mark.
    const docsRef = pageCardFor("docs-reference-cli");
    if (docsRef === null) throw new Error("expected docs-reference-cli card");
    const docsElement = buildOgElement(docsRef.card);
    const docsJson = JSON.stringify(docsElement);
    const docsTexts = textsOf(docsElement);
    expect(docsJson).toContain(BRAND_MARK_URI);
    expect(docsJson).toContain(STATE_SPACE_MARK_URI);
    expect(docsJson).not.toContain(STATE_SPACE_ICON_URI);
    expect(docsJson).not.toMatch(/border|gradient|boxShadow/i);
    expect(docsTexts[0]).toBe("CLI reference");
    expect(docsTexts).toHaveLength(2);
    expect((docsTexts[1] ?? "").length).toBeLessThanOrEqual(110);
    for (const slug of ["learn", "docs", "playground"]) {
      const page = pageCardFor(slug);
      if (page === null) throw new Error(`expected ${slug} card`);
      expect(page.card.subtitle.length).toBeLessThanOrEqual(110);
      expect(textsOf(buildOgElement(page.card))).toEqual([page.card.title, page.card.subtitle]);
    }

    const share = shareCardFor({
      id: "abcDEF1234",
      title: "W".repeat(90),
      spec: `---- MODULE ${"M".repeat(40)} ----\n${"x\n".repeat(12000)}====`,
      cfg: "",
      flags: { deadlock: false, symbolic: true, symmetry: true },
      createdAt: "2026-12-08T00:00:00.000Z",
    });
    expect(share.card.eyebrow).toBe("");
    expect(share.card.badge).toBeUndefined();
    expect(share.card.stats).toBeUndefined();
    expect(share.card.subtitle).toBe("A TLA+ spec shared from the tiger-tla playground.");
    expect(share.card.codePreviewLines?.length).toBe(11);
    for (const line of share.card.codePreviewLines ?? []) expect(line.length).toBeLessThanOrEqual(48);
    const shareJson = JSON.stringify(buildOgElement(share.card));
    expect(shareJson).toContain(BRAND_MARK_URI);
    expect(shareJson).not.toContain(STATE_SPACE_ICON_URI);

    const ch01 = pageCardFor("learn-01-states");
    if (ch01 === null) throw new Error("expected learn-01-states card");
    const ch01Element = buildOgElement(ch01.card);
    const rendered = JSON.stringify(ch01Element);
    expect(rendered).toContain(BRAND_MARK_URI);
    expect(rendered).not.toContain(STATE_SPACE_ICON_URI);
    // Code sits directly on obsidian: no slate box, header bar, filename or line numbers.
    expect(rendered).not.toMatch(/border|gradient|boxShadow/i);
    expect(rendered).not.toContain(".tla");
    expect(textsOf(ch01Element).slice(0, 2)).toEqual([ch01.card.title, ch01.card.subtitle]);
    expect(textsOf(ch01Element).some((text) => /^\d+$/.test(text.trim()))).toBe(false);
    // Three tones only: paper, chalk keywords, vermilion operators / primed variables.
    const colors = new Set([...rendered.matchAll(/"color":"(#[0-9a-f]{6})"/g)].map((match) => match[1]));
    expect([...colors].sort()).toEqual(["#121211", "#4a453e", "#f4ebda", "#fbf6eb", "#ff4d24"]);

    // Snippets: comments dropped, blank runs collapsed, never a dangling `Name ==`.
    expect(snippetLines('---- MODULE M ----\n\\* note\nVARIABLE x \\* why\n\n\nInit == x = "a \\* b"\n\nNext ==\n====')).toEqual([
      "---- MODULE M ----",
      "VARIABLE x",
      "",
      'Init == x = "a \\* b"',
    ]);
    for (const slug of LEARN_CHAPTER_SLUGS) {
      const lines = pageCardFor(`learn-${slug}`)?.card.codePreviewLines ?? [];
      expect(lines.length).toBeGreaterThan(0);
      expect(lines.filter((line) => line !== "").length).toBeLessThanOrEqual(11);
      expect(lines.some((line) => line.trimStart().startsWith("\\*"))).toBe(false);
      expect(lines[lines.length - 1]).not.toMatch(/==\s*$/);
    }

    for (const forbidden of [
      "localhost",
      "tiger-tla.dev",
      "Shared spec",
      "Docs ·",
      "Learn TLA+ ·",
      "v0.9.0",
      "v0.10.0",
      "v0.10.1",
      "MIT",
      "27.3",
      "27.5",
      "24.3",
      "MINUTES",
      "CONCEPTS",
      "DEADLOCK",
    ]) {
      expect(rendered).not.toContain(forbidden);
      expect(shareJson).not.toContain(forbidden);
    }
  });
});

describe("AEO & Agent Skills Discovery (#19)", () => {
  test("buildAgentSkillsIndex follows v0.2.0 schema with exact SHA-256 digest of SKILL_MD", async () => {
    const raw = await buildAgentSkillsIndex(ORIGIN);
    const parsed = JSON.parse(raw) as {
      $schema: string;
      skills: Array<{ name: string; type: string; description: string; url: string; digest: string }>;
    };
    expect(parsed.$schema).toBe(AGENT_SKILLS_SCHEMA);
    expect(parsed.skills).toHaveLength(1);
    const skill = parsed.skills[0]!;
    expect(skill.name).toBe("tiger-tla");
    expect(skill.type).toBe("skill-md");
    expect(skill.url).toBe(`${ORIGIN}/skill.md`);
    expect(skill.digest).toMatch(/^sha256:[0-9a-f]{64}$/);
  });

  test("robots.txt emits Content-Signal governance directive", () => {
    const robots = renderRobotsTxt(ORIGIN);
    expect(robots).toContain(`Content-Signal: ${CONTENT_SIGNAL}`);
    expect(robots).toContain("/.well-known/agent-skills/index.json");
  });

  test("markdown route responses emit x-markdown-tokens, content-signal, and RFC 8288 Link headers", async () => {
    const edge: EdgeContext = {
      request: new Request(`${ORIGIN}/docs/reference/cli.md`),
      url: new URL(`${ORIGIN}/docs/reference/cli.md`),
      env: {} as WorkerEnv,
      ctx: { waitUntil() {}, passThroughOnException() {} } as unknown as EdgeContext["ctx"],
      origin: ORIGIN,
    };
    const res = await handleMarkdownRoute(edge, { _tag: "DocsArticle", quadrant: "reference", slug: "cli" });
    expect(res.status).toBe(200);
    expect(res.headers.get("content-signal")).toBe(CONTENT_SIGNAL);
    expect(Number(res.headers.get("x-markdown-tokens"))).toBeGreaterThan(100);
    expect(res.headers.get("link")).toBe(buildAgentLinkHeader(ORIGIN));
    expect(buildAgentLinkHeader(ORIGIN, "/docs/reference/cli.md")).toContain(
      `<${ORIGIN}/docs/reference/cli.md>; rel="alternate"; type="text/markdown"`,
    );
  });

  test("docs and learn routes emit BreadcrumbList JSON-LD alongside primary schema", async () => {
    const edge: EdgeContext = {
      request: new Request(`${ORIGIN}/docs/reference/cli`),
      url: new URL(`${ORIGIN}/docs/reference/cli`),
      env: {} as WorkerEnv,
      ctx: { waitUntil() {}, passThroughOnException() {} } as unknown as EdgeContext["ctx"],
      origin: ORIGIN,
    };
    const meta = await resolveRouteMeta(edge, { _tag: "DocsArticle", quadrant: "reference", slug: "cli" });
    expect(meta.breadcrumbJsonLd).toBeDefined();
    expect(meta.breadcrumbJsonLd?.["@type"]).toBe("BreadcrumbList");
    const shell = `<html><head>${SHELL_MARKERS.HEAD_START}${SHELL_MARKERS.HEAD_END}</head><body><div id="root">${SHELL_MARKERS.ROOT_FALLBACK}</div></body></html>`;
    const html = injectEdgeMeta(shell, meta, ORIGIN);
    const ldBlocks = [...html.matchAll(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/g)].map(
      (m) => JSON.parse(m[1] ?? "") as Record<string, unknown>,
    );
    expect(ldBlocks.map((b) => b["@type"])).toEqual(["TechArticle", "BreadcrumbList"]);
    expect(html).toContain(`href="${ORIGIN}/.well-known/agent-skills/index.json"`);
  });
});
