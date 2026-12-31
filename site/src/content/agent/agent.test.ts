/**
 * Unit tests: /skill.md budget + facts, llms indexes, Accept negotiation,
 * Edge meta injection escaping, robots/sitemap. Run: `bun test src/content/agent`.
 * (OG PNG rendering needs workerd's static wasm imports and is verified under
 * `alchemy dev`.)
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
  renderRobotsTxt,
  renderSitemapXml,
  resolveRouteMeta,
} from "../../server/seo.ts";
import { AGENT_SKILLS_SCHEMA, SKILL_ARCHIVE_DIGEST, SKILL_ARCHIVE_PATH, SKILL_MD, buildAgentSkillsIndex, buildLlmsFullTxt, buildLlmsTxt } from "./index.ts";
import { SKILL_DESCRIPTION } from "./skill.gen.ts";
import { parseMarkdownPath } from "../../contracts.ts";
import { CLAIMS, FACTS, fmt } from "../../facts.ts";
import { CLI_JSON_FIELDS, EXIT_STATUS } from "./facts.ts";
import { docMarkdown, markdownUrlFor } from "./pages.ts";
import { forgetPresetCatalog, loadPresetCatalog, parsePresetCatalog } from "./presets.ts";

/** Every exit status the CLI can return (src/types.zig, src/conform.zig, src/trace.zig, src/main.zig). */
const ALL_EXIT_CODES = [0, 1, 10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 75, 76, 77, 150, 151, 255] as const;

const ORIGIN = "https://tiger-tla.test";

/** A one-example catalog in the shape of the synced `/presets.js`. */
const PRESET_SOURCE =
  'export const PRESET_GROUPS = [\n  {"id": "g", "label": "Group G"}\n];\nexport const PRESETS = [\n  {"id": "p", "group": "g", "name": "Preset P", "note": "what p shows", "tla": "---- MODULE P ----\\nVARIABLE x\\n====", "cfg": "INIT Init"}\n];\n';
const PRESET_CATALOG = parsePresetCatalog(PRESET_SOURCE);

/** Rough BPE estimate: words, numbers and each punctuation/symbol run count as tokens. */
const tokenEstimate = (text: string): number => (text.match(/[A-Za-z]+|\d+|[^\sA-Za-z\d]/g) ?? []).length;

/** The head's facts as the page wrote them (Effect UI: attributes in its order, `data-eui`, no ` />`). */
const titleIn = (html: string): string => /<title[^>]*>([^<]*)<\/title>/.exec(html)?.[1] ?? "";
const tagIn = (html: string, tag: "meta" | "link", key: string, value: string): string | undefined =>
  [...html.matchAll(new RegExp(`<${tag}\\b[^>]*>`, "g"))].map((match) => match[0]).find((found) => found.includes(`${key}="${value}"`));
const contentOf = (tag: string | undefined): string | undefined => (tag === undefined ? undefined : /content="([^"]*)"/.exec(tag)?.[1]);
const jsonLdIn = (html: string): ReadonlyArray<Record<string, unknown>> =>
  [...html.matchAll(/<script type="application\/ld\+json"[^>]*>([\s\S]*?)<\/script>/g)].map((match) => JSON.parse(match[1] ?? "") as Record<string, unknown>);

describe("SKILL_MD", () => {
  test("stays under the 3,500-token ceiling by both estimators", () => {
    expect(Math.ceil(SKILL_MD.length / 4)).toBeLessThanOrEqual(3500);
    expect(tokenEstimate(SKILL_MD)).toBeLessThanOrEqual(3500);
  });

  test("has frontmatter, every subcommand and all 18 exit codes", () => {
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
      // write_check_json_fields (src/error_codes.zig), emitted after write_json's keys on failures.
      "error_code?", "hints?",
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
    expect(text).toContain(`[Downloads](${ORIGIN}/downloads.md)`);
    for (const slug of LEARN_CHAPTER_SLUGS) expect(text).toContain(`${ORIGIN}/learn/${slug}.md`);
    for (const doc of DOCS_CATALOG) expect(text).toContain(`${ORIGIN}${doc.path}.md`);
  });

  test("full corpus contains the skill, every chapter and every doc", () => {
    const text = buildLlmsFullTxt(ORIGIN, PRESET_CATALOG);
    expect(text).toContain("## 1. Edge-case workflow");
    // No back-to-back H1s: the skill's own `# tiger-tla` is dropped under the part heading.
    expect(text).toContain(`# Agent skill (skill.md)\n\n${CLAIMS.headline} ${CLAIMS.subhead}`);
    expect(text).not.toMatch(/^# [^\n]*\n+# /m);
    for (const slug of LEARN_CHAPTER_SLUGS) expect(text).toContain(`<!-- source: ${ORIGIN}/learn/${slug} -->`);
    for (const doc of DOCS_CATALOG) expect(text).toContain(`<!-- source: ${ORIGIN}${doc.path} -->`);
    expect(text).toContain(`<!-- source: ${ORIGIN}/downloads -->`);
    for (const channel of fmt.liveChannels()) for (const command of channel.commands) expect(text).toContain(command);
  });
});

describe("the intro blockquote of both indexes", () => {
  test("is one sentence-ended paragraph", () => {
    for (const text of [buildLlmsTxt(ORIGIN), buildLlmsFullTxt(ORIGIN, PRESET_CATALOG)]) {
      const quote = text.split("\n").find((line) => line.startsWith("> ")) ?? "";
      expect(quote.endsWith(".")).toBe(true);
    }
  });
});

describe("llms-full.txt is every page", () => {
  const edgeFor = (path: string): EdgeContext => ({
    request: new Request(`${ORIGIN}${path}`),
    url: new URL(`${ORIGIN}${path}`),
    env: { ASSETS: { fetch: async () => new Response(PRESET_SOURCE) } } as unknown as WorkerEnv,
    ctx: {} as EdgeContext["ctx"],
    origin: ORIGIN,
  });

  test("the learn index, the docs index and the playground are parts, with their mirrors' bodies", async () => {
    const text = buildLlmsFullTxt(ORIGIN, PRESET_CATALOG);
    for (const [path, route] of [
      ["/learn", { _tag: "LearnIndex" }],
      ["/docs", { _tag: "DocsIndex" }],
      ["/playground", { _tag: "Playground" }],
    ] as const) {
      expect(text).toContain(`<!-- source: ${ORIGIN}${path} -->`);
      const mirror = await (await handleMarkdownRoute(edgeFor(`${path}.md`), route)).text();
      const body = mirror.split(/^# [^\n]*\n\n/m)[1] ?? "";
      // The mirror's body (after its heading and the agent callout) is the part's body.
      const mirrorBody = body.slice(body.indexOf("\n\n") + 2).trim();
      expect({ path, body: mirrorBody.length > 100 && text.includes(mirrorBody) }).toEqual({ path, body: true });
    }
    expect(text).toContain("Preset P");
  });

  test("every page /llms.txt links as a mirror is in the corpus", () => {
    const index = buildLlmsTxt(ORIGIN);
    const full = buildLlmsFullTxt(ORIGIN, PRESET_CATALOG);
    for (const [, mirror] of index.matchAll(new RegExp(`\\]\\(${ORIGIN.replace(/[.]/g, "\\.")}(/[^)]*)\\.md\\)`, "g"))) {
      const page = mirror === "/index" ? "/" : mirror === "/skill" ? "/skill.md" : mirror;
      expect({ page, part: full.includes(`<!-- source: ${ORIGIN}${page} -->`) }).toEqual({ page, part: true });
    }
  });

  test("the Home line names what the home page has", () => {
    const line = buildLlmsTxt(ORIGIN).split("\n").find((candidate) => candidate.includes(`${ORIGIN}/index.md`)) ?? "";
    expect(line).not.toMatch(/exit codes/i);
  });
});

describe("one skill, one description", () => {
  test("the discovery index and /skill.md carry the front matter's own sentence", async () => {
    const index = JSON.parse(await buildAgentSkillsIndex(ORIGIN)) as { skills: ReadonlyArray<{ name: string; description: string }> };
    const frontMatter = /^---\n([\s\S]*?)\n---\n/.exec(SKILL_MD)?.[1] ?? "";
    expect(index.skills).toHaveLength(1);
    expect(index.skills[0]?.description).toBe(/^description: (.+)$/m.exec(frontMatter)?.[1]);
    expect(index.skills[0]?.description).toBe(SKILL_DESCRIPTION);
    expect(index.skills[0]?.name).toBe(/^name: (.+)$/m.exec(frontMatter)?.[1]);
  });
});

describe("skill.md agrees with the binary's source", () => {
  test("explain takes a slug (error_codes.zig `lookup_code` matches code or slug); 22 is the conform candidate limit; 1 is a usage or typecheck error", () => {
    expect(SKILL_MD).toContain("ttla explain <CODE|EXIT|SLUG|--list> [-json]");
    expect(SKILL_MD).toContain("| 22 | `conform` candidate state limit (`E5012`) or `observe` ambiguous log schema (`E5015`) |");
    expect(SKILL_MD).not.toMatch(/depth limit/);
    expect(SKILL_MD).toContain("| 1 | command-line usage error (or `typecheck` type error) |");
    expect(EXIT_STATUS.find((entry) => entry.code === 1)?.meaning).toContain("`typecheck` type error");
    expect(EXIT_STATUS.find((entry) => entry.code === 22)?.meaning).not.toMatch(/depth/);
  });
});

describe("Markdown mirror paths", () => {
  test("`/.md` and `/learn/.md` are not mirrors; the real ones are", () => {
    for (const path of ["/.md", "/learn/.md", "/docs/.md", "/docs/reference/.md", "/downloads/.md"]) expect({ path, route: parseMarkdownPath(path) }).toEqual({ path, route: null });
    expect(parseMarkdownPath("/learn.md")).toEqual({ _tag: "LearnIndex" });
    expect(parseMarkdownPath("/docs.md")).toEqual({ _tag: "DocsIndex" });
    expect(parseMarkdownPath("/index.md")).toEqual({ _tag: "Home" });
  });
});

describe("Worker routing", () => {
  const SHELL_HTML = `<!doctype html><html><head>${SHELL_MARKERS.HEAD_START}<title>x</title>${SHELL_MARKERS.HEAD_END}</head><body><div id="root">${SHELL_MARKERS.ROOT_FALLBACK}</div></body></html>`;
  // og.ts needs workerd's wasm; the Worker only reaches it under /og/.
  mock.module("@cf-wasm/og/workerd", () => ({ ImageResponse: { async: async () => new Response(null) } }));

  const request = async (path: string, init: RequestInit = {}): Promise<Response> => {
    const { default: worker } = await import("../../worker.ts");
    const env = {
      ASSETS: { fetch: async (input: Request) => new Response(new URL(input.url).pathname === "/presets.js" ? PRESET_SOURCE : SHELL_HTML) },
      SHARES_KV: { get: async () => null },
      SITE_ORIGIN: ORIGIN,
    } as unknown as WorkerEnv;
    return worker.fetch(new Request(`${ORIGIN}${path}`, init), env, { waitUntil() {}, passThroughOnException() {} } as unknown as EdgeContext["ctx"]);
  };
  const markdown = { headers: { accept: "text/markdown" } };

  test("a missing page: a Markdown 404 when Markdown was asked for, HTML otherwise", async () => {
    const missing = ["/nope", "/p/missing1234", "/docs/reference/missing", "/learn/99-nope"];
    for (const path of missing) {
      const html = await request(path);
      expect({ path, status: html.status, type: html.headers.get("content-type") }).toEqual({ path, status: 404, type: "text/html; charset=utf-8" });
      const viaAccept = await request(path, markdown);
      expect({ path, status: viaAccept.status, type: viaAccept.headers.get("content-type"), vary: viaAccept.headers.get("vary") }).toEqual({
        path,
        status: 404,
        type: "text/markdown; charset=utf-8",
        vary: "Accept",
      });
    }
    for (const path of ["/nope.md", "/docs/reference/missing.md", "/p/missing1234.md", "/.md", "/learn/.md"]) {
      const res = await request(path);
      expect({ path, status: res.status, type: res.headers.get("content-type") }).toEqual({ path, status: 404, type: "text/markdown; charset=utf-8" });
    }
  });

  test("a shared playground that exists would not become a 404 for Accept: it has no mirror, so it stays HTML", async () => {
    const res = await request("/playground", markdown);
    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toBe("text/markdown; charset=utf-8");
  });

  test("a known docs slug under the wrong quadrant is a 301 to its real path; an unknown slug stays a 404", async () => {
    for (const [from, to] of [
      ["/docs/guides/cli", "/docs/reference/cli"],
      ["/docs/guides/cli.md", "/docs/reference/cli.md"],
      ["/docs/tutorials/limits?x=1", "/docs/explanation/limits?x=1"],
    ] as const) {
      const res = await request(from);
      expect({ from, status: res.status, location: res.headers.get("location") }).toEqual({ from, status: 301, location: to });
    }
    const real = await request("/docs/reference/cli");
    expect(real.status).toBe(200);
    expect((await request("/docs/guides/not-a-slug")).status).toBe(404);
  });

  test("/llms-full.txt carries the learn index, the docs index and the playground", async () => {
    const text = await (await request("/llms-full.txt")).text();
    for (const path of ["/learn", "/docs", "/playground"]) expect(text).toContain(`<!-- source: ${ORIGIN}${path} -->`);
  });

  test("HEAD answers no body and the length a GET would send, never `content-length: 0` on a 200", async () => {
    for (const path of ["/llms.txt", "/skill.md", "/", "/docs/reference/cli.md"]) {
      const get = await request(path);
      const body = new TextEncoder().encode(await get.text());
      const head = await request(path, { method: "HEAD" });
      expect({ path, status: head.status, body: head.body, length: head.headers.get("content-length") }).toEqual({
        path,
        status: get.status,
        body: null,
        length: String(body.byteLength),
      });
    }
    const redirect = await request("/learn/", { method: "HEAD" });
    expect(redirect.status).toBe(301);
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

  const PRESETS_JS = 'export const PRESET_GROUPS = [\r\n  {"id": "g", "label": "G"}\r\n];\r\nexport const PRESETS = [\r\n  {"id": "p", "group": "g", "name": "P", "note": "n", "tla": "---- MODULE P ----\\nVARIABLE x\\n====", "cfg": "INIT Init"}\r\n];\r\n';

  const edgeWithPresets = (path: string): EdgeContext => {
    // Its own catalog, whatever another file loaded first (the Worker caches one per isolate).
    forgetPresetCatalog();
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
    expect(html.match(/<\/script>/g)?.length).toBe(2); // JSON-LD, the App's state
    expect(html).not.toContain("tiger-initial-share");
    expect(html).toContain("$&amp; $' &lt;/script&gt;"); // String.replace patterns stayed literal (Effect UI leaves ' raw in text)
    expect(contentOf(tagIn(html, "meta", "property", "og:image"))).toBe(`${ORIGIN}/og/p/abcDEF1234.png`);
    expect(contentOf(tagIn(html, "meta", "name", "twitter:card"))).toBe("summary_large_image");
    expect(html).not.toContain(SHELL_MARKERS.ROOT_FALLBACK);
    // The body is the App (server/render.ts); the shared spec's record rides once, in the App's state.
    expect(html).toMatch(/<div id="app"><!--\[\/App--><div class="site-shell">.*<main id="page-host" class="site-main" tabindex="-1">/s);
    // The hostile title is escaped in the body too, wherever the page shows it.
    expect(html).not.toContain("<img src=x onerror=alert(1)>");
    const states = [...html.matchAll(/<script type="application\/json" id="app-state">(.*?)<\/script>/gs)].map((match) => match[1] ?? "");
    expect(states).toHaveLength(1);
    // The record is in the page once, in that state, escaped: its title and spec have no raw `<`.
    expect(states[0]).not.toMatch(/<\/script|<img|<!--/i);
    const decoded = JSON.stringify(JSON.parse(states[0] ?? ""));
    expect(decoded.split(JSON.stringify(share.spec)).length - 1).toBe(1);
    expect(decoded.split(JSON.stringify(share.title)).length - 1).toBe(1);
  });

  test("missing share and unknown doc are 404 + noindex", async () => {
    const missing = await resolveRouteMeta(edgeFor("/p/nonexistent1", null), { _tag: "SharedPlayground", id: "nonexistent1" });
    expect(missing.status).toBe(404);
    expect(contentOf(tagIn(injectEdgeMeta(SHELL, missing, ORIGIN), "meta", "name", "robots"))).toBe("noindex");
    const doc = await resolveRouteMeta(edgeFor("/docs/reference/missing", null), { _tag: "DocsArticle", quadrant: "reference", slug: "missing" });
    expect(doc.status).toBe(404);
  });

  test("home meta: canonical, markdown alternate, SoftwareApplication, semantic main", async () => {
    const meta: RouteMeta = await resolveRouteMeta(edgeFor("/", null), { _tag: "Home" });
    const html = injectEdgeMeta(SHELL, meta, ORIGIN);
    expect(tagIn(html, "link", "rel", "canonical")).toContain(`href="${ORIGIN}/"`);
    expect(tagIn(html, "link", "type", "text/markdown")).toContain(`href="${ORIGIN}/index.md"`);
    expect(jsonLdIn(html)[0]?.["@type"]).toBe("SoftwareApplication");
    // The headline claim and a link to the receipts; the numbers stay on the benchmarks article.
    // The home page's own tree: its h1 is the headline with the subhead as its muted second line.
    expect(meta.body).toContain(
      `id="home-title">${CLAIMS.headline.replace("TLA+", '<span class="ui-tlaplus">TLA<sup>+</sup></span>')} <span class="ui-heading-second">${CLAIMS.subhead}</span></h1>`,
    );
    expect(meta.body).toContain('href="/docs/explanation/benchmarks"');
    // Neither the head nor the page carries a benchmark numeral, visually hidden text included
    // (the chart is described as drawn).
    const head = `${titleIn(html)} ${contentOf(tagIn(html, "meta", "name", "description"))}`;
    // Drawings are SVG coordinates, not claims.
    const page = meta.body.replace(/<svg\b[\s\S]*?<\/svg>/g, "");
    for (const text of [head, page]) {
      expect(text).not.toContain(fmt.arenaDate());
      expect(text).not.toContain(fmt.arenaCpu("ttla"));
      expect(text).not.toContain(FACTS.arena.runDate);
      expect(text).not.toContain("27.5");
      expect(text).not.toMatch(/#1\b|ranked|telemetry|zero network/i);
    }
  });

  test("downloads meta: canonical, markdown alternate, WebPage + breadcrumb, and the page's own tree as the no-JS HTML", async () => {
    const meta: RouteMeta = await resolveRouteMeta(edgeFor("/downloads", null), { _tag: "Downloads" });
    expect(meta.status).toBe(200);
    const html = injectEdgeMeta(SHELL, meta, ORIGIN);
    expect(titleIn(html)).toBe("Downloads · tiger-tla");
    expect(contentOf(tagIn(html, "meta", "property", "og:image"))).toBe(`${ORIGIN}/og/page/downloads.png`);
    expect(tagIn(html, "link", "rel", "canonical")).toContain(`href="${ORIGIN}/downloads"`);
    expect(tagIn(html, "link", "type", "text/markdown")).toContain(`href="${ORIGIN}/downloads.md"`);
    expect(jsonLdIn(html).map((block) => block["@type"])).toEqual(["WebPage", "BreadcrumbList"]);
    // The body is the App rendered for the request (server/render.ts): the shell's header, main#page-host
    // and footer around the Effect UI page, then the App's state for hydration.
    const fallback = meta.body;
    expect(fallback.startsWith('<div id="app"><!--[/App--><div class="site-shell">')).toBe(true);
    expect(fallback).toContain('<main id="page-host" class="site-main" tabindex="-1">');
    expect(fallback).toContain('<header class="site-header">');
    expect(fallback).toContain('<footer class="site-footer">');
    expect(fallback).toContain('aria-current="page"');
    expect(fallback).toContain(">Downloads</h1>");
    for (const channel of fmt.liveChannels()) for (const command of channel.commands) expect(fallback).toContain(command.replace(/&/g, "&amp;"));
    // The kit's tabs with the neutral tab selected (ids come from the instance path), no
    // actions, and the state after the container.
    expect(fallback).toMatch(/<button[^>]* role="tab" id="[^"]*-tab-shell" aria-selected="true"[^>]*>Shell<\/button>/);
    expect(fallback).not.toContain('data-action="copy"');
    expect(fallback).toMatch(/<\/div><script type="application\/json" id="app-state">\{"\/App":/);
    const markdown = await (await handleMarkdownRoute(edgeFor("/downloads.md", null), { _tag: "Downloads" })).text();
    expect(markdown.startsWith("---\n")).toBe(true);
    expect(markdown).toContain("# Downloads\n");
  });

  test("chapter meta uses chapter data when present, 200 for every closed slug", async () => {
    for (const slug of LEARN_CHAPTER_SLUGS) {
      const meta = await resolveRouteMeta(edgeFor(`/learn/${slug}`, null), { _tag: "LearnChapter", slug });
      expect(meta.status).toBe(200);
      const html = injectEdgeMeta(SHELL, meta, ORIGIN);
      expect(titleIn(html).endsWith(" · Learn TLA+ · tiger-tla")).toBe(true);
      expect(contentOf(tagIn(html, "meta", "property", "og:image"))).toBe(`${ORIGIN}/og/page/learn-${slug}.png`);
    }
  });

  test("a share's head and its card say one sentence for a share: one copy, imported by both", async () => {
    const { SHARE_SUMMARY } = await import("../../pages/playground/copy.ts");
    const fs = await import("node:fs");
    for (const [file, from] of [["../../pages/playground/head.ts", "\\.\\/copy\\.ts"], ["../../server/og.ts", "\\.\\.\\/pages\\/playground\\/copy\\.ts"]] as const) {
      const source = fs.readFileSync(new URL(file, import.meta.url), "utf8");
      expect(source).toMatch(new RegExp(`import \\{[^}]*\\bSHARE_SUMMARY\\b[^}]*\\} from "${from}"`));
      expect(source).not.toContain(`"${SHARE_SUMMARY}"`);
    }
  });

  test("unknown ?preset= is never in the head (plain playground title + canonical); the page says it does not exist", async () => {
    const meta = await resolveRouteMeta(edgeWithPresets("/playground?preset=evil-preset"), { _tag: "Playground", presetId: "evil-preset" });
    expect(titleIn(meta.head)).toBe("Playground · tiger-tla");
    expect(meta.canonicalPath).toBe("/playground");
    expect(meta.head).not.toContain("evil-preset");
    // The page shows the first example under a note that names the id it was asked for.
    expect(meta.body).toContain("which does not exist");
    const known = await resolveRouteMeta(edgeWithPresets("/playground?preset=p"), { _tag: "Playground", presetId: "p" });
    expect(titleIn(known.head)).toBe("P · Playground · tiger-tla");
    expect(known.canonicalPath).toBe("/playground?preset=p");
    expect(tagIn(known.head, "link", "rel", "canonical")).toContain(`href="${ORIGIN}/playground?preset=p"`);
  });

});

describe("robots + sitemap", () => {
  test("robots is permissive and points at the sitemap", () => {
    const robots = renderRobotsTxt(ORIGIN);
    expect(robots).toContain("User-agent: *\nAllow: /");
    expect(robots).toContain(`Sitemap: ${ORIGIN}/sitemap.xml`);
  });

  test("sitemap lists every page and agent file, every example under its own canonical, and the first one as /playground only", () => {
    const xml = renderSitemapXml(ORIGIN, ["last-ticket", "bakery"]);
    for (const id of ["lease", "retry", "last-ticket", "bakery"]) expect(xml).toContain(`<loc>${ORIGIN}/playground?preset=${id}</loc>`);
    expect(xml).not.toContain("preset=oversell");
    for (const path of ["/", "/learn", "/docs", "/playground", "/downloads", "/skill.md", "/llms.txt", "/llms-full.txt", ...LEARN_CHAPTER_SLUGS.map((slug) => `/learn/${slug}`), ...DOCS_CATALOG.map((doc) => doc.path)]) {
      expect(xml).toContain(`<loc>${ORIGIN}${path}</loc>`);
    }
  });
});

describe("preset catalog parser", () => {
  test("parses the JSON array literals and rejects a broken file", () => {
    const source = 'export const PRESET_GROUPS = [\n  {"id": "g", "label": "G"}\n];\nexport const PRESETS = [\n  {"id": "p", "group": "g", "name": "P", "note": "n", "deadlock": true, "tla": "---- MODULE P ----", "cfg": ""}\n];\n';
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
    const good = 'export const PRESET_GROUPS = [\n  {"id": "g", "label": "G"}\n];\nexport const PRESETS = [\n  {"id": "p", "group": "g", "name": "P", "note": "n", "tla": "---- MODULE P ----\\nVARIABLE x\\n====", "cfg": "INIT Init"}\n];\n';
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

  test("docMarkdown is the page's sections, with each figure as its label, caption and step sentences", async () => {
    // The words the docs page uses for its figures ("state", src/figures/parts.ts manifestOf).
    const { manifestOf } = await import("../../figures/parts.ts");
    const { figuresOf } = await import("../../pages/docs/articleFigures.ts");
    let figures = 0;
    for (const doc of DOCS_CATALOG) {
      const text = docMarkdown(ORIGIN, doc);
      expect(text.startsWith(`**${doc.directAnswer}**`)).toBe(true);
      for (const section of doc.sections) expect({ doc: doc.path, heading: text.includes(section.heading) }).toEqual({ doc: doc.path, heading: true });
      for (const figure of figuresOf(doc)) {
        figures += 1;
        const entry = manifestOf(figure.figure as Parameters<typeof manifestOf>[0], "state");
        expect(text).toContain(`${figure.fig}: `);
        expect(text).toContain(entry.card.caption);
        for (const step of entry.steps.default) expect({ doc: doc.path, step: text.includes(step.spoken) }).toEqual({ doc: doc.path, step: true });
      }
      for (const path of (doc.relatedPaths ?? []).filter((related) => related.startsWith("/"))) expect(text).toContain(`- ${markdownUrlFor(ORIGIN, path)}`);
    }
    console.log(`docMarkdown: ${figures} figure(s) written as text`);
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

  test("OG cards: the site's sheet, the pages' own words, Plex type, no red, no badge, no benchmark numeral", async () => {
    const { buildOgElement, pageCardFor, shareCardFor, snippetLines } = await og();
    const { OG_FONT_FAMILY } = await import("../../assets/fonts/index.ts");
    const { DOCS_COPY } = await import("../../pages/docs/copy.ts");
    const { DOWNLOADS } = await import("../../pages/downloads/copy.ts");
    const { LEARN_INDEX_COPY } = await import("../../pages/learn/copy.ts");
    const { START_EXAMPLES } = await import("../../pages/playground/examples.ts");

    /** Every string child in a Satori element tree, in document order. */
    const textsOf = (node: unknown): ReadonlyArray<string> => {
      if (typeof node === "string") return [node];
      if (Array.isArray(node)) return node.flatMap(textsOf);
      if (typeof node !== "object" || node === null) return [];
      const props: unknown = Reflect.get(node, "props");
      if (typeof props !== "object" || props === null) return [];
      return textsOf(Reflect.get(props, "children"));
    };
    /** DESIGN.md light tokens: paper, panel, ink, muted, and the three syntax colours. Never the signal red. */
    const PALETTE = new Set(["#fcfbf8", "#f4f2ed", "#171612", "#504d45", "#1d4f9c", "#1a6b3f", "#8a4b12"]);
    const colorsOf = (json: string): ReadonlyArray<string> => [...new Set([...json.matchAll(/"(?:color|backgroundColor)":"(#[0-9a-f]{6})"/g)].map((match) => match[1] ?? ""))];
    const fontsOf = (json: string): ReadonlyArray<string> => [...new Set([...json.matchAll(/"fontFamily":"([^"]+)"/g)].map((match) => match[1] ?? ""))];

    for (const slug of ["home", "learn", "docs", "playground", "downloads", "learn-01-states", "docs-reference-cli"]) {
      const page = pageCardFor(slug);
      if (page === null) throw new Error(`expected a ${slug} card`);
      // The home card has no section label: its title is the headline, and a label would repeat it.
      if (slug === "home") expect(page.card.eyebrow).toBe("");
      else expect(page.card.eyebrow.length).toBeGreaterThan(0);
      expect(page.card.badge).toBeUndefined();
      expect(page.card.stats).toBeUndefined();
      // "Fastest" is the headline claim; a rank or a benchmark number is not.
      const copy = `${page.card.title} ${page.card.subtitle}`;
      expect(copy).not.toMatch(/#1\b|\branked\b|least resource/i);
      expect(copy).not.toMatch(/27\.3|4\.49|227|\bMB\b|×/);
      const json = JSON.stringify(buildOgElement(page.card));
      for (const color of colorsOf(json)) expect({ slug, color, inPalette: PALETTE.has(color) }).toEqual({ slug, color, inPalette: true });
      for (const font of fontsOf(json)) expect<ReadonlyArray<string>>([OG_FONT_FAMILY.sans, OG_FONT_FAMILY.mono]).toContain(font);
      expect(json).not.toMatch(/gradient|boxShadow|borderRadius|"img"/i);
      // The sheet: two ink frame rules and the ruled top bar.
      expect(json).toContain('"borderLeft":"1px solid #171612"');
      expect(json).toContain('"borderBottom":"1px solid #171612"');
    }

    // Home: the wordmark, the headline and its muted second line. Nothing else.
    const home = pageCardFor("home");
    if (home === null) throw new Error("expected home card");
    expect(textsOf(buildOgElement(home.card))).toEqual(["tiger-tla", CLAIMS.headline, CLAIMS.subhead]);

    // Section cards: the page's own H1 and lead (clamped).
    const words = (slug: string): ReadonlyArray<string> => {
      const page = pageCardFor(slug);
      if (page === null) throw new Error(`expected a ${slug} card`);
      return textsOf(buildOgElement(page.card));
    };
    expect(words("learn").slice(0, 3)).toEqual(["tiger-tla", "LEARN", LEARN_INDEX_COPY.h1]);
    expect(words("docs").slice(0, 3)).toEqual(["tiger-tla", "DOCS", DOCS_COPY.index.h1]);
    expect(words("downloads").slice(0, 3)).toEqual(["tiger-tla", "DOWNLOADS", DOWNLOADS.h1]);
    // The playground's own card, not the first example's.
    expect(words("playground").slice(0, 3)).toEqual(["tiger-tla", "PLAYGROUND", "Playground"]);
    // The sentence is drawn whole (a run with a flag in it is one box per word).
    for (const slug of ["learn", "docs", "playground", "downloads"]) expect(words(slug).slice(3).join(" ").startsWith(pageCardFor(slug)?.card.subtitle ?? "\0")).toBe(true);

    // A docs article: "Docs · <quadrant>", its title, its description as plain text.
    const docsRef = words("docs-reference-cli");
    expect(docsRef.slice(0, 3)).toEqual(["tiger-tla", "DOCS · REFERENCE", "CLI reference"]);
    expect(docsRef.slice(3).join(" ")).toBe(pageCardFor("docs-reference-cli")?.card.subtitle ?? "\0");
    expect(docsRef.slice(3).join(" ")).not.toContain("`");

    const share = shareCardFor({
      id: "abcDEF1234",
      title: "W".repeat(90),
      spec: `---- MODULE ${"M".repeat(40)} ----\n${"x\n".repeat(12000)}====`,
      cfg: "",
      flags: { deadlock: false, symbolic: true, symmetry: true },
      createdAt: "2026-12-08T00:00:00.000Z",
    });
    expect(share.card.eyebrow).toBe("Playground");
    expect(share.card.badge).toBeUndefined();
    expect(share.card.stats).toBeUndefined();
    expect(share.card.subtitle).toBe("A TLA+ spec shared from the tiger-tla playground.");
    expect(share.card.codePreviewLines?.length).toBe(11);
    for (const line of share.card.codePreviewLines ?? []) expect(line.length).toBeLessThanOrEqual(44);
    const shareJson = JSON.stringify(buildOgElement(share.card));
    for (const color of colorsOf(shareJson)) expect(PALETTE.has(color)).toBe(true);

    const ch01 = pageCardFor("learn-01-states");
    if (ch01 === null) throw new Error("expected learn-01-states card");
    const ch01Element = buildOgElement(ch01.card);
    const rendered = JSON.stringify(ch01Element);
    // Code on the panel ground: no title bar, filename or line numbers.
    expect(rendered).toContain('"backgroundColor":"#f4f2ed"');
    expect(rendered).not.toContain(".tla");
    expect(textsOf(ch01Element).slice(0, 4)).toEqual(["tiger-tla", "LEARN · CHAPTER 1", ch01.card.title, ch01.card.subtitle]);
    expect(textsOf(ch01Element).some((text) => /^\d+$/.test(text.trim()))).toBe(false);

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

    for (const forbidden of ["localhost", "tiger-tla.dev", "v0.9.0", "v0.10.0", "v0.10.1", "27.3", "27.5", "24.3", "MINUTES", "CONCEPTS", "DEADLOCK"]) {
      expect(rendered).not.toContain(forbidden);
      expect(shareJson).not.toContain(forbidden);
    }
  });
});

describe("AEO & Agent Skills Discovery", () => {
  test("buildAgentSkillsIndex follows v0.2.0 archive schema with exact SHA-256 digest of the skill zip", async () => {
    const raw = await buildAgentSkillsIndex(ORIGIN);
    const parsed = JSON.parse(raw) as {
      $schema: string;
      skills: Array<{ name: string; type: string; description: string; url: string; digest: string }>;
    };
    expect(parsed.$schema).toBe(AGENT_SKILLS_SCHEMA);
    expect(parsed.skills).toHaveLength(1);
    const skill = parsed.skills[0]!;
    expect(skill.name).toBe("tiger-tla");
    expect(skill.type).toBe("archive");
    expect(skill.url).toBe(`${ORIGIN}${SKILL_ARCHIVE_PATH}`);
    expect(skill.digest).toBe(SKILL_ARCHIVE_DIGEST);
    expect(skill.digest).toMatch(/^sha256:[0-9a-f]{64}$/);
  });

  test("worker serves /references/<slug>.md and revalidates /.well-known/agent-skills/index.json", async () => {
    const { default: worker } = await import("../../worker.ts");
    const env = {
      ASSETS: { fetch: async () => new Response("unused", { status: 404 }) },
      SHARES_KV: { get: async () => null },
      SITE_ORIGIN: ORIGIN,
    } as unknown as WorkerEnv;
    const ctx = { waitUntil() {}, passThroughOnException() {} } as unknown as EdgeContext["ctx"];

    const idxRes = await worker.fetch(new Request(`${ORIGIN}/.well-known/agent-skills/index.json`), env, ctx);
    expect(idxRes.status).toBe(200);
    expect(idxRes.headers.get("cache-control")).toBe("public, max-age=0, must-revalidate");

    const refRes = await worker.fetch(new Request(`${ORIGIN}/references/progress.md`), env, ctx);
    expect(refRes.status).toBe(200);
    expect(refRes.headers.get("content-type")).toBe("text/markdown; charset=utf-8");
    expect(await refRes.text()).toContain("implied_inits");

    const wkRefRes = await worker.fetch(new Request(`${ORIGIN}/.well-known/agent-skills/tiger-tla/references/evidence.md`), env, ctx);
    expect(wkRefRes.status).toBe(200);
    expect(await wkRefRes.text()).toContain("--oracle-only");

    const missRes = await worker.fetch(new Request(`${ORIGIN}/references/missing.md`), env, ctx);
    expect(missRes.status).toBe(404);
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
    const shell = `<html><head>${SHELL_MARKERS.HEAD_START}${SHELL_MARKERS.HEAD_END}</head><body><div id="root">${SHELL_MARKERS.ROOT_FALLBACK}</div></body></html>`;
    const html = injectEdgeMeta(shell, meta, ORIGIN);
    const ldBlocks = jsonLdIn(html);
    expect(ldBlocks.map((b) => b["@type"])).toEqual(["TechArticle", "BreadcrumbList"]);
    expect(html).toContain(`href="${ORIGIN}/.well-known/agent-skills/index.json"`);
  });
});
