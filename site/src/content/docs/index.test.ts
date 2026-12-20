import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { DocQuadrant } from "../../contracts.ts";
import { CLI_FLAGS, DOCS_CATALOG, DOC_QUADRANTS, EXIT_CODES } from "./index.ts";
import { headingId } from "./support.ts";
import { fmt } from "../../facts.ts";

/** The article at `/docs/<quadrant>/<slug>`, or undefined. */
const findDoc = (quadrant: string, slug: string) => DOCS_CATALOG.find((entry) => entry.quadrant === quadrant && entry.slug === slug);

const REPO = join(import.meta.dir, "..", "..", "..", "..");
const mainZig = readFileSync(join(REPO, "src", "main.zig"), "utf8");
const usageStart = mainZig.indexOf("const usage =");
const usage = mainZig.slice(usageStart, mainZig.indexOf("\n;", usageStart));
const lspMd = readFileSync(join(REPO, "docs", "LSP.md"), "utf8");

const words = (text: string): number => text.trim().split(/\s+/).length;

/** The Markdown with fenced code blocks removed, so `# comment` lines in shell samples are not read as headings. */
const withoutFences = (markdown: string): string => markdown.replace(/^```[\s\S]*?^```$/gm, "");

const EXPECTED_SLUGS: Record<DocQuadrant, ReadonlyArray<string>> = {
  tutorials: ["first-spec", "ci-verification"],
  guides: ["migrate-from-tlc", "pluscal", "trace-conformance", "editor-lsp", "large-state-spaces", "embed-sdk"],
  reference: ["cli", "tla-syntax", "lsp", "wasm-api"],
  explanation: ["architecture", "benchmarks", "por-and-symbolic", "limits"],
};

const EXPECTED_FLAGS = [
  "-config", "-workers", "-deadlock", "-simulate", "-depth", "-seed", "-aril", "-dump", "-dumpTrace", "-loadTrace",
  "--dump-itf", "--dump-mermaid", "--mermaid-style", "--dump-svg", "--svg-theme", "-json", "-tool", "-terse",
  "-nowarning", "-cleanup", "-noGenerateSpecTE", "-metadir", "-store", "-fpmem", "-checkpoint", "--checkpoint-levels",
  "-recover", "-dfid", "-fp", "-fpbits", "-coverage", "-lncheck", "--tier", "--gpu", "--gpu-sim", "--dump-gpu-kernel",
  "--por", "--symbolic", "--symbolic=ic3", "--symbolic-depth", "--export-btor2", "--ic3-solver", "--portfolio",
  "--hunters", "--prove", "--triage-depth", "--vacuity", "--observation", "--trace", "--trace-format",
  "--max-hidden-steps", "--require-all-actions", "--require-all-fields", "--max-stutters", "--cache", "--cache-dir",
  "-DTLA-Library=", "--auto-symmetry", "--exact-keys", "--diff-trace", "--unicode", "--auto-cfg", "--perf-report", "--help", "-version",
];

/** Exit codes the binary returns that the usage text of src/main.zig does not list (src/types.zig). */
const UNLISTED_EXIT_CODES = [14, 75, 76, 77] as const;

describe("EXIT_CODES", () => {
  test("is exactly the 18 codes the binary returns, ascending", () => {
    expect(EXIT_CODES.map((entry) => entry.code)).toEqual([0, 1, 10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 75, 76, 77, 150, 151, 255]);
  });

  test("every listed code and its name appear in the usage text of src/main.zig", () => {
    const exitText = usage.slice(usage.indexOf("Exit status:")).replace(/\\\\/g, " ").replace(/\s+/g, " ");
    for (const entry of EXIT_CODES) {
      expect(entry.meaning.length).toBeGreaterThan(20);
      if ((UNLISTED_EXIT_CODES as ReadonlyArray<number>).includes(entry.code)) continue;
      expect(exitText).toContain(`${entry.code} ${entry.name}`);
    }
  });

  test("the codes the usage text omits come from src/types.zig", () => {
    const types = readFileSync(join(REPO, "src", "types.zig"), "utf8");
    expect(types).toContain(".assertion => 14,");
    expect(types).toContain(".tautology => 77,");
    expect(types).toContain("TLC exits 75 for an evaluation error");
    expect(types).toContain("76 for a direct invariant eval error");
    for (const code of UNLISTED_EXIT_CODES) expect(EXIT_CODES.find((entry) => entry.code === code)?.meaning).toContain("Not listed in the usage text");
  });
});

describe("CLI_FLAGS", () => {
  test("covers the 65 flags of the usage text, once each", () => {
    const flags = CLI_FLAGS.map((entry) => entry.flag);
    expect(flags.length).toBe(65);
    expect(new Set(flags).size).toBe(65);
    expect([...flags].sort()).toEqual([...EXPECTED_FLAGS].sort());
  });

  test("every flag exists in the usage text of src/main.zig", () => {
    for (const entry of CLI_FLAGS) {
      expect(usage).toContain(entry.flag);
      if (entry.arg !== undefined) expect(entry.arg.length).toBeGreaterThan(0);
    }
  });

  test("every example invokes ttla with its own flag", () => {
    for (const entry of CLI_FLAGS) {
      expect(entry.example.startsWith("ttla ")).toBe(true);
      expect(entry.example).toContain(entry.flag);
      expect(entry.summary.length).toBeGreaterThan(10);
    }
  });
});

describe("DOCS_CATALOG", () => {
  test("has the 16 articles, in quadrant and order sequence", () => {
    expect(DOCS_CATALOG.length).toBe(16);
    for (const quadrant of DOC_QUADRANTS) {
      const slugs = DOCS_CATALOG.filter((doc) => doc.quadrant === quadrant).map((doc) => doc.slug);
      expect(slugs).toEqual([...EXPECTED_SLUGS[quadrant]]);
    }
    const position = (doc: { quadrant: DocQuadrant; order: number }): number =>
      DOC_QUADRANTS.indexOf(doc.quadrant) * 1000 + doc.order;
    const positions = DOCS_CATALOG.map(position);
    expect(positions).toEqual([...positions].sort((a, b) => a - b));
  });

  test("has no duplicate quadrant/slug pair and no order collision inside a quadrant", () => {
    const pairs = DOCS_CATALOG.map((doc) => `${doc.quadrant}/${doc.slug}`);
    expect(new Set(pairs).size).toBe(pairs.length);
    const orders = DOCS_CATALOG.map((doc) => `${doc.quadrant}#${doc.order}`);
    expect(new Set(orders).size).toBe(orders.length);
  });

  test("derives path, OG image path and update date from quadrant and slug", () => {
    for (const doc of DOCS_CATALOG) {
      expect(doc.path).toBe(`/docs/${doc.quadrant}/${doc.slug}`);
      expect(doc.ogImagePath).toBe(`/og/page/docs-${doc.quadrant}-${doc.slug}.png`);
      expect(doc.updatedAt).toMatch(/^\d{4}-\d{2}-\d{2}$/);
      expect(doc.slug).toMatch(/^[a-z0-9]+(-[a-z0-9]+)*$/);
    }
  });

  test("every direct answer is 40 to 60 words and stands alone", () => {
    for (const doc of DOCS_CATALOG) {
      const count = words(doc.directAnswer);
      expect({ path: doc.path, count, ok: count >= 40 && count <= 60 }).toEqual({ path: doc.path, count, ok: true });
      expect(doc.directAnswer).not.toMatch(/\b(above|below|as mentioned|this section|see also)\b/i);
      expect(doc.directAnswer).not.toContain("](");
      expect(doc.directAnswerLead).toBe(doc.directAnswer);
      expect(doc.summary).toBe(doc.description);
      expect(doc.description.length).toBeGreaterThan(60);
      // seo.ts cuts meta descriptions near 160 characters; stay under so nothing is cut.
      expect({ path: doc.path, length: doc.description.length, ok: doc.description.length <= 160 }).toEqual({
        path: doc.path,
        length: doc.description.length,
        ok: true,
      });
    }
  });

  test("every article has sections, headings with unique ids, and body-only Markdown", () => {
    for (const doc of DOCS_CATALOG) {
      expect(doc.sections.length).toBeGreaterThanOrEqual(5);
      expect(doc.headings.length).toBe(doc.sections.length);
      const ids = doc.sections.map((section) => section.id);
      expect(new Set(ids).size).toBe(ids.length);
      doc.sections.forEach((section, index) => {
        expect(section.id).toBe(headingId(section.heading));
        expect(doc.headings[index]).toEqual({ id: section.id, heading: section.heading });
        expect(section.bodyMarkdown.trim().length).toBeGreaterThan(40);
        expect(withoutFences(section.bodyMarkdown)).not.toMatch(/^#{1,2} /m);
      });
      // `markdown` is body-only. server/markdown.ts and content/agent/pages.ts add the
      // frontmatter, the `# title` and the direct answer, so any of them here is emitted twice.
      expect(doc.markdown).toBe(doc.bodyMarkdown);
      expect({ path: doc.path, frontmatter: doc.markdown.startsWith("---") }).toEqual({ path: doc.path, frontmatter: false });
      expect({ path: doc.path, h1: doc.markdown.startsWith("# ") }).toEqual({ path: doc.path, h1: false });
      expect(doc.markdown.startsWith(`## ${doc.sections[0]?.heading}\n`)).toBe(true);
      expect(withoutFences(doc.markdown)).not.toMatch(/^# /m);
      expect(withoutFences(doc.markdown)).not.toMatch(/^---\s*$/m);
      expect(doc.markdown).not.toContain(doc.directAnswer);
      expect(doc.markdown).not.toContain(`title: ${JSON.stringify(doc.title)}`);
      expect(doc.markdown.endsWith("\n")).toBe(false);
      expect(doc.bodyMarkdown.length).toBeGreaterThan(1500);
      expect(doc.keywords.length).toBeGreaterThanOrEqual(6);
    }
  });

  test("code fences are balanced and labelled", () => {
    for (const doc of DOCS_CATALOG) {
      const fences = doc.bodyMarkdown.split("\n").filter((line) => line.startsWith("```"));
      expect({ path: doc.path, even: fences.length % 2 === 0 }).toEqual({ path: doc.path, even: true });
      fences.forEach((line, index) => {
        if (index % 2 === 0) expect({ path: doc.path, line, labelled: line.length > 3 }).toEqual({ path: doc.path, line, labelled: true });
        else expect(line).toBe("```");
      });
    }
  });

  test("no unresolved template escape or interpolation leaks into the text", () => {
    for (const doc of DOCS_CATALOG) {
      expect(doc.markdown).not.toContain("\\`");
      expect(doc.markdown).not.toContain("[object Object]");
      expect(withoutFences(doc.markdown)).not.toContain("${");
      // A doubled backslash is right only where the sample's own language escapes it (JSON, TOML).
      expect(withoutFences(doc.markdown)).not.toContain("\\\\");
      for (const fence of doc.markdown.matchAll(/^```([a-z]*)\n([\s\S]*?)^```$/gm)) {
        const lang = fence[1] ?? "";
        if (["json", "ndjson", "toml"].includes(lang)) continue;
        expect({ path: doc.path, lang, clean: !(fence[2] ?? "").includes("\\\\") }).toEqual({ path: doc.path, lang, clean: true });
      }
    }
  });

  // Bun writes a template's non-ASCII as `\uXXXX` in its raw text too; `md` reads raw, so "×" once printed as `×`.
  test("a non-ASCII character in an article prints as itself, not as an escape", () => {
    for (const doc of DOCS_CATALOG) {
      expect({ path: doc.path, escapes: doc.markdown.match(/\\u(?:\{[0-9A-Fa-f]+\}|[0-9A-Fa-f]{4})/g) ?? [] }).toEqual({ path: doc.path, escapes: [] });
      expect({ path: doc.path, entities: withoutFences(doc.markdown).match(/&(?:[a-z]+|#[0-9]+|#x[0-9a-f]+);/gi) ?? [] }).toEqual({ path: doc.path, entities: [] });
    }
    expect(DOCS_CATALOG.find((doc) => doc.path === "/docs/explanation/por-and-symbolic")?.markdown).toContain("all 4 × 4 × 4 = 64 combinations");
  });

  test("internal links and relatedPaths resolve", () => {
    const docPaths = new Set<string>(DOCS_CATALOG.map((doc) => doc.path));
    const resolves = (path: string): boolean =>
      docPaths.has(path) || path === "/playground" || /^\/learn\/\d{2}-[a-z-]+$/.test(path);
    for (const doc of DOCS_CATALOG) {
      for (const related of doc.relatedPaths ?? []) {
        expect({ from: doc.path, related, ok: resolves(related) && related !== doc.path }).toEqual({ from: doc.path, related, ok: true });
      }
      for (const match of doc.bodyMarkdown.matchAll(/\]\((\/[^)#\s]*)(#[^)\s]*)?\)/g)) {
        const target = match[1] ?? "";
        expect({ from: doc.path, target, ok: resolves(target) }).toEqual({ from: doc.path, target, ok: true });
        const anchor = match[2];
        if (anchor !== undefined && docPaths.has(target)) {
          const ids = DOCS_CATALOG.find((entry) => entry.path === target)?.sections.map((section) => section.id) ?? [];
          expect({ from: doc.path, target, anchor, ok: ids.includes(anchor.slice(1)) }).toEqual({ from: doc.path, target, anchor, ok: true });
        }
      }
      for (const match of doc.bodyMarkdown.matchAll(/\]\((#[^)\s]+)\)/g)) {
        const anchor = (match[1] ?? "").slice(1);
        expect({ from: doc.path, anchor, ok: doc.sections.some((section) => section.id === anchor) }).toEqual({ from: doc.path, anchor, ok: true });
      }
    }
  });
});

describe("ground truth", () => {
  test("the editor guide keeps every code block of docs/LSP.md verbatim", () => {
    const guide = findDoc("guides", "editor-lsp");
    expect(guide).toBeDefined();
    const blocks = [...lspMd.matchAll(/```[a-z]*\n([\s\S]*?)```/g)].map((match) => match[1] ?? "");
    expect(blocks.length).toBe(6);
    for (const block of blocks) expect(guide?.bodyMarkdown).toContain(block);
    for (const editor of ["Neovim", "Helix", "Zed", "VS Code"]) {
      expect(guide?.headings.some((heading) => heading.heading === editor)).toBe(true);
    }
  });

  test("the CLI reference lists every flag and every exit code", () => {
    const reference = findDoc("reference", "cli");
    expect(reference).toBeDefined();
    for (const entry of CLI_FLAGS) expect(reference?.bodyMarkdown).toContain(`\`${entry.flag}`);
    for (const entry of EXIT_CODES) expect(reference?.bodyMarkdown).toContain(`| ${entry.code} | ${entry.name} |`);
    for (const form of ["ttla pcal", "ttla conform", "ttla lsp", "ttla java"]) {
      expect(usage).toContain(form);
      expect(reference?.bodyMarkdown).toContain(form);
    }
  });

  test("CLI -json fields and wasm_check fields are documented apart", () => {
    const cli = findDoc("reference", "cli");
    const wasm = findDoc("reference", "wasm-api");
    const cliJson = cli?.sections.find((section) => section.id === "json-output")?.bodyMarkdown ?? "";
    const wasmResult = wasm?.sections.find((section) => section.id === "wasm_check-result")?.bodyMarkdown ?? "";
    expect(cliJson.length).toBeGreaterThan(0);
    expect(wasmResult.length).toBeGreaterThan(0);
    for (const wasmOnly of ["violated_name", "trace_text", "states_text", "level_counts"]) {
      expect(wasmResult).toContain(wasmOnly);
      expect(cliJson).not.toContain(wasmOnly);
    }
    for (const cliOnly of ["init_generated", "outdegree", "loop_to", "por_active"]) {
      expect(cliJson).toContain(cliOnly);
      expect(wasmResult).not.toContain(cliOnly);
    }
    const delta = wasm?.sections.find((section) => section.id === headingId("Differences from CLI -json"))?.bodyMarkdown ?? "";
    for (const pair of ["`name`", "`violated_name`", "`trace_text`", "`exit_code` field"]) expect(delta).toContain(pair);
  });

  test("the module never touches the DOM or a browser API", () => {
    const dir = import.meta.dir;
    const files = [...new Bun.Glob("**/*.ts").scanSync(dir)].filter((file) => !file.endsWith(".test.ts"));
    expect(files.length).toBeGreaterThanOrEqual(18);
    for (const file of files) {
      const source = readFileSync(join(dir, file), "utf8");
      const code = source.replace(/md`[\s\S]*?`\s*,?\n/g, "").replace(/\/\*[\s\S]*?\*\//g, "");
      expect({ file, clean: !/\b(document|window|navigator|localStorage|HTMLElement|customElements)\b\s*[.[(]/.test(code) }).toEqual({ file, clean: true });
      expect({ file, clean: !/import\s+[^;]*\.css["']/.test(source) }).toEqual({ file, clean: true });
    }
  });
});

describe("article prose and tables", () => {
  /** Prose only: fenced code and code spans are TLA+, tool output and identifiers, which keep their own spelling. */
  const prose = (markdown: string): string => withoutFences(markdown).replace(/`[^`\n]*`/g, " ");

  test("every table header cell says what its column holds (axe: empty-table-header)", () => {
    for (const doc of DOCS_CATALOG) {
      const lines = doc.markdown.split("\n");
      lines.forEach((line, index) => {
        if (!/^\|?\s*:?-{3,}/.test(lines[index + 1] ?? "") || !line.includes("|")) return;
        const cells = line.replace(/^\|/, "").replace(/\|$/, "").split("|").map((cell) => cell.trim());
        expect({ path: doc.path, header: line, empty: cells.some((cell) => cell === "") }).toEqual({ path: doc.path, header: line, empty: false });
      });
    }
  });

  test("limits leaves the speed figures and their caveats to the benchmarks page: one sentence and the link", () => {
    const section = findDoc("explanation", "limits")?.sections.find((entry) => entry.heading === "Speed and agreement with TLC");
    if (section === undefined) throw new Error("limits has no speed section");
    const body = section.bodyMarkdown.trim();
    expect(body.split("\n").filter((line) => line.trim() !== "")).toHaveLength(1);
    expect(body).toContain("](/docs/explanation/benchmarks#");
    expect(findDoc("explanation", "limits")?.markdown).not.toContain("Arena");
  });

  test("por-and-symbolic's description is true of all four modes", () => {
    const description = findDoc("explanation", "por-and-symbolic")?.description ?? "";
    for (const flag of ["--por", "--auto-symmetry", "--symbolic", "--prove"]) expect(description).toContain(`\`${flag}\``);
    // --symbolic can end "bounded-safe up to k" and --prove can answer unknown: not every mode keeps every bug.
    expect(description).not.toContain("without missing a bug");
  });

  test("embed-sdk names the archives that hold libtiger_tla as src/facts.ts does", () => {
    const note = fmt.channel("native-sdk").note;
    if (note === undefined) throw new Error("the native-sdk channel has no note");
    expect(note).toContain("Windows");
    const markdown = findDoc("guides", "embed-sdk")?.markdown ?? "";
    expect(markdown).toContain(note);
    expect(markdown).not.toContain("The macOS and Linux release archives");
  });

  test("docs prose spells US English (code, TLA+ and tool output keep theirs)", () => {
    const uk = /\b(colour|behaviour|honour|favour|neighbour|recognis|organis|normalis|canonicalis|memois|serialis|initialis|summaris|analys(?:e|ed|es|ing)\b|centre|licence|modell|labell|catalogue|whilst|amongst|artefact)\w*/gi;
    for (const doc of DOCS_CATALOG) {
      const text = [doc.title, doc.description, doc.directAnswer, prose(doc.markdown)].join("\n");
      expect({ path: doc.path, uk: text.match(uk) ?? [] }).toEqual({ path: doc.path, uk: [] });
    }
  });
});
