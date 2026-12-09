/**
 * Edge SEO/AEO metadata, crawler-readable HTML, robots.txt and sitemap.xml.
 * Owned by P-06. Exports (contracts.ts §10): resolveRouteMeta, injectEdgeMeta,
 * renderRobotsTxt, renderSitemapXml (+ escapeHtml / safeJsonForScript).
 *
 * - Canonical paths are `sitePathFor(route)`: after boot the Foldkit router
 *   re-applies `<link rel="canonical">` as `<canonical origin> + sitePathFor(route)`.
 * - Titles come only from SITE_TITLES / fallbackTitleForRoute (contracts.ts
 *   §11), keyed on the same data the pages use, so a cold load and a client
 *   navigation show the same `<title>`.
 * - LEARN_CHAPTERS and DOCS_CATALOG are read per request (other tickets fill
 *   them in parallel); a chapter slug from the closed LEARN_CHAPTER_SLUGS set
 *   without data still renders with route-derived copy, an unknown doc is 404.
 * - `semanticFallbackHtml` is real content (AR-READ-01): nav, a `<main>` with an
 *   `<article>`, headings, summaries, code and links, so curl, crawlers and AI
 *   fetchers without JS read the page. Every interpolated value is escaped.
 */
import {
  DOC_QUADRANTS,
  GITHUB_REPO_URL,
  LEARN_CHAPTER_SLUGS,
  SHELL_MARKERS,
  SITE_TITLES,
  SITE_VERSION,
  fallbackTitleForRoute,
  markdownPathFor,
  sitePathFor,
  type DocEntry,
  type DocQuadrant,
  type InjectEdgeMeta,
  type LearnChapterDef,
  type RenderRobotsTxt,
  type RenderSitemapXml,
  type ResolveRouteMeta,
  type RouteMeta,
  type ShareRecord,
  type SiteRoute,
} from "../contracts.ts";
import { BENCHMARK, CLI_SUBCOMMANDS, INSTALLERS, SITE_DESCRIPTION, TAGLINE } from "../content/agent/facts.ts";
import { loadPresetCatalog, type PresetCatalog } from "../content/agent/presets.ts";
import { DOCS_CATALOG } from "../content/docs/index.ts";
import { LEARN_CHAPTERS } from "../pages/learn/chapters/index.ts";
import { getShareRecord } from "./share.ts";

// ----------------------------------------------------------------------------
// Escaping (DESIGN_SPEC §1.4 security rules 1 + 2)
// ----------------------------------------------------------------------------

const HTML_ESCAPES: Readonly<Record<string, string>> = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

export const escapeHtml = (value: string): string => value.replace(/[&<>"']/g, (char) => HTML_ESCAPES[char] ?? char);

/** JSON safe to inline in <script> (DESIGN_SPEC §1.4 security rule 2). */
export const safeJsonForScript = (value: unknown): string =>
  JSON.stringify(value)
    .replace(/</g, "\\u003c")
    .replace(/>/g, "\\u003e")
    .replace(/&/g, "\\u0026")
    .replace(/\u2028/g, "\\u2028")
    .replace(/\u2029/g, "\\u2029");

// ----------------------------------------------------------------------------
// Minimal, escape-first Markdown -> HTML (for doc bodies in the fallback)
// ----------------------------------------------------------------------------

/**
 * Allows http(s), protocol-relative, root-relative, fragment, mailto and relative links.
 * Any C0 control or DEL rejects the link outright: URL parsers strip tabs and
 * newlines, so `java\tscript:` would otherwise slip past the scheme check.
 */
export const safeHref = (raw: string): string | null => {
  if (/[\u0000-\u001f\u007f]/.test(raw)) return null;
  const href = raw.trim();
  if (href === "") return null;
  if (/^(https?:)?\/\//i.test(href) || href.startsWith("/") || href.startsWith("#") || /^mailto:/i.test(href)) return href;
  if (/^[a-z][a-z0-9+.-]*:/i.test(href)) return null;
  return href;
};

/** Private-use sentinels for code-span placeholders (stripped from input first). */
const CODE_OPEN = "\uE000";
const CODE_CLOSE = "\uE001";

/**
 * Inline Markdown: `code`, **strong**, *em*, [text](href). Input is raw text; output is safe HTML.
 * Code spans become opaque placeholders before emphasis and links run, so
 * `**bold with `code` inside**` and `[`code` label](/x)` both render.
 */
export const renderInline = (text: string): string => {
  const spans: Array<string> = [];
  const withPlaceholders = text.replace(/[\uE000\uE001]/g, "").replace(/`([^`]+)`/g, (_match, code: string) => {
    spans.push(`<code>${escapeHtml(code)}</code>`);
    return `${CODE_OPEN}${spans.length - 1}${CODE_CLOSE}`;
  });
  return escapeHtml(withPlaceholders)
    .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (match, label: string, url: string) => {
      // A code span inside the URL is not a URL: leave the text as written.
      if (url.includes(CODE_OPEN)) return match;
      const href = safeHref(url);
      return href === null ? label : `<a href="${href}">${label}</a>`;
    })
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*\w])\*([^*\s][^*]*?)\*(?!\*)/g, "$1<em>$2</em>")
    .replace(new RegExp(`${CODE_OPEN}(\\d+)${CODE_CLOSE}`, "g"), (_match, index: string) => spans[Number(index)] ?? "");
};

/**
 * GFM table row -> cells. Splits only on unescaped `|` (so `\|` inside a code
 * span stays in the cell) and turns `\|` back into `|`.
 */
export const tableCells = (row: string): ReadonlyArray<string> => {
  const text = row.trim();
  const cells: Array<string> = [];
  let current = "";
  let i = text.startsWith("|") ? 1 : 0;
  let closed = false;
  for (; i < text.length; i += 1) {
    const char = text[i] ?? "";
    if (char === "\\" && text[i + 1] === "|") {
      current += "|";
      i += 1;
      closed = false;
    } else if (char === "|") {
      cells.push(current.trim());
      current = "";
      closed = true;
    } else {
      current += char;
      if (char.trim() !== "") closed = false;
    }
  }
  if (!closed || current.trim() !== "") cells.push(current.trim());
  return cells;
};

const BLOCK_START = /^(```|#{1,6}\s|>\s?|\s*[-*+]\s+|\s*\d+[.)]\s+|\|)/;

/** Block Markdown: headings (shifted by `headingOffset`), fences, lists, tables, quotes, paragraphs. */
export const renderMarkdownHtml = (markdown: string, headingOffset = 0): string => {
  const lines = markdown.replace(/\r\n?/g, "\n").split("\n");
  const out: Array<string> = [];
  let i = 0;
  const at = (index: number): string => lines[index] ?? "";
  while (i < lines.length) {
    const line = at(i);
    if (line.trim() === "") {
      i += 1;
      continue;
    }
    const fence = /^```\s*([A-Za-z0-9_+-]*)/.exec(line);
    if (fence !== null) {
      const body: Array<string> = [];
      i += 1;
      while (i < lines.length && !at(i).startsWith("```")) {
        body.push(at(i));
        i += 1;
      }
      i += 1;
      const language = fence[1] ?? "";
      out.push(`<pre><code${language === "" ? "" : ` class="language-${escapeHtml(language)}"`}>${escapeHtml(body.join("\n"))}</code></pre>`);
      continue;
    }
    const heading = /^(#{1,6})\s+(.*)$/.exec(line);
    if (heading !== null) {
      const level = Math.min((heading[1] ?? "#").length + headingOffset, 6);
      out.push(`<h${level}>${renderInline((heading[2] ?? "").replace(/\s+#+\s*$/, ""))}</h${level}>`);
      i += 1;
      continue;
    }
    if (line.startsWith("|") && /^\|?\s*:?-{3,}/.test(at(i + 1))) {
      const head = tableCells(line);
      i += 2;
      const rows: Array<ReadonlyArray<string>> = [];
      while (i < lines.length && at(i).startsWith("|")) {
        rows.push(tableCells(at(i)));
        i += 1;
      }
      out.push(
        `<table><thead><tr>${head.map((cell) => `<th>${renderInline(cell)}</th>`).join("")}</tr></thead><tbody>${rows
          .map((row) => `<tr>${row.map((cell) => `<td>${renderInline(cell)}</td>`).join("")}</tr>`)
          .join("")}</tbody></table>`,
      );
      continue;
    }
    if (/^>\s?/.test(line)) {
      const body: Array<string> = [];
      while (i < lines.length && /^>\s?/.test(at(i))) {
        body.push(at(i).replace(/^>\s?/, ""));
        i += 1;
      }
      out.push(`<blockquote><p>${renderInline(body.join(" "))}</p></blockquote>`);
      continue;
    }
    const listKind = /^\s*[-*+]\s+/.test(line) ? "ul" : /^\s*\d+[.)]\s+/.test(line) ? "ol" : null;
    if (listKind !== null) {
      const marker = listKind === "ul" ? /^\s*[-*+]\s+/ : /^\s*\d+[.)]\s+/;
      const items: Array<string> = [];
      while (i < lines.length && at(i).trim() !== "") {
        if (marker.test(at(i))) items.push(at(i).replace(marker, ""));
        else if (items.length > 0) items[items.length - 1] = `${items[items.length - 1] ?? ""} ${at(i).trim()}`;
        else break;
        i += 1;
      }
      out.push(`<${listKind}>${items.map((item) => `<li>${renderInline(item)}</li>`).join("")}</${listKind}>`);
      continue;
    }
    const paragraph: Array<string> = [];
    while (i < lines.length && at(i).trim() !== "" && (paragraph.length === 0 || !BLOCK_START.test(at(i)))) {
      paragraph.push(at(i).trim());
      i += 1;
    }
    out.push(`<p>${renderInline(paragraph.join(" "))}</p>`);
  }
  return out.join("\n");
};

// ----------------------------------------------------------------------------
// Shared copy helpers
// ----------------------------------------------------------------------------

/** Meta descriptions: one line, cut at a word boundary near 160 chars. */
const metaDescription = (text: string, max = 160): string => {
  const flat = text.replace(/\s+/g, " ").trim();
  if (flat.length <= max) return flat;
  const cut = flat.slice(0, max - 1);
  const space = cut.lastIndexOf(" ");
  return `${(space > max * 0.6 ? cut.slice(0, space) : cut).replace(/[\s,;:.-]+$/, "")}…`;
};

const QUADRANT_LABEL: Readonly<Record<DocQuadrant, string>> = {
  tutorials: "Tutorials",
  guides: "How-to guides",
  reference: "Reference",
  explanation: "Explanation",
};

const QUADRANT_BLURB: Readonly<Record<DocQuadrant, string>> = {
  tutorials: "Learning by doing: one guided path from install to your first counterexample.",
  guides: "Task recipes for people who know what they want: CI, traces, big state spaces, editors.",
  reference: "Exact facts: every CLI flag, exit code, .cfg directive and JSON field.",
  explanation: "Why it works: state spaces, stuttering, fairness, symmetry and the JIT.",
};

const humanizeSlug = (slug: string): string => {
  const text = slug.replace(/^\d+-/, "").split("-").filter((word) => word !== "").join(" ");
  return text.charAt(0).toUpperCase() + text.slice(1);
};

const findChapter = (slug: string): LearnChapterDef | undefined => LEARN_CHAPTERS.find((chapter) => chapter.slug === slug);

const findDoc = (quadrant: DocQuadrant, slug: string): DocEntry | undefined =>
  DOCS_CATALOG.find((doc) => doc.quadrant === quadrant && doc.slug === slug);

const docsInOrder = (quadrant: DocQuadrant): ReadonlyArray<DocEntry> =>
  DOCS_CATALOG.filter((doc) => doc.quadrant === quadrant).slice().sort((a, b) => a.order - b.order || a.title.localeCompare(b.title));

const chapterLabel = (slug: string): string => {
  const chapter = findChapter(slug);
  const number = Number.parseInt(slug, 10);
  return chapter === undefined ? `Chapter ${number}: ${humanizeSlug(slug)}` : `Chapter ${chapter.index}: ${chapter.title}`;
};

const moduleNameOf = (source: string): string | null => /-{4,}\s*MODULE\s+([A-Za-z0-9_]+)/.exec(source)?.[1] ?? null;

// ----------------------------------------------------------------------------
// Semantic fallback HTML (inside <div id="root">, replaced when the app boots)
// ----------------------------------------------------------------------------

const link = (href: string, text: string): string => `<a href="${escapeHtml(href)}">${escapeHtml(text)}</a>`;

const NAV_HTML = `<header><nav aria-label="Primary"><ul>${[
  link("/", "tiger-tla"),
  link("/learn", "Learn"),
  link("/docs", "Docs"),
  link("/playground", "Playground"),
  link("/skill.md", "skill.md"),
  link("/llms.txt", "llms.txt"),
  link(GITHUB_REPO_URL, "GitHub"),
]
  .map((item) => `<li>${item}</li>`)
  .join("")}</ul></nav></header>`;

const FOOTER_HTML = `<footer><p>tiger-tla v${escapeHtml(SITE_VERSION)} · MIT · ${link(GITHUB_REPO_URL, "Source on GitHub")} · ${link("/llms.txt", "llms.txt")} · ${link("/llms-full.txt", "llms-full.txt")} · ${link("/sitemap.xml", "Sitemap")}</p></footer>`;

/** The full fallback document: nav, `<main><article>`, footer. `body` is trusted HTML built here. */
const fallbackPage = (body: string): string =>
  `<div class="edge-fallback">${NAV_HTML}<main><article>${body}</article></main>${FOOTER_HTML}</div>`;

const section = (heading: string, html: string): string => `<section><h2>${escapeHtml(heading)}</h2>${html}</section>`;

const listHtml = (items: ReadonlyArray<string>, ordered = false): string =>
  `<${ordered ? "ol" : "ul"}>${items.map((item) => `<li>${item}</li>`).join("")}</${ordered ? "ol" : "ul"}>`;

const codeBlock = (code: string, language?: string): string =>
  `<pre><code${language === undefined ? "" : ` class="language-${escapeHtml(language)}"`}>${escapeHtml(code)}</code></pre>`;

const chapterListHtml = (): string =>
  listHtml(
    LEARN_CHAPTER_SLUGS.map((slug) => {
      const chapter = findChapter(slug);
      const meta = chapter === undefined ? "" : ` — ${escapeHtml(chapter.subtitle)} (~${chapter.estimatedMinutes} min)`;
      return `${link(`/learn/${slug}`, chapterLabel(slug))}${meta}`;
    }),
    true,
  );

const docsListHtml = (headingTag: "h2" | "h3"): string =>
  DOC_QUADRANTS.map((quadrant) => {
    const docs = docsInOrder(quadrant);
    if (docs.length === 0) return "";
    return `<section><${headingTag}>${escapeHtml(QUADRANT_LABEL[quadrant])}</${headingTag}><p>${escapeHtml(QUADRANT_BLURB[quadrant])}</p>${listHtml(
      docs.map((doc) => `${link(doc.path, doc.title)} — ${escapeHtml(doc.description)}`),
    )}</section>`;
  }).join("");

const benchmarkHtml = (): string =>
  `<p>Geomean speedup vs Java TLC: <strong>${escapeHtml(BENCHMARK.geomeanVsTlc)}</strong>. Quick suite: ${escapeHtml(BENCHMARK.quickSuite)}. Host: ${escapeHtml(BENCHMARK.host)}.</p>` +
  `<table><caption>tlaplus/Examples suite, 12 models</caption><thead><tr><th>Checker</th><th>Total time</th><th>Peak RAM</th></tr></thead><tbody>${BENCHMARK.suite2Rows
    .map((row) => `<tr><td>${escapeHtml(row.tool)}</td><td>${escapeHtml(row.time)}</td><td>${escapeHtml(row.ram)}</td></tr>`)
    .join("")}</tbody></table>`;

const AGENT_SECTION = section(
  "For AI agents",
  listHtml([
    `${link("/skill.md", "/skill.md")} — cold-start skill: install, flags, -json contract, exit codes, the check loop`,
    `${link("/llms.txt", "/llms.txt")} — index of every page as Markdown`,
    `${link("/llms-full.txt", "/llms-full.txt")} — the whole site in one file`,
    `Every page answers <code>Accept: text/markdown</code> and has a <code>.md</code> mirror (for example ${link("/index.md", "/index.md")}).`,
  ]),
);

const homeHtml = (): string =>
  fallbackPage(
    `<h1>Find the interleaving before production does.</h1><p>${escapeHtml(TAGLINE)} It checks the same specs and .cfg files as Java TLC, needs no JVM, and also runs in your browser as WebAssembly.</p>` +
      section(
        "Install",
        listHtml(INSTALLERS.map((installer) => `${escapeHtml(installer.label)}: <code>${escapeHtml(installer.command)}</code>`)),
      ) +
      section("Commands", listHtml(CLI_SUBCOMMANDS.map((command) => `<code>${escapeHtml(command.usage)}</code> — ${escapeHtml(command.summary)}`))) +
      section("Benchmarks", benchmarkHtml()) +
      section("Learn TLA+", `<p>Eight interactive chapters, checked live in the browser.</p>${chapterListHtml()}`) +
      section("Documentation", docsListHtml("h3") || `<p>${link("/docs", "Browse the docs")}</p>`) +
      section("Playground", `<p>${link("/playground", "Open the playground")} to write TLA+, run the checker as WebAssembly and step through counterexamples on the state graph.</p>`) +
      AGENT_SECTION,
  );

const learnIndexHtml = (): string =>
  fallbackPage(
    `<h1>Learn TLA+ interactively</h1><p>Eight short chapters take you from states and transitions to liveness and real protocols. Every chapter has a physical toy, a prediction checkpoint and a spec you break and fix, checked live in your browser by the real tiger-tla model checker.</p>` +
      section("Chapters", chapterListHtml()) +
      AGENT_SECTION,
  );

const chapterHtml = (slug: string): string => {
  const chapter = findChapter(slug);
  const index = LEARN_CHAPTER_SLUGS.indexOf(slug as (typeof LEARN_CHAPTER_SLUGS)[number]);
  const previous = index > 0 ? LEARN_CHAPTER_SLUGS[index - 1] : undefined;
  const next = index >= 0 && index < LEARN_CHAPTER_SLUGS.length - 1 ? LEARN_CHAPTER_SLUGS[index + 1] : undefined;
  const pager = `<nav aria-label="Chapters">${listHtml([
    ...(previous === undefined ? [] : [`Previous: ${link(`/learn/${previous}`, chapterLabel(previous))}`]),
    link("/learn", "All chapters"),
    ...(next === undefined ? [] : [`Next: ${link(`/learn/${next}`, chapterLabel(next))}`]),
  ])}</nav>`;
  if (chapter === undefined) {
    return fallbackPage(`<h1>${escapeHtml(chapterLabel(slug))}</h1><p>An interactive TLA+ chapter, checked live in your browser.</p>${pager}`);
  }
  const tla = chapter.starterSpec.lines.map((line) => line.tla).join("\n");
  const english = chapter.starterSpec.lines.filter((line) => line.en.trim() !== "").map((line) => `<code>${escapeHtml(String(line.line))}</code> ${escapeHtml(line.en)}`);
  const narrative = chapter.narrativeSections
    .map(
      (part) =>
        `<section><h2>${escapeHtml(part.heading)}</h2>${part.paragraphs.map((paragraph) => `<p>${renderInline(paragraph)}</p>`).join("")}${
          part.callout === undefined ? "" : `<aside><p><strong>${escapeHtml(part.callout.kind)}:</strong> ${renderInline(part.callout.text)}</p></aside>`
        }</section>`,
    )
    .join("");
  return fallbackPage(
    `<p>Chapter ${chapter.index} of ${LEARN_CHAPTER_SLUGS.length} · ~${chapter.estimatedMinutes} min</p><h1>${escapeHtml(chapter.title)}</h1><p><strong>${escapeHtml(chapter.subtitle)}</strong></p><p>${renderInline(chapter.directAnswerLead)}</p>` +
      (chapter.conceptsIntroduced.length === 0 ? "" : `<p>Concepts: ${chapter.conceptsIntroduced.map(escapeHtml).join(", ")}.</p>`) +
      narrative +
      section("Predict", `<p>${renderInline(chapter.prediction.prompt)}</p>${listHtml(chapter.prediction.options.map((option) => escapeHtml(option.label)))}`) +
      section(`The spec: ${chapter.starterSpec.title}`, `<p>${renderInline(chapter.starterSpec.summary)}</p>${codeBlock(tla, "tla")}${english.length === 0 ? "" : `<h3>In plain English, line by line</h3>${listHtml(english)}`}`) +
      section("Your challenge", `<p>${renderInline(chapter.challenge.goal)}</p><p>Hint: ${renderInline(chapter.challenge.hint)}</p>`) +
      section("Run it locally", codeBlock(chapter.cliBridgeCommand, "sh")) +
      pager,
  );
};

const docsIndexHtml = (): string =>
  fallbackPage(
    `<h1>tiger-tla documentation</h1><p>Four kinds of docs (Diátaxis): tutorials to learn, how-to guides for tasks, reference for exact facts, and explanation for the why. Every page is also available as Markdown.</p>` +
      docsListHtml("h2") +
      AGENT_SECTION,
  );

const docHtml = (doc: DocEntry): string => {
  const related = (doc.relatedPaths ?? []).filter((path) => path.startsWith("/"));
  return fallbackPage(
    `<p>${link("/docs", "Docs")} › ${escapeHtml(QUADRANT_LABEL[doc.quadrant])}</p><h1>${escapeHtml(doc.title)}</h1><p><strong>${renderInline(doc.directAnswer)}</strong></p>` +
      doc.sections.map((part) => `<section id="${escapeHtml(part.id)}"><h2>${escapeHtml(part.heading)}</h2>${renderMarkdownHtml(part.bodyMarkdown, 2)}</section>`).join("") +
      (related.length === 0 ? "" : section("Related", listHtml(related.map((path) => link(path, path))))) +
      `<p>${link(`${doc.path}.md`, "Read this page as Markdown")}</p>`,
  );
};

const playgroundHtml = (catalog: PresetCatalog, presetId: string | undefined): string => {
  const selected = presetId === undefined ? undefined : catalog.presets.find((preset) => preset.id === presetId);
  const groups = catalog.groups
    .map((group) => {
      const presets = catalog.presets.filter((preset) => preset.group === group.id);
      if (presets.length === 0) return "";
      return `<section><h3>${escapeHtml(group.label)}</h3>${listHtml(
        presets.map((preset) => `${link(`/playground?preset=${encodeURIComponent(preset.id)}`, preset.name)} — ${escapeHtml(preset.note)}`),
      )}</section>`;
    })
    .join("");
  return fallbackPage(
    `<h1>${escapeHtml(selected === undefined ? "TLA+ playground" : `${selected.name} — TLA+ playground`)}</h1>` +
      (selected === undefined ? "" : `<p>${escapeHtml(selected.note)}</p>`) +
      `<p>Write a TLA+ spec and its .cfg, run the real tiger-tla checker compiled to WebAssembly, and step through the counterexample on the state graph. Nothing leaves your browser until you share.</p>` +
      section(
        "How it works",
        listHtml(
          [
            "Pick a preset or paste your own spec and .cfg.",
            "Run the check (Ctrl/Cmd+Enter): the verdict, state counts and any violated invariant or property appear at once.",
            "Step through the counterexample on the state graph and timeline; edits re-check live with LSP diagnostics.",
            "Share a permanent link (/p/&lt;id&gt;) with a preview card.",
          ],
          true,
        ),
      ) +
      section(`All ${catalog.presets.length} presets`, groups) +
      `<p>${link("/playground.md", "Read this page as Markdown")}</p>`,
  );
};

const shareHtml = (record: ShareRecord): string => {
  const moduleName = moduleNameOf(record.spec);
  const flags = [`deadlock check ${record.flags.deadlock ? "on" : "off"}`, ...(record.flags.symbolic ? ["symbolic"] : []), ...(record.flags.symmetry ? ["auto-symmetry"] : [])];
  return fallbackPage(
    `<p>Shared spec · ${escapeHtml(record.createdAt.slice(0, 10))}</p><h1>${escapeHtml(record.title)}</h1>` +
      `<p>A TLA+ spec${moduleName === null ? "" : ` (MODULE ${escapeHtml(moduleName)})`} shared from the tiger-tla playground. Open this page with JavaScript enabled to model-check it in your browser. Flags: ${escapeHtml(flags.join(", "))}.</p>` +
      section("Spec", codeBlock(record.spec, "tla")) +
      (record.cfg.trim() === "" ? "" : section("Config", codeBlock(record.cfg, "cfg"))) +
      `<p>${link("/playground", "Open an empty playground")}</p>`,
  );
};

const notFoundHtml = (path: string): string =>
  fallbackPage(
    `<h1>Page not found</h1><p>Nothing lives at <code>${escapeHtml(path)}</code>.</p>` +
      section("Try instead", listHtml([link("/", "Home"), link("/learn", "Learn TLA+"), link("/docs", "Documentation"), link("/playground", "Playground"), link("/llms.txt", "Every page (llms.txt)")])),
  );

// ----------------------------------------------------------------------------
// JSON-LD
// ----------------------------------------------------------------------------

const SCHEMA = "https://schema.org";

const publisher = (origin: string) => ({ "@type": "Organization", name: "tiger-tla", url: `${origin}/` });

const softwareApplication = (origin: string) => ({
  "@context": SCHEMA,
  "@type": "SoftwareApplication",
  name: "tiger-tla",
  url: `${origin}/`,
  description: SITE_DESCRIPTION,
  applicationCategory: "DeveloperApplication",
  operatingSystem: "macOS, Linux, Windows",
  softwareVersion: SITE_VERSION,
  license: "https://opensource.org/licenses/MIT",
  downloadUrl: `${GITHUB_REPO_URL}/releases`,
  installUrl: `${origin}/docs`,
  sameAs: [GITHUB_REPO_URL],
  isAccessibleForFree: true,
  offers: { "@type": "Offer", price: "0", priceCurrency: "USD" },
  featureList: ["TLA+ model checking", "PlusCal translation", "LSP 3.17 language server", "Trace validation", "Symbolic k-induction", "WebAssembly playground"],
});

const course = (origin: string) => ({
  "@context": SCHEMA,
  "@type": "Course",
  name: "Learn TLA+ interactively",
  description: "Eight interactive chapters from states to liveness, checked live in your browser by the tiger-tla model checker.",
  url: `${origin}/learn`,
  provider: publisher(origin),
  isAccessibleForFree: true,
  inLanguage: "en",
  educationalLevel: "Beginner",
  teaches: "TLA+ specification and model checking",
  hasPart: LEARN_CHAPTER_SLUGS.map((slug, index) => ({
    "@type": "LearningResource",
    position: index + 1,
    name: chapterLabel(slug),
    url: `${origin}/learn/${slug}`,
  })),
});

const webApplication = (origin: string, name: string, path: string, extra: Readonly<Record<string, unknown>> = {}) => ({
  "@context": SCHEMA,
  "@type": "WebApplication",
  name,
  url: `${origin}${path}`,
  applicationCategory: "DeveloperApplication",
  operatingSystem: "Any (web browser)",
  browserRequirements: "Requires JavaScript and WebAssembly",
  isAccessibleForFree: true,
  offers: { "@type": "Offer", price: "0", priceCurrency: "USD" },
  publisher: publisher(origin),
  ...extra,
});

// ----------------------------------------------------------------------------
// resolveRouteMeta
// ----------------------------------------------------------------------------

const notFoundMeta = (origin: string, path: string): RouteMeta => ({
  status: 404,
  canonicalPath: path,
  title: SITE_TITLES.notFound,
  description: `Nothing lives at ${path} on tiger-tla.`,
  ogType: "website",
  ogImagePath: "/og/page/home.png",
  jsonLd: { "@context": SCHEMA, "@type": "WebPage", name: "Page not found", url: `${origin}${path}` },
  semanticFallbackHtml: notFoundHtml(path),
});

const breadcrumbList = (origin: string, items: ReadonlyArray<readonly [name: string, path: string]>) => ({
  "@context": SCHEMA,
  "@type": "BreadcrumbList",
  itemListElement: items.map(([name, path], index) => ({
    "@type": "ListItem",
    position: index + 1,
    name,
    item: `${origin}${path}`,
  })),
});

type PageFields = Pick<RouteMeta, "title" | "description" | "ogImagePath" | "jsonLd" | "semanticFallbackHtml"> &
  Partial<Pick<RouteMeta, "ogType" | "initialShare" | "canonicalPath" | "breadcrumbJsonLd">>;

const pageMeta = (route: SiteRoute, fields: PageFields): RouteMeta => {
  const markdownPath = markdownPathFor(route);
  return {
    status: 200,
    canonicalPath: sitePathFor(route),
    ogType: "website",
    ...fields,
    description: metaDescription(fields.description),
    ...(markdownPath === null ? {} : { markdownAlternatePath: markdownPath }),
  };
};

export const resolveRouteMeta: ResolveRouteMeta = async (edge, route) => {
  const { origin } = edge;
  switch (route._tag) {
    case "Home":
      return pageMeta(route, {
        title: SITE_TITLES.home,
        description: SITE_DESCRIPTION,
        ogImagePath: "/og/page/home.png",
        jsonLd: softwareApplication(origin),
        semanticFallbackHtml: homeHtml(),
      });
    case "LearnIndex":
      return pageMeta(route, {
        title: SITE_TITLES.learnIndex,
        description: "Learn TLA+ in eight interactive chapters, from states and invariants to deadlock, liveness and real protocols, each checked live in your browser by the tiger-tla model checker.",
        ogImagePath: "/og/page/learn.png",
        jsonLd: course(origin),
        breadcrumbJsonLd: breadcrumbList(origin, [
          ["tiger-tla", "/"],
          ["Learn TLA+", "/learn"],
        ]),
        semanticFallbackHtml: learnIndexHtml(),
      });
    case "LearnChapter": {
      const chapter = findChapter(route.slug);
      const path = sitePathFor(route);
      return pageMeta(route, {
        title: chapter === undefined ? fallbackTitleForRoute(route) : SITE_TITLES.chapter(chapter.title),
        description:
          chapter === undefined
            ? `${chapterLabel(route.slug)} of the interactive Learn TLA+ course on tiger-tla, checked live in your browser.`
            : `${chapter.subtitle} ${chapter.directAnswerLead}`,
        ogType: "article",
        ogImagePath: `/og/page/learn-${route.slug}.png`,
        jsonLd: {
          "@context": SCHEMA,
          "@type": "LearningResource",
          name: chapterLabel(route.slug),
          url: `${origin}${path}`,
          learningResourceType: "Interactive tutorial",
          inLanguage: "en",
          isAccessibleForFree: true,
          ...(chapter === undefined
            ? {}
            : {
                description: chapter.subtitle,
                timeRequired: `PT${chapter.estimatedMinutes}M`,
                teaches: chapter.conceptsIntroduced,
                position: chapter.index,
              }),
          isPartOf: { "@type": "Course", name: "Learn TLA+ interactively", url: `${origin}/learn`, provider: publisher(origin) },
        },
        breadcrumbJsonLd: breadcrumbList(origin, [
          ["tiger-tla", "/"],
          ["Learn TLA+", "/learn"],
          [chapterLabel(route.slug), path],
        ]),
        semanticFallbackHtml: chapterHtml(route.slug),
      });
    }
    case "DocsIndex":
      return pageMeta(route, {
        title: SITE_TITLES.docsIndex,
        description: "tiger-tla documentation: tutorials, how-to guides, CLI reference with every flag and exit code, and explanation. Every page is also served as Markdown for agents.",
        ogImagePath: "/og/page/docs.png",
        jsonLd: {
          "@context": SCHEMA,
          "@type": "CollectionPage",
          name: "tiger-tla documentation",
          url: `${origin}/docs`,
          publisher: publisher(origin),
          hasPart: DOCS_CATALOG.map((doc) => ({ "@type": "TechArticle", headline: doc.title, url: `${origin}${doc.path}` })),
        },
        breadcrumbJsonLd: breadcrumbList(origin, [
          ["tiger-tla", "/"],
          ["Docs", "/docs"],
        ]),
        semanticFallbackHtml: docsIndexHtml(),
      });
    case "DocsArticle": {
      const doc = findDoc(route.quadrant, route.slug);
      if (doc === undefined) return notFoundMeta(origin, sitePathFor(route));
      return pageMeta(route, {
        title: SITE_TITLES.doc(doc.title),
        description: doc.description,
        ogType: "article",
        ogImagePath: `/og/page/docs-${doc.quadrant}-${doc.slug}.png`,
        jsonLd: {
          "@context": SCHEMA,
          "@type": "TechArticle",
          headline: doc.title,
          description: doc.description,
          abstract: doc.directAnswer,
          keywords: doc.keywords.join(", "),
          url: `${origin}${doc.path}`,
          inLanguage: "en",
          articleSection: QUADRANT_LABEL[doc.quadrant],
          proficiencyLevel: doc.quadrant === "tutorials" ? "Beginner" : "Expert",
          about: { "@type": "SoftwareApplication", name: "tiger-tla", softwareVersion: SITE_VERSION },
          publisher: publisher(origin),
          isPartOf: { "@type": "CollectionPage", name: "tiger-tla documentation", url: `${origin}/docs` },
        },
        breadcrumbJsonLd: breadcrumbList(origin, [
          ["tiger-tla", "/"],
          ["Docs", "/docs"],
          [doc.title, doc.path],
        ]),
        semanticFallbackHtml: docHtml(doc),
      });
    }
    case "Playground": {
      const catalog = await loadPresetCatalog(edge.env, edge.request.url);
      const preset = route.presetId === undefined ? undefined : catalog.presets.find((entry) => entry.id === route.presetId);
      // An unknown ?preset= is never reflected into the title or canonical: it is the plain playground.
      const canonicalPath = preset === undefined ? "/playground" : sitePathFor(route);
      return pageMeta(route, {
        title: preset === undefined ? SITE_TITLES.playground : SITE_TITLES.preset(preset.name),
        canonicalPath,
        description:
          preset === undefined
            ? `Write TLA+ and model-check it in your browser: the real tiger-tla checker as WebAssembly, ${catalog.presets.length} presets, a live state graph and LSP diagnostics.`
            : `${preset.name}: ${preset.note}`,
        ogImagePath: "/og/page/playground.png",
        jsonLd: webApplication(origin, "tiger-tla playground", canonicalPath, {
          description: `Model-check TLA+ specs in the browser with ${catalog.presets.length} presets.`,
        }),
        breadcrumbJsonLd: breadcrumbList(origin, [
          ["tiger-tla", "/"],
          ["Playground", "/playground"],
        ]),
        semanticFallbackHtml: playgroundHtml(catalog, preset?.id),
      });
    }
    case "SharedPlayground": {
      const record = await getShareRecord(edge.env, route.id);
      if (record === null) return notFoundMeta(origin, sitePathFor(route));
      const moduleName = moduleNameOf(record.spec);
      return pageMeta(route, {
        title: SITE_TITLES.share(record.title),
        description: `"${record.title}": a TLA+ spec${moduleName === null ? "" : ` (MODULE ${moduleName})`} shared from the tiger-tla playground. Open it to model-check it in your browser.`,
        ogImagePath: `/og/p/${route.id}.png`,
        jsonLd: webApplication(origin, "tiger-tla playground", sitePathFor(route), {
          about: {
            "@type": "SoftwareSourceCode",
            name: record.title,
            programmingLanguage: "TLA+",
            dateCreated: record.createdAt,
            url: `${origin}${sitePathFor(route)}`,
          },
        }),
        semanticFallbackHtml: shareHtml(record),
        initialShare: record,
      });
    }
    case "NotFound":
      return notFoundMeta(origin, route.path);
  }
};

// ----------------------------------------------------------------------------
// injectEdgeMeta
// ----------------------------------------------------------------------------

const requireMarker = (html: string, marker: string, from = 0): number => {
  const index = html.indexOf(marker, from);
  if (index === -1) throw new Error(`index.html is missing the ${marker} marker`);
  return index;
};

export const injectEdgeMeta: InjectEdgeMeta = (shellHtml, meta, origin) => {
  const url = (path: string): string => escapeHtml(`${origin}${path}`);
  const title = escapeHtml(meta.title);
  const description = escapeHtml(meta.description);
  const imageAlt = escapeHtml(`${meta.title} (preview card)`);
  const head = [
    `<title>${title}</title>`,
    `<meta name="description" content="${description}" />`,
    ...(meta.status === 404
      ? [`<meta name="robots" content="noindex" />`]
      : [`<link rel="canonical" href="${url(meta.canonicalPath)}" />`, `<meta property="og:url" content="${url(meta.canonicalPath)}" />`]),
    ...(meta.markdownAlternatePath === undefined
      ? []
      : [`<link rel="alternate" type="text/markdown" href="${url(meta.markdownAlternatePath)}" />`]),
    `<link rel="alternate" type="text/plain" title="llms.txt" href="${url("/llms.txt")}" />`,
    `<link rel="alternate" type="application/json" title="Agent Skills" href="${url("/.well-known/agent-skills/index.json")}" />`,
    `<meta property="og:type" content="${meta.ogType}" />`,
    `<meta property="og:site_name" content="tiger-tla" />`,
    `<meta property="og:locale" content="en_US" />`,
    `<meta property="og:title" content="${title}" />`,
    `<meta property="og:description" content="${description}" />`,
    `<meta property="og:image" content="${url(meta.ogImagePath)}" />`,
    `<meta property="og:image:type" content="image/png" />`,
    `<meta property="og:image:width" content="1200" />`,
    `<meta property="og:image:height" content="630" />`,
    `<meta property="og:image:alt" content="${imageAlt}" />`,
    `<meta name="twitter:card" content="summary_large_image" />`,
    `<meta name="twitter:title" content="${title}" />`,
    `<meta name="twitter:description" content="${description}" />`,
    `<meta name="twitter:image" content="${url(meta.ogImagePath)}" />`,
    `<meta name="twitter:image:alt" content="${imageAlt}" />`,
    `<script type="application/ld+json">${safeJsonForScript(meta.jsonLd)}</script>`,
    ...(meta.breadcrumbJsonLd === undefined
      ? []
      : [`<script type="application/ld+json">${safeJsonForScript(meta.breadcrumbJsonLd)}</script>`]),
    ...(meta.initialShare === undefined
      ? []
      : [`<script type="application/json" id="tiger-initial-share">${safeJsonForScript(meta.initialShare)}</script>`]),
  ].join("\n    ");

  const headStart = requireMarker(shellHtml, SHELL_MARKERS.HEAD_START) + SHELL_MARKERS.HEAD_START.length;
  const headEnd = requireMarker(shellHtml, SHELL_MARKERS.HEAD_END, headStart);
  const withHead = `${shellHtml.slice(0, headStart)}\n    ${head}\n    ${shellHtml.slice(headEnd)}`;
  // Slice instead of String.replace so `$&`-style sequences in the fallback stay literal.
  const rootAt = requireMarker(withHead, SHELL_MARKERS.ROOT_FALLBACK);
  return `${withHead.slice(0, rootAt)}${meta.semanticFallbackHtml}${withHead.slice(rootAt + SHELL_MARKERS.ROOT_FALLBACK.length)}`;
};

// ----------------------------------------------------------------------------
// robots.txt + sitemap.xml
// ----------------------------------------------------------------------------

/** Permissive by design (AgentReady AR-FIND-01): agents and search APIs are welcome. */
export const renderRobotsTxt: RenderRobotsTxt = (origin) =>
  [
    "# tiger-tla: crawlers and AI agents welcome.",
    "# Agent entry points: /skill.md, /.well-known/agent-skills/index.json, /llms.txt, /llms-full.txt (every page also has a .md mirror).",
    "User-agent: *",
    "Allow: /",
    "Content-Signal: ai-train=yes, search=yes, ai-input=yes",
    "",
    `Sitemap: ${origin}/sitemap.xml`,
    "",
  ].join("\n");

const escapeXml = (value: string): string =>
  value.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&apos;");

/** Every indexable page plus the agent text files, in site order. */
export const sitemapPaths = (): ReadonlyArray<string> => [
  "/",
  "/learn",
  ...LEARN_CHAPTER_SLUGS.map((slug) => `/learn/${slug}`),
  "/docs",
  ...DOC_QUADRANTS.flatMap((quadrant) => docsInOrder(quadrant).map((doc) => doc.path)),
  "/playground",
  "/skill.md",
  "/llms.txt",
  "/llms-full.txt",
];

export const renderSitemapXml: RenderSitemapXml = (origin) => {
  const urls = sitemapPaths()
    .map((path) => `  <url><loc>${escapeXml(`${origin}${path}`)}</loc></url>`)
    .join("\n");
  return `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls}\n</urlset>\n`;
};
