/**
 * Markdown bodies for every negotiable route (DESIGN_SPEC §1.4), shared by the
 * `.md` mirrors / `Accept: text/markdown` responses (src/server/markdown.ts)
 * and /llms-full.txt. Composed from LEARN_CHAPTERS, DOCS_CATALOG, the preset
 * catalog and the verified fact ledger, so nothing here can drift from the
 * site. Plain data in, strings out: Worker-safe, no DOM.
 */
import { DOC_QUADRANTS, LEARN_CHAPTER_SLUGS, markdownPathFor, parseSitePath, type DocEntry, type DocQuadrant, type LearnChapterDef } from "../../contracts.ts";
import { DOCS_CATALOG } from "../docs/index.ts";
import { LEARN_CHAPTERS } from "../../pages/learn/chapters/index.ts";
import { BENCHMARK, CLI_SUBCOMMANDS, EXIT_STATUS, INSTALLERS, RELEASE, TAGLINE } from "./facts.ts";
import type { PresetCatalog } from "./presets.ts";

export const QUADRANT_TITLES: Readonly<Record<DocQuadrant, string>> = {
  tutorials: "Tutorials",
  guides: "How-to guides",
  reference: "Reference",
  explanation: "Explanation",
};

const QUADRANT_BLURBS: Readonly<Record<DocQuadrant, string>> = {
  tutorials: "Learning by doing: one guided path from install to your first counterexample.",
  guides: "Task recipes for people who know what they want: CI, traces, big state spaces, editors.",
  reference: "Exact facts: every CLI flag, exit code, .cfg directive and JSON field.",
  explanation: "Why it works: state spaces, stuttering, fairness, symmetry and the JIT.",
};

const humanizeSlug = (slug: string): string => {
  const text = slug.replace(/^\d+-/, "").split("-").filter((word) => word !== "").join(" ");
  return text.charAt(0).toUpperCase() + text.slice(1);
};

/** Markdown table cell: no newlines, escaped pipes. */
const cell = (value: string): string => value.replace(/\r?\n/g, " ").replace(/\|/g, "\\|");

const fence = (code: string, language = ""): string => {
  // Use a fence longer than any backtick run inside the code.
  const longest = Math.max(2, ...Array.from(code.matchAll(/`+/g), (match) => match[0].length));
  const marks = "`".repeat(longest + 1);
  return `${marks}${language}\n${code}\n${marks}`;
};

export const findChapter = (slug: string): LearnChapterDef | undefined => LEARN_CHAPTERS.find((chapter) => chapter.slug === slug);

export const chapterTitle = (slug: string): string => {
  const chapter = findChapter(slug);
  return chapter === undefined ? `Chapter ${Number.parseInt(slug, 10)}: ${humanizeSlug(slug)}` : `Chapter ${chapter.index}: ${chapter.title}`;
};

export const docsInOrder = (quadrant: DocQuadrant): ReadonlyArray<DocEntry> =>
  DOCS_CATALOG.filter((doc) => doc.quadrant === quadrant).slice().sort((a, b) => a.order - b.order || a.title.localeCompare(b.title));

export const AGENT_CALLOUT =
  "> For agents: every page is Markdown at its URL + `.md` (or send `Accept: text/markdown`). Index: /llms.txt · everything in one file: /llms-full.txt · cold-start skill: /skill.md";

// ----------------------------------------------------------------------------
// Page bodies (no H1 and no frontmatter: markdown.ts adds both)
// ----------------------------------------------------------------------------

const chapterList = (origin: string): string =>
  LEARN_CHAPTER_SLUGS.map((slug, index) => {
    const chapter = findChapter(slug);
    const detail = chapter === undefined ? "" : ` — ${chapter.subtitle} (~${chapter.estimatedMinutes} min)`;
    return `${index + 1}. [${chapterTitle(slug)}](${origin}/learn/${slug}.md)${detail}`;
  }).join("\n");

const docsByQuadrant = (origin: string, headingLevel: "##" | "###"): string =>
  DOC_QUADRANTS.map((quadrant) => {
    const docs = docsInOrder(quadrant);
    if (docs.length === 0) return "";
    return [
      `${headingLevel} ${QUADRANT_TITLES[quadrant]}`,
      "",
      QUADRANT_BLURBS[quadrant],
      "",
      ...docs.map((doc) => `- [${doc.title}](${origin}${doc.path}.md): ${doc.description}`),
      "",
    ].join("\n");
  })
    .filter((block) => block !== "")
    .join("\n");

export const homeMarkdown = (origin: string): string =>
  [
    `${TAGLINE} It checks the same \`.tla\` and \`.cfg\` files as Java TLC, needs no JVM, and also runs in the browser as WebAssembly.`,
    "",
    "## Install",
    "",
    ...INSTALLERS.map((installer) => `- ${installer.label}: \`${installer.command}\``),
    "",
    "## Commands",
    "",
    "| Command | What it does |",
    "|---|---|",
    ...CLI_SUBCOMMANDS.map((command) => `| \`${cell(command.usage)}\` | ${cell(command.summary)} |`),
    "",
    "## Exit codes",
    "",
    "| Exit | `-json` status | Meaning |",
    "|---:|---|---|",
    ...EXIT_STATUS.map((entry) => `| ${entry.code} | ${cell(entry.status)} | ${cell(entry.meaning)} |`),
    "",
    "## Benchmarks",
    "",
    `Geomean speedup vs Java TLC: **${BENCHMARK.geomeanVsTlc}**. Quick suite: ${BENCHMARK.quickSuite}. Host: ${BENCHMARK.host}.`,
    "",
    "| Checker | tlaplus/Examples, 12 models | Peak RAM |",
    "|---|---|---|",
    ...BENCHMARK.suite2Rows.map((row) => `| ${row.tool} | ${row.time} | ${row.ram} |`),
    "",
    "## Learn TLA+",
    "",
    chapterList(origin),
    "",
    "## Documentation",
    "",
    docsByQuadrant(origin, "###") || `See ${origin}/docs.md`,
    "",
    "## Playground",
    "",
    `Write TLA+ and model-check it in the browser: ${origin}/playground (guide and preset list: ${origin}/playground.md).`,
    "",
    "## Project",
    "",
    `- Release ${RELEASE.version}, ${RELEASE.license} license, built with Zig ${RELEASE.zig}`,
    `- Source: ${RELEASE.repo}`,
  ].join("\n");

export const learnIndexMarkdown = (origin: string): string =>
  [
    "Eight short chapters take you from states and transitions to liveness and real protocols. Each chapter has an interactive toy, a prediction checkpoint and a spec you break and then fix, checked live in the browser by the real tiger-tla model checker. The chapters below are the same lessons as Markdown.",
    "",
    "## Chapters",
    "",
    chapterList(origin),
  ].join("\n");

export const chapterMarkdown = (origin: string, slug: string): string => {
  const chapter = findChapter(slug);
  const position = LEARN_CHAPTER_SLUGS.indexOf(slug as (typeof LEARN_CHAPTER_SLUGS)[number]);
  const previous = position > 0 ? LEARN_CHAPTER_SLUGS[position - 1] : undefined;
  const next = position >= 0 && position < LEARN_CHAPTER_SLUGS.length - 1 ? LEARN_CHAPTER_SLUGS[position + 1] : undefined;
  const pager = [
    ...(previous === undefined ? [] : [`- Previous: [${chapterTitle(previous)}](${origin}/learn/${previous}.md)`]),
    ...(next === undefined ? [] : [`- Next: [${chapterTitle(next)}](${origin}/learn/${next}.md)`]),
    `- All chapters: ${origin}/learn.md`,
  ].join("\n");
  if (chapter === undefined) {
    return [`Chapter ${position + 1} of ${LEARN_CHAPTER_SLUGS.length}. The interactive version lives at ${origin}/learn/${slug}.`, "", pager].join("\n");
  }
  const tla = chapter.starterSpec.lines.map((line) => line.tla).join("\n");
  const fixed = chapter.fixedSpec.lines.map((line) => line.tla).join("\n");
  const english = chapter.starterSpec.lines.filter((line) => line.en.trim() !== "").map((line) => `| ${line.line} | \`${cell(line.tla.trim() || " ")}\` | ${cell(line.en)} |`);
  return [
    `*Chapter ${chapter.index} of ${LEARN_CHAPTER_SLUGS.length} · ~${chapter.estimatedMinutes} min · ${chapter.subtitle}*`,
    "",
    chapter.directAnswerLead,
    "",
    ...(chapter.conceptsIntroduced.length === 0 ? [] : [`Concepts: ${chapter.conceptsIntroduced.join(", ")}.`, ""]),
    ...(chapter.prerequisites.length === 0 ? [] : [`Before this: ${chapter.prerequisites.map((prerequisite) => `[${chapterTitle(prerequisite)}](${origin}/learn/${prerequisite}.md)`).join(", ")}.`, ""]),
    ...chapter.narrativeSections.flatMap((part) => [
      `## ${part.heading}`,
      "",
      ...part.paragraphs.flatMap((paragraph) => [paragraph, ""]),
      ...(part.callout === undefined ? [] : [`> **${part.callout.kind}:** ${part.callout.text}`, ""]),
    ]),
    "## Predict",
    "",
    chapter.prediction.prompt,
    "",
    ...chapter.prediction.options.map((option) => `- ${option.label}${option.correct ? " (correct)" : ""}: ${option.explanation}`),
    "",
    `## The spec: ${chapter.starterSpec.title}`,
    "",
    chapter.starterSpec.summary,
    "",
    fence(tla, "tla"),
    "",
    fence(chapter.starterSpec.cfg, "text"),
    "",
    ...(english.length === 0 ? [] : ["### Line by line in plain English", "", "| Line | TLA+ | Plain English |", "|---:|---|---|", ...english, ""]),
    "## Your challenge",
    "",
    chapter.challenge.goal,
    "",
    `Hint: ${chapter.challenge.hint}`,
    "",
    `### The fix: ${chapter.fixedSpec.title}`,
    "",
    fence(fixed, "tla"),
    "",
    "## Run it locally",
    "",
    fence(chapter.cliBridgeCommand, "sh"),
    "",
    ...(chapter.relatedPresetIds.length === 0
      ? []
      : ["## Try next in the playground", "", ...chapter.relatedPresetIds.map((id) => `- ${origin}/playground?preset=${encodeURIComponent(id)}`), ""]),
    pager,
  ].join("\n");
};

export const docsIndexMarkdown = (origin: string): string =>
  [
    "Four kinds of docs (Diátaxis): tutorials to learn, how-to guides for tasks, reference for exact facts, explanation for the why. Every link below is the Markdown version.",
    "",
    docsByQuadrant(origin, "##") || "No docs published yet.",
  ].join("\n");

/** Optional leading YAML frontmatter (markdown.ts writes its own). */
const FRONTMATTER = /^\uFEFF?---\r?\n[\s\S]*?\r?\n---[ \t]*(?:\r?\n|$)/;

/**
 * The Markdown mirror URL for a site-relative link (`/docs`, `/playground?preset=x`,
 * `/learn/01-states#toy`), keeping the fragment; links without a mirror stay as they are.
 */
export const markdownUrlFor = (origin: string, path: string): string => {
  const hashAt = path.indexOf("#");
  const fragment = hashAt === -1 ? "" : path.slice(hashAt);
  const beforeHash = hashAt === -1 ? path : path.slice(0, hashAt);
  const queryAt = beforeHash.indexOf("?");
  const pathname = queryAt === -1 ? beforeHash : beforeHash.slice(0, queryAt);
  const search = queryAt === -1 ? "" : beforeHash.slice(queryAt);
  const mirror = markdownPathFor(parseSitePath(pathname, search));
  return mirror === null ? `${origin}${path}` : `${origin}${mirror}${fragment}`;
};

/** A doc's own Markdown, minus frontmatter and a leading H1 that repeats the title (markdown.ts adds both). */
export const docMarkdown = (origin: string, doc: DocEntry): string => {
  const body = doc.markdown.replace(FRONTMATTER, "").replace(/^\s*#\s+[^\n]*\n+/, "");
  const related = (doc.relatedPaths ?? []).filter((path) => path.startsWith("/") && !path.startsWith("//"));
  return [
    `**${doc.directAnswer}**`,
    "",
    body.trimEnd(),
    ...(related.length === 0 ? [] : ["", "## Related", "", ...related.map((path) => `- ${markdownUrlFor(origin, path)}`)]),
  ].join("\n");
};

export const playgroundMarkdown = (origin: string, catalog: PresetCatalog): string =>
  [
    `The playground runs the real tiger-tla checker, compiled to WebAssembly, in your browser: write a spec and its \`.cfg\`, run the check, and step through the counterexample on the state graph. Nothing leaves the browser until you share a link (\`${origin}/p/<id>\`).`,
    "",
    "## How to use it",
    "",
    "1. Open a preset (`?preset=<id>`, table below) or paste your own spec and `.cfg`.",
    "2. Run the check: you get the verdict, state counts and any violated invariant or property.",
    "3. Step through the counterexample on the state graph and the timeline.",
    "4. Share: the link stores the spec, the config and the flags.",
    "",
    "The same spec runs locally with `ttla -workers auto Spec.tla` (see /skill.md).",
    "",
    `## All ${catalog.presets.length} presets`,
    "",
    ...catalog.groups.flatMap((group) => {
      const presets = catalog.presets.filter((preset) => preset.group === group.id);
      if (presets.length === 0) return [];
      return [
        `### ${group.label}`,
        "",
        "| Preset | Flags | What it shows |",
        "|---|---|---|",
        ...presets.map((preset) => {
          const flags = [preset.deadlock ? "deadlock check" : "", preset.symbolic ? "symbolic" : "", preset.symmetry ? "symmetry" : ""].filter((flag) => flag !== "").join(", ");
          return `| [${cell(preset.name)}](${origin}/playground?preset=${encodeURIComponent(preset.id)}) | ${flags === "" ? "-" : flags} | ${cell(preset.note)} |`;
        }),
        "",
      ];
    }),
  ].join("\n");
