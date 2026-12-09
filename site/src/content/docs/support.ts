/**
 * Authoring helpers for the Diátaxis docs (P-04a).
 *
 * Everything here is plain string/array code: this directory is imported by
 * the Edge Worker (seo, markdown, og, agent index) and by the client docs UI,
 * so there is no DOM access, no browser API, no CSS import and no side effect
 * at module scope.
 */
import type { DocEntry, DocQuadrant, DocSection } from "../../contracts.ts";

/** Date the docs were last verified against the CLI (`src/main.zig`, v0.10.0). */
export const DOCS_UPDATED_AT = "2026-12-09";

export interface DocHeading {
  readonly id: string;
  readonly heading: string;
}

/**
 * A DOCS_CATALOG entry: the frozen `DocEntry` contract plus derived
 * conveniences. Every extra field is computed by `defineDoc` from the same
 * source the contract fields come from, so none of them can drift.
 */
export interface DocArticle extends DocEntry {
  /** Same text as `description`. */
  readonly summary: string;
  /** Same text as `directAnswer` (the 40-60 word lead rendered first). */
  readonly directAnswerLead: string;
  /** `sections` reduced to `{ id, heading }`, in order, for a table of contents. */
  readonly headings: ReadonlyArray<DocHeading>;
  /** Every section as `## heading` + body. No frontmatter, no H1, no lead. Same text as `markdown`. */
  readonly bodyMarkdown: string;
  readonly ogImagePath: `/og/page/docs-${DocQuadrant}-${string}.png`;
  /** ISO date (`YYYY-MM-DD`) of the last verification against the CLI. */
  readonly updatedAt: string;
}

export interface DocSectionSource {
  readonly heading: string;
  readonly body: string;
}

export interface DocSource {
  readonly quadrant: DocQuadrant;
  readonly slug: string;
  readonly title: string;
  readonly description: string;
  readonly directAnswer: string;
  readonly keywords: ReadonlyArray<string>;
  readonly order: number;
  readonly sections: ReadonlyArray<DocSectionSource>;
  readonly relatedPaths?: ReadonlyArray<string>;
}

const unescapeChunk = (raw: string): string => raw.replace(/\\`/g, "`").replace(/\\\$\{/g, "${");

/**
 * Markdown template tag. The text is taken raw, so TLA+ keeps its backslashes
 * (`/\`, `\in`, `\E`) exactly as typed. Two escapes exist because a template
 * literal needs them: `\`` is a backtick and `\${` is a literal `${`.
 * Interpolated values are inserted untouched. Leading and trailing blank lines
 * are dropped.
 */
export const md = (strings: TemplateStringsArray, ...values: ReadonlyArray<string | number>): string => {
  let out = "";
  strings.raw.forEach((chunk, index) => {
    out += unescapeChunk(chunk);
    const value = values[index];
    if (value !== undefined) out += String(value);
  });
  return out.replace(/^\n+/, "").replace(/\s+$/, "");
};

/** GitHub-style heading slug: lowercase, punctuation dropped, spaces to dashes. */
export const headingId = (heading: string): string => {
  const slug = heading
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^\p{L}\p{N}\s_-]/gu, "")
    .trim()
    .replace(/\s+/g, "-")
    .replace(/-{2,}/g, "-");
  return slug === "" ? "section" : slug;
};

/** A GFM table. Cells are used as written; `|` inside a cell is escaped. */
export const table = (
  head: ReadonlyArray<string>,
  rows: ReadonlyArray<ReadonlyArray<string>>,
  align: ReadonlyArray<"left" | "right"> = [],
): string => {
  const cell = (text: string): string => text.replace(/\|/g, "\\|");
  const line = (cells: ReadonlyArray<string>): string => `| ${cells.map(cell).join(" | ")} |`;
  const rule = head.map((_, index) => (align[index] === "right" ? "---:" : "---"));
  return [line(head), `| ${rule.join(" | ")} |`, ...rows.map(line)].join("\n");
};

/**
 * Builds a catalog entry. `path`, section ids, the body Markdown and the OG
 * image path are all derived here. `markdown` is body-only (the `## ` sections,
 * same text as `bodyMarkdown`): the consumers add the YAML frontmatter, the
 * `# title` and the direct answer themselves (`server/markdown.ts`,
 * `content/agent/pages.ts`), so emitting them here would print each twice in
 * the `.md` mirrors and in `/llms-full.txt`.
 * Throws at module load on a duplicate section id, so a bad doc fails the
 * build instead of shipping broken anchors.
 */
export const defineDoc = (source: DocSource): DocArticle => {
  const path = `/docs/${source.quadrant}/${source.slug}` as const;
  const seen = new Set<string>();
  const sections: ReadonlyArray<DocSection> = source.sections.map((section) => {
    const id = headingId(section.heading);
    if (seen.has(id)) throw new Error(`docs: duplicate section id "${id}" in ${path}`);
    seen.add(id);
    return { id, heading: section.heading, bodyMarkdown: section.body };
  });
  const bodyMarkdown = sections.map((section) => `## ${section.heading}\n\n${section.bodyMarkdown}`).join("\n\n");
  return {
    quadrant: source.quadrant,
    slug: source.slug,
    path,
    title: source.title,
    description: source.description,
    directAnswer: source.directAnswer,
    keywords: source.keywords,
    order: source.order,
    sections,
    markdown: bodyMarkdown,
    ...(source.relatedPaths === undefined ? {} : { relatedPaths: source.relatedPaths }),
    summary: source.description,
    directAnswerLead: source.directAnswer,
    headings: sections.map((section) => ({ id: section.id, heading: section.heading })),
    bodyMarkdown,
    ogImagePath: `/og/page/docs-${source.quadrant}-${source.slug}.png`,
    updatedAt: DOCS_UPDATED_AT,
  };
};
