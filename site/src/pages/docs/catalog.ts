/**
 * Pure helpers over DOCS_CATALOG (ordering, quadrant metadata, reading time).
 * DOM-free so it is unit-testable and safe to share with the search index.
 */
import { DOC_QUADRANTS, type DocEntry, type DocQuadrant } from "../../contracts.ts";
import { countWords } from "./markdown.ts";

export interface QuadrantMeta {
  readonly quadrant: DocQuadrant;
  readonly index: string;
  readonly label: string;
  readonly short: string;
  /** Diátaxis axes: study (acquisition) vs work (application), practical vs theoretical. */
  readonly axis: { readonly use: "Study" | "Work"; readonly knowledge: "Practical" | "Theoretical" };
  readonly orientation: string;
  readonly role: string;
  readonly answers: string;
}

export const QUADRANT_META: Readonly<Record<DocQuadrant, QuadrantMeta>> = {
  tutorials: {
    quadrant: "tutorials",
    index: "01",
    label: "Tutorials",
    short: "Tutorial",
    axis: { use: "Study", knowledge: "Practical" },
    orientation: "Learning-oriented",
    role: "Lessons that take you by the hand through a first real check, start to finish.",
    answers: "“Teach me.”",
  },
  guides: {
    quadrant: "guides",
    index: "02",
    label: "Guides",
    short: "Guide",
    axis: { use: "Work", knowledge: "Practical" },
    orientation: "Task-oriented",
    role: "Recipes for one concrete job: migrate from TLC, wire CI, validate traces, scale up.",
    answers: "“How do I…?”",
  },
  explanation: {
    quadrant: "explanation",
    index: "04",
    label: "Explanation",
    short: "Explanation",
    axis: { use: "Study", knowledge: "Theoretical" },
    orientation: "Understanding-oriented",
    role: "Background and design reasoning: why model checking, how the JIT and reductions work.",
    answers: "“Why?”",
  },
  reference: {
    quadrant: "reference",
    index: "03",
    label: "Reference",
    short: "Reference",
    axis: { use: "Work", knowledge: "Theoretical" },
    orientation: "Information-oriented",
    role: "Exact, complete descriptions: every flag, exit code, directive, operator and API.",
    answers: "“What exactly is…?”",
  },
};

/** Compass layout order: practical row first (tutorials, guides), theoretical row second. */
export const COMPASS_ORDER: ReadonlyArray<DocQuadrant> = ["tutorials", "guides", "explanation", "reference"];

const quadrantRank = (quadrant: DocQuadrant): number => DOC_QUADRANTS.indexOf(quadrant);

/** Catalog in reading order: quadrant (tutorials, guides, reference, explanation), then `order`. */
export const orderDocs = (catalog: ReadonlyArray<DocEntry>): ReadonlyArray<DocEntry> =>
  [...catalog].sort(
    (a, b) => quadrantRank(a.quadrant) - quadrantRank(b.quadrant) || a.order - b.order || a.title.localeCompare(b.title),
  );

export const docsInQuadrant = (catalog: ReadonlyArray<DocEntry>, quadrant: DocQuadrant): ReadonlyArray<DocEntry> =>
  orderDocs(catalog).filter((doc) => doc.quadrant === quadrant);

export const WORDS_PER_MINUTE = 220;

const minutesCache = new WeakMap<DocEntry, number>();

export const readingMinutes = (doc: DocEntry): number => {
  const cached = minutesCache.get(doc);
  if (cached !== undefined) return cached;
  const source =
    doc.markdown.trim() !== ""
      ? doc.markdown
      : [doc.directAnswer, ...doc.sections.map((section) => `${section.heading}\n${section.bodyMarkdown}`)].join("\n");
  const minutes = Math.max(1, Math.round(countWords(source) / WORDS_PER_MINUTE));
  minutesCache.set(doc, minutes);
  return minutes;
};

export interface Neighbours {
  readonly prev: DocEntry | undefined;
  readonly next: DocEntry | undefined;
}

export const neighboursOf = (catalog: ReadonlyArray<DocEntry>, doc: DocEntry): Neighbours => {
  const ordered = orderDocs(catalog);
  const index = ordered.findIndex((entry) => entry.quadrant === doc.quadrant && entry.slug === doc.slug);
  if (index === -1) return { prev: undefined, next: undefined };
  return { prev: ordered[index - 1], next: ordered[index + 1] };
};

/** Raw Markdown mirror served by the Edge (a `.md` last segment, so the router does a full load). */
export const markdownHrefOf = (doc: DocEntry): string => `${doc.path}.md`;

/** "Copy page as Markdown": a self-contained page even when `doc.markdown` is body-only. */
export const pageMarkdown = (doc: Pick<DocEntry, "title" | "directAnswer" | "markdown">): string => {
  const body = doc.markdown.trimStart();
  if (body.startsWith("# ") || body.startsWith("---")) return doc.markdown;
  return `# ${doc.title}\n\n${doc.directAnswer}\n\n${body}`;
};
