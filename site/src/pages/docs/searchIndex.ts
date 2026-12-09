/**
 * Pure search index + ranking for the global ⌘K palette.
 *
 * Three sources, each one item per entity so the counts are checkable:
 *   docs    = DOCS_CATALOG.length
 *   learn   = 8 (LEARN_CHAPTER_SLUGS, enriched from LEARN_CHAPTERS when present)
 *   presets = PRESETS.length from /presets.js (54)
 */
import {
  LEARN_CHAPTER_SLUGS,
  type DocEntry,
  type LearnChapterDef,
  type LearnChapterSlug,
} from "../../contracts.ts";
import { QUADRANT_META } from "./catalog.ts";
import { stripFrontmatter } from "./markdown.ts";

export type SearchCategory = "docs" | "learn" | "presets";

export const SEARCH_CATEGORIES: ReadonlyArray<SearchCategory> = ["docs", "learn", "presets"];

export const CATEGORY_LABEL: Readonly<Record<SearchCategory, string>> = {
  docs: "Docs",
  learn: "Learn",
  presets: "Presets",
};

export interface SearchItem {
  readonly key: string;
  readonly category: SearchCategory;
  readonly title: string;
  readonly subtitle: string;
  /** Short tag shown on the row (`Reference`, `CH 03`, preset group). */
  readonly tag: string;
  readonly href: string;
  readonly fields: {
    readonly title: string;
    readonly keywords: string;
    readonly subtitle: string;
    readonly body: string;
  };
}

const lower = (text: string): string => text.toLowerCase();

// ---------------------------------------------------------------------------
// Builders
// ---------------------------------------------------------------------------

export const buildDocItems = (catalog: ReadonlyArray<DocEntry>): ReadonlyArray<SearchItem> =>
  catalog.map((doc) => ({
    key: `doc:${doc.quadrant}/${doc.slug}`,
    category: "docs",
    title: doc.title,
    subtitle: doc.description,
    tag: QUADRANT_META[doc.quadrant].short,
    href: doc.path,
    fields: {
      title: lower(doc.title),
      keywords: lower([doc.slug, doc.quadrant, QUADRANT_META[doc.quadrant].label, ...doc.keywords].join(" ")),
      subtitle: lower(doc.description),
      body: lower(
        [
          doc.directAnswer,
          ...doc.sections.map((section) => `${section.heading} ${section.bodyMarkdown}`),
          doc.sections.length === 0 ? stripFrontmatter(doc.markdown) : "",
        ].join(" "),
      ),
    },
  }));

const humanize = (slug: string): string => {
  const text = slug.replace(/^\d+-/, "").replace(/-/g, " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
};

/** Always exactly the 8 chapters of the closed slug set; titles come from LEARN_CHAPTERS when it has them. */
export const buildLearnItems = (chapters: ReadonlyArray<LearnChapterDef>): ReadonlyArray<SearchItem> =>
  LEARN_CHAPTER_SLUGS.map((slug: LearnChapterSlug, position) => {
    const chapter = chapters.find((entry) => entry.slug === slug);
    const number = String(chapter?.index ?? position + 1).padStart(2, "0");
    const title = chapter?.title ?? humanize(slug);
    const subtitle = chapter?.subtitle ?? "Interactive chapter";
    return {
      key: `learn:${slug}`,
      category: "learn",
      title,
      subtitle,
      tag: `CH ${number}`,
      href: `/learn/${slug}`,
      fields: {
        title: lower(title),
        keywords: lower([slug, `chapter ${Number(number)}`, `ch ${number}`, ...(chapter?.conceptsIntroduced ?? [])].join(" ")),
        subtitle: lower(subtitle),
        body: lower(
          chapter === undefined
            ? ""
            : [chapter.directAnswerLead, chapter.toyName, ...chapter.narrativeSections.map((section) => section.heading)].join(" "),
        ),
      },
    };
  });

export interface PresetRecord {
  readonly id: string;
  readonly group: string;
  readonly name: string;
  readonly note: string;
}

export interface PresetGroupRecord {
  readonly id: string;
  readonly label: string;
}

export interface PresetCatalog {
  readonly presets: ReadonlyArray<PresetRecord>;
  readonly groups: ReadonlyArray<PresetGroupRecord>;
}

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;

const readString = (record: Record<string, unknown>, key: string, where: string): string => {
  const value = record[key];
  if (typeof value !== "string") throw new Error(`[docs/search] ${where}: "${key}" must be a string`);
  return value;
};

/**
 * Validates the evaluated `/presets.js` ES module (`export const PRESETS`,
 * `export const PRESET_GROUPS`). Throws with a precise message on any shape
 * mismatch instead of silently dropping presets.
 */
export const parsePresetModule = (mod: unknown): PresetCatalog => {
  if (!isRecord(mod)) throw new Error("[docs/search] /presets.js did not evaluate to a module object");
  const rawPresets = mod["PRESETS"];
  if (!Array.isArray(rawPresets)) throw new Error("[docs/search] /presets.js has no PRESETS array export");
  const rawGroups = mod["PRESET_GROUPS"];
  const groups: PresetGroupRecord[] = Array.isArray(rawGroups)
    ? rawGroups.map((group, index) => {
        if (!isRecord(group)) throw new Error(`[docs/search] PRESET_GROUPS[${index}] is not an object`);
        return { id: readString(group, "id", `PRESET_GROUPS[${index}]`), label: readString(group, "label", `PRESET_GROUPS[${index}]`) };
      })
    : [];
  const presets = rawPresets.map((preset, index): PresetRecord => {
    if (!isRecord(preset)) throw new Error(`[docs/search] PRESETS[${index}] is not an object`);
    const where = `PRESETS[${index}]`;
    const note = preset["note"];
    return {
      id: readString(preset, "id", where),
      group: readString(preset, "group", where),
      name: readString(preset, "name", where),
      note: typeof note === "string" ? note : "",
    };
  });
  return { presets, groups };
};

export const buildPresetItems = (catalog: PresetCatalog): ReadonlyArray<SearchItem> => {
  const labels = new Map(catalog.groups.map((group) => [group.id, group.label]));
  return catalog.presets.map((preset) => {
    const groupLabel = labels.get(preset.group) ?? preset.group;
    return {
      key: `preset:${preset.id}`,
      category: "presets",
      title: preset.name,
      subtitle: preset.note,
      tag: groupLabel,
      href: `/playground?preset=${encodeURIComponent(preset.id)}`,
      fields: {
        title: lower(preset.name),
        keywords: lower(`${preset.id} ${preset.id.replace(/-/g, " ")} ${groupLabel} preset playground`),
        subtitle: lower(preset.note),
        body: "",
      },
    };
  });
};

// ---------------------------------------------------------------------------
// Ranking
// ---------------------------------------------------------------------------

export const tokenize = (query: string): ReadonlyArray<string> =>
  query
    .toLowerCase()
    .split(/\s+/)
    .map((token) => token.trim())
    .filter((token) => token !== "");

const isWordStart = (haystack: string, at: number): boolean => at === 0 || /[^\p{L}\p{N}]/u.test(haystack[at - 1] ?? " ");

const wordStartIndex = (haystack: string, needle: string): number => {
  let from = haystack.indexOf(needle);
  while (from !== -1) {
    if (isWordStart(haystack, from)) return from;
    from = haystack.indexOf(needle, from + 1);
  }
  return -1;
};

/** Ordered-subsequence match (`dlk` ~ `deadlock`), with a compactness bonus. */
export const fuzzyScore = (haystack: string, needle: string): number => {
  if (needle.length < 2) return 0;
  let position = -1;
  let first = -1;
  for (const ch of needle) {
    position = haystack.indexOf(ch, position + 1);
    if (position === -1) return 0;
    if (first === -1) first = position;
  }
  const span = position - first + 1;
  return Math.max(1, 12 - Math.floor((span - needle.length) / 2));
};

const scoreToken = (item: SearchItem, token: string): number => {
  const { title, keywords, subtitle, body } = item.fields;
  if (title === token) return 140;
  if (title.startsWith(token)) return 110;
  if (wordStartIndex(title, token) !== -1) return 85;
  if (title.includes(token)) return 60;
  if (wordStartIndex(keywords, token) !== -1) return 45;
  if (keywords.includes(token)) return 32;
  if (wordStartIndex(subtitle, token) !== -1) return 24;
  if (subtitle.includes(token)) return 16;
  if (body.includes(token)) return 8;
  return fuzzyScore(title, token);
};

export interface SearchResult {
  readonly item: SearchItem;
  readonly score: number;
}

/**
 * Every token must match some field (AND). Empty query returns every item in
 * source order. `category === "all"` searches every source.
 */
export const searchItems = (
  items: ReadonlyArray<SearchItem>,
  query: string,
  category: SearchCategory | "all",
): ReadonlyArray<SearchResult> => {
  const pool = category === "all" ? items : items.filter((item) => item.category === category);
  const tokens = tokenize(query);
  if (tokens.length === 0) return pool.map((item) => ({ item, score: 0 }));
  const results: Array<SearchResult & { readonly order: number }> = [];
  pool.forEach((item, order) => {
    let score = 0;
    for (const token of tokens) {
      const tokenScore = scoreToken(item, token);
      if (tokenScore === 0) return;
      score += tokenScore;
    }
    results.push({ item, score, order });
  });
  results.sort((a, b) => b.score - a.score || a.order - b.order);
  return results.map(({ item, score }) => ({ item, score }));
};

/** First case-insensitive occurrence of any token in `text`, for `<mark>` highlighting. */
export const highlightRange = (text: string, query: string): readonly [number, number] | null => {
  const haystack = text.toLowerCase();
  let best: readonly [number, number] | null = null;
  for (const token of tokenize(query)) {
    const at = haystack.indexOf(token);
    if (at !== -1 && (best === null || at < best[0])) best = [at, at + token.length];
  }
  return best;
};
