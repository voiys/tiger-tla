/**
 * Edge OG PNG cards, 1200x630, rendered in workerd by `@cf-wasm/og/workerd`
 * (Satori 0.32 + resvg wasm, both imported statically). Owned by P-06.
 *
 *   /og/page/<slug>.png   home | learn | docs | playground
 *                         learn-<chapter>          (closed LEARN_CHAPTER_SLUGS set)
 *                         docs-<quadrant>-<slug>   (must exist in DOCS_CATALOG)
 *   /og/p/<id>.png        a share that exists in SHARES_KV
 *
 * Anything else under /og/ is a plain-text 404.
 *
 * No network, ever: fonts and the State-Space Mark artwork are bundled inside
 * the Worker (`src/assets/fonts`, `src/assets/og`), and `loadAdditionalAsset`
 * is pinned to a no-op so Satori never fetches Google Fonts or Twemoji. Every
 * string is folded to the bundled glyph subset via `toCardText`.
 */
import { ImageResponse } from "@cf-wasm/og/workerd";

import { OG_FONT_FAMILY, OG_FONTS } from "../assets/fonts/index.ts";
import { STATE_SPACE_MARK_URI } from "../assets/og/index.ts";
import { DOCS_CATALOG } from "../content/docs/index.ts";
import {
  DOC_QUADRANTS,
  LEARN_CHAPTER_SLUGS,
  SHARE_LIMITS,
  type DocEntry,
  type HandleOgRequest,
  type LearnChapterDef,
  type LearnChapterSlug,
  type OgCardSpec,
  type ShareRecord,
} from "../contracts.ts";
import { LEARN_CHAPTERS } from "../pages/learn/chapters/index.ts";
import { getShareRecord } from "./share.ts";

// ----------------------------------------------------------------------------
// Satori element helpers
// ----------------------------------------------------------------------------

type OgChild = OgNode | string;

/** Structural Satori element (matches @cf-wasm/satori's VNode). */
interface OgNode {
  readonly type: string;
  readonly props: Readonly<Record<string, unknown>>;
}

type Style = Readonly<Record<string, string | number>>;

const div = (style: Style, children?: OgChild | ReadonlyArray<OgChild>): OgNode => ({
  type: "div",
  props: children === undefined ? { style } : { style, children },
});

const img = (src: string, width: number, height: number, style: Style): OgNode => ({
  type: "img",
  props: { src, width, height, style },
});

// ----------------------------------------------------------------------------
// Palette + geometry: one poster frame for every card. Obsidian matte, a flat
// Warm Paper panel on the left, a 4px obsidian gutter, artwork or code on the
// right. Vermilion is reserved for the torn rip, the "No JVM." statement and
// TLA+ operators / primed variables.
// ----------------------------------------------------------------------------

const OBSIDIAN = "#121211";
const PAPER = "#f4ebda";
const CHALK = "#fbf6eb";
const INK = "#121211";
const INK_SECONDARY = "#4a453e";
/** Vermilion on paper (matches the tear in the State-Space Mark). */
const VERMILION_ON_PAPER = "#e8320a";
/** Vermilion on obsidian (code panel). */
const VERMILION_ON_OBSIDIAN = "#ff4d24";

const WIDTH = 1200;
const HEIGHT = 630;
const MATTE = 14;
const GUTTER = 4;
const INNER_W = WIDTH - MATTE * 2;
const INNER_H = HEIGHT - MATTE * 2;
/** Unified 2-layout grid: 566 paper + 4 gutter + 602x602 square right panel (1:1 uncropped mark or code). */
const RIGHT_W = INNER_H;
const LEFT_W = INNER_W - GUTTER - RIGHT_W;
const PANEL_PAD = 48;
const CODE_PAD_X = 38;
const CODE_PAD_Y = 40;
const MARK_SIZE = 48;

const BRAND_MARK_SVG =
  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="48" height="48">' +
  '<rect width="24" height="24" fill="#f4ebda"/>' +
  '<rect x="3.25" y="3.25" width="17.5" height="17.5" fill="none" stroke="#121211" stroke-width="2.5"/>' +
  '<path d="M0 18.5 24 5v5L0 23.5Z" fill="#e8320a"/>' +
  '<rect x="13.4" y="9.9" width="3.2" height="3.2" fill="#121211"/>' +
  "</svg>";

/** Top-left brand emblem (matches the navbar geometric SVG mark in layout.ts). */
export const BRAND_MARK_URI = `data:image/svg+xml;base64,${btoa(BRAND_MARK_SVG)}`;

// ----------------------------------------------------------------------------
// Text folding (DESIGN_SPEC §1.4 rule 4 + font coverage in assets/fonts/README)
// ----------------------------------------------------------------------------

/** TLA+ / typographic Unicode -> ASCII spellings every bundled font can draw. */
const ASCII_FOLDS: ReadonlyArray<readonly [RegExp, string]> = [
  [/∧/g, "/\\"],
  [/∨/g, "\\/"],
  [/¬/g, "~"],
  [/∈/g, "\\in"],
  [/∉/g, "\\notin"],
  [/∀/g, "\\A"],
  [/∃/g, "\\E"],
  [/∪/g, "\\cup"],
  [/∩/g, "\\cap"],
  [/⊆/g, "\\subseteq"],
  [/⊂/g, "\\subset"],
  [/≠/g, "#"],
  [/≤/g, "<="],
  [/≥/g, ">="],
  [/≡/g, "<=>"],
  [/[⇒⟹]/g, "=>"],
  [/[⇔⟺]/g, "<=>"],
  [/[→⟶]/g, "->"],
  [/[←⟵]/g, "<-"],
  [/[↔⇄⟷]/g, "<->"],
  [/↦/g, "|->"],
  [/[′’‘‛]/g, "'"],
  [/[“”„]/g, '"'],
  [/[‐‑‒]/g, "-"],
  [/\t/g, "  "],
];

/**
 * Everything the subset fonts cover in both families: printable ASCII,
 * Latin-1 and a few punctuation marks (– — … • ×). Kept narrow on purpose so
 * no glyph ever falls through to @cf-wasm/og's network font loader.
 */
const UNSUPPORTED = /[^\u0020-\u007e\u00a0-\u00ff\u2013\u2014\u2022\u2026]/gu;

/** Soft hyphens are invisible in text but Satori can draw them; drop them. */
const SOFT_HYPHEN = /\u00ad/g;

/**
 * Strips control chars, folds Unicode to the bundled glyph set and clamps.
 * Uppercase BEFORE calling this (`ÿ`.toUpperCase() is `Ÿ` U+0178, outside the subset).
 */
export const toCardText = (value: string, max: number): string => {
  let text = value.normalize("NFC");
  for (const [pattern, replacement] of ASCII_FOLDS) text = text.replace(pattern, replacement);
  text = text
    .replace(/[\u0000-\u001f\u007f-\u009f]/g, " ")
    .replace(SOFT_HYPHEN, "")
    .replace(UNSUPPORTED, "")
    .replace(/\s+/g, " ")
    .trim();
  return text.length > max ? `${text.slice(0, max - 1).trimEnd()}…` : text;
};


const TITLE_MAX = 90;
const SUBTITLE_MAX = 110;

/**
 * Clamps a subtitle to SUBTITLE_MAX without cutting a word in half: prefers the
 * last clause boundary (`, ; : .`) in the back half, then the last space.
 */
export const toCardSubtitle = (value: string): string => {
  const text = toCardText(value, 10_000);
  if (text.length <= SUBTITLE_MAX) return text;
  const head = text.slice(0, SUBTITLE_MAX - 1);
  let cut = -1;
  for (const match of head.matchAll(/[,;:.] /g)) cut = match.index;
  if (cut < SUBTITLE_MAX / 2) cut = head.lastIndexOf(" ");
  const kept = (cut > 0 ? head.slice(0, cut) : head).replace(/[\s,;:.]+$/, "");
  return `${kept}…`;
};

// ----------------------------------------------------------------------------
// Code preview: adaptive type size, comment-free, never ends on a dangling `X ==`
// ----------------------------------------------------------------------------

interface CodeTier {
  /** Most code (non-blank) lines this size can hold. */
  readonly maxLines: number;
  readonly fontSize: number;
  /** Most characters per line at this size (JetBrains Mono advance = 0.6em, 580px wide). */
  readonly chars: number;
}

const CODE_TIERS: ReadonlyArray<CodeTier> = [
  { maxLines: 5, fontSize: 28, chars: 31 },
  { maxLines: 8, fontSize: 24, chars: 36 },
  { maxLines: 11, fontSize: 20, chars: 43 },
];
/** Only reached when a line is too long for its tier: shrink rather than cut code. */
const CODE_OVERFLOW_TIER: CodeTier = { maxLines: 11, fontSize: 18, chars: 48 };
const SNIPPET_MAX_LINES = CODE_OVERFLOW_TIER.maxLines;
/** A truncated preview backs up to the last blank line if at least this much code stays. */
const SNIPPET_MIN_PARAGRAPH_LINES = 4;

const codeTierFor = (lines: ReadonlyArray<string>): CodeTier => {
  let count = 0;
  let longest = 0;
  for (const line of lines) {
    if (line !== "") count += 1;
    if (line.length > longest) longest = line.length;
  }
  for (const tier of CODE_TIERS) if (count <= tier.maxLines && longest <= tier.chars) return tier;
  return CODE_OVERFLOW_TIER;
};

/** Same folding as `toCardText` for one code line, but indentation is kept (Satori `whiteSpace: pre`). */
const foldCodeLine = (value: string): string => {
  let text = value.normalize("NFC");
  for (const [pattern, replacement] of ASCII_FOLDS) text = text.replace(pattern, replacement);
  return text.replace(/[\u0000-\u001f\u007f-\u009f]/g, " ").replace(SOFT_HYPHEN, "").replace(UNSUPPORTED, "").trimEnd();
};

/** Drops a trailing `\* comment` (outside a string literal). */
const stripLineComment = (line: string): string => {
  let inString = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (inString) {
      if (ch === "\\") i += 1;
      else if (ch === '"') inString = false;
    } else if (ch === '"') {
      inString = true;
    } else if (ch === "\\" && line[i + 1] === "*") {
      return line.slice(0, i).trimEnd();
    }
  }
  return line;
};

const clampCodeLine = (line: string, max: number): string => (line.length > max ? `${line.slice(0, max - 1)}…` : line);

/**
 * Up to 11 code lines of a TLA+ source for the card. `\*` comments and the
 * `====` terminator are dropped, runs of blank lines collapse to one `""`
 * entry (drawn as a small gap, not a line), and the preview never ends on a
 * bare `Name ==` header. Lines are clamped to the width of the type size that
 * `codeTierFor` picks for the result.
 */
export const snippetLines = (source: string): ReadonlyArray<string> => {
  const out: Array<string> = [];
  let codeLines = 0;
  let pendingBlank = false;
  let truncated = false;
  /** `out.length` / code-line count just before the most recent blank gap. */
  let paragraphEnd = 0;
  let paragraphEndCodeLines = 0;
  for (const raw of source.split(/\r?\n/)) {
    if (/^\s*={4,}\s*$/.test(raw)) continue;
    if (/^\s*\\\*/.test(raw)) continue;
    const line = stripLineComment(foldCodeLine(raw));
    if (line.trim() === "") {
      pendingBlank = out.length > 0;
      continue;
    }
    if (codeLines >= SNIPPET_MAX_LINES) {
      truncated = true;
      // The cut fell exactly on a paragraph boundary: nothing dangles.
      if (pendingBlank) paragraphEnd = 0;
      break;
    }
    if (pendingBlank) {
      paragraphEnd = out.length;
      paragraphEndCodeLines = codeLines;
      out.push("");
      pendingBlank = false;
    }
    out.push(line);
    codeLines += 1;
  }
  if (truncated && paragraphEnd > 0 && paragraphEndCodeLines >= SNIPPET_MIN_PARAGRAPH_LINES) out.length = paragraphEnd;
  while (out.length > 0) {
    const last = out[out.length - 1] ?? "";
    if (last !== "" && !/==\s*$/.test(last)) break;
    out.pop();
  }
  const tier = codeTierFor(out);
  return out.map((line) => clampCodeLine(line, tier.chars));
};

// ----------------------------------------------------------------------------
// TLA+ tokens: three tones only (paper text, bold chalk keywords, vermilion
// operators and primed variables)
// ----------------------------------------------------------------------------

interface CodeToken {
  readonly text: string;
  readonly color: string;
  readonly weight: 400 | 700;
}

const TLA_KEYWORDS = new Set([
  "MODULE",
  "EXTENDS",
  "VARIABLES",
  "VARIABLE",
  "CONSTANT",
  "CONSTANTS",
  "IF",
  "THEN",
  "ELSE",
  "UNCHANGED",
  "IN",
  "LET",
  "CASE",
  "OTHER",
  "TRUE",
  "FALSE",
  "INVARIANT",
  "INIT",
  "NEXT",
]);

const TLA_TOKEN_RE =
  /\\\*.*|"(?:[^"\\]|\\.)*"?|-{4,}|==|\/\\|\\\/|<=>|=>|<=|>=|\|->|->|<-|[A-Za-z_][A-Za-z0-9_]*'?|\d+|\s+|[^\s"A-Za-z0-9_\\/-]+|./g;

const TLA_OPERATOR_RE = /^(==|\/\\|\\\/|<=>|=>|<=|>=|\|->|->|<-)$/;

const tokenizeTlaLine = (line: string): ReadonlyArray<CodeToken> => {
  const tokens: Array<CodeToken> = [];
  const push = (text: string, color: string, weight: 400 | 700): void => {
    const previous = tokens[tokens.length - 1];
    // Merge runs of the same tone (whitespace joins whatever precedes it).
    if (previous !== undefined && ((previous.color === color && previous.weight === weight) || text.trim() === "")) {
      tokens[tokens.length - 1] = { ...previous, text: previous.text + text };
    } else {
      tokens.push({ text, color, weight });
    }
  };
  for (const match of line.matchAll(TLA_TOKEN_RE)) {
    const text = match[0];
    if (text.startsWith("\\*") || text.startsWith('"')) {
      push(text, PAPER, 400);
    } else if (/^[A-Za-z_]/.test(text) && text.endsWith("'")) {
      push(text, VERMILION_ON_OBSIDIAN, 400);
    } else if (TLA_OPERATOR_RE.test(text)) {
      push(text, VERMILION_ON_OBSIDIAN, 400);
    } else if (TLA_KEYWORDS.has(text)) {
      push(text, CHALK, 700);
    } else {
      push(text, PAPER, 400);
    }
  }
  return tokens;
};

// ----------------------------------------------------------------------------
// Poster frame
// ----------------------------------------------------------------------------

/** Obsidian canvas with a 14px matte; `left` and `right` are separated by a 4px gutter. */
const posterFrame = (left: OgNode, right: OgNode): OgNode =>
  div(
    {
      display: "flex",
      flexDirection: "row",
      width: `${WIDTH}px`,
      height: `${HEIGHT}px`,
      padding: `${MATTE}px`,
      backgroundColor: OBSIDIAN,
      fontFamily: OG_FONT_FAMILY.sans,
      color: INK,
    },
    [left, right],
  );

const paperPanel = (width: number, style: Style, children: ReadonlyArray<OgNode>): OgNode =>
  div(
    {
      display: "flex",
      flexDirection: "column",
      width: `${width}px`,
      height: `${INNER_H}px`,
      backgroundColor: PAPER,
      flexShrink: 0,
      overflow: "hidden",
      ...style,
    },
    children,
  );

const brandMarkStamp = (): OgNode =>
  img(BRAND_MARK_URI, MARK_SIZE, MARK_SIZE, {
    width: `${MARK_SIZE}px`,
    height: `${MARK_SIZE}px`,
    flexShrink: 0,
  });

/** Full-bleed State-Space Mark (exact 602x602 1:1 square, uncropped). */
const artworkPanel = (): OgNode =>
  div(
    {
      display: "flex",
      width: `${RIGHT_W}px`,
      height: `${INNER_H}px`,
      marginLeft: `${GUTTER}px`,
      flexShrink: 0,
      overflow: "hidden",
    },
    [img(STATE_SPACE_MARK_URI, RIGHT_W, INNER_H, { width: `${RIGHT_W}px`, height: `${INNER_H}px`, objectFit: "cover" })],
  );

/** TLA+ set directly on obsidian: no box, no header, no line numbers. */
const codePanel = (lines: ReadonlyArray<string>): OgNode => {
  const tier = codeTierFor(lines);
  return div(
    {
      display: "flex",
      flexDirection: "column",
      justifyContent: "center",
      width: `${RIGHT_W}px`,
      height: `${INNER_H}px`,
      marginLeft: `${GUTTER}px`,
      padding: `${CODE_PAD_Y}px ${CODE_PAD_X}px`,
      backgroundColor: OBSIDIAN,
      fontFamily: OG_FONT_FAMILY.mono,
      fontWeight: 400,
      fontSize: `${tier.fontSize}px`,
      lineHeight: 1.5,
      color: PAPER,
      flexShrink: 0,
      overflow: "hidden",
    },
    lines.map((line) =>
      line === ""
        ? div({ display: "flex", width: "100%", height: "12px", flexShrink: 0 })
        : div(
            { display: "flex", flexDirection: "row", flexWrap: "nowrap", width: "100%", flexShrink: 0, overflow: "hidden" },
            tokenizeTlaLine(line).map((token) =>
              div({ display: "flex", flexShrink: 0, whiteSpace: "pre", color: token.color, fontWeight: token.weight }, token.text),
            ),
          ),
    ),
  );
};

const titleBlock = (title: string, fontSize: number): OgNode =>
  div(
    {
      display: "block",
      width: "100%",
      lineClamp: 3,
      overflow: "hidden",
      wordBreak: "break-word",
      fontWeight: 700,
      fontSize: `${fontSize}px`,
      lineHeight: 1.04,
      letterSpacing: "-0.04em",
      color: INK,
    },
    title,
  );

const subtitleBlock = (subtitle: string, fontSize: number, marginTop: number): OgNode =>
  div(
    {
      display: "block",
      width: "100%",
      lineClamp: 3,
      overflow: "hidden",
      wordBreak: "break-word",
      marginTop: `${marginTop}px`,
      fontWeight: 400,
      fontSize: `${fontSize}px`,
      lineHeight: 1.4,
      color: INK_SECONDARY,
    },
    subtitle,
  );

/** Title + optional subtitle, anchored to the bottom of a paper panel. */
const copyBlock = (title: string, titleSize: number, subtitle: string, subtitleSize: number): OgNode =>
  div({ display: "flex", flexDirection: "column", width: "100%", flexShrink: 0 }, [
    titleBlock(title, titleSize),
    ...(subtitle === "" ? [] : [subtitleBlock(subtitle, subtitleSize, 20)]),
  ]);

// ----------------------------------------------------------------------------
// Cards
// ----------------------------------------------------------------------------

const WORDMARK = "tiger-tla";
const HOME_STATEMENT = "TLA+ model checker.";
const HOME_STATEMENT_ACCENT = "No JVM.";
const HOME_TAGLINE = "The bug is in the interleaving you didn't test.";
const SHARE_SUBTITLE = "A TLA+ spec shared from the tiger-tla playground.";

/** Home: uniform poster grid. Brand mark top-left; wordmark + statement bottom-left; 1:1 mark right. */
const landingCard = (): OgNode =>
  posterFrame(
    paperPanel(LEFT_W, { justifyContent: "space-between", padding: `${PANEL_PAD}px` }, [
      brandMarkStamp(),
      div({ display: "flex", flexDirection: "column", width: "100%", flexShrink: 0 }, [
        div(
          { display: "flex", fontWeight: 700, fontSize: "92px", lineHeight: 1, letterSpacing: "-0.05em", color: INK },
          WORDMARK,
        ),
        div(
          {
            display: "flex",
            alignItems: "baseline",
            marginTop: "20px",
            whiteSpace: "nowrap",
            fontWeight: 700,
            fontSize: "28px",
            lineHeight: 1.2,
            letterSpacing: "-0.02em",
          },
          [
            div({ display: "flex", color: INK }, `${HOME_STATEMENT}\u00a0`),
            div({ display: "flex", color: VERMILION_ON_PAPER }, HOME_STATEMENT_ACCENT),
          ],
        ),
        div(
          { display: "flex", marginTop: "12px", whiteSpace: "nowrap", fontWeight: 400, fontSize: "20px", lineHeight: 1.4, color: INK_SECONDARY },
          HOME_TAGLINE,
        ),
      ]),
    ]),
    artworkPanel(),
  );

/** 470px of paper to set the title in across every non-home card. */
const pageTitleSize = (title: string): number => {
  if (title.length <= 14) return 66;
  if (title.length <= 28) return 54;
  if (title.length <= 48) return 44;
  return 38;
};

const cardElement = (card: OgCardSpec): OgNode => {
  if (card.kind === "landing") return landingCard();

  const title = toCardText(card.title, TITLE_MAX) || "Untitled";
  const subtitle = toCardSubtitle(card.subtitle);
  const code = card.codePreviewLines !== undefined && card.codePreviewLines.length > 0 ? card.codePreviewLines : null;
  const left = paperPanel(LEFT_W, { justifyContent: "space-between", padding: `${PANEL_PAD}px` }, [
    brandMarkStamp(),
    copyBlock(title, pageTitleSize(title), subtitle, 21),
  ]);

  return posterFrame(left, code === null ? artworkPanel() : codePanel(code));
};

/** Exposed for tests: the Satori element tree for a card. */
export const buildOgElement = cardElement;

/** A 1×1 transparent SVG, handed to Satori instead of a fetched Twemoji. */
const BLANK_EMOJI = "data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxIiBoZWlnaHQ9IjEiLz4=";

const renderCard = (card: OgCardSpec, cacheControl: string): Promise<Response> =>
  ImageResponse.async(cardElement(card), {
    width: WIDTH,
    height: HEIGHT,
    fonts: [...OG_FONTS],
    // Never let @cf-wasm/og fetch fonts or emoji from the network (it does so
    // when this returns undefined). toCardText already removes such glyphs.
    loadAdditionalAsset: (languageCode) => (languageCode === "emoji" ? BLANK_EMOJI : []),
    headers: {
      "cache-control": cacheControl,
      "x-content-type-options": "nosniff",
    },
  });

// ----------------------------------------------------------------------------
// Card catalog
// ----------------------------------------------------------------------------

const humanizeSlug = (slug: string): string => {
  const text = slug.replace(/^\d+-/, "").split("-").filter((word) => word !== "").join(" ");
  return text.charAt(0).toUpperCase() + text.slice(1);
};

const findChapter = (slug: LearnChapterSlug): LearnChapterDef | undefined =>
  LEARN_CHAPTERS.find((chapter) => chapter.slug === slug);

/** `docs-<quadrant>-<slug>` -> the catalog entry (quadrant names contain no dash). */
const findDocForCard = (rest: string): DocEntry | undefined => {
  for (const quadrant of DOC_QUADRANTS) {
    const prefix = `${quadrant}-`;
    if (rest.startsWith(prefix)) {
      const slug = rest.slice(prefix.length);
      return DOCS_CATALOG.find((doc) => doc.quadrant === quadrant && doc.slug === slug);
    }
  }
  return undefined;
};

interface PageCard {
  readonly card: OgCardSpec;
  readonly path: string;
}

export const pageCardFor = (slug: string): PageCard | null => {
  switch (slug) {
    case "home":
      return {
        path: "/",
        card: {
          kind: "landing",
          eyebrow: "",
          title: `${HOME_STATEMENT} ${HOME_STATEMENT_ACCENT}`,
          subtitle: HOME_TAGLINE,
        },
      };
    case "learn":
      return {
        path: "/learn",
        card: {
          kind: "learn",
          eyebrow: "",
          title: "Learn TLA+ by breaking things.",
          subtitle: "Interactive chapters from states to liveness. Every spec is checked live in your browser.",
        },
      };
    case "docs":
      return {
        path: "/docs",
        card: {
          kind: "docs",
          eyebrow: "",
          title: "Documentation",
          subtitle: "Tutorials, how-to guides, reference and explanation for the tiger-tla model checker.",
        },
      };
    case "playground":
      return {
        path: "/playground",
        card: {
          kind: "playground",
          eyebrow: "",
          title: "Model-check TLA+ in your browser.",
          subtitle: "Write a spec, run the checker as WebAssembly, and step through the counterexample trace.",
        },
      };
  }

  if (slug.startsWith("learn-")) {
    const chapterSlug = slug.slice("learn-".length);
    const known = LEARN_CHAPTER_SLUGS.find((candidate) => candidate === chapterSlug);
    if (known === undefined) return null;
    const chapter = findChapter(known);
    const tla = chapter?.starterSpec.lines.map((line) => line.tla).join("\n") ?? "";
    const lines = snippetLines(tla);
    return {
      path: `/learn/${known}`,
      card: {
        kind: "chapter",
        eyebrow: "",
        title: chapter?.title ?? humanizeSlug(known),
        subtitle: chapter?.subtitle ?? "Interactive TLA+ chapter, checked live in your browser.",
        ...(lines.length > 0 ? { codePreviewLines: lines } : {}),
      },
    };
  }

  if (slug.startsWith("docs-")) {
    const doc = findDocForCard(slug.slice("docs-".length));
    if (doc === undefined) return null;
    return {
      path: doc.path,
      card: {
        kind: "docs",
        eyebrow: "",
        title: doc.title,
        subtitle: doc.description,
      },
    };
  }

  return null;
};

/**
 * A share card. ShareRecord (contracts.ts §4) stores the spec and flags but
 * never invents a verdict or badge.
 */
export const shareCardFor = (record: ShareRecord): PageCard => {
  const lines = snippetLines(record.spec);
  return {
    path: `/p/${record.id}`,
    card: {
      kind: "share",
      eyebrow: "",
      title: record.title,
      subtitle: SHARE_SUBTITLE,
      ...(lines.length > 0 ? { codePreviewLines: lines } : {}),
    },
  };
};

// ----------------------------------------------------------------------------
// Handler
// ----------------------------------------------------------------------------

const PAGE_CACHE = "public, max-age=3600, s-maxage=86400";
/** Share content is immutable per id (content-addressed). */
const SHARE_CACHE = "public, max-age=31536000, immutable";

const notFound = (): Response =>
  new Response("OG image not found\n", {
    status: 404,
    headers: { "content-type": "text/plain; charset=utf-8", "cache-control": "no-store", "x-content-type-options": "nosniff" },
  });

export const handleOgRequest: HandleOgRequest = async (edge) => {
  const path = edge.url.pathname;

  const pageMatch = /^\/og\/page\/([a-z0-9-]+)\.png$/.exec(path);
  if (pageMatch !== null) {
    const page = pageCardFor(pageMatch[1] ?? "");
    if (page === null) return notFound();
    return renderCard(page.card, PAGE_CACHE);
  }

  const shareMatch = /^\/og\/p\/([^/]+)\.png$/.exec(path);
  if (shareMatch !== null) {
    const id = shareMatch[1] ?? "";
    if (!SHARE_LIMITS.ID_PATTERN.test(id)) return notFound();
    const record = await getShareRecord(edge.env, id);
    if (record === null) return notFound();
    const share = shareCardFor(record);
    return renderCard(share.card, SHARE_CACHE);
  }

  return notFound();
};
